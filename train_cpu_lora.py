"""Train a small Qwen LoRA adapter on original synthetic question examples."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'stage_finish/ai_interviewer/src' if
    (ROOT / 'stage_finish').exists() else ROOT / 'ai_interviewer/src'))
from ai_interviewer.question_generator import suggest_question

EXTENSIONS = {'Python': 'py', 'JavaScript': 'js', 'Go': 'go'}


def detect_language(code):
    """Infer the snippet language from simple syntactic markers."""
    if re.search(r'^\s*func\s', code, re.M) or ':=' in code or re.search(
            r'\btype\s+\w+\s+struct\b', code):
        return 'Go', 'go'
    if (re.search(r'^\s*(?:async\s+)?def\s+\w+\s*\(', code, re.M) or
            re.search(r'^\s*class\s+\w+(?:\([^)]*\))?\s*:', code, re.M)):
        return 'Python', 'py'
    if (re.search(r'\bfunction\b', code) or '=>' in code or
            re.search(r'\bclass\s+\w+\s*\{', code) or
            re.search(r'\b(?:const|let)\s+\w+\s*=', code)):
        return 'JavaScript', 'js'
    return 'Python', 'py'


def row_evidence(row, single_excerpt=False):
    """Build supplied evidence items from a dataset row.

    The default runtime path in HumanCopilot.suggest() passes one BM25-selected
    excerpt to suggest_question. single_excerpt=True mirrors that shape by
    placing the row's target excerpt at evidence_id 0.
    """
    evidence_rows = row['evidence']
    if single_excerpt:
        evidence_rows = [evidence_rows[row['evidence_id']]]
    items = []
    for index, evidence in enumerate(evidence_rows):
        code = evidence['code']
        language = evidence.get('language')
        if language in EXTENSIONS:
            extension = EXTENSIONS[language]
        else:
            language, extension = detect_language(code)
        items.append({
            'type': 'function',
            'path': f"evidence_{index}.{extension}",
            'name': evidence['name'],
            'start_line': 1,
            'end_line': len(code.splitlines()),
            'code': code,
            'language': language,
        })
    return items


def expected_evidence_id(row, single_excerpt=False):
    return 0 if single_excerpt else row['evidence_id']


def prompt_contract(row, single_excerpt=False):
    """Return the exact user payload suggest_question should send at runtime."""
    evidence = row_evidence(row, single_excerpt=single_excerpt)
    return {
        'evidence': [{
            'id': index,
            'path': item['path'],
            'name': item['name'],
            'start_line': item['start_line'],
            'end_line': item['end_line'],
            'language': item['language'],
            'code': item['code'][:2500],
        } for index, item in enumerate(evidence)],
        'previous_questions': [],
        'area': row['area'],
        'conversation': None,
    }


class Capture:
    def __init__(self):
        self.messages = None

    def generate(self, messages, max_new_tokens):
        self.messages = messages
        return '{"question":"capture", "reason":"capture", "evidence_id":0}'


def encode(row, tokenizer, single_excerpt=True):
    capture = Capture()
    evidence = row_evidence(row, single_excerpt=single_excerpt)
    suggest_question(capture, evidence, area=row['area'])
    if not capture.messages or len(capture.messages) != 2:
        raise ValueError('Prompt must match suggest_question system+user formatting')
    if capture.messages[0].get('role') != 'system' or capture.messages[1].get('role') != 'user':
        raise ValueError('Unexpected suggest_question message roles')
    payload = json.loads(capture.messages[1]['content'])
    if payload != prompt_contract(row, single_excerpt=single_excerpt):
        raise ValueError('Training prompt does not match suggest_question runtime payload')
    target_index = expected_evidence_id(row, single_excerpt=single_excerpt)
    if single_excerpt:
        if (target_index != 0 or len(payload['evidence']) != 1 or
                payload['evidence'][0]['name'] != row['name'] or
                not payload['evidence'][0]['code']):
            raise ValueError('Single-excerpt prompt must contain only the target excerpt at id 0')
    target = json.dumps({'question': row['question'], 'reason': row['reason'],
                         'evidence_id': target_index}, separators=(',', ':'))
    prompt = tokenizer.apply_chat_template(capture.messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(capture.messages + [{'role': 'assistant', 'content': target}],
                tokenize=False, add_generation_prompt=False, enable_thinking=False)
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    ids = tokenizer(full, add_special_tokens=False)['input_ids']
    if ids[:len(prefix)] != prefix or len(ids) > 1024:
        raise ValueError('Unexpected tokenization or example too long')
    labels = [-100] * len(prefix) + ids[len(prefix):]
    if any(label != -100 for label in labels[:len(prefix)]):
        raise ValueError('Prompt tokens must be masked with -100')
    if any(label == -100 for label in labels[len(prefix):]):
        raise ValueError('Target tokens must remain trainable')
    if all(label == -100 for label in labels) or len(ids) <= len(prefix):
        raise ValueError('Target tokens must remain trainable')
    return ids, labels


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Local base model directory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lora-r', type=int, default=8)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--single-excerpt', dest='excerpt_mode',
                            action='store_const', const='single_excerpt',
                            help='Match runtime: one target excerpt with evidence_id 0 (default)')
    mode_group.add_argument('--multi-excerpt', dest='excerpt_mode',
                            action='store_const', const='multi_excerpt',
                            help='Ablation: all four excerpts with target evidence_id in 0..3')
    parser.set_defaults(excerpt_mode='single_excerpt')
    args = parser.parse_args()
    single_excerpt = args.excerpt_mode == 'single_excerpt'
    torch.manual_seed(42)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 local_files_only=True).to('cpu')
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=args.lora_r,
                    lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                    target_modules=['q_proj', 'v_proj'], bias='none'))
    def load(split):
        return [encode(json.loads(line), tokenizer, single_excerpt=single_excerpt) for line in
                (ROOT / 'training_data' / (split + '.jsonl')).read_text(encoding='utf-8').splitlines()]
    train, validation = load('train'), load('validation')
    max_tokens = max(len(ids) for ids, _ in train + validation)
    print('mode', args.excerpt_mode, flush=True)
    print('train_examples', len(train), flush=True)
    print('validation_examples', len(validation), flush=True)
    print('max_sequence_tokens', max_tokens, flush=True)
    def loss(example):
        ids, labels = example
        return model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]), use_cache=False).loss
    def evaluate():
        model.eval()
        with torch.no_grad():
            return sum(loss(x).item() for x in validation) / len(validation)
    before = evaluate()
    print('validation_loss_before', before, flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    model.train()
    steps = 0
    for epoch in range(args.epochs):
        for example in train:
            optimizer.zero_grad(set_to_none=True)
            value = loss(example)
            value.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            steps += 1
            print('step', steps, 'loss', round(value.item(), 4), flush=True)
    after = evaluate()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.peft_config['default'].base_model_name_or_path = 'Qwen/Qwen3-0.6B'
    model.save_pretrained(output)
    metrics = {'mode': args.excerpt_mode, 'single_excerpt': single_excerpt,
               'steps': steps, 'epochs': args.epochs, 'lora_r': args.lora_r,
               'target_modules': ['q_proj', 'v_proj'],
               'train_examples': len(train), 'validation_examples': len(validation),
               'max_sequence_tokens': max_tokens, 'multi_excerpt': not single_excerpt,
               'prompt_masked_with_minus_100': True,
               'validation_loss_before': before, 'validation_loss_after': after}
    (output / 'training_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('validation_loss_after', after, flush=True)
    print('Saved adapter', output, flush=True)


if __name__ == '__main__':
    main()
