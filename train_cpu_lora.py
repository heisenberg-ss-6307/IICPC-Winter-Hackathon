"""Train a small Qwen LoRA adapter on original synthetic question examples."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'stage_finish/ai_interviewer/src' if
    (ROOT / 'stage_finish').exists() else ROOT / 'ai_interviewer/src'))
from ai_interviewer.question_generator import suggest_question


class Capture:
    def generate(self, messages, max_new_tokens):
        self.messages = messages
        return '{"question":"capture", "reason":"capture", "evidence_id":0}'


def encode(row, tokenizer):
    capture = Capture()
    item = dict(type='function', path='example.py', name=row['name'], start_line=1,
                end_line=len(row['code'].splitlines()), code=row['code'], language='Python')
    suggest_question(capture, [item], area=row['area'])
    target = json.dumps({'question': row['question'], 'reason': 'Discuss the cited implementation.',
                         'evidence_id': 0}, separators=(',', ':'))
    prompt = tokenizer.apply_chat_template(capture.messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(capture.messages + [{'role': 'assistant', 'content': target}],
                tokenize=False, add_generation_prompt=False, enable_thinking=False)
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    ids = tokenizer(full, add_special_tokens=False)['input_ids']
    if ids[:len(prefix)] != prefix or len(ids) > 1024:
        raise ValueError('Unexpected tokenization or example too long')
    return ids, [-100] * len(prefix) + ids[len(prefix):]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Local base model directory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 local_files_only=True).to('cpu')
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16,
                    lora_dropout=0.0, target_modules=['q_proj', 'v_proj'], bias='none'))
    def load(split):
        return [encode(json.loads(line), tokenizer) for line in
                (ROOT / 'training_data' / (split + '.jsonl')).read_text(encoding='utf-8').splitlines()]
    train, validation = load('train'), load('validation')
    def loss(example):
        ids, labels = example
        return model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]), use_cache=False).loss
    def evaluate():
        model.eval()
        with torch.no_grad():
            return sum(loss(x).item() for x in validation) / len(validation)
    before = evaluate()
    print('Validation loss before', before, flush=True)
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
    (output / 'training_metrics.json').write_text(json.dumps({'steps': steps, 'epochs': args.epochs,
        'train_examples': len(train), 'validation_examples': len(validation),
        'validation_loss_before': before, 'validation_loss_after': after}, indent=2), encoding='utf-8')
    print('Saved adapter', output, 'validation loss after', after, flush=True)


if __name__ == '__main__':
    main()
