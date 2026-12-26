"""Compare base and adapted question drafts on held-out synthetic examples."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ('stage_finish/ai_interviewer/src' if
    (ROOT / 'stage_finish').exists() else 'ai_interviewer/src')))
from ai_interviewer.question_generator import suggest_question

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from ai_interviewer.local_llm import LocalLLM
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 local_files_only=True).to('cpu')
    rows = [json.loads(line) for line in (ROOT / 'training_data/validation.jsonl').read_text(
        encoding='utf-8').splitlines()][:2]
    results = []
    for version in ('base', 'adapted'):
        if version == 'adapted':
            model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        llm = LocalLLM(model, tokenizer)
        for row in rows:
            item = dict(type='function', path='example.py', name=row['name'], start_line=1,
                        end_line=len(row['code'].splitlines()), code=row['code'], language='Python')
            try:
                draft = suggest_question(llm, [item], area=row['area'])
                result = {'question': draft['question'], 'valid': True}
            except ValueError as exc:
                result = {'valid': False, 'error': str(exc)}
            results.append(dict(version=version, example=row['name'], **result))
            print(results[-1], flush=True)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
