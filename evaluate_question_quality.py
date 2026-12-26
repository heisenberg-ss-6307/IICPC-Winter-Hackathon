"""CPU-only question smoke evaluation on supplied local Git bundles.

The follow-up answer is synthetic. Outputs require human review.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'ai_interviewer/src'))
os.environ['HF_HUB_OFFLINE'] = '1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Local Qwen model directory')
    parser.add_argument('--bundle', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Retry failed entries in an existing report')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ai_interviewer.local_llm import LocalLLM
    from ai_interviewer.committed_evidence import build_committed_index
    from ai_interviewer.question_generator import suggest_question

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, low_cpu_mem_usage=True
    ).to('cpu')
    llm = LocalLLM(model, tokenizer)
    results = json.loads(args.output.read_text(encoding='utf-8')) if args.resume and args.output.exists() else []
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        for i, bundle in enumerate(args.bundle):
            repo = Path(temp) / f'repo{i}'
            subprocess.run(['git', 'clone', '--no-checkout', '--branch', 'main',
                            str(bundle.resolve()), str(repo)], check=True, capture_output=True)
            records = [r for r in build_committed_index(repo)
                       if r['type'] in ('function', 'excerpt') and r.get('code')]
            preferred = [r for r in records if not any(
                x in r['path'].lower() for x in ('test', 'demo', 'scripts/', 'vendor/'))]
            if not records:
                results.append({'bundle': bundle.name, 'error': 'No indexed source'})
                continue
            item = next((r for r in preferred if 50 <= len(r['code']) <= 1500),
                        (preferred or records)[0])
            entry = next((r for r in results if r['bundle'] == bundle.name), None)
            if entry is None:
                entry = {'bundle': bundle.name, 'source': f"{item['path']}:{item['start_line']}-{item['end_line']}"}
                results.append(entry)
            elif entry.get('source') != f"{item['path']}:{item['start_line']}-{item['end_line']}":
                raise ValueError('Indexed source changed since the previous evaluation')
            previous = []
            for area in ('understanding', 'design_reasoning'):
                if entry.get(area, {}).get('question'):
                    previous.append(entry[area]['question'])
                    continue
                context = None if not previous else {
                    'question': previous[-1],
                    'answer': 'Synthetic answer: I would trace the inputs and outputs first.'}
                start = time.monotonic()
                try:
                    draft = suggest_question(llm, [item], previous, context=context, area=area)
                    previous.append(draft['question'])
                    entry[area] = {'question': draft['question'], 'reason': draft['reason']}
                except (ValueError, TypeError) as exc:
                    detail = str(exc).split('. Raw response:')[0][:200]
                    entry[area] = {'error': type(exc).__name__ + ': ' + detail}
                entry[area]['seconds'] = round(time.monotonic() - start, 1)
            args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
            print('Completed', bundle.name, flush=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
