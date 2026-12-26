import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'ai_interviewer' / 'src'))
from ai_interviewer.evidence_index import build_evidence_index


def main():
    parser = argparse.ArgumentParser(description='Local interview question prototype')
    parser.add_argument('--repo', type=Path, default=ROOT / 'working_repos' / 'selfchat')
    parser.add_argument('--model', default='Qwen/Qwen3-0.6B', help='Hugging Face ID or local model folder')
    parser.add_argument('--offline', action='store_true', help='Use cached/local weights only')
    parser.add_argument('--index-only', action='store_true', help='Inspect evidence without loading a model')
    args = parser.parse_args()
    index = build_evidence_index(args.repo)
    if args.index_only:
        print(json.dumps({k: v for k, v in index.items() if k != 'evidence'}, indent=2))
        return
    from ai_interviewer.load_model import load_local_llm
    from ai_interviewer.question_generator import suggest_question
    llm = load_local_llm(args.model, args.offline)
    print(json.dumps(suggest_question(llm, index['evidence']), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
