"""Compare base and adapted question drafts on all held-out synthetic examples.

Default single-excerpt mode matches the runtime HumanCopilot.suggest() path:
one selected excerpt is passed to suggest_question and evidence_id is 0.
--multi-excerpt keeps the original four-excerpt ablation.

Reports:
  * valid JSON schema rate for question/reason/evidence_id
  * grounding rate: whether the raw draft references a symbol, variable or
    behavior from the cited snippet
  * generic-question rejection / grounding-guard fallback rate
  * CPU latency per draft (p50, p95, max seconds) against the 14s budget
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'stage_finish/ai_interviewer/src' if
    (ROOT / 'stage_finish').exists() else ROOT / 'ai_interviewer/src'))
from ai_interviewer.question_generator import parse_model_json, suggest_question

STOPWORDS = {
    'def', 'return', 'if', 'else', 'elif', 'for', 'while', 'in', 'not', 'and', 'or',
    'is', 'none', 'true', 'false', 'try', 'except', 'finally', 'with', 'as', 'import',
    'from', 'class', 'pass', 'break', 'continue', 'raise', 'yield', 'lambda', 'self',
    'function', 'const', 'let', 'var', 'new', 'this', 'typeof', 'throw', 'catch', 'async',
    'await', 'null', 'undefined', 'of', 'func', 'type', 'struct', 'map', 'string', 'int',
    'int64', 'float64', 'bool', 'error', 'errors', 'nil', 'go', 'defer', 'range', 'chan',
    'select', 'case', 'default', 'package', 'str', 'dict', 'list', 'set', 'len',
}

BEHAVIOR_RULES = [
    (r'\b(?:except|raise|throw|catch|errors\.New|fmt\.Errorf|err\s*!=\s*nil)\b',
     {'error', 'errors', 'exception', 'invalid', 'malformed', 'missing', 'truncated',
      'reject', 'rejects', 'fail', 'fails', 'failed', 'failure', 'handle', 'handles'}),
    (r'\bif\b|\bselect\b',
     {'empty', 'zero', 'negative', 'boundary', 'range', 'bounds', 'clamp', 'clamps',
      'limit', 'guard', 'condition', 'conditional', 'overlap', 'overlapping', 'cancel',
      'cancellation', 'timeout', 'missing', 'invalid', 'overflow'}),
    (r'\b(?:lock|unlock|rlock|mutex|atomic)\b|sync\.',
     {'lock', 'locks', 'mutex', 'atomic', 'thread', 'concurrent', 'concurrency', 'shared',
      'state', 'protect', 'protects', 'synchronize', 'synchronized', 'race'}),
    (r'\b(?:go\s+func|waitgroup|chan\b|threading|setTimeout|Promise|async|await)\b',
     {'async', 'concurrent', 'concurrency', 'timeout', 'timer', 'cancel', 'cancellation',
      'worker', 'workers', 'retry', 'retries', 'sequential', 'parallel', 'debounce',
      'throttle', 'signal', 'abort', 'queue', 'wait'}),
    (r'\b(?:for|while|yield|map|filter|reduce)\b',
     {'loop', 'loops', 'iterate', 'iterates', 'yields', 'yield', 'slices', 'slice',
      'filter', 'filters', 'maps', 'aggregate', 'aggregates', 'transform', 'transforms',
      'rolling', 'sum', 'total', 'count', 'counts', 'first', 'preserve', 'preserves',
      'order'}),
    (r'\b(?:sort|sorted|OrderedDict|move_to_end|popitem)\b',
     {'order', 'ordering', 'sorted', 'sort', 'evict', 'evicts', 'eviction', 'lru',
      'least', 'recently', 'merge', 'merges', 'overlap', 'overlapping', 'first'}),
    (r'\b(?:validate|fullmatch|regex|hmac|hash|secret|token|password|salt|replace|sanitize|auth|AbortController)\b',
     {'security', 'secure', 'sanitize', 'sanitizes', 'escape', 'escapes', 'hash', 'hashed',
      'signature', 'token', 'password', 'salt', 'validate', 'validates', 'validation',
      'regex', 'pattern', 'authorization', 'authorize', 'idempotency', 'idempotent',
      'xss', 'header', 'bearer'}),
    (r'\b(?:tempfile|mkstemp|os\.replace|os\.fdopen)\b',
     {'atomic', 'temporary', 'temp', 'replace', 'cleanup'}),
    (r'\b(?:csv|DictReader|json\.loads|read_jsonl)\b',
     {'blank', 'parse', 'parses', 'parsing', 'record', 'records', 'rows', 'stream',
      'streams', 'line', 'lines', 'file', 'pipeline', 'ingestion', 'decode'}),
]


EXTENSIONS = {'Python': 'py', 'JavaScript': 'js', 'Go': 'go'}
LATENCY_BUDGET_S = 14.0


def detect_language(code):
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
    """Build the exact evidence list passed to suggest_question.

    single_excerpt=True mirrors HumanCopilot.suggest(): the row's target
    excerpt is the only evidence and therefore has evidence_id 0.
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


def check_schema(raw, evidence_count=1):
    """Return (valid, errors, parsed) for the required JSON fields."""
    if not isinstance(raw, str) or not raw.strip():
        return False, ['empty_response'], None
    try:
        obj = parse_model_json(raw)
    except Exception as exc:
        return False, ['invalid_json:' + type(exc).__name__], None
    errors = []
    for field in ('question', 'reason', 'evidence_id'):
        if field not in obj:
            errors.append('missing_' + field)
    question = obj.get('question')
    reason = obj.get('reason')
    idx = obj.get('evidence_id')
    if 'question' in obj and (not isinstance(question, str) or not question.strip()):
        errors.append('invalid_question')
    if 'reason' in obj and (not isinstance(reason, str) or not reason.strip()):
        errors.append('invalid_reason')
    if 'evidence_id' in obj and (type(idx) is not int or not 0 <= idx < evidence_count):
        errors.append('invalid_evidence_id')
    return not errors, errors, obj


def extract_terms(row):
    code = row['code']
    identifiers = set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', code))
    for part in re.split(r'[^A-Za-z0-9_]+', row['name']):
        if part:
            identifiers.add(part)
    symbols = {term.lower() for term in identifiers
               if len(term) >= 2 and term.lower() not in STOPWORDS}
    behaviors = set()
    for pattern, terms in BEHAVIOR_RULES:
        if re.search(pattern, code):
            behaviors.update(terms)
    return symbols, behaviors


def term_in_question(term, question_lower):
    if ' ' in term:
        return term in question_lower
    return re.search(r'(?<![a-z0-9_])' + re.escape(term) + r'(?![a-z0-9_])',
                     question_lower) is not None


def check_grounding(question, row):
    if not isinstance(question, str) or not question.strip():
        return False, [], []
    question_lower = question.lower()
    symbols, behaviors = extract_terms(row)
    symbol_hits = sorted(term for term in symbols if term_in_question(term, question_lower))
    behavior_hits = sorted(term for term in behaviors if term_in_question(term, question_lower))
    return bool(symbol_hits or behavior_hits), symbol_hits, behavior_hits


def percentile(values, fraction):
    """Nearest-rank percentile (used for p50 and p95 latency reporting)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[rank]


def latency_summary(values):
    return {
        'p50_s': round(percentile(values, 0.50), 4),
        'p95_s': round(percentile(values, 0.95), 4),
        'max_s': round(max(values), 4) if values else 0.0,
        'budget_s': LATENCY_BUDGET_S,
        'within_budget': bool(values) and max(values) <= LATENCY_BUDGET_S,
    }


class CapturingLLM:
    def __init__(self, llm):
        self.llm = llm
        self.last_raw = None
        self.last_generate_s = None

    def generate(self, messages, max_new_tokens=500):
        started = time.perf_counter()
        try:
            self.last_raw = self.llm.generate(messages, max_new_tokens=max_new_tokens)
        finally:
            self.last_generate_s = time.perf_counter() - started
        return self.last_raw


def summarize(results, version):
    subset = [row for row in results if row['version'] == version]
    total = len(subset)
    valid = sum(bool(row['valid']) for row in subset)
    schema = sum(bool(row['schema_valid']) for row in subset)
    grounded = sum(bool(row['grounded']) for row in subset)
    evidence_correct = sum(bool(row['evidence_id_correct']) for row in subset)
    fallback = sum(bool(row['guard_fallback']) for row in subset)
    generic = sum(bool(row['generic_rejected']) for row in subset)
    latencies = [row['latency_s'] for row in subset if row.get('latency_s') is not None]
    generations = [row['generation_s'] for row in subset if row.get('generation_s') is not None]
    return {
        'examples': total,
        'valid': valid,
        'valid_rate': round(valid / total, 4) if total else 0.0,
        'schema_pass': schema,
        'schema_rate': round(schema / total, 4) if total else 0.0,
        'grounded_pass': grounded,
        'grounded_rate': round(grounded / total, 4) if total else 0.0,
        'evidence_id_pass': evidence_correct,
        'evidence_id_accuracy': round(evidence_correct / total, 4) if total else 0.0,
        'fallback_pass': fallback,
        'fallback_rate': round(fallback / total, 4) if total else 0.0,
        'guard_fallback': fallback,
        'guard_fallback_rate': round(fallback / total, 4) if total else 0.0,
        'generic_rejected': generic,
        'generic_rejection_rate': round(generic / total, 4) if total else 0.0,
        'latency': latency_summary(latencies),
        'generation_latency': latency_summary(generations),
    }


def build_failures(results, version):
    failures = []
    for row in results:
        if row['version'] != version:
            continue
        reasons = []
        if not row['valid']:
            reasons.append('draft_error')
        if not row['schema_valid']:
            reasons.append('schema:' + '|'.join(row.get('schema_errors') or []))
        if not row['grounded']:
            reasons.append('raw_question_not_grounded')
        if not row['evidence_id_correct']:
            reasons.append('evidence_id_not_expected')
        if row['guard_fallback']:
            reasons.append('guard_fallback')
        elif row['generic_rejected']:
            reasons.append('generic_rejected')
        if reasons:
            failures.append({
                'example': row['example'],
                'area': row['area'],
                'reasons': reasons,
                'raw_question': row.get('raw_question'),
                'raw_reason': row.get('raw_reason'),
                'raw_evidence_id': row.get('raw_evidence_id'),
            })
    return failures


def print_summary(summary, mode):
    print(f'\nBase vs. Adapted comparison -- mode: {mode} (all held-out validation examples)')
    header = (f"{'Version':<8} {'Examples':>8} {'Valid JSON':>12} {'Schema Pass':>16} "
              f"{'Grounded':>14} {'Fallback':>14} {'Generic':>12} "
              f"{'p50(s)':>8} {'p95(s)':>8} {'max(s)':>8}")
    print(header)
    print('-' * len(header))
    for version in ('base', 'adapted'):
        item = summary[version]
        def ratio(passed):
            rate = (passed / item['examples'] * 100) if item['examples'] else 0.0
            return f"{passed}/{item['examples']} ({rate:.1f}%)"
        latency = item['latency']
        print(f"{version:<8} {item['examples']:>8} {ratio(item['valid']):>12} "
              f"{ratio(item['schema_pass']):>16} {ratio(item['grounded_pass']):>14} "
              f"{ratio(item['guard_fallback']):>14} {ratio(item['generic_rejected']):>12} "
              f"{latency['p50_s']:>8.3f} {latency['p95_s']:>8.3f} {latency['max_s']:>8.3f}")
    for version in ('base', 'adapted'):
        latency = summary[version]['latency']
        status = 'within' if latency['within_budget'] else 'OVER'
        print(f"{version:<8} CPU latency budget {latency['budget_s']:.1f}s: {status} "
              f"(p50={latency['p50_s']:.3f}s, p95={latency['p95_s']:.3f}s, max={latency['max_s']:.3f}s)")


def print_failures(failures):
    for version in ('base', 'adapted'):
        items = failures[version]
        print(f'\nRemaining failures ({version}): {len(items)}')
        if not items:
            print('  none')
        for item in items:
            print(f"  - {item['example']}: {', '.join(item['reasons'])}")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from ai_interviewer.local_llm import LocalLLM

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=None,
                        help='Optional cap for quick checks; default evaluates every validation row')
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
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                      local_files_only=True).to('cpu')
    rows = [json.loads(line) for line in (ROOT / 'training_data/validation.jsonl').read_text(
        encoding='utf-8').splitlines()]
    if args.limit is not None:
        rows = rows[:args.limit]
    print(f'Mode: {args.excerpt_mode} (greedy decoding; latency budget {LATENCY_BUDGET_S:.1f}s)',
          flush=True)
    results = []
    for version in ('base', 'adapted'):
        model = base_model if version == 'base' else PeftModel.from_pretrained(
            base_model, args.adapter, local_files_only=True)
        llm = LocalLLM(model, tokenizer)
        for row in rows:
            evidence = row_evidence(row, single_excerpt=single_excerpt)
            target_index = expected_evidence_id(row, single_excerpt=single_excerpt)
            target = evidence[target_index]
            capture = CapturingLLM(llm)
            question = reason = error = None
            evidence_id = None
            fallback = False
            guard_generic = False
            started = time.perf_counter()
            try:
                draft = suggest_question(capture, evidence, area=row['area'])
                question = draft['question']
                reason = draft['reason']
                evidence_id = draft['evidence']['id']
                fallback = bool(draft.get('fallback'))
                guard = draft.get('grounding') or {}
                guard_generic = bool(guard.get('generic'))
                valid = True
            except ValueError as exc:
                error = str(exc)
                valid = False
            latency = time.perf_counter() - started
            raw = capture.last_raw
            schema_valid, schema_errors, parsed = check_schema(raw, evidence_count=len(evidence))
            raw_question = raw_reason = raw_evidence_id = None
            if parsed:
                if isinstance(parsed.get('question'), str) and parsed['question'].strip():
                    raw_question = parsed['question'].strip()
                if isinstance(parsed.get('reason'), str) and parsed['reason'].strip():
                    raw_reason = parsed['reason'].strip()
                if type(parsed.get('evidence_id')) is int:
                    raw_evidence_id = parsed['evidence_id']
            if not question:
                question = raw_question
            reason = reason or raw_reason
            if evidence_id is None and raw_evidence_id is not None:
                evidence_id = raw_evidence_id
            grounded, symbol_hits, behavior_hits = check_grounding(raw_question, target)
            evidence_correct = raw_evidence_id == target_index if raw_evidence_id is not None else False
            entry = {
                'version': version,
                'example': row['name'],
                'area': row['area'],
                'valid': valid,
                'question': question,
                'reason': reason,
                'evidence_id': evidence_id,
                'expected_evidence_id': target_index,
                'fallback': fallback,
                'guard_fallback': fallback,
                'generic_rejected': guard_generic,
                'raw_question': raw_question,
                'raw_reason': raw_reason,
                'raw_evidence_id': raw_evidence_id,
                'evidence_id_correct': evidence_correct,
                'schema_valid': schema_valid,
                'schema_errors': schema_errors,
                'grounded': grounded,
                'grounding_matches': {
                    'symbols': symbol_hits,
                    'behaviors': behavior_hits,
                },
                'latency_s': round(latency, 4),
                'generation_s': round(capture.last_generate_s, 4)
                if capture.last_generate_s is not None else None,
            }
            if error:
                entry['error'] = error
            results.append(entry)
            print(f"{version:<7} {row['name']:<22} valid={valid!s:<5} "
                  f"schema={schema_valid!s:<5} grounded={grounded!s:<5} "
                  f"fallback={fallback!s:<5} latency={latency:.2f}s", flush=True)
    summary = {version: summarize(results, version) for version in ('base', 'adapted')}
    failures = {version: build_failures(results, version) for version in ('base', 'adapted')}
    print_summary(summary, args.excerpt_mode)
    print_failures(failures)
    output = {
        'validation_examples': len(rows),
        'mode': args.excerpt_mode,
        'single_excerpt': single_excerpt,
        'decoding': 'greedy',
        'grounding_evaluation': ('sole_cited_excerpt' if single_excerpt
                                  else 'target_excerpt'),
        'latency_budget_s': LATENCY_BUDGET_S,
        'summary': summary,
        'remaining_failures': failures,
        'results': results,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
    print('\nSaved', args.output)


if __name__ == '__main__':
    main()
