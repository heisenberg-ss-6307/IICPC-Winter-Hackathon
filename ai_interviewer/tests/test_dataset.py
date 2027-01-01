import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import make_training_data
import evaluate_cpu_lora
import train_cpu_lora
from ai_interviewer.question_generator import suggest_question


def load(split):
    path = ROOT / 'training_data' / f'{split}.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class Capture:
    def __init__(self):
        self.messages = None

    def generate(self, messages, max_new_tokens):
        self.messages = messages
        return '{"question":"capture", "reason":"capture", "evidence_id":0}'


class DatasetTests(unittest.TestCase):
    def test_written_dataset_passes_validation(self):
        train, val = load('train'), load('validation')
        train_counts, val_counts = make_training_data.validate_dataset(train, val)
        self.assertTrue(80 <= len(train) <= 100)
        self.assertTrue(32 <= len(val) <= 40)
        self.assertEqual(set(train_counts.values()), {len(train) // 4})
        self.assertEqual(set(val_counts.values()), {len(val) // 4})
        for rows in (train, val):
            self.assertEqual(Counter(row['evidence_id'] for row in rows),
                             {0: len(rows) // 4, 1: len(rows) // 4,
                              2: len(rows) // 4, 3: len(rows) // 4})
            for row in rows:
                self.assertIn(len(row['evidence']), (3, 4))
                self.assertLessEqual(len(row['reason'].split()), 12)
                target = row['evidence'][row['evidence_id']]
                self.assertEqual(target['name'], row['name'])

    def test_row_evidence_uses_all_excerpts_and_languages(self):
        row = load('validation')[0]
        items = evaluate_cpu_lora.row_evidence(row)
        train_items = train_cpu_lora.row_evidence(row)
        self.assertEqual(items, train_items)
        self.assertEqual(len(items), len(row['evidence']))
        self.assertEqual([item['name'] for item in items],
                         [evidence['name'] for evidence in row['evidence']])
        self.assertTrue(all(item['language'] in ('Python', 'JavaScript', 'Go')
                            for item in items))

    def test_prompt_contains_multi_excerpts_and_expected_id_range(self):
        row = load('train')[5]
        capture = Capture()
        suggest_question(capture, evaluate_cpu_lora.row_evidence(row), area=row['area'])
        payload = json.loads(capture.messages[-1]['content'])
        self.assertEqual([item['id'] for item in payload['evidence']],
                         list(range(len(row['evidence']))))
        self.assertEqual([item['name'] for item in payload['evidence']],
                         [evidence['name'] for evidence in row['evidence']])
        self.assertEqual(payload['evidence'][row['evidence_id']]['name'], row['name'])

    def test_single_excerpt_prompt_matches_runtime_shape(self):
        row = load('validation')[0]
        train_items = train_cpu_lora.row_evidence(row, single_excerpt=True)
        eval_items = evaluate_cpu_lora.row_evidence(row, single_excerpt=True)
        self.assertEqual(train_items, eval_items)
        self.assertEqual(len(train_items), 1)
        self.assertEqual(train_items[0]['name'], row['name'])
        self.assertEqual(train_items[0]['code'], row['evidence'][row['evidence_id']]['code'])
        self.assertEqual(train_cpu_lora.expected_evidence_id(row, single_excerpt=True), 0)
        self.assertEqual(evaluate_cpu_lora.expected_evidence_id(row, single_excerpt=True), 0)
        capture = Capture()
        suggest_question(capture, train_items, area=row['area'])
        payload = json.loads(capture.messages[-1]['content'])
        self.assertEqual(payload, train_cpu_lora.prompt_contract(row, single_excerpt=True))
        self.assertEqual(len(payload['evidence']), 1)
        self.assertEqual(payload['evidence'][0]['id'], 0)
        self.assertEqual(payload['evidence'][0]['name'], row['name'])
        self.assertIsNone(payload['conversation'])
        self.assertEqual(payload['previous_questions'], [])

    def test_latency_summary_uses_nearest_rank_and_budget(self):
        summary = evaluate_cpu_lora.latency_summary([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(summary['p50_s'], 2.0)
        self.assertEqual(summary['p95_s'], 4.0)
        self.assertEqual(summary['max_s'], 4.0)
        self.assertTrue(summary['within_budget'])
        over = evaluate_cpu_lora.latency_summary([14.5])
        self.assertFalse(over['within_budget'])


if __name__ == '__main__':
    unittest.main()
