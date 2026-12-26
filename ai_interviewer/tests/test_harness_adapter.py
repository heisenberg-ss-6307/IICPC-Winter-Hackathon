import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.harness_adapter import HumanCopilot
from ai_interviewer.committed_evidence import build_committed_index


class FakeModel:
    def generate(self, messages, max_new_tokens):
        return '{"question":"How does add work?", "reason":"Discuss the function.", "evidence_id":0}'


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        def git(*args):
            result = subprocess.run(['git', '-C', str(self.repo), *args], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
        git('init', '-b', 'main')
        (self.repo / 'maths.py').write_text('def add(a, b):\n    return a + b\n', encoding='utf-8')
        git('add', 'maths.py')
        git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'Fixture')
        (self.repo / 'untracked.py').write_text('def other(): pass\n', encoding='utf-8')

    def test_only_committed_code_is_indexed(self):
        records = build_committed_index(self.repo)
        self.assertTrue(any(r.get('name') == 'add' for r in records))
        self.assertFalse(any(r.get('name') == 'other' for r in records))

    def test_protocol_turn(self):
        copilot = HumanCopilot(FakeModel())
        brief = copilot.start({}, [{'name': 'maths', 'path': str(self.repo)}], {}, [], 'copilot')
        self.assertEqual(len(brief['projects']), 1)
        suggestion = copilot.suggest()
        self.assertEqual(suggestion['evidence'][0]['path'], 'maths.py')
        self.assertEqual(copilot.asked('How does add work?'), {})
        feedback = copilot.record('It returns the sum.')
        self.assertEqual(feedback['evidence'][0]['quote'], 'It returns the sum.')
        self.assertEqual(copilot.report()['verdict'], 'Inconclusive')
        self.assertIn('unclear', copilot.notes())

    def test_rank_requires_reviewed_order(self):
        with patch('ai_interviewer.harness_adapter.os.getenv', return_value=''), self.assertRaises(ValueError):
            HumanCopilot().rank({}, [{'candidate': 'a'}])

    def test_human_order_is_validated(self):
        order = self.repo / 'order.json'
        order.write_text(json.dumps(['b', 'a']), encoding='utf-8')
        with patch('ai_interviewer.harness_adapter.os.getenv', return_value=str(order)):
            result = HumanCopilot().rank({}, [{'candidate': 'a'}, {'candidate': 'b'}])
            self.assertEqual([r['candidate'] for r in result['ranking']], ['b', 'a'])
            with self.assertRaises(ValueError):
                HumanCopilot().rank({}, [{'candidate': 'a'}])
