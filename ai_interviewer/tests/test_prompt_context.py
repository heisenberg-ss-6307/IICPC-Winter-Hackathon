import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.question_generator import suggest_question


class PromptTests(unittest.TestCase):
    def test_followup_requests_a_different_angle(self):
        class Model:
            def generate(self, messages, max_new_tokens):
                self.messages = messages
                return json.dumps({'question': 'What trade-off did you consider?',
                                   'reason': 'Discuss design choices.', 'evidence_id': 0})
        model = Model()
        evidence = [{'type': 'function', 'path': 'a.py', 'name': 'add', 'start_line': 1,
                     'end_line': 2, 'code': 'def add(a, b):\n    return a+b'}]
        result = suggest_question(model, evidence, ['What does add do?'],
                                  context={'answer': 'It adds values.'}, area='design_reasoning')
        self.assertIn('trade-off', result['question'])
        self.assertIn('Do not repeat', model.messages[0]['content'])
        self.assertEqual(json.loads(model.messages[1]['content'])['area'], 'design_reasoning')

    def test_reason_is_collapsed_to_one_line(self):
        class Model:
            def generate(self, messages, max_new_tokens):
                return json.dumps({'question': 'How does add combine inputs?',
                                   'reason': 'First line.\nSecond   line.', 'evidence_id': 0})
        evidence = [{'type': 'function', 'path': 'a.py', 'name': 'add', 'start_line': 1,
                     'end_line': 2, 'code': 'def add(a, b):\n    return a+b'}]
        result = suggest_question(Model(), evidence)
        self.assertEqual(result['reason'], 'First line. Second line.')
