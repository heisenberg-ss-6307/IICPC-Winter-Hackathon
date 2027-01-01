import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.question_generator import check_grounding, suggest_question


def item(name='parse_port', path='net.py'):
    return {'type': 'function', 'path': path, 'name': name, 'start_line': 1,
            'end_line': 6, 'language': 'Python',
            'code': ('def parse_port(raw):\n    try:\n        port = int(raw)\n'
                     '    except ValueError:\n        return 8080\n'
                     '    if not 1 <= port <= 65535:\n        raise ValueError("bad port")\n'
                     '    return port')}


class Model:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0
        self.messages = None

    def generate(self, messages, max_new_tokens):
        self.calls += 1
        self.messages = messages
        return json.dumps(self.payload) if isinstance(self.payload, dict) else self.payload


class GroundingTests(unittest.TestCase):
    def test_accepts_symbol_concept_and_quote(self):
        for question in (
            'How does parse_port handle an out-of-range port?',
            'Which error path does this function take for invalid input?',
            'Why does the code raise `ValueError("bad port")`?',
        ):
            with self.subTest(question=question):
                grounded, details = check_grounding(question, item())
                self.assertTrue(grounded, details)

    def test_rejects_generic_and_unrelated_questions(self):
        for question in (
            'Which method did you implement?',
            'Which method did you implement in parse_port?',
            'How does it work?',
            'What does this function do?',
            'How does the weather look today?',
        ):
            with self.subTest(question=question):
                grounded, _ = check_grounding(question, item())
                self.assertFalse(grounded)

    def test_generic_model_output_falls_back_without_retry(self):
        model = Model({'question': 'Which method did you implement?',
                       'reason': 'Ask about ownership.', 'evidence_id': 0})
        result = suggest_question(model, [item()], area='ownership')
        self.assertEqual(model.calls, 1)
        self.assertTrue(result['fallback'])
        self.assertIn('parse_port', result['question'])
        self.assertIn('fallback', result['reason'])
        self.assertTrue(check_grounding(result['question'], item())[0])

    def test_grounded_model_output_passes_through(self):
        model = Model({'question': 'How does parse_port handle an out-of-range port?',
                       'reason': 'Check validation and error handling.', 'evidence_id': 0})
        result = suggest_question(model, [item()], area='understanding')
        self.assertFalse(result['fallback'])
        self.assertEqual(model.calls, 1)
        self.assertEqual(result['question'], 'How does parse_port handle an out-of-range port?')

    def test_citation_checked_against_chosen_excerpt(self):
        other = item('render_label', 'ui.js')
        other['code'] = 'function renderLabel(name) {\n  return "<b>" + name + "</b>";\n}'
        model = Model({'question': 'How does parse_port handle errors?',
                       'reason': 'Check error handling.', 'evidence_id': 1})
        result = suggest_question(model, [item(), other], area='understanding')
        self.assertTrue(result['fallback'])
        self.assertEqual(result['evidence']['name'], 'render_label')
        self.assertIn('render_label', result['question'])
        self.assertTrue(check_grounding(result['question'], result['evidence'])[0])

    def test_fallback_avoids_previous_question(self):
        model = Model({'question': 'Explain the code?', 'reason': 'Generic.',
                       'evidence_id': 0})
        first = suggest_question(model, [item()], area='understanding')
        second = suggest_question(model, [item()], previous_questions=[first['question']],
                                  area='understanding')
        self.assertTrue(second['fallback'])
        self.assertNotEqual(first['question'], second['question'])
        self.assertIn('parse_port', second['question'])


if __name__ == '__main__':
    unittest.main()
