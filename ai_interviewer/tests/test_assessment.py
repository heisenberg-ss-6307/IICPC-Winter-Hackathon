import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.assessment import behavior, check_answer, requirement_matches


class AssessmentTests(unittest.TestCase):
    def test_python_return_and_negative(self):
        item = {'code': 'def difference(a, b):\n    return a - b'}
        self.assertEqual(behavior(item)['label'], 'subtract')
        self.assertTrue(check_answer(item, 'It subtracts b from a.'))
        self.assertIsNone(check_answer(item, 'It does not subtract a and b.'))
        self.assertIsNone(check_answer(item, 'It adds a and b.'))

    def test_language_and_method(self):
        js = {'language': 'JavaScript', 'code': 'function sum(a,b) { return a + b; }'}
        self.assertTrue(check_answer(js, 'It adds a and b.'))
        py = {'code': 'def clean(text):\n    return text.strip()'}
        self.assertTrue(check_answer(py, 'It strips text.'))

    def test_data_operation_and_requirement(self):
        item = {'code': 'def decode(payload):\n    result = json.loads(payload)\n    return result'}
        self.assertEqual(behavior(item)['label'], 'json_parse')
        self.assertTrue(check_answer(item, 'It parses payload as JSON.'))
        self.assertTrue(requirement_matches('json_parse', 'JSON parsing'))
        self.assertFalse(requirement_matches('json_parse', 'JSON parsing and writing'))

    def test_returned_json_calls_align_with_requirements(self):
        decode = {'code': 'def decode(payload):\n    return json.loads(payload)'}
        self.assertEqual(behavior(decode)['label'], 'json_parse')
        self.assertTrue(check_answer(decode, 'It parses payload as JSON.'))
        self.assertTrue(requirement_matches(behavior(decode)['label'], 'JSON parsing'))
        encode = {'code': 'def encode(value):\n    return json.dumps(value)'}
        self.assertEqual(behavior(encode)['label'], 'json_format')
        self.assertTrue(requirement_matches(behavior(encode)['label'], 'JSON serialization'))

    def test_negated_contractions_are_not_accepted(self):
        item = {'code': 'def difference(a, b):\n    return a - b'}
        for answer in ("It can't subtract a and b.", 'It can\u2019t subtract a and b.',
                       'It cannot subtract a and b.', "It doesn't subtract a and b.",
                       'It isn\u2019t subtracting a and b.'):
            with self.subTest(answer=answer):
                self.assertIsNone(check_answer(item, answer))
        self.assertTrue(check_answer(item, 'It subtracts b from a.'))
