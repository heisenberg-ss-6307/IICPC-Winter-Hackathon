import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.interview_session import InterviewSession
from ai_interviewer.question_generator import suggest_question
from ai_interviewer.evidence_selection import select_evidence


class FakeLLM:
    def __init__(self, response=None):
        self.response = response
        self.calls = 0

    def generate(self, messages, max_new_tokens):
        self.calls += 1
        if self.response is not None:
            return self.response
        return json.dumps({'question': f'Explain function {self.calls}?',
                           'reason': 'Discuss the supplied implementation.', 'evidence_id': 0})


def evidence():
    return [{'type': 'function', 'path': f'f{i}.py', 'name': 'add',
             'start_line': 1, 'end_line': 2, 'code': 'def add(a,b):\n    return a+b'}
            for i in range(3)]


class SessionTests(unittest.TestCase):
    def test_topic_selection(self):
        records = evidence()
        records[2]['code'] = 'def save_note():\n    return write_file()'
        selected = select_evidence(records, 'save note', limit=1)
        self.assertEqual(selected[0]['path'], 'f2.py')
        with self.assertRaises(ValueError):
            select_evidence(records, limit=0)

    def test_full_turn_and_limit(self):
        llm = FakeLLM()
        session = InterviewSession(llm, evidence(), max_turns=2)
        first = session.suggest()
        self.assertEqual(first, session.suggest())
        self.assertEqual(llm.calls, 1)
        session.asked(first['question'])
        session.record('An answer')
        second = session.suggest()
        self.assertNotEqual(first['evidence']['path'], second['evidence']['path'])
        session.asked(second['question'])
        session.record('')
        self.assertIsNone(session.suggest())
        report = session.close()
        self.assertEqual(len(report['turns']), 2)
        self.assertTrue(report['review_required'])

    def test_edited_question_does_not_inherit_citation(self):
        session = InterviewSession(FakeLLM(), evidence())
        session.suggest()
        session.asked('A different question?')
        session.record('Answer')
        self.assertIsNone(session.notes()['turns'][0]['evidence'])

    def test_invalid_order(self):
        session = InterviewSession(FakeLLM(), evidence())
        with self.assertRaises(RuntimeError):
            session.record('Answer')
        with self.assertRaises(RuntimeError):
            session.asked('Question')
        session.suggest()
        session.asked('Question')
        with self.assertRaises(RuntimeError):
            session.close()

    def test_notes_are_copies(self):
        session = InterviewSession(FakeLLM(), evidence())
        q = session.suggest()
        session.asked(q['question'])
        session.record('Answer')
        session.notes()['turns'].clear()
        self.assertEqual(len(session.notes()['turns']), 1)

    def test_empty_evidence(self):
        self.assertIsNone(InterviewSession(FakeLLM(), []).suggest())

    def test_invalid_model_output(self):
        for raw in ('not json', '{}', '{"question":"Q", "reason":"R", "evidence_id":true}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                suggest_question(FakeLLM(raw), evidence())

    def test_repeat_rejected(self):
        raw = '{"question":"Same question?", "reason":"R", "evidence_id":0}'
        with self.assertRaises(ValueError):
            suggest_question(FakeLLM(raw), evidence(), [' same question? '])

    def test_invalid_limit(self):
        for limit in (0, 11, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                InterviewSession(FakeLLM(), evidence(), max_turns=limit)


if __name__ == '__main__':
    unittest.main()
