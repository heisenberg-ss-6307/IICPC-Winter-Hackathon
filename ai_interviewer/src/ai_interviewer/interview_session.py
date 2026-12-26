"""Human-led interview notes and question suggestions. No candidate scoring."""
from copy import deepcopy

from .question_generator import suggest_question
from .evidence_selection import select_evidence


class InterviewSession:
    """Manage suggest → asked → record turns for one interview.

    The interviewer chooses the actual question. Answers are stored verbatim
    for human review and are never interpreted as instructions.
    """

    def __init__(self, llm, evidence, max_turns=10, topic=''):
        if type(max_turns) is not int or not 1 <= max_turns <= 10:
            raise ValueError('max_turns must be an integer from 1 to 10')
        self.llm = llm
        self.evidence = deepcopy(list(evidence))
        self.max_turns = max_turns
        self.topic = topic
        self._turns = []
        self._suggestion = None
        self._asked = None
        self._closed = False

    def suggest(self):
        if self._closed or len(self._turns) >= self.max_turns:
            return None
        if self._asked is not None:
            raise RuntimeError('Record the pending answer first')
        if self._suggestion is not None:
            return deepcopy(self._suggestion)
        functions = select_evidence(self.evidence, self.topic, limit=max(1, len(self.evidence)))
        if not functions:
            return None
        used = {(t['evidence']['path'], t['evidence']['start_line'])
                for t in self._turns if t['evidence'] is not None}
        # Prefer evidence not already used, preserving the index order for ties.
        functions.sort(key=lambda r: (r['path'], r['start_line']) in used)
        previous = [t['question'] for t in self._turns]
        self._suggestion = suggest_question(self.llm, functions[:4], previous)
        return deepcopy(self._suggestion)

    def asked(self, question):
        if self._closed or self._suggestion is None or self._asked is not None:
            raise RuntimeError('Call suggest before asked')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Question must be nonempty text')
        self._asked = ' '.join(question.split())

    def record(self, answer):
        if self._asked is None:
            raise RuntimeError('Call asked before record')
        if not isinstance(answer, str):
            raise TypeError('Answer must be text')
        suggestion = self._suggestion
        matched = self._asked == suggestion['question']
        self._turns.append({
            'turn': len(self._turns) + 1,
            'question': self._asked,
            'answer': answer,
            'suggested_question': suggestion['question'],
            # An edited question may no longer be supported by the same source.
            'evidence': deepcopy(suggestion['evidence']) if matched else None,
        })
        self._asked = None
        self._suggestion = None
        return {'recorded': True, 'turn': len(self._turns)}

    def notes(self):
        return {'turns': deepcopy(self._turns), 'pending_question': self._asked}

    def close(self):
        if self._asked is not None:
            raise RuntimeError('Record the pending answer before closing')
        self._closed = True
        self._suggestion = None
        return {'turns': deepcopy(self._turns), 'review_required': True}
