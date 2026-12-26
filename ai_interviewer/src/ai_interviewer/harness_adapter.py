"""Human-led adapter for the IICPC interview protocol."""
import json
import os
from pathlib import Path

from .committed_evidence import build_committed_index


def code_reference(repo, item):
    return {'type': 'code', 'repo': repo, 'path': item['path'],
            'start_line': item['start_line'], 'end_line': item['end_line']}


class HumanCopilot:
    """Produce question drafts and an explicitly inconclusive review packet.

    The model is injected for notebooks. The CLI can use a configured local
    model, or deterministic questions when no model is configured.
    """
    def __init__(self, llm=None):
        self.llm = llm
        self.projects = []
        self.turns = []
        self.session = None
        self.current = None

    def start(self, resume, repos, job_description, build_results, mode):
        if mode not in ('copilot', 'ai_only'):
            raise ValueError('Unknown interview mode')
        self.projects, self.turns = [], []
        self.session = self.current = None
        if hasattr(self, 'question'):
            del self.question
        self.repos = list(repos)
        builds = {b['repo']: b['status'] for b in build_results}
        self.indexes = [build_committed_index(r['path']) for r in repos]
        self.mode = mode
        if self.llm is None and os.environ.get('AI_INTERVIEWER_MODEL'):
            from .load_model import load_local_llm
            self.llm = load_local_llm(os.environ['AI_INTERVIEWER_MODEL'],
                                      offline=os.environ.get('AI_INTERVIEWER_OFFLINE') == '1')
        projects = []
        for repo, index in zip(repos, self.indexes):
            functions = [r for r in index if r['type'] == 'function' and r.get('code')]
            refs = [code_reference(repo['name'], r) for r in functions[:1]]
            self.projects.append({'name': repo['name'], 'refs': refs})
            projects.append({
                'name': repo['name'], 'repo': repo['name'],
                'overview': f"Repository {repo['name']} contains {len(functions)} indexed Python definitions.",
                'relevance': 'Relation to the job requires human review.',
                'build_status': builds.get(repo['name'], 'unknown'), 'claims': [],
                'statements': ([{'text': 'An indexed definition is present at ' +
                                 f"{functions[0]['path']}:{functions[0]['start_line']}.",
                                 'evidence': refs}] if refs else []),
            })
        return {'summary': 'Repository index prepared. Resume claims and job fit require human review.',
                'projects': projects,
                'plan': [{'area': 'ownership', 'focus': 'Ask which parts the candidate contributed.'},
                         {'area': 'understanding', 'focus': 'Discuss a concrete implementation.'},
                         {'area': 'design_reasoning', 'focus': 'Discuss design choices and trade-offs.'},
                         {'area': 'job_fit', 'focus': 'Discuss a relevant job requirement.'}]}

    def suggest(self):
        if self.current is not None:
            return dict(self.current)
        if len(self.turns) >= 10 or not self.repos:
            return {'question': None, 'reason': 'No further repository questions available.'}
        eligible = [i for i, records in enumerate(self.indexes)
                    if any(r['type'] == 'function' and r.get('code') for r in records)]
        if not eligible:
            return {'question': None, 'reason': 'No indexed Python functions available.'}
        index = eligible[len(self.turns) % len(eligible)]
        repo = self.repos[index]['name']
        functions = [r for r in self.indexes[index] if r['type'] == 'function' and r.get('code')]
        if not functions:
            return {'question': None, 'reason': 'No indexed Python functions in this repository.'}
        item = functions[(len(self.turns) // len(eligible)) % len(functions)]
        if self.llm is not None:
            from .question_generator import suggest_question
            try:
                draft = suggest_question(self.llm, [item], [t['question'] for t in self.turns])
                question, reason = draft['question'], draft['reason']
            except ValueError:
                question = f"How does {item['name']} work in {item['path']}?"
                reason = 'Model output failed validation. This question refers to the cited definition.'
        else:
            question = f"How does {item['name']} work in {repo}?"
            reason = 'Discuss the implementation in the cited file.'
        self.current = {'question': question, 'reason': reason, 'area': 'understanding',
                        'project': repo, 'evidence': [code_reference(repo, item)]}
        return dict(self.current)

    def asked(self, question):
        if self.current is None or hasattr(self, 'question') or not isinstance(question, str) or not question.strip():
            raise ValueError('A suggestion and a nonempty question are required')
        self.question = question
        return {}

    def record(self, candidate_answer):
        if not hasattr(self, 'question') or self.current is None:
            raise ValueError('Call asked before record')
        if not isinstance(candidate_answer, str):
            raise TypeError('Answer must be text')
        quote = ' '.join(candidate_answer.split())[:160]
        self.turns.append({'question': self.question, 'answer': candidate_answer, 'quote': quote})
        del self.question
        self.current = None
        result = {'assessment': 'Answer recorded for human review.', 'follow_up': None}
        if quote:
            result['evidence'] = [{'type': 'answer', 'turn': len(self.turns), 'quote': quote}]
        return result

    def notes(self):
        unclear = [{'text': 'Authorship and skill levels require human review.', 'evidence': []}]
        for number, turn in enumerate(self.turns, 1):
            evidence = ([{'type': 'answer', 'turn': number, 'quote': turn['quote']}]
                        if turn['quote'] else [])
            unclear.append({'text': f'Turn {number} was recorded for review.', 'evidence': evidence})
        return {'verified': [], 'contradicted': [], 'unclear': unclear}

    def report(self):
        return {'verdict': 'Inconclusive', 'evidence': [],
                'summary': 'Human review required. No authorship verdict or skill level was inferred.',
                'projects': [{'name': p['name'], 'repo': p['name'], 'verdict': 'Inconclusive',
                              'evidence': p['refs']} for p in self.projects],
                'skills': {k: {'level': None, 'evidence': []} for k in
                           ('ownership', 'understanding', 'design_reasoning')},
                'job_fit': [], 'heuristics': []}

    def rank(self, job_description, reports):
        # A reviewer supplies the order explicitly. Never infer hiring rankings.
        order_file = os.getenv('AI_INTERVIEWER_REVIEWED_ORDER')
        if not order_file:
            raise ValueError('Human-reviewed candidate order is required for rank')
        order = json.loads(Path(order_file).read_text(encoding='utf-8'))
        ids = [r['candidate'] for r in reports]
        if not isinstance(order, list) or len(order) != len(ids) or set(order) != set(ids):
            raise ValueError('Reviewed order must contain each candidate exactly once')
        return {'ranking': [{'candidate': c, 'reason': 'Position supplied by human reviewer.'} for c in order]}
