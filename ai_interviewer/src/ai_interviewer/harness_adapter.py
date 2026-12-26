"""Human-led adapter for the IICPC interview protocol."""
import json
import os
from pathlib import Path

from .committed_evidence import build_committed_index
from .document_extract import extract_projects, extract_requirements
from .timed_generator import TimedGenerator


def code_reference(repo, item):
    return {'type': 'code', 'repo': repo, 'path': item['path'],
            'start_line': item['start_line'], 'end_line': item['end_line']}


class HumanCopilot:
    """Produce question drafts and an explicitly inconclusive review packet.

    The model is injected for notebooks. The CLI can use a configured local
    model, or deterministic questions when no model is configured.
    """
    def __init__(self, llm=None, prewarm=False):
        self.llm = llm
        self.prewarm = prewarm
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
        self.indexes = [build_committed_index(r['path']) for r in self.repos]
        self.mode = mode
        job_path = job_description.get('path') if isinstance(job_description, dict) else None
        job_full = Path(job_path).read_text(encoding='utf-8', errors='replace') if job_path else ''
        self.job_text = job_full[:4000]
        self.requirements = extract_requirements(job_full)
        resume_path = resume.get('text_path') if isinstance(resume, dict) else None
        resume_text = Path(resume_path).read_text(encoding='utf-8', errors='replace') if resume_path else ''
        extracted = extract_projects(resume_text, self.repos)
        if not extracted:
            extracted = [{'name': r['name'], 'repo': r['name'], 'claims': []} for r in self.repos]
        if self.llm is None and os.environ.get('AI_INTERVIEWER_MODEL'):
            from .load_model import load_local_llm
            self.llm = load_local_llm(os.environ['AI_INTERVIEWER_MODEL'],
                                      offline=os.environ.get('AI_INTERVIEWER_OFFLINE') == '1',
                                      quantize_4bit=os.environ.get('AI_INTERVIEWER_4BIT') == '1')
        self.generator = TimedGenerator(self.llm) if self.llm is not None else None
        projects = []
        indexed = {r['name']: index for r, index in zip(self.repos, self.indexes)}
        self.project_names = {}
        for project in extracted:
            name, repo = project['name'], project['repo']
            functions = [r for r in indexed.get(repo, []) if r['type'] in ('function', 'excerpt') and r.get('code')]
            refs = [code_reference(repo, r) for r in functions[:1]]
            self.projects.append({'name': name, 'repo': repo, 'refs': refs})
            if repo:
                self.project_names[repo] = name
            projects.append({
                'name': name, 'repo': repo,
                'overview': (f"Repository {repo} contains {len(functions)} indexed source excerpts or definitions."
                             if repo else 'Listed in the resume; no repository URL matched.'),
                'relevance': 'Relation to the job requires human review.',
                'build_status': builds.get(repo, 'unknown'),
                'claims': [{'claim': c['claim'], 'status': 'unverifiable',
                            'evidence': [{'type': 'resume', 'quote': c['quote']}]}
                           for c in project['claims']],
                'statements': ([{'text': 'An indexed definition is present at ' +
                                 f"{functions[0]['path']}:{functions[0]['start_line']}.",
                                 'evidence': refs}] if refs else []),
            })
        brief = {'summary': 'Repository index prepared. Resume claims and job fit require human review.',
                'projects': projects,
                'plan': [{'area': 'ownership', 'focus': 'Ask which parts the candidate contributed.'},
                         {'area': 'understanding', 'focus': 'Discuss a concrete implementation.'},
                         {'area': 'design_reasoning', 'focus': 'Discuss design choices and trade-offs.'},
                         {'area': 'job_fit', 'focus': 'Discuss a relevant job requirement.'}]}
        # The protocol gives start a longer budget than suggest. Optionally
        # prepare the opening question here for slower CPU installations.
        if self.llm is not None and (self.prewarm or os.environ.get('AI_INTERVIEWER_PREWARM') == '1'):
            timed = self.generator
            try:
                self.generator = self.llm
                self.suggest()
            finally:
                self.generator = timed
        return brief

    def suggest(self):
        if self.current is not None:
            return dict(self.current)
        if len(self.turns) >= 10 or not self.repos:
            return {'question': None, 'reason': 'No further repository questions available.'}
        eligible = [i for i, records in enumerate(self.indexes)
                    if any(r['type'] in ('function', 'excerpt') and r.get('code') for r in records)]
        if not eligible:
            return {'question': None, 'reason': 'No indexed source excerpts available. Check the committed main branch and supported file types.'}
        round_number = len(self.turns) // 2 if self.mode == 'copilot' else len(self.turns)
        index = eligible[round_number % len(eligible)]
        repo = self.repos[index]['name']
        functions = [r for r in self.indexes[index] if r['type'] in ('function', 'excerpt') and r.get('code')]
        if not functions:
            return {'question': None, 'reason': 'No indexed source excerpts in this repository.'}
        item = functions[(round_number // len(eligible)) % len(functions)]
        areas = ('ownership', 'understanding', 'design_reasoning', 'job_fit')
        area = areas[round_number % len(areas)]
        context = {'job_description': self.job_text} if area == 'job_fit' and self.job_text else None
        if area == 'job_fit' and not self.job_text:
            area = 'understanding'
        if self.mode == 'copilot' and len(self.turns) % 2 == 1:
            last = self.turns[-1]
            if last.get('source') and last['answer'].strip():
                item = last['source']
                index = last['repo_index']
                repo = self.repos[index]['name']
                context = {'question': last['question'][:500], 'answer': last['answer'][:1200]}
                area = 'understanding'
        if self.llm is not None:
            from .question_generator import suggest_question
            try:
                draft = suggest_question(self.generator, [item], [t['question'] for t in self.turns],
                                         context=context, area=area)
                question, reason = draft['question'], draft['reason']
            except ValueError:
                question = f"How does {item['name']} work in {item['path']}?"
                reason = 'Model output failed validation. This question refers to the cited definition.'
            except TimeoutError:
                question = f"How does {item['name']} work in {item['path']}?"
                reason = 'Model exceeded the time budget. This question refers to the cited definition.'
        else:
            if context and 'answer' in context:
                question = f"Could you expand on the behavior of {item['name']} in {item['path']}?"
            elif area == 'ownership':
                question = f"What was your contribution to {item['name']} in {repo}?"
            elif area == 'design_reasoning':
                question = f"What design trade-offs do you see in {item['name']}?"
            elif area == 'job_fit':
                question = f"Which job requirement, if any, relates to {item['name']} and how?"
            else:
                question = f"How does {item['name']} work in {repo}?"
            reason = 'Discuss the cited implementation with the interviewer.'
        self._current_source, self._current_index = item, index
        self.current = {'question': question, 'reason': ' '.join(reason.split()), 'area': area,
                        'evidence': [code_reference(repo, item)]}
        if repo in self.project_names:
            self.current['project'] = self.project_names[repo]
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
        matched = ' '.join(self.question.split()) == self.current['question']
        self.turns.append({'question': self.question, 'answer': candidate_answer, 'quote': quote,
                           'source': self._current_source if matched else None,
                           'repo_index': self._current_index})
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
                'projects': [{'name': p['name'], 'repo': p['repo'], 'verdict': 'Inconclusive',
                              'evidence': p['refs']} for p in self.projects],
                'skills': {k: {'level': None, 'evidence': []} for k in
                           ('ownership', 'understanding', 'design_reasoning')},
                'job_fit': [{'requirement': r['requirement'], 'level': None,
                             'evidence': [{'type': 'job_description', 'quote': r['quote']}]}
                            for r in self.requirements], 'heuristics': []}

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
