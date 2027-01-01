"""Human-led adapter for the IICPC interview protocol."""
import json
import os
from pathlib import Path
import re

from .assessment import behavior, check_answer, rank_reports, requirement_matches
from .committed_evidence import build_committed_index
from .document_extract import (extract_projects, extract_requirements, find_skill_gaps,
                               gap_evidence)
from .retriever import BM25, rank_claims, requirements_query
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
        self.gaps = []

    def start(self, resume, repos, job_description, build_results, mode):
        if mode not in ('copilot', 'ai_only'):
            raise ValueError('Unknown interview mode')
        self.projects, self.turns = [], []
        self.session = self.current = None
        self.gaps = []
        if hasattr(self, 'question'):
            del self.question
        self.repos = list(repos)
        builds = {b.get('repo'): b.get('status', 'unknown')
                  for b in build_results if isinstance(b, dict)}
        self.indexes = []
        for repo in self.repos:
            try:
                self.indexes.append(build_committed_index(repo.get('path') if isinstance(repo, dict) else None))
            except (OSError, TypeError, ValueError):
                self.indexes.append([])
        self.mode = mode
        job_path = job_description.get('path') if isinstance(job_description, dict) else None
        job_full = Path(job_path).read_text(encoding='utf-8', errors='replace') if job_path else ''
        self.job_text = job_full[:4000]
        self.requirements = extract_requirements(job_full)
        resume_path = resume.get('text_path') if isinstance(resume, dict) else None
        resume_text = Path(resume_path).read_text(encoding='utf-8', errors='replace') if resume_path else ''
        records = [record for index in self.indexes for record in index]
        self.gaps = find_skill_gaps(resume_text, self.requirements, records)
        if self.gaps:
            claim_scores = {(claim.get('skill'), claim.get('claim')): score
                            for claim, score in rank_claims(
                                [{'skill': gap['skill'], 'claim': gap['claim']} for gap in self.gaps],
                                self.requirements)}
            self.gaps.sort(key=lambda gap: (
                gap['requirement'] is None,
                gap['status'] != 'missing',
                -claim_scores.get((gap['skill'], gap['claim']), 0.0)))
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
        gap_skills = list(dict.fromkeys(gap['skill'] for gap in self.gaps))
        summary = 'Repository index prepared. Resume claims and job fit require human review.'
        if gap_skills:
            summary += ' Resume-to-code gaps to probe: ' + ', '.join(gap_skills[:4]) + '.'
        job_focus = ('Probe resume-to-code gaps for ' + ', '.join(gap_skills[:4]) + '.'
                     if gap_skills else 'Discuss a relevant job requirement.')
        brief = {'summary': summary,
                'projects': projects,
                'plan': [{'area': 'ownership', 'focus': 'Ask which specific parts the candidate designed or wrote.'},
                         {'area': 'understanding', 'focus': 'Probe behavior, invariants, and edge cases in the cited code.'},
                         {'area': 'design_reasoning', 'focus': 'Discuss design trade-offs, alternatives, and failure modes.'},
                         {'area': 'job_fit', 'focus': job_focus}]}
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

    def _requirements_query(self):
        return requirements_query(self.requirements) or self.job_text

    def _all_functions(self):
        return [(index, record) for index, records in enumerate(self.indexes)
                for record in records
                if record.get('type') in ('function', 'excerpt') and record.get('code')]

    def _ranked_functions(self, query):
        functions = self._all_functions()
        if not functions or not isinstance(query, str) or not query.strip():
            return []
        documents = [' '.join(str(record.get(key, '') or '') for key in
                              ('name', 'path', 'language', 'code'))
                     for _, record in functions]
        return [(functions[i][0], functions[i][1], score)
                for i, score in BM25(documents).rank(query) if score > 0]

    def _retrieve_function(self, query, area):
        ranked = self._ranked_functions(query)
        if not ranked:
            return None
        for index, record, score in ranked:
            if not any(turn.get('source') == record for turn in self.turns):
                return index, record, score
        offset = sum(1 for turn in self.turns if turn.get('area') == area)
        return ranked[offset % len(ranked)]

    def _requirement_function(self, query, preferred):
        candidates = list(self._ranked_functions(query))
        if preferred is not None and not any(record is preferred[1] for _, record, _ in candidates):
            candidates.append(preferred)
        for index, record in self._all_functions():
            if not any(record is existing for _, existing, _ in candidates):
                candidates.append((index, record, 0.0))
        for index, record, score in candidates:
            fact = behavior(record)
            if fact and any(requirement_matches(fact['label'], required['requirement'])
                            for required in self.requirements):
                return index, record, score
        return preferred

    def suggest(self):
        if self.current is not None:
            return dict(self.current)
        if len(self.turns) >= 10 or not self.repos:
            return {'question': None, 'reason': 'No further repository questions available.'}
        eligible = [i for i, records in enumerate(self.indexes)
                    if any(r['type'] in ('function', 'excerpt') and r.get('code') for r in records)]
        if not eligible:
            return {'question': None, 'reason': 'No indexed source excerpts available. Check the committed main branch and supported file types.'}
        if self.mode == 'ai_only' and len(self.turns) >= 8:
            return {'question': None, 'reason': 'Planned evidence coverage completed.'}
        round_number = len(self.turns) // 2 if self.mode == 'copilot' else len(self.turns)
        index = eligible[round_number % len(eligible)]
        repo = self.repos[index]['name']
        functions = [r for r in self.indexes[index] if r['type'] in ('function', 'excerpt') and r.get('code')]
        if self.mode == 'ai_only':
            functions.sort(key=lambda r: behavior(r) is None)
        if not functions:
            return {'question': None, 'reason': 'No indexed source excerpts in this repository.'}
        item = functions[(round_number // len(eligible)) % len(functions)]
        areas = ('ownership', 'understanding', 'design_reasoning', 'job_fit')
        area = areas[round_number % len(areas)]
        context = None
        if area == 'job_fit' and not self.job_text:
            area = 'understanding'
        followup = False
        if self.mode == 'copilot' and len(self.turns) % 2 == 1:
            last = self.turns[-1]
            if last.get('source') and last['answer'].strip():
                item = last['source']
                index = last['repo_index']
                repo = self.repos[index]['name']
                context = {'question': last['question'][:500], 'answer': last['answer'][:1200]}
                area = 'understanding'
                followup = True
        gap = None
        query = self._requirements_query()
        if not followup:
            if area == 'job_fit':
                if self.gaps:
                    prior_fit = sum(1 for turn in self.turns if turn.get('area') == 'job_fit')
                    gap = self.gaps[prior_fit % len(self.gaps)]
                    gap_query = ' '.join(part for part in
                                         (gap.get('requirement'), gap['skill'], gap['claim']) if part)
                    picked = self._retrieve_function(gap_query, area)
                    if picked is not None:
                        index, item, _ = picked
                        repo = self.repos[index]['name']
                    context = {'job_description': self.job_text,
                               'gap': {'skill': gap['skill'], 'resume_claim': gap['claim'],
                                       'requirement': gap['requirement'], 'code_status': gap['status']}}
                else:
                    context = {'job_description': self.job_text} if self.job_text else None
                    picked = self._retrieve_function(query, area)
                    if self.mode == 'ai_only':
                        picked = self._requirement_function(query, picked)
                    if picked is not None:
                        index, item, _ = picked
                        repo = self.repos[index]['name']
            elif self.mode == 'ai_only' and area == 'understanding' and behavior(item) is not None:
                pass
            else:
                picked = self._retrieve_function(query, area)
                if picked is not None:
                    index, item, _ = picked
                    repo = self.repos[index]['name']
        checkable = gap is None and self.mode == 'ai_only' and (
            area == 'understanding' or area == 'job_fit' and behavior(item) and
            any(requirement_matches(behavior(item)['label'], r['requirement'])
                for r in self.requirements)) and behavior(item) is not None
        if checkable:
            fact = behavior(item)
            if fact.get('topic'):
                suffix = ' in relation to the job requirement' if area == 'job_fit' else ''
                question = f"How does {item['name']} handle {fact['topic']}{suffix}?"
                reason = 'Explain the cited data operation.'
            else:
                question = f"What operation is used in the returned expression of {item['name']}?"
                reason = 'Explain the specific returned expression in the cited function.'
        elif gap is not None:
            requirement = (gap.get('requirement') or '').strip().rstrip('.')
            clause = f" while the role requires: {requirement}" if requirement else ''
            detail = 'little' if gap['status'] == 'thin' else 'no'
            gap_question = (f"Your resume claims {gap['skill']} experience{clause}, but committed {repo} "
                            f"code shows {detail} {gap['skill']} use. What concrete work in {item['name']} "
                            f"best demonstrates your {gap['skill']} ability?")
            gap_reason = f"Probe resume-to-code gap for {gap['skill']} against the requirement."
            if self.llm is not None:
                from .question_generator import suggest_question
                try:
                    draft = suggest_question(self.generator, [item], [t['question'] for t in self.turns],
                                             context=context, area=area)
                    if draft.get('fallback'):
                        question, reason = gap_question, gap_reason
                    else:
                        question, reason = draft['question'], draft['reason']
                except ValueError:
                    question, reason = gap_question, gap_reason
                except TimeoutError:
                    question, reason = gap_question, gap_reason
            else:
                question, reason = gap_question, gap_reason
        elif self.llm is not None:
            from .question_generator import suggest_question
            fallback = (f"What behavior or edge case does {item['name']} in {item['path']} handle, and why?"
                        if area != 'ownership' else
                        f"Which specific parts of {item['name']} in {item['path']} did you design or write?")
            try:
                draft = suggest_question(self.generator, [item], [t['question'] for t in self.turns],
                                         context=context, area=area)
                question, reason = draft['question'], draft['reason']
            except ValueError:
                question = fallback
                reason = 'Model output failed validation. This question refers to the cited definition.'
            except TimeoutError:
                question = fallback
                reason = 'Model exceeded the time budget. This question refers to the cited definition.'
        else:
            if context and 'answer' in context:
                question = (f"How would you extend the approach in {item['name']} to a new edge case, "
                            'and what would change?')
            elif area == 'ownership':
                question = f"Which specific parts of {item['name']} in {repo} did you design or write?"
            elif area == 'design_reasoning':
                question = (f"What trade-off does {item['name']} make, and what alternative would you consider?")
            elif area == 'job_fit':
                question = (f"How does {item['name']} demonstrate the job requirements, and where are its limits?")
            else:
                question = (f"What behavior or edge case does {item['name']} handle, and why does it matter?")
            reason = 'Discuss the cited implementation with the interviewer.'
        if self.mode == 'ai_only' and ' '.join(question.split()).casefold() in {
                ' '.join(t['question'].split()).casefold() for t in self.turns}:
            return {'question': None, 'reason': 'No new distinct question is available in the plan.'}
        self._current_source, self._current_index = item, index
        self._current_area, self._current_checkable = area, checkable
        self._current_gap = gap
        evidence = [code_reference(repo, item)]
        if gap is not None:
            evidence.extend(gap_evidence(gap))
        self.current = {'question': ' '.join(question.split()), 'reason': ' '.join(reason.split()),
                        'area': area, 'evidence': evidence}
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
        fact = (check_answer(self._current_source, candidate_answer)
                if self._current_checkable and matched else None)
        self.turns.append({'question': self.question, 'answer': candidate_answer,
                           'quote': fact['quote'] if fact else quote, 'area': self._current_area,
                           'checked': bool(fact), 'fact_label': fact['label'] if fact else None,
                           'source': self._current_source if matched else None,
                           'repo_index': self._current_index})
        del self.question
        self.current = None
        result = {'assessment': ('The described operation matches the cited expression.' if fact else
                                 'Answer recorded; the available checks do not establish the claim.'), 'follow_up': None}
        if quote:
            result['evidence'] = [{'type': 'answer', 'turn': len(self.turns), 'quote': quote}]
        return result

    def notes(self):
        unclear = [{'text': 'Authorship and skill levels require human review.', 'evidence': []}]
        for gap in self.gaps:
            unclear.append({'text': (f"Resume claims {gap['skill']}, but committed code is "
                                     f"{gap['status']} for that skill; probe with the candidate."),
                            'evidence': gap_evidence(gap)})
        verified = []
        for number, turn in enumerate(self.turns, 1):
            evidence = ([{'type': 'answer', 'turn': number, 'quote': turn['quote']}]
                        if turn['quote'] else [])
            if turn['checked']:
                repo = self.repos[turn['repo_index']]['name']
                evidence.append(code_reference(repo, turn['source']))
                verified.append({'text': f'Turn {number} describes a cited code operation.', 'evidence': evidence})
            else:
                unclear.append({'text': f'Turn {number} was recorded for review.', 'evidence': evidence})
        return {'verified': verified, 'contradicted': [], 'unclear': unclear}

    def report(self):
        checked = []
        python_checked = []
        for number, turn in enumerate(self.turns, 1):
            if turn['checked']:
                repo = self.repos[turn['repo_index']]['name']
                pair = [{'type': 'answer', 'turn': number, 'quote': turn['quote']},
                        code_reference(repo, turn['source'])]
                checked.extend(pair)
                if turn['source']['type'] == 'function' and turn['fact_label'] in (
                        'add', 'subtract', 'multiply', 'divide', 'floor divide', 'remainder'):
                    python_checked.extend(pair)
        fit = []
        for requirement in self.requirements:
            evidence = [{'type': 'job_description', 'quote': requirement['quote']}]
            for gap in self.gaps:
                if gap.get('requirement') == requirement['requirement'] and gap.get('claim'):
                    evidence.append({'type': 'resume', 'quote': gap['claim']})
                    break
            level = None
            # Only explicit Python arithmetic requirements are covered by this check.
            if python_checked and re.search(r'\bpython\b', requirement['requirement'], re.I) and re.search(
                    r'\b(arithmetic|calculations?|sums?)\b', requirement['requirement'], re.I):
                level = 2
                evidence.extend(python_checked[:2])
            text = requirement['requirement']
            if level is None:
                for number, turn in enumerate(self.turns, 1):
                    if not turn['checked'] or not requirement_matches(turn.get('fact_label'), text):
                        continue
                    repo = self.repos[turn['repo_index']]['name']
                    level = 2
                    evidence.extend([{'type': 'answer', 'turn': number, 'quote': turn['quote']},
                                     code_reference(repo, turn['source'])])
                    break
            fit.append({'requirement': requirement['requirement'], 'level': level, 'evidence': evidence})
        return {'verdict': 'Inconclusive', 'evidence': [],
                'summary': ('Authorship remains inconclusive. ' +
                            ('A cited operation was explained; other skills and requirements remain unassessed.'
                             if checked else 'No supported operation was established; skill levels remain unknown.')),
                'projects': [{'name': p['name'], 'repo': p['repo'], 'verdict': 'Inconclusive',
                              'evidence': p['refs']} for p in self.projects],
                'skills': {'ownership': {'level': None, 'evidence': []},
                           'understanding': {'level': 2 if checked else None, 'evidence': checked[:4]},
                           'design_reasoning': {'level': None, 'evidence': []}},
                'job_fit': fit, 'heuristics': []}

    def rank(self, job_description, reports):
        # An optional human-reviewed order overrides the contest evidence rubric.
        order_file = os.getenv('AI_INTERVIEWER_REVIEWED_ORDER')
        if not order_file:
            return rank_reports(reports)
        order = json.loads(Path(order_file).read_text(encoding='utf-8'))
        ids = [r['candidate'] for r in reports]
        if not isinstance(order, list) or len(order) != len(ids) or set(order) != set(ids):
            raise ValueError('Reviewed order must contain each candidate exactly once')
        return {'ranking': [{'candidate': c, 'reason': 'Position supplied by human reviewer.'} for c in order]}
