import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.document_extract import (extract_projects, extract_requirements,
                                             find_skill_gaps)
from ai_interviewer.question_generator import parse_model_json


class DocumentTests(unittest.TestCase):
    def test_activities_do_not_become_projects(self):
        text = 'PROJECTS\nNotes\n- Built a tool.\nACTIVITIES\n- Joined a club.\n'
        projects = extract_projects(text, [])
        self.assertEqual([p['name'] for p in projects], ['Notes'])
        self.assertEqual(len(projects[0]['claims']), 1)

    def test_model_json_fence(self):
        self.assertEqual(parse_model_json('```json\n{"question":"Q"}\n```'), {'question': 'Q'})
        with self.assertRaises(ValueError):
            parse_model_json('Here is JSON: {"question":"Q"}')
        with self.assertRaises(ValueError):
            parse_model_json('[]')

    def test_linked_and_unlinked_projects(self):
        text = '''Projects
Notes - Personal app
https://example.com/me/notes
- Built a note editor.
Other
- Wrote a parser.
Skills
- Python
'''
        projects = extract_projects(text, [{'name': 'notes', 'url': 'https://example.com/me/notes.git'}])
        self.assertEqual([p['repo'] for p in projects], ['notes', None])
        self.assertEqual(projects[0]['claims'][0]['quote'], '- Built a note editor.')
        self.assertEqual(projects[1]['claims'][0]['claim'], 'Wrote a parser.')

    def test_requirements_stop_at_next_section(self):
        text = '# Role\n- Company fact\n## Requirements\n- Know SQL\n  and joins.\n## Benefits\n- Lunch\n'
        result = extract_requirements(text)
        self.assertEqual(result, [{'requirement': 'Know SQL and joins.', 'quote': '- Know SQL and joins.'}])

    def test_markdown_project_headings_and_links(self):
        text = '## Projects\n### Notes\n[Source](https://example.com/notes)\n- Built a tool.\n## Skills\n- Python'
        projects = extract_projects(text, [{'name': 'notes', 'url': 'https://example.com/notes'}])
        self.assertEqual(len(projects), 1)
        self.assertEqual(projects[0]['repo'], 'notes')
        self.assertEqual(projects[0]['name'], 'Notes')

    def test_no_invented_sections(self):
        self.assertEqual(extract_projects('Skills\n- Python', []), [])
        self.assertEqual(extract_requirements('About us\n- A company'), [])

    def test_skill_gaps_are_missing_or_thin_and_cite_verbatim_quotes(self):
        resume = ('Skills\n- Python\n- Go\n- SQL\nProjects\nNotes\n'
                  '- Built a CLI in Python.\n')
        requirements = extract_requirements('## Requirements\n- Strong SQL skills\n- Go services\n')
        records = [
            {'type': 'function', 'language': 'Python', 'path': 'notes.py', 'name': 'add',
             'code': 'def add(a, b):\n    return a + b'},
            {'type': 'function', 'language': 'Python', 'path': 'parse.py', 'name': 'parse',
             'code': 'def parse(x):\n    return x.strip()'},
        ]
        gaps = find_skill_gaps(resume, requirements, records)
        by_skill = {gap['skill']: gap for gap in gaps}
        self.assertIn('Go', by_skill)
        self.assertIn('SQL', by_skill)
        self.assertNotIn('Python', by_skill)
        self.assertEqual(by_skill['Go']['status'], 'missing')
        self.assertEqual(by_skill['Go']['requirement'], 'Go services')
        self.assertEqual(by_skill['Go']['claim'], '- Go')
        self.assertEqual(by_skill['Go']['requirement_quote'], '- Go services')
        self.assertEqual(by_skill['SQL']['status'], 'missing')
        self.assertEqual(gaps[0]['requirement'] is not None, True)

    def test_single_excerpt_skill_is_thin(self):
        resume = '- Built a tool in Python.\n'
        records = [{'type': 'function', 'language': 'Python', 'path': 'one.py', 'name': 'f',
                    'code': 'def f():\n    return 1'}]
        gaps = find_skill_gaps(resume, [], records)
        self.assertEqual(gaps[0]['skill'], 'Python')
        self.assertEqual(gaps[0]['status'], 'thin')
        self.assertIsNone(gaps[0]['requirement'])

    def test_language_skill_markers_do_not_cross_match(self):
        resume = 'Skills\n- Python\n- Java\n- Go\nProjects\nTool\n- Built a JS app.\n'
        records = [
            {'type': 'function', 'language': 'JavaScript', 'path': 'app.js', 'name': 'load',
             'code': 'import React from "react";\nconst load = x => x;'},
            {'type': 'function', 'language': 'Python', 'path': 'models.py', 'name': 'Model',
             'code': 'class Model:\n    pass'},
        ]
        gaps = {gap['skill']: gap for gap in find_skill_gaps(resume, [], records)}
        self.assertEqual(gaps['Python']['status'], 'thin')
        self.assertEqual(gaps['Java']['status'], 'missing')
        self.assertEqual(gaps['Go']['status'], 'missing')
