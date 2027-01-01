import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.retriever import (BM25, rank_claims, rank_excerpts, rank_records,
                                      requirements_query, tokenize)


class RetrieverTests(unittest.TestCase):
    def test_tokenize_splits_camel_and_snake_and_drops_stopwords(self):
        self.assertEqual(tokenize('parsePort_value in the cache'),
                         ['parse', 'port', 'value', 'cache'])

    def test_bm25_ranks_relevant_document_first(self):
        documents = [
            'def render(color):\n    return color',
            'def query_users(db):\n    return db.execute("SELECT * FROM users JOIN orders")',
            'def add(a, b):\n    return a + b',
        ]
        index = BM25(documents)
        ranked = index.rank('strong SQL query skills')
        self.assertEqual(ranked[0][0], 1)
        self.assertGreater(ranked[0][1], 0)
        self.assertEqual(len(index.rank('query', limit=2)), 2)

    def test_bm25_ties_keep_original_order_and_validate_inputs(self):
        index = BM25(['alpha beta', 'alpha beta'])
        self.assertEqual([i for i, _ in index.rank('alpha')], [0, 1])
        with self.assertRaises(ValueError):
            index.rank('alpha', limit=0)
        with self.assertRaises(ValueError):
            BM25([], k1=0)
        with self.assertRaises(ValueError):
            BM25([], b=2)
        with self.assertRaises(IndexError):
            index.score('alpha', 5)
        self.assertEqual(BM25([]).rank('alpha'), [])

    def test_rank_excerpts_and_claims_against_requirements(self):
        requirements = [{'requirement': 'Strong SQL query skills', 'quote': '- Strong SQL query skills'}]
        records = [
            {'type': 'excerpt', 'path': 'ui.js', 'name': 'render', 'language': 'JavaScript',
             'code': 'function render(color) { return color; }'},
            {'type': 'function', 'path': 'db.py', 'name': 'query_users', 'language': 'Python',
             'code': 'def query_users(db):\n    return db.execute("SELECT * FROM users")'},
            {'type': 'file', 'path': 'db.py', 'lines': 2},
        ]
        ranked = rank_excerpts(records, requirements, limit=1)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][0]['name'], 'query_users')
        claims = [
            {'skill': 'CSS/HTML', 'claim': '- Built responsive CSS layouts'},
            {'skill': 'SQL', 'claim': '- Wrote SQL reports with joins'},
        ]
        self.assertEqual(rank_claims(claims, requirements)[0][0]['skill'], 'SQL')
        self.assertEqual(requirements_query(requirements), 'Strong SQL query skills')
        self.assertEqual(requirements_query('plain text'), 'plain text')

    def test_rank_records_handles_strings_and_validation(self):
        ranked = rank_records('cache invalidation', ['unrelated text', 'cache invalidation strategy'])
        self.assertEqual(ranked[0][0], 'cache invalidation strategy')
        with self.assertRaises(ValueError):
            rank_records('x', ['x'], limit=-1)


if __name__ == '__main__':
    unittest.main()
