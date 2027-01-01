"""Lightweight stdlib BM25 retrieval for interview evidence.

Ranking is a deterministic aid for question selection, not a candidate score.
No third-party dependencies are used.
"""
from collections import Counter
import math
import re

STOPWORDS = frozenset("""
a an and are as at be by for from has have how in into is it its of on or that
the their this to was were what when where which who why will with your you
""".split())
_WORD = re.compile(r'[A-Za-z0-9]+')
_CAMEL = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')


def tokenize(text):
    """Split camelCase, snake_case, and punctuation into lowercase terms."""
    if not isinstance(text, str):
        return []
    spaced = _CAMEL.sub(' ', text)
    tokens = []
    for raw in _WORD.findall(spaced):
        term = raw.casefold()
        if len(term) < 2 or term in STOPWORDS:
            continue
        tokens.append(term)
    return tokens


class BM25:
    """Okapi BM25 over a small in-memory document collection."""

    def __init__(self, documents, k1=1.5, b=0.75):
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
            raise ValueError('k1 must be a positive number')
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('b must be a number from 0 to 1')
        self.k1, self.b = float(k1), float(b)
        self.documents = [tokenize(document) if isinstance(document, str) else list(document)
                          for document in documents]
        self.count = len(self.documents)
        self.lengths = [len(document) for document in self.documents]
        self.avg_length = sum(self.lengths) / self.count if self.count else 0.0
        document_frequency = Counter()
        for document in self.documents:
            document_frequency.update(set(document))
        self.idf = {term: math.log(1 + (self.count - frequency + 0.5) / (frequency + 0.5))
                    for term, frequency in document_frequency.items()}

    def score(self, query, index):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < self.count:
            raise IndexError('document index out of range')
        document = self.documents[index]
        if not document:
            return 0.0
        query_terms = Counter(tokenize(query) if isinstance(query, str) else list(query))
        frequencies = Counter(document)
        average = self.avg_length or 1.0
        length_norm = 1 - self.b + self.b * len(document) / average
        total = 0.0
        for term, weight in query_terms.items():
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            idf = self.idf.get(term, 0.0)
            total += (weight * idf * frequency * (self.k1 + 1) /
                      (frequency + self.k1 * length_norm))
        return total

    def rank(self, query, limit=None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError('limit must be a positive integer')
        scores = [self.score(query, i) for i in range(self.count)]
        order = sorted(range(self.count), key=lambda i: (-scores[i], i))
        if limit is not None:
            order = order[:limit]
        return [(i, scores[i]) for i in order]


def requirements_query(requirements):
    """Flatten JD requirements (dicts or strings) into one query string."""
    if isinstance(requirements, str):
        return requirements
    parts = []
    for requirement in requirements or ():
        if isinstance(requirement, dict):
            parts.append(str(requirement.get('requirement') or requirement.get('quote') or ''))
        elif isinstance(requirement, str):
            parts.append(requirement)
    return ' '.join(part for part in parts if part)


def _record_text(record, fields):
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        return ' '.join(str(record.get(field, '') or '') for field in fields)
    return str(record or '')


def rank_records(query, records, fields=('text',), limit=None, k1=1.5, b=0.75):
    """Return (record, score) pairs sorted by BM25 with stable tie ordering."""
    items = list(records)
    index = BM25([_record_text(record, fields) for record in items], k1=k1, b=b)
    return [(items[i], score) for i, score in index.rank(query, limit=limit)]


def rank_excerpts(records, requirements, limit=None):
    """Rank committed code excerpts against job-description requirements."""
    excerpts = [record for record in (records or ())
                if isinstance(record, dict) and record.get('code')]
    return rank_records(requirements_query(requirements), excerpts,
                        fields=('name', 'path', 'language', 'code'), limit=limit)


def rank_claims(claims, requirements, limit=None):
    """Rank resume claims against job-description requirements."""
    items = [claim for claim in (claims or ()) if isinstance(claim, (dict, str))]
    return rank_records(requirements_query(requirements), items,
                        fields=('skill', 'claim', 'quote'), limit=limit)
