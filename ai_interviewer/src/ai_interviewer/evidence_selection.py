"""Select source excerpts for a topic using deterministic word overlap."""
import re


def select_evidence(records, topic='', limit=4):
    """Return up to limit function records, with stable ordering on ties.

    This is a retrieval aid for the interviewer, not a candidate score.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('limit must be a positive integer')
    words = set(re.findall(r'[a-z0-9]+', topic.casefold().replace('_', ' ')))
    candidates = [r for r in records if r.get('type') in ('function', 'excerpt') and r.get('code')]

    def relevance(record):
        text = ' '.join(str(record.get(k, '')) for k in ('path', 'name', 'code'))
        tokens = set(re.findall(r'[a-z0-9]+', text.casefold().replace('_', ' ')))
        return len(words & tokens)

    return sorted(candidates, key=relevance, reverse=True)[:limit]
