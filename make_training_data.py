"""Original synthetic examples for question drafting. No candidate data is used."""
import json
from pathlib import Path

examples = [
 ('sum_values', 'def sum_values(a, b):\n    return a + b', 'understanding', 'How does sum_values combine its inputs?'),
 ('first_item', 'def first_item(items):\n    return items[0] if items else None', 'design_reasoning', 'Why does first_item return None for an empty list?'),
 ('count_words', 'def count_words(words):\n    counts = {}\n    for word in words:\n        counts[word] = counts.get(word, 0) + 1\n    return counts', 'understanding', 'How does count_words update the count for a repeated word?'),
 ('join_names', 'def join_names(names):\n    return ", ".join(names)', 'ownership', 'Which part of join_names did you implement?'),
 ('read_rows', 'def read_rows(path):\n    with open(path) as f:\n        return [line.strip() for line in f]', 'design_reasoning', 'Why does read_rows strip each line?'),
 ('sort_scores', 'def sort_scores(scores):\n    return sorted(scores, reverse=True)', 'understanding', 'What order does sort_scores return and why?'),
 ('total_price', 'def total_price(prices):\n    return sum(prices)', 'job_fit', 'How does total_price aggregate the supplied prices?'),
 ('find_label', 'def find_label(labels, target):\n    for i, label in enumerate(labels):\n        if label == target:\n            return i\n    return -1', 'understanding', 'When does find_label return minus one?'),
 ('unique_ids', 'def unique_ids(ids):\n    return list(dict.fromkeys(ids))', 'design_reasoning', 'Why does unique_ids use a dictionary to remove duplicates?'),
 ('format_date', 'def format_date(year, month):\n    return f"{year}-{month:02d}"', 'ownership', 'What did you contribute to format_date?'),
 ('mean_score', 'def mean_score(scores):\n    return sum(scores) / len(scores) if scores else 0', 'design_reasoning', 'Why does mean_score return zero when there are no scores?'),
 ('make_rows', 'def make_rows(values):\n    return [{"value": x} for x in values]', 'job_fit', 'How does make_rows transform each value into a record?'),
 ('prefix_names', 'func prefixNames(names []string) []string {\n out := []string{}\n for _, n := range names { out = append(out, "x-" + n) }\n return out\n}', 'understanding', 'How does prefixNames construct its output slice?'),
 ('doubleValues', 'function doubleValues(xs) {\n return xs.map(x => x * 2);\n}', 'understanding', 'How does doubleValues transform each element?'),
 ('lastIndex', 'function lastIndex(xs) {\n return xs.length - 1;\n}', 'design_reasoning', 'What does lastIndex return for an empty array?'),
 ('clip', 'def clip(value, low, high):\n    return max(low, min(value, high))', 'understanding', 'How does clip keep a value within the bounds?'),
]
validation = [
 ('split_lines', 'def split_lines(text):\n    return text.splitlines()', 'understanding', 'How does split_lines separate the input text?'),
 ('recent', 'def recent(items, limit):\n    return items[-limit:] if limit else []', 'design_reasoning', 'Why does recent handle a zero limit separately?'),
 ('group_names', 'def group_names(names):\n    groups = {}\n    for name in names:\n        groups.setdefault(name[0], []).append(name)\n    return groups', 'understanding', 'How does group_names choose each group?'),
 ('make_labels', 'function makeLabels(xs) {\n return xs.filter(x => x.length > 0);\n}', 'ownership', 'Which part of makeLabels did you contribute?'),
]

if __name__ == '__main__':
    for split, rows in [('train', examples), ('validation', validation)]:
        path = Path(__file__).parent / 'training_data' / (split + '.jsonl')
        path.parent.mkdir(exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            for name, code, area, question in rows:
                f.write(json.dumps(dict(name=name, code=code, area=area, question=question)) + '\n')
