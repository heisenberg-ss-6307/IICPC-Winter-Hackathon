"""Conservative, reproducible evidence checks for the contest prototype.

Only simple source behaviors are supported. Missing matches remain unknown.
"""
import ast
import re
import textwrap

OPERATIONS = {
    ast.Add: ('add', r'\b(add\w*|sum\w*|plus|together)\b|\+'),
    ast.Sub: ('subtract', r'\b(subtract\w*|minus|difference|deduct\w*)\b|(?<!\w)-(?!\w)'),
    ast.Mult: ('multiply', r'\b(multiply\w*|product|times|multiplied)\b|\*'),
    ast.Div: ('divide', r'\b(divid\w*|quotient|ratio)\b|/'),
    ast.FloorDiv: ('floor divide', r'\b(floor\w*|integer division|round\w* down)\b|//'),
    ast.Mod: ('remainder', r'\b(remainder|modulo|modulus)\b|%'),
}
CALLS = {
    'len': r'\b(length|count|number of (items|elements|entries)|size)\b',
    'sum': r'\b(sum\w*|add\w*|total\w*)\b',
    'max': r'\b(max\w*|largest|greatest|highest)\b',
    'min': r'\b(min\w*|smallest|least|lowest)\b',
    'sorted': r'\b(sort\w*|order\w*|arrang\w*)\b',
    'split': r'\b(split\w*|separat\w*|divid\w*)\b',
    'strip': r'\b(strip\w*|trim\w*|remov\w*\s+whitespace)\b',
    'lower': r'\b(lower\w*|lowercase)\b',
    'upper': r'\b(upper\w*|uppercase)\b',
    'loads': r'\b(pars\w*|deserializ\w*|decod\w*)\b',
    'dumps': r'\b(serializ\w*|encod\w*|json string)\b',
}


def expression_behavior(item):
    """Return a checkable operation for a simple returned expression, if supported."""
    code = textwrap.dedent(item.get('code', ''))
    if item.get('language') not in (None, 'Python'):
        # Only an explicit returned binary expression is supported in other languages.
        match = re.search(r'\breturn\s+([A-Za-z_]\w*)\s*([+*%/-])\s*([A-Za-z_]\w*)\s*;', code)
        ops = {'+': ast.Add, '-': ast.Sub, '*': ast.Mult, '/': ast.Div, '%': ast.Mod}
        if match:
            label, pattern = OPERATIONS[ops[match[2]]]
            return {'label': label, 'pattern': pattern, 'operands': (match[1], match[3])}
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    function = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if not function:
        return None
    returns = [n for n in function.body if isinstance(n, ast.Return)]
    if not returns:
        return None
    value = returns[-1].value
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and value.func.attr in CALLS and isinstance(value.func.value, ast.Name)
            and not value.args and not value.keywords):
        return {'label': value.func.attr, 'pattern': CALLS[value.func.attr],
                'operands': (value.func.value.id,)}
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and value.func.attr in ('loads', 'dumps') and len(value.args) == 1
            and isinstance(value.args[0], ast.Name)):
        return {'label': value.func.attr, 'pattern': CALLS[value.func.attr],
                'operands': (value.args[0].id,)}
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in CALLS
            and len(value.args) == 1 and isinstance(value.args[0], ast.Name) and not value.keywords):
        return {'label': value.func.id, 'pattern': CALLS[value.func.id], 'operands': (value.args[0].id,)}
    if not isinstance(value, ast.BinOp) or type(value.op) not in OPERATIONS:
        return None
    if not isinstance(value.left, ast.Name) or not isinstance(value.right, ast.Name):
        return None
    label, pattern = OPERATIONS[type(value.op)]
    return {'label': label, 'pattern': pattern, 'operands': (value.left.id, value.right.id)}


def behavior(item):
    """Find a checkable return expression or a specific data operation."""
    found = expression_behavior(item)
    if found:
        # Returned json.loads/json.dumps expressions are JSON operations too,
        # so align their labels with the data-operation checks below.
        aliases = {'loads': ('json_parse', 'JSON parsing'),
                   'dumps': ('json_format', 'JSON serialization')}
        if found.get('label') in aliases:
            label, topic = aliases[found['label']]
            found = dict(found, label=label, topic=topic)
        return found
    if item.get('language') not in (None, 'Python'):
        return None
    try:
        tree = ast.parse(textwrap.dedent(item.get('code', '')))
    except (SyntaxError, ValueError):
        return None
    features = {
        ('json', 'loads'): ('json_parse', 'JSON parsing', r'\b(pars\w*|decod\w*|deserializ\w*|load\w*)\b'),
        ('json', 'dumps'): ('json_format', 'JSON serialization', r'\b(serializ\w*|encod\w*|dump\w*|convert\w*)\b'),
        ('csv', 'reader'): ('csv_read', 'CSV reading', r'\b(read\w*|pars\w*|iterat\w*)\b'),
        ('csv', 'writer'): ('csv_write', 'CSV writing', r'\b(writ\w*|output\w*)\b'),
    }
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.args
                and isinstance(node.args[0], ast.Name)):
            continue
        key = (node.func.value.id, node.func.attr)
        if key in features:
            label, topic, pattern = features[key]
            return {'label': label, 'topic': topic, 'pattern': pattern, 'operands': (node.args[0].id,)}
    return None


def check_answer(item, answer):
    """Match the operation and both operands in one short sentence.

    This is a narrow technical signal, never proof of authorship.
    """
    fact = behavior(item or {})
    if not fact or not isinstance(answer, str):
        return None
    normalized = answer[:1200].replace('\u2019', "'")
    negation = (r"\b(?:not|never|cannot|can't|won't|wouldn't|shouldn't|couldn't|"
                r"doesn't|isn't|aren't|wasn't|weren't|didn't|don't|doesnt|isnt|"
                r"dont|cant|ignore|instead)\b")
    for sentence in re.split(r'[.!?\n]+', normalized):
        sentence = sentence.strip()[:160]
        if re.search(negation, sentence, re.I):
            continue
        if re.search(fact['pattern'], sentence, re.I) and all(
                re.search(r'\b' + re.escape(name) + r'\b', sentence, re.I) for name in fact['operands']):
            return dict(fact, quote=sentence.strip()[:160])
    return None


def requirement_matches(label, text):
    """Match only narrowly defined, explicitly named technical requirements."""
    if re.search(r'\b(and|or)\b', text, re.I):
        return False
    patterns = {
        'json_parse': (r'\bjson\b', r'\b(pars\w*|decod\w*|deserializ\w*)\b'),
        'json_format': (r'\bjson\b', r'\b(serializ\w*|encod\w*)\b'),
        'csv_read': (r'\bcsv\b', r'\b(read\w*|pars\w*)\b'),
        'csv_write': (r'\bcsv\b', r'\bwrit\w*\b'),
    }
    return label in patterns and all(re.search(p, text, re.I) for p in patterns[label])


def rank_reports(reports):
    """Order contest reports by supported job-fit evidence, then verified ownership.

    Unknown values contribute no evidence. Ties use IDs for reproducibility.
    """
    def signals(entry):
        report = entry['report']
        levels = [j['level'] for j in report.get('job_fit', [])
                  if type(j.get('level')) is int and 1 <= j['level'] <= 4 and j.get('evidence')]
        total = max(1, len(report.get('job_fit', [])))
        ownership = int(report.get('verdict') == 'Author' and bool(report.get('evidence')))
        skill = report.get('skills', {}).get('understanding', {})
        understanding = skill.get('level') if skill.get('evidence') else None
        if type(understanding) is not int or not 1 <= understanding <= 4:
            understanding = 0
        return (sum(levels) / total, ownership, understanding), len(levels)
    ranked = sorted(reports, key=lambda r: (*(-x for x in signals(r)[0]), r['candidate']))
    result = []
    for entry in ranked:
        (fit, ownership, understanding), count = signals(entry)
        reason = (f'Job-fit evidence covers {count} requirement(s); ownership verified: '
                  f'{"yes" if ownership else "no"}; understanding level: {understanding or "unknown"}.')
        if not (fit or ownership or understanding):
            reason = 'No supported comparison signal; candidate ID breaks the tie.'
        result.append({'candidate': entry['candidate'], 'reason': reason})
    return {'ranking': result}
