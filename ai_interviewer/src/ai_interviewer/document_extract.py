"""Conservative extraction of verbatim resume and job-description text.

These records are claims and requirements for review, not assessments.
"""
import re
from urllib.parse import urlsplit

URL = re.compile(r'https?://[^\s<>]+', re.I)
BULLET = re.compile(r'^\s*[-*•]\s+(.+)$')
SECTIONS = {'education', 'skills', 'experience', 'work experience', 'summary',
            'profile', 'certifications', 'awards', 'publications', 'achievements',
            'technical skills', 'employment', 'languages', 'references', 'activities',
            'extracurricular activities', 'volunteering', 'interests'}
PROJECTS = {'projects', 'personal projects', 'technical projects', 'selected projects',
            'project experience'}


def heading_text(line):
    return re.sub(r'^#+\s*', '', line.strip()).strip('* ').rstrip(':').strip().casefold()


def urls(line):
    return [m.group().rstrip('.,;)]') for m in URL.finditer(line)]


def canonical_url(url):
    try:
        parts = urlsplit(url.strip().rstrip('.,;)]'))
    except ValueError:
        return ('', '')
    path = parts.path.rstrip('/')
    if path.lower().endswith('.git'):
        path = path[:-4]
    return (parts.netloc.casefold(), path)


def extract_projects(text, repos):
    """Read the Projects section, matching repositories only by exact URL."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if heading_text(line) in PROJECTS), None)
    if start is None:
        return []
    heading_level = len(lines[start].strip()) - len(lines[start].strip().lstrip('#'))
    by_url = {canonical_url(r['url']): r['name'] for r in repos if r.get('url')}
    projects, current = [], None
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        level = len(stripped) - len(stripped.lstrip('#'))
        if heading_text(line) in SECTIONS or (level and heading_level and level <= heading_level):
            break
        bullet = BULLET.match(line)
        links = urls(stripped)
        if bullet:
            if current:
                current['claims'].append({'claim': bullet.group(1).strip(), 'quote': stripped})
            continue
        link_only = re.fullmatch(r'\[[^\]]+\]\(https?://[^)]+\)', stripped, re.I)
        if links and (link_only or URL.sub('', stripped).strip(' ()[]|:-') == ''):
            if current:
                current['links'].extend(links)
            continue
        title = URL.sub('', stripped).strip(' #*|()[]:-')
        title = re.split(r'\s+(?:[-–—|])\s+', title, maxsplit=1)[0].strip()
        if not title:
            continue
        current = {'name': title, 'links': links, 'claims': []}
        projects.append(current)
    result, used = [], set()
    for project in projects:
        matches = [by_url[canonical_url(u)] for u in project.pop('links')
                   if canonical_url(u) in by_url]
        repo = next((name for name in matches if name not in used), None)
        if repo:
            used.add(repo)
        project['repo'] = repo
        result.append(project)
    return result


def extract_requirements(text):
    """Return requirement bullets with their original quote text."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if heading_text(line).startswith('requirements')), None)
    if start is None:
        return []
    result = []
    for line in lines[start + 1:]:
        if line.strip().startswith('#') or heading_text(line) in SECTIONS:
            break
        match = BULLET.match(line)
        if match:
            result.append({'requirement': match.group(1).strip(), 'quote': line.strip()})
        elif result and line[:1].isspace() and line.strip():
            result[-1]['requirement'] += ' ' + line.strip()
            result[-1]['quote'] += ' ' + line.strip()
    return result


# Conservative claim-to-code mappings for deterministic gap checks. Each tuple
# is (display name, resume/JD phrase pattern, committed-code indicator pattern).
SKILL_PATTERNS = (
    ('Python', r'\bpython\b',
     r'\.py\b|\bdef\s+\w+\s*\(|\bclass\s+\w+(?:\([^)]*\))?\s*:|\bfrom\s+\w+\s+import\b'),
    ('JavaScript/TypeScript',
     r'\b(?:javascript|typescript|node\.?js)\b',
     r'\.(?:js|jsx|ts|tsx)\b|\bfunction\b|=>|\bconst\s+\w+\s*='),
    ('Go', r'\b(?:golang|go(?=\s*(?:[,/;|.)]|$|\s+(?:and|developer|engineer|programming|language|'
           r'services?|backend|microservices?)\b)))',
     r'\.go\b|\bfunc\s+\w+\s*\(|\bpackage\s+main\b|\bgo\s+func\b|\bchan\b'),
    ('Java', r'\bjava\b',
     r'\.java\b|\bpublic\s+(?:final\s+|abstract\s+)?(?:class|interface)\b|'
     r'\bimport\s+java\.|\bSystem\.out\.'),
    ('Rust', r'\brust\b', r'\.rs\b|\bfn\s+\w+'),
    ('SQL', r'\b(?:sql|postgres(?:ql)?|mysql|sqlite)\b',
     r'\.sql\b|\b(?:SELECT|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE|JOIN)\b'),
    ('JSON', r'\bjson\b', r'\bjson\b'),
    ('REST/HTTP APIs', r'\b(?:rest(?:ful)?|http|https|api|apis|endpoints?)\b',
     r'\b(?:requests\.|urllib|http\.|fetch\(|axios|flask|fastapi|express|@app\.(?:get|post)|'
     r'http\.HandleFunc|net/http|router\.)\b'),
    ('React', r'\breact(?:\.js)?\b|\bjsx\b', r'\b(?:React|useState|useEffect|jsx|tsx)\b|\.(?:jsx|tsx)\b'),
    ('Docker', r'\bdocker\b|\bcontainers?\b', r'dockerfile|docker-compose|\bdocker\b'),
    ('Testing', r'\b(?:testing|tests?|pytest|unittest|jest|tdd|unit\s+tests?)\b',
     r'test_|_test\.|\.test\.|\.spec\.|\b(?:pytest|unittest|jest|mocha|describe\(|assert\b|testing\.T)\b'),
    ('Concurrency/async',
     r'\b(?:concurren\w*|async\w*|threads?|multithread\w*|parallel\w*|channels?|goroutines?)\b',
     r'\b(?:async\s+def|async\s+function|await\s|asyncio|threading|multiprocessing|go\s+func|'
     r'chan\s|sync\.|Promise\b|setTimeout|Mutex)\b'),
    ('Caching', r'\bcach\w*\b|\bredis\b|\bmemcach\w*\b',
     r'\b(?:cache|lru_cache|redis|memcached|functools\.cache)\b'),
    ('Security/auth',
     r'\b(?:auth\w*|oauth|jwt|security|encrypt\w*|bcrypt|sanitiz\w*)\b',
     r'\b(?:oauth|jwt|bcrypt|hashlib|hmac|encrypt\w*|sanitize|csrf|authenticat\w*|authoriz\w*)\b'),
    ('ML/data',
     r'\b(?:machine\s+learning|deep\s+learning|numpy|pandas|pytorch|tensorflow|'
     r'data\s+pipelines?|data\s+analysis|ml)\b',
     r'\b(?:numpy|pandas|torch|tensorflow|sklearn|model\.fit|DataFrame)\b'),
    ('CSS/HTML', r'\b(?:css|html|flexbox|responsive)\b',
     r'\.(?:css|html)\b|className=|<div\b|style='),
)
SKILL_PATTERNS_BY_NAME = {name: (text_pattern, code_pattern)
                          for name, text_pattern, code_pattern in SKILL_PATTERNS}


def extract_skill_claims(text):
    """Return verbatim resume lines that mention a recognized skill."""
    claims, seen = [], set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > 400:
            continue
        for name, text_pattern, _ in SKILL_PATTERNS:
            if re.search(text_pattern, stripped, re.I) and (name, stripped) not in seen:
                seen.add((name, stripped))
                claims.append({'skill': name, 'quote': stripped})
    return claims


def _serialized_record(record):
    return ' '.join(str(record.get(key, '') or '')
                    for key in ('language', 'path', 'name', 'code'))


def find_skill_gaps(resume_text, requirements, records):
    """Flag resume-claimed skills that are missing or thin in committed code.

    These are review prompts, not judgments about the candidate. Quotes are
    kept verbatim so they can be cited as resume/job_description evidence.
    """
    records = [record for record in records if isinstance(record, dict)]
    texts = [_serialized_record(record) for record in records]
    gaps = []
    for claim in extract_skill_claims(resume_text):
        name = claim['skill']
        text_pattern, code_pattern = SKILL_PATTERNS_BY_NAME[name]
        matched = sum(1 for text in texts if re.search(code_pattern, text, re.I))
        hits = sum(len(re.findall(code_pattern, text, re.I)) for text in texts)
        if matched >= 2 or (matched == 1 and hits >= 3):
            continue
        status = 'thin' if matched else 'missing'
        related = [req for req in requirements
                   if isinstance(req, dict) and req.get('requirement')
                   and re.search(text_pattern, req['requirement'], re.I)]
        for req in related[:2]:
            gaps.append({'skill': name, 'claim': claim['quote'],
                         'requirement': req['requirement'],
                         'requirement_quote': req.get('quote', ''),
                         'status': status, 'matched_excerpts': matched})
        if not related:
            gaps.append({'skill': name, 'claim': claim['quote'],
                         'requirement': None, 'requirement_quote': None,
                         'status': status, 'matched_excerpts': matched})
    unique, seen = [], set()
    for gap in gaps:
        key = (gap['skill'], gap['claim'], gap['requirement'])
        if key not in seen:
            seen.add(key)
            unique.append(gap)
    unique.sort(key=lambda gap: (gap['requirement'] is None, gap['status'] != 'missing'))
    return unique[:12]


def gap_evidence(gap):
    """Translate a gap record into protocol-valid resume/JD evidence."""
    evidence = [{'type': 'resume', 'quote': gap['claim']}]
    if gap.get('requirement_quote'):
        evidence.append({'type': 'job_description', 'quote': gap['requirement_quote']})
    return evidence
