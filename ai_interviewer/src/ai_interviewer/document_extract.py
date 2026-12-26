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
