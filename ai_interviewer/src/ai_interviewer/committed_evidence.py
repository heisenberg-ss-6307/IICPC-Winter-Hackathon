"""Index committed source on main for traceable interview excerpts."""
import ast
import re
import subprocess
from pathlib import Path

LANGUAGES = {'.py': 'Python', '.go': 'Go', '.js': 'JavaScript', '.jsx': 'JavaScript',
             '.ts': 'TypeScript', '.tsx': 'TypeScript', '.java': 'Java', '.rs': 'Rust',
             '.c': 'C', '.h': 'C/C++', '.cpp': 'C++', '.cc': 'C++', '.hpp': 'C++',
             '.cs': 'C#', '.rb': 'Ruby', '.kt': 'Kotlin', '.swift': 'Swift'}
DECLARATION = re.compile(r'^\s*(?:export\s+|public\s+|private\s+|async\s+|static\s+)*'
                         r'(?:func\b|fn\b|function\b|class\b|struct\b|def\b|interface\b|'
                         r'(?:[\w<>\[\]*]+\s+)+[\w]+\s*\()')
DECLARATION_NAME = re.compile(r'\b(?:func|fn|function|class|struct|interface|def)\s+'
                              r'(?:\([^)]*\)\s*)?([A-Za-z_]\w*)')


def source_excerpts(path, source, language):
    """Return bounded line windows. Declaration detection is heuristic."""
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if DECLARATION.match(line)]
    if not starts:
        starts = [i for i, line in enumerate(lines) if line.strip()][:1]
    chosen = []
    for start in starts:
        if chosen and start < chosen[-1] + 12:
            continue
        chosen.append(start)
        if len(chosen) == 8:
            break
    def name_at(start):
        match = DECLARATION_NAME.search(lines[start])
        return match.group(1) if match else f'code at {path}:{start + 1}'
    return [{'type': 'excerpt', 'path': path, 'name': name_at(start),
             'language': language, 'start_line': start + 1,
             'end_line': min(start + 24, len(lines)),
             'code': '\n'.join(lines[start:start + 24])} for start in chosen]


def build_committed_index(repo_path):
    root = Path(repo_path)

    def git(*args):
        return subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(root), *args],
                              check=True, capture_output=True).stdout

    try:
        entries = git('ls-tree', '-r', '-z', 'main').split(b'\0')
    except (subprocess.CalledProcessError, OSError):
        return []
    records = []
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b'\t', 1)
        if metadata.split(b' ', 1)[0] not in (b'100644', b'100755'):
            continue
        path = raw_path.decode('utf-8', 'replace')
        language = LANGUAGES.get(Path(path).suffix.lower())
        if language is None:
            continue
        try:
            raw = git('show', f'main:{path}')
        except (subprocess.CalledProcessError, OSError):
            continue
        if len(raw) > 512_000:
            continue
        source = raw.decode('utf-8', 'replace')
        if language != 'Python':
            records.append({'type': 'file', 'path': path, 'language': language,
                            'lines': len(source.splitlines())})
            records.extend(source_excerpts(path, source, language))
            continue
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError):
            continue
        lines = source.splitlines()
        records.append({'type': 'file', 'path': path, 'lines': len(lines)})
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start, end = node.lineno, node.end_lineno
                records.append({'type': 'class' if isinstance(node, ast.ClassDef) else 'function',
                                'path': path, 'name': node.name, 'start_line': start,
                                'end_line': end, 'code': '\n'.join(lines[start-1:end])})
    return records
