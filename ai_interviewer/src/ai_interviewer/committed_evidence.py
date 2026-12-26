"""Index Python definitions from the committed main branch for citations."""
import ast
import subprocess
from pathlib import Path


def build_committed_index(repo_path):
    root = Path(repo_path)

    def git(*args):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True).stdout

    entries = git('ls-tree', '-r', '-z', 'main').split(b'\0')
    records = []
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b'\t', 1)
        if metadata.split(b' ', 1)[0] not in (b'100644', b'100755'):
            continue
        path = raw_path.decode('utf-8', 'replace')
        if not path.endswith('.py'):
            continue
        raw = git('show', f'main:{path}')
        if len(raw) > 512_000:
            continue
        source = raw.decode('utf-8', 'replace')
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
