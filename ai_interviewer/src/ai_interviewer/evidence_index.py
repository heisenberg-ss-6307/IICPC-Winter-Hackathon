"""Build traceable evidence records from a candidate repository."""

import ast
import subprocess
from pathlib import Path


def build_evidence_index(repo_path):
    root = Path(repo_path).resolve()

    if not root.is_dir():
        raise FileNotFoundError(root)

    evidence = []

    # 1. Index Python files and their definitions.
    for path in sorted(root.rglob("*.py")):
        if ".git" in path.parts:
            continue

        relative_path = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8", errors="replace")

        try:
            tree = ast.parse(source, filename=relative_path)
        except SyntaxError:
            evidence.append({
                "type": "file",
                "path": relative_path,
                "status": "syntax_error"
            })
            continue

        evidence.append({
            "type": "file",
            "path": relative_path,
            "lines": len(source.splitlines())
        })

        # Extract functions and classes with exact line ranges.
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "function"
            elif isinstance(node, ast.ClassDef):
                kind = "class"
            else:
                continue

            start = node.lineno
            end = node.end_lineno

            evidence.append({
                "type": kind,
                "name": node.name,
                "path": relative_path,
                "start_line": start,
                "end_line": end,
                "code": "\n".join(source.splitlines()[start - 1:end])
            })

    # 2. Index recent Git commits.
    result = subprocess.run(
        ["git", "-C", str(root), "log",
         "-10", "--format=%H|%an|%s"],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        for line in result.stdout.splitlines():
            parts = line.split("|", 2)

            if len(parts) == 3:
                evidence.append({
                    "type": "commit",
                    "hash": parts[0],
                    "author": parts[1],
                    "message": parts[2]
                })

    return {
        "repository": root.name,
        "evidence": evidence,
        "total_records": len(evidence),
        "record_types": {
            kind: sum(1 for item in evidence if item["type"] == kind)
            for kind in sorted(set(item["type"] for item in evidence))
        }
    }
