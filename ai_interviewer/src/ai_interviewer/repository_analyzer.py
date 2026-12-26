"""Deterministic repository inspection utilities for AI Interviewer.

This module extracts observable repository facts. It does not infer candidate
ownership or judge project quality. Those conclusions require additional
evidence and, later, model-assisted reasoning.
"""

from __future__ import annotations

import ast
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


def _run_git(repo_path: str | Path, *args: str) -> subprocess.CompletedProcess:
    """Run git safely and raise a useful error if the command fails."""
    repo_path = str(Path(repo_path).resolve())
    result = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {repo_path}: {message}")
    return result


def analyze_repository(repo_path: str | Path) -> dict[str, Any]:
    """Return repository file inventory, extension counts, commits, and README."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {root}")

    files: list[str] = []
    for current_root, dirs, filenames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for filename in sorted(filenames):
            full_path = Path(current_root) / filename
            files.append(full_path.relative_to(root).as_posix())

    extensions = Counter(Path(name).suffix.lower() for name in files if Path(name).suffix)

    git_metadata: dict[str, Any] = {
        "is_git_repository": (root / ".git").exists(),
        "total_commits": None,
        "recent_commits": [],
        "git_error": None,
    }
    if git_metadata["is_git_repository"]:
        try:
            commits = _run_git(
                root, "log", "--pretty=format:%h | %an | %s", "-10"
            ).stdout.splitlines()
            count = _run_git(root, "rev-list", "--count", "HEAD").stdout.strip()
            git_metadata["total_commits"] = int(count) if count else 0
            git_metadata["recent_commits"] = commits
        except (RuntimeError, ValueError) as exc:
            git_metadata["git_error"] = str(exc)

    readme = ""
    readme_path = next(
        (root / name for name in files
         if "/" not in name and Path(name).name.lower().startswith("readme")),
        None,
    )
    if readme_path and readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8", errors="replace")

    return {
        "repository_path": str(root),
        "total_files": len(files),
        "files": files,
        "languages": dict(extensions),
        "git": git_metadata,
        "readme_path": readme_path.name if readme_path else None,
        "readme": readme,
    }


def analyze_python_file(file_path: str | Path) -> dict[str, Any]:
    """Extract Python functions, classes, imports, and line count from one file."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return {
            "error": f"SyntaxError: {exc.msg}",
            "line": exc.lineno,
            "functions": [],
            "classes": [],
            "imports": [],
            "lines_of_code": len(source.splitlines()),
        }

    functions = []
    classes = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    return {
        "functions": sorted(set(functions)),
        "classes": sorted(set(classes)),
        "imports": sorted(set(imports)),
        "lines_of_code": len(source.splitlines()),
    }


def analyze_python_repository(repo_path: str | Path) -> dict[str, dict[str, Any]]:
    """Analyze every Python file in a repository, excluding .git directories."""
    root = Path(repo_path).resolve()
    results = {}
    for current_root, dirs, filenames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                path = Path(current_root) / filename
                relative = path.relative_to(root).as_posix()
                results[relative] = analyze_python_file(path)
    return results


def extract_functions(file_path: str | Path) -> dict[str, dict[str, Any]]:
    """Extract function source and line ranges from a Python file."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"Cannot extract functions from invalid Python: {path}: {exc}") from exc

    lines = source.splitlines()
    functions = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start, end = node.lineno, node.end_lineno
            functions[node.name] = {
                "code": "\n".join(lines[start - 1:end]),
                "start_line": start,
                "end_line": end,
            }
    return functions


def analyze_function(file_path: str | Path, function_name: str) -> dict[str, Any] | None:
    """Extract a function's parameters, calls, return expressions, and line range."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"Cannot analyze invalid Python: {path}: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            calls = []
            returns = []
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Name):
                        calls.append(child.func.id)
                    elif isinstance(child.func, ast.Attribute):
                        calls.append(child.func.attr)
                elif isinstance(child, ast.Return):
                    returns.append(ast.unparse(child.value) if child.value else None)

            return {
                "function": node.name,
                "parameters": [arg.arg for arg in node.args.args],
                "calls": sorted(set(calls)),
                "returns": returns,
                "start_line": node.lineno,
                "end_line": node.end_lineno,
            }
    return None


def analyze_repository_complete(repo_path: str | Path) -> dict[str, Any]:
    """Combine repository overview, Python structure, tests, and import map.

    Test detection and package-root detection are heuristics. They are useful
    signals for inspection, not proof of test coverage or architecture quality.
    """
    root = Path(repo_path).resolve()
    overview = analyze_repository(root)
    code_structure = analyze_python_repository(root)

    test_files = [
        name for name in code_structure
        if "test" in Path(name).name.lower()
    ]
    test_functions = {
        name: [
            function for function in details.get("functions", [])
            if function.startswith("test_")
        ]
        for name, details in code_structure.items()
        if name in test_files
    }

    package_roots = {
        path.name for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
        and path.name not in {"tests", "test", "__pycache__"}
    }
    package_roots.update(
        Path(path.name).stem for path in root.iterdir()
        if path.is_file() and path.suffix == ".py"
    )

    architecture = {}
    for filename, details in code_structure.items():
        internal_imports = [
            imp for imp in details.get("imports", [])
            if imp.split(".")[0] in package_roots
        ]
        architecture[filename] = {
            "internal_imports": internal_imports,
            "classes": details.get("classes", []),
            "functions": details.get("functions", []),
        }

    return {
        "overview": overview,
        "code_structure": code_structure,
        "architecture": architecture,
        "testing": {
            "test_files": test_files,
            "test_functions": test_functions,
            "total_test_functions": sum(map(len, test_functions.values())),
            "detection_note": "Heuristic filename/function-name detection; not a test-coverage measurement.",
        },
    }
