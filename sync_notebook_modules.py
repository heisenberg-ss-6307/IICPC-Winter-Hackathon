"""Refresh the Colab module snapshot after editing application Python files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / 'ai_interviewer/src/ai_interviewer'
NOTEBOOK = ROOT / 'ai_interviewer/notebook/development_local.ipynb'
MARKER = '# Application module snapshot for Colab'


def refresh(notebook, package):
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code'
             and (MARKER in ''.join(c['source']) or
                  ('MODULES = ' in ''.join(c['source']) and '/content/ai_interviewer' in ''.join(c['source'])))]
    if len(cells) != 1:
        raise ValueError('Expected exactly one Colab module snapshot cell')
    modules = {p.name: p.read_text(encoding='utf-8-sig') for p in sorted(package.glob('*.py'))}
    if '__init__.py' not in modules:
        raise ValueError('Package __init__.py is missing')
    source = (MARKER + '\nfrom pathlib import Path\nimport sys\nimport importlib\n'
              'module_dir = Path("/content/ai_interviewer")\n'
              'module_dir.mkdir(parents=True, exist_ok=True)\n'
              'MODULES = ' + repr(modules) + '\n'
              'for name, source in MODULES.items():\n'
              '    (module_dir / name).write_text(source, encoding="utf-8")\n'
              '# Drop stale project imports when this cell is rerun in Colab.\n'
              'for name in list(sys.modules):\n'
              '    if name == "ai_interviewer" or name.startswith("ai_interviewer."):\n'
              '        sys.modules.pop(name, None)\n'
              'importlib.invalidate_caches()\n'
              'sys.path[:] = [p for p in sys.path if p != "/content"]\n'
              'sys.path.insert(0, "/content")\n')
    cells[0].update(source=source.splitlines(keepends=True), outputs=[], execution_count=None)


if __name__ == '__main__':
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8-sig'))
    refresh(notebook, PACKAGE)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Refreshed', NOTEBOOK)
