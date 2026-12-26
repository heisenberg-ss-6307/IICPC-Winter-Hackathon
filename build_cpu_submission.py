"""Build a self-contained CPU submission notebook from the project modules."""
import json
import base64
import io
import zipfile
from pathlib import Path

project = Path(__file__).resolve().parent
root = project if (project / 'ai_interviewer/src').is_dir() else project / 'stage_finish'
adapter = (project / 'ai_interviewer/adapters/qwen3-cpu-lora' if root == project
           else project / 'trained_cpu_adapter')
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        archive.write(adapter / name, name)
adapter_b64 = base64.b64encode(buffer.getvalue()).decode('ascii')
modules = {p.name: p.read_text(encoding='utf-8-sig') for p in sorted(
    (root / 'ai_interviewer/src/ai_interviewer').glob('*.py'))}
cells = []

def markdown(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)})

def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'source': text.splitlines(True),
                  'execution_count': None, 'outputs': []})

markdown('# IICPC interview copilot — CPU submission\n\n'
         'A human-led copilot drafts source-grounded questions and records answers for review. '
         'The small local Qwen model runs on CPU with a synthetic-data LoRA adapter. Reports remain inconclusive when evidence '
         'has not been reviewed. This notebook requires the supplied starter kit.\n')
markdown('## Setup\n\nInstall the pinned inference dependencies and download the pinned public model '
         'during setup. Internet access is unnecessary during the interview. The first setup '
         'can take several minutes. Use a fresh Python runtime if packages were already imported.\n')
code('import importlib.metadata as metadata\nimport subprocess\nimport sys\n\n'
     'def installed(name, version):\n'
     '    try:\n        return metadata.version(name) == version\n'
     '    except metadata.PackageNotFoundError:\n        return False\n\n'
     'if not installed("torch", "2.15.0") and not installed("torch", "2.15.0+cpu"):\n'
     '    subprocess.run([sys.executable, "-m", "pip", "install", "torch==2.15.0+cpu", '
     '"--index-url", "https://download.pytorch.org/whl/cpu"], check=True)\n'
     'if not (installed("transformers", "5.27.1") and installed("accelerate", "1.16.0")):\n'
     '    subprocess.run([sys.executable, "-m", "pip", "install", "transformers==5.27.1", '
     '"accelerate==1.16.0"], check=True)\n'
     'if not installed("peft", "0.22.0"):\n'
     '    subprocess.run([sys.executable, "-m", "pip", "install", "peft==0.22.0"], check=True)\n')
code('from huggingface_hub import snapshot_download\n\n'
     'MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"\n'
     'model_dir = snapshot_download("Qwen/Qwen3-0.6B", revision=MODEL_REVISION,\n'
     '    allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])\n')
markdown('## Load the application and starter kit\n\nThe application modules are embedded below. '
         'The harness reads its candidate and mode from the evaluation environment.\n')
code('import os\nfrom pathlib import Path\nimport tempfile\n\n'
     'def is_kit(p):\n    return (p / "harness/__init__.py").is_file() and (p / "candidates").is_dir()\n\n'
     'def kit_locations():\n'
     '    if os.environ.get("STARTER_KIT_DIR"):\n        yield Path(os.environ["STARTER_KIT_DIR"])\n'
     '    yield from (Path.cwd(), *Path.cwd().parents, Path("/content/starter-kit"))\n'
     '    base = Path("/kaggle/input")\n'
     '    if base.exists():\n'
     '        for folder, dirs, _ in os.walk(base):\n'
     '            if len(Path(folder).relative_to(base).parts) >= 5:\n                dirs[:] = []\n'
     '            yield Path(folder)\n\n'
     'kit = next((p.resolve() for p in kit_locations() if is_kit(p)), None)\n'
     'if kit is None:\n    raise RuntimeError("Set STARTER_KIT_DIR to the supplied starter-kit folder.")\n'
     'sys.path.insert(0, str(kit))\nfrom harness import run\n')
code('# Embedded application modules\nMODULES = ' + repr(modules) + '\n'
     'app_root = Path(tempfile.mkdtemp(prefix="interview-copilot-"))\n'
     'package = app_root / "ai_interviewer"\npackage.mkdir()\n'
     'for name, source in MODULES.items():\n    (package / name).write_text(source, encoding="utf-8")\n'
     'sys.path.insert(0, str(app_root))\n'
     'from ai_interviewer.local_llm import LocalLLM\n'
     'from ai_interviewer.harness_adapter import HumanCopilot\n')
code('os.environ["HF_HUB_OFFLINE"] = "1"\nos.environ["TRANSFORMERS_OFFLINE"] = "1"\n'
     'import torch\ntorch.set_num_threads(min(6, torch.get_num_threads()))\n'
     'from transformers import AutoModelForCausalLM, AutoTokenizer\n'
     'tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)\n'
     'model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to("cpu")\n'
     'import base64, io, zipfile\nfrom peft import PeftModel\n'
     'adapter_dir = app_root / "adapter"\nadapter_dir.mkdir()\n'
     'adapter_data = ' + repr(adapter_b64) + '\n'
     'with zipfile.ZipFile(io.BytesIO(base64.b64decode(adapter_data))) as archive:\n'
     '    archive.extractall(adapter_dir)\n'
     'model = PeftModel.from_pretrained(model, adapter_dir, local_files_only=True)\n'
     'llm = LocalLLM(model, tokenizer)\n\n'
     'class Copilot(HumanCopilot):\n'
     '    def __init__(self):\n        super().__init__(llm=llm, prewarm=True)\n')
markdown('## Run the harness\n\nFor a manual demo, set HARNESS_SCRIPT to the kit demo script '
         'before the final cell if desired. Evaluation supplies its own settings. CPU generation '
         'may fall back to a labeled template when the time budget is exceeded. '
         'A clean harness run validates format and timing, and does not establish question quality.\n')
code('DEMO = False  # Set True for a scripted local demonstration only.\n'
     'if DEMO:\n    os.environ.setdefault("HARNESS_SCRIPT", str(kit / "examples/scripts/demo_script.json"))\n')
code('run(Copilot())')
notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
    'language': 'python', 'name': 'python3'}}, 'nbformat': 4, 'nbformat_minor': 4}
target = (root / 'ai_interviewer/notebook/cpu_submission.ipynb' if root == project
          else project / 'cpu_submission.ipynb')
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(target)
