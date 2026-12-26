# IICPC AI Interview Copilot

This prototype connects a candidate's resume, committed repository code and job description to a structured technical interview. It supports human-led copilot and AI-only modes through the same seven-method harness interface.

## Architecture

- The Python application indexes committed code and extracts recognizable resume projects and job requirements.
- Qwen3-0.6B drafts questions from source excerpts. A locally trained LoRA adapter is included under `ai_interviewer/adapters/qwen3-cpu-lora`.
- The adapter records answers, checks a narrow set of technical operations and produces evidence-linked reports. Unsupported assessments remain unknown.
- The ranking method compares supported job-fit, ownership and understanding signals. Ties use candidate IDs for consistent display. This is a provisional contest rubric and needs human review for real hiring.

## Setup and tests

Use Python 3.9 or newer and Git. The official harness is supported on Linux, macOS, Colab, Kaggle or WSL. The kit is supplied by the organizers separately.

```bash
python -m pip install -r requirements-cpu-training.txt
python -m unittest discover -s ai_interviewer/tests -v
```

For a model-backed CLI run, download Qwen3-0.6B during setup or use an existing local model directory. On Linux or macOS, from the project root

```bash
export AI_INTERVIEWER_MODEL=Qwen/Qwen3-0.6B
export AI_INTERVIEWER_PREWARM=1
cd /path/to/starter-kit
python -m harness run --class /path/to/IICPC-Winter-Hackathon/interviewer_copilot.py:Copilot --mode ai_only --candidate candidates/candidate_01 --script examples/scripts/demo_script.json --out runs/ai-demo-01
```

Use the actual checkout path and a new output folder. Without `AI_INTERVIEWER_MODEL`, the CLI uses question templates. The bundled adapter loads automatically for model-backed runs. CPU generation can exceed the question budget and use a labeled template fallback.

## Notebook submission route

`ai_interviewer/notebook/cpu_submission.ipynb` contains the application and trained adapter. Run on CPU with the supplied starter kit available through `STARTER_KIT_DIR` or a standard notebook location. Setup downloads the pinned base model and dependencies. Leave `DEMO = False` for evaluation so the harness can supply its own settings. For a manual trial, set `DEMO = True` and provide the kit. The last cell calls `run(Copilot())`.

## Training and limitations

The LoRA experiment used 16 original synthetic question examples and four validation examples, for two epochs. Validation loss fell from 3.22 to 0.49. These figures measure the training objective and do not establish interview or ranking quality. Training scripts and data are in the repository. See `CPU_SUBMISSION_GUIDE.md` for reproduction and the ranking commands.

The evaluator recognizes a narrow set of source operations. It can miss correct answers or accept shallow matches. Authorship and most design reasoning remain inconclusive. The official harness checks format, references and timing; it does not score correctness or ranking quality.
