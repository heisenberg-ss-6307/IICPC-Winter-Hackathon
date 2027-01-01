# IICPC AI Interview Copilot

This prototype connects a candidate's resume, committed repository code and job description to a structured technical interview. It supports human-led copilot and AI-only modes through the same seven-method harness interface.

## Architecture

- The Python application indexes committed code and extracts recognizable resume projects and job requirements. It compares conservative resume skill claims against committed code to surface reviewable gaps, and uses a stdlib BM25 retriever to rank excerpts and requirements for job-fit and other non-checkable turns.
- Qwen3-0.6B drafts concept-first questions from source excerpts. A locally trained LoRA adapter is included under `ai_interviewer/adapters/qwen3-cpu-lora`. A deterministic post-generation grounding guard replaces generic or uncited drafts with a transparent cited-evidence fallback.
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

`ai_interviewer/notebook/cpu_submission.ipynb` embeds the current application (14 modules) and trained adapter. Run on CPU with the supplied starter kit available through `STARTER_KIT_DIR` or a standard notebook location. Setup downloads the pinned base model and dependencies. Leave `DEMO = False` for evaluation so the harness can supply its own settings. For a manual trial, set `DEMO = True` and provide the kit. The last cell calls `run(Copilot())`.

## Training and limitations

The LoRA experiment uses 96 original synthetic examples across Python, JavaScript and Go with 32 held-out validation examples balanced across understanding, design reasoning, ownership and job fit. Every dataset row stores four excerpts, but training and evaluation now use the same single-excerpt shape as runtime: only the selected target excerpt is passed to `suggest_question` with `evidence_id = 0`. Training ran for two epochs (192 steps, LoRA rank 8 on query/value projections, seed 42, prompt labels masked with `-100`), and validation loss fell from 3.4643 to 1.1430. On all 32 held-out examples in single-excerpt mode (64 records), base and adapted drafts both reached 32/32 (100%) valid JSON/schema and 32/32 on the trivial single-excerpt `evidence_id = 0`; raw grounding improved from 29/32 (90.6%) for base to 32/32 (100%) for adapted, guard fallback fell from 1/32 to 0/32, and generic rejections were 0/32 for both. CPU latency per draft was lower for adapted (p50 15.47 s, p95 17.45 s, max 18.47 s) than base (p50 23.92 s, p95 34.61 s, max 35.72 s), although both still exceed the 14 s `TimedGenerator` budget and rely on prewarm/template fallback at runtime. The earlier four-excerpt ablation scored 8/32 (25.0%) evidence-id accuracy, at chance level, because it did not match the runtime task. These figures still do not establish interview quality or ranking quality. Training scripts and data are in the repository. See `CPU_SUBMISSION_GUIDE.md` for reproduction and the ranking commands.

The evaluator recognizes a narrow set of source operations. It can miss correct answers or accept shallow matches. Authorship and most design reasoning remain inconclusive. The official harness checks format, references and timing; it does not score correctness or ranking quality.
