# CPU interview copilot

## Submission and operation

Open `ai_interviewer/notebook/cpu_submission.ipynb` in Colab or Kaggle with the supplied starter kit available. Run on CPU. Setup downloads the pinned Qwen3-0.6B base model and installs pinned dependencies. The trained LoRA adapter is embedded in the notebook. After setup inference uses local files. For a scripted trial set `DEMO = True` before the last cell. Leave it `False` for evaluation, which supplies its own harness settings.

The development notebook remains available for experimenting with the base model. The CLI automatically loads `ai_interviewer/adapters/qwen3-cpu-lora` when present. Install `requirements-cpu-training.txt` for adapter support and training.

## Interview modes

Copilot mode drafts concept-first questions for a human and can use the previous answer for a follow-up. It surfaces reviewable gaps between conservative resume skill claims and committed code, uses a deterministic BM25 retriever to prioritize job-fit and non-checkable excerpts, and replaces generic or uncited model drafts with a transparent cited-evidence fallback. AI-only mode plans questions without using answer text to select subsequent questions, stops at eight or when no distinct planned question remains, and checks a narrow set of returned expressions against the actual answer. Python supports several operations and calls. Other languages support simple returned binary expressions. It records supporting code and answer citations. Unsupported behavior remains unknown. The simple checks can miss correct explanations or accept shallow matches. They do not establish authorship.

The report assigns understanding level 2 only for supported operation matches. Other skill levels and authorship remain inconclusive. Job-fit level 2 is limited to explicit Python arithmetic requirements and narrowly matched JSON or CSV operations with checked evidence. Broader requirements, design reasoning and ownership need additional evaluation.

The contest ranking sorts by supported job-fit levels, then verified ownership, then supported understanding. Unknown signals contribute no positive evidence. Equal signals use candidate ID as a deterministic tie-break. This is a provisional comparison of reports and requires human review for real hiring decisions. The optional `AI_INTERVIEWER_REVIEWED_ORDER` file overrides the ranking with a human-reviewed JSON list.

## Fine-tuning

The adapter was trained on 96 original synthetic code-to-question examples across Python, JavaScript and Go for two epochs (192 optimizer steps), with 32 separate held-out validation examples balanced across understanding, design reasoning, ownership and job fit. Training matches the runtime task: only the selected target excerpt is supplied to `suggest_question` and `evidence_id` is `0` (the optional `--multi-excerpt` flag keeps the earlier four-excerpt ablation). It uses LoRA rank 8 on Qwen attention query and value projections; prompt tokens were masked with `-100`, and training asserts that the captured prompt matches `suggest_question` formatting and payload. Validation loss fell from 3.4643 to 1.1430. The training metrics are in `ai_interviewer/adapters/qwen3-cpu-lora/training_metrics.json`. The dataset is in `training_data/`. The evaluation script checks all 32 held-out examples in single-excerpt mode for both the base and adapted models: valid JSON/schema were 32/32 (100%) for both; raw grounding was 29/32 (90.6%) base vs 32/32 (100%) adapted; evidence-id was 32/32 for both because the single supplied excerpt has id 0; guard fallback was 1/32 base vs 0/32 adapted; generic rejections were 0/32 for both. CPU latency remained above the 14 s budget, but adapted was faster (p50 15.47 s, p95 17.45 s, max 18.47 s) than base (p50 23.92 s, p95 34.61 s, max 35.72 s). An earlier four-excerpt ablation reached only 8/32 (25.0%) evidence-id accuracy, at chance level, because it did not match runtime. Results are saved in `lora_eval.json`. The experiment tunes single-excerpt question drafting, not hiring judgments or ranking, and validation loss is not a measure of interview quality.

To reproduce with local base weights

```powershell
python -m pip install -r requirements-cpu-training.txt
python train_cpu_lora.py --model C:\path\to\Qwen3-0.6B --output ai_interviewer\adapters\qwen3-cpu-lora --single-excerpt --epochs 2
python evaluate_cpu_lora.py --model C:\path\to\Qwen3-0.6B --adapter ai_interviewer\adapters\qwen3-cpu-lora --output lora_eval.json --single-excerpt
```

After source or adapter changes, run `python sync_notebook_modules.py` and `python build_cpu_submission.py`. The latter embeds the adapter and application modules.

## Checks

Run `python -m unittest discover -s ai_interviewer/tests -v` from the project root. On Linux, WSL, Colab or Kaggle, run the official harness from `starter-kit` with the same job description for both interviews

```bash
python -m harness run --class ../interviewer_copilot.py:Copilot --mode ai_only --candidate candidates/candidate_01 --job-description ranking/job_description.md --script examples/scripts/demo_script.json --out runs/ai-01
python -m harness run --class ../interviewer_copilot.py:Copilot --mode ai_only --candidate candidates/candidate_03 --job-description ranking/job_description.md --script examples/scripts/demo_script.json --out runs/ai-03
python -m harness rank --class ../interviewer_copilot.py:Copilot --runs runs/ai-01 runs/ai-03 --out runs/ai-ranking
```

Set `AI_INTERVIEWER_MODEL` to a local base model or its ID and `AI_INTERVIEWER_PREWARM=1` for model-backed CLI runs. Without the model setting the CLI uses templates. A clean harness result validates format, references and timing only. Inspect question quality and ranking evidence separately. Check the contest portal for submission rules and deadlines.
