# CPU interview copilot

## Submission and operation

Open `ai_interviewer/notebook/cpu_submission.ipynb` in Colab or Kaggle with the supplied starter kit available. Run on CPU. Setup downloads the pinned Qwen3-0.6B base model and installs pinned dependencies. The trained LoRA adapter is embedded in the notebook. After setup inference uses local files. For a scripted trial set `DEMO = True` before the last cell. Leave it `False` for evaluation, which supplies its own harness settings.

The development notebook remains available for experimenting with the base model. The CLI automatically loads `ai_interviewer/adapters/qwen3-cpu-lora` when present. Install `requirements-cpu-training.txt` for adapter support and training.

## Interview modes

Copilot mode drafts questions for a human and can use the previous answer for a follow-up. AI-only mode plans questions without using answer text to select subsequent questions, stops at eight or when no distinct planned question remains, and checks a narrow set of returned expressions against the actual answer. Python supports several operations and calls. Other languages support simple returned binary expressions. It records supporting code and answer citations. Unsupported behavior remains unknown. The simple checks can miss correct explanations or accept shallow matches. They do not establish authorship.

The report assigns understanding level 2 only for supported operation matches. Other skill levels and authorship remain inconclusive. Job-fit level 2 is limited to explicit Python arithmetic requirements and narrowly matched JSON or CSV operations with checked evidence. Broader requirements, design reasoning and ownership need additional evaluation.

The contest ranking sorts by supported job-fit levels, then verified ownership, then supported understanding. Unknown signals contribute no positive evidence. Equal signals use candidate ID as a deterministic tie-break. This is a provisional comparison of reports and requires human review for real hiring decisions. The optional `AI_INTERVIEWER_REVIEWED_ORDER` file overrides the ranking with a human-reviewed JSON list.

## Fine-tuning

The adapter was trained on 16 original synthetic question examples for two epochs, with four separate synthetic validation examples. It uses LoRA rank 8 on Qwen attention query and value projections. The training metrics are in `ai_interviewer/adapters/qwen3-cpu-lora/training_metrics.json`. The dataset is in `training_data/`. This experiment tunes question drafting, not hiring judgments or ranking. Validation loss is not a measure of interview quality.

To reproduce with local base weights

```powershell
python -m pip install -r requirements-cpu-training.txt
python train_cpu_lora.py --model C:\path\to\Qwen3-0.6B --output ai_interviewer/adapters/qwen3-cpu-lora --epochs 2
python evaluate_cpu_lora.py --model C:\path\to\Qwen3-0.6B --adapter ai_interviewer/adapters/qwen3-cpu-lora --output lora_eval.json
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
