# Harness integration

`interviewer_copilot.py` exposes `Copilot` for the IICPC harness. It reads Python definitions from the committed `main` branch and cites their line ranges. It does not execute candidate code itself.

From the supplied `starter-kit` directory, a format smoke test can be run with

```powershell
python -m harness run --class ../interviewer_copilot.py:Copilot --candidate candidates/candidate_01 --script examples/scripts/demo_script.json --out runs/copilot-01
```

The harness may perform its own build steps. Run it in the contest's approved environment. Use a new output folder for each run.

Without `AI_INTERVIEWER_MODEL`, the adapter uses deterministic question templates. To use a model, set that environment variable to a model ID or local model directory before launching the harness. The existing local loader uses CPU or CUDA without 4-bit quantization, so the 8B model may exceed available memory. The Colab notebook separately loads Qwen in 4-bit mode and injects it into the adapter.

The adapter deliberately leaves authorship and skill levels inconclusive. It currently maps one project per repository and does not extract all resume claims or job requirements. It is a protocol prototype, and full brief quality and official harness validation remain to be completed.

`rank` requires a human-reviewed JSON list of candidate IDs through `AI_INTERVIEWER_REVIEWED_ORDER`. The list must include every candidate exactly once. The adapter does not infer rankings.

For the optional Colab bundle demo, set `RUN_BUNDLE_DEMO = True` in the notebook and upload one authorized `.bundle` file. The bundle is read in the temporary runtime. Avoid uploading resumes or unrelated personal data.
