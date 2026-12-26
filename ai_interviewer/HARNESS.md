# Harness workflow

See `CPU_SUBMISSION_GUIDE.md` for the CPU notebook, AI-only mode, evidence rubric, ranking and fine-tuning instructions.

Run tests from the project root with `python -m unittest discover -s ai_interviewer/tests -v`. For model-backed CLI runs install `requirements-cpu-training.txt`, set `AI_INTERVIEWER_MODEL` to the base model ID or local directory and set `AI_INTERVIEWER_PREWARM=1`. The bundled LoRA adapter is loaded automatically. Set `AI_INTERVIEWER_OFFLINE=1` to require cached weights.

Use the starter kit on Linux, WSL, Colab or Kaggle. The harness checks reply format, references and timing. It does not establish interview quality. AI-only checks cover a narrow subset of Python behavior. Unknown evidence and authorship require review.
