# Interview prototype

The interviewer reviews each suggested question and chooses what to ask. Answers are stored verbatim in an in-memory transcript. The prototype does not score or rank candidates.

## Local tests

From the project root run

```powershell
python -m unittest discover -s ai_interviewer/tests -v
```

These tests use a fake model and need no GPU or model download.

## Session flow

1. Build evidence records with `build_evidence_index(repo_path)`.
2. Create `InterviewSession(llm, index["evidence"], topic="save notes")`.
3. Call `suggest()`, review the question and source, then call `asked(actual_question)`.
4. Call `record(answer)` and repeat as needed.
5. Call `notes()` for a copy of the current transcript or `close()` to finish.

Question generation can fail validation if the model returns malformed JSON or repeats a question. Review the error and retry. A citation ID confirms that the source was supplied, and a person must check whether it supports the question.

The Colab notebook embeds a snapshot of the application modules. After editing modules locally, run `python sync_notebook_modules.py` from the project root and commit the refreshed notebook along with your code. The notebook currently demonstrates the flow with synthetic code. Model weights are downloaded into each fresh Colab runtime.
