# Running the interview prototype

## Colab

Open `ai_interviewer/notebook/development_local.ipynb`, select the contest GPU runtime, and run the setup and Qwen cells. The notebook loads Qwen3-8B in 4-bit mode and injects it into `HumanCopilot`.

The multilingual demo uses synthetic Go source. The optional bundle demo accepts one authorized `.bundle` file and reads its committed `main` branch. It does not run candidate code. The bundle and model cache are temporary in Colab.

The optional official-harness cell requires the supplied starter kit at `/content/starter-kit`. Set `RUN_OFFICIAL_HARNESS = True` only in the contest's approved environment. The official harness can run its configured build steps. The cell reuses the loaded model in the same process.

## Local harness

From the supplied `starter-kit` directory, run

```powershell
python -m harness run --class ../interviewer_copilot.py:Copilot --candidate candidates/candidate_01 --script examples/scripts/demo_script.json --out runs/copilot-02
```

This defaults to template questions. Use a new output directory each time. The supplied kit reads the candidate's recorded build results.

For a model-backed run on a compatible CUDA machine, install the model dependencies and set `AI_INTERVIEWER_MODEL` to a model ID or local directory. Set `AI_INTERVIEWER_4BIT=1` to request bitsandbytes quantization. `AI_INTERVIEWER_OFFLINE=1` limits loading to local weights. Model loading occurs during `start` and generation must fit the harness's per-call time limit.

```powershell
$env:AI_INTERVIEWER_MODEL = "Qwen/Qwen3-8B"
$env:AI_INTERVIEWER_4BIT = "1"
```

Clear these session variables when finished with `Remove-Item Env:AI_INTERVIEWER_MODEL, Env:AI_INTERVIEWER_4BIT`.

## Behavior and limits

- The resume parser reads a Projects section, matches repository URLs, and quotes claim bullets verbatim. Unmatched projects remain unlinked. Claims are marked unverifiable pending review.
- The job parser reads bullets under a Requirements heading and includes them in the report with null levels. Other layouts require manual review.

- Python uses the AST. Other supported languages use bounded, heuristic source excerpts. Supported extensions include Go, JavaScript, TypeScript, Java, Rust, C/C++, C#, Ruby, Kotlin and Swift.
- The copilot drafts questions from cited lines. In copilot mode, alternate turns can use the previous answer for clarification. AI-only mode does not use answers to influence questions.
- Invalid model JSON falls back to a clearly labeled template. Review the question and citation for relevance.
- A model call is given 14 seconds. On timeout the adapter returns a labeled template; an in-flight generation may finish in the background. It will not start a second generation while the first is running.
- On slow machines, set `AI_INTERVIEWER_PREWARM=1` to prepare the opening question during `start`, which has a longer time limit. Later questions retain the normal budget.
- Extraction is conservative and does not cover every resume or job-description layout. Authorship and skill levels remain inconclusive for human review.
- Ranking requires `AI_INTERVIEWER_REVIEWED_ORDER` to point to a JSON list containing every human-reviewed candidate ID exactly once. The adapter does not infer a hiring ranking.

## Tests

From the project root run `python -m unittest discover -s ai_interviewer/tests -v`. Tests use a fake model and temporary Git repositories. After changing application modules, run `python sync_notebook_modules.py` before committing the notebook.
