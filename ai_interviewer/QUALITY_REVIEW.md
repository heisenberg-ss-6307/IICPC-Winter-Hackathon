# CPU question-quality check

Qwen3-0.6B was run locally on CPU against the supplied `selfchat` and `tlawng-raft` bundles. Each example used one source excerpt and a synthetic answer for the follow-up. No candidate was assessed.

## Findings

- Both opening questions passed JSON and citation validation.
- The first follow-up attempt repeated the opening question in both cases. Validation rejected both.
- After adding explicit area-specific instructions and a request for a different angle, both follow-ups passed validation.
- The `cmd_say` follow-up asked about a trade-off but remained broad. The reason suggested retrieval, which the cited excerpt may not establish.
- The `rectsOverlap` follow-up also asked about a trade-off. Its reason speculated about efficiency without supporting measurements.

These four examples show a useful prompt improvement and a remaining need for human review. They do not establish general quality or candidate suitability. CPU generation took roughly 25–51 seconds per question in these runs, beyond the normal harness time budget in some cases.

## Reproduce

From the project root, with model dependencies installed and a local Qwen model directory available:

```powershell
python evaluate_question_quality.py --model C:\path\to\Qwen3-0.6B --bundle C:\path\to\selfchat.bundle --output quality_results.json
```

The evaluator reads committed source without running candidate code. Its follow-up answer is synthetic. The JSON output may contain project details, so review it before sharing.
