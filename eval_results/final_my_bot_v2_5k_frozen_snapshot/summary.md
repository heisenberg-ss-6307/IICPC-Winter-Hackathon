# Guillotine Bot Baseline Evaluation

- Generated: 2027-01-01T23:40:33.160332+00:00
- Candidate: `E:\IICPC-Winter-Hackathon\engine-guillotine\bots\my_bot_v2.py` (sha256 `dcdf851376845b7ab753efa66b8ba8fdb8d52ddfda999b2b957226b48b8b5f95`)
- Frozen snapshot: `E:\IICPC-Winter-Hackathon\engine-guillotine\bots\my_bot.py` (sha256 `7183d565794a910491d0737528b5dedae399d14e6492de08c347351149c9e3cb`)
- Hands per matchup: 5000 (5 matches x 1000 hands)
- Seed base: 20261230
- Time model: fixed 30s bank exposed; no wall-clock charging

| Opponent | Hands | Chip EV/hand | SE | BB/100 | SE BB/100 | 95% CI chips/hand |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Snapshot | 5000 | 0.31 | 8.76 | 1.6 | 43.8 | [-16.86, 17.48] |

Top 20 losing-hand traces: `E:\IICPC-Winter-Hackathon\eval_results\final_my_bot_v2_5k_frozen_snapshot\top20_losing_hands.txt`
Machine-readable summary: `E:\IICPC-Winter-Hackathon\eval_results\final_my_bot_v2_5k_frozen_snapshot\summary.json`

Note: `my_bot.py` and the frozen snapshot were not edited by this harness. The candidate's stochastic RNG is seeded by `(match_seed, hand_no, role)` inside the harness so repeated runs on the same deals are reproducible; the engine's fixed 30s bank is exposed without wall-clock charging, matching the baseline's full-sample regime over a 1,000-hand match.