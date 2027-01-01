# Guillotine Blueprint Retrain Report

So the job was to retrain the 41,007-row `BLUEPRINT` lookup table with more MCCFR / CFR+ traversals, keep the exact same `state_key` layout and 5 action slots (`fold, call/check, small raise, big raise, all-in`), and only save the new candidate as `engine-guillotine/bots/my_bot_v2.py`.

I generated a 12,000-deal cached pool and trained with a C++ external-sampling MCCFR trainer. The run that I kept was 5,000,000 total iterations on 4 threads (1,250,000 per thread), seed base 20261230, and it took 73.35 seconds for training. I ended up going with non-clamped regrets, linear averaging, unweighted reach averaging, and `init_scale=3000`. The earlier CFR+ runs was drifting too much toward noisy folding/raising and was much weaker head-to-head, so I dropped them.

The final output still has the exact same 41,007 keys and 41,007 normalized probability rows. `my_bot.py` and `frozen_my_bot_snapshot.py` was left untouched; their SHA-256 hashes matched before and after (`7183d565...` and `32ac5e39...`). The new bot is still self-contained and it dont read any files at runtime. I also ran the kit's `dealer check` on it and it passed: UTF-8, compiles, imports, and played 100 hands against `house:caller` with 0 illegal actions and 0 timeouts.

## Evaluation

Harness setup: 5 matches x 1,000 hands = 5,000 hands per matchup, seed base 20261230, candidate `engine-guillotine/bots/my_bot_v2.py`.

- Head-to-head vs `my_bot.py`: **+1.6 BB/100**, SE **43.8**. That's basically a wash, no real edge either way in 5k hands.
- Vs Nit/Overfolder: **+139.2 BB/100**, SE **34.1**, with 0 illegal actions and 0 exceptions.

For reference, the old `my_bot.py` baseline scored +110.6 BB/100 (SE 28.3) vs Nit over the same 5,000 hands. So the new blueprint looks a bit better there, but the error bars still overlap alot, so I wouldnt call it a proven huge jump from 5k hands alone. The main useful thing is it is competitive again instead of the early 10M run that was losing badly.

## Files

- Final candidate: `engine-guillotine/bots/my_bot_v2.py`
- Same exact file copied for the main repo push: `submission/my_bot_v2.py` (since `engine-guillotine` is its own nested git checkout)
- Trainer: `train_blueprint.cpp` / `train_blueprint_cpp.exe`
- Pool/export/build helpers: `prepare_training_data.py`, `build_bot_v2.py`, `train_blueprint.py`
- Evaluation helpers: `eval_harness.py`, `eval_abstract.py`, `eval_abstract_paired.py`, `validate_sim.py`
- Final harness summaries: `eval_results/final_my_bot_v2_5k_frozen_snapshot/summary.json` and `eval_results/final_my_bot_v2_5k_nit_overfolder/summary.json`

I didnt commit the caches, venv, or the unrelated interview stuff, because that would make the repo huge and messy.
