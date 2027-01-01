#!/usr/bin/env python3
"""Paired abstract-pool comparison of blueprint tables on a held-out deal pool."""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import eval_abstract as ea


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "training_cache" / "blueprint_pool.npz"))
    ap.add_argument("--hands", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--old", default=str(ROOT / "engine-guillotine" / "bots" / "my_bot.py"))
    ap.add_argument("candidates", nargs="+")
    args = ap.parse_args()

    d = np.load(args.pool)
    deals = [
        (d["pre"][i], d["flop"][i], d["turn"][i], d["guil"][i], d["river"][i], d["winners"][i])
        for i in range(len(d["pre"]))
    ]
    old_tab = ea.load_table(args.old)
    for cand in args.candidates:
        p = Path(cand)
        if not p.is_absolute():
            p = ROOT / "engine-guillotine" / "bots" / cand
        t_cand = ea.load_table(p)
        rng = random.Random(args.seed)
        s = 0.0
        s2 = 0.0
        t0 = time.time()
        for i in range(args.hands):
            dd = deals[i % len(deals)]
            button = i & 1
            a = ea.play(dd, button, t_cand, old_tab, rng)
            b = ea.play(dd, button, old_tab, t_cand, rng)
            pay = a - b
            s += pay
            s2 += pay * pay
        m = s / args.hands
        se = ((s2 / args.hands - m * m) ** 0.5) / (args.hands ** 0.5)
        print(
            f"{p.name:28s} chips/hand={m:8.2f} se={se:5.2f} "
            f"BB/100={m * 5:8.1f} SE={se * 5:5.1f} sec={time.time() - t0:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
