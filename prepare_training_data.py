#!/usr/bin/env python3
"""Prepare binary pool and old-blueprint files for the C++ CFR+ trainer."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "engine-guillotine"
BOTS = KIT / "bots"
for p in (str(KIT), str(BOTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_blueprint as tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-size", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool-seed", type=int, default=20261230)
    ap.add_argument("--pool-cache", default=str(ROOT / "training_cache" / "blueprint_pool.npz"))
    ap.add_argument("--pool-bin", default=str(ROOT / "training_cache" / "pool.bin"))
    ap.add_argument("--old-bin", default=str(ROOT / "training_cache" / "old_blueprint.bin"))
    args = ap.parse_args()

    streams = tb.generate_pool(args.pool_size, args.workers, args.pool_seed, Path(args.pool_cache))

    # Write pool.bin: int32 n, then each array sequentially.
    out = Path(args.pool_bin)
    with out.open("wb") as f:
        np.array([len(streams["pre"])], dtype="<i4").tofile(f)
        for k in ("pre", "flop", "turn", "guil"):
            np.asarray(streams[k], dtype="<i2").tofile(f)
        np.asarray(streams["river"], dtype="<i2").tofile(f)
        np.asarray(streams["winners"], dtype="<i1").tofile(f)
    print(f"[pool-bin] wrote {out} ({out.stat().st_size} bytes)", flush=True)

    # Extract old blueprint in sorted order.
    spec = importlib.util.spec_from_file_location("poker_bot_old", BOTS / "my_bot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys, probs = mod.unpack(mod.BLUEPRINT)
    keys = np.asarray(keys, dtype="<i4")
    probs = np.asarray(probs, dtype=np.uint8)
    old = Path(args.old_bin)
    with old.open("wb") as f:
        np.array([len(keys)], dtype="<i4").tofile(f)
        keys.tofile(f)
        probs.tofile(f)
    print(f"[old-bin] wrote {old} rows={len(keys)} keys={keys[0]}..{keys[-1]}", flush=True)


if __name__ == "__main__":
    main()
