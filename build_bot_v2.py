#!/usr/bin/env python3
"""Build engine-guillotine/bots/my_bot_v2.py from trained probability table."""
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
    ap.add_argument("--source", default=str(BOTS / "my_bot.py"))
    ap.add_argument("--trained", default=str(ROOT / "training_cache" / "trained_probs.bin"))
    ap.add_argument("--output", default=str(BOTS / "my_bot_v2.py"))
    args = ap.parse_args()

    with open(args.trained, "rb") as f:
        n = int(np.fromfile(f, dtype="<i4", count=1)[0])
        keys = np.fromfile(f, dtype="<i4", count=n).astype(np.int64)
        probs = np.fromfile(f, dtype="<f8", count=n * 5).reshape(n, 5)

    q = np.floor(probs * 255.0 + 0.5).astype(np.int64)
    q = np.clip(q, 0, 255)
    zero_rows = q.sum(axis=1) == 0
    if zero_rows.any():
        q[zero_rows, np.argmax(probs[zero_rows], axis=1)] = 1
    q = q.astype(np.uint8)

    blob = tb.pack_blueprint(keys, q)
    out = Path(args.output)
    nbytes = tb.make_bot_v2(Path(args.source), out, blob)
    print(f"[build] {out} bytes={nbytes} rows={n} blob={len(blob)}")

    # Verify it loads and decodes to the same keys / quantized weights.
    spec = importlib.util.spec_from_file_location("poker_bot_v2_check", out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    k2, p2 = mod.unpack(mod.BLUEPRINT)
    if len(k2) != n or not np.array_equal(k2, keys) or not np.array_equal(p2, q):
        raise SystemExit("verification failed for generated bot")
    print(f"[verify] rows={len(k2)} row_sum_range={int(p2.sum(axis=1).min())}..{int(p2.sum(axis=1).max())}")


if __name__ == "__main__":
    main()
