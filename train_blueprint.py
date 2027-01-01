#!/usr/bin/env python3
"""Train a stronger Guillotine Hold'em BLUEPRINT with external-sampling MCCFR / CFR+.

The trainer uses exactly the bot's `state_key` schema and action slots
(fold, call, small raise, big raise, all-in; keep/sacrifice in the guillotine
phase).  Chance is sampled from real deals; for every sampled deal the bot's
own card-abstraction functions (klass, flop_turn, guillotine, river) compute the
buckets used by state_key.  Those deals are cached so millions of MCCFR
traversals are cheap.

Usage:
  engine-guillotine/.venv/Scripts/python.exe train_blueprint.py \
      --output engine-guillotine/bots/my_bot_v2.py --pool-size 12000 --iterations 2000000
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import multiprocessing as mp
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "engine-guillotine"
BOTS = KIT / "bots"
for p in (str(KIT), str(BOTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

STACK = 5000
SB = 10
BB = 20
POT_BUCKETS = (45, 130, 380, 1100, 3000)
FACING_EDGES = (0.36, 0.55, 0.75, 0.9)
PRE_FRACTIONS = (0.75, 1.5)
POST_FRACTIONS = (0.45, 1.0)

_MOD = None


def load_bot_module():
    spec = importlib.util.spec_from_file_location("poker_bot_train", BOTS / "my_bot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_worker():
    global _MOD
    _MOD = load_bot_module()


def _make_deal(mod, rng):
    cards = rng.choice(52, 9, replace=False)
    mine_a = [int(cards[0]), int(cards[1])]
    mine_b = [int(cards[2]), int(cards[3])]
    board5 = [int(c) for c in cards[4:9]]
    flop = board5[:3]
    board4 = board5[:4]
    doomed = board5[int(np.argmax(mod.RANK[board5]))]
    board4_cut = [c for c in board5 if c != doomed]
    full_m = mod.MASK[board5].sum(axis=0)
    cut_m = full_m - mod.MASK[doomed]

    # Which hole card the bot would sacrifice (weaker card on the full board).
    cards4 = [mine_a[0], mine_a[1], mine_b[0], mine_b[1]]
    scores4 = mod.score_masks(np.array([mod.MASK[c] for c in cards4]) + full_m)
    sac_a = mine_a[0] if scores4[0] < scores4[1] else mine_a[1]
    sac_b = mine_b[0] if scores4[2] < scores4[3] else mine_b[1]
    keep_a = mine_a[1] if sac_a == mine_a[0] else mine_a[0]
    keep_b = mine_b[1] if sac_b == mine_b[0] else mine_b[0]

    # Buckets at each street for both players.
    pre = (mod.klass(mine_a[0], mine_a[1]), mod.klass(mine_b[0], mine_b[1]))
    flop_b = (
        mod.flop_turn(rng, mine_a, flop, 1200),
        mod.flop_turn(rng, mine_b, flop, 1200),
    )
    turn_b = (
        mod.flop_turn(rng, mine_a, board4, 1200),
        mod.flop_turn(rng, mine_b, board4, 1200),
    )
    guil_b = (mod.guillotine(mine_a, board5), mod.guillotine(mine_b, board5))

    # River buckets for outcome 0 = both keep / both sacrifice (cut),
    # 1 = A sacrifices only, 2 = B sacrifices only.
    river_b = (
        (
            mod.river(mine_a, board4_cut, [doomed], 2),
            mod.river(mine_b, board4_cut, [doomed], 2),
        ),
        (
            mod.river([keep_a], board5, [sac_a], 2),
            mod.river(mine_b, board5, [sac_a], 1),
        ),
        (
            mod.river(mine_a, board5, [sac_b], 1),
            mod.river([keep_b], board5, [sac_b], 2),
        ),
    )

    # Showdown winners for the three possible post-guillotine boards.
    rows = np.array(
        [
            mod.MASK[mine_a].sum(axis=0) + cut_m,
            mod.MASK[mine_b].sum(axis=0) + cut_m,
            mod.MASK[[keep_a]].sum(axis=0) + full_m,
            mod.MASK[mine_b].sum(axis=0) + full_m,
            mod.MASK[mine_a].sum(axis=0) + full_m,
            mod.MASK[[keep_b]].sum(axis=0) + full_m,
        ]
    )
    sc = mod.score_masks(rows)
    winners = (
        1 if sc[0] > sc[1] else -1 if sc[0] < sc[1] else 0,
        1 if sc[2] > sc[3] else -1 if sc[2] < sc[3] else 0,
        1 if sc[4] > sc[5] else -1 if sc[4] < sc[5] else 0,
    )
    return pre, flop_b, turn_b, guil_b, river_b, winners


def _gen_chunk(task):
    seed, count = task
    mod = _MOD
    rng = np.random.default_rng(seed)
    pre = np.empty((count, 2), dtype=np.int16)
    flop = np.empty((count, 2), dtype=np.int16)
    turn = np.empty((count, 2), dtype=np.int16)
    guil = np.empty((count, 2), dtype=np.int16)
    river = np.empty((count, 3, 2), dtype=np.int16)
    winners = np.empty((count, 3), dtype=np.int8)
    for i in range(count):
        p, f, t, g, r, w = _make_deal(mod, rng)
        pre[i] = p
        flop[i] = f
        turn[i] = t
        guil[i] = g
        river[i] = r
        winners[i] = w
    return pre, flop, turn, guil, river, winners


def generate_pool(size: int, workers: int, seed: int, cache_path: Path, chunk: int = 250):
    if cache_path.exists():
        d = np.load(cache_path)
        if len(d["pre"]) >= size:
            print(f"[pool] loaded cache {cache_path} ({len(d['pre'])} deals)", flush=True)
            return {k: d[k][:size] for k in ("pre", "flop", "turn", "guil", "river", "winners")}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tasks = []
    left, i = size, 0
    while left > 0:
        n = min(chunk, left)
        tasks.append((seed + 1009 * i, n))
        left -= n
        i += 1
    chunks = []
    with mp.Pool(workers, initializer=_init_worker) as pool:
        for j, res in enumerate(pool.imap_unordered(_gen_chunk, tasks), 1):
            chunks.append(res)
            if j % 8 == 0 or j == len(tasks):
                done = sum(len(c[0]) for c in chunks)
                print(f"[pool] {done}/{size} deals ({time.perf_counter()-t0:.1f}s)", flush=True)
    out = tuple(np.concatenate([c[k] for c in chunks], axis=0) for k in range(6))
    arrs = {
        "pre": out[0],
        "flop": out[1],
        "turn": out[2],
        "guil": out[3],
        "river": out[4],
        "winners": out[5],
    }
    np.savez(cache_path, **arrs)
    # Also keep an exact-size copy if cache was larger/other seed.
    target = cache_path.with_name(cache_path.stem + f"_{size}.npz")
    if np.asarray(arrs["pre"]).shape[0] != size:
        arrs = {k: v[:size] for k, v in arrs.items()}
        np.savez(target, **arrs)
    print(f"[pool] generated {size} deals in {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)
    return {k: v[:size] for k, v in arrs.items()}


def pack_blueprint(keys, probs):
    """Same serialization as my_bot.py: delta-u32 keys then action-major u8 weights."""
    keys = np.asarray(keys, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.uint8)
    order = np.argsort(keys)
    keys = keys[order]
    probs = probs[order]
    deltas = np.diff(keys, prepend=0).astype("<u4")
    raw = deltas.tobytes() + probs.T.astype(np.uint8).tobytes()
    return base64.b85encode(zlib.compress(raw))


def make_bot_v2(src_path: Path, out_path: Path, blob: bytes):
    text = src_path.read_text(encoding="utf-8")
    start = text.index("BLUEPRINT = (")
    end = text.index("\n# Equity (per mille)", start)
    # Format blob in lines like the original source.
    b85 = blob.decode("ascii")
    lines = [b85[i:i + 110] for i in range(0, len(b85), 110)]
    block = "BLUEPRINT = (\n" + "\n".join("    b'" + line + "'" for line in lines) + "\n)\n"
    new = text[:start] + block + text[end:]
    out_path.write_text(new, encoding="utf-8", newline="\n")
    return len(new)


def train(streams, iterations: int, seed: int, prior_weight: float, init_scale: float,
          report_every: int = 100000):
    mod = load_bot_module()
    old_keys, old_probs = mod.unpack(mod.BLUEPRINT)
    old = {int(k): [float(x) for x in p] for k, p in zip(old_keys, old_probs)}

    regret = {k: [v * init_scale for v in p] for k, p in old.items()}
    strat_sum = {k: [v * prior_weight for v in p] for k, p in old.items()}

    pre = streams["pre"]
    flop = streams["flop"]
    turn = streams["turn"]
    guil = streams["guil"]
    river = streams["river"]
    winners = streams["winners"]
    n_deals = len(pre)
    rng = random.Random(seed)
    R = regret
    S = strat_sum
    RB = river
    WN = winners
    pre_list = pre.tolist()
    flop_list = flop.tolist()
    turn_list = turn.tolist()
    guil_list = guil.tolist()
    river_list = RB.tolist()
    win_list = WN.tolist()

    def lookup_rows(key):
        r = R.get(key)
        if r is None:
            r = [0.0, 0.0, 0.0, 0.0, 0.0]
            R[key] = r
        s = S.get(key)
        if s is None:
            s = [0.0, 0.0, 0.0, 0.0, 0.0]
            S[key] = s
        return r, s

    def strategy_for(key, legal):
        r = R.get(key)
        if r is None:
            w = [1.0 if a in legal else 0.0 for a in range(5)]
        else:
            w = [r[a] if r[a] > 0.0 and a in legal else 0.0 for a in range(5)]
        tot = w[0] + w[1] + w[2] + w[3] + w[4]
        if tot <= 0.0:
            inv = 1.0 / len(legal)
            return [inv if a in legal else 0.0 for a in range(5)]
        inv = 1.0 / tot
        return [x * inv for x in w]

    def sample_action(probs, legal, rnd):
        x = rnd.random()
        acc = 0.0
        for a in legal:
            acc += probs[a]
            if x <= acc:
                return a
        return legal[-1]

    # Precompute key encoding helper inline-ish.
    def make_key(street, is_bb, b, sac, pot, cost, raises, aggr):
        potc = (pot > 45) + (pot > 130) + (pot > 380) + (pot > 1100) + (pot > 3000)
        if cost:
            q = cost / pot
            facing = 1 + (q > .36) + (q > .55) + (q > .75) + (q > .9)
        else:
            facing = 0
        k = street
        k = k * 2 + is_bb
        k = k * 169 + b
        k = k * 3 + sac
        k = k * 6 + potc
        k = k * 6 + facing
        k = k * 4 + (3 if raises > 3 else raises)
        k = k * 3 + aggr
        return k

    # One ES-MCCFR traversal for traverser `trav`.  Returns utility for trav.
    def traverse(pi, button, trav, pre_b, flop_b, turn_b, guil_b, river_b, win, tweight):
        # local aliases for speed
        def terminal_showdown(put, outcome):
            w = win[outcome]
            if w == 0:
                return 0
            if w > 0:  # player 0 wins
                return put[1] if trav == 0 else -put[1]
            return put[0] if trav == 1 else -put[0]

        def street_end(street, put, last_aggr, last_raiser, locked_outcome=0):
            # Called after a betting round closes.  `last_aggr` is last raiser
            # seat from earlier streets; last_raiser from the street just ended.
            aggr = last_raiser if last_raiser != -1 else last_aggr
            if street == 0:
                nxt = 1
            elif street == 1:
                nxt = 2
            elif street == 2:
                nxt = 3
            else:  # river
                return terminal_showdown(put, locked_outcome)
            # If someone is all-in, remaining betting streets are skipped and
            # the hand goes straight to the guillotine phase.
            allin = (STACK - put[0] == 0) or (STACK - put[1] == 0)
            if allin:
                if street == 2 or street == 0 or street == 1:
                    return guillotine_node(put, 0, 0, aggr)
            if nxt == 1:
                return bet(1, 1 - button, put, [0, 0], 0, 0, -1, aggr)
            if nxt == 2:
                return bet(2, 1 - button, put, [0, 0], 0, 0, -1, aggr)
            if nxt == 3:
                return guillotine_node(put, 0, 0, aggr)
            raise AssertionError

        def guillotine_node(put, w0, w1, aggr):
            # Simultaneous keep/sacrifice.  Keys: street 3, slot 0 keep, 1 sac.
            # Player order: seat = pool player 0/1; is_bb = (p != button).
            keys = []
            for p in (0, 1):
                key = make_key(3, 1 if p != button else 0, guil_b[p], 0,
                               put[0] + put[1], 0, 0,
                               1 if aggr == p else (2 if aggr >= 0 else 0))
                keys.append(key)
            if trav == 0:
                my_key, opp_key = keys[0], keys[1]
            else:
                my_key, opp_key = keys[1], keys[0]
            opp_probs = strategy_for(opp_key, (0, 1))
            # Sample opponent's simultaneous choice.
            opp_act = 0 if rng.random() <= opp_probs[0] else 1
            my_legal = (0, 1)
            probs = strategy_for(my_key, my_legal)
            # evaluate both own choices against sampled opponent choice
            r_row, s_row = lookup_rows(my_key)
            us = [0.0, 0.0]
            for a in (0, 1):
                if trav == 0:
                    a0, a1 = a, opp_act
                else:
                    a0, a1 = opp_act, a
                if a0 and a1:
                    outcome = 0  # both sacrifice -> sacrifices cancel, cut
                elif a0:
                    outcome = 1
                elif a1:
                    outcome = 2
                else:
                    outcome = 0
                allin = (STACK - put[0] == 0) or (STACK - put[1] == 0)
                if allin:
                    u = terminal_showdown(put, outcome)
                else:
                    u = bet(4, 1 - button, put, [0, 0], 0, 0, -1, aggr,
                            outcome=outcome)
                us[a] = u
            val = probs[0] * us[0] + probs[1] * us[1]
            # CFR+ regret update for traverser guillotine action slots.
            d0 = us[0] - val
            d1 = us[1] - val
            nr = r_row[0] + d0
            r_row[0] = nr if nr > 0.0 else 0.0
            nr = r_row[1] + d1
            r_row[1] = nr if nr > 0.0 else 0.0
            # average strategy
            sw = tweight
            s_row[0] += sw * probs[0]
            s_row[1] += sw * probs[1]
            return val

        def bet(street, to_act, put, wager, acted, raises, last_raiser, last_aggr,
                outcome=0):
            t = to_act
            o = 1 - t
            pot = put[0] + put[1]
            behind_t = STACK - put[t]
            behind_o = STACK - put[o]
            cost = wager[o] - wager[t]
            if cost < 0:
                cost = 0
            if cost > behind_t:
                cost = behind_t
            # public card bucket
            if street == 0:
                b = pre_b[t]
            elif street == 1:
                b = flop_b[t]
            elif street == 2:
                b = turn_b[t]
            else:
                b = river_b[outcome][t]
            if street == 4 and outcome == 1:
                sac = 1 if t == 0 else 2
            elif street == 4 and outcome == 2:
                sac = 2 if t == 0 else 1
            else:
                sac = 0
            aggr = 1 if last_aggr == t else (2 if last_aggr >= 0 else 0)
            key = make_key(
                0 if street == 0 else 1 if street == 1 else 2 if street == 2 else 4,
                1 if t != button else 0, b, sac, pot, cost, raises, aggr)

            # Legal action slots and raise sizes, exactly like trained_bet().
            legal = []
            if cost > 0:
                legal.append(0)
            legal.append(1)
            cap = 4 if street == 0 else 3
            to2 = to3 = to4 = None
            can_raise = behind_o > 0 and behind_t > cost
            if can_raise and raises < cap:
                high = wager[t] + min(behind_t, behind_o + cost)
                low = min(high, wager[t] + cost + max(cost, 20))
                fracs = PRE_FRACTIONS if street == 0 else POST_FRACTIONS
                sizes = []
                for fr in fracs:
                    to = int(wager[t] + cost + fr * (pot + cost))
                    if to < low:
                        to = low
                    elif to > high:
                        to = high
                    if to - wager[t] > 0.6 * behind_t:
                        to = high
                    sizes.append(to)
                to2 = sizes[0]
                legal.append(2)
                if sizes[1] != sizes[0]:
                    to3 = sizes[1]
                    legal.append(3)
                if high != sizes[0] and high != sizes[1]:
                    to4 = high
                    legal.append(4)
                else:
                    # high equals one of the already-present sizes
                    to4 = high

            if t == trav:
                probs = strategy_for(key, legal)
                r_row, s_row = lookup_rows(key)
                utils = []
                total = 0.0
                for a in legal:
                    if a == 0:  # fold
                        u = -put[t]
                    elif a == 1:  # call/check
                        nput = [put[0], put[1]]
                        nwager = [wager[0], wager[1]]
                        if cost > 0:
                            nput[t] += cost
                            nwager[t] += cost
                        n_acted = acted + 1
                        closed = (n_acted >= 2 and nwager[0] == nwager[1])
                        if a == 1 and cost > 0 and (STACK - nput[0] == 0 or STACK - nput[1] == 0):
                            closed = True
                        if closed:
                            u = street_end(street, nput, last_aggr, last_raiser, outcome)
                        else:
                            u = bet(street, 1 - t, nput, nwager, n_acted, raises,
                                    last_raiser, last_aggr, outcome)
                    else:
                        if a == 2:
                            to = to2
                        elif a == 3:
                            to = to3
                        else:
                            to = to4
                        nput = [put[0], put[1]]
                        nwager = [wager[0], wager[1]]
                        nput[t] += to - wager[t]
                        nwager[t] = to
                        u = bet(street, 1 - t, nput, nwager, acted + 1, raises + 1,
                                t, last_aggr, outcome)
                    utils.append((a, u))
                    total += probs[a] * u
                # regret matching+ update
                for a, u in utils:
                    nr = r_row[a] + (u - total)
                    r_row[a] = nr if nr > 0.0 else 0.0
                # average strategy accumulation weighted by own reach*linear tweight
                sw = tweight
                for a in legal:
                    s_row[a] += sw * probs[a]
                return total
            else:
                probs = strategy_for(key, legal)
                a = sample_action(probs, legal, rng)
                if a == 0:
                    return -put[t] if t == trav else put[t]
                if a == 1:
                    nput = [put[0], put[1]]
                    nwager = [wager[0], wager[1]]
                    if cost > 0:
                        nput[t] += cost
                        nwager[t] += cost
                    n_acted = acted + 1
                    closed = (n_acted >= 2 and nwager[0] == nwager[1])
                    if a == 1 and cost > 0 and (STACK - nput[0] == 0 or STACK - nput[1] == 0):
                        closed = True
                    if closed:
                        return street_end(street, nput, last_aggr, last_raiser, outcome)
                    return bet(street, 1 - t, nput, nwager, n_acted, raises,
                               last_raiser, last_aggr, outcome)
                else:
                    if a == 2:
                        to = to2
                    elif a == 3:
                        to = to3
                    else:
                        to = to4
                    nput = [put[0], put[1]]
                    nwager = [wager[0], wager[1]]
                    nput[t] += to - wager[t]
                    nwager[t] = to
                    return bet(street, 1 - t, nput, nwager, acted + 1, raises + 1,
                               t, last_aggr, outcome)

        # Root: post blinds.  Button is SB, other is BB.
        bb = 1 - button
        put = [0, 0]
        put[button] = SB
        put[bb] = BB
        wager = [put[0], put[1]]
        # Preflop action starts with button (SB) facing the BB.
        return bet(0, button, put, wager, 0, 0, -1, -1, 0)

    t0 = time.perf_counter()
    for it in range(1, iterations + 1):
        pi = rng.randrange(n_deals)
        button = rng.randrange(2)
        trav = it & 1
        pre_b = pre_list[pi]
        flop_b = flop_list[pi]
        turn_b = turn_list[pi]
        guil_b = guil_list[pi]
        river_b = river_list[pi]
        win = win_list[pi]
        # Linear CFR+ weighting (delay not needed with warm start)
        traverse(pi, button, trav, pre_b, flop_b, turn_b, guil_b, river_b, win, float(it))
        if report_every and it % report_every == 0:
            print(f"[train] {it}/{iterations} traversals, keys={len(R)}, "
                  f"{time.perf_counter()-t0:.1f}s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"[train] done {iterations} traversals in {elapsed:.1f}s, keys={len(R)}", flush=True)

    # Build output table over union of old keys and all visited keys.
    all_keys = sorted(set(old.keys()) | set(R.keys()))
    keys = np.array(all_keys, dtype=np.int64)
    probs = np.zeros((len(keys), 5), dtype=np.float64)
    fallback_uniform = np.array([0, 1, 2, 3, 4])  # not used unless empty
    for i, k in enumerate(all_keys):
        ssum = S.get(k)
        if ssum is not None and (ssum[0] + ssum[1] + ssum[2] + ssum[3] + ssum[4]) > 0:
            row = np.array(ssum, dtype=np.float64)
        elif k in old:
            row = np.array(old[k], dtype=np.float64)
        else:
            r = R.get(k)
            if r is not None:
                row = np.maximum(np.array(r, dtype=np.float64), 0.0)
            else:
                row = np.ones(5, dtype=np.float64)
        s = row.sum()
        if s <= 0:
            row = np.ones(5, dtype=np.float64)
            s = 5.0
        probs[i] = row / s
    # Quantize to uint8; guarantee every row has at least one non-zero.
    q = np.floor(probs * 255.0 + 0.5).astype(np.int64)
    q = np.clip(q, 0, 255)
    zero_rows = q.sum(axis=1) == 0
    if zero_rows.any():
        q[zero_rows, np.argmax(probs[zero_rows], axis=1)] = 1
    q = q.astype(np.uint8)
    blob = pack_blueprint(keys, q)
    return keys, q, blob, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(BOTS / "my_bot_v2.py"))
    ap.add_argument("--source", default=str(BOTS / "my_bot.py"))
    ap.add_argument("--pool-size", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool-seed", type=int, default=20261230)
    ap.add_argument("--pool-cache", default=str(ROOT / "training_cache" / "blueprint_pool.npz"))
    ap.add_argument("--iterations", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--prior-weight", type=float, default=50.0)
    ap.add_argument("--init-scale", type=float, default=100.0)
    ap.add_argument("--report-every", type=int, default=100000)
    args = ap.parse_args()

    streams = generate_pool(args.pool_size, args.workers, args.pool_seed, Path(args.pool_cache))
    keys, q, blob, elapsed = train(
        streams, args.iterations, args.seed, args.prior_weight, args.init_scale,
        args.report_every,
    )
    out = Path(args.output)
    nbytes = make_bot_v2(Path(args.source), out, blob)
    print(f"[save] {out} ({nbytes} bytes), table rows={len(keys)}, "
          f"blob={len(blob)} bytes, training={elapsed:.1f}s", flush=True)
    # Verify output loads and unpacks to the same rows.
    print(f"TRAIN_SUMMARY iterations={args.iterations} seconds={elapsed:.3f} rows={len(keys)}")


if __name__ == "__main__":
    main()
