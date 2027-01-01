#!/usr/bin/env python3
"""Deterministic Guillotine Hold'em evaluation harness.

Runs a bot (default: engine-guillotine/bots/my_bot.py) in-process through the
kit's real pkbot.rules state machine against six deterministic opponent
archetypes.  This avoids subprocess/IPC overhead while preserving the exact
PokerState views, rules, showdown scoring, and action coercion used by the
engine.

Default benchmark: 5 matches x 1,000 hands = 5,000 hands per matchup.
Outputs mean chips/hand, BB/100, standard errors, 95% CIs, and full traces of
the 20 biggest losing hands.

Run with the kit's venv Python:
    engine-guillotine/.venv/Scripts/python.exe eval_harness.py
The script also re-execs into that Python automatically when available.
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_KIT = SCRIPT_DIR / "engine-guillotine"
DEFAULT_BOT = DEFAULT_KIT / "bots" / "my_bot.py"
DEFAULT_SNAPSHOT = DEFAULT_KIT / "bots" / "frozen_my_bot_snapshot.py"
DEFAULT_OUTPUT = SCRIPT_DIR / "eval_results"

ARCHETYPES = [
    ("calling_station", "Calling Station"),
    ("nit_overfolder", "Nit/Overfolder"),
    ("maniac_3bettor", "Maniac/3-bettor"),
    ("overbettor", "Overbettor"),
    ("random", "Random"),
    ("frozen_snapshot", "Frozen Snapshot"),
]
ARCHETYPE_LABELS = dict(ARCHETYPES)
ARCHETYPE_KEYS = [k for k, _ in ARCHETYPES]

DEFAULT_MATCHES = 5
DEFAULT_MATCH_HANDS = 1000
DEFAULT_SEED = 20261230
DEFAULT_BANK_MS = 30000
DEFAULT_KEEP_TOP = 20

# ---------------------------------------------------------------------------
# Runtime bootstrap
# ---------------------------------------------------------------------------


def _kit_from_argv(argv):
    kit = DEFAULT_KIT
    for i, arg in enumerate(argv):
        if arg == "--kit" and i + 1 < len(argv):
            kit = Path(argv[i + 1])
        elif arg.startswith("--kit="):
            kit = Path(arg.split("=", 1)[1])
    return kit.resolve()


def _deps_available():
    try:
        import numpy  # noqa: F401
        import eval52  # noqa: F401
        import eval7  # noqa: F401
        return True
    except Exception:
        return False


def _maybe_reexec():
    if _deps_available():
        return
    kit = _kit_from_argv(sys.argv[1:])
    venv_py = kit / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv_py.exists() and Path(sys.executable).resolve() != venv_py.resolve():
        proc = subprocess.run([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise SystemExit(proc.returncode)
    raise SystemExit(
        "eval_harness.py needs numpy, eval52, eval7, and pkbot. "
        f"Expected the kit venv at {venv_py}. Run engine-guillotine setup first."
    )


_RT = None


class _Runtime:
    pass


def _load_runtime(kit_dir):
    """Import the kit's rules, views, state classes, and scoring once."""
    global _RT
    if _RT is not None:
        return _RT

    kit = Path(kit_dir).resolve()
    bots = kit / "bots"
    for path in (str(kit), str(bots)):
        if path not in sys.path:
            sys.path.insert(0, path)

    import numpy as np
    import pkbot
    from pkbot import rules
    from pkbot import actions as pk_actions
    from pkbot.hands import handtype, score
    from pkbot.states import GameInfo, PokerState
    from engine import view as view_mod
    from engine.view import result as make_result
    from engine.view import view as make_view

    rt = _Runtime()
    rt.np = np
    rt.pkbot = pkbot
    rt.rules = rules
    rt.actions = pk_actions
    rt.GameInfo = GameInfo
    rt.PokerState = PokerState
    rt.score = score
    rt.handtype = handtype
    rt.make_view = make_view
    rt.make_result = make_result
    rt.ActionFold = pk_actions.ActionFold
    rt.ActionCall = pk_actions.ActionCall
    rt.ActionCheck = pk_actions.ActionCheck
    rt.ActionRaise = pk_actions.ActionRaise
    rt.ActionKeep = pk_actions.ActionKeep
    rt.ActionSacrifice = pk_actions.ActionSacrifice
    _RT = rt
    return rt


_MODULE_CACHE = {}


def _load_bot_module(path):
    path = Path(path).resolve()
    key = str(path)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    name = f"_harness_bot_{digest}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load bot module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[key] = module
    return module


def _bot_class(module):
    cls = getattr(module, "MyBot", None)
    if cls is not None:
        return cls
    for value in vars(module).values():
        if isinstance(value, type) and callable(getattr(value, "get_move", None)):
            return value
    raise RuntimeError(f"no bot class with get_move found in {module.__file__}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------


def _derive_seed(base, archetype_index, match_index):
    raw = hashlib.blake2b(
        f"{base}:{archetype_index}:{match_index}".encode("utf-8"), digest_size=4
    ).digest()
    return int.from_bytes(raw, "little") & 0x7FFFFFFF


def _hand_seed(match_seed, hand_no, role):
    raw = hashlib.blake2b(
        f"{match_seed}:{hand_no}:{role}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(raw, "little")


def _rand01(*parts):
    raw = hashlib.blake2b(
        "|".join(str(p) for p in parts).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(raw, "little") / float(1 << 64)


def _state_sig(state):
    return "|".join(
        (
            str(state.view.get("hand")),
            str(state.view.get("seat")),
            str(state.street_cards),
            str(state.phase),
            ",".join(state.my_hand),
            ",".join(state.board),
            str(len(state.history)),
            str(state.pot),
            str(state.cost_to_call),
        )
    )


def _seed_bot_rng(rt, bot, seed):
    """Make stochastic bots reproducible without touching their source."""
    if not hasattr(bot, "rng"):
        return
    try:
        bot.rng = rt.np.random.default_rng(seed)
    except Exception:
        # A custom rng is left alone; archetypes are stateless/deterministic.
        pass


# ---------------------------------------------------------------------------
# Deterministic opponent archetypes
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
_HAND_TYPES = [
    "High Card",
    "Pair",
    "Two Pair",
    "Trips",
    "Straight",
    "Flush",
    "Full House",
    "Quads",
    "Straight Flush",
]
_STRONG_TYPES = set(_HAND_TYPES[1:])


def _preflop_strength(cards):
    hi, lo = sorted((RANKS.index(c[0]) for c in cards), reverse=True)
    if hi == lo:
        return 0.6 + hi / 30.0
    return (hi + lo) / 24.0 + (0.05 if cards[0][1] == cards[1][1] else 0.0)


class _Archetype:
    def __init__(self, rt):
        self.rt = rt

    def on_hand_start(self, game_info, state):
        pass

    def on_hand_end(self, game_info, state):
        pass

    def _base(self, state):
        return (
            state.my_wager + state.cost_to_call
        )

    def _raise_to(self, state, amount):
        lo, hi = state.raise_bounds
        return self.rt.ActionRaise(int(max(lo, min(hi, round(amount)))))

    def _pot_raise(self, state, fraction):
        return self._raise_to(
            state,
            state.my_wager
            + state.cost_to_call
            + fraction * (state.pot + state.cost_to_call),
        )

    def _sensible_guillotine(self, state, margin=0.0):
        rt = self.rt
        cut_board = [c for c in state.board if c != state.doomed_card]
        keep = rt.score(list(state.my_hand) + cut_board)
        best_score, best_card = None, None
        for card in state.my_hand:
            left = [c for c in state.my_hand if c != card]
            value = rt.score(left + list(state.board))
            if best_score is None or value > best_score:
                best_score, best_card = value, card
        if best_card is not None and best_score > keep + margin:
            return rt.ActionSacrifice(best_card)
        return rt.ActionKeep()


class CallingStation(_Archetype):
    """Checks/calls every bet, never folds or raises, always keeps."""

    def get_move(self, game_info, state):
        if state.phase == "guillotine":
            return self.rt.ActionKeep()
        if state.can_act(self.rt.ActionCheck):
            return self.rt.ActionCheck()
        return self.rt.ActionCall()


class NitOverfolder(_Archetype):
    """Plays a narrow range and folds to most pressure."""

    def get_move(self, game_info, state):
        rt = self.rt
        if state.phase == "guillotine":
            return self._sensible_guillotine(state)
        cost = state.cost_to_call
        if state.street == "pre-flop":
            strength = _preflop_strength(state.my_hand)
            if cost == 0:
                if state.can_act(rt.ActionRaise) and strength > 0.92:
                    return self._raise_to(state, 3 * max(20, state.opp_wager))
                return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
            if strength < 0.56:
                return rt.ActionFold()
            if state.can_act(rt.ActionRaise) and strength > 0.86:
                return self._raise_to(state, 3 * max(20, state.opp_wager))
            if strength > 0.68 or cost <= max(20, int(0.15 * state.pot)):
                return rt.ActionCall()
            return rt.ActionFold()

        made = rt.handtype(rt.score(list(state.my_hand) + list(state.board)))
        board_made = (
            rt.handtype(rt.score(list(state.board)))
            if len(state.board) >= 5
            else "High Card"
        )
        strong = made in _STRONG_TYPES and made != board_made
        if cost == 0:
            if state.can_act(rt.ActionRaise) and strong and _rand01(_state_sig(state), "nit-bet") < 0.55:
                return self._pot_raise(state, 0.65)
            return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
        if strong and _rand01(_state_sig(state), "nit-raise") < 0.25 and state.can_act(rt.ActionRaise):
            return self._pot_raise(state, 0.75)
        if strong and cost <= max(100, int(0.4 * state.pot)):
            return rt.ActionCall()
        if cost <= max(20, int(0.12 * state.pot)) and _rand01(_state_sig(state), "nit-peel") < 0.4:
            return rt.ActionCall()
        return rt.ActionFold()


class ManiacThreeBettor(_Archetype):
    """Raises and 3-bets constantly, calls wide when raised."""

    def get_move(self, game_info, state):
        rt = self.rt
        sig = _state_sig(state)
        r = _rand01(sig, "maniac")
        if state.phase == "guillotine":
            return self._sensible_guillotine(state, margin=-0.05)
        cost = state.cost_to_call
        if state.street == "pre-flop":
            if state.can_act(rt.ActionRaise):
                facing_raise = any(
                    e.get("by") == "opp" and e.get("action") == "raise"
                    for e in state.history
                )
                freq = 0.72 if facing_raise else 0.8
                if r < freq:
                    target = max(
                        3 * max(20, state.opp_wager),
                        state.my_wager + cost + 0.85 * (state.pot + cost),
                    )
                    return self._raise_to(state, target)
            if cost == 0:
                return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
            return rt.ActionCall()

        if state.can_act(rt.ActionRaise) and r < (0.68 if cost == 0 else 0.58):
            return self._pot_raise(state, 0.9)
        if cost == 0:
            return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
        if r < 0.9:
            return rt.ActionCall()
        return rt.ActionFold()


class Overbettor(_Archetype):
    """Frequently blasts huge overbets (>500 chips and >2.5x pot)."""

    def get_move(self, game_info, state):
        rt = self.rt
        sig = _state_sig(state)
        r = _rand01(sig, "overbet")
        if state.phase == "guillotine":
            return rt.ActionKeep()
        cost = state.cost_to_call
        if state.can_act(rt.ActionRaise) and r < 0.55:
            if state.street == "pre-flop":
                target = max(650, state.my_wager + cost + 3.0 * (state.pot + cost))
            else:
                target = state.my_wager + cost + max(550, 3.0 * (state.pot + cost))
            return self._raise_to(state, target)
        if state.can_act(rt.ActionRaise) and r < 0.75:
            return self._pot_raise(state, 0.8)
        if cost == 0:
            return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
        return rt.ActionCall() if r < 0.72 else rt.ActionFold()


class RandomArchetype(_Archetype):
    """Uniform random legal action; raises random sizes; random sacrifices."""

    def get_move(self, game_info, state):
        rt = self.rt
        sig = _state_sig(state)
        legal = sorted(state.view.get("legal_actions") or [])
        if not legal:
            return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()
        kind = legal[min(len(legal) - 1, int(_rand01(sig, "rand-kind") * len(legal)))]
        if kind == "fold":
            return rt.ActionFold()
        if kind == "check":
            return rt.ActionCheck()
        if kind == "call":
            return rt.ActionCall()
        if kind == "keep":
            return rt.ActionKeep()
        if kind == "sacrifice":
            cards = list(state.my_hand)
            idx = min(len(cards) - 1, int(_rand01(sig, "rand-sac") * len(cards)))
            return rt.ActionSacrifice(cards[idx])
        if kind == "raise":
            lo, hi = state.raise_bounds
            if _rand01(sig, "rand-shove") < 0.1:
                amount = hi
            else:
                top = min(hi, max(lo, lo * 3))
                amount = lo + int(_rand01(sig, "rand-raise") * (top - lo + 1))
            return rt.ActionRaise(int(max(lo, min(hi, amount))))
        return rt.ActionCheck() if state.can_act(rt.ActionCheck) else rt.ActionCall()


def _make_archetype(name, rt):
    classes = {
        "calling_station": CallingStation,
        "nit_overfolder": NitOverfolder,
        "maniac_3bettor": ManiacThreeBettor,
        "overbettor": Overbettor,
        "random": RandomArchetype,
    }
    if name in classes:
        return classes[name](rt)
    raise KeyError(f"unknown in-process archetype: {name}")


# ---------------------------------------------------------------------------
# Engine-equivalent in-process play
# ---------------------------------------------------------------------------


def _normalize_action(rt, raw):
    """Mirror pkbot.runner.encode + engine._action's coercion."""
    if raw is None:
        return None
    classes = rt.actions.NAMES
    name = None
    for cls in type(raw).__mro__:
        if cls in classes:
            name = classes[cls]
            break
    if name is None:
        return None
    if name == "raise":
        amount = getattr(raw, "amount", None)
        if isinstance(amount, bool):
            return None
        if isinstance(amount, int):
            amount = int(amount)
        elif isinstance(amount, float):
            if not amount.is_integer():
                return None
            amount = int(amount)
        else:
            # numpy integer or integral real
            try:
                if not float(amount).is_integer():
                    return None
                amount = int(amount)
            except Exception:
                return None
        return rt.rules.Action(name, to=amount)
    if name == "sacrifice":
        return rt.rules.Action(name, card=getattr(raw, "card", None))
    return rt.rules.Action(name)


def _ask(rt, bot, hand, seat, hand_no, bankroll, bank_ms):
    view = rt.make_view(hand, seat, hand_no, bankroll[seat], bank_ms, asking=True)
    state = rt.PokerState(view)
    info = rt.GameInfo(float(bankroll[seat]), bank_ms / 1000.0, hand_no)
    try:
        raw = bot.get_move(info, state)
    except Exception as exc:  # engine: crash/exception becomes default action, forced 'i'
        return None, "i", f"{type(exc).__name__}: {exc}"
    action = _normalize_action(rt, raw)
    if action is None or not rt.rules.is_legal(hand, seat, action):
        return action, "i", f"illegal action {raw!r}"
    return action, None, None


def _enrich_history(rt, hand):
    rules = rt.rules
    pot = 0
    street = None
    wager = {"a": 0, "b": 0}
    out = []
    for e in hand.history:
        if e["street"] != street:
            street = e["street"]
            wager = {"a": 0, "b": 0}
        seat = e["seat"]
        other = rules.other(seat)
        action = e["action"]
        if action in ("keep", "sacrifice"):
            street_name = "guillotine"
        else:
            street_name = {0: "pre-flop", 3: "flop", 4: "turn", 5: "river"}.get(
                street, f"street-{street}"
            )
        item = {
            "order": len(out) + 1,
            "street": street,
            "street_name": street_name,
            "seat": seat,
            "actor": "candidate" if seat == "a" else "opponent",
            "action": action,
            "pot_before": pot,
            "wager_before": dict(wager),
            "cost_to_call_before": max(0, wager[other] - wager[seat]),
        }
        if "to" in e:
            item["to"] = e["to"]
        if "card" in e:
            item["card"] = e["card"]
        if "forced" in e:
            item["forced"] = e["forced"]
        if "to" in e:
            pot += e["to"] - wager[seat]
            wager[seat] = e["to"]
        item["pot_after"] = pot
        item["wager_after"] = dict(wager)
        out.append(item)
    return out


def _make_hand_record(rt, hand, matchup, match_seed, match_index, hand_no):
    rules = rt.rules
    final_a = list(hand.holes["a"])
    final_b = list(hand.holes["b"])
    score_a = rt.score(final_a + list(hand.board))
    score_b = rt.score(final_b + list(hand.board))
    return {
        "matchup": matchup,
        "matchup_label": ARCHETYPE_LABELS[matchup],
        "match_seed": match_seed,
        "match_index": match_index,
        "hand_no": hand_no,
        "payoff": hand.net["a"],
        "net": {"a": hand.net["a"], "b": hand.net["b"]},
        "showdown": hand.showdown,
        "dealt": {
            "a": list(hand.dealt["a"]) if hand.dealt else [],
            "b": list(hand.dealt["b"]) if hand.dealt else [],
        },
        "final_holes": {"a": final_a, "b": final_b},
        "board_dealt": list(hand.dealt_board),
        "final_board": list(hand.board),
        "doomed_card": hand.doomed,
        "cut_card": hand.cut,
        "sacrificed": {"a": hand.sacrificed["a"], "b": hand.sacrificed["b"]},
        "final_hand_type": {"a": rt.handtype(score_a), "b": rt.handtype(score_b)},
        "final_score": {"a": int(score_a), "b": int(score_b)},
        "history": _enrich_history(rt, hand),
    }


def _record_sort_key(record):
    return (record["payoff"], record["match_seed"], record["hand_no"], record["matchup"])


def _top_insert(top, record, keep=DEFAULT_KEEP_TOP):
    key = _record_sort_key(record)
    if len(top) < keep:
        bisect.insort(top, (key, record))
    elif key < top[-1][0]:
        bisect.insort(top, (key, record))
        top.pop()


def _run_one_match(rt, candidate_cls, opponent_factory, matchup, match_seed, match_index,
                   match_hands, bank_ms, top):
    rules = rt.rules
    game = rules.Game(hands=match_hands, stack=5000, sb=10, bb=20)
    candidate = candidate_cls()
    opponent = opponent_factory()

    bankroll = {"a": 0, "b": 0}
    payoffs = []
    illegal_actions = 0
    exceptions = []

    for hand_no in range(1, match_hands + 1):
        hand = rules.new_hand(
            game, rules.button_for(hand_no), rules.shuffled_deck(match_seed, hand_no)
        )
        bots = {"a": candidate, "b": opponent}

        # hand_start for both, then seed harness-stochastic bots identically by
        # (match seed, hand number, seat-role).  This does not modify bot source.
        for seat in rules.SEATS:
            bot = bots[seat]
            view = rt.make_view(hand, seat, hand_no, bankroll[seat], bank_ms, asking=False)
            state = rt.PokerState(view)
            info = rt.GameInfo(float(bankroll[seat]), bank_ms / 1000.0, hand_no)
            try:
                if hasattr(bot, "on_hand_start"):
                    bot.on_hand_start(info, state)
            except Exception as exc:
                exceptions.append(f"hand_start {seat}: {type(exc).__name__}: {exc}")
            role = "candidate" if seat == "a" else f"opponent:{matchup}"
            _seed_bot_rng(
                rt, bot, _hand_seed(match_seed, hand_no, f"{role}:{seat}")
            )

        while hand.phase != "over":
            if hand.phase == "bet":
                seat = hand.to_act
                bot = bots[seat]
                action, forced, err = _ask(
                    rt, bot, hand, seat, hand_no, bankroll, bank_ms
                )
                if forced:
                    illegal_actions += 1
                if err:
                    exceptions.append(f"hand {hand_no} {seat}: {err}")
                hand = rules.play_bet(hand, action, forced)
            else:  # guillotine: both see the same pre-choice state
                choices = {}
                forced_map = {}
                for seat in rules.SEATS:
                    action, forced, err = _ask(
                        rt, bots[seat], hand, seat, hand_no, bankroll, bank_ms
                    )
                    choices[seat] = action
                    if forced:
                        forced_map[seat] = forced
                        illegal_actions += 1
                    if err:
                        exceptions.append(f"hand {hand_no} guillotine {seat}: {err}")
                hand = rules.play_guillotine(hand, choices, forced_map)

        for seat in rules.SEATS:
            bankroll[seat] += hand.net[seat]

        for seat in rules.SEATS:
            bot = bots[seat]
            view = rt.make_view(hand, seat, hand_no, bankroll[seat], bank_ms, asking=False)
            state = rt.PokerState(view, rt.make_result(hand, seat))
            info = rt.GameInfo(float(bankroll[seat]), bank_ms / 1000.0, hand_no)
            try:
                if hasattr(bot, "on_hand_end"):
                    bot.on_hand_end(info, state)
            except Exception as exc:
                exceptions.append(f"hand_end {seat}: {type(exc).__name__}: {exc}")

        payoff = int(hand.net["a"])
        payoffs.append(payoff)
        key = (payoff, match_seed, hand_no, matchup)
        if len(top) < DEFAULT_KEEP_TOP or key < top[-1][0]:
            record = _make_hand_record(rt, hand, matchup, match_seed, match_index, hand_no)
            _top_insert(top, record)

    return payoffs, illegal_actions, exceptions


def _run_matchup_worker(args):
    (kit_dir, bot_path, snapshot_path, matchup, matches, match_hands, seed_base,
     archetype_index, bank_ms) = args
    started = time.perf_counter()
    rt = _load_runtime(kit_dir)
    candidate_module = _load_bot_module(bot_path)
    candidate_cls = _bot_class(candidate_module)

    if matchup == "frozen_snapshot":
        snapshot_module = _load_bot_module(snapshot_path)
        snapshot_cls = _bot_class(snapshot_module)
        opponent_factory = lambda: snapshot_cls()
    else:
        opponent_factory = lambda: _make_archetype(matchup, rt)

    all_payoffs = []
    illegal_actions = 0
    exceptions = []
    top = []

    for match_index in range(matches):
        match_seed = _derive_seed(seed_base, archetype_index, match_index)
        payoffs, illegal, errs = _run_one_match(
            rt,
            candidate_cls,
            opponent_factory,
            matchup,
            match_seed,
            match_index,
            match_hands,
            bank_ms,
            top,
        )
        all_payoffs.extend(payoffs)
        illegal_actions += illegal
        exceptions.extend(errs)

    n = len(all_payoffs)
    mean = statistics.fmean(all_payoffs) if n else float("nan")
    std = statistics.stdev(all_payoffs) if n > 1 else float("nan")
    se = std / math.sqrt(n) if n > 1 else float("nan")
    # One big blind is 20 chips; BB/100 = mean_chips_per_hand / 20 * 100.
    bb_per_100 = mean * 5.0
    se_bb_per_100 = se * 5.0
    return {
        "matchup": matchup,
        "label": ARCHETYPE_LABELS[matchup],
        "hands": n,
        "total_chips": sum(all_payoffs),
        "mean_chips": mean,
        "std_chips": std,
        "se_chips": se,
        "bb_per_100": bb_per_100,
        "se_bb_per_100": se_bb_per_100,
        "ci95_low_chips": mean - 1.96 * se,
        "ci95_high_chips": mean + 1.96 * se,
        "illegal_actions": illegal_actions,
        "exception_count": len(exceptions),
        "exceptions": exceptions[:20],
        "elapsed_s": time.perf_counter() - started,
        "payoffs": all_payoffs,
        "top20": [record for _, record in top],
        "match_seeds": [
            _derive_seed(seed_base, archetype_index, i) for i in range(matches)
        ],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _format_hand_record(record):
    lines = []
    lines.append(
        f"=== {record['matchup_label']} | seed={record['match_seed']} "
        f"match={record['match_index']} hand={record['hand_no']} | "
        f"payoff={record['payoff']:+d} chips ==="
    )
    d = record["dealt"]
    fh = record["final_holes"]
    lines.append(f"Dealt: A(candidate)={''.join(d['a'])}  B(opponent)={''.join(d['b'])}")
    lines.append(
        f"Final holes: A={''.join(fh['a'])}  B={''.join(fh['b'])}  "
        f"board_dealt={''.join(record['board_dealt'])}  "
        f"final_board={''.join(record['final_board'])}"
    )
    lines.append(
        f"doomed={record['doomed_card']} cut={record['cut_card']} "
        f"sacrificed A={record['sacrificed']['a']} B={record['sacrificed']['b']} "
        f"showdown={record['showdown']}"
    )
    lines.append(
        "Final hands: "
        f"A={record['final_hand_type']['a']} (score {record['final_score']['a']})  "
        f"B={record['final_hand_type']['b']} (score {record['final_score']['b']})"
    )
    lines.append("Actions:")
    for e in record["history"]:
        extra = ""
        if "to" in e:
            extra += f" to={e['to']}"
        if "card" in e:
            extra += f" card={e['card']}"
        if "forced" in e:
            extra += f" FORCED={e['forced']}"
        lines.append(
            f"  {e['order']:>2}. {e['street_name']:<10} "
            f"{e['actor']:<9} {e['action']:<9}{extra} | "
            f"pot_before={e['pot_before']} cost_before={e['cost_to_call_before']} "
            f"pot_after={e['pot_after']}"
        )
    lines.append("")
    return "\n".join(lines)


def _write_top20_files(out_dir, global_top, results):
    txt = [
        "Top 20 biggest losing hands (candidate seat A) across all matchups",
        "=" * 78,
        "",
    ]
    for rec in global_top:
        txt.append(_format_hand_record(rec))
    (out_dir / "top20_losing_hands.txt").write_text("\n".join(txt), encoding="utf-8")
    (out_dir / "top20_losing_hands.json").write_text(
        json.dumps(global_top, indent=2), encoding="utf-8"
    )
    for key, value in results.items():
        top = value["top20"]
        lines = [f"Top 20 biggest losing hands vs {value['label']} ({key})", "=" * 78, ""]
        for rec in top:
            lines.append(_format_hand_record(rec))
        (out_dir / f"top20_{key}.txt").write_text("\n".join(lines), encoding="utf-8")
        (out_dir / f"top20_{key}.json").write_text(
            json.dumps(top, indent=2), encoding="utf-8"
        )


def _print_table(results, stream=sys.stdout):
    print(
        f"{'Opponent':<20} {'Hands':>6} {'ChipEV/hand':>12} {'SE':>8} "
        f"{'BB/100':>10} {'SE_BB100':>9}  {'95% CI (chips/hand)':<23}",
        file=stream,
    )
    print("-" * 100, file=stream)
    for key, _ in ARCHETYPES:
        if key not in results:
            continue
        r = results[key]
        print(
            f"{r['label']:<20} {r['hands']:>6d} {r['mean_chips']:>12.2f} "
            f"{r['se_chips']:>8.2f} {r['bb_per_100']:>10.1f} "
            f"{r['se_bb_per_100']:>9.1f}  "
            f"[{r['ci95_low_chips']:>8.2f}, {r['ci95_high_chips']:>8.2f}]",
            file=stream,
        )


def _write_report(out_dir, metadata, results):
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_results = {}
    for key, value in results.items():
        item = dict(value)
        item.pop("payoffs", None)
        item["top20_file"] = f"top20_{key}.txt"
        clean_results[key] = item

    global_pool = []
    for value in results.values():
        global_pool.extend(value["top20"])
    global_top = sorted(global_pool, key=_record_sort_key)[:DEFAULT_KEEP_TOP]
    _write_top20_files(out_dir, global_top, results)

    summary = {
        "metadata": metadata,
        "results": clean_results,
        "global_top20_file": "top20_losing_hands.txt",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    md = [
        "# Guillotine Bot Baseline Evaluation",
        "",
        f"- Generated: {metadata['timestamp_utc']}",
        f"- Candidate: `{metadata['bot_path']}` (sha256 `{metadata['bot_sha256']}`)",
        f"- Frozen snapshot: `{metadata['snapshot_path']}` "
        f"(sha256 `{metadata['snapshot_sha256']}`)",
        f"- Hands per matchup: {metadata['hands_per_matchup']} "
        f"({metadata['matches_per_matchup']} matches x {metadata['match_hands']} hands)",
        f"- Seed base: {metadata['seed_base']}",
        f"- Time model: {metadata['time_model']}",
        "",
        "| Opponent | Hands | Chip EV/hand | SE | BB/100 | SE BB/100 | 95% CI chips/hand |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _ in ARCHETYPES:
        if key not in results:
            continue
        r = results[key]
        md.append(
            f"| {r['label']} | {r['hands']} | {r['mean_chips']:.2f} | "
            f"{r['se_chips']:.2f} | {r['bb_per_100']:.1f} | "
            f"{r['se_bb_per_100']:.1f} | "
            f"[{r['ci95_low_chips']:.2f}, {r['ci95_high_chips']:.2f}] |"
        )
    md += [
        "",
        f"Top 20 losing-hand traces: `{out_dir / 'top20_losing_hands.txt'}`",
        f"Machine-readable summary: `{out_dir / 'summary.json'}`",
        "",
        "Note: `my_bot.py` and the frozen snapshot were not edited by this harness. "
        "The candidate's stochastic RNG is seeded by `(match_seed, hand_no, role)` "
        "inside the harness so repeated runs on the same deals are reproducible; "
        "the engine's fixed 30s bank is exposed without wall-clock charging, matching "
        "the baseline's full-sample regime over a 1,000-hand match.",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Public evaluation API (also used by the later optimizer)
# ---------------------------------------------------------------------------


def run_evaluation(
    bot_path=DEFAULT_BOT,
    snapshot_path=DEFAULT_SNAPSHOT,
    kit_dir=DEFAULT_KIT,
    archetypes=None,
    matches=DEFAULT_MATCHES,
    match_hands=DEFAULT_MATCH_HANDS,
    seed_base=DEFAULT_SEED,
    workers=None,
    bank_ms=DEFAULT_BANK_MS,
    output_dir=None,
    quiet=False,
):
    kit_dir = Path(kit_dir).resolve()
    bot_path = Path(bot_path).resolve()
    snapshot_path = Path(snapshot_path).resolve()
    if archetypes is None:
        archetypes = ARCHETYPE_KEYS
    else:
        bad = [a for a in archetypes if a not in ARCHETYPE_LABELS]
        if bad:
            raise ValueError(f"unknown archetype(s): {bad}; choose from {ARCHETYPE_KEYS}")

    _load_runtime(kit_dir)
    if workers is None:
        workers = max(1, min(4, os.cpu_count() or 1, len(archetypes)))
    workers = max(1, min(int(workers), len(archetypes)))

    tasks = []
    for key in archetypes:
        idx = ARCHETYPE_KEYS.index(key)
        tasks.append(
            (
                str(kit_dir),
                str(bot_path),
                str(snapshot_path),
                key,
                int(matches),
                int(match_hands),
                int(seed_base),
                int(idx),
                int(bank_ms),
            )
        )

    started = time.perf_counter()
    if workers == 1:
        raw_results = [_run_matchup_worker(task) for task in tasks]
    else:
        raw_results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(_run_matchup_worker, task): task[3] for task in tasks}
            for fut in concurrent.futures.as_completed(future_map):
                raw_results.append(fut.result())
        raw_results.sort(key=lambda r: ARCHETYPE_KEYS.index(r["matchup"]))

    results = {r["matchup"]: r for r in raw_results}
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kit": str(kit_dir),
        "bot_path": str(bot_path),
        "bot_sha256": _sha256(bot_path),
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": _sha256(snapshot_path),
        "matches_per_matchup": int(matches),
        "match_hands": int(match_hands),
        "hands_per_matchup": int(matches) * int(match_hands),
        "seed_base": int(seed_base),
        "bank_ms": int(bank_ms),
        "time_model": "fixed 30s bank exposed; no wall-clock charging",
        "workers": int(workers),
        "archetypes": {key: ARCHETYPE_LABELS[key] for key in archetypes},
        "elapsed_s": time.perf_counter() - started,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        _write_report(output_dir, metadata, results)

    if not quiet:
        print(f"Evaluated {metadata['hands_per_matchup']} hands per matchup "
              f"in {metadata['elapsed_s']:.1f}s (workers={workers})")
        _print_table(results)
        if output_dir is not None:
            print(f"\nReport directory: {Path(output_dir).resolve()}")
            print(f"Top 20 traces:    {Path(output_dir).resolve() / 'top20_losing_hands.txt'}")
    return {"metadata": metadata, "results": results}


# ---------------------------------------------------------------------------
# CLI + self-test
# ---------------------------------------------------------------------------


def _self_test(kit_dir):
    """Fast deterministic smoke checks; not part of the 5,000-hand baseline."""
    kit_dir = Path(kit_dir).resolve()
    _load_runtime(kit_dir)
    rt = _RT
    a = run_evaluation(
        kit_dir=kit_dir,
        archetypes=["calling_station", "random"],
        matches=1,
        match_hands=8,
        seed_base=123,
        workers=1,
        quiet=True,
    )
    b = run_evaluation(
        kit_dir=kit_dir,
        archetypes=["calling_station", "random"],
        matches=1,
        match_hands=8,
        seed_base=123,
        workers=1,
        quiet=True,
    )
    for key in ("calling_station", "random"):
        ra, rb = a["results"][key], b["results"][key]
        assert ra["hands"] == 8, (key, ra["hands"])
        assert ra["payoffs"] == rb["payoffs"], f"non-deterministic payoffs for {key}"
        assert ra["top20"] == rb["top20"], f"non-deterministic traces for {key}"
        for rec in ra["top20"]:
            assert rec["net"]["a"] == -rec["net"]["b"], "payoff not zero-sum"
        assert all(
            rec["payoff"] <= nxt["payoff"]
            for rec, nxt in zip(ra["top20"], ra["top20"][1:])
        ), "top20 not sorted by losing payoff"
    assert set(k for k, _ in ARCHETYPES) == {
        "calling_station", "nit_overfolder", "maniac_3bettor",
        "overbettor", "random", "frozen_snapshot",
    }
    print("self-test passed: deterministic, zero-sum, sorted top20, 6 archetypes")


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", default=str(DEFAULT_KIT), help="path to engine-guillotine")
    p.add_argument("--bot", default=str(DEFAULT_BOT), help="candidate bot .py path")
    p.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT), help="frozen baseline bot .py path")
    p.add_argument("--archetypes", default=",".join(ARCHETYPE_KEYS),
                   help="comma-separated archetype keys (default: all six)")
    p.add_argument("--matches", type=int, default=DEFAULT_MATCHES,
                   help="matches per matchup (default: 5)")
    p.add_argument("--match-hands", type=int, default=DEFAULT_MATCH_HANDS,
                   help="hands per match (default: 1000)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed base")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel matchup workers (default: min(4, cpus, matchups))")
    p.add_argument("--output-dir", default=None,
                   help="report directory (default: eval_results/baseline_<timestamp>)")
    p.add_argument("--self-test", action="store_true", help="run fast deterministic checks")
    p.add_argument("--quiet", action="store_true", help="suppress table printing")
    return p.parse_args(argv)


def main(argv=None):
    _maybe_reexec()
    args = _parse_args(argv)
    kit_dir = Path(args.kit).resolve()
    if args.self_test:
        _self_test(kit_dir)
        return
    if args.matches < 1 or args.match_hands < 1:
        raise SystemExit("--matches and --match-hands must be >= 1")
    archetypes = [a.strip() for a in args.archetypes.split(",") if a.strip()]
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = str(DEFAULT_OUTPUT / f"baseline_{stamp}")
    result = run_evaluation(
        bot_path=Path(args.bot),
        snapshot_path=Path(args.snapshot),
        kit_dir=kit_dir,
        archetypes=archetypes,
        matches=args.matches,
        match_hands=args.match_hands,
        seed_base=args.seed,
        workers=args.workers,
        output_dir=output_dir,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(
            f"\nHands per matchup: {result['metadata']['hands_per_matchup']} "
            f"| Candidate sha256: {result['metadata']['bot_sha256']}"
        )
    return 0


if __name__ == "__main__":
    # multiprocessing on Windows imports this file; only run main in the parent.
    try:
        import multiprocessing
        multiprocessing.freeze_support()
    except Exception:
        pass
    raise SystemExit(main())
