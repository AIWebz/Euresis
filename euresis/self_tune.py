"""Self-tuning: Euresis measures which of its own settings produce more verified results, and uses the winners.

Two kinds of choice, both persisted in ``space/self_tuning.json`` so learning carries over between runs:

* ``choose`` / ``reward`` — Thompson sampling over Bernoulli outcomes (e.g. "was this proposal accepted by the
  validator?"). Each arm keeps a Beta(successes + 1, failures + 1) posterior; the arm with the highest sampled
  success rate is used next, so good settings are exploited while uncertain ones are still tried.
* ``choose_rate`` / ``reward_rate`` — for settings judged by output per minute (e.g. which local model to run:
  a larger model may propose better ideas but more slowly). Each arm is tried a few times, then the best mean
  rate is used most of the time, with occasional exploration.

Only *settings* are tuned here (sampling temperature, prompt style, model choice, hypothesis source). Euresis never
rewrites its own code: code changes are made by people and reviewed.
"""
from __future__ import annotations

import json
import random
import time

from .registry import ROOT, atomic_write

STATE = ROOT / "space" / "self_tuning.json"


def _load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def _save(st: dict):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(STATE, json.dumps(st, indent=1, sort_keys=True) + "\n")


def choose(name: str, arms: list[str], rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    st = _load().get(name, {})
    best, arm = -1.0, arms[0]
    for a in arms:
        s = st.get(a, {"s": 0, "f": 0})
        draw = rng.betavariate(s["s"] + 1, s["f"] + 1)
        if draw > best:
            best, arm = draw, a
    return arm


def reward(name: str, arm: str, successes: int, failures: int):
    st = _load()
    a = st.setdefault(name, {}).setdefault(arm, {"s": 0, "f": 0})
    a["s"] += int(successes)
    a["f"] += int(failures)
    a["updated"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    _save(st)


def choose_rate(name: str, arms: list[str], min_trials: int = 2, explore: float = 0.15,
                rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    st = _load().get(name, {})
    untried = [a for a in arms if st.get(a, {}).get("n", 0) < min_trials]
    if untried:
        return untried[0]
    if rng.random() < explore:
        return rng.choice(arms)
    return max(arms, key=lambda a: st[a]["total"] / max(st[a]["minutes"], 1e-9))


def reward_rate(name: str, arm: str, count: float, minutes: float):
    st = _load()
    a = st.setdefault(name, {}).setdefault(arm, {"n": 0, "total": 0.0, "minutes": 0.0})
    a["n"] += 1
    a["total"] += float(count)
    a["minutes"] += float(minutes)
    a["updated"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    _save(st)


def summary() -> dict:
    """Per setting: each arm's success rate (or output per minute) and how often it was tried."""
    out = {}
    for name, arms in _load().items():
        rows = {}
        for a, s in arms.items():
            if "minutes" in s:
                rows[a] = {"per_minute": round(s["total"] / max(s["minutes"], 1e-9), 3), "runs": s["n"]}
            else:
                n = s["s"] + s["f"]
                rows[a] = {"success_rate": round(s["s"] / n, 3) if n else None, "trials": n}
        out[name] = rows
    return out
