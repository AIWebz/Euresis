"""Frontier study: a scaling law for the best learning rate of small transformers, tested by out-of-sample prediction.

How the best learning rate shifts as a model gets wider is an open, actively studied question (muP / Tensor
Programs V predict lr ~ 1/width for Adam under their parametrisation; under the standard parametrisation measured
exponents vary with architecture and optimiser). Euresis measures it for its own recipe and only claims it if the
law *predicts* the best learning rate of a bigger model it never fitted on.

1. **discover**  sweep the learning rate at widths 32, 64, 128 (sort task, 2 seeds); find each width's best lr by a
   parabola in log-lr; fit  log lr* = a + alpha * log width.
2. **predict**   extrapolate lr* to width 256.
3. **verify**    at width 256, on 3 fresh seeds and on BOTH tasks, compare the predicted lr with half and double it
   and with the recipe's current lr. The law passes if the prediction is best (or within 5% of best) on both tasks.

Resumable: every training run is stored in ``space/frontier_state.json``, so a run cut short continues where it
stopped.

    python -m euresis frontier
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from . import ml_research as ml

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "space" / "frontier_state.json"
LOG = ROOT / "space" / "frontier_log.md"

FIT_WIDTHS = (32, 64, 128)
TEST_WIDTH = 256
LR_GRID = (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032)
FIT_SEEDS = (201, 202)
TEST_SEEDS = (301, 302, 303)
TOLERANCE = 0.05


def log(msg, echo=print):
    line = f"- {datetime.now(timezone.utc):%Y-%m-%d %H:%M} {msg}"
    echo(msg)
    with LOG.open("a") as f:
        f.write(line + "\n")


def _load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"runs": {}}


def _save(st):
    STATE.write_text(json.dumps(st, indent=1, sort_keys=True))


def _loss(st, base, width, lr, task, seed) -> float:
    k = f"{task}|w{width}|lr{lr:.6g}|s{seed}"
    if k not in st["runs"]:
        st["runs"][k] = round(ml.held_out_loss(dict(base, width=width, lr=lr), task, seed), 6)
        _save(st)
    return st["runs"][k]


def best_lr(lrs, losses) -> float:
    """Best lr from a parabola in (log lr, log loss) through the grid minimum and its neighbours."""
    i = min(range(len(losses)), key=losses.__getitem__)
    if i == 0 or i == len(lrs) - 1:
        return lrs[i]
    x = [math.log(lrs[j]) for j in (i - 1, i, i + 1)]
    y = [math.log(losses[j]) for j in (i - 1, i, i + 1)]
    den = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
    A = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / den
    B = (x[2] ** 2 * (y[0] - y[1]) + x[1] ** 2 * (y[2] - y[0]) + x[0] ** 2 * (y[1] - y[2])) / den
    if A <= 0:
        return lrs[i]
    return math.exp(min(max(-B / (2 * A), x[0]), x[2]))


def fit_power(ws, lrs) -> tuple[float, float, float]:
    """Least squares  log lr = a + alpha log w ; returns (alpha, a, R^2)."""
    X = [math.log(w) for w in ws]
    Y = [math.log(v) for v in lrs]
    mx, my = sum(X) / len(X), sum(Y) / len(Y)
    sxx = sum((x - mx) ** 2 for x in X)
    alpha = sum((x - mx) * (y - my) for x, y in zip(X, Y)) / sxx
    a = my - alpha * mx
    ss_tot = sum((y - my) ** 2 for y in Y)
    ss_res = sum((y - a - alpha * x) ** 2 for x, y in zip(X, Y))
    return alpha, a, (1 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def run(minutes: float = 60, echo=print) -> dict:
    t0 = time.time()
    st = _load()
    base = ml.load_state()["base"]
    log(f"frontier study start — recipe {ml.describe({k: base[k] for k in ('norm', 'lr', 'schedule', 'batch')})}; "
        f"{len(st['runs'])} runs already stored", echo)

    def out_of_time():
        return time.time() - t0 > minutes * 60

    best = {}
    for w in FIT_WIDTHS:
        means = []
        for lr in LR_GRID:
            if out_of_time():
                log("time limit reached during the sweep — progress saved, run again to continue", echo)
                return {"status": "incomplete"}
            means.append(sum(_loss(st, base, w, lr, "sort", s) for s in FIT_SEEDS) / len(FIT_SEEDS))
        best[w] = best_lr(LR_GRID, means)
        log(f"width {w}: held-out loss by lr " + ", ".join(f"{lr:g}→{m:.4f}" for lr, m in zip(LR_GRID, means))
            + f"; best lr ≈ {best[w]:.4g}", echo)
    alpha, a, r2 = fit_power(list(best), list(best.values()))
    pred = math.exp(a + alpha * math.log(TEST_WIDTH))
    pred = min(max(pred, LR_GRID[0] / 2), LR_GRID[-1] * 2)
    log(f"fitted law: best lr ≈ {math.exp(a):.4g} · width^{alpha:.3f} (R² = {r2:.3f} over widths "
        f"{', '.join(map(str, FIT_WIDTHS))}); predicted best lr at width {TEST_WIDTH}: {pred:.4g}", echo)

    payload = {"law": "lr_width", "base": base, "alpha": round(alpha, 4), "prefactor": round(math.exp(a), 6),
               "r2": round(r2, 4), "fit_best_lr": {str(w): round(v, 6) for w, v in best.items()},
               "predicted_lr": round(pred, 6), "test_width": TEST_WIDTH, "test_seeds": list(TEST_SEEDS)}
    statement = (f"For small transformers trained with Euresis's recipe ({base['norm']}-LN, AdamW, {base['schedule']} "
                 f"decay, batch {base['batch']}), the best learning rate scales as width^{alpha:.2f} "
                 f"(fitted on widths {FIT_WIDTHS[0]}–{FIT_WIDTHS[-1]}, R² {r2:.2f}); predicted best lr at width "
                 f"{TEST_WIDTH}: {pred:.3g}")
    from . import gate
    from .registry import Registry
    reg = Registry()
    cid = reg.add("ml", statement, payload, source="frontier (lr scaling law)")
    log(f"law proposed [{cid}] — the gate now tests its prediction at width {TEST_WIDTH} on fresh seeds and both "
        f"tasks", echo)
    status = gate.check(reg, cid, log=lambda *x: None)
    ev = reg.get(cid)["evidence"]
    ev = json.loads(ev) if isinstance(ev, str) else ev
    for task, losses in ev.get("verify", {}).items():
        log(f"width {TEST_WIDTH}, {task}, fresh seeds: " + ", ".join(
            f"{n} (lr {ev['arms'][n]:.4g}) → {v:.5f}" for n, v in losses.items()), echo)
    gain = ev.get("gain_vs_recipe", {})
    tail = ", ".join(f"{t} {-g * 100:+.1f}% held-out loss" for t, g in gain.items())
    if status == "verified-numeric":
        reg.set_novelty(cid, "law predicted an unseen bigger model's best lr; related work exists — muP / Tensor "
                             "Programs V (Yang & Hu 2021) predicts lr ∝ 1/width for Adam under its parametrisation; "
                             "Everett et al. 2024 measure exponents across parametrisations. A measurement for one "
                             "small-model recipe, not a new theory")
        log(f"FINDING (law predicted an unseen model's best lr on fresh seeds and two tasks): {statement}; "
            f"predicted lr vs recipe lr at width {TEST_WIDTH}: {tail} [{cid}]", echo)
    else:
        reg.set_novelty(cid, "prediction failed at the held-out width — the fitted law does not extrapolate")
        log(f"law did NOT predict the unseen model's best lr ({tail}) [{cid}]", echo)
    st = _load()          # the gate stored its own runs; reload so they are not overwritten
    st["result"] = {"alpha": alpha, "r2": r2, "predicted": pred, "status": status, "claim": cid}
    _save(st)
    return st["result"]


def verify_law(p: dict) -> tuple[str, dict]:
    """Gate for a learning-rate scaling law: at the held-out width, on fresh seeds and both tasks, the predicted lr
    must be the best (or within 5% of the best) of {predicted, half, double, recipe lr}."""
    st = _load()
    base, w, pred = p["base"], p["test_width"], p["predicted_lr"]
    arms = {"predicted": pred, "half": pred / 2, "double": pred * 2, "recipe": base["lr"]}
    verify = {}
    for task in ml.TASKS:
        verify[task] = {n: round(sum(_loss(st, base, w, lr, task, s) for s in p["test_seeds"]) / len(p["test_seeds"]),
                                 6) for n, lr in arms.items()}
    ok = all(r["predicted"] <= min(r.values()) * (1 + TOLERANCE) for r in verify.values())
    gain = {t: round((r["recipe"] - r["predicted"]) / r["recipe"], 4) for t, r in verify.items()}
    return ("verified-numeric" if ok else "refuted"), {
        "arms": arms, "verify": verify, "gain_vs_recipe": gain,
        "rule": f"at width {w}, fresh seeds {p['test_seeds']}, both tasks: predicted lr within {TOLERANCE:.0%} of "
                f"the best of predicted / half / double / recipe lr"}
