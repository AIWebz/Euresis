"""AI research: Euresis runs controlled experiments on small transformers to find what makes them train better.

Each hypothesis is one change to a training recipe ("warm the learning rate up over 10% of training", "use
weight decay 0.1", "remove layer normalisation", …) tested against the current recipe. Nothing is believed
because it sounds right — only because it replicates:

1. **screen**     4 paired seeds on the sort task (same seed for both arms, so only the change differs);
                  continue only if all 4 move the same way and the held-out loss changes by ≥ 2 %.
2. **gate**       the claim (kind ``ml``) is checked by re-running it on 5 FRESH seeds on the sort task AND on a
                  second task (token histogram). Verified only if it replicates on both — otherwise refuted.
3. **transfer**   re-tested at twice the width: does the effect hold for a bigger model?
4. **literature** arXiv/OpenAlex search: most training tricks are known; the label says which.

Verified improvements that also hold at twice the width are **adopted into the base recipe**, so every later
experiment starts from a better recipe — Euresis' own training recipe improves as it learns. How much better the
adopted recipe is than the original, on fixed seeds, is tracked in ``space/ml_state.json``.

Hypotheses come from the local language model (asked to propose changes from a fixed menu, so every proposal can be
run) or from a systematic list; ``self_tune`` measures which source yields more verified findings.

    python -m euresis ai-research --minutes 20
"""
from __future__ import annotations

import json
import math
import random
import time

from .registry import ROOT, Registry, atomic_write

STATE = ROOT / "space" / "ml_state.json"
LOG = ROOT / "space" / "ml_log.md"

ORIGINAL = {"lr": 1e-3, "warmup": 0.0, "schedule": "constant", "init_scale": 1.0, "weight_decay": 0.0,
            "beta2": 0.999, "grad_clip": 0.0, "batch": 64, "width": 64, "depth": 2, "act": "relu",
            "label_smoothing": 0.0, "norm": "pre", "steps": 600, "heads": 4}
MENU = {          # every value a hypothesis may set — the model may only choose from these, so all proposals run
    "lr": [3e-4, 5e-4, 2e-3, 3e-3, 5e-3, 1e-2],
    "warmup": [0.0, 0.05, 0.1, 0.2],
    "schedule": ["constant", "cosine", "linear"],
    "init_scale": [0.25, 0.5, 2.0],
    "weight_decay": [0.0, 0.01, 0.1, 0.3],
    "beta2": [0.95, 0.98, 0.999],
    "grad_clip": [0.0, 0.5, 1.0],
    "batch": [32, 64, 128, 256],
    "depth": [1, 2, 3],
    "act": ["relu", "gelu", "silu"],
    # label smoothing is left out: it raises cross-entropy against the true labels by construction, so the
    # held-out-loss score cannot judge it fairly (it would need an accuracy score)
    "norm": ["pre", "post", "none"],
    "heads": [1, 2, 4, 8],
}
MEANING = {"lr": "peak learning rate (AdamW)", "warmup": "fraction of steps with linear learning-rate warm-up",
           "schedule": "learning-rate decay after warm-up", "init_scale": "multiplier on the initial weight scale",
           "weight_decay": "AdamW decoupled weight decay", "beta2": "AdamW second-moment decay",
           "grad_clip": "global gradient-norm clipping (0 = off)", "batch": "batch size (at an equal number of training examples)",
           "depth": "number of transformer blocks", "act": "MLP activation function",
           "label_smoothing": "label smoothing of the cross-entropy target",
           "norm": "layer-normalisation placement (pre-LN, post-LN, none)", "heads": "attention heads"}
TASKS = ("sort", "hist")
SCREEN_SEEDS, GATE_SEEDS, TRANSFER_SEEDS = 4, 5, 4
MIN_EFFECT = 0.02


def log(msg, echo=print):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} {msg}\n")
    echo(msg)


# ------------------------------------------------------------------ tasks
def make_task(name: str, seed: int):
    """Returns (x_train, y_train, x_test, y_test, vocab, n_out_positions). Test inputs never appear in training."""
    import numpy as np
    rng = np.random.default_rng(10_000 + seed)
    if name == "sort":                     # sort 10 tokens: needs attention across all positions
        L, V = 10, 24
        x = rng.integers(0, V, size=(6000, L))
        y = np.sort(x, axis=1)
        return x[:5000], y[:5000], x[5000:], y[5000:], V, L
    if name == "hist":                     # for each token, how many times it occurs in the sequence
        L, V = 10, 8
        x = rng.integers(0, V, size=(6000, L))
        y = (x[:, :, None] == x[:, None, :]).sum(-1) - 1          # 0 … 9
        return x[:5000], y[:5000], x[5000:], y[5000:], max(V, L), L
    raise ValueError(name)


# ------------------------------------------------------------------ model
def _init(cfg, vocab, seq, key):
    import jax
    import jax.numpy as jnp
    d, s = cfg["width"], cfg["init_scale"]

    def dense(k, i, o):
        return jax.random.normal(k, (i, o)) * s / math.sqrt(i)
    keys = iter(jax.random.split(key, 8 + 6 * cfg["depth"]))
    p = {"tok": jax.random.normal(next(keys), (vocab, d)) * s * 0.5,
         "pos": jax.random.normal(next(keys), (seq, d)) * s * 0.5,
         "out": dense(next(keys), d, vocab), "lnf": (jnp.ones(d), jnp.zeros(d)), "blocks": []}
    for _ in range(cfg["depth"]):
        p["blocks"].append({"qkv": dense(next(keys), d, 3 * d), "o": dense(next(keys), d, d),
                            "w1": dense(next(keys), d, 4 * d), "w2": dense(next(keys), 4 * d, d),
                            "ln1": (jnp.ones(d), jnp.zeros(d)), "ln2": (jnp.ones(d), jnp.zeros(d))})
    return p


def _forward(cfg, p, x, n_out):
    import jax
    import jax.numpy as jnp
    act = {"relu": jax.nn.relu, "gelu": jax.nn.gelu, "silu": jax.nn.silu}[cfg["act"]]
    H = cfg["heads"]

    def ln(h, g):
        if cfg["norm"] == "none":
            return h
        m, v = h.mean(-1, keepdims=True), h.var(-1, keepdims=True)
        return (h - m) / jnp.sqrt(v + 1e-5) * g[0] + g[1]
    h = p["tok"][x] + p["pos"][None, : x.shape[1]]
    B, T, D = h.shape
    for b in p["blocks"]:
        a_in = ln(h, b["ln1"]) if cfg["norm"] == "pre" else h
        q, k, v = jnp.split(a_in @ b["qkv"], 3, axis=-1)
        q, k, v = (t.reshape(B, T, H, D // H).transpose(0, 2, 1, 3) for t in (q, k, v))
        att = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(D // H), axis=-1)
        h = h + (att @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ b["o"]
        if cfg["norm"] == "post":
            h = ln(h, b["ln1"])
        m_in = ln(h, b["ln2"]) if cfg["norm"] == "pre" else h
        h = h + act(m_in @ b["w1"]) @ b["w2"]
        if cfg["norm"] == "post":
            h = ln(h, b["ln2"])
    h = ln(h, p["lnf"]) if cfg["norm"] != "none" else h
    return h[:, :n_out] @ p["out"]


def _loss(cfg, p, x, y, n_out, smooth):
    import jax
    import jax.numpy as jnp
    logits = _forward(cfg, p, x, n_out)
    V = logits.shape[-1]
    tgt = jax.nn.one_hot(y, V) * (1 - smooth) + smooth / V
    return -(tgt * jax.nn.log_softmax(logits)).sum(-1).mean()


def train(cfg: dict, task: str, seed: int) -> float:
    """Train one model; return the held-out cross-entropy (no label smoothing) on unseen inputs."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    xtr, ytr, xte, yte, V, n_out = make_task(task, seed)
    seq = xtr.shape[1]
    # equal training examples for every batch size: "steps" is counted at batch 64, so a 4x larger batch takes
    # 4x fewer steps (otherwise a bigger batch would win simply by seeing more data)
    steps = max(1, round(cfg["steps"] * 64 / cfg["batch"]))
    wu = int(cfg["warmup"] * steps)
    if cfg["schedule"] == "cosine":
        decay = optax.cosine_decay_schedule(cfg["lr"], max(steps - wu, 1))
    elif cfg["schedule"] == "linear":
        decay = optax.linear_schedule(cfg["lr"], 0.0, max(steps - wu, 1))
    else:
        decay = optax.constant_schedule(cfg["lr"])
    sched = optax.join_schedules([optax.linear_schedule(0.0, cfg["lr"], wu), decay], [wu]) if wu else decay
    tx = optax.adamw(sched, b2=cfg["beta2"], weight_decay=cfg["weight_decay"])
    if cfg["grad_clip"] > 0:
        tx = optax.chain(optax.clip_by_global_norm(cfg["grad_clip"]), tx)
    key = jax.random.PRNGKey(seed)
    p = _init(cfg, V, seq, key)
    opt = tx.init(p)
    smooth = cfg["label_smoothing"]

    @jax.jit
    def step(p, opt, xb, yb):
        l, g = jax.value_and_grad(lambda q: _loss(cfg, q, xb, yb, n_out, smooth))(p)
        u, opt = tx.update(g, opt, p)
        return optax.apply_updates(p, u), opt, l

    rng = np.random.default_rng(seed)
    bs = min(cfg["batch"], len(xtr))
    for _ in range(steps):
        idx = rng.integers(0, len(xtr), bs)
        p, opt, _l = step(p, opt, jnp.asarray(xtr[idx]), jnp.asarray(ytr[idx]))
    test = float(_loss(cfg, p, jnp.asarray(xte), jnp.asarray(yte), n_out, 0.0))
    return test if math.isfinite(test) else 1e3


_CACHE: dict = {}


def held_out_loss(cfg: dict, task: str, seed: int) -> float:
    k = json.dumps([cfg, task, seed], sort_keys=True)
    if k not in _CACHE:
        _CACHE[k] = train(cfg, task, seed)
    return _CACHE[k]


def paired(base: dict, change: dict, task: str, seeds, width: int | None = None) -> dict:
    """Paired comparison: same seeds, only the change differs. Positive improvement = lower held-out loss."""
    b = dict(base, **({"width": width} if width else {}))
    t = dict(b, **change)
    lb = [held_out_loss(b, task, s) for s in seeds]
    lt = [held_out_loss(t, task, s) for s in seeds]
    diffs = [x - y for x, y in zip(lb, lt)]
    mean_b = sum(lb) / len(lb)
    rel = (sum(diffs) / len(diffs)) / mean_b if mean_b > 0 else 0.0
    better = sum(d > 0 for d in diffs)
    return {"task": task, "seeds": list(seeds), "base_loss": [round(v, 5) for v in lb],
            "treated_loss": [round(v, 5) for v in lt], "relative_change": round(rel, 4),
            "improved_in": better, "of": len(diffs)}


def verify_claim(p: dict) -> tuple[str, dict]:
    """Gate for kind ``ml``: replicate on fresh seeds on both tasks."""
    a = paired(p["base"], p["change"], TASKS[0], p["gate_seeds"])
    b = paired(p["base"], p["change"], TASKS[1], p["gate_seeds"])
    want_better = p["direction"] == "improves"
    ok_a = (a["improved_in"] == a["of"] if want_better else a["improved_in"] == 0) and \
        abs(a["relative_change"]) >= MIN_EFFECT
    ok_b = a["of"] - 1 <= b["improved_in"] if want_better else b["improved_in"] <= 1
    ev = {"replication": [a, b], "rule": f"fresh seeds: all {a['of']} on {TASKS[0]} and ≥ {a['of'] - 1} on "
          f"{TASKS[1]} move the same way, |effect| ≥ {MIN_EFFECT:.0%} on {TASKS[0]}"}
    return ("verified-numeric" if ok_a and ok_b else "refuted"), ev


# ------------------------------------------------------------------ hypotheses
def pct(rel: float) -> str:
    """A relative improvement as the change in held-out loss (negative = better)."""
    return f"held-out loss {-rel:+.1%}"


def describe(change: dict) -> str:
    return ", ".join(f"{k} = {v} ({MEANING[k]})" for k, v in change.items())


def load_state() -> dict:
    try:
        st = json.loads(STATE.read_text())
    except (OSError, ValueError):
        st = {}
    st.setdefault("base", dict(ORIGINAL))
    st.setdefault("tested", [])          # [{"base_hash", "change", "outcome"}]
    st.setdefault("adopted", [])
    st.setdefault("findings", [])
    st.setdefault("progress", [])
    st.setdefault("seed_counter", 1000)
    return st


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(STATE, json.dumps(st, indent=1, sort_keys=True, default=str) + "\n")


def _bhash(base: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:10]


ALIASES = {"learning_rate": "lr", "learningrate": "lr", "peak_lr": "lr", "warmup_fraction": "warmup",
           "warmup_frac": "warmup", "warmup_ratio": "warmup", "lr_schedule": "schedule", "decay": "schedule",
           "init": "init_scale", "initialization_scale": "init_scale", "wd": "weight_decay", "weightdecay": "weight_decay",
           "adam_beta2": "beta2", "b2": "beta2", "clip": "grad_clip", "gradient_clipping": "grad_clip",
           "batch_size": "batch", "batchsize": "batch", "layers": "depth", "n_layers": "depth", "num_layers": "depth",
           "activation": "act", "activation_function": "act", "smoothing": "label_smoothing",
           "normalization": "norm", "normalisation": "norm", "layer_norm": "norm", "layernorm": "norm",
           "num_heads": "heads", "n_heads": "heads", "attention_heads": "heads"}


def _snap(key, v):
    """Map a proposed value onto the menu: exact strings, or numbers within 25 % of a menu value."""
    opts = MENU[key]
    if isinstance(opts[0], str):
        v = str(v).strip().lower().replace("-ln", "").replace("_ln", "").replace("layernorm", "").strip() or "pre"
        v = {"cos": "cosine", "constant_lr": "constant", "linear_decay": "linear", "false": "none", "off": "none",
             "true": "pre"}.get(v, v)
        return v if v in opts else None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    best = min(opts, key=lambda m: abs(m - x))
    if best == 0:
        return best if abs(x) < 1e-12 else None
    return best if abs(best - x) <= 0.25 * abs(best) else None


def _valid(change, base) -> dict | None:
    if not isinstance(change, dict) or not change or len(change) > 2:
        return None
    out = {}
    for k, v in change.items():
        k = ALIASES.get(str(k).strip().lower(), str(k).strip().lower())
        if k not in MENU:
            return None
        m = _snap(k, v)
        if m is None:
            return None
        out[k] = int(m) if k in ("batch", "depth", "heads") else m
    if all(base.get(k) == v for k, v in out.items()):
        return None
    if "heads" in out and base["width"] % out["heads"]:
        return None
    return out


def _tested(st, change) -> bool:
    h = _bhash(st["base"])
    key = json.dumps(change, sort_keys=True)
    return any(t["base_hash"] == h and json.dumps(t["change"], sort_keys=True) == key for t in st["tested"])


def _candidates(st, limit: int = 40) -> list[dict]:
    """Untested changes to the current recipe: single settings first; once few singles are left, pairs of settings
    (interactions such as a higher learning rate together with decay), in a reproducible shuffled order."""
    singles = []
    for k, vals in MENU.items():
        for v in vals:
            c = _valid({k: v}, st["base"])
            if c and not _tested(st, c):
                singles.append(c)
    rng = random.Random(len(st["tested"]))
    rng.shuffle(singles)
    if len(singles) >= 8:
        return singles[:limit]
    moves = [{k: v} for k, vals in MENU.items() for v in vals if v != st["base"].get(k)]
    pairs = []
    for i, a in enumerate(moves):
        for b in moves[i + 1:]:
            if set(a) & set(b):
                continue
            c = _valid({**a, **b}, st["base"])
            if c and len(c) == 2 and not _tested(st, c):
                pairs.append(c)
    rng.shuffle(pairs)
    return (singles + pairs)[:limit]


def grid_hypotheses(st) -> list[dict]:
    return _candidates(st)


def llm_hypotheses(st, n=4, echo=print) -> list[dict]:
    from . import local_llm
    recent = st["tested"][-25:]
    menu = "\n".join(f"  {k}: {MENU[k]}  — {MEANING[k]}" for k in MENU)
    hist = "\n".join(f"  {json.dumps(t['change'])} → {t['outcome']}" for t in recent) or "  (none yet)"
    untested = _candidates(st)
    options = "\n  ".join(f"{i + 1}. {json.dumps(c)[1:-1]}" for i, c in enumerate(untested)) or "(none)"
    msg = (f"You design experiments on small transformers (width {st['base']['width']}, trained with AdamW for "
           f"{st['base']['steps']} steps on sorting and token-counting tasks; score = held-out cross-entropy).\n"
           f"Current recipe: {json.dumps(st['base'])}\n\nYou may change one or two settings, choosing values ONLY from"
           f" this menu:\n{menu}\n\nAlready tested on this line of recipes (outcome) — do NOT propose these again:\n"
           f"{hist}\n\nChanges NOT yet tested (single settings, or pairs that test how two settings interact), numbered:\n  {options}\n\n"
           f"Pick the {n} options most likely to lower held-out loss (one option per experiment), each with a "
           "one-sentence reason grounded in how optimisation or generalisation works. Answer with the option NUMBERS. "
           'Reply with JSON only, for example: [{"pick": [3], "reason": "..."}, {"pick": [12], "reason": "..."}]')
    r = local_llm.complete("You are the machine-learning research planner of Euresis. You propose; replicated "
                           "experiments decide. Reply with JSON only.", [{"role": "user", "content": msg}],
                           think=False, max_tokens=700, temperature=0.7, log=echo)
    txt = r["text"] or r["raw"] or ""
    try:
        items = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
    except (ValueError, json.JSONDecodeError):
        items = []
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and isinstance(it.get("pick"), list):     # numbered options from the list above
            merged = {}
            for k in it["pick"][:1]:
                if isinstance(k, int) and 1 <= k <= len(untested):
                    merged.update(untested[k - 1])
            it = {"change": merged or None}
        c = _valid(it.get("change") if isinstance(it, dict) else None, st["base"])
        if c and not _tested(st, c) and c not in out:
            out.append(c)
    echo(f"  model proposed {len(items)} experiments, {len(out)} new and runnable ({r['seconds']} s)")
    if items and not out:
        log(f"model proposals not runnable (already tested, unchanged, or off the menu): {json.dumps(items)[:300]}", echo)
    return out


def literature_label(change: dict, direction: str) -> str:
    from . import literature
    words = " ".join(f"{k} {v}" for k, v in change.items())
    try:
        nv = literature.novelty(f"small transformer training {words} {direction} held-out loss",
                                keywords=["transformer", "training"] + list(change), n=10)
        best = nv["closest"][0] if nv["closest"] else None
        tail = f"; closest paper: {best['title'][:90]} ({best.get('url', '')})" if best else ""
        return f"literature: {nv['verdict']}{tail}"
    except Exception as e:
        return f"literature: unchecked ({type(e).__name__})"


# ------------------------------------------------------------------ one experiment
def investigate(st, reg, change: dict, source: str, echo=print) -> str:
    from . import gate
    base = st["base"]
    h = _bhash(base)
    seeds = list(range(st["seed_counter"], st["seed_counter"] + SCREEN_SEEDS))
    st["seed_counter"] += SCREEN_SEEDS
    scr = paired(base, change, TASKS[0], seeds)
    n = scr["of"]
    if scr["improved_in"] == n and scr["relative_change"] >= MIN_EFFECT:
        direction = "improves"
    elif scr["improved_in"] == 0 and scr["relative_change"] <= -MIN_EFFECT:
        direction = "hurts"
    else:
        outcome = f"no consistent effect in screening ({scr['improved_in']}/{n} seeds better, {pct(scr['relative_change'])})"
        st["tested"].append({"base_hash": h, "change": change, "outcome": outcome, "source": source})
        echo(f"    {describe(change)}: {outcome}")
        return "null"
    gseeds = list(range(st["seed_counter"], st["seed_counter"] + GATE_SEEDS))
    st["seed_counter"] += GATE_SEEDS
    payload = {"base": base, "change": change, "direction": direction, "gate_seeds": gseeds,
               "tasks": list(TASKS), "screen": scr}
    stmt = (f"[AI research: small transformers] changing {describe(change)} {direction} held-out loss "
            f"({pct(scr['relative_change'])} in screening, recipe {h})")
    cid = reg.add("ml", stmt, payload, source=f"ml_research ({source})")
    status = gate.check(reg, cid, log=lambda *a: None)
    if status != "verified-numeric":
        ev = reg.get(cid)["evidence"]
        rep = ev.get("replication", [{}, {}]) if isinstance(ev, dict) else [{}, {}]
        outcome = (f"{direction} in screening but did NOT replicate on fresh seeds "
                   f"({pct(rep[0].get('relative_change', 0))} on {TASKS[0]}, "
                   f"{pct(rep[1].get('relative_change', 0))} on {TASKS[1]})")
        st["tested"].append({"base_hash": h, "change": change, "outcome": outcome, "source": source})
        reg.set_novelty(cid, "did not replicate — screening effect was noise or task-specific")
        echo(f"    {describe(change)}: {outcome}")
        return "refuted"
    tseeds = list(range(st["seed_counter"], st["seed_counter"] + TRANSFER_SEEDS))
    st["seed_counter"] += TRANSFER_SEEDS
    tr = paired(base, change, TASKS[0], tseeds, width=2 * base["width"])
    want = direction == "improves"
    holds = (tr["improved_in"] >= tr["of"] - 1 and tr["relative_change"] > 0) if want else \
        (tr["improved_in"] <= 1 and tr["relative_change"] < 0)    # most seeds AND the average must agree
    transfer = (f"holds at 2× width ({pct(tr['relative_change'])})" if holds
                else f"does NOT hold at 2× width ({pct(tr['relative_change'])}) — may not scale")
    lit = literature_label(change, direction)
    ev = reg.get(cid)["evidence"]
    a, b = ev["replication"]
    reg.set_novelty(cid, f"replicated on fresh seeds and a second task; {transfer}; {lit}")
    rec = {"claim": cid, "change": change, "direction": direction, "base_hash": h,
           "effect": {TASKS[0]: a["relative_change"], TASKS[1]: b["relative_change"], "2x_width": tr["relative_change"]},
           "transfer_holds": holds, "literature": lit}
    st["findings"].append(rec)
    outcome = f"{direction}: replicated ({pct(a['relative_change'])} {TASKS[0]}, {pct(b['relative_change'])} {TASKS[1]}); {transfer}"
    st["tested"].append({"base_hash": h, "change": change, "outcome": outcome, "source": source})
    log(f"FINDING (replicated on fresh seeds and a second task): changing {describe(change)} {direction} held-out "
        f"loss of small transformers — {pct(a['relative_change'])} on {TASKS[0]}, {pct(b['relative_change'])} on "
        f"{TASKS[1]}; {transfer}; {lit} [{cid}]", echo)
    if want and holds:
        st["base"] = dict(base, **change)
        st["adopted"].append({"change": change, "claim": cid, "when": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
        log(f"ADOPTED into Euresis' training recipe: {describe(change)} — later experiments start from the improved "
            f"recipe {_bhash(st['base'])}", echo)
    return "verified"


def measure_progress(st, echo=print) -> dict:
    """Held-out loss of the original vs the current (self-improved) recipe on fixed seeds never used elsewhere."""
    seeds = [1, 2, 3]
    row = {"when": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "recipe": _bhash(st["base"])}
    for task in TASKS:
        o = sum(held_out_loss(ORIGINAL, task, s) for s in seeds) / 3
        c = sum(held_out_loss(st["base"], task, s) for s in seeds) / 3
        row[task] = {"original": round(o, 4), "current": round(c, 4), "improvement": round((o - c) / o, 4)}
    if not st["progress"] or st["progress"][-1]["recipe"] != row["recipe"]:
        st["progress"].append(row)
        log("recipe progress: " + "; ".join(f"{t} held-out loss {row[t]['original']} → {row[t]['current']} "
                                            f"({row[t]['improvement']:.1%} lower)" for t in TASKS), echo)
    return row


def run(minutes: float = 20, use_llm: bool | None = None, echo=print) -> dict:
    from . import local_llm, self_tune
    from .daemon import STOP
    t0 = time.time()
    st, reg = load_state(), Registry()
    if use_llm is None:
        use_llm = local_llm.available() and not local_llm.chat_active()
    log(f"segment start (budget {minutes:.0f} min; {sum(1 for f in st['findings'] if not f.get('withdrawn'))} findings, "
        f"{sum(1 for a in st['adopted'] if not a.get('withdrawn'))} adopted so far)",
        echo)
    measure_progress(st, echo=echo)
    save_state(st)
    queue: list[tuple[dict, str]] = []
    done = {"null": 0, "refuted": 0, "verified": 0}
    while time.time() - t0 < minutes * 60 and not STOP.exists():
        if not queue:
            src = self_tune.choose("ml.hypothesis_source", ["model", "grid"]) if use_llm else "grid"
            hyps = []
            if src == "model":
                try:
                    hyps = llm_hypotheses(st, echo=echo)
                except Exception as e:
                    echo(f"  model unavailable for planning ({type(e).__name__}); using the systematic list")
            if not hyps:
                if src == "model":                       # a planning call with nothing usable counts as a miss
                    self_tune.reward("ml.hypothesis_source", "model", 0, 1)
                src = "grid"
                hyps = grid_hypotheses(st)[:4]
            if not hyps:
                log("every single change and pair on the menu has been tested against the current recipe", echo)
                break
            queue = [(h, src) for h in hyps]
        change, src = queue.pop(0)
        if _tested(st, change):
            continue
        try:
            res = investigate(st, reg, change, src, echo=echo)
        except Exception as e:
            log(f"experiment failed ({describe(change)}): {type(e).__name__}: {e}", echo)
            st["tested"].append({"base_hash": _bhash(st["base"]), "change": change, "outcome": f"error: {e}"[:120],
                                 "source": src})
            res = "null"
        done[res] += 1
        self_tune.reward("ml.hypothesis_source", src, int(res == "verified"), int(res != "verified"))
        if res == "verified" and st["adopted"] and st["adopted"][-1]["claim"] == st["findings"][-1]["claim"]:
            measure_progress(st, echo=echo)
            queue = []                                    # the recipe changed: re-plan from the new recipe
        save_state(st)
    local_llm.unload()
    save_state(st)
    log(f"segment end: {sum(done.values())} experiments ({done['verified']} replicated findings, {done['refuted']} "
        f"failed to replicate, {done['null']} no effect); {sum(1 for a in st['adopted'] if not a.get('withdrawn'))} changes adopted in total", echo)
    return done
