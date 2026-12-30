"""Euresis-Brain: Euresis' own language model — its own architecture, tokenizer and weights, trained from zero here.

Nothing in it comes from another model. The network is a decoder-only transformer written in JAX:
token embedding → N blocks of [RMSNorm → causal multi-head attention with rotary positions → residual,
RMSNorm → SwiGLU feed-forward → residual] → RMSNorm → output tied to the embedding. The tokenizer is a byte-level
BPE trained on Euresis' own corpus (``brain_corpus``). Training is AdamW with warm-up and cosine decay, resumable
from checkpoints, and pauses itself when the machine is short of memory so it never disturbs discovery.

    python -m euresis brain build        # corpus → tokenizer → token files
    python -m euresis brain train        # train (resumes); runs for days at low priority
    python -m euresis brain supervise    # keep training going, restarting it whenever memory allows
    python -m euresis brain ask "..."    # answer with the current weights (llama.cpp, ~1 ms per token)
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "euresis-brain"
DATA_DIR = ROOT / "data" / "brain"
CKPT = DATA_DIR / "checkpoint.npz"
LOG = DATA_DIR / "train.log"
PAUSE = DATA_DIR / "pause"


@dataclass
class BrainConfig:
    vocab: int = 16384
    ctx: int = 512
    d: int = 512
    layers: int = 8
    heads: int = 8
    ffn: int = 1408
    rope_base: float = 10000.0


# --------------------------------------------------------------------------------------------- network
def init_params(cfg: BrainConfig, seed=0):
    import jax
    import jax.numpy as jnp
    k = iter(jax.random.split(jax.random.PRNGKey(seed), 8))
    L, d, f = cfg.layers, cfg.d, cfg.ffn
    std, out_std = 0.02, 0.02 / math.sqrt(2 * L)

    def n(shape, s):
        return jax.random.normal(next(k), shape, jnp.float32) * s
    return {"emb": n((cfg.vocab, d), std), "norm": jnp.ones(d),
            "blocks": {"an": jnp.ones((L, d)), "wq": n((L, d, d), std), "wk": n((L, d, d), std),
                       "wv": n((L, d, d), std), "wo": n((L, d, d), out_std), "mn": jnp.ones((L, d)),
                       "w1": n((L, d, f), std), "w3": n((L, d, f), std), "w2": n((L, f, d), out_std)}}


def _rms(x, g):
    import jax.numpy as jnp
    return x * (1.0 / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * g


def _rope(T, hd, base):
    import jax.numpy as jnp
    inv = 1.0 / (base ** (jnp.arange(0, hd, 2) / hd))
    ang = jnp.arange(T)[:, None] * inv[None, :]
    return jnp.cos(ang)[None, :, None, :], jnp.sin(ang)[None, :, None, :]


def _apply_rope(x, cos, sin):
    import jax.numpy as jnp
    a, b = x[..., ::2], x[..., 1::2]
    return jnp.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(x.shape)


def forward(params, idx, cfg: BrainConfig, remat: bool = False):
    """idx (B, T) int32 → logits (B, T, vocab)."""
    import jax
    import jax.numpy as jnp
    B, T = idx.shape
    H, hd = cfg.heads, cfg.d // cfg.heads
    cos, sin = _rope(T, hd, cfg.rope_base)
    x = params["emb"][idx]

    def block(x, p):
        h = _rms(x, p["an"])
        q = _apply_rope((h @ p["wq"]).reshape(B, T, H, hd), cos, sin)
        k = _apply_rope((h @ p["wk"]).reshape(B, T, H, hd), cos, sin)
        v = (h @ p["wv"]).reshape(B, T, H, hd)
        a = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(B, T, cfg.d)
        x = x + a @ p["wo"]
        h = _rms(x, p["mn"])
        return x + (jax.nn.silu(h @ p["w1"]) * (h @ p["w3"])) @ p["w2"], None

    x, _ = jax.lax.scan(jax.checkpoint(block) if remat else block, x, params["blocks"])   # remat: recompute, save memory
    return _rms(x, params["norm"]) @ params["emb"].T


def for_inference(params, cfg: BrainConfig, dtype="float32") -> dict:
    """Weights laid out for writing one token at a time: one entry per layer (no stacked arrays to copy) and the
    output matrix stored pre-transposed (measured: 0.6 ms instead of 8 ms per token for that one product)."""
    import jax.numpy as jnp
    dt = jnp.dtype(dtype)
    blocks = [{k: jnp.asarray(v[i], dt) for k, v in params["blocks"].items()} for i in range(cfg.layers)]
    return {"emb": jnp.asarray(params["emb"], dt), "head": jnp.asarray(np.ascontiguousarray(np.asarray(params["emb"]).T), dt),
            "norm": jnp.asarray(params["norm"], dt), "blocks": blocks}


def init_cache(cfg: BrainConfig, dtype="float32") -> dict:
    """Keys and values of every position read so far: per layer (heads, ctx, head_dim), so attention reads them
    without transposing."""
    import jax.numpy as jnp
    shape = (cfg.heads, cfg.ctx, cfg.d // cfg.heads)
    return {"k": [jnp.zeros(shape, dtype) for _ in range(cfg.layers)],
            "v": [jnp.zeros(shape, dtype) for _ in range(cfg.layers)]}


def step(ip: dict, cache: dict, tok, pos, cfg: BrainConfig):
    """Read one new token (tok: int32 scalar) at position pos, reusing the cached keys and values of earlier positions,
    so each token costs ~2 × parameters multiply-adds instead of re-reading the text. ip = for_inference(params).
    Returns (logits (vocab,), updated cache)."""
    import jax
    import jax.numpy as jnp
    H, hd = cfg.heads, cfg.d // cfg.heads
    dt = ip["emb"].dtype
    inv = 1.0 / (cfg.rope_base ** (jnp.arange(0, hd, 2) / hd))
    cos, sin = jnp.cos(pos * inv).astype(dt), jnp.sin(pos * inv).astype(dt)
    live = jnp.arange(cfg.ctx) <= pos
    x = ip["emb"][tok]
    ks, vs = [], []
    for p, ck, cv in zip(ip["blocks"], cache["k"], cache["v"]):
        h = _rms(x, p["an"])
        q = _apply_rope((h @ p["wq"]).reshape(H, hd), cos, sin)
        k = _apply_rope((h @ p["wk"]).reshape(H, hd), cos, sin)
        v = (h @ p["wv"]).reshape(H, hd)
        ck = jax.lax.dynamic_update_slice(ck, k[:, None, :].astype(ck.dtype), (0, pos, 0))
        cv = jax.lax.dynamic_update_slice(cv, v[:, None, :].astype(cv.dtype), (0, pos, 0))
        att = jnp.einsum("hd,hkd->hk", q, ck).astype(jnp.float32) / math.sqrt(hd)
        att = jax.nn.softmax(jnp.where(live, att, -1e30), axis=-1).astype(dt)
        x = x + jnp.einsum("hk,hkd->hd", att, cv).reshape(cfg.d) @ p["wo"]
        h = _rms(x, p["mn"])
        x = x + (jax.nn.silu(h @ p["w1"]) * (h @ p["w3"])) @ p["w2"]
        ks.append(ck)
        vs.append(cv)
    return _rms(x, ip["norm"]) @ ip["head"], {"k": ks, "v": vs}


def n_params(params) -> int:
    import jax
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


# ------------------------------------------------------------------------------------------ data
def build(vocab=16384, problems=200_000, log=print):
    """Corpus → own BPE tokenizer → data/brain/{train,test}.bin (uint16 tokens, documents separated by <|eos|>)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    from .brain_corpus import documents
    train, test = documents(problems=problems, log=log)
    log(f"corpus: {len(train)} training documents ({sum(map(len, train)) / 1e6:.0f} M characters), {len(test)} test")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    sample = train[:: max(1, len(train) // 200_000)]
    tok.train_from_iterator(sample, trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|eos|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(str(MODEL_DIR / "tokenizer.json"))
    eos = tok.token_to_id("<|eos|>")
    for name, docs in (("train", train), ("test", test)):
        with open(DATA_DIR / f"{name}.bin", "wb") as fh:
            for i in range(0, len(docs), 20_000):
                ids = [t for e in tok.encode_batch(docs[i:i + 20_000]) for t in e.ids + [eos]]
                np.asarray(ids, np.uint16).tofile(fh)
        log(f"{name}: {os.path.getsize(DATA_DIR / f'{name}.bin') // 2 / 1e6:.1f} M tokens")


# -------------------------------------------------------------------------------------- training
def _flat(tree):
    import jax
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in leaves}


def _unflat(tree, flat):
    import jax
    import jax.numpy as jnp
    paths, treedef = jax.tree_util.tree_flatten_with_path(tree)
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(flat[jax.tree_util.keystr(p)]) for p, _ in paths])


def _mem_free_gb() -> float:
    from ..local_llm import mem_available_gb
    return mem_available_gb()


def training_core() -> int | None:
    """The one CPU core training runs on (the last one), leaving the others to discovery; None on 1-2 core machines."""
    n = os.cpu_count() or 1
    return n - 1 if n >= 3 else None


def pin_to_training_core():
    """llama.cpp slows several-fold when another process competes for its cores (measured 50 s → 160-240 s per call),
    so training keeps to one core of its own and discovery keeps the rest (see local_llm.load)."""
    c = training_core()
    if c is not None:
        try:
            os.sched_setaffinity(0, {c})
        except (AttributeError, OSError):
            pass


def training_active() -> bool:
    try:
        pid = int((DATA_DIR / "train.pid").read_text())
        return "brain" in Path(f"/proc/{pid}/cmdline").read_text()
    except (OSError, ValueError):
        return False


def save_weights(params, cfg: BrainConfig, extra: dict):
    """Weights in float16, one file per group of layers (each well under GitHub's file-size limit)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    p = _flat(params)
    groups = {"embed": {k: v for k, v in p.items() if "blocks" not in k}}
    half = cfg.layers // 2
    for g, sl in (("layers_a", slice(0, half)), ("layers_b", slice(half, None))):
        groups[g] = {k: v[sl] for k, v in p.items() if "blocks" in k}
    for g, d in groups.items():
        np.savez(MODEL_DIR / f"{g}.npz", **{k: v.astype(np.float16) for k, v in d.items()})
    (MODEL_DIR / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (MODEL_DIR / "training.json").write_text(json.dumps(extra, indent=1))


def load_weights():
    import jax.numpy as jnp
    cfg = BrainConfig(**json.loads((MODEL_DIR / "config.json").read_text()))
    parts = {g: dict(np.load(MODEL_DIR / f"{g}.npz")) for g in ("embed", "layers_a", "layers_b")}
    flat = dict(parts["embed"])
    for k in parts["layers_a"]:
        flat[k] = np.concatenate([parts["layers_a"][k], parts["layers_b"][k]])
    params = _unflat(init_params(cfg), {k: v.astype(np.float32) for k, v in flat.items()})
    return params, cfg


def train(cfg: BrainConfig | None = None, batch=16, micro=1, lr=1e-3, total_tokens=2_000_000_000, warmup=1000,
          ckpt_minutes=20, eval_every=100, hours=None, log=print):
    """Train or resume. total_tokens sets the length of the learning-rate schedule (default 2 B tokens). Each step
    sums gradients over batch/micro slices of `micro` sequences, recomputing activations in the backward pass, so the
    whole process stays near 1.3 GB (measured) and never competes with discovery for memory."""
    import jax
    import jax.numpy as jnp
    import optax

    cfg = cfg or BrainConfig()
    pin_to_training_core()
    try:                                                  # if memory ever runs out, the kernel stops training first,
        Path("/proc/self/oom_score_adj").write_text("1000")   # never discovery; the supervisor restarts it later
    except OSError:
        pass
    data = np.memmap(DATA_DIR / "train.bin", dtype=np.uint16, mode="r")
    test = np.memmap(DATA_DIR / "test.bin", dtype=np.uint16, mode="r")
    steps = total_tokens // (batch * cfg.ctx)
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, warmup, steps, lr / 10)
    decay = lambda p: jax.tree_util.tree_map(lambda x: x.ndim >= 2, p)      # no weight decay on norms
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.1, mask=decay))
    params = init_params(cfg)
    state = opt.init(params)
    step, seen, hist, t_train = 0, 0, [], 0.0
    if CKPT.exists():
        z = np.load(CKPT, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta["config"] == asdict(cfg):
            params = _unflat(params, {k[2:]: z[k] for k in z.files if k.startswith("p:")})
            state = _unflat(state, {k[2:]: z[k] for k in z.files if k.startswith("s:")})
            step, seen, hist, t_train = meta["step"], meta["tokens"], meta["history"], meta["train_seconds"]
            log(f"resumed at step {step} ({seen / 1e6:.1f} M tokens)")

    def loss_fn(p, x, y):
        return optax.softmax_cross_entropy_with_integer_labels(forward(p, x, cfg, remat=True), y).mean()

    k = batch // micro

    @jax.jit
    def update(p, s, x, y):                                  # x, y: (k, micro, ctx)
        def acc(carry, xy):
            l, g = jax.value_and_grad(loss_fn)(p, *xy)
            return (carry[0] + l / k, jax.tree_util.tree_map(lambda a, b: a + b / k, carry[1], g)), None
        zero = (jnp.zeros(()), jax.tree_util.tree_map(jnp.zeros_like, p))
        (l, g), _ = jax.lax.scan(acc, zero, (x, y))
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    ev = jax.jit(loss_fn)
    rng = np.random.default_rng(step)                     # training batches differ after each resume
    tr = np.random.default_rng(0).integers(0, len(test) - cfg.ctx - 1, 64)   # the SAME test text every time, so
    test_batches = [np.stack([test[i:i + cfg.ctx + 1] for i in tr[j:j + 8]]).astype(np.int32)   # scores compare
                    for j in range(0, 64, 8)]

    def checkpoint():
        meta = {"config": asdict(cfg), "step": step, "tokens": seen, "history": hist[-2000:], "train_seconds": t_train}
        tmp = DATA_DIR / "checkpoint.tmp.npz"
        np.savez(tmp, meta=json.dumps(meta), **{"p:" + k: v for k, v in _flat(params).items()},
                 **{"s:" + k: v for k, v in _flat(state).items()})
        tmp.replace(CKPT)
        save_weights(params, cfg, {"parameters": n_params(params), "tokens_seen": seen, "step": step,
                                   "train_seconds": round(t_train), "history": hist[-200:],
                                   "corpus_tokens": int(len(data))})
        try:                                                  # the fast (llama.cpp, ~1 ms per token) copy
            from .brain_gguf import export
            export(params, cfg)
        except Exception as e:
            log(f"  fast-format export failed: {type(e).__name__}: {e}")

    log(f"Euresis-Brain: {n_params(params) / 1e6:.1f} M parameters, {len(data) / 1e6:.0f} M training tokens, "
        f"batch {batch}x{cfg.ctx}")
    t_end = time.time() + hours * 3600 if hours else float("inf")
    last_ckpt, losses = time.time(), []
    while step < steps and time.time() < t_end:
        if PAUSE.exists() or _mem_free_gb() < 0.5:            # discovery needs the memory, or someone asked to pause
            checkpoint()
            log("memory short or pause requested — saved; exiting so the memory is free (the daemon restarts me)")
            return
        ix = rng.integers(0, len(data) - cfg.ctx - 1, batch)
        xy = np.stack([data[i:i + cfg.ctx + 1] for i in ix]).astype(np.int32)
        t0 = time.time()
        xy = xy.reshape(k, micro, cfg.ctx + 1)
        params, state, l = update(params, state, xy[..., :-1], xy[..., 1:])
        l = float(l)
        t_train += time.time() - t0
        step += 1
        seen += batch * cfg.ctx
        losses.append(l)
        if step % 10 == 0:
            log(f"step {step}  loss {np.mean(losses):.3f}  {seen / 1e6:.1f} M tokens  {seen / max(t_train, 1e-9):.0f} tok/s")
            losses = []
        if step % eval_every == 0:
            vl = float(np.mean([ev(params, b[:, :-1], b[:, 1:]) for b in test_batches]))
            hist.append({"step": step, "tokens": seen, "test_loss": round(vl, 4), "train_s": round(t_train)})
            log(f"  test loss {vl:.3f} (perplexity {math.exp(vl):.1f})")
        if time.time() - last_ckpt > ckpt_minutes * 60:
            checkpoint()
            last_ckpt = time.time()
    checkpoint()
    log(f"stopped at step {step} ({seen / 1e6:.1f} M tokens)")


def supervise(min_free_gb=2.0, log=print):
    """Keep training going for as long as Euresis runs: start a training process whenever enough memory is free,
    and start it again after it steps aside (it exits when discovery needs the memory). Stops when data/brain/pause
    exists. This process itself uses ~30 MB."""
    import subprocess
    import sys
    while not PAUSE.exists():
        if _mem_free_gb() < min_free_gb:
            time.sleep(30)
            continue
        r = subprocess.run([sys.executable, "-u", "-m", "euresis", "brain", "train"], cwd=ROOT)
        time.sleep(60 if r.returncode == 0 else 300)


# ------------------------------------------------------------------------------------------ use
def load(fast: bool = True):
    """The fastest available runner: llama.cpp on the exported 8-bit file (~1 ms per token), else JAX (~10 ms)."""
    if fast and (MODEL_DIR / "euresis-brain-q8_0.gguf").exists():
        try:
            from .brain_gguf import FastBrain
            return FastBrain()
        except ImportError:
            pass
    return Brain()


class Brain:
    def __init__(self):
        import jax
        import jax.numpy as jnp
        from tokenizers import Tokenizer
        self.params, self.cfg = load_weights()
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.eos = self.tok.token_to_id("<|eos|>")
        self.ip = for_inference(self.params, self.cfg)
        self._step = jax.jit(lambda p, c, t, i: step(p, c, t, i, self.cfg), donate_argnums=(1,))

        def _next(p, c, t, i, temp, key):
            logits, c = step(p, c, t, i, self.cfg)
            pick = jax.lax.cond(temp > 0, lambda: jax.random.categorical(key, logits / jnp.maximum(temp, 1e-6)),
                                lambda: jnp.argmax(logits))
            return pick, c
        self._next = jax.jit(_next, donate_argnums=(1,))

    def generate(self, prompt: str, max_tokens=200, temperature=0.0, seed=0, stop=("\n\n",)) -> str:
        """Writes with a key/value cache: the prompt is read once, then each new token costs a few milliseconds."""
        import jax
        ids = self.tok.encode(prompt).ids[-(self.cfg.ctx - max_tokens):] or [self.eos]
        cache = init_cache(self.cfg)
        for i, t in enumerate(ids[:-1]):
            _, cache = self._step(self.ip, cache, t, i)
        tok, pos, out, key = ids[-1], len(ids) - 1, [], jax.random.PRNGKey(seed)
        t0 = time.time()
        while len(out) < max_tokens and pos < self.cfg.ctx:
            key, sub = jax.random.split(key)
            tok, cache = self._next(self.ip, cache, tok, pos, temperature, sub)
            tok, pos = int(tok), pos + 1
            if tok == self.eos:
                break
            out.append(tok)
            if stop and any(x in self.tok.decode(out[-8:]) for x in stop):
                break
        self.last_ms_per_token = (time.time() - t0) * 1e3 / max(1, len(out))
        text = self.tok.decode(out)
        for x in stop or ():
            text = text.split(x)[0]
        return text

    def answer(self, question: str, max_tokens=160) -> tuple[str, str]:
        """Ask in the worked-problem format; returns (work, answer)."""
        text = self.generate(f"Question: {question}\nWork:", max_tokens=max_tokens, stop=("\n\n", "\nQuestion:"))
        work, _, ans = text.partition("\nAnswer:")
        return work.strip(), ans.strip().split("\n")[0]
