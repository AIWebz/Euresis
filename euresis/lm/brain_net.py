"""Euresis-Brain: Euresis' own language model — its own architecture, tokenizer and weights, trained from zero here.

Nothing in it comes from another model. The network is a decoder-only transformer written in JAX:
token embedding → N blocks of [RMSNorm → causal multi-head attention with rotary positions → residual,
RMSNorm → SwiGLU feed-forward → residual] → RMSNorm → output tied to the embedding. The tokenizer is a byte-level
BPE trained on Euresis' own corpus (``brain_corpus``). Training is AdamW with warm-up and cosine decay, resumable
from checkpoints, and pauses itself when the machine is short of memory so it never disturbs discovery.

    python -m euresis brain build        # corpus → tokenizer → token files
    python -m euresis brain train        # train (resumes); runs for days at low priority
    python -m euresis brain ask "..."    # write with the current weights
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


def forward(params, idx, cfg: BrainConfig):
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

    x, _ = jax.lax.scan(block, x, params["blocks"])
    return _rms(x, params["norm"]) @ params["emb"].T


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


def train(cfg: BrainConfig | None = None, batch=16, lr=1e-3, total_tokens=2_000_000_000, warmup=1000,
          ckpt_minutes=20, eval_every=500, hours=None, log=print):
    """Train or resume. total_tokens sets the length of the learning-rate schedule (default 2 B tokens)."""
    import jax
    import jax.numpy as jnp
    import optax

    cfg = cfg or BrainConfig()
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
        return optax.softmax_cross_entropy_with_integer_labels(forward(p, x, cfg), y).mean()

    @jax.jit
    def update(p, s, x, y):
        l, g = jax.value_and_grad(loss_fn)(p, x, y)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    ev = jax.jit(loss_fn)
    rng = np.random.default_rng(step)
    tr = rng.integers(0, len(test) - cfg.ctx - 1, 32)
    test_batches = [np.stack([test[i:i + cfg.ctx + 1] for i in tr[j:j + 8]]).astype(np.int32) for j in range(0, 32, 8)]

    def checkpoint():
        meta = {"config": asdict(cfg), "step": step, "tokens": seen, "history": hist[-2000:], "train_seconds": t_train}
        tmp = DATA_DIR / "checkpoint.tmp.npz"
        np.savez(tmp, meta=json.dumps(meta), **{"p:" + k: v for k, v in _flat(params).items()},
                 **{"s:" + k: v for k, v in _flat(state).items()})
        tmp.replace(CKPT)
        save_weights(params, cfg, {"parameters": n_params(params), "tokens_seen": seen, "step": step,
                                   "train_seconds": round(t_train), "history": hist[-200:],
                                   "corpus_tokens": int(len(data))})

    log(f"Euresis-Brain: {n_params(params) / 1e6:.1f} M parameters, {len(data) / 1e6:.0f} M training tokens, "
        f"batch {batch}x{cfg.ctx}")
    t_end = time.time() + hours * 3600 if hours else float("inf")
    last_ckpt, losses = time.time(), []
    while step < steps and time.time() < t_end:
        if PAUSE.exists() or _mem_free_gb() < 1.5:            # discovery needs the memory, or someone asked to pause
            checkpoint()
            while (PAUSE.exists() or _mem_free_gb() < 2.5) and time.time() < t_end:
                time.sleep(30)
            continue
        ix = rng.integers(0, len(data) - cfg.ctx - 1, batch)
        xy = np.stack([data[i:i + cfg.ctx + 1] for i in ix]).astype(np.int32)
        t0 = time.time()
        params, state, l = update(params, state, xy[:, :-1], xy[:, 1:])
        l = float(l)
        t_train += time.time() - t0
        step += 1
        seen += batch * cfg.ctx
        losses.append(l)
        if step % 50 == 0:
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


# ------------------------------------------------------------------------------------------ use
class Brain:
    def __init__(self):
        import jax
        from tokenizers import Tokenizer
        self.params, self.cfg = load_weights()
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.eos = self.tok.token_to_id("<|eos|>")
        self._f = jax.jit(lambda p, x: forward(p, x, self.cfg))

    def generate(self, prompt: str, max_tokens=200, temperature=0.0, seed=0, stop=("\n\n",)) -> str:
        import jax
        ids = self.tok.encode(prompt).ids[-(self.cfg.ctx - max_tokens):]
        out, rng = [], np.random.default_rng(seed)
        buf = np.zeros((1, self.cfg.ctx), np.int32)
        for _ in range(max_tokens):
            seq = (ids + out)[-self.cfg.ctx:]
            buf[0, :len(seq)] = seq
            logits = np.asarray(self._f(self.params, buf)[0, len(seq) - 1])
            if temperature <= 0:
                t = int(logits.argmax())
            else:
                p = np.exp((logits - logits.max()) / temperature)
                t = int(rng.choice(len(p), p=p / p.sum()))
            if t == self.eos:
                break
            out.append(t)
            text = self.tok.decode(out)
            if any(s in text for s in stop):
                break
        return self.tok.decode(out)

    def answer(self, question: str, max_tokens=160) -> tuple[str, str]:
        """Ask in the worked-problem format; returns (work, answer)."""
        text = self.generate(f"Question: {question}\nWork:", max_tokens=max_tokens, stop=("\n\n", "\nQuestion:"))
        work, _, ans = text.partition("\nAnswer:")
        return work.strip(), ans.strip().split("\n")[0]
