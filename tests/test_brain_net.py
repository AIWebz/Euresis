import numpy as np
import pytest

jax = pytest.importorskip("jax")

from euresis.lm import brain_net as B
from euresis.lm.brain_problems import MAKERS, generate


def test_network_is_causal_and_learns():
    import optax
    cfg = B.BrainConfig(vocab=64, ctx=16, d=32, layers=2, heads=4, ffn=64)
    p = B.init_params(cfg)
    x = np.random.default_rng(0).integers(0, 64, (1, 16)).astype(np.int32)
    y = x.copy()
    y[0, 10] = (y[0, 10] + 1) % 64
    a, b = np.asarray(B.forward(p, x, cfg)), np.asarray(B.forward(p, y, cfg))
    assert np.allclose(a[0, :10], b[0, :10], atol=1e-5) and not np.allclose(a[0, 10:], b[0, 10:])
    seq = np.tile(np.arange(20), 100).astype(np.int32)
    opt = optax.adam(3e-3)
    s = opt.init(p)
    lf = lambda p, x, y: optax.softmax_cross_entropy_with_integer_labels(B.forward(p, x, cfg), y).mean()

    @jax.jit
    def up(p, s, x, y):
        l, g = jax.value_and_grad(lf)(p, x, y)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l
    rng = np.random.default_rng(1)
    for _ in range(120):
        ix = rng.integers(0, len(seq) - 17, 8)
        xy = np.stack([seq[j:j + 17] for j in ix])
        p, s, l = up(p, s, xy[:, :-1], xy[:, 1:])
    assert float(l) < 0.3


def test_weights_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "MODEL_DIR", tmp_path)
    cfg = B.BrainConfig(vocab=64, ctx=16, d=32, layers=4, heads=4, ffn=64)
    p = B.init_params(cfg, seed=3)
    B.save_weights(p, cfg, {"step": 1})
    q, cfg2 = B.load_weights()
    assert cfg2 == cfg
    x = np.arange(16, dtype=np.int32)[None]
    assert np.allclose(B.forward(p, x, cfg), B.forward(q, x, cfg), atol=2e-2)   # float16 storage


def test_worked_problems_are_well_formed():
    import random
    r = random.Random(0)
    for make in MAKERS:
        for _ in range(20):
            q, w, a = make(r)
            assert q and w and a and "nan" not in a.lower()
    d = generate(5, seed=2)
    assert all(x.startswith("Question: ") and "\nWork: " in x and "\nAnswer: " in x for x in d)


def test_cached_writing_matches_full_forward():
    cfg = B.BrainConfig(vocab=300, ctx=32, d=64, layers=3, heads=4, ffn=128)
    p = B.init_params(cfg, seed=1)
    x = np.random.default_rng(0).integers(0, 300, 20).astype(np.int32)
    full = np.asarray(B.forward(p, x[None], cfg))[0]
    ip, c = B.for_inference(p, cfg), B.init_cache(cfg)
    f = jax.jit(lambda ip, c, t, i: B.step(ip, c, t, i, cfg))
    for i in range(20):
        lg, c = f(ip, c, x[i], i)
        assert np.abs(np.asarray(lg) - full[i]).max() < 1e-4


def test_fast_runner_matches(tmp_path, monkeypatch):
    llama_cpp = pytest.importorskip("llama_cpp")
    pytest.importorskip("gguf")
    from euresis.lm import brain_gguf
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["dark matter halo core cusp rotation curve"] * 50,
                            trainers.BpeTrainer(vocab_size=300, special_tokens=["<|eos|>"],
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    n = tok.get_vocab_size()
    monkeypatch.setattr(brain_gguf, "MODEL_DIR", tmp_path)
    tok.save(str(tmp_path / "tokenizer.json"))
    cfg = B.BrainConfig(vocab=n, ctx=64, d=64, layers=2, heads=2, ffn=128)
    p = B.init_params(cfg, seed=5)
    path = brain_gguf.export(p, cfg, tmp_path / "t.gguf", "F32")
    llm = llama_cpp.Llama(model_path=str(path), n_ctx=64, logits_all=True, verbose=False)
    ids = tok.encode("dark matter halo core").ids
    llm.eval(ids)
    ref = np.asarray(B.forward(p, np.asarray(ids, np.int32)[None], cfg))[0]
    assert np.abs(np.asarray(llm.scores[:len(ids)]) - ref).max() < 1e-2
