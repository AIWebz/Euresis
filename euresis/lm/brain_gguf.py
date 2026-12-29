"""Export Euresis-Brain to a GGUF file so llama.cpp's optimised CPU kernels can run it.

Euresis-Brain's network has the same layer types as the LLaMA family (RMSNorm, rotary positions on adjacent pairs,
SwiGLU, no biases, output tied to the embedding), so llama.cpp runs it unchanged; only the file format differs.
With 8-bit weights (Q8_0) each token takes about a millisecond on this CPU instead of ~10 ms in JAX.

    python -m euresis brain export        # → models/euresis-brain/euresis-brain-q8_0.gguf
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .brain_net import MODEL_DIR, BrainConfig


def export(params, cfg: BrainConfig, out: Path | None = None, qtype: str = "Q8_0") -> Path:
    import gguf
    out = out or MODEL_DIR / f"euresis-brain-{qtype.lower()}.gguf"
    tj = json.loads((MODEL_DIR / "tokenizer.json").read_text())
    vocab = tj["model"]["vocab"]
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    assert all(t is not None for t in tokens) and len(tokens) == cfg.vocab, "tokenizer and model disagree on vocabulary"
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    eos = vocab["<|eos|>"]

    w = gguf.GGUFWriter(str(out), "llama")
    w.add_name("Euresis-Brain")
    w.add_context_length(cfg.ctx)
    w.add_embedding_length(cfg.d)
    w.add_block_count(cfg.layers)
    w.add_feed_forward_length(cfg.ffn)
    w.add_head_count(cfg.heads)
    w.add_head_count_kv(cfg.heads)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(cfg.d // cfg.heads)
    w.add_rope_freq_base(cfg.rope_base)
    w.add_vocab_size(cfg.vocab)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.CONTROL if i == eos else gguf.TokenType.NORMAL for i in range(len(tokens))])
    w.add_token_merges(merges)
    w.add_eos_token_id(eos)
    w.add_bos_token_id(eos)
    w.add_add_bos_token(False)

    q = getattr(gguf.GGMLQuantizationType, qtype)

    def mat(name, a):                                   # Euresis stores x @ W with W (in, out); GGUF wants (out, in)
        a = np.ascontiguousarray(np.asarray(a, np.float32))
        if q == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name, a)
        else:
            w.add_tensor(name, gguf.quants.quantize(a, q), raw_dtype=q)

    def vec(name, a):
        w.add_tensor(name, np.asarray(a, np.float32))

    mat("token_embd.weight", params["emb"])
    vec("output_norm.weight", params["norm"])
    b = params["blocks"]
    for i in range(cfg.layers):
        vec(f"blk.{i}.attn_norm.weight", b["an"][i])
        mat(f"blk.{i}.attn_q.weight", np.asarray(b["wq"][i]).T)
        mat(f"blk.{i}.attn_k.weight", np.asarray(b["wk"][i]).T)
        mat(f"blk.{i}.attn_v.weight", np.asarray(b["wv"][i]).T)
        mat(f"blk.{i}.attn_output.weight", np.asarray(b["wo"][i]).T)
        vec(f"blk.{i}.ffn_norm.weight", b["mn"][i])
        mat(f"blk.{i}.ffn_gate.weight", np.asarray(b["w1"][i]).T)
        mat(f"blk.{i}.ffn_up.weight", np.asarray(b["w3"][i]).T)
        mat(f"blk.{i}.ffn_down.weight", np.asarray(b["w2"][i]).T)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


class FastBrain:
    """Euresis-Brain run by llama.cpp: same answers as ``Brain``, about a millisecond per token."""

    def __init__(self, path: Path | None = None, threads: int = 2):
        from llama_cpp import Llama
        path = path or MODEL_DIR / "euresis-brain-q8_0.gguf"
        self.llm = Llama(model_path=str(path), n_ctx=512, n_threads=threads, n_batch=512, verbose=False)

    def generate(self, prompt: str, max_tokens=200, temperature=0.0, stop=("\n\n",)) -> str:
        import time
        t0 = time.time()
        r = self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=temperature, top_k=0 if temperature else 1,
                                       top_p=1.0, min_p=0.0, repeat_penalty=1.0, stop=list(stop))
        n = r["usage"]["completion_tokens"]
        self.last_ms_per_token = (time.time() - t0) * 1e3 / max(1, n)
        return r["choices"][0]["text"]

    def answer(self, question: str, max_tokens=160) -> tuple[str, str]:
        text = self.generate(f"Question: {question}\nWork:", max_tokens=max_tokens, stop=("\n\n", "\nQuestion:"))
        work, _, ans = text.partition("\nAnswer:")
        return work.strip(), ans.strip().split("\n")[0]
