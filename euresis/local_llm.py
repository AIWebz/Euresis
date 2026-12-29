"""Local language model backend — Euresis' own brain runs on this machine, no API needed.

The weights are open models run with llama.cpp on the CPU: Qwen3-8B by default
(Apache-2.0, 5 GB). A 27-billion-parameter option (Ternary-Bonsai-2.5-27B by Prism ML,
a ternary build of Qwen3.8-27B; EURESIS_LOCAL_SIZE=27b) answers better but measured
only ~0.6 tokens/s on this 4-core CPU, too slow for the discovery loop. Euresis did not
train these weights; its own model is Euresis-Brain (``euresis/lm/brain_net.py``), and
its own reasoning layer is ``brain.py``. The model is used as the reasoning core that calls Euresis'
verified tools. Nothing it says is trusted — claims go through the verification gate.

    python -m euresis local download      # fetch the weights (5 GB) into data/models/
    python -m euresis local info
    python -m euresis local chat "question"
    python -m euresis research "question" --backend local

Tool calling uses each model's native format (tool schemas in the system prompt):
Qwen3 writes <tool_call>{"name": ..., "arguments": {...}}</tool_call>, the 27B writes
<tool_call><function=name><parameter=key>value</parameter></function></tool_call>;
results are returned as <tool_response>…</tool_response>.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "data" / "models"
CACHE_DIR = ROOT / "data" / "llm_cache"
CHAT_MARK = ROOT / "data" / "chat_active"       # touched by the chat server while people are chatting
MODELS = {
    "27b": {"file": "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "name": "Ternary-Bonsai-2.5-27B", "parameters": "27.4 B",
            "size_gb": 7.7, "extra_gb": 1.0, "min_runner": (0, 3, 38), "quant": "ternary, Q2_0 packing", "style": "qwen35",
            "sha256": "84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa",
            "url": "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/"
                   "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            "source": "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF"},
    "8b": {"file": "Qwen3-8B-Q4_K_M.gguf", "name": "Qwen3-8B", "parameters": "8.2 B", "size_gb": 5.0,
           "url": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
           "source": "https://huggingface.co/Qwen/Qwen3-8B-GGUF"},
    "14b": {"file": "Qwen3-14B-Q4_K_M.gguf", "name": "Qwen3-14B", "parameters": "14.8 B", "size_gb": 9.0,
            "url": "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
            "source": "https://huggingface.co/Qwen/Qwen3-14B-GGUF"},
}


def _runner_ok(size: str) -> bool:
    """Older llama.cpp builds load the 27B without a warning and then write garbage, so they must not use it."""
    need = MODELS[size].get("min_runner")
    if not need:
        return True
    try:
        import llama_cpp
        return tuple(int(x) for x in re.findall(r"\d+", llama_cpp.__version__)[:3]) >= need
    except ImportError:
        return False


def _installed(size: str) -> bool:
    f = MODEL_DIR / MODELS[size]["file"]
    if not _runner_ok(size):
        return False
    return f.exists() and f.stat().st_size > MODELS[size]["size_gb"] * 0.9e9


def size() -> str:
    """Which local model to use: EURESIS_LOCAL_SIZE (27b | 14b | 8b), else the installed one that runs at a usable
    speed here: 8B, then 27B, then 14B (nothing installed → the 8B is what to download)."""
    want = os.environ.get("EURESIS_LOCAL_SIZE", "").lower()
    if want in MODELS:
        return want
    return next((k for k in ("8b", "27b", "14b") if _installed(k)), "8b")


def style() -> str:
    return MODELS[size()].get("style", "qwen3")


def info() -> dict:
    m = MODELS[size()]
    return {"name": m["name"], "parameters": m["parameters"], "quantisation": m.get("quant", "Q4_K_M (4-bit)"),
            "size_gb": m["size_gb"], "license": "Apache-2.0", "source": m["source"]}


MODEL_INFO = info()            # kept for callers that read it at import time
MODEL_FILE = MODELS[size()]["file"]
MODEL_URL = MODELS[size()]["url"]

_LLM = None


def model_path() -> Path:
    return Path(os.environ.get("EURESIS_LOCAL_MODEL", MODEL_DIR / MODELS[size()]["file"]))


def available() -> bool:
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        return False
    p = model_path()
    return p.exists() and p.stat().st_size > 4_000_000_000


def download(which: str | None = None, log=print) -> Path:
    m = MODELS[which or size()]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / m["file"]
    log(f"downloading {m['name']} ({m['size_gb']} GB) → {out}")
    part = out.with_name(out.name + ".part")          # a half-finished file is never mistaken for a model
    subprocess.run(["curl", "-fL", "-C", "-", "--retry", "5", "-o", str(part), m["url"]], check=True)
    if m.get("sha256"):
        h = hashlib.sha256()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        if h.hexdigest() != m["sha256"]:
            part.unlink()
            raise RuntimeError(f"{m['name']}: the download does not match its published checksum; deleted it")
    part.replace(out)
    return out


def _cgroup_free_gb() -> float:
    """Free memory under this container's memory limit (cgroup v2 or v1), counting reclaimable file cache (not
    pages a running program has mapped) as free; inf if there is no limit. The kernel kills a process when the cgroup limit is hit, even while
    /proc/meminfo still shows memory available, so this is the number that matters."""
    try:
        cg = next((l.split(":", 2)[2] for l in Path("/proc/self/cgroup").read_text().splitlines()
                   if l.split(":")[1] in ("memory", "")), "/")
        for base, lim, cur in ((Path("/sys/fs/cgroup") / cg.lstrip("/"), "memory.max", "memory.current"),
                               (Path("/sys/fs/cgroup/memory") / cg.lstrip("/"), "memory.limit_in_bytes",
                                "memory.usage_in_bytes")):
            if (base / lim).exists() and (base / cur).exists():
                raw = (base / lim).read_text().strip()
                if raw == "max" or int(raw) > 1 << 60:
                    return float("inf")
                stat = dict(l.split() for l in (base / "memory.stat").read_text().splitlines() if " " in l)
                # file cache is reclaimable by the kernel (active or inactive), except pages a running program has
                # mapped (e.g. a loaded model's weights); anonymous memory is what really counts against the limit
                cache = int(stat.get("total_active_file", stat.get("active_file", 0))) + \
                    int(stat.get("total_inactive_file", stat.get("inactive_file", 0)))
                mapped = int(stat.get("total_mapped_file", stat.get("mapped_file", stat.get("file_mapped", 0))))
                free = int(raw) - int((base / cur).read_text()) + max(0, cache - mapped)
                return free / 1e9
    except (OSError, ValueError, StopIteration, IndexError):
        pass
    return float("inf")


def mem_available_gb() -> float:
    """Free memory in GB: the smaller of the container limit's headroom and the kernel's MemAvailable."""
    avail = float("inf")
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1e6
    except OSError:
        pass
    return min(avail, _cgroup_free_gb())


def mem_needed_gb() -> float:
    # measured for the 8B model: ~6.8 GB private memory (llama.cpp repacks the weights) + context buffers
    return MODELS[size()]["size_gb"] + MODELS[size()].get("extra_gb", 2.5)


def touch_chat():
    try:
        CHAT_MARK.parent.mkdir(parents=True, exist_ok=True)
        CHAT_MARK.touch()
    except OSError:
        pass


def chat_active(minutes: float = 15) -> bool:
    """True while the chat server has been used recently: discovery then runs without the model, so two copies
    of it never compete for memory (two copies do not fit in 15 GB and the kernel kills one)."""
    try:
        return time.time() - CHAT_MARK.stat().st_mtime < minutes * 60
    except OSError:
        return False


def loaded() -> bool:
    return _LLM is not None


def unload():
    """Free the model's memory (it reloads in a few seconds when next needed)."""
    global _LLM
    if _LLM is not None:
        try:
            _LLM.close()
        except Exception:
            pass
        _LLM = None
        import gc
        gc.collect()


def load(n_ctx: int | None = None, log=print):
    """Load once per process; later calls reuse it.
    Speed-up: a disk cache of evaluated prompts, so the long system prompt with the tool list is not re-read on
    every run."""
    global _LLM
    if _LLM is None:
        free, need = mem_available_gb(), mem_needed_gb()
        if free < need:
            raise MemoryError(f"not enough free memory to load {info()['name']} ({free:.1f} GB free, {need:.1f} GB "
                              "needed); another Euresis process is probably using the model")
        from llama_cpp import Llama, LlamaDiskCache
        t0 = time.time()
        # (prompt-lookup decoding was tried: in this llama.cpp version it needs logits for every context position,
        #  ~7.5 GB extra at this context length — more than the machine has — so it is not used)
        n_ctx = n_ctx or int(os.environ.get("EURESIS_LOCAL_CTX", "12288"))
        threads = os.cpu_count() or 4
        try:                                     # Euresis-Brain trains on a core of its own: keep off it
            from .lm.brain_net import training_active, training_core
            if training_active() and training_core() is not None:
                os.sched_setaffinity(0, set(range(threads)) - {training_core()})
                threads -= 1
        except Exception:
            pass
        _LLM = Llama(model_path=str(model_path()), n_ctx=n_ctx, n_threads=threads, n_batch=512, verbose=False)
        if os.environ.get("EURESIS_NO_PROMPT_CACHE") is None and style() == "qwen3":   # saved states only suit Qwen3
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _LLM.set_cache(LlamaDiskCache(cache_dir=str(CACHE_DIR / size()), capacity_bytes=3 << 30))
        log(f"loaded {info()['name']} in {time.time() - t0:.0f} s")
    return _LLM


# ------------------------------------------------------------------ prompting
def _tools_block(tools: list[dict]) -> str:
    if style() == "qwen35":
        fns = [json.dumps({"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                             "parameters": t["input_schema"]}}) for t in tools]
        return ("\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + "\n".join(fns)
                + "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                "</function>\n</tool_call>\n\nFunction calls must follow this format exactly, and required parameters must "
                "be given.")
    fns = [json.dumps({"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}}) for t in tools]
    return ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "\n".join(fns) + "\n</tools>\n\nFor each function call, return a json object with function name and "
            "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def render(system: str, messages: list[dict], tools: list[dict] | None, think: bool) -> str:
    """ChatML prompt in Qwen3's format. messages: {role: user|assistant|tool, content: str}."""
    out = f"<|im_start|>system\n{system}{_tools_block(tools) if tools else ''}<|im_end|>\n"
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "tool":                 # consecutive tool results go in one user turn
            parts = []
            while i < len(messages) and messages[i]["role"] == "tool":
                parts.append(f"<tool_response>\n{messages[i]['content']}\n</tool_response>")
                i += 1
            out += "<|im_start|>user\n" + "\n".join(parts) + "<|im_end|>\n"
            continue
        empty = "<think>\n\n</think>\n\n" if style() == "qwen35" and m["role"] == "assistant" else ""
        out += f"<|im_start|>{m['role']}\n{empty}{m['content']}<|im_end|>\n"
        i += 1
    out += "<|im_start|>assistant\n"
    if not think:
        out += "<think>\n\n</think>\n\n"        # the switch for non-thinking mode
    elif style() == "qwen35":
        out += "<think>\n"
    return out


_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_XCALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_XPARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _value(v: str):
    """Parameters arrive as text; objects, lists, numbers and booleans are JSON, everything else is a string."""
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def parse(text: str) -> tuple[str, list[dict]]:
    """Split a completion into visible text and tool calls (either model's format), hiding the private thinking."""
    if "</think>" in text and "<think>" not in text.split("</think>", 1)[0]:
        text = text.split("</think>", 1)[1]              # the prompt itself opened the <think> block
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    calls = []
    for m in _CALL.finditer(text):
        try:
            d = json.loads(m.group(1))
            calls.append({"name": d["name"], "arguments": d.get("arguments") or {}})
        except (json.JSONDecodeError, KeyError):
            calls.append({"name": "_invalid", "arguments": {"raw": m.group(1)[:500]}})
    for m in _XCALL.finditer(text):
        calls.append({"name": m.group(1), "arguments": {k: _value(v) for k, v in _XPARAM.findall(m.group(2))}})
    return _XCALL.sub("", _CALL.sub("", text)).strip(), calls


_END_THINKING = "\n\nTime is up; I will answer now with what I have.\n</think>\n\n"


def _feed_prompt(llm, ids: list[int]):
    """Evaluate the prompt, reusing whatever start of it is still in the model's memory from the previous call."""
    old = llm._input_ids.tolist()
    n = next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), len(ids)))
    n = min(n, len(ids) - 1)                             # always evaluate at least one token, to get fresh scores
    if n > 0 and (n == llm.n_tokens or llm._ctx.kv_cache_seq_rm(-1, n, -1)):
        llm.n_tokens = n
    else:                                                # nothing shared, or the model cannot rewind (hybrid attention)
        llm.reset()
        llm._ctx.kv_cache_clear()
        n = 0
    llm.eval(ids[n:])


def _generate(llm, prompt: str, max_tokens: int, temperature: float, think: bool, think_tokens: int) -> tuple[str, dict]:
    """Token loop with a thinking budget: after think_tokens the thinking is closed and the answer (max_tokens) starts,
    so a long train of thought can never use up the room for the answer."""
    ids = llm.tokenize(prompt.encode(), add_bos=False, special=True)
    room = llm.n_ctx() - len(ids) - 8
    if room < 64:
        raise ValueError(f"prompt of {len(ids)} tokens exceeds the context window of {llm.n_ctx()}")
    close = llm.tokenize(b"</think>", add_bos=False, special=True)[-1]
    stops = {llm.token_eos()} | {llm.tokenize(t, add_bos=False, special=True)[0] for t in (b"<|im_end|>", b"<|endoftext|>")}
    think_tokens = max(0, min(think_tokens, room - max_tokens - 40))
    _feed_prompt(llm, ids)
    out, thinking, n_think, n_answer, finish = [], think, 0, 0, "length"
    while len(out) < room:
        tok = llm.sample(temp=temperature, top_p=0.95, top_k=20, min_p=0.0, repeat_penalty=1.0)
        if tok in stops:
            finish = "stop"
            break
        step = [tok]
        if thinking:
            n_think += 1
            if tok == close:
                thinking = False
            elif n_think >= think_tokens:
                step += llm.tokenize(_END_THINKING.encode(), add_bos=False, special=True)
                thinking = False
        else:
            n_answer += 1
        out += step
        if n_answer >= max_tokens:
            break
        llm.eval(step)
    return (llm.detokenize(out, special=True).decode("utf-8", "replace"),
            {"prompt_tokens": len(ids), "completion_tokens": n_think + n_answer, "thinking_tokens": n_think,
             "finish": finish})


BUSY = MODEL_DIR.parent / "llm_busy"         # exists while a model is writing


def busy() -> bool:
    """True while some process is generating with the local model (stale marks from dead processes are ignored)."""
    try:
        return Path(f"/proc/{int(BUSY.read_text())}").exists()
    except (OSError, ValueError):
        return False


def complete(system: str, messages: list[dict], tools: list[dict] | None = None, think: bool = False,
             max_tokens: int = 1500, temperature: float = 0.6, log=print, think_tokens: int = 1200) -> dict:
    """think=True lets the model reason privately for up to think_tokens before its answer of up to max_tokens.
    A busy mark (process id) is kept while it writes, so other processes can tell."""
    llm = load(log=log)
    t0 = time.time()
    try:
        BUSY.write_text(str(os.getpid()))
    except OSError:
        pass
    try:
        return _complete(llm, system, messages, tools, think, max_tokens, temperature, log, think_tokens, t0)
    finally:
        BUSY.unlink(missing_ok=True)


def _complete(llm, system, messages, tools, think, max_tokens, temperature, log, think_tokens, t0) -> dict:
    try:
        text, u = _generate(llm, render(system, messages, tools, think), max_tokens, temperature, think, think_tokens)
    except ValueError as e:                      # prompt longer than a small (fast) context: reload with the full one
        if "context" not in str(e).lower() or llm.n_ctx() >= 12288:
            raise
        unload()
        llm = load(n_ctx=12288, log=log)
        text, u = _generate(llm, render(system, messages, tools, think), max_tokens, temperature, think, think_tokens)
    visible, calls = parse(text)
    return {"raw": text, "text": visible, "calls": calls, "seconds": round(time.time() - t0, 1), **u}


def ask(question: str, context: str = "", system: str | None = None, think: bool = False, log=print) -> str | None:
    if not available():
        return None
    sys_ = system or ("You are the language interface of Euresis, a scientific discovery engine. Answer using the "
                      "supplied knowledge and derived results. Show governing equations, keep units consistent, "
                      "state assumptions, and say clearly when something is a hypothesis.")
    content = (f"<knowledge>\n{context}\n</knowledge>\n\nQuestion: {question}" if context else question)
    return complete(sys_, [{"role": "user", "content": content}], think=think, max_tokens=1200, log=log)["text"]
