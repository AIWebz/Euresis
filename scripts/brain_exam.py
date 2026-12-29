"""Exam for Euresis' brain: questions with answers worked out by hand, same prompt for every model.

    EURESIS_LOCAL_SIZE=27b python scripts/brain_exam.py --think 600     # → prints one line per question and the score
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euresis import local_llm  # noqa: E402

G = 4.30091e-6                                             # kpc (km/s)² / Msun
Q = [  # (question, expected number or word, relative tolerance)
    ("A galaxy has enclosed mass M(<r) proportional to r^1.45. Its circular speed scales as r^p. What is p?", 0.225, .02),
    ("What is the logarithmic slope d ln(rho)/d ln(r) of an NFW profile exactly at r = r_s?", -2, .01),
    ("For rho(x) = 1/(x^2 + sqrt(1 + x^4)), what does x^2 * rho(x) approach as x goes to infinity?", 0.5, .01),
    ("A halo has a constant-density core of 0.1 solar masses per cubic parsec. What is the circular speed at r = 1 kpc, "
     "in km/s? (G = 4.30e-6 kpc (km/s)^2 / Msun)", math.sqrt(G * 4 / 3 * math.pi * 1e8), .04),
    ("In deep MOND, v^4 = G M a0. For M = 1e10 solar masses and a0 = 1.2e-10 m/s^2, what is v in km/s?",
     (6.674e-11 * 1.989e40 * 1.2e-10) ** .25 / 1e3, .04),
    ("Dark matter has self-interaction cross-section 1 cm^2/g, density 0.1 solar masses per cubic parsec and relative "
     "speed 100 km/s. How many scatterings per particle happen in 10 billion years?",
     0.1 * 1.989e33 / 3.0857e18 ** 3 * 1e7 * 3.156e17, .1),
    ("What is the de Broglie wavelength h/(m v), in kpc, of a dark-matter particle with m c^2 = 1e-22 eV moving at 100 km/s?",
     6.62607e-34 / (1.78266e-58 * 1e5) / 3.0857e19, .06),
    ("184 halo shapes are each tested once. With a Bonferroni correction at overall level 0.05, what p-value must a single "
     "shape beat?", 0.05 / 184, .03),
    ("A halo has rho(x) = x^(-0.2) * (1 + x^4)^((0.2 - 2)/4). What is its logarithmic slope d ln(rho)/d ln(x) at x = 1?",
     -0.2 + 4 * (0.2 - 2) / 4 / 2, .02),
    ("Every galaxy in list A has a core. Some galaxies in list B do not have a core. Must at least one galaxy in list B be "
     "outside list A? Answer yes or no.", "yes", 0),
    ("Wide binary stars at accelerations far below 1e-10 m/s^2 are measured to orbit exactly as Newton predicts. Which idea "
     "does this count against: cold dark matter, self-interacting dark matter, or MOND? Answer with one name.", "mond", 0),
    ("Simulated cold dark matter without gas gives density cusps, but a dwarf galaxy that formed almost no stars is found to "
     "have a core. Which explanation of cores does that dwarf count against: supernova feedback or self-interaction? "
     "Answer with 'feedback' or 'self-interaction'.", "feedback", 0),
]


def number(text: str):
    t = text.replace("−", "-").replace(",", "").replace("\\times", "x").replace("×", "x").replace("$", "").replace("\\", "")
    t = re.sub(r"\s*x\s*10\^?\{?(-?\d+)\}?", r"e\1", t)
    f = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)        # a fraction such as 1/2
    if f and float(f.group(2)):
        return float(f.group(1)) / float(f.group(2))
    m = re.search(r"-?\d*\.?\d+(?:e[-+]?\d+)?", t)
    return float(m.group(0)) if m else None


def correct(answer: str, want, tol: float) -> bool:
    if isinstance(want, str):
        return want in answer.lower() and not (want == "feedback" and "self-interaction" in answer.lower())
    got = number(answer)
    return got is not None and abs(got - want) <= tol * abs(want)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", type=int, default=600, help="thinking budget in tokens; 0 = answer directly")
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--own", action="store_true", help="examine Euresis-Brain (Euresis' own model) instead")
    a = ap.parse_args()
    right, rows, t0 = 0, [], time.time()
    pick = [q for i, q in enumerate(Q) if not a.only or i in a.only]
    own = None
    if a.own:
        from euresis.lm.brain_net import Brain
        own = Brain()
    for q, want, tol in pick:
        if own:
            t1 = time.time()
            work, got = own.answer(q)
            ok = correct(got, want, tol)
            right += ok
            rows.append({"q": q[:70], "want": want, "got": got, "ok": ok, "s": round(time.time() - t1, 1), "tokens": 1})
            print(f"{'OK ' if ok else 'BAD'} want {want} got {got!r}  {q[:60]}", flush=True)
            continue
        r = local_llm.complete("You are a careful physicist.", [{"role": "user", "content": q + "\nWork briefly, then finish "
                               "with one line: ANSWER: <value only>"}], think=a.think > 0, think_tokens=a.think,
                               max_tokens=500, temperature=0.0)
        got = re.sub(r"[*`]", "", r["text"].rsplit("ANSWER:", 1)[-1]).strip()[:80] if "ANSWER:" in r["text"] else ""
        ok = correct(got, want, tol)
        right += ok
        rows.append({"q": q[:70], "want": want, "got": got, "ok": ok, "s": r["seconds"], "tokens": r["completion_tokens"]})
        print(f"{'OK ' if ok else 'BAD'} want {want if isinstance(want, str) else f'{want:.4g}'} got {got!r} "
              f"({r['seconds']} s, {r['completion_tokens']} tokens)  {q[:60]}", flush=True)
    tk, s = sum(r["tokens"] for r in rows), sum(r["s"] for r in rows)
    name = "Euresis-Brain" if own else local_llm.info()["name"]
    print(f"SCORE {right}/{len(rows)}  {name}  think={a.think}  {tk / s:.1f} tokens/s overall  "
          f"{time.time() - t0:.0f} s", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"model": name, "think": a.think, "score": right, "rows": rows}, indent=1))
