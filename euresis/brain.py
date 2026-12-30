"""Euresis' reasoning layer: draft → self-criticism → final answer, on top of the local model.

The language model underneath is an open one (see ``local_llm``); this layer is Euresis' own. A single reply from a
language model tends to repeat its last idea, misuse terms and contradict the evidence, so every deep thought goes
through three steps:

  1. **Draft** — the model reasons privately within a token budget, given the measured facts, exact definitions and
     the ideas it has already used up.
  2. **Checks** — plain code, no model: is the idea a repeat of an earlier one, does it misuse a defined term?
  3. **Critique** — the model attacks its own draft with those findings in hand and writes the corrected version.

Nothing here is a verified result; claims still go through the gate.
"""
from __future__ import annotations

import json
import re
import time

STOP = set("a an and are as at be been but by can could does due for from has have how in into is it its may might more "
           "of on or our possibly should so some such than that the their then there these they this those through to "
           "under via was were which while will with within would dark matter halo halos galaxy galaxies density "
           "profile profiles exhibit exhibits influenced".split())

DEFINITIONS = ("Definitions (use these words exactly):\n"
               "- cusp: density keeps rising steeply toward the CENTRE (NFW, rho ~ 1/r). core: density is flat at the "
               "centre. The steep OUTER fall-off is neither; call it the outer slope.\n"
               "- self-interacting dark matter makes cores; collisionless cold dark matter alone makes cusps; supernova "
               "feedback can turn a cusp into a core in galaxies of about 1e10-1e11 solar masses.\n"
               "- MOND / modified gravity replaces dark matter: do not combine it with a dark-matter particle.")


def words(text: str) -> set[str]:
    return {w[:7] for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in STOP}


def similarity(a: str, b: str) -> float:
    """Share of the shorter idea's content words that also appear in the other (0 = unrelated, 1 = same idea)."""
    x, y = words(a), words(b)
    return len(x & y) / min(len(x), len(y)) if x and y else 0.0


def closest(idea: str, earlier: list[str]) -> tuple[float, str]:
    return max(((similarity(idea, e), e) for e in earlier), default=(0.0, ""))


def distinct(ideas: list[str], limit: int = 8, same: float = 0.6) -> list[str]:
    """The most recent ideas, newest first, with near-duplicates collapsed."""
    out: list[str] = []
    for i in reversed([i for i in ideas if i]):
        if closest(i, out)[0] < same:
            out.append(i)
        if len(out) == limit:
            break
    return out


def problems(draft: dict, earlier: list[str], same: float = 0.6) -> list[str]:
    """Checks made by code, so the model cannot talk its way past them."""
    out = []
    hyp = str(draft.get("hypothesis") or "")
    text = (hyp + " " + str(draft.get("thinking") or "")).lower()
    s, old = closest(hyp, earlier)
    if s >= same:
        out.append(f"The hypothesis repeats an earlier idea ({s:.0%} the same words): \"{old[:160]}\". Give a different one.")
    if re.search(r"(outer|transition to|turn to|drop to)[^.]{0,25}cusp", text) or \
            re.search(r"(beyond|outside|radii\s*(>|above|greater)|>\s*\d+\s*kpc)[^.]{0,40}\bcusp", text):
        out.append("'Cusp' is used for the outer fall-off; a cusp is at the centre.")
    if re.search(r"(modified gravity|mond)\b[^.]{0,60}\b(and|with|plus)\b[^.]{0,40}(self-interact|particle)", text):
        out.append("Modified gravity and a dark-matter particle are combined; they are competing explanations.")
    if not re.search(r"\d", hyp):
        out.append("The hypothesis contains no number, so no measurement could refute it. State a predicted value or range.")
    return out


def read_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def reason(role: str, task: str, keys: str, earlier: list[str] | None = None, minutes: float = 8, think_tokens: int = 700,
           answer_tokens: int = 550, complete=None, log=print) -> dict | None:
    """Draft, check, criticise, answer. ``keys`` describes the JSON wanted. Returns the final dict with 'draft_problems'
    and 'remaining_problems', or None if the model never produced JSON. Skips the critique when time is short."""
    if complete is None:
        from . import local_llm
        complete = local_llm.complete
    earlier, t0 = earlier or [], time.time()
    used = distinct(earlier)
    ask = (task + "\n\n" + DEFINITIONS
           + ("\n\nIdeas you have already used — do NOT give these again, reworded or not:\n"
              + "\n".join(f"- {u[:170]}" for u in used) if used else "")
           + f"\n\nReply with JSON only, keys: {keys}")
    r = complete(role, [{"role": "user", "content": ask}], think=True, think_tokens=think_tokens,
                 max_tokens=answer_tokens, temperature=0.8, log=log)
    draft = read_json(r["text"])
    if draft is None:
        return None
    draft_time = time.time() - t0
    found = problems(draft, earlier)
    draft["draft_problems"], draft["remaining_problems"] = found, found
    # the critique costs ~0.7 of the draft (half the thinking budget); a flawed draft may overrun the budget by half
    if time.time() - t0 + 0.7 * draft_time > minutes * 60 * (1.5 if found else 1.0):
        return draft
    repeat = any("repeats an earlier idea" in p for p in found)
    crit = (task + "\n\n" + DEFINITIONS + ("\n\nIdeas already used:\n" + "\n".join(f"- {u[:170]}" for u in used) if used else "")
            + "\n\nYour draft:\n"
            + json.dumps({k: v for k, v in draft.items() if not k.endswith("_problems")}, ensure_ascii=False)
            + "\n\nNow attack it like a hostile referee: does any statement contradict the measurements above? Is a term "
              "misused? Is the hypothesis specific enough that public data could prove it wrong?"
            + ("\nAutomatic checks found:\n" + "\n".join(f"- {p}" for p in found) if found else "")
            + ("\nYour idea is a repeat. If the measurements still favour the same explanation, keep it but give a NEW "
               "prediction of it that none of the used ideas made (a different observable, scale or data set, with its "
               "number); otherwise give a different explanation." if repeat else "")
            + f"\n\nFix every problem and reply with the corrected JSON only, same keys: {keys}")
    r = complete(role, [{"role": "user", "content": crit}], think=True, think_tokens=think_tokens // 2,
                 max_tokens=answer_tokens, temperature=1.0 if repeat else 0.6, log=log)
    final = read_json(r["text"])
    if final is None or not final.get("hypothesis"):
        return draft
    left = problems(final, earlier)
    if len(left) > len(found):                             # the rewrite made it worse: keep the draft
        return draft
    keep = {k: v for k, v in draft.items() if not k.endswith("_problems")}
    return {**keep, **final, "draft_problems": found, "remaining_problems": left}   # the rewrite keeps unreplaced keys
