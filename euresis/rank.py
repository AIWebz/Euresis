"""Ranking: which of Euresis' results actually matter — so reports lead with the best few, not thousands of rows.

Every verified or proved claim gets an interest score from what its labels say:

* excluded outright — refuted/unverified claims, known results, results that follow from other proved results,
  simulated-data relations, relations that hold by construction (statistic vs p-value, residual vs source, …);
* rewarded — a two-variable DISCOVERY, a literature search with no close match, an AI-research finding that
  replicated on a second task and held at twice the width (and was adopted into the recipe), a data finding with a
  high held-out R²;
* penalised — model-invented quantities whose meaning is unverified, related work found in the literature,
  bulk results (each solved octal game is correct but individually minor).

The top results are written to ``space/top_results.md`` (and ``space/top_results.json``) after every daemon stage.

    python -m euresis top
"""
from __future__ import annotations

import json
import re
import time

from .quality import trivial_pair
from .registry import ROOT, Registry, atomic_write

OUT_MD = ROOT / "space" / "top_results.md"
OUT_JSON = ROOT / "space" / "top_results.json"


def score(c: dict) -> tuple[float, str] | None:
    """(score, category) or None if the claim should not be reported."""
    st, nov, kind = c["status"], c.get("novelty") or "", c["kind"]
    low = nov.lower()
    if st not in ("proved", "verified-numeric"):
        return None
    if low.startswith(("known", "model output", "trivial", "did not replicate", "withdrawn", "expected by construction")) or "follows from proved" in low \
            or "not counted" in low:
        return None
    s, cat = 0.0, kind
    if "likely already published" in low:
        s -= 3
    elif "related work exists" in low:
        s -= 1
    elif "no close match" in low or "none states this bound" in low:
        s += 2
    elif "possibly known" in low:
        s -= 3
    if kind == "physics-relation":
        if "not a known result" not in low:
            return None
        s += 10
        cat = "proved discovery"
        if "model-proposed" in c["statement"] or "model-proposed" in low:
            s -= 3
    elif kind == "ml":
        cat = "AI-research finding"
        s += 8 - (3 if low.startswith("provisional") else 0)
        if "holds at 2× width" in nov:
            s += 3
        try:
            eff = c["evidence"]["replication"]
            s += min(4.0, 20 * min(abs(e["relative_change"]) for e in eff))
        except (TypeError, KeyError, ValueError):
            pass
    elif kind == "empirical":
        p = c.get("payload") or {}
        if trivial_pair(p.get("x", ""), p.get("y", "")):
            return None
        if re.search(r"simulat|\bMD\b|LAMMPS|\bDFT\b|molecular dynamics|synthetic", c["statement"], re.I):
            return None                              # simulated data reflect the model's own equations
        cat = "data finding"
        ev = c.get("evidence") if isinstance(c.get("evidence"), dict) else {}
        r2 = ev.get("held_out_r2") or 0
        s += 3 + 4 * min(1.0, max(0.0, (r2 - 0.85) / 0.13))
        if r2 >= 0.995:
            s -= 3                                   # near-exact: probably one column is computed from the other
        if "unlabelled" in c["statement"] or "no column names" in low:
            s -= 3
    elif kind == "dark-matter":
        cat = "dark-matter finding"
        s += 7
    elif kind == "game":
        cat = "solved game"
        s += 0.5
    elif kind == "music":
        cat = "music theorem"
        s += 3
    else:
        s += 2
    return s, cat


def top(reg: Registry | None = None, n: int = 30) -> list[dict]:
    reg = reg or Registry()
    rows = []
    for c in reg.claims():
        r = score(c)
        if r:
            rows.append({"score": round(r[0], 2), "category": r[1], "id": c["id"], "status": c["status"],
                         "statement": c["statement"], "novelty": c.get("novelty", "")})
    rows.sort(key=lambda r: -r["score"])
    out, per_source = [], {}
    for r in rows:                                   # at most two results per dataset / per physical system
        src = r["statement"].split("):", 1)[0] if r["category"] == "data finding" else r["statement"].split("]")[0]
        cap = {"data finding": 2, "proved discovery": 99}.get(r["category"], 4)
        if per_source.get(src, 0) >= cap:
            continue
        per_source[src] = per_source.get(src, 0) + 1
        out.append(r)
        if len(out) >= n:
            break
    return out


def write(reg: Registry | None = None, n: int = 30, log=None) -> list[dict]:
    rows = top(reg, n)
    lines = [f"# Euresis — top {len(rows)} results", "",
             f"Ranked by interest (see `euresis/rank.py`), updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. "
             "Known results, results implied by other results, and relations that hold by construction are excluded.",
             ""]
    for i, r in enumerate(rows, 1):
        lines += [f"{i}. **[{r['category']}, score {r['score']}]** {r['statement']}",
                  f"   - status: {r['status']}; {r['novelty']}  `{r['id']}`", ""]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(OUT_MD, "\n".join(lines) + "\n")
    atomic_write(OUT_JSON, json.dumps(rows, indent=1) + "\n")
    if log:
        log(f"top results updated: {len(rows)} ranked → space/top_results.md")
    return rows
