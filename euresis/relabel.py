"""One-off corrections to past results, applied with the improved quality checks.

* data findings that hold by construction (``quality.trivial_pair``) are relabelled TRIVIAL;
* two-variable bounds state the domain the prover actually used (every variable positive);
* proved discoveries whose novelty said "literature unchecked (arXiv unreachable)" are checked against arXiv and
  OpenAlex now that both are reachable.

    python -m euresis relabel
"""
from __future__ import annotations

from . import quality
from .registry import Registry


def run(reg: Registry | None = None, log=print) -> dict:
    from .physics_discover2 import FAMILIES, literature_check
    reg = reg or Registry()
    out = {"trivial": 0, "domain": 0, "literature": 0}
    with reg.batch():
        for c in reg.claims(kind="empirical", status="verified-numeric"):
            nov = c.get("novelty") or ""
            if nov.startswith(("KNOWN", "MODEL OUTPUT", "TRIVIAL")):
                continue
            why = quality.trivial_pair(c["payload"].get("x", ""), c["payload"].get("y", ""))
            if why:
                reg.set_novelty(c["id"], f"TRIVIAL (true by construction): {why}")
                out["trivial"] += 1
        for c in reg.claims(kind="physics-relation"):
            if not c["source"].startswith("physics_discover2"):
                continue
            stmt = c["statement"]
            fam = stmt.split("]", 1)[0].split(": ", 1)[-1]
            F = FAMILIES.get(fam)
            if F:
                old = f"on {', '.join(F['assumptions'])} ("
                new = f"on {quality.positive_domain(F['vars'], F['assumptions'])} ("
                if old in stmt and new not in stmt:
                    reg.set_statement(c["id"], stmt.replace(old, new, 1))
                    out["domain"] += 1
            nov = c.get("novelty") or ""
            if c["status"] == "proved" and nov.startswith("not a known result") and F and \
                    ("arXiv unreachable" in nov or "literature: likely" in nov or "literature: related" in nov):
                fn, rhs = (x.strip() for x in stmt.split("] ", 1)[1].split("   on ")[0].split(" ≥ "))
                k, gn = rhs.split(" × ", 1)
                lit = literature_check(F.get("subject", "physics"), fam, fn, gn, k)
                caveat = ("; involves a model-proposed quantity whose physical meaning is unverified"
                          if "model-proposed" in nov else "")
                reg.set_novelty(c["id"], "not a known result in Euresis' knowledge; not implied by proved bounds; "
                                + lit + caveat)
                out["literature"] += 1
                log(f"  literature check: {stmt[:80]}… → {lit[:140]}")
    log(f"relabelled: {out['trivial']} trivial data findings, {out['domain']} domain statements corrected, "
        f"{out['literature']} discoveries checked against the literature")
    return out
