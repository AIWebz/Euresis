"""Euresis thinking out loud about dark matter, and fetching from the internet what it says it needs.

Each slice Euresis' brain (the local model plus the reasoning layer in ``brain.py``) reads a summary of every
result so far, writes down what it thinks is going on and what
information would help most, and names searches. Euresis then runs those searches (arXiv papers, Wikipedia,
dataset archives), lets the model read the top abstracts, and records everything in space/dark_matter_thinking.md
so people can see its reasoning and supply what it asks for.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from . import brain
from . import dark_matter as dm

THINK = dm.ROOT / "space" / "dark_matter_thinking.md"
UA = {"User-Agent": "euresis-research/1.0 (dark-matter study)"}


def _get(url, timeout=40) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def arxiv(query: str, n=5, sort="relevance") -> list[dict]:
    stop = {"of", "the", "in", "and", "a", "an", "for", "on", "with", "to", "from", "by", "at", "as", "or"}
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query) if w.lower() not in stop][:6]
    q = urllib.parse.quote(" AND ".join(f"all:{w}" for w in words) or f"all:{query}")   # every key word must match
    url = f"https://export.arxiv.org/api/query?search_query={q}&max_results={n}&sortBy={sort}"
    for attempt in range(3):                          # arXiv answers 429/503 when busy; back off and retry
        try:
            x = ET.fromstring(_get(url))
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))
        except (TimeoutError, urllib.error.URLError):          # slow or dropped connection: retry too
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in x.findall("a:entry", ns):
        out.append({"id": (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1],
                    "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
                    "summary": " ".join((e.findtext("a:summary", "", ns) or "").split()),
                    "published": (e.findtext("a:published", "", ns) or "")[:10]})
    return out


def openalex(query: str, n=10, sort="relevance") -> list[dict]:
    """Paper search through OpenAlex (free, no key) — used when arXiv is rate-limiting or down."""
    order = "&sort=publication_date:desc" if sort == "submittedDate" else ""
    q = urllib.parse.quote(f"{query} dark matter" if "dark matter" not in query.lower() else query)
    url = (f"https://api.openalex.org/works?filter=title_and_abstract.search:{q},has_abstract:true,type:article|preprint"
           f"&per_page={n}{order}&select=id,doi,title,publication_date,abstract_inverted_index")
    out = []
    for w in json.loads(_get(url)).get("results", []):
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((i, t) for t, idx in inv.items() for i in idx)
        out.append({"id": (w.get("doi") or w.get("id") or "").rsplit("/", 1)[-1] if not w.get("doi")
                    else w["doi"].replace("https://doi.org/", "doi:"),
                    "title": " ".join((w.get("title") or "").split()),
                    "summary": " ".join(t for _, t in words),
                    "published": (w.get("publication_date") or "")[:10]})
    return [p for p in out if p["title"] and len(p["summary"]) > 200 and "10.5281/" not in p["id"]]  # drop Zenodo uploads


def search_papers(query: str, n=10, sort="relevance") -> list[dict]:
    try:
        return arxiv(query, n, sort)
    except Exception:                                 # arXiv busy or unreachable: fall back to OpenAlex
        return openalex(query, n, sort)


def wikipedia(topic: str) -> str:
    t = urllib.parse.quote(topic.strip().replace(" ", "_"))
    try:
        return json.loads(_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{t}")).get("extract", "")
    except Exception:
        return ""


def summary(st: dict) -> str:
    d = st.get("done", {})
    L = []
    if "baseline" in d:
        m = d["baseline"]["A"]["median_outer_chi2"]
        L.append("Rotation curves (175 SPARC galaxies, outer 30% predicted, fixed stellar M/L): median chi2/N "
                 + ", ".join(f"{k.split(' (')[0]} {v:.2f}" for k, v in m.items()) + f"; MOND a0 = {d['baseline']['a0']:.3g}")
    if "merger" in d:
        m = d["merger"]
        L.append(f"Gaia DR3: Gaia-Sausage-Enceladus collision debris is {m['fraction']:.0%} of fast halo stars, beta "
                 f"{m['beta']:.2f}")
    tried = [v for v in st.get("tried", {}).values() if v.get("median") is not None]
    if tried:
        L.append(f"Open search: {len(st['tried'])} halo shapes tried; {sum(1 for v in tried if v.get('ok_A'))} beat the "
                 "standard models on half A; almost all failed replication; the recurring winner is a near-flat core "
                 "with a sharp turn to rho ~ r^-2 (Zhao alpha 3-5, beta ~2, gamma ~0)")
    L += _verdicts(d.get("tests", {}))
    return "\n".join(f"- {x}" for x in L) + ("\n(NOTE: 'verified' means a measurement replicated on held-out data — "
                                             "it does not mean the dark-matter candidate passed.)")


def _verdicts(t: dict) -> list[str]:
    """Plain-language verdict per candidate test, so the model cannot mistake 'replicated' for 'candidate passed'."""
    out = []
    g = lambda k, *p, default=None: (lambda x: x)(_dig(t.get(k, {}), p, default))
    if "free-ml" in t:
        out.append("Cored vs cuspy (NFW/cold dark matter) halos with each galaxy's stellar mass fitted: NOT settled — "
                   "one half shows no preference, the other prefers cores")
    lb = g("free-ml", "likelihood_B", "best_lnL")
    if lb:
        out.append(f"Model comparison: best total held-out likelihood = {lb} on both halves, but most galaxies "
                   "individually prefer dark-matter halos; MOND has the worst median fit")
    if "sidm" in t:
        a = t["sidm"].get("A", {})
        out.append(f"Self-interacting dark matter: CONSISTENT if the cross-section is ~{a.get('median_sigma_m', 0):.2g} "
                   f"cm²/g at ~{a.get('median_vmean', 0):.0f} km/s, falling with speed (not a proof)")
    if "fdm" in t:
        out.append("Fuzzy (ultra-light) dark matter: FAILS — galaxy cores grow with halo mass, opposite to its soliton "
                   "prediction, and dwarfs and spirals imply particle masses ~50x apart")
    if "wide-binaries" in t:
        out.append(f"Wide binary stars (Gaia): gravity is {t['wide-binaries'].get('verdict', '?').upper()} at low "
                   "accelerations — no MOND boost, which favours real dark matter over modified gravity")
    if "gamma" in t:
        out.append("Gamma rays from dwarf galaxies: NO excess — no sign of dark-matter annihilation")
    if "dwarfs" in t:
        out.append("Milky Way dwarf galaxies: dominated by dark matter (mass-to-light ~200-400)")
    if "lz" in t:
        out.append("LZ detector limit with the Gaia-Enceladus debris: weaker below ~20 GeV (x1.24 at 9 GeV), unchanged above")
    if "gd1" in t:
        out.append("GD-1 stellar stream: a density gap at phi1 ~ -20 deg replicates (possibly a dark subhalo encounter)")
    return out


def _dig(d, path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _json(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def think(st: dict, minutes: float = 10, echo=print) -> dict | None:
    from . import local_llm
    if not local_llm.available() or local_llm.chat_active():
        return None
    t0 = time.time()
    papers = st.setdefault("papers", [])
    read = "\n".join(f"- {p['title']}" for p in papers[-8:]) or "- (none yet)"
    asked = sorted({p.get("query", "") for p in papers if p.get("query")})[-15:]
    read += ("\n\nSearches you already ran (ask for something DIFFERENT): " + "; ".join(asked)) if asked else ""
    msg = ("You are Euresis, an AI scientist whose one task is the mystery of dark matter (what it is). "
           "Everything you have measured so far, on real data, each verified on a held-out half:\n"
           f"{summary(st)}\n\nPapers you have already read:\n{read}\n\n"
           "Think like a physicist: which single explanation do these results favour, and what would prove it wrong?")
    keys = ('"thinking" (3-5 sentences: what the results together suggest about what dark matter is, and what is still '
            'ambiguous), "hypothesis" (one new sentence that predicts a number or range public data could refute; if you still favour an earlier explanation, give a prediction of it not made before), '
            '"needs" (list of 2-4 specific pieces of data or information you lack), "arxiv_queries" (2-3 short search '
            'phrases for papers), "dataset_queries" (1-3 phrases to find public datasets), "wikipedia" (one article '
            'title).')
    earlier = [str(t.get("hypothesis") or "") for t in st.get("thoughts", [])]
    j = brain.reason("You are a careful dark-matter physicist. Reply with JSON only.", msg, keys, earlier,
                     minutes=minutes * 0.55, log=echo)   # ≤1.5× if its draft is flawed: leaves time to read
    if not j:
        echo("  thinking: model reply was not JSON — skipped")
        return None
    found = []
    queries = j.get("arxiv_queries") or j.get("needs") or []    # the model sometimes leaves out the search phrases
    if isinstance(queries, str):
        queries = [queries]
    for q in [str(x)[:80] for x in queries][:3]:
        if time.time() - t0 > minutes * 60 + 60:         # searches are cheap; the slice keeps 12 min for all of this
            break
        try:
            seen = {x["id"] for x in papers} | {x["id"] for x in found}
            new = [p for p in search_papers(q, 10) if p["id"] not in seen][:4]   # skip papers it already read
            if not new:                                   # all read: take the newest papers on the topic instead
                time.sleep(3)
                new = [p for p in search_papers(q, 10, "submittedDate") if p["id"] not in seen][:4]
            found += [{**p, "query": q} for p in new]
        except Exception as e:
            echo(f"  paper search '{q}' failed (arXiv and OpenAlex): {type(e).__name__}")
        time.sleep(3)                                     # arXiv asks for ≥3 s between requests
    wiki = wikipedia(str(j.get("wikipedia") or "")) if j.get("wikipedia") else ""
    take = None
    if found and time.time() - t0 < minutes * 60 + 60:
        top = found[:4]
        msg2 = ("You asked for information about dark matter. Abstracts found:\n" + "\n\n".join(
            f"[{i + 1}] {p['title']} ({p['published']}): {p['summary'][:700]}" for i, p in enumerate(top))
            + (f"\n\nWikipedia ({j.get('wikipedia')}): {wiki[:600]}" if wiki else "")
            + "\n\nYour measurements:\n" + summary(st)
            + '\n\nReply with JSON only: {"takeaways": [one sentence per abstract: what it means for YOUR results], '
              '"next_test": "the single most useful test to run next with public data"}')
        r2 = local_llm.complete("You are a careful dark-matter physicist. Reply with JSON only.",
                                [{"role": "user", "content": msg2}], think=False, max_tokens=450, temperature=0.4, log=echo)
        take = _json(r2.get("text") or r2.get("raw"))
    papers += [{"id": p["id"], "title": p["title"], "query": p["query"]} for p in found]
    st["papers"] = papers[-200:]
    pend = st.setdefault("pending_queries", [])
    for q in [str(x)[:80] for x in (j.get("dataset_queries") or [])][:3]:
        if q and q not in pend and q not in st.get("feeds_done_queries", []):
            pend.append(q)
    entry = {"time": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M}", "thinking": j.get("thinking"),
             "hypothesis": j.get("hypothesis"), "needs": j.get("needs"), "arxiv": [(p["id"], p["title"]) for p in found],
             "wikipedia": j.get("wikipedia"), "takeaways": (take or {}).get("takeaways"),
             "next_test": (take or {}).get("next_test"), "dataset_queries": j.get("dataset_queries"),
             "model": local_llm.info()["name"], "corrected": j.get("draft_problems"),
             "still_wrong": j.get("remaining_problems")}
    st.setdefault("thoughts", []).append(entry)
    st["thoughts"] = st["thoughts"][-60:]
    _write(st)
    dm.log(f"THINKING: {str(j.get('hypothesis') or '')[:200]} — needs: "
           + "; ".join(str(x)[:80] for x in (j.get("needs") or [])[:3]) + f" — read {len(found)} new arXiv papers "
           f"({time.time() - t0:.0f} s)", echo)
    return entry


def _write(st: dict):
    L = ["# What Euresis is thinking about dark matter", "",
         "_Each slice Euresis' thinking (an open model on this machine plus Euresis' own draft → check → self-criticism "
         "layer, until Euresis-Brain, its own model, is strong enough) reads every verified result, says what it thinks and what it needs, and Euresis "
         "fetches it from the internet (arXiv, Wikipedia, dataset archives). Newest first. The model's words are its "
         "own reasoning, not verified results — verified results are in `space/dark_matter.md`._", ""]
    for e in reversed(st.get("thoughts", [])):
        L += [f"## {e['time']} UTC", "", f"**Thinking:** {e.get('thinking') or '—'}", "",
              f"**Hypothesis:** {e.get('hypothesis') or '—'}", "",
              *([f"**Problems it found in its own first draft:** {' '.join(e['corrected'])}", ""] if e.get("corrected") else []),
              *([f"**Not fixed:** {' '.join(e['still_wrong'])}", ""] if e.get("still_wrong") else []),
              "**What it needs:** " + ("; ".join(str(x) for x in (e.get("needs") or [])) or "—"), ""]
        if e.get("arxiv"):
            L.append("**Papers it read:** " + "; ".join(f"[{t}](https://arxiv.org/abs/{i})" for i, t in e["arxiv"]))
            L.append("")
        if e.get("takeaways"):
            L += ["**Its takeaways:**", ""] + [f"- {t}" for t in e["takeaways"]] + [""]
        if e.get("next_test"):
            L += [f"**Next test it wants:** {e['next_test']}", ""]
        if e.get("dataset_queries"):
            L += ["**Datasets it went looking for:** " + "; ".join(str(x) for x in e["dataset_queries"]), ""]
    dm.atomic_write(THINK, "\n".join(L) + "\n")
