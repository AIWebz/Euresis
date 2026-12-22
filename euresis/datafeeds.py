"""Data feeds: Euresis connects to published research datasets and searches them for laws.

Online, it queries open research-data repositories where datasets are attached to papers
and carry a DOI — Zenodo, Figshare, Dryad — downloads small tabular files (CSV), and
analyses every pair of numeric columns. Offline (or when a source is unreachable) it
falls back to datasets already on disk, so discovery never stops.

For each pair (x, y) it fits the law forms Euresis knows (linear, power law
y = a·x^b, exponential y = a·e^{bx}, logarithmic) on a random half of the rows, and
keeps a relation only if it is strong on that half (R² ≥ 0.9) AND holds on the
held-out half (R² ≥ 0.85, same form and sign). Trivial relations are removed:
duplicated or rescaled columns, unit conversions, identifiers and row indices.
Every finding goes through the verification gate (claim kind ``empirical``, which
re-runs the test on the held-out rows) and records the dataset's DOI and title, so a
person can trace it to the paper. These are empirical regularities — evidence, not
proof — and many will be known to the dataset's authors.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from . import quality
from .registry import ROOT, Registry, atomic_write

CACHE = ROOT / "data" / "feeds"
STATE = ROOT / "space" / "datafeeds_state.json"
LOG = ROOT / "space" / "datafeeds_log.md"
MAX_BYTES = 15_000_000
MAX_COLS = 60            # 60 columns = 1,770 pairs; very wide tables (e.g. matrices) took a whole stage
MAX_SECONDS_PER_DATASET = 120
UA = {"User-Agent": "Euresis-discovery/0.2 (research data analysis)"}
QUERIES = ["measurements", "experimental data", "physics", "chemistry", "ecology", "astronomy", "materials",
           "climate", "biology", "engineering", "economics", "geology", "oceanography", "hydrology", "soil"]


def log(msg, echo=print):
    echo(msg)
    with LOG.open("a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {msg}\n")


def _get(url: str, timeout=30, limit: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(limit + 1 if limit else -1)


def online() -> bool:
    """True if Zenodo or Figshare answers (either source is enough). Retries with back-off, so one slow reply
    or a single site's outage doesn't cost a whole stage."""
    for wait in (0, 5, 15, 30):
        time.sleep(wait)
        for url in ("https://zenodo.org/api/records?size=1", "https://api.figshare.com/v2/articles?page_size=1"):
            try:
                _get(url, timeout=20)
                return True
            except Exception:
                pass
    return False


# ------------------------------------------------------------------ sources
def search_zenodo(query: str, page: int = 1, size: int = 25) -> list[dict]:
    q = urllib.parse.quote(f"{query} AND resource_type.type:dataset AND filetype:csv")
    d = json.loads(_get(f"https://zenodo.org/api/records?q={q}&size={size}&page={page}&sort=bestmatch"))
    out = []
    for h in d.get("hits", {}).get("hits", []):
        md = h.get("metadata", {})
        for f in h.get("files", []):
            key = f.get("key", "")
            if key.lower().endswith(".csv") and 0 < f.get("size", 0) <= MAX_BYTES:
                out.append({"source": "Zenodo", "doi": h.get("doi") or md.get("doi", ""), "title": md.get("title", ""),
                            "file": key, "url": f.get("links", {}).get("self", ""), "size": f.get("size", 0),
                            "related": [r.get("identifier") for r in md.get("related_identifiers", [])][:3]})
    return out


def search_figshare(query: str, page: int = 1, size: int = 20) -> list[dict]:
    body = json.dumps({"search_for": query, "item_type": 3, "page": page, "page_size": size}).encode()
    req = urllib.request.Request("https://api.figshare.com/v2/articles/search", data=body,
                                 headers={**UA, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        arts = json.loads(r.read())
    out = []
    for a in arts:
        try:
            det = json.loads(_get(f"https://api.figshare.com/v2/articles/{a['id']}"))
        except Exception:
            continue
        for f in det.get("files", []):
            if f.get("name", "").lower().endswith(".csv") and 0 < f.get("size", 0) <= MAX_BYTES:
                out.append({"source": "Figshare", "doi": det.get("doi", ""), "title": det.get("title", ""),
                            "file": f["name"], "url": f.get("download_url", ""), "size": f["size"],
                            "related": [det.get("resource_doi")] if det.get("resource_doi") else []})
    return out


def local_datasets() -> list[dict]:
    """Datasets already on disk: always available offline."""
    out = []
    oec = ROOT / "data" / "external" / "oec.csv"
    if oec.exists():
        out.append({"source": "local", "doi": "", "title": "Open Exoplanet Catalogue", "file": "oec.csv",
                    "url": str(oec), "size": oec.stat().st_size, "related": []})
    for p in sorted(CACHE.glob("*.csv")):
        meta = p.with_suffix(".json")
        if meta.exists():
            out.append(json.loads(meta.read_text()))
    return out


def fetch(item: dict) -> Path | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((item["doi"] + item["file"]).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.csv"
    if item["source"] == "local":
        return Path(item["url"])
    if not path.exists():
        data = _get(item["url"], timeout=60, limit=MAX_BYTES)
        if len(data) > MAX_BYTES:
            return None
        path.write_bytes(data)
        path.with_suffix(".json").write_text(json.dumps({**item, "url": str(path), "source_url": item["url"],
                                                         "source": item["source"]}))
    return path


# ------------------------------------------------------------------ analysis
FORMS = ("linear", "power law", "exponential", "logarithmic")


def _fit(form, x, y):
    """Returns (params, transformed x, transformed y) for a linear fit in transformed space, or None."""
    with np.errstate(all="ignore"):
        if form == "linear":
            X, Y = x, y
        elif form == "power law":
            if (x <= 0).any() or (y <= 0).any():
                return None
            X, Y = np.log(x), np.log(y)
        elif form == "exponential":
            if (y <= 0).any():
                return None
            X, Y = x, np.log(y)
        else:
            if (x <= 0).any():
                return None
            X, Y = np.log(x), y
    if not (np.isfinite(X).all() and np.isfinite(Y).all()) or np.std(X) == 0 or np.std(Y) == 0:
        return None
    b, a = np.polyfit(X, Y, 1)
    return (a, b), X, Y


def r2(form, params, x, y):
    f = _fit(form, x, y)
    if f is None:
        return -np.inf
    (_, _), X, Y = f
    a, b = params
    pred = a + b * X
    ss = ((Y - Y.mean()) ** 2).sum()
    return float(1 - ((Y - pred) ** 2).sum() / ss) if ss > 0 else -np.inf


def load_table(path: Path):
    import pandas as pd
    raw = path.read_bytes()[:MAX_BYTES]
    for sep in (",", ";", "\t"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, low_memory=False)
        except Exception:
            continue
        if df.shape[1] >= 2:
            break
    else:
        return None
    def _num(v):
        try:
            float(str(v))
            return True
        except ValueError:
            return False
    if all(_num(c) for c in df.columns):           # no header row: the first data row was read as names
        df = pd.read_csv(io.BytesIO(raw), sep=sep, header=None, low_memory=False)
        df.columns = [f"column {i + 1} (unlabelled)" for i in range(df.shape[1])]
    num = df.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in num.columns if num[c].notna().mean() > 0.9 and num[c].nunique() > 10]
    num = num[keep]
    # drop identifiers / row indices: strictly increasing integer columns
    num = num[[c for c in num.columns if not (np.all(np.diff(num[c].dropna().values) > 0) and
                                              np.allclose(num[c].dropna() % 1, 0))]]
    return num.dropna().iloc[:20000, :15]


def split(n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return idx[: n // 2], idx[n // 2:]


_SEEN_PAIRS: set = set()
_PHRASE = {"linear": "is linear", "power law": "follows a power law", "exponential": "grows exponentially",
           "logarithmic": "grows logarithmically"}


GEOMETRIC_WORDS = ("area", "volume", "radius", "diameter", "length", "width", "height", "size", "perimeter",
                   "µm", "μm", "mm", "cm", "m^2", "m^3", "m2", "m3", "km")


# families of quantities whose mutual relations are textbook science (usually computed from one another)
KNOWN_FAMILIES = {
    "seawater carbonate chemistry (CO2SYS-type calculations)": ("ph", "co2", "hco3", "co3", "dic", "alkalinity",
                                                                "talk", "omega", "pco2", "fco2"),
    "thermodynamic temperature conversions": ("temp_c", "temp_k", "temp_f", "celsius", "kelvin", "fahrenheit"),
    "standard atmosphere / hydrostatics (temperature, pressure and altitude, T ∝ P^(R·Γ/g))":
        ("alt", "altitude", "height", "p_hpa", "hpa", "pressure", "t_obs", "t_mod", "temperature", "temp"),
    "telescope photometry pipeline quantities (flux, background, centroids — instrument systematics)":
        ("sap_", "pdcsap", "flux", "bkg", "centr", "mom_", "pos_corr", "quality", "cadence"),
    "coordinate transformations (geographic / geomagnetic / apex latitudes and longitudes)":
        ("glat", "glon", "mlat", "mlon", "apex", "qd", "latitude", "longitude", "geod", "gse", "gsm"),
    "astrometric uncertainties (Gaia-type errors all scale with source brightness)":
        ("ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error", "_err", "error"),
    "sky coordinates and observing geometry (RA/Dec, airmass = sec z, altitude, zenith distance, MJD)":
        ("ra[", "dec[", "ra_deg", "dec_deg", "airmass", "altitude", "zd", "zenith", "mjd", "elevation"),
    "stellar structure relations (radius, log g, mass, luminosity, Teff)":
        ("radius_rsun", "log_g", "logg", "mass_msun", "teff", "luminosity", "lum"),
    "equation of state of a simulated fluid (pressure, density, temperature, chemical potential, kinetic energy)":
        ("rho", "density", "pressure", "mu", "ke", "st", "temperature", "chem"),
}


_QUALIFIERS = {"pred", "predicted", "prediction", "exp", "expt", "experimental", "experiment", "calc", "calculated",
               "computed", "measured", "meas", "obs", "observed", "true", "est", "estimated", "model", "modelled",
               "modeled", "fit", "fitted", "ok", "sim", "simulated", "ref", "reference", "actual", "target", "output",
               "input", "raw", "corrected", "corr", "adj", "adjusted", "mean", "avg", "average", "median", "std", "sd",
               "min", "max", "total", "new", "old", "prime", "tank", "lab", "field", "the", "of", "and", "in", "at"}


def core(name) -> frozenset:
    """The quantity a column measures, without qualifiers such as predicted / measured / instrument numbers."""
    toks = re.findall(r"[a-zA-Z]+", str(name).lower())
    return frozenset(t for t in toks if t not in _QUALIFIERS and len(t) >= 2)


def same_quantity(cx, cy) -> bool:
    a, b = core(cx), core(cy)
    return bool(a) and bool(b) and (a == b or (a & b and min(len(a), len(b)) == len(a & b)))


def known_family(cx, cy) -> str | None:
    a, b = str(cx).lower(), str(cy).lower()
    for fam, words in KNOWN_FAMILIES.items():
        if any(w in a for w in words) and any(w in b for w in words):
            return fam
    return None


def geometric(cx, cy, exponent) -> bool:
    """A power law between two size-like quantities with a simple exponent (2/3, 1/2, 3, …) is geometry."""
    names = (str(cx) + " " + str(cy)).lower()
    if sum(w in names for w in GEOMETRIC_WORDS) < 2 and not all(any(w in str(c).lower() for w in GEOMETRIC_WORDS)
                                                                 for c in (cx, cy)):
        return False
    return any(abs(exponent - p / q) < 0.03 for q in (1, 2, 3) for p in range(1, 10))


SIMULATED = re.compile(r"\b(model|models|modelling|modeling|simulation|simulations|simulated|synthetic|example|code and data|"
                       r"grid|ionization models|emulator|forecast|reanalysis)\b", re.I)


def analyse(path: Path, item: dict, reg: Registry, echo=print) -> list[dict]:
    from . import gate
    T = load_table(path)
    if T is None or T.shape[0] < 60 or T.shape[1] < 2:
        return []
    seed = int(hashlib.sha1(str(path).encode()).hexdigest()[:8], 16)
    A, B = split(len(T), seed)
    cols = list(T.columns)
    if len(cols) > MAX_COLS:
        echo(f"    wide table: {len(cols)} numeric columns, analysing the first {MAX_COLS}")
        cols = cols[:MAX_COLS]
    found = []
    t_start = time.time()
    for i, cx in enumerate(cols):
        if time.time() - t_start > MAX_SECONDS_PER_DATASET:
            echo(f"    time limit for this dataset reached after {i} of {len(cols)} columns")
            break
        for cy in cols[i + 1:]:
            x, y = T[cx].values.astype(float), T[cy].values.astype(float)
            # trivial: the same quantity twice (duplicate, rescaled or shifted column)
            if abs(np.corrcoef(x, y)[0, 1]) > 0.995:
                continue                      # the same quantity measured twice (e.g. left/right, duplicate sensors)
            a_, b_ = str(cx).strip().lower(), str(cy).strip().lower()
            ident = {"id", "index", "idx", "no", "no.", "number", "#", "rank", "row", "sample", "sample_id", "obs",
                     "object_id", "objid", "key", "label"}
            if a_ in ident or b_ in ident or a_.endswith("_id") or b_.endswith("_id"):
                continue                      # identifiers / ranks are labels, not quantities
            if a_ != b_ and (a_.startswith(b_) or b_.startswith(a_) or a_.endswith(b_) or b_.endswith(a_)) and \
                    min(len(a_), len(b_)) >= 2:
                continue                      # derived column: x vs x_mean, x_max, log_x, …
            generic = re.compile(r"^(column|col|unnamed|var|field|v|x|y|c)\W*\d|unlabelled")
            if generic.search(a_) or generic.search(b_):
                continue                      # generic column names: cannot be interpreted, so not reportable
            if re.search(r"includ|total|sum|overall|all\b", a_ + " " + b_) and core(cx) & core(cy) == frozenset() and \
                    re.search(r"includ", a_ + b_):
                continue                      # one column explicitly includes the other (part vs whole)
            timecol = re.compile(r"^(day|date|doy|time|year|month|hour|week|t|timestamp|julian)\b|(^|_)(day|doy|date|year)$")
            coord = re.compile(r"^(x|y|z|lat|lon|long|latitude|longitude|easting|northing|basin|half_basin|site|plot)$")
            if timecol.search(a_) or timecol.search(b_) or coord.search(a_) or coord.search(b_):
                continue                      # trends over time and map coordinates/codes are not laws by themselves
            if re.search(r"cum|gdd|degree.?day", a_ + " " + b_):
                continue                      # cumulative quantities grow with whatever they accumulate over
            if {"length", "slope"} <= set(re.findall(r"[a-z]+", a_ + " " + b_)):
                continue                      # topographic LS factors are computed from slope length and steepness
            ci = re.compile(r"(^ci|_ci|conf|lower|upper|lwr|upr|\blb\b|\bub\b|ci[lu]b|[lu]cl|[lu]ci)")
            if ci.search(a_) or ci.search(b_):
                continue                      # confidence-interval bounds are computed from the estimate
            if a_.startswith("estimated") or b_.startswith("estimated"):
                continue                      # estimates are computed from the other columns
            if same_quantity(cx, cy):
                continue                      # predicted vs measured, or one quantity from several instruments
            if re.sub(r"\d+", "", a_) == re.sub(r"\d+", "", b_):
                continue                      # the same quantity from different instruments/sensors (mms1 vs mms2)
            names = {a_, b_}
            if names & {"se", "sem", "standard error", "std_err", "stderr"} and names & {"n", "sample size", "n_total", "size"}:
                continue                      # SE = σ/√n: a statistical identity, not a law
            if quality.trivial_pair(cx, cy):
                continue                      # true by construction: statistic vs p-value, residual vs source, …
            order = np.arange(len(x))
            if all(abs(np.corrcoef(np.argsort(np.argsort(v)), order)[0, 1]) > 0.98 for v in (x, y)):
                continue                      # both columns just increase down the table (timestamps, counters)
            key = f"{item.get('doi')}|{cx}|{cy}"
            if key in _SEEN_PAIRS:
                continue                      # same relation already found in another file of this dataset
            _SEEN_PAIRS.add(key)
            best = None
            for form in FORMS:
                f = _fit(form, x[A], y[A])
                if f is None:
                    continue
                params = f[0]
                s = r2(form, params, x[A], y[A])
                if best is None or s > best[2]:
                    best = (form, params, s)
            if best is None or best[2] < 0.9 or best[2] > 0.99999:
                continue                      # weak, or an exact (definitional) relation
            form, params, sA = best
            if form == "power law" and geometric(cx, cy, params[1]):
                continue                      # area ∝ volume^(2/3), radius ∝ area^(1/2), …: geometry, not a law
            payload = {"dataset": str(path.name), "x": str(cx), "y": str(cy), "form": form, "seed": seed,
                       "params": [float(params[0]), float(params[1])], "doi": item.get("doi", "")}
            stmt = (f"In '{item.get('title', '')[:90]}' ({item.get('source')}{', doi ' + item['doi'] if item.get('doi') else ''}): "
                    f"'{cy}' {_PHRASE[form]} in '{cx}' (R² = {sA:.3f} on the discovery half)")
            cid = reg.add("empirical", stmt, payload, source="datafeeds.py")
            if gate.check(reg, cid, log=lambda *a: None) != "verified-numeric":
                continue
            ev = reg.get(cid)["evidence"]
            if SIMULATED.search(item.get("title", "")):
                reg.set_novelty(cid, "MODEL OUTPUT: the dataset is simulated/model output, so its relations reflect the "
                                     "model's own equations, not new observations of nature")
                continue
            fam = known_family(cx, cy)
            if fam:
                reg.set_novelty(cid, f"KNOWN: {fam} — not a discovery")
                echo(f"    known relation ({fam}): {stmt}")
                continue
            unl = "unlabelled" in cx + cy
            reg.set_novelty(cid, "empirical regularity in a published dataset; probably known to its authors — "
                                 "check the linked paper; units unknown, so not a law until interpreted"
                            + ("; the file has no column names — the dataset's documentation is needed to say what "
                               "the columns are" if unl else ""))
            rec = {"claim": cid, "statement": stmt, "held_out_r2": ev.get("held_out_r2")}
            found.append(rec)
            log(f"FINDING (confirmed on held-out rows): {stmt}; held-out R² = {ev.get('held_out_r2'):.3f} [{cid}]", echo)
    return found


def verify_claim(p: dict) -> tuple[str, dict]:
    """Re-run the fit on the held-out half of the rows."""
    path = CACHE / p["dataset"] if (CACHE / p["dataset"]).exists() else ROOT / "data" / "external" / p["dataset"]
    if not path.exists():
        return "unverified", {"reason": "dataset not available on this machine"}
    T = load_table(path)
    A, B = split(len(T), p["seed"])
    x, y = T[p["x"]].values.astype(float), T[p["y"]].values.astype(float)
    sB = r2(p["form"], p["params"], x[B], y[B])
    ok = sB >= 0.85
    return ("verified-numeric" if ok else "refuted"), {
        "held_out_r2": round(sB, 4), "held_out_rows": int(len(B)), "doi": p.get("doi", ""),
        "note": "empirical confirmation on held-out rows — evidence, not proof"}


# ------------------------------------------------------------------ loop
def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"seen": [], "findings": [], "query_pos": 0,
                                                                "page": 1}


def run(minutes: float = 30, echo=print, reg: Registry | None = None) -> dict:
    reg = reg or Registry()
    st = load_state()
    _SEEN_PAIRS.update(st.get("pairs", []))
    t0 = time.time()
    net = online()
    log(f"data feeds: {'online' if net else 'OFFLINE — using datasets on disk'}", echo)
    def next_batch() -> list[dict]:
        queue, tries = [], 0
        while net and not queue and time.time() - t0 < minutes * 60 and tries < 10 * len(QUERIES):
            q = QUERIES[st["query_pos"] % len(QUERIES)]
            for src in (search_zenodo, search_figshare):
                try:
                    queue += [it for it in src(q, page=st["page"]) if (it["doi"] + it["file"]) not in st["seen"]]
                except Exception as e:
                    echo(f"  {src.__name__}: unavailable ({type(e).__name__})")
            st["query_pos"] += 1
            tries += 1
            if st["query_pos"] % len(QUERIES) == 0:
                st["page"] += 1
        return queue

    # keep fetching new batches until the time is used (it used to stop after the first batch)
    offline_pass_done = False
    while time.time() - t0 < minutes * 60:
        queue = next_batch()
        if not queue:
            if offline_pass_done:
                break
            queue = [it for it in local_datasets() if ("local:" + it["file"]) not in st["seen"]]
            offline_pass_done = True
            if not queue:
                break
        for item in queue:
            if time.time() - t0 > minutes * 60:
                break
            key = (item["doi"] + item["file"]) if item["source"] != "local" else "local:" + item["file"]
            if key in st["seen"]:
                continue
            st["seen"].append(key)
            try:
                path = fetch(item)
                if path is None:
                    continue
                echo(f"  dataset: {item['title'][:70]} [{item['source']}] — {item['file'][:40]}")
                st["findings"] += analyse(path, item, reg, echo)
            except Exception as e:
                echo(f"  skipped {item['file'][:40]}: {type(e).__name__}: {str(e)[:80]}")
            st["pairs"] = sorted(_SEEN_PAIRS)
            atomic_write(STATE, json.dumps(st) + "\n")
    st["pairs"] = sorted(_SEEN_PAIRS)
    atomic_write(STATE, json.dumps(st) + "\n")
    log(f"data feeds: {len(st['seen'])} datasets analysed so far, {len(st['findings'])} confirmed findings", echo)
    return st
