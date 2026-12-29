"""Dark matter: Euresis' standing mystery, worked on real data until stopped.

The question: stars and gas in the outer parts of galaxies move faster than the visible mass allows. What is the
unseen mass, how is it distributed, and what does the Milky Way's big collision (the Gaia-Sausage-Enceladus merger,
a dwarf galaxy that crashed into the Milky Way roughly 8-11 billion years ago) tell us about it?

Data fed in (downloaded once, then kept on disk):

* **SPARC** (Lelli, McGaugh & Schombert 2016): rotation curves and 3.6 µm mass models of 175 galaxies,
  https://astroweb.case.edu/SPARC/
* **Gaia DR3** (ESA): positions, parallaxes, proper motions and radial velocities of fast-moving stars near the
  Sun, which include the debris of the collision, https://gea.esac.esa.int/archive/
* **Open research datasets** about dark matter, rotation curves, stellar streams and lensing (Zenodo/Figshare),
  analysed by the data-feeds engine.

What it does, every slice, resuming where it stopped:

1. **The mystery itself**: how much mass is missing in each galaxy (observed vs. baryonic rotation).
2. **Halo models tested by prediction**: each galaxy's inner 70% of radii is fitted, the outer 30% is predicted.
   Cold-dark-matter cusps (NFW), cored halos (Burkert, pseudo-isothermal) and modified gravity (the radial
   acceleration relation / MOND, one global constant, no per-galaxy freedom) compete on the predictions.
3. **Halo surface density**: is rho0*r0 the same in every galaxy (a hint about what dark matter is)?
4. **The collision**: Gaia stars are moved to the Galactic frame; a two-component velocity mixture separates the
   radial debris of the merger from the rest of the halo; then the debris' velocity distribution is used to ask
   how the merger changes what dark-matter detectors on Earth should see (the "SHM++" question).
5. **Open search (runs until stopped)**: the local language model and a systematic grid propose new halo density
   shapes; a shape is reported only if it predicts held-out outer rotation curves better than every standard model
   on one half of the galaxies AND again on the other half.

Every result goes through the gate (kind "dark-matter", verified on the held-out half) and is labelled honestly:
recovering a known result is reported as KNOWN; a better-fitting curve is not an explanation of what dark matter is.

    python -m euresis dark-matter --minutes 30
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from .registry import ROOT, Registry, atomic_write

DATA = ROOT / "data" / "external" / "darkmatter"
STATE = ROOT / "space" / "dark_matter_state.json"
LOG = ROOT / "space" / "dark_matter_log.md"
REPORT = ROOT / "space" / "dark_matter.md"
SPARC_URL = "https://astroweb.case.edu/SPARC/"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"

G = 4.30091e-6                 # kpc (km/s)^2 / Msun
KMS2_PER_KPC = 1e6 / 3.0857e19  # (km/s)^2/kpc -> m/s^2
UPS_DISK, UPS_BUL = 0.5, 0.7     # 3.6 µm stellar mass-to-light ratios (Lelli+2016, McGaugh+2016)
FIT_FRAC = 0.7
MIN_GAIN = 0.05                  # a new shape must beat the best standard model by >= 5% (median outer chi2/N)

# ------------------------------------------------------------------ log
def log(msg: str, echo=print):
    line = f"- {datetime.now(timezone.utc):%Y-%m-%d %H:%M} {msg}"
    with open(LOG, "a") as f:
        if f.tell() == 0:
            f.write("# Dark matter — Euresis' standing mystery\n\n")
        f.write(line + "\n")
    echo(msg)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"tried": {}, "done": {}, "feeds_seen": [],
                                                                "feeds_query": 0}


def save_state(st: dict):
    atomic_write(STATE, json.dumps(st, indent=1) + "\n")


def _get(url: str, path: Path, timeout=120, data: bytes | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "euresis-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        path.write_bytes(r.read())


# ------------------------------------------------------------------ SPARC data
def sparc() -> list[dict]:
    """175 galaxies: rotation curve points and the galaxy table (quality cuts applied later)."""
    for f in ("SPARC_Lelli2016c.mrt", "Rotmod_LTG.zip"):
        if not (DATA / f).exists():
            _get(SPARC_URL + f, DATA / f)
    rot = DATA / "rotmod"
    if not rot.exists():
        with zipfile.ZipFile(DATA / "Rotmod_LTG.zip") as z:
            z.extractall(rot)
    table = {}
    for line in (DATA / "SPARC_Lelli2016c.mrt").read_text().splitlines():
        t = line.split()                     # Galaxy T D e_D f_D Inc e_Inc L e_L Reff SBeff Rdisk SBdisk MHI RHI Vflat e_Vflat Q
        if len(t) < 18 or not re.fullmatch(r"\d+", t[1]) or not re.fullmatch(r"\d+", t[17]):
            continue
        try:
            table[t[0]] = {"T": int(t[1]), "D": float(t[2]), "inc": float(t[5]), "L": float(t[7]),
                           "Rdisk": float(t[11]), "MHI": float(t[13]), "Vflat": float(t[15]), "Q": int(t[17])}
        except ValueError:
            continue
    gals = []
    for p in sorted(rot.glob("*_rotmod.dat")):
        name = p.name.replace("_rotmod.dat", "")
        a = np.loadtxt(p, comments="#", ndmin=2)
        if a.shape[0] == 0 or name not in table:
            continue
        r, v, e, vg, vd, vb = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
        vbar2 = vg * np.abs(vg) + UPS_DISK * vd * np.abs(vd) + UPS_BUL * vb * np.abs(vb)
        o = np.argsort(r)
        gals.append({"name": name, **table[name], "r": r[o], "v": v[o], "e": np.maximum(e[o], 1.0),
                     "vbar2": vbar2[o], "vg2": (vg * np.abs(vg))[o], "vd2": (vd * np.abs(vd))[o],
                     "vb2": (vb * np.abs(vb))[o]})
    return gals


def usable(g) -> bool:
    return g["Q"] < 3 and g["inc"] >= 30 and len(g["r"]) >= 8


def half(name: str) -> str:
    return "A" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 == 0 else "B"


def split_idx(n: int):
    k = int(math.ceil(FIT_FRAC * n))
    return np.arange(k), np.arange(k, n)


# ------------------------------------------------------------------ halo shapes
X = np.logspace(-5, 5, 2500)
LX = np.log(X)

STANDARD = {"NFW (cold dark matter cusp)": "1/(x*(1+x)**2)",
            "Burkert (cored)": "1/((1+x)*(1+x**2))",
            "pseudo-isothermal (cored)": "1/(1+x**2)"}


def _safe_expr(s: str) -> str | None:
    s = s.replace("^", "**").strip()
    if not s or len(s) > 160:
        return None
    if not re.fullmatch(r"[0-9x+\-*/().\s]*", re.sub(r"sqrt|exp|log", "", s)):
        return None
    return s


def shape_mass(expr: str):
    """Dimensionless enclosed mass m(x) = ∫0^x rho(s) s^2 ds for rho(x) given as a SymPy-style expression."""
    import sympy as sp
    s = _safe_expr(expr)
    if s is None:
        return None
    xs = sp.Symbol("x", positive=True)
    try:
        f = sp.lambdify(xs, sp.sympify(s, locals={"x": xs}), "numpy")
        with np.errstate(all="ignore"):
            rho = np.asarray(f(X), dtype=float) * np.ones_like(X)
    except Exception:
        return None
    if not np.all(np.isfinite(rho)) or np.any(rho < 0) or rho[0] <= 0:
        return None
    rho = np.maximum(rho, 1e-300)                       # steep outer cut-offs underflow far out; that is not invalid
    lr = np.log(rho)
    slope0 = -(lr[1] - lr[0]) / (LX[1] - LX[0])
    if slope0 >= 2.9:                                   # infinite mass at the centre
        return None
    if np.mean(np.diff(lr) > 1e-9) > 0.02:              # a halo density should fall with radius
        return None
    integrand = rho * X ** 3                            # ∫ rho s^3 dln s
    m = np.concatenate([[rho[0] * X[0] ** 3 / (3 - slope0)],
                        np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(LX))])
    m[1:] += m[0]
    if not np.all(np.isfinite(m)) or np.any(m <= 0):
        return None
    return np.log(m)


def v_halo2(r, lrho, lrs, lm):
    rs = 10.0 ** lrs
    m = np.exp(np.interp(np.log(r / rs), LX, lm))
    return G * 4 * math.pi * 10.0 ** lrho * rs ** 3 * m / r


_GRID = [(a, b) for a in np.linspace(4.5, 10.5, 13) for b in np.linspace(-0.7, 2.3, 13)]


def fit_halo(g, lm, idx):
    r, v, e, vb2 = g["r"][idx], g["v"][idx], g["e"][idx], g["vbar2"][idx]

    def res(p):
        return (np.sqrt(np.maximum(vb2 + v_halo2(r, p[0], p[1], lm), 0.0)) - v) / e
    best = min(_GRID, key=lambda p: float(np.sum(res(p) ** 2)))
    try:
        sol = least_squares(res, best, bounds=([3.0, -1.0], [11.5, 2.7]), max_nfev=200)
        return sol.x
    except Exception:
        return np.array(best)


def outer_chi2(g, lm, p, idx):
    r, v, e, vb2 = g["r"][idx], g["v"][idx], g["e"][idx], g["vbar2"][idx]
    pred = np.sqrt(np.maximum(vb2 + v_halo2(r, p[0], p[1], lm), 0.0))
    return float(np.mean(((pred - v) / e) ** 2))


def score_shape(gals, lm, which: str, deadline: float | None = None):
    """Per-galaxy outer (held-out radii) chi2/N for one halo shape, on half A or B."""
    out = {}
    for g in gals:
        if half(g["name"]) != which:
            continue
        if deadline and time.time() > deadline:
            return None
        fi, oi = split_idx(len(g["r"]))
        out[g["name"]] = outer_chi2(g, lm, fit_halo(g, lm, fi), oi)
    return out


# ------------------------------------------------------------------ RAR / MOND (one global constant)
def rar_pred(g, a0, idx):
    r = g["r"][idx]
    gbar = np.maximum(g["vbar2"][idx], 1e-6) / r * KMS2_PER_KPC
    gobs = gbar / (1 - np.exp(-np.sqrt(gbar / a0)))
    return np.sqrt(gobs / KMS2_PER_KPC * r)


def fit_a0(gals, which="A"):
    def tot(la):
        s = 0.0
        for g in gals:
            if half(g["name"]) == which:
                fi, _ = split_idx(len(g["r"]))
                s += float(np.sum(((rar_pred(g, 10 ** la, fi) - g["v"][fi]) / g["e"][fi]) ** 2))
        return s
    return 10 ** minimize_scalar(tot, bounds=(-11, -9), method="bounded").x


def score_rar(gals, a0, which):
    out = {}
    for g in gals:
        if half(g["name"]) == which:
            _, oi = split_idx(len(g["r"]))
            out[g["name"]] = float(np.mean(((rar_pred(g, a0, oi) - g["v"][oi]) / g["e"][oi]) ** 2))
    return out


def summarise(scores: dict[str, dict]) -> dict:
    names = sorted(set.intersection(*[set(s) for s in scores.values()]))
    med = {m: float(np.median([s[n] for n in names])) for m, s in scores.items()}
    wins = {m: 0 for m in scores}
    for n in names:
        wins[min(scores, key=lambda m: scores[m][n])] += 1
    return {"galaxies": len(names), "median_outer_chi2": med, "wins": wins}


# ------------------------------------------------------------------ gate hook
def verify_claim(p: dict) -> tuple[str, dict]:
    """Re-run the test on the replication half of the galaxies (or stars) — never the half it was found on."""
    t = p.get("test")
    if str(t).startswith("cand-"):
        from .dm_tests import verify
        return verify(p)
    if t == "missing-mass":
        gals = [g for g in sparc() if usable(g) and half(g["name"]) == "B"]
        f = float(np.mean([_discrepant(g) for g in gals]))
        return ("verified-numeric" if f >= 0.5 else "refuted"), {"replication_fraction": round(f, 3),
                                                                 "galaxies": len(gals)}
    if t == "model-comparison":
        rep = _compare(sparc(), "B")
        ok = rep["best"] == p["best"]
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "new-shape":
        gals = [g for g in sparc() if usable(g)]
        lm = shape_mass(p["expr"])
        base = {k: score_shape(gals, shape_mass(v), "B") for k, v in STANDARD.items()}
        base["RAR / MOND"] = score_rar(gals, p["a0"], "B")
        mine = score_shape(gals, lm, "B")
        ok, ev = _beats(mine, base)
        # every half-A pass gets one try on half B; correct the significance for how many tries were made
        n_b = max(1, int(p.get("replication_tries", 1)))
        ev["replication_tries"] = n_b
        ev["p_threshold"] = round(0.05 / n_b, 5)
        if ok and ev.get("wilcoxon_p", 1.0) >= 0.05 / n_b:
            ok = False
            ev["reason"] = (f"Wilcoxon p = {ev.get('wilcoxon_p')} is not below 0.05/{n_b} after correcting for "
                            f"{n_b} replication tries")
        return ("verified-numeric" if ok else "refuted"), ev
    if t == "surface-density":
        rep = _surface_density(sparc(), "B")
        ok = rep is not None and abs(rep["median_log_sigma"] - p["median_log_sigma"]) < 0.3
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "merger":
        rep = merger_analysis(half_id=1)
        ok = rep is not None and abs(rep["beta"] - p["beta"]) < 0.1 and abs(rep["fraction"] - p["fraction"]) < 0.15
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    return "unverified", {"reason": f"unknown test {t}"}


def _beats(mine: dict | None, base: dict) -> tuple[bool, dict]:
    if not mine:
        return False, {"reason": "shape could not be scored"}
    names = sorted(set(mine).intersection(*[set(b) for b in base.values()]))
    med_m = float(np.median([mine[n] for n in names]))
    meds = {k: float(np.median([b[n] for n in names])) for k, b in base.items()}
    best_k = min(meds, key=meds.get)
    head = float(np.mean([mine[n] < base[best_k][n] for n in names]))
    # galaxy-by-galaxy significance: a better median alone can come from a few galaxies (seen in practice)
    from scipy.stats import wilcoxon
    dl = np.array([math.log(max(mine[n], 1e-9)) - math.log(max(base[best_k][n], 1e-9)) for n in names])
    try:
        p = float(wilcoxon(dl, alternative="less").pvalue)
    except ValueError:
        p = 1.0
    ok = med_m <= (1 - MIN_GAIN) * meds[best_k] and head > 0.5 and p < 0.05
    return ok, {"median_outer_chi2": round(med_m, 3), "best_standard": best_k,
                "best_standard_median": round(meds[best_k], 3), "head_to_head_win_rate": round(head, 3),
                "wilcoxon_p": round(p, 4), "galaxies": len(names)}


# ------------------------------------------------------------------ 1. the mystery
def _discrepant(g) -> bool:
    """Outer observed velocity exceeds the visible-mass prediction by more than 3 sigma."""
    _, oi = split_idx(len(g["r"]))
    vb = np.sqrt(np.maximum(g["vbar2"][oi], 0))
    return bool(np.mean((g["v"][oi] - vb) / g["e"][oi]) > 3)


def _compare(gals, which, a0=None):
    gals = [g for g in gals if usable(g)]
    a0 = a0 or fit_a0(gals, "A")
    scores = {k: score_shape(gals, shape_mass(v), which) for k, v in STANDARD.items()}
    scores["RAR / MOND"] = score_rar(gals, a0, which)
    s = summarise(scores)
    s["best"] = min(s["median_outer_chi2"], key=s["median_outer_chi2"].get)
    s["a0"] = a0
    return s


def _surface_density(gals, which):
    """Burkert rho0*r0 in Msun/pc^2 for galaxies whose core radius lies inside the data."""
    lm = shape_mass(STANDARD["Burkert (cored)"])
    vals, lum = [], []
    for g in gals:
        if not usable(g) or half(g["name"]) != which:
            continue
        p = fit_halo(g, lm, np.arange(len(g["r"])))
        r0 = 10 ** p[1]
        if not (g["r"][0] < r0 < g["r"][-1]):
            continue
        vals.append(p[0] + p[1] - 6.0)            # log10(rho0 [Msun/kpc^3] * r0 [kpc]) -> Msun/pc^2
        lum.append(math.log10(max(g["L"], 1e-4)))
    if len(vals) < 10:
        return None
    vals, lum = np.array(vals), np.array(lum)
    slope = float(np.polyfit(lum, vals, 1)[0])
    rng = np.random.default_rng(0)
    boots = [np.polyfit(lum[i], vals[i], 1)[0] for i in (rng.integers(0, len(vals), len(vals)) for _ in range(500))]
    return {"galaxies": int(len(vals)), "median_log_sigma": float(np.median(vals)), "scatter_dex": float(np.std(vals)),
            "slope_vs_logL": slope, "slope_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def baseline(reg: Registry, st: dict, echo=print):
    from . import gate
    gals = sparc()
    use = [g for g in gals if usable(g)]
    log(f"SPARC loaded: {len(gals)} galaxies, {len(use)} pass the quality cuts (Q<3, inclination ≥30°, ≥8 points); "
        f"{sum(len(g['r']) for g in use)} rotation-curve points", echo)
    fA = float(np.mean([_discrepant(g) for g in use if half(g['name']) == 'A']))
    cid = reg.add("dark-matter", f"In SPARC, {fA:.0%} of galaxies (discovery half) rotate faster at their outer radii than "
                  "their visible stars and gas allow (by more than 3σ): the missing-mass problem",
                  {"test": "missing-mass", "fraction_A": fA}, source="dark_matter.py")
    s = gate.check(reg, cid, log=lambda *a: None)
    reg.set_novelty(cid, "KNOWN: the galaxy rotation-curve problem (Rubin, Ford & Thonnard 1980; Bosma 1981; SPARC "
                         "2016) — recovered here as validation, not a discovery")
    log(f"FINDING ({s}): missing mass in {fA:.0%} of discovery-half galaxies; replication "
        f"{reg.get(cid)['evidence'].get('replication_fraction', 0):.0%} [{cid}] — KNOWN (validation)", echo)

    t0 = time.time()
    A = _compare(gals, "A")
    a0 = A["a0"]
    cid = reg.add("dark-matter", f"Predicting the outer 30% of SPARC rotation curves from the inner 70%: best model is "
                  f"{A['best']} (median outer χ²/N {A['median_outer_chi2'][A['best']]:.2f}); "
                  + ", ".join(f"{k} {v:.2f}" for k, v in A["median_outer_chi2"].items())
                  + f"; global a0 = {a0:.3g} m/s²", {"test": "model-comparison", "best": A["best"], "a0": a0,
                                                     "discovery": A}, source="dark_matter.py")
    s = gate.check(reg, cid, log=lambda *a: None)
    rep = reg.get(cid)["evidence"].get("replication", {})
    known = ("KNOWN: cored halos fit galaxy rotation curves better than cold-dark-matter cusps (the cusp-core problem; "
             "de Blok 2010; Li et al. 2020 on SPARC), and the radial acceleration relation with "
             "a0 ≈ 1.2e-10 m/s² (McGaugh, Lelli & Schombert 2016) — recovered as validation")
    reg.set_novelty(cid, known)
    log(f"FINDING ({s}): halo models by prediction of held-out outer radii — discovery half best = {A['best']}, "
        f"replication half best = {rep.get('best')}; medians A " + ", ".join(f"{k} {v:.2f}" for k, v in
        A["median_outer_chi2"].items()) + f"; wins A {A['wins']}; global a0 = {a0:.3g} m/s² "
        f"({time.time() - t0:.0f} s) [{cid}] — {known}", echo)
    st["done"]["baseline"] = {"a0": a0, "A": A, "B": rep}

    sd = _surface_density(gals, "A")
    if sd:
        cid = reg.add("dark-matter", f"Burkert halo surface density in SPARC: log10(ρ0·r0) = {sd['median_log_sigma']:.2f} "
                      f"(Msun/pc²), scatter {sd['scatter_dex']:.2f} dex over {sd['galaxies']} galaxies; slope against "
                      f"log luminosity {sd['slope_vs_logL']:.3f} (95% CI {sd['slope_95ci'][0]:.3f}…{sd['slope_95ci'][1]:.3f})",
                      {"test": "surface-density", **sd}, source="dark_matter.py")
        s = gate.check(reg, cid, log=lambda *a: None)
        const = sd["slope_95ci"][0] <= 0 <= sd["slope_95ci"][1]
        reg.set_novelty(cid, "KNOWN QUESTION: Donato et al. 2009 report a universal ρ0·r0 ≈ 10^2.15 Msun/pc²; later "
                             "work finds a weak rise with luminosity — here the data "
                             + ("are consistent with a constant" if const else "favour a trend with luminosity")
                             + " (fixed mass-to-light ratios; a hint about dark-matter physics, not an explanation)")
        log(f"FINDING ({s}): halo surface density log10(ρ0·r0) = {sd['median_log_sigma']:.2f} ± {sd['scatter_dex']:.2f} dex "
            f"(Msun/pc²), slope vs log L = {sd['slope_vs_logL']:.3f} [{sd['slope_95ci'][0]:.3f}, {sd['slope_95ci'][1]:.3f}] "
            f"→ {'consistent with constant' if const else 'trend with luminosity'} [{cid}] — compare Donato+2009 (2.15)", echo)
        st["done"]["surface_density"] = sd
    save_state(st)


# ------------------------------------------------------------------ 4. the collision (Gaia)
def gaia_stars(chunks: int = 6) -> Path:
    """A random all-sky sample of fast-moving stars with radial velocities (Gaia DR3).
    Anonymous archive queries return at most 50,000 rows, so the sample is fetched in slices of Gaia's
    random_index (each slice is itself a random all-sky subset): 6 slices ≈ 285,000 of the 1.25 million matches."""
    f = DATA / "gaia_fast.csv"
    if f.exists() and f.stat().st_size > 1_000_000 and (DATA / "gaia_fast.done").exists():
        return f
    step = 69_000_000
    parts = []
    for k in range(chunks):
        q = ("SELECT source_id,ra,dec,parallax,pmra,pmdec,radial_velocity FROM gaiadr3.gaia_source WHERE "
             "parallax_over_error>5 AND parallax>0.25 AND radial_velocity IS NOT NULL AND "
             f"4.74047*SQRT(pmra*pmra+pmdec*pmdec)/parallax>120 AND random_index>={k * step} "
             f"AND random_index<{(k + 1) * step}")
        body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
        part = DATA / f"gaia_part{k}.csv"
        if not part.exists():
            _get(GAIA_TAP, part, timeout=900, data=body)
        parts.append(part.read_text().splitlines())
    lines = [parts[0][0]] + [ln for p in parts for ln in p[1:] if ln.strip()]
    f.write_text("\n".join(lines) + "\n")
    (DATA / "gaia_fast.done").write_text(str(len(lines) - 1))
    return f


R0, ZSUN = 8.122, 0.0208                            # kpc (GRAVITY 2018; Bennett & Bovy 2019)
VSUN = np.array([12.9, 245.6, 7.78])                # km/s, Sun's Galactocentric velocity (Drimmel & Poggio 2018)
_T = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],   # ICRS -> Galactic
               [0.4941094279, -0.4448296300, 0.7469822445],
               [-0.8676661490, -0.1980763734, 0.4559837762]])


def galactocentric(a):
    ra, dec = np.radians(a["ra"]), np.radians(a["dec"])
    d = 1.0 / a["parallax"]                         # kpc
    k = 4.740470446
    vra, vdec = k * a["pmra"] * d, k * a["pmdec"] * d
    cr, sr, cd, sd = np.cos(ra), np.sin(ra), np.cos(dec), np.sin(dec)
    pos = np.stack([cd * cr, cd * sr, sd]) * d
    v = (np.stack([cd * cr, cd * sr, sd]) * a["radial_velocity"] + np.stack([-sr, cr, np.zeros_like(sr)]) * vra
         + np.stack([-sd * cr, -sd * sr, cd]) * vdec)
    xg, vg = _T @ pos, _T @ v
    x = R0 - xg[0]                                   # Galactocentric: GC at 0, Sun at x = R0, y along rotation
    y, z = xg[1], xg[2] + ZSUN
    vx, vy, vz = -(vg[0] + VSUN[0]), vg[1] + VSUN[1], vg[2] + VSUN[2]
    R = np.hypot(x, y)
    vR = (x * vx + y * vy) / R
    vphi = (x * vy - y * vx) / R                    # positive in the direction of Galactic rotation
    return R, z, vR, vphi, vz


def _gmm(V, k=2, iters=300, seed=0):
    """Gaussian mixture with full covariances (EM), k components."""
    rng = np.random.default_rng(seed)
    n, d = V.shape
    mu = np.array([[0, 0, 0], [0, 150, 0]], float)[:k] if k == 2 else V[rng.choice(n, k, replace=False)]
    cov = np.array([np.diag([200.0 ** 2, 60.0 ** 2, 80.0 ** 2]), np.diag([120.0 ** 2, 100.0 ** 2, 100.0 ** 2])])[:k]
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        logp = np.empty((n, k))
        for j in range(k):
            C = cov[j] + np.eye(d) * 1e-3
            Ci, (_, ld) = np.linalg.inv(C), np.linalg.slogdet(C)
            D = V - mu[j]
            logp[:, j] = math.log(w[j]) - 0.5 * (np.einsum("ij,jk,ik->i", D, Ci, D) + ld + d * math.log(2 * math.pi))
        mx = logp.max(1, keepdims=True)
        R = np.exp(logp - mx)
        R /= R.sum(1, keepdims=True)
        Nk = R.sum(0)
        w_new = Nk / n
        mu = (R.T @ V) / Nk[:, None]
        for j in range(k):
            D = V - mu[j]
            cov[j] = (R[:, j, None] * D).T @ D / Nk[j]
        if np.allclose(w_new, w, atol=1e-7):
            w = w_new
            break
        w = w_new
    return w, mu, cov


def merger_analysis(half_id: int = 0) -> dict | None:
    """Separate the merger debris from the rest of the local stellar halo (Gaia DR3), on one half of the stars."""
    f = gaia_stars()
    import pandas as pd
    df = pd.read_csv(f, dtype={"source_id": "int64"}).dropna()
    df = df[((df["source_id"] // 1000003) % 2) == half_id]     # Gaia source_ids are all even: split on a coarser digit
    a = {k: df[k].to_numpy(float) for k in ("ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity")}
    R, z, vR, vphi, vz = galactocentric(a)
    near = (np.abs(R - R0) < 3) & (np.abs(z) < 3)
    halo = near & (np.sqrt(vR ** 2 + (vphi - 233.0) ** 2 + vz ** 2) > 220)       # Toomre selection
    V = np.stack([vR[halo], vphi[halo], vz[halo]], 1)
    V = V[np.all(np.abs(V) < 600, 1)]
    if len(V) < 500:
        return None
    w, mu, cov = _gmm(V)
    sig = np.sqrt(np.array([np.diag(c) for c in cov]))
    beta = 1 - (sig[:, 1] ** 2 + sig[:, 2] ** 2) / (2 * sig[:, 0] ** 2)
    j = int(np.argmax(beta))                        # the radial (merger) component
    return {"stars": int(len(V)), "fraction": float(w[j]), "beta": float(beta[j]), "mean": mu[j].tolist(),
            "sigma": sig[j].tolist(), "other_beta": float(beta[1 - j]), "other_mean": mu[1 - j].tolist(),
            "other_sigma": sig[1 - j].tolist()}


# direct detection: how the merger's dark matter would change event rates (SHM vs SHM++)
V0, VESC, VEARTH = 238.0, 544.0, np.array([11.1, 250.0, 7.3])       # km/s (Baxter et al. 2021 recommendations)


def _speeds(sample_gal: np.ndarray) -> np.ndarray:
    keep = np.linalg.norm(sample_gal, axis=1) < VESC
    return np.linalg.norm(sample_gal[keep] - VEARTH, axis=1)


def _eta(speeds: np.ndarray, vmin: np.ndarray) -> np.ndarray:
    s = np.sort(speeds)
    inv = 1.0 / s
    tail = np.concatenate([np.cumsum(inv[::-1])[::-1], [0.0]]) / len(s)
    return tail[np.searchsorted(s, vmin)]


def _helm2(q_mev: np.ndarray, A: int) -> np.ndarray:
    s, a, c = 0.9, 0.52, 1.23 * A ** (1 / 3) - 0.60
    rn = math.sqrt(c * c + 7 / 3 * math.pi ** 2 * a * a - 5 * s * s)
    qr = q_mev / 197.327 * rn
    with np.errstate(all="ignore"):
        j1 = (np.sin(qr) - qr * np.cos(qr)) / qr ** 2
        f = np.where(qr > 1e-6, 3 * j1 / qr, 1.0) * np.exp(-(q_mev / 197.327 * s) ** 2 / 2)
    return f ** 2


def detection_shift(m: dict, eta_frac: float, masses=(5, 10, 20, 50, 100, 1000), threshold_kev=1.0) -> dict:
    """Ratio of xenon nuclear-recoil event rates, SHM++ / SHM, above a threshold, for each WIMP mass (GeV)."""
    rng = np.random.default_rng(1)
    n = 1_500_000
    shm = rng.normal(0, V0 / math.sqrt(2), (n, 3))
    deb = rng.normal(0, 1, (n, 3)) * np.array(m["sigma"]) + np.array([0.0, m["mean"][1], 0.0])
    mix = np.where(rng.random(n)[:, None] < eta_frac, deb, rng.normal(0, V0 / math.sqrt(2), (n, 3)))
    s_shm, s_mix = _speeds(shm), _speeds(mix)
    A, mN = 131, 131 * 0.9315                        # GeV
    out = {}
    for mx in masses:
        mu = mx * mN / (mx + mN)
        E = np.geomspace(threshold_kev, 200, 400)    # keV
        vmin = np.sqrt(mN * E * 1e-6 / (2 * mu * mu)) * 299792.458
        F2 = _helm2(np.sqrt(2 * mN * E), A)          # momentum transfer q = sqrt(2 mN E_R) in MeV
        r_shm = np.trapezoid(F2 * _eta(s_shm, vmin), E)
        r_mix = np.trapezoid(F2 * _eta(s_mix, vmin), E)
        out[str(mx)] = float(r_mix / r_shm) if r_shm > 0 else float("nan")
    return out


def collision(reg: Registry, st: dict, echo=print):
    from . import gate
    t0 = time.time()
    m = merger_analysis(0)
    if m is None:
        log("collision: too few Gaia halo stars after cuts — will retry next slice", echo)
        return
    cid = reg.add("dark-matter",
                  f"Gaia DR3 local stellar halo ({m['stars']} stars, discovery half): a radial component holds "
                  f"{m['fraction']:.0%} of halo stars with anisotropy β = {m['beta']:.2f} (σR, σφ, σz = "
                  + ", ".join(f"{x:.0f}" for x in m["sigma"]) + f" km/s, mean vφ = {m['mean'][1]:.0f} km/s) — the "
                  "debris of the Gaia-Sausage-Enceladus collision",
                  {"test": "merger", **m}, source="dark_matter.py")
    s = gate.check(reg, cid, log=lambda *a: None)
    reg.set_novelty(cid, "KNOWN: the radial 'Gaia Sausage' halo population (Belokurov et al. 2018, β ≈ 0.9; Helmi et "
                         "al. 2018) — recovered from Gaia DR3 as validation")
    rep = reg.get(cid)["evidence"].get("replication") or {}
    log(f"FINDING ({s}): collision debris in Gaia DR3 — fraction {m['fraction']:.0%}, β = {m['beta']:.2f}, σ = "
        + "/".join(f"{x:.0f}" for x in m["sigma"]) + f" km/s, mean vφ = {m['mean'][1]:.0f}; replication half: fraction "
        f"{rep.get('fraction', float('nan')):.0%}, β = {rep.get('beta', float('nan')):.2f} [{cid}] — KNOWN (validation)",
        echo)
    st["done"]["merger"] = m
    rows = {}
    for eta in (0.1, 0.2, 0.3):
        rows[str(eta)] = detection_shift(m, eta)
    st["done"]["detection"] = rows
    r20 = rows["0.2"]
    log("RESULT (computed, model-dependent): if the dark matter the collision brought in (~20% of the local dark "
        "matter, Naidu et al. 2021) moves like its stars, xenon detector rates above 1 keV change by factor "
        + ", ".join(f"{k} GeV ×{v:.2f}" for k, v in r20.items())
        + " vs the Standard Halo Model (η = 0.1: " + ", ".join(f"{k}:{v:.2f}" for k, v in rows["0.1"].items())
        + "; η = 0.3: " + ", ".join(f"{k}:{v:.2f}" for k, v in rows["0.3"].items())
        + f") — method of Evans, O'Hare & McCabe 2019 (SHM++), here with this run's Gaia DR3 debris ({time.time() - t0:.0f} s)",
        echo)
    save_state(st)


# ------------------------------------------------------------------ 5. open search
def _grid_shapes() -> list[tuple[str, str]]:
    out = []
    for g_ in (0, 0.5, 1, 1.5):
        for a_ in (0.5, 1, 2, 3):
            for b_ in (2, 2.5, 3, 3.5, 4, 5):
                if b_ <= g_:
                    continue
                out.append((f"Zhao (α,β,γ)=({a_},{b_},{g_})", f"x**(-{g_})*(1+x**{a_})**(({g_}-{b_})/{a_})"))
    for al in (0.1, 0.17, 0.25, 0.35, 0.5, 0.7, 1.0):
        out.append((f"Einasto α={al}", f"exp(-(2/{al})*(x**{al}-1))"))
    for p_ in (1, 2):
        out.append((f"cored exponential p={p_}", f"exp(-x**{p_})"))
        out.append((f"cored power-law p={p_}", f"1/(1+x**{p_})**{p_ + 1}"))
    return out


def _norm(expr: str) -> str:
    return re.sub(r"\s+", "", str(expr))


def _random_shapes(n=3) -> list[tuple[str, str]]:
    """Continuous random draws from broad profile families, used once the fixed grid is exhausted and when the
    model only repeats itself: generalised Zhao, Einasto, and Zhao cores with an exponential outer cut-off."""
    import random
    out = []
    for _ in range(n):
        k = random.random()
        a_, b_, g_ = round(random.uniform(0.5, 6), 2), round(random.uniform(1.6, 4.5), 2), round(random.uniform(0, 1.3), 2)
        if b_ <= g_ + 0.3:
            b_ = round(g_ + 1.5, 2)
        if k < 0.55:
            out.append((f"Zhao (α,β,γ)=({a_},{b_},{g_})", f"x**(-{g_})*(1+x**{a_})**(({g_}-{b_})/{a_})"))
        elif k < 0.8:
            al = round(random.uniform(0.05, 1.5), 3)
            out.append((f"Einasto α={al}", f"exp(-(2/{al})*(x**{al}-1))"))
        else:
            c_ = round(random.uniform(2, 30), 1)
            out.append((f"Zhao (α,β,γ)=({a_},{b_},{g_}) with cut-off at {c_} r_s",
                        f"x**(-{g_})*(1+x**{a_})**(({g_}-{b_})/{a_})*exp(-x/{c_})"))
    return out


def _propose_llm(st, n=4, echo=print) -> list[tuple[str, str]]:
    from . import local_llm
    if not local_llm.available() or local_llm.chat_active():
        return []
    tried = sorted(st["tried"].items(), key=lambda kv: kv[1].get("median", 1e9))
    best = "\n".join(f"  {k}: median outer chi2/N {v.get('median', float('nan')):.2f}" for k, v in tried[:6])
    bad = "\n".join(f"  {k} [{v.get('why', 'worse')}]" for k, v in tried[-4:]) if len(tried) > 6 else ""
    recent = [v.get("expr") for k, v in list(st["tried"].items())[-40:] if k.startswith("model:")][-12:]
    if recent:
        bad += "\nAlready tried — do NOT repeat these or trivial rescalings of them:\n" + "\n".join(f"  {e}" for e in recent)
    msg = ("Dark matter halos of galaxies. rho(x) is the halo density in units of a scale density, x = r/r_s.\n"
           "Standard shapes: NFW 1/(x*(1+x)**2); Burkert 1/((1+x)*(1+x**2)); isothermal 1/(1+x**2).\n"
           f"Best tried so far (lower is better, predicting outer rotation curves of 175 galaxies):\n{best}\n"
           + (f"Worse ones:\n{bad}\n" if bad else "")
           + f"Propose {n} NEW shapes rho(x) that could predict outer rotation curves better (e.g. inspired by "
             "self-interacting, fuzzy/wave, warm dark matter, or baryonic feedback). Use only x, numbers, + - * / ** "
             "sqrt exp log. Positive, decreasing, inner slope shallower than x**-3.\n"
             'Reply with JSON only: [{"name": "...", "rho": "..."}, ...]')
    r = local_llm.complete("You propose dark-matter halo shapes; tests on real galaxies decide. Reply with JSON only.",
                           [{"role": "user", "content": msg}], think=False, max_tokens=350, temperature=0.9, log=echo)
    try:
        items = json.loads(re.search(r"\[.*\]", r["text"] or r["raw"], re.S).group(0))
    except Exception:
        items = []
    out = [(f"model: {str(i.get('name', 'shape'))[:40]}", str(i.get("rho", ""))) for i in items if isinstance(i, dict)]
    echo(f"  model proposed {len(out)} halo shapes in {r['seconds']} s")
    return out


def open_search(reg: Registry, st: dict, deadline: float, echo=print):
    from . import gate
    gals = [g for g in sparc() if usable(g)]
    a0 = st["done"]["baseline"]["a0"]
    if "base_scores" not in st["done"]:
        bs = {k: score_shape(gals, shape_mass(v), "A") for k, v in STANDARD.items()}
        bs["RAR / MOND"] = score_rar(gals, a0, "A")
        st["done"]["base_scores"] = bs
        save_state(st)
    base = st["done"]["base_scores"]
    queue = [s for s in _grid_shapes() if s[1] not in {v.get("expr") for v in st["tried"].values()}]
    llm_turn = True
    while time.time() < deadline - 30:
        batch = []
        if llm_turn:
            try:
                batch = _propose_llm(st, echo=echo)
            except Exception as e:
                echo(f"  model proposals failed: {type(e).__name__}: {e}")
        llm_turn = not llm_turn
        seen = {_norm(v.get("expr")) for v in st["tried"].values()}
        batch = [b for b in batch if _norm(b[1]) not in seen]          # the model often repeats itself
        if not batch:
            batch, queue = queue[:3], queue[3:]
        if not batch:
            batch = _random_shapes(3)                                  # grid exhausted: keep exploring continuously
        for name, expr in batch:
            if time.time() > deadline - 20:
                return
            key = name if name not in st["tried"] else f"{name} #{len(st['tried'])}"
            if _norm(expr) in {_norm(v.get("expr")) for v in st["tried"].values()}:
                continue
            lm = shape_mass(expr)
            if lm is None:
                st["tried"][key] = {"expr": expr, "why": "not a valid halo density"}
                continue
            sc = score_shape(gals, lm, "A", deadline)
            if sc is None:
                return
            ok, ev = _beats(sc, base)
            st["tried"][key] = {"expr": expr, "median": ev.get("median_outer_chi2"), "ok_A": ok,
                                "why": "beats standard models on half A" if ok else
                                f"worse than {ev.get('best_standard')} ({ev.get('best_standard_median')})"}
            echo(f"  shape {key}: median outer χ²/N {ev.get('median_outer_chi2')} vs best standard "
                 f"{ev.get('best_standard')} {ev.get('best_standard_median')} — {'PASSES half A' if ok else 'no'}")
            if ok:
                cid = reg.add("dark-matter", f"New halo density shape ρ(x) = {expr} ({name}) predicts held-out outer "
                              f"rotation curves of SPARC galaxies better than {ev['best_standard']} (median χ²/N "
                              f"{ev['median_outer_chi2']} vs {ev['best_standard_median']}, wins "
                              f"{ev['head_to_head_win_rate']:.0%} head-to-head)",
                              {"test": "new-shape", "expr": expr, "name": name, "a0": a0, "discovery": ev,
                               "replication_tries": 1 + sum(1 for v in st["tried"].values() if v.get("ok_A"))},
                              source="dark_matter.py")
                s = gate.check(reg, cid, log=lambda *a: None)
                rep = reg.get(cid)["evidence"]
                fam = ("KNOWN FAMILY: " + name.split(" α")[0].split(" (")[0] + " profiles are published (Zhao 1996; "
                       "Einasto 1965; Navarro et al. 2004) — these exact parameters may not be")
                nov = fam if not name.startswith("model:") else (
                    "new functional form proposed by the model; check the literature (Zhao, Einasto, DC14, coreNFW, "
                    "SIDM and soliton profiles) before claiming novelty — a better fit is evidence about the halo shape, "
                    "not about what dark matter is")
                reg.set_novelty(cid, nov)
                log(f"{'FINDING' if s == 'verified-numeric' else 'CANDIDATE'} ({s}): halo shape ρ(x) = {expr} [{name}] — "
                    f"half A: {ev['median_outer_chi2']} vs {ev['best_standard']} {ev['best_standard_median']}; "
                    f"replication half B: {rep.get('median_outer_chi2')} vs {rep.get('best_standard')} "
                    f"{rep.get('best_standard_median')} (wins {rep.get('head_to_head_win_rate')}) [{cid}] — {nov}", echo)
            save_state(st)


# ------------------------------------------------------------------ dark-matter data feeds
FEED_QUERIES = ["dark matter", "rotation curve", "galaxy rotation curves", "dark matter halo", "Gaia halo stars",
                "stellar stream", "Gaia-Enceladus", "weak lensing", "galaxy cluster mass", "dwarf spheroidal galaxy",
                "velocity dispersion galaxies", "direct detection dark matter", "Milky Way mass", "satellite galaxies"]


ASTRO = re.compile(r"galax|dark matter|dark-matter|rotation curve|stellar|\bstars?\b|gaia|lensing|galaxy cluster|"
                   r"star cluster|globular|open cluster|dwarf|milky way|astro|cosmolog|velocity dispersion|"
                   r"tidal stream|wimp|axion|redshift|\bhalos?\b", re.I)   # 'stream', 'cluster', 'satellite' alone match hydrology, ML, remote sensing


def feeds(reg: Registry, st: dict, minutes: float, echo=print):
    from . import datafeeds
    t0 = time.time()
    n = 0
    while time.time() - t0 < minutes * 60:
        if st.get("pending_queries"):                     # datasets Euresis itself asked for (dm_think)
            q, page = st["pending_queries"].pop(0), 1
            st.setdefault("feeds_done_queries", []).append(q)
            echo(f"  searching datasets Euresis asked for: {q}")
        else:
            q = FEED_QUERIES[st["feeds_query"] % len(FEED_QUERIES)]
            page = 1 + st["feeds_query"] // len(FEED_QUERIES)
            st["feeds_query"] += 1
        items = []
        for src in (datafeeds.search_zenodo, datafeeds.search_figshare):
            try:
                items += [it for it in src(q, page=page) if (it["doi"] + it["file"]) not in st["feeds_seen"]
                          and ASTRO.search(it.get("title", ""))]       # keyword searches also return off-topic data
            except Exception as e:
                echo(f"  {src.__name__}: unavailable ({type(e).__name__})")
        for it in items:
            if time.time() - t0 > minutes * 60:
                break
            st["feeds_seen"].append(it["doi"] + it["file"])
            try:
                path = datafeeds.fetch(it)
                if path is None:
                    continue
                echo(f"  dark-matter dataset: {it['title'][:70]} — {it['file'][:40]}")
                n += len(datafeeds.analyse(path, it, reg, echo))
            except Exception as e:
                echo(f"  skipped {it['file'][:40]}: {type(e).__name__}: {str(e)[:80]}")
        save_state(st)
        if st["feeds_query"] > 10 * len(FEED_QUERIES) and not st.get("pending_queries"):
            break
    log(f"dark-matter data feeds: {len(st['feeds_seen'])} datasets read so far, {n} confirmed relations this slice", echo)


# ------------------------------------------------------------------ report + stage
def write_report(st: dict):
    d = st.get("done", {})
    L = ["# Dark matter — what Euresis has found so far", "",
         f"_Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Full log: `space/dark_matter_log.md`._", ""]
    if "baseline" in d:
        A, B = d["baseline"]["A"], d["baseline"].get("B") or {}
        L += ["## Halo models, tested by predicting the outer 30% of each rotation curve", "",
              "| model | median outer χ²/N (discovery half) | (replication half) | wins (A) |", "|---|---|---|---|"]
        for k, v in A["median_outer_chi2"].items():
            L.append(f"| {k} | {v:.2f} | {B.get('median_outer_chi2', {}).get(k, float('nan')):.2f} | {A['wins'][k]} |")
        L += ["", f"Global MOND/RAR constant a0 = {d['baseline']['a0']:.3g} m/s² (literature: 1.2e-10).", ""]
    if "surface_density" in d:
        s = d["surface_density"]
        L += [f"**Halo surface density**: log10(ρ0·r0) = {s['median_log_sigma']:.2f} ± {s['scatter_dex']:.2f} dex Msun/pc² "
              f"({s['galaxies']} galaxies); slope vs log L = {s['slope_vs_logL']:.3f} "
              f"(95% CI {s['slope_95ci'][0]:.3f}…{s['slope_95ci'][1]:.3f}).", ""]
    if "merger" in d:
        m = d["merger"]
        L += ["## The collision (Gaia-Sausage-Enceladus) in Gaia DR3", "",
              f"{m['stars']} local halo stars; radial debris component = {m['fraction']:.0%}, β = {m['beta']:.2f}, "
              f"σ(R, φ, z) = " + "/".join(f"{x:.0f}" for x in m["sigma"]) + " km/s.", ""]
    if "detection" in d:
        L += ["**What it means for dark-matter detectors** (xenon, >1 keV, rate relative to the Standard Halo Model, "
              "if a fraction η of local dark matter moves like the debris):", "",
              "| η | " + " | ".join(f"{k} GeV" for k in d["detection"]["0.2"]) + " |",
              "|---|" + "---|" * len(d["detection"]["0.2"])]
        for eta, row in d["detection"].items():
            L.append(f"| {eta} | " + " | ".join(f"×{v:.2f}" for v in row.values()) + " |")
        L.append("")
    tests = d.get("tests", {})
    if tests:
        L += ["## What each kind of dark matter predicts — tested on held-out data", ""]
        for k, v in tests.items():
            if isinstance(v, dict) and v.get("line"):
                for ln in v.get("lines") or [v["line"]]:
                    L.append(f"- **{k}**: {ln[17:]}")
        L += ["", "What Euresis is thinking and asking for: `space/dark_matter_thinking.md`.", ""]
    tried = sorted(((k, v) for k, v in st.get("tried", {}).items() if v.get("median") is not None),
                   key=lambda kv: kv[1]["median"])
    if tried:
        L += [f"## Open search: {len(st['tried'])} halo shapes tried", "", "| shape | ρ(x) | median outer χ²/N (A) | passes A |",
              "|---|---|---|---|"]
        for k, v in tried[:15]:
            L.append(f"| {k} | `{v['expr']}` | {v['median']:.2f} | {'yes' if v.get('ok_A') else 'no'} |")
        L.append("")
    atomic_write(REPORT, "\n".join(L) + "\n")


def run(minutes: float = 30, echo=print, reg: Registry | None = None) -> dict:
    reg = reg or Registry()
    st = load_state()
    t0 = time.time()
    deadline = t0 + minutes * 60
    log(f"segment start (budget {minutes:.0f} min; {len(st['tried'])} halo shapes tried so far)", echo)
    try:
        if "baseline" not in st["done"]:
            baseline(reg, st, echo)
        if "merger" not in st["done"] and time.time() < deadline - 120:
            try:
                collision(reg, st, echo)
            except Exception as e:
                log(f"collision analysis failed: {type(e).__name__}: {e} — will retry next slice", echo)
        try:                                                     # what each dark-matter candidate predicts
            from . import dm_tests
            dm_tests.run_tests(reg, st, t0 + minutes * 60 * 0.6, echo)
        except Exception as e:
            log(f"candidate tests failed: {type(e).__name__}: {str(e)[:200]}", echo)
        if time.time() < deadline - 720:                         # think out loud; fetch what it needs online
            try:
                from . import dm_think
                dm_think.think(st, 10, echo)
            except Exception as e:
                echo(f"  thinking step failed: {type(e).__name__}: {str(e)[:120]}")
        feed_min = min(5.0, max(0.0, (deadline - time.time()) / 60 * 0.2))
        if feed_min >= 1:
            feeds(reg, st, feed_min, echo)
        if time.time() < deadline - 60:
            open_search(reg, st, deadline, echo)
    finally:
        save_state(st)
        write_report(st)
        try:
            from . import local_llm
            local_llm.unload()
        except Exception:
            pass
    passed = [k for k, v in st["tried"].items() if v.get("ok_A")]
    log(f"segment end: {len(st['tried'])} halo shapes tried, {len(passed)} beat the standard models on half A "
        f"({time.time() - t0:.0f} s)", echo)
    return st
