"""Dark-matter candidate tests: what each kind of dark matter predicts, checked on held-out data.

Every test is computed on a discovery half (galaxies, dwarfs, stars or star pairs split by a fixed hash) and a
claim is registered; the gate re-runs it on the other half (``verify``). Tests:

  free-ml        8. stellar mass-to-light ratio fitted per galaxy (prior 0.5 ± 0.1 dex) instead of fixed
  likelihood     9. held-out likelihood comparison of CDM (NFW), cored halos, the Euresis Zhao shape and MOND
  sidm           1. self-interaction cross-section implied by rotation-curve cores (Kaplinghat, Tulin & Yu 2016)
  fdm            2. fuzzy-dark-matter soliton core-halo relation (Schive et al. 2014), spirals and dwarfs
  wide-binaries  3. Newton vs MOND with Gaia wide binaries (El-Badry, Rix & Heintz 2021 catalogue)
  lz-debris      4. LZ 2024 spin-independent limit re-weighted with the Gaia-measured collision debris
  gd1-gaps       5. density gaps along the GD-1 stellar stream
  dwarfs         6. dark matter in Milky Way dwarf spheroidals (mass within the half-light radius)
  gamma          7. Fermi-LAT 4FGL sources at the positions of dwarf galaxies
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import time
import urllib.request
import zlib

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import binomtest, wilcoxon

from . import dark_matter as dm
from .registry import Registry

DATA = dm.DATA
MSUN_KPC3_TO_G_CM3 = 1.98847e33 / (3.0857e21) ** 3
T_AGE_S = 10e9 * 3.15576e7
H0 = 0.07                                   # km/s/kpc (70 km/s/Mpc)
UPS_PRIOR, UPS_PRIOR_DEX = 0.5, 0.1         # Lelli et al. 2016 / McGaugh & Schombert 2014 (3.6 µm)
PSEUDO_ISO = "1/(1+x**2)"
MODELS = {"NFW (cold dark matter cusp)": "1/(x*(1+x)**2)",
          "Burkert (cored)": "1/((1+x)*(1+x**2))",
          "pseudo-isothermal (cored)": PSEUDO_ISO,
          "Zhao (3.09,1.94,0.18) — Euresis shape": "x**(-0.18)*(1+x**3.09)**((0.18-1.94)/3.09)"}
LZ_SI = "https://www.hepdata.net/download/table/ins2841863/SI%20cross%20section/1/csv"
LZ_EFF = "https://www.hepdata.net/download/table/ins2841863/Efficiency/1/csv"
DWARFS = "https://raw.githubusercontent.com/apace7/local_volume_database/main/data/dwarf_mw.csv"
FERMI = "https://fermi.gsfc.nasa.gov/ssc/data/access/lat/14yr_catalog/gll_psc_v35.fit"
WIDE = "https://zenodo.org/records/4435257/files/all_columns_catalog.fits.gz?download=1"
GD1 = "https://zenodo.org/api/records"


def _half_name(name: str) -> str:
    return dm.half(name)


def _fetch(url: str, path, timeout=300):
    if not path.exists():
        dm._get(url, path, timeout=timeout)
    return path


# ------------------------------------------------------------------ 8. free stellar mass-to-light fits
def _vbar2(g, idx, ups):
    return g["vg2"][idx] + ups * g["vd2"][idx] + 1.4 * ups * g["vb2"][idx]     # Υbul/Υdisk = 0.7/0.5


def fit_free(g, lm, idx):
    """(log10 ρs [Msun/kpc³], log10 rs [kpc], log10 Υdisk) with a Gaussian prior on log Υdisk."""
    r, v, e = g["r"][idx], g["v"][idx], g["e"][idx]
    lp = math.log10(UPS_PRIOR)

    def res(p):
        vb2 = _vbar2(g, idx, 10 ** p[2])
        model = np.sqrt(np.maximum(vb2 + dm.v_halo2(r, p[0], p[1], lm), 0.0))
        return np.concatenate([(model - v) / e, [(p[2] - lp) / UPS_PRIOR_DEX]])
    best = min(((a, b, lp) for a, b in dm._GRID), key=lambda p: float(np.sum(res(p) ** 2)))
    try:
        return least_squares(res, best, bounds=([3.0, -1.0, math.log10(0.15)], [11.5, 2.7, math.log10(1.5)]),
                             max_nfev=300).x
    except Exception:
        return np.array(best)


def _pred_free(g, lm, p, idx):
    return np.sqrt(np.maximum(_vbar2(g, idx, 10 ** p[2]) + dm.v_halo2(g["r"][idx], p[0], p[1], lm), 0.0))


def _mond_pred(g, idx, ups, a0):
    r = g["r"][idx]
    gbar = np.maximum(_vbar2(g, idx, ups), 1e-6) / r * dm.KMS2_PER_KPC
    gobs = gbar / (1 - np.exp(-np.sqrt(gbar / a0)))
    return np.sqrt(gobs / dm.KMS2_PER_KPC * r)


def _fit_mond(g, idx, a0):
    lp = math.log10(UPS_PRIOR)

    def res(p):
        return np.concatenate([(_mond_pred(g, idx, 10 ** p[0], a0) - g["v"][idx]) / g["e"][idx],
                               [(p[0] - lp) / UPS_PRIOR_DEX]])
    try:
        return least_squares(res, [lp], bounds=([math.log10(0.15)], [math.log10(1.5)]), max_nfev=100).x
    except Exception:
        return np.array([lp])


def _gals(which=None):
    return [g for g in dm.sparc() if dm.usable(g) and (which is None or dm.half(g["name"]) == which)]


def _a0_free(which="A"):
    """Global MOND a0 with per-galaxy free Υ, fitted on the fit radii of one half."""
    gals = _gals(which)
    best = None
    for a0 in np.geomspace(0.5e-10, 2.5e-10, 15):
        tot = 0.0
        for g in gals:
            fi, _ = dm.split_idx(len(g["r"]))
            p = _fit_mond(g, fi, a0)
            tot += float(np.sum(((_mond_pred(g, fi, 10 ** p[0], a0) - g["v"][fi]) / g["e"][fi]) ** 2))
        if best is None or tot < best[1]:
            best = (float(a0), tot)
    return best[0]


_CACHE: dict = {}


def compare(which: str, a0: float, deadline=None) -> dict | None:
    """Held-out outer-radius log-likelihood and χ²/N per galaxy for every model, free Υdisk."""
    key = ("compare", which, round(a0, 16))
    if key in _CACHE:
        return _CACHE[key]
    gals = _gals(which)
    lms = {k: dm.shape_mass(v) for k, v in MODELS.items()}
    per = {}
    for g in gals:
        if deadline and time.time() > deadline:
            return None
        fi, oi = dm.split_idx(len(g["r"]))
        row = {}
        for k, lm in lms.items():
            p = fit_free(g, lm, fi)
            res = (_pred_free(g, lm, p, oi) - g["v"][oi]) / g["e"][oi]
            row[k] = {"lnL": float(-0.5 * np.sum(res ** 2)), "chi2": float(np.mean(res ** 2)), "ups": float(10 ** p[2])}
        p = _fit_mond(g, fi, a0)
        res = (_mond_pred(g, oi, 10 ** p[0], a0) - g["v"][oi]) / g["e"][oi]
        row["MOND / RAR (no dark matter)"] = {"lnL": float(-0.5 * np.sum(res ** 2)), "chi2": float(np.mean(res ** 2)),
                                              "ups": float(10 ** p[0])}
        per[g["name"]] = row
    names = list(per)
    models = list(next(iter(per.values())))
    tot = {k: float(sum(per[n][k]["lnL"] for n in names)) for k in models}
    med = {k: float(np.median([per[n][k]["chi2"] for n in names])) for k in models}
    votes = {k: 0 for k in models}
    for n in names:
        votes[max(models, key=lambda k: per[n][k]["lnL"])] += 1
    nfw, iso = "NFW (cold dark matter cusp)", "pseudo-isothermal (cored)"
    dl = np.array([math.log(max(per[n][iso]["chi2"], 1e-9)) - math.log(max(per[n][nfw]["chi2"], 1e-9)) for n in names])
    try:
        p_core = float(wilcoxon(dl, alternative="less").pvalue)
    except ValueError:
        p_core = 1.0
    _CACHE[key] = out = {"galaxies": len(names), "total_lnL": tot, "median_chi2": med, "votes": votes,
            "best_lnL": max(tot, key=tot.get), "best_median": min(med, key=med.get), "best_votes": max(votes, key=votes.get),
            "core_vs_cusp": {"cored_wins": float(np.mean(dl < 0)), "wilcoxon_p": p_core},
            "median_ups": float(np.median([per[n][iso]["ups"] for n in names])), "a0": a0, "per": per}
    return out


def _core_verdict(cc: dict) -> str:
    if cc["wilcoxon_p"] < 0.05 and cc["cored_wins"] > 0.5:
        return "cored"
    if cc["cored_wins"] < 0.5 and cc["wilcoxon_p"] > 0.95:
        return "cusp"
    return "no-preference"


def zhao_recheck(cmp_b: dict) -> dict:
    """The Zhao (3.09,1.94,0.18) shape vs the pseudo-isothermal halo on half B, with free Υ."""
    z, iso = "Zhao (3.09,1.94,0.18) — Euresis shape", "pseudo-isothermal (cored)"
    per = cmp_b["per"]
    dl = np.array([math.log(max(per[n][z]["chi2"], 1e-9)) - math.log(max(per[n][iso]["chi2"], 1e-9)) for n in per])
    try:
        p = float(wilcoxon(dl, alternative="less").pvalue)
    except ValueError:
        p = 1.0
    return {"median_new": float(np.median([per[n][z]["chi2"] for n in per])),
            "median_iso": float(np.median([per[n][iso]["chi2"] for n in per])), "wins": float(np.mean(dl < 0)),
            "wilcoxon_p": p}


# ------------------------------------------------------------------ 1. SIDM cross-section from cores
def core_params(which: str | None) -> list[dict]:
    """Pseudo-isothermal fits (free Υ) on all radii: core density ρ0, core radius rc, implied DM dispersion σ0."""
    if ("cores", which) in _CACHE:
        return _CACHE[("cores", which)]
    lm = dm.shape_mass(PSEUDO_ISO)
    out = []
    _CACHE[("cores", which)] = out
    for g in _gals(which):
        idx = np.arange(len(g["r"]))
        p = fit_free(g, lm, idx)
        if not (3.05 < p[0] < 11.45 and -0.95 < p[1] < 2.65):          # parameter at a bound: core not measured
            continue
        rho0, rc = 10 ** p[0], 10 ** p[1]
        if rc > 0.8 * g["r"][-1]:                                       # core larger than the data: unconstrained
            continue
        sigma0 = math.sqrt(2 * math.pi * dm.G * rho0) * rc             # km/s (isothermal sphere, V∞ = √2 σ0)
        vmean = 4 * sigma0 / math.sqrt(math.pi)
        sm = 1.0 / ((rho0 / 2) * MSUN_KPC3_TO_G_CM3 * vmean * 1e5 * T_AGE_S)   # cm²/g, one scattering per age at rc
        out.append({"name": g["name"], "rho0": rho0, "rc": rc, "sigma0": sigma0, "vmean": vmean, "sigma_m": sm,
                    "Vflat": g["Vflat"], "ups": float(10 ** p[2])})
    return out


def _linfit(x, y, nboot=2000, seed=3):
    x, y = np.asarray(x), np.asarray(y)
    b, a = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    return float(a), float(b), float(np.std(bs))


def sidm(which: str) -> dict:
    c = core_params(which)
    lv = np.log10([d["vmean"] / 100 for d in c])
    ls = np.log10([d["sigma_m"] for d in c])
    a, b, se = _linfit(lv, ls)
    return {"galaxies": len(c), "median_sigma_m": float(10 ** np.median(ls)), "median_vmean": float(np.median([d["vmean"] for d in c])),
            "sigma_m_at_100kms": float(10 ** a), "slope": b, "slope_se": se,
            "p16_84": [float(10 ** np.percentile(ls, 16)), float(10 ** np.percentile(ls, 84))]}


# ------------------------------------------------------------------ 2. fuzzy dark matter
def _m200_from_vflat(v):
    return v ** 3 / (10 * dm.G * H0)


def fdm_spirals(which: str) -> dict:
    c = [d for d in core_params(which) if d["Vflat"] > 0]
    lM = np.log10([_m200_from_vflat(d["Vflat"]) for d in c])
    lrc = np.log10([d["rc"] for d in c])
    a, b, se = _linfit(lM, lrc)
    m22 = 1.6 / (10 ** lrc * (10 ** lM / 1e9) ** (1 / 3))          # Schive et al. 2014, z = 0
    return {"galaxies": len(c), "slope_rc_vs_M": b, "slope_se": se, "fdm_slope": -1 / 3,
            "sigma_from_fdm": float(abs(b + 1 / 3) / se) if se > 0 else float("inf"),
            "median_m22": float(np.median(m22)), "m22_16_84": [float(np.percentile(m22, 16)), float(np.percentile(m22, 84))]}


def dwarfs_table() -> list[dict]:
    import csv
    path = _fetch(DWARFS, DATA / "dwarf_mw.csv")
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            if (r.get("confirmed_galaxy", "") not in ("1", "1.0") or not r["vlos_sigma"] or r.get("vlos_sigma_ul") in ("1", "1.0")
                    or r["key"].lower() in ("lmc", "smc")):              # gas-rich irregulars, not spheroidals
                continue
            D, rh_arcmin, sig = float(r["distance"]), float(r["rhalf"]), float(r["vlos_sigma"])
            Re = rh_arcmin * D * 1000 * math.pi / (180 * 60)                       # pc (projected half-light radius)
            r12 = 4 / 3 * Re                                                        # 3D half-light radius (Wolf+2010)
            M12 = 3 * sig ** 2 * r12 / 4.30091e-3                                   # Msun, Wolf et al. 2010
            LV = 10 ** (-0.4 * (float(r["M_V"]) - 4.83)) if r.get("M_V") else float("nan")
            rows.append({"name": r["name"] or r["key"], "key": r["key"], "ra": float(r["ra"]), "dec": float(r["dec"]),
                         "l": float(r["ll"]), "b": float(r["bb"]), "D": D, "Re_pc": Re, "r12_pc": r12, "sigma": sig,
                         "M12": M12, "rho12": M12 / (4 / 3 * math.pi * (r12 / 1000) ** 3), "LV": LV,
                         "ML": M12 / (LV / 2) if LV == LV and LV > 0 else float("nan")})
        except (ValueError, KeyError):
            continue
    return rows


def fdm_dwarfs(which: str) -> dict:
    d = [x for x in dwarfs_table() if _half_name(x["key"]) == which]
    # if the half-light region sits in the soliton core (rc ≈ r1/2, ρ̄ ≈ ρc): ρc = 1.9e7 m22^-2 rc^-4 Msun/kpc³
    m22 = [math.sqrt(1.9e7 / (x["rho12"] * (x["r12_pc"] / 1000) ** 4)) for x in d]
    return {"dwarfs": len(d), "median_m22": float(np.median(m22)),
            "m22_16_84": [float(np.percentile(m22, 16)), float(np.percentile(m22, 84))]}


def fdm(which: str) -> dict:
    s, w = fdm_spirals(which), fdm_dwarfs(which)
    return {"spirals": s, "dwarfs": w, "mass_ratio": w["median_m22"] / s["median_m22"]}


# ------------------------------------------------------------------ 6. dwarf spheroidals
def dwarfs(which: str) -> dict:
    d = [x for x in dwarfs_table() if _half_name(x["key"]) == which]
    lr = np.log10([x["r12_pc"] for x in d])
    lM = np.log10([x["M12"] for x in d])
    a, b, se = _linfit(lr, lM)
    ml = [x["ML"] for x in d if x["ML"] == x["ML"]]
    return {"dwarfs": len(d), "median_ML": float(np.median(ml)), "frac_ML_over_10": float(np.mean(np.array(ml) > 10)),
            "slope_M_vs_r": b, "slope_se": se, "density_slope": b - 3}


# ------------------------------------------------------------------ 7. gamma rays at dwarfs (Fermi-LAT 4FGL-DR4)
def _sky_sep(l1, b1, l2, b2):
    l1, b1, l2, b2 = map(np.radians, (l1, b1, l2, b2))
    c = np.sin(b1) * np.sin(b2) + np.cos(b1) * np.cos(b2) * np.cos(l1 - l2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def gamma(which: str, radius=0.5, nrand=400) -> dict:
    from astropy.io import fits
    path = _fetch(FERMI, DATA / "gll_psc_v35.fit")
    with fits.open(path) as h:
        t = h[1].data
        gl, gb = np.array(t["GLON"], float), np.array(t["GLAT"], float)
    d = [x for x in dwarfs_table() if _half_name(x["key"]) == which]
    rng = np.random.default_rng(7)
    obs, exp = 0, 0.0
    hits = []
    for x in d:
        n = int(np.sum(_sky_sep(x["l"], x["b"], gl, gb) < radius))
        rl = rng.uniform(0, 360, nrand)
        e = float(np.mean([np.sum(_sky_sep(L, x["b"], gl, gb) < radius) for L in rl]))
        obs += n
        exp += e
        if n:
            hits.append(x["name"])
    from scipy.stats import poisson
    p = float(poisson.sf(obs - 1, exp)) if obs > 0 else 1.0
    return {"dwarfs": len(d), "observed": obs, "expected": round(exp, 2), "p_excess": p, "hits": hits, "radius_deg": radius}


# ------------------------------------------------------------------ 5. GD-1 stream gaps
_KOP = np.array([[-0.4776303088, -0.1738432154, 0.8611897727],
                 [0.510844589, -0.8524449229, 0.111245042],
                 [0.7147776536, 0.4930681392, 0.4959603976]])     # Koposov et al. 2010 GD-1 frame


def _gd1_frame(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    v = np.vstack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    w = _KOP @ v
    return np.degrees(np.arctan2(w[1], w[0])), np.degrees(np.arcsin(np.clip(w[2], -1, 1)))


def gd1_members():
    import csv
    path = DATA / "gd1_members.csv"
    if not path.exists():
        req = urllib.request.Request(GD1 + "?q=%22The%20GD-1%20stellar%20stream%22&size=5",
                                     headers={"User-Agent": "euresis-research/1.0"})
        hits = json.loads(urllib.request.urlopen(req, timeout=60).read())["hits"]["hits"]
        rid = [h["id"] for h in hits if h["metadata"]["title"] == "The GD-1 stellar stream"][0]
        dm._get(f"https://zenodo.org/records/{rid}/files/gd1_final_selection.csv?download=1", path)
    rows = list(csv.DictReader(open(path)))
    sid = np.array([int(r["source_id"]) for r in rows])
    ra, dec = np.array([float(r["ra"]) for r in rows]), np.array([float(r["dec"]) for r in rows])
    p1, p2 = _gd1_frame(ra, dec)
    return sid, p1, p2


def gd1_gaps(which: str, bw=2.0) -> dict:
    sid, p1, p2 = gd1_members()
    keep = ((sid // 1000003) % 2 == (0 if which == "A" else 1)) & (np.abs(p2) < 3)
    x = p1[keep]
    lo, hi = -80.0, 8.0                                                  # the same bins for both halves
    edges = np.arange(lo, hi + bw / 2, bw)
    n, _ = np.histogram(x, edges)
    c = 0.5 * (edges[1:] + edges[:-1])
    coef = np.polyfit(c, np.log(np.maximum(n, 0.5)), 4)                  # smooth stream density
    mu = np.exp(np.polyval(coef, c))
    from scipy.stats import poisson
    pv = poisson.cdf(n, mu)
    gaps = [{"phi1": float(c[i]), "count": int(n[i]), "expected": float(mu[i]), "p": float(pv[i])}
            for i in range(len(c)) if pv[i] < 0.02]
    return {"stars": int(keep.sum()), "phi1_range": [float(lo), float(hi)], "bin_deg": bw, "gaps": gaps}


# ------------------------------------------------------------------ 4. LZ limit with the Gaia-measured debris
def _csv_table(url, path):
    if not path.exists():
        import requests                                   # HEPData refuses urllib's default agent
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_text(r.text)
    block = open(path).read().split("\n\n")[0]                # first table only (HEPData appends bands after it)
    rows = [l.split(",") for l in block.splitlines() if l and not l.startswith("#")]
    return np.array([[float(a), float(b)] for a, b in rows[1:] if a and b])


def lz_reweight(debris: dict, eta: float, masses=None) -> dict:
    lim = _csv_table(LZ_SI, DATA / "lz2024_si.csv")
    eff = _csv_table(LZ_EFF, DATA / "lz2024_eff.csv")
    rng = np.random.default_rng(11)
    n = 1_000_000
    shm = rng.normal(0, dm.V0 / math.sqrt(2), (n, 3))
    deb = rng.normal(0, 1, (n, 3)) * np.array(debris["sigma"]) + np.array([0.0, debris["mean"][1], 0.0])
    mix = np.where(rng.random(n)[:, None] < eta, deb, rng.normal(0, dm.V0 / math.sqrt(2), (n, 3)))
    s_shm, s_mix = dm._speeds(shm), dm._speeds(mix)
    A, mN = 131, 131 * 0.9315
    E = np.linspace(max(eff[eff[:, 1] > 0, 0].min(), 0.5), eff[:, 0].max(), 500)
    ef = np.interp(E, eff[:, 0], eff[:, 1])
    F2 = dm._helm2(np.sqrt(2 * mN * E), A)
    out = {}
    for mx, L in lim:
        if masses is not None and mx not in masses:
            continue
        mu = mx * mN / (mx + mN)
        vmin = np.sqrt(mN * E * 1e-6 / (2 * mu * mu)) * 299792.458
        r_shm = np.trapezoid(ef * F2 * dm._eta(s_shm, vmin), E)
        r_mix = np.trapezoid(ef * F2 * dm._eta(s_mix, vmin), E)
        ratio = float(r_mix / r_shm) if r_shm > 0 else float("nan")
        out[f"{mx:g}"] = {"lz_limit": float(L), "rate_ratio": ratio, "reweighted_limit": float(L / ratio) if ratio > 0 else float("inf")}
    return out


# ------------------------------------------------------------------ 3. wide binaries (Newton vs MOND)
_FMT = {"K": ">i8", "D": ">f8", "E": ">f4", "I": ">i2", "J": ">i4", "L": "S1", "B": "u1"}
WB_COLS = ["source_id1", "parallax1", "parallax2", "parallax_over_error1", "parallax_over_error2", "pmra1", "pmra2",
           "pmdec1", "pmdec2", "pmra_error1", "pmra_error2", "pmdec_error1", "pmdec_error2", "ruwe1", "ruwe2",
           "phot_g_mean_mag1", "phot_g_mean_mag2", "bp_rp1", "bp_rp2", "sep_AU", "binary_type", "R_chance_align"]


def _fits_stream_select(gz_path, out_path, echo=print):
    """Stream the 1.8 GB El-Badry et al. catalogue row-block by row-block and keep the pairs and columns we need."""
    f = gzip.open(gz_path, "rb")

    def header():
        cards = []
        while True:
            blk = f.read(2880).decode("latin1")
            cards += [blk[i:i + 80] for i in range(0, 2880, 80)]
            if any(c.startswith("END ") or c.rstrip() == "END" for c in cards[-36:]):
                return cards
    header()                                                     # primary HDU (no data)
    cards = header()
    kv = {}
    for c in cards:
        if "=" in c[:10]:
            k, v = c[:8].strip(), c[10:].split("/")[0].strip().strip("'").strip()
            kv[k] = v
    nrow, rowlen, nf = int(kv["NAXIS2"]), int(kv["NAXIS1"]), int(kv["TFIELDS"])
    names, fmts = [], []
    for i in range(1, nf + 1):
        t = kv[f"TFORM{i}"]
        rep = int(t[:-1]) if len(t) > 1 and t[:-1].isdigit() else 1
        code = t[-1]
        names.append(kv[f"TTYPE{i}"])
        fmts.append(f"S{rep}" if code == "A" else _FMT[code])
    dt = np.dtype(list(zip(names, fmts)))
    assert dt.itemsize == rowlen, (dt.itemsize, rowlen)
    keep = {c: [] for c in WB_COLS}
    done = 0
    while done < nrow:
        k = min(100_000, nrow - done)
        a = np.frombuffer(f.read(k * rowlen), dtype=dt)
        sel = ((a["parallax1"] > 5) & (a["parallax_over_error1"] > 20) & (a["parallax_over_error2"] > 20)
               & (a["ruwe1"] < 1.2) & (a["ruwe2"] < 1.2) & (a["R_chance_align"] < 0.01)
               & (a["sep_AU"] > 200) & (a["sep_AU"] < 30000) & (a["binary_type"] == b"MSMS"))
        for c in WB_COLS:
            keep[c].append(np.array(a[c][sel]).astype(a.dtype[c].newbyteorder("=") if a.dtype[c].kind != "S" else a.dtype[c]))
        done += k
    f.close()
    np.savez_compressed(out_path, **{c: np.concatenate(v) for c, v in keep.items()})
    echo(f"  wide binaries: kept {sum(len(x) for x in keep['sep_AU'])} of {nrow} pairs")


# main-sequence G-band absolute magnitude → mass (approximate, after Pecaut & Mamajek 2013 dwarf sequence)
_MS = np.array([[1.9, 1.75], [2.6, 1.6], [3.4, 1.33], [4.2, 1.1], [4.67, 1.0], [5.7, 0.88], [6.9, 0.73],
                [8.2, 0.57], [9.2, 0.44], [10.3, 0.33], [11.3, 0.23], [12.6, 0.16], [14.0, 0.11], [15.5, 0.09]])


def _mass(MG):
    return np.interp(MG, _MS[:, 0], _MS[:, 1], left=np.nan, right=np.nan)


def wide_binaries(which: str, echo=print) -> dict | None:
    npz = DATA / "wide_binaries_sel.npz"
    if not npz.exists():
        gz = DATA / "elb.fits.gz"
        if not gz.exists():
            dm._get(WIDE, gz, timeout=3600)
        _fits_stream_select(gz, npz, echo)
        gz.unlink(missing_ok=True)                               # 1.4 GB; the selection is all we need
    a = dict(np.load(npz))
    plx = 0.5 * (a["parallax1"] + a["parallax2"])
    M1 = _mass(a["phot_g_mean_mag1"] + 5 * np.log10(a["parallax1"] / 100))
    M2 = _mass(a["phot_g_mean_mag2"] + 5 * np.log10(a["parallax2"] / 100))
    dmu = np.hypot(a["pmra1"] - a["pmra2"], a["pmdec1"] - a["pmdec2"])
    dv = 4.74047 * dmu / plx
    edv = 4.74047 * np.sqrt(a["pmra_error1"] ** 2 + a["pmra_error2"] ** 2 + a["pmdec_error1"] ** 2 + a["pmdec_error2"] ** 2) / plx
    s = a["sep_AU"]
    vc = 29.78 * np.sqrt((M1 + M2) / s)
    vt = dv / vc
    ok = np.isfinite(vt) & (edv < 0.1 * vc) & (vt < 3) & (((a["source_id1"] // 1000003) % 2) == (0 if which == "A" else 1))
    close = ok & (s > 1000) & (s < 2000)
    wide = ok & (s > 5000) & (s < 20000)
    if close.sum() < 30 or wide.sum() < 30:
        return {"close": int(close.sum()), "wide": int(wide.sum()), "ratio": float("nan")}
    rng = np.random.default_rng(5)
    vc_, vw_ = vt[close], vt[wide]
    R = float(np.median(vw_) / np.median(vc_))
    bs = [np.median(rng.choice(vw_, len(vw_))) / np.median(rng.choice(vc_, len(vc_))) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"close": int(close.sum()), "wide": int(wide.sum()), "ratio": R, "ci95": [float(lo), float(hi)],
            "median_vtilde_close": float(np.median(vc_)), "median_vtilde_wide": float(np.median(vw_)),
            "newton": 1.0, "mond_expected": 1.18}


def _wb_verdict(r: dict) -> str:
    if not r or r.get("ratio") != r.get("ratio"):
        return "insufficient"
    lo, hi = r["ci95"]
    if lo <= 1.0 <= hi and hi < 1.18:
        return "newtonian"
    if lo > 1.0 and lo <= 1.18 <= hi:
        return "mond-like"
    return "inconclusive"


# ------------------------------------------------------------------ gate hook
def verify(p: dict) -> tuple[str, dict]:
    t = p["test"]
    if t == "cand-free-ml":
        a0 = p["a0"]
        rep = compare("B", a0)
        ok = _core_verdict(rep["core_vs_cusp"]) == p.get("verdict", "cored")
        return ("verified-numeric" if ok else "refuted"), {"replication": {k: v for k, v in rep.items() if k != "per"}}
    if t == "cand-likelihood":
        rep = compare("B", p["a0"])
        ok = rep["best_lnL"] == p["best_lnL"]
        return ("verified-numeric" if ok else "refuted"), {"replication": {k: v for k, v in rep.items() if k != "per"}}
    if t == "cand-sidm":
        rep = sidm("B")
        ok = (abs(rep["slope"] - p["slope"]) < 2 * math.hypot(rep["slope_se"], p["slope_se"])
              and 0.5 < rep["median_sigma_m"] / p["median_sigma_m"] < 2)
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "cand-fdm":
        rep = fdm("B")
        ok = rep["spirals"]["sigma_from_fdm"] > 3 and rep["mass_ratio"] > 3
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "cand-dwarfs":
        rep = dwarfs("B")
        ok = rep["median_ML"] > 10 and abs(rep["slope_M_vs_r"] - p["slope_M_vs_r"]) < 2 * math.hypot(rep["slope_se"], p["slope_se"])
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "cand-gamma":
        rep = gamma("B")
        ok = (rep["p_excess"] < 0.01) == (p["p_excess"] < 0.01)
        return ("verified-numeric" if ok else "refuted"), {"replication": rep}
    if t == "cand-gd1":
        rep = gd1_gaps("B")
        found = [g["phi1"] for g in rep["gaps"]]
        match = [g["phi1"] for g in p["gaps"] if any(abs(g["phi1"] - f) <= p["bin_deg"] * 1.5 for f in found)]
        ok = len(match) > 0
        return ("verified-numeric" if ok else "refuted"), {"replication": rep, "matched_gaps": match}
    if t == "cand-wide-binaries":
        rep = wide_binaries("B")
        ok = _wb_verdict(rep) == p["verdict"] and p["verdict"] in ("newtonian", "mond-like")
        return ("verified-numeric" if ok else "refuted"), {"replication": rep, "verdict": _wb_verdict(rep)}
    if t == "cand-lz":
        rep = lz_reweight(dm.merger_analysis(1), p["eta"])
        diffs = [abs(rep[k]["rate_ratio"] / p["table"][k]["rate_ratio"] - 1) for k in p["table"] if k in rep]
        ok = max(diffs) < 0.1
        return ("verified-numeric" if ok else "refuted"), {"replication_max_rel_diff": max(diffs), "replication": rep}
    return "refuted", {"reason": f"unknown test {t}"}


# ------------------------------------------------------------------ stage: run each test once, then keep it
def _add(reg, statement, payload, novelty, echo):
    from . import gate
    cid = reg.add("dark-matter", statement, payload, source="dm_tests.py")
    s = gate.check(reg, cid, log=lambda *a: None)
    reg.set_novelty(cid, novelty)
    return cid, s, reg.get(cid)["evidence"]


def run_tests(reg: Registry, st: dict, deadline: float, echo=print):
    done = st.setdefault("done", {}).setdefault("tests", {})
    log = dm.log
    order = ["free-ml", "sidm", "fdm", "dwarfs", "gamma", "gd1", "lz", "wide-binaries"]
    for name in order:
        if name in done or time.time() > deadline - 240:
            continue
        t0 = time.time()
        n_before = len(dm.LOG.read_text().splitlines()) if dm.LOG.exists() else 0
        try:
            if name == "free-ml":
                a0 = _a0_free("A")
                A = compare("A", a0, deadline)
                if A is None:
                    return
                cc = A["core_vs_cusp"]
                verdict = _core_verdict(cc)
                say = {"cored": "cored dark-matter halos still predict outer rotation curves better than cold-dark-matter NFW cusps",
                       "no-preference": "the preference for cored halos over cold-dark-matter NFW cusps disappears",
                       "cusp": "NFW cusps predict outer rotation curves better than cored halos"}[verdict]
                stmt = (f"With each galaxy's stellar mass-to-light ratio fitted (prior 0.5 ± 0.1 dex), {say}: cored wins "
                        f"{cc['cored_wins']:.0%} of {A['galaxies']} galaxies (one-sided Wilcoxon p = {cc['wilcoxon_p']:.2g})")
                pay = {"test": "cand-free-ml", "a0": a0, "verdict": verdict, **{k: v for k, v in A.items() if k != "per"}}
                cid, s, ev = _add(reg, stmt, pay, "KNOWN: the core-cusp problem (Flores & Primack 1994; Moore 1994; de "
                                  "Blok 2010); checked here with free stellar mass-to-light ratios", echo)
                B = ev.get("replication", {})
                vB = _core_verdict(B["core_vs_cusp"]) if B.get("core_vs_cusp") else "?"
                robust = ("robust: cored halos still win" if verdict == vB == "cored" else
                          f"halves disagree ({verdict} vs {vB}) — the cored preference is not robust to free Υ"
                          if verdict != vB else f"both halves: {verdict}")
                log(f"FINDING ({s}): with free stellar mass-to-light ratios ({verdict}), cored halos beat NFW cusps in "
                    f"{cc['cored_wins']:.0%} of galaxies (half A, p = {cc['wilcoxon_p']:.2g}); replication half B: "
                    f"{B.get('core_vs_cusp', {}).get('cored_wins', float('nan')):.0%} (p = "
                    f"{B.get('core_vs_cusp', {}).get('wilcoxon_p', float('nan')):.2g}); median fitted Υdisk = "
                    f"{A['median_ups']:.2f} [{cid}] — {robust}", echo)
                # 9. likelihood comparison on the same fits
                stmt2 = (f"Held-out likelihood comparison (free Υ): the best model by total held-out likelihood is "
                         f"{A['best_lnL']} (galaxy votes favour {A['best_votes']}, median χ²/N favours {A['best_median']}; "
                         f"totals are dominated by a few badly fitted galaxies)")
                pay2 = {"test": "cand-likelihood", "a0": a0, **{k: v for k, v in A.items() if k != "per"}}
                cid2, s2, ev2 = _add(reg, stmt2, pay2, "method: held-out predictive likelihood per galaxy (standard "
                                     "practice, e.g. Katz et al. 2017; Li et al. 2020 for SPARC)", echo)
                B2 = ev2.get("replication", {})
                log(f"RESULT ({s2}): held-out likelihood (free Υ) — half A: total lnL " +
                    ", ".join(f"{k.split(' (')[0].split(' —')[0]} {v:.0f}" for k, v in A["total_lnL"].items()) +
                    "; votes " + ", ".join(f"{k.split(' (')[0].split(' —')[0]} {v}" for k, v in A["votes"].items()) +
                    f"; half B best by lnL {B2.get('best_lnL')}, by votes {B2.get('best_votes')} [{cid2}]", echo)
                if B2:
                    Bfull = compare("B", a0)
                    zr = zhao_recheck(Bfull)
                    log(f"RECHECK: Euresis Zhao (3.09,1.94,0.18) shape with free Υ on half B — median χ²/N "
                        f"{zr['median_new']:.3f} vs pseudo-isothermal {zr['median_iso']:.3f}, wins {zr['wins']:.0%}, "
                        f"one-sided Wilcoxon p = {zr['wilcoxon_p']:.3g}", echo)
                    done["zhao-free-ml"] = zr
                done[name] = {"A": pay, "B": B, "likelihood_B": B2}
            elif name == "sidm":
                A = sidm("A")
                stmt = (f"If galaxy cores are made by dark-matter self-interactions, SPARC rotation curves imply "
                        f"σ/m ≈ {A['median_sigma_m']:.2g} cm²/g (median, 16–84%: {A['p16_84'][0]:.2g}–{A['p16_84'][1]:.2g}) "
                        f"at ⟨v⟩ ≈ {A['median_vmean']:.0f} km/s, scaling as v^{A['slope']:.2f}±{A['slope_se']:.2f}")
                cid, s, ev = _add(reg, stmt, {"test": "cand-sidm", **A},
                                  "KNOWN METHOD: Kaplinghat, Tulin & Yu 2016 (PRL 116, 041302) found σ/m ~ 0.5–5 cm²/g "
                                  "for dwarfs and LSBs, falling at cluster velocities; assumes cores are not made by "
                                  "baryonic feedback", echo)
                B = ev.get("replication", {})
                log(f"RESULT ({s}): self-interacting dark matter — σ/m ≈ {A['median_sigma_m']:.2g} cm²/g at ⟨v⟩ ≈ "
                    f"{A['median_vmean']:.0f} km/s, slope {A['slope']:.2f}±{A['slope_se']:.2f} ({A['galaxies']} galaxies, half A); "
                    f"half B: {B.get('median_sigma_m', float('nan')):.2g} cm²/g, slope {B.get('slope', float('nan')):.2f}"
                    f"±{B.get('slope_se', float('nan')):.2f} [{cid}] — KNOWN METHOD (Kaplinghat+2016)", echo)
                done[name] = {"A": A, "B": B}
            elif name == "fdm":
                A = fdm("A")
                s_ = A["spirals"]
                stmt = (f"Fuzzy dark matter test: spiral-galaxy core radii scale with halo mass as M^{s_['slope_rc_vs_M']:.2f}"
                        f"±{s_['slope_se']:.2f}, not M^-1/3 as the soliton core-halo relation predicts "
                        f"({s_['sigma_from_fdm']:.1f}σ), and the implied particle mass differs between dwarfs "
                        f"(m ≈ {A['dwarfs']['median_m22']:.2g}e-22 eV) and spirals (m ≈ {s_['median_m22']:.2g}e-22 eV) "
                        f"by ×{A['mass_ratio']:.0f}")
                cid, s, ev = _add(reg, stmt, {"test": "cand-fdm", **A},
                                  "KNOWN TENSION: Bar et al. 2018 (PRD 98, 083027), Robles et al. 2019, Safarzadeh & "
                                  "Spergel 2020 — simple soliton-only estimates; feedback and the outer NFW envelope "
                                  "are ignored", echo)
                B = ev.get("replication", {})
                log(f"RESULT ({s}): fuzzy dark matter — core radius ∝ M^{s_['slope_rc_vs_M']:.2f}±{s_['slope_se']:.2f} "
                    f"(soliton predicts −0.33; {s_['sigma_from_fdm']:.1f}σ off); particle mass from dwarfs "
                    f"{A['dwarfs']['median_m22']:.2g} vs spirals {s_['median_m22']:.2g} ×1e-22 eV (half A); half B ratio "
                    f"×{B.get('mass_ratio', float('nan')):.0f}, {B.get('spirals', {}).get('sigma_from_fdm', float('nan')):.1f}σ "
                    f"[{cid}] — KNOWN TENSION", echo)
                done[name] = {"A": A, "B": B}
            elif name == "dwarfs":
                A = dwarfs("A")
                stmt = (f"Milky Way dwarf spheroidals are dark-matter dominated: median dynamical mass-to-light ratio "
                        f"within the half-light radius = {A['median_ML']:.0f} ({A['frac_ML_over_10']:.0%} above 10); "
                        f"M(r1/2) ∝ r1/2^{A['slope_M_vs_r']:.2f}±{A['slope_se']:.2f}")
                cid, s, ev = _add(reg, stmt, {"test": "cand-dwarfs", **A},
                                  "KNOWN: Mateo 1998; Walker et al. 2009 (M ∝ r^~2, a common mass profile); Wolf et al. "
                                  "2010 estimator", echo)
                B = ev.get("replication", {})
                log(f"FINDING ({s}): dwarf galaxies — median M/L within r1/2 = {A['median_ML']:.0f}, M ∝ r^"
                    f"{A['slope_M_vs_r']:.2f}±{A['slope_se']:.2f} ({A['dwarfs']} dwarfs, half A); half B: M/L "
                    f"{B.get('median_ML', float('nan')):.0f}, slope {B.get('slope_M_vs_r', float('nan')):.2f} [{cid}] — KNOWN", echo)
                done[name] = {"A": A, "B": B}
            elif name == "gamma":
                A = gamma("A")
                stmt = (f"Fermi-LAT 4FGL-DR4: {A['observed']} catalogued gamma-ray sources lie within {A['radius_deg']}° of "
                        f"{A['dwarfs']} Milky Way dwarf galaxies vs {A['expected']} expected by chance "
                        f"(p = {A['p_excess']:.2g}) — {'an excess' if A['p_excess'] < 0.01 else 'no excess'} from dark-matter annihilation")
                cid, s, ev = _add(reg, stmt, {"test": "cand-gamma", **A},
                                  "KNOWN: Fermi-LAT dwarf stacking finds no significant annihilation signal (Ackermann "
                                  "et al. 2015; McDaniel et al. 2024); this is a catalogue-coincidence check, not a "
                                  "photon-level analysis", echo)
                B = ev.get("replication", {})
                log(f"RESULT ({s}): gamma rays at dwarfs — {A['observed']} sources vs {A['expected']} expected (p = "
                    f"{A['p_excess']:.2g}, half A); half B: {B.get('observed')} vs {B.get('expected')} (p = "
                    f"{B.get('p_excess', float('nan')):.2g}) [{cid}] — KNOWN (no signal)", echo)
                done[name] = {"A": A, "B": B}
            elif name == "gd1":
                A = gd1_gaps("A")
                stmt = (f"GD-1 stellar stream (Gaia members): underdense gaps at φ1 ≈ "
                        + (", ".join(f"{g['phi1']:.0f}°" for g in A["gaps"]) or "none") +
                        f" in the discovery half of {A['stars']} member stars")
                cid, s, ev = _add(reg, stmt, {"test": "cand-gd1", **A},
                                  "KNOWN: GD-1 gaps and spur (Price-Whelan & Bonaca 2018; Bonaca et al. 2019), possibly "
                                  "from a dark subhalo encounter; gaps alone do not fix the dark-matter type", echo)
                B = ev.get("replication", {})
                log(f"RESULT ({s}): GD-1 gaps (half A) at φ1 = " + (", ".join(f"{g['phi1']:.0f}°" for g in A["gaps"]) or "none")
                    + "; half B at " + (", ".join(f"{g['phi1']:.0f}°" for g in B.get("gaps", [])) or "none")
                    + f"; matched: {', '.join(f'{g:.0f}°' for g in ev.get('matched_gaps', [])) or 'none'} [{cid}] — KNOWN", echo)
                done[name] = {"A": A, "B": B}
            elif name == "lz":
                deb = st["done"].get("merger")
                if not deb:
                    continue
                eta = 0.2
                A = lz_reweight(deb, eta)
                pick = {k: v for k, v in A.items() if k in ("9", "11", "16", "21", "30", "40", "100", "1000")}
                stmt = ("LZ 2024 spin-independent WIMP limit re-weighted for the Gaia-measured collision debris (η = 0.2 of "
                        "local dark matter): limit changes by " + ", ".join(f"{k} GeV ×{1 / v['rate_ratio']:.2f}" for k, v in pick.items()))
                cid, s, ev = _add(reg, stmt, {"test": "cand-lz", "eta": eta, "table": A},
                                  "method known (Evans, O'Hare & McCabe 2019; Buch, Fan & Leung 2020); LZ curve and "
                                  "efficiency from HEPData (ins2841863); debris velocities from this run's Gaia DR3 fit", echo)
                log(f"RESULT ({s}): LZ 2024 limit with the collision debris (η = 0.2) — " + ", ".join(
                    f"{k} GeV: {v['lz_limit']:.2g} → {v['reweighted_limit']:.2g} cm²" for k, v in pick.items())
                    + f"; replication half max difference {ev.get('replication_max_rel_diff', float('nan')):.1%} [{cid}]", echo)
                done[name] = {"eta": eta, "table": A}
            elif name == "wide-binaries":
                A = wide_binaries("A", echo)
                v = _wb_verdict(A)
                stmt = (f"Gaia wide binaries: median scaled velocity ṽ at 5–20 kAU (low acceleration) over 1–2 kAU "
                        f"(Newtonian regime) = {A.get('ratio', float('nan')):.3f} (95% CI {A.get('ci95', [0, 0])[0]:.3f}–"
                        f"{A.get('ci95', [0, 0])[1]:.3f}); Newton predicts 1.00, MOND ≈ 1.18 → {v}")
                cid, s, ev = _add(reg, stmt, {"test": "cand-wide-binaries", "verdict": v, **A},
                                  "KNOWN QUESTION, contested: Chae 2023/2024 (MOND-like boost) vs Banik et al. 2024 and "
                                  "Cookson 2024 (Newtonian); this is a simple median-ratio version", echo)
                B = ev.get("replication", {})
                log(f"RESULT ({s}): wide binaries — ratio {A.get('ratio', float('nan')):.3f} (CI {A.get('ci95', [0, 0])[0]:.3f}–"
                    f"{A.get('ci95', [0, 0])[1]:.3f}; {A.get('close')} close, {A.get('wide')} wide pairs, half A) → {v}; "
                    f"half B {B.get('ratio', float('nan')):.3f} → {ev.get('verdict')} [{cid}] — KNOWN QUESTION", echo)
                done[name] = {"A": A, "B": B, "verdict": v}
            if isinstance(done.get(name), dict):
                new = [l[2:] for l in dm.LOG.read_text().splitlines()[n_before:] if l.startswith("- ")]
                done[name]["lines"] = new
                done[name]["line"] = " | ".join(new)
            echo(f"  test {name}: {time.time() - t0:.0f} s")
        except Exception as e:
            log(f"test {name} failed: {type(e).__name__}: {str(e)[:200]} — will retry next slice", echo)
        dm.save_state(st)
