"""Worked problems written by code, for Euresis-Brain's reasoning curriculum.

Each problem is generated with random numbers and wording, solved exactly in Python, and written out as
``Question: … / Work: … / Answer: …`` so the brain learns to show its steps and end with a checkable answer. Nothing
here comes from another model; every answer is computed.
"""
from __future__ import annotations

import math
import random

G_KPC = 4.30091e-6           # kpc (km/s)^2 / Msun
G_SI = 6.674e-11
MSUN = 1.989e30
KPC = 3.0857e19
PC_CM = 3.0857e18
GYR = 3.156e16
H = 6.62607e-34
EV_KG = 1.78266e-36
C = 2.998e8


def f(x: float, sig=4) -> str:
    if x == 0:
        return "0"
    if isinstance(x, int) or (abs(x) < 1e6 and float(x).is_integer() and abs(x) >= 1):
        return str(int(x))
    if 1e-3 <= abs(x) < 1e5:
        return f"{x:.{sig}g}"
    m, e = f"{x:.{sig - 1}e}".split("e")
    return f"{m}e{int(e)}"


def pick(r, *opts):
    return r.choice(opts)


# ------------------------------------------------------------------ problem makers: each returns (question, work, answer)
def mass_slope(r):
    a = round(r.uniform(0.3, 3.0), 2)
    p = (a - 1) / 2
    return (f"A galaxy's enclosed mass grows as M(<r) ∝ r^{a}. How does its circular speed scale with radius? Give p in v ∝ r^p.",
            f"v^2 = G M(<r) / r ∝ r^{a} / r = r^{f(a - 1)}. So v ∝ r^({f(a - 1)}/2).", f(p))


def zhao_slope(r):
    al, be, ga = round(r.uniform(0.5, 5), 2), round(r.uniform(2, 4), 2), round(r.uniform(0, 1.5), 2)
    x = pick(r, 0.5, 1, 2, 3)
    s = -ga - (be - ga) * x ** al / (1 + x ** al)
    return (f"A halo has the Zhao profile rho(x) = x^(-{ga}) (1 + x^{al})^(-({be} - {ga})/{al}). What is its logarithmic "
            f"slope d ln(rho)/d ln(x) at x = {x}?",
            f"d ln(rho)/d ln(x) = -gamma - (beta - gamma) x^alpha / (1 + x^alpha). With x^alpha = {f(x ** al)}: "
            f"-{ga} - {f(be - ga)} × {f(x ** al)}/{f(1 + x ** al)} = {f(s)}.", f(s))


def nfw(r):
    x = pick(r, 0.1, 0.5, 1, 2, 5, 10)
    s = -1 - 2 * x / (1 + x)
    return (f"What is the logarithmic slope of the NFW profile rho ∝ 1/[x (1 + x)^2] at x = r/r_s = {x}?",
            f"d ln(rho)/d ln(x) = -1 - 2x/(1 + x) = -1 - 2 × {x}/{f(1 + x)} = {f(s)}.", f(s))


def core_speed(r):
    rho = pick(r, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    rk = pick(r, 0.5, 1, 2, 3)
    m = 4 / 3 * math.pi * rho * 1e9 * rk ** 3
    v = math.sqrt(G_KPC * m / rk)
    return (f"A dark-matter core has constant density {rho} solar masses per cubic parsec. What is the circular speed at "
            f"r = {rk} kpc, in km/s? (G = 4.30e-6 kpc (km/s)^2 / Msun)",
            f"{rho} Msun/pc^3 = {f(rho * 1e9)} Msun/kpc^3. M(<r) = (4/3) pi rho r^3 = {f(m)} Msun. "
            f"v = sqrt(G M / r) = sqrt(4.30e-6 × {f(m)} / {rk}) = {f(v)} km/s.", f(v))


def kepler(r):
    m = pick(r, 1e9, 5e9, 1e10, 5e10, 1e11, 1e12)
    rk = pick(r, 5, 10, 20, 50, 100)
    v = math.sqrt(G_KPC * m / rk)
    return (f"All the mass of a galaxy, {f(m)} solar masses, lies inside {rk} kpc. What circular speed does a star at "
            f"{rk} kpc have, in km/s?",
            f"v = sqrt(G M / r) = sqrt(4.30e-6 × {f(m)} / {rk}) = {f(v)} km/s.", f(v))


def enclosed(r):
    v, rk = pick(r, 50, 100, 150, 200, 220, 250), pick(r, 2, 5, 8, 10, 20, 30)
    m = v * v * rk / G_KPC
    return (f"A rotation curve shows v = {v} km/s at r = {rk} kpc. How much mass lies inside that radius, in solar masses?",
            f"M = v^2 r / G = {v}^2 × {rk} / 4.30e-6 = {f(m)} Msun.", f(m))


def mond(r):
    m = pick(r, 1e8, 1e9, 1e10, 5e10, 1e11)
    v = (G_SI * m * MSUN * 1.2e-10) ** 0.25 / 1e3
    return (f"In deep MOND, v^4 = G M a0. For a baryonic mass of {f(m)} solar masses and a0 = 1.2e-10 m/s^2, what is the "
            f"flat rotation speed in km/s?",
            f"G M a0 = 6.674e-11 × {f(m * MSUN)} kg × 1.2e-10 = {f(G_SI * m * MSUN * 1.2e-10)} m^4/s^4. "
            f"Fourth root: {f(v * 1e3)} m/s = {f(v)} km/s.", f(v))


def scatter(r):
    sig, rho, v, t = pick(r, 0.1, 0.5, 1, 2, 5), pick(r, 0.01, 0.05, 0.1, 0.5), pick(r, 10, 50, 100, 300), pick(r, 1, 5, 10)
    rho_cgs = rho * 1.989e33 / PC_CM ** 3
    n = sig * rho_cgs * v * 1e5 * t * GYR / 1e6 * 1e6
    return (f"Dark matter has self-interaction cross-section per mass {sig} cm^2/g, density {rho} Msun/pc^3 and relative "
            f"speed {v} km/s. How many times does a particle scatter in {t} billion years?",
            f"rate = (sigma/m) rho v. rho = {rho} × 1.989e33 g / (3.086e18 cm)^3 = {f(rho_cgs)} g/cm^3; v = {f(v * 1e5)} cm/s. "
            f"Scatterings = {sig} × {f(rho_cgs)} × {f(v * 1e5)} × {f(t * GYR)} s = {f(n)}.", f(n))


def de_broglie(r):
    mev = pick(r, 1e-23, 1e-22, 1e-21, 1e-20)
    v = pick(r, 10, 50, 100, 200)
    lam = H / (mev * EV_KG * v * 1e3) / KPC
    return (f"What is the de Broglie wavelength, in kpc, of a dark-matter particle with mass {f(mev)} eV/c^2 moving at {v} km/s?",
            f"m = {f(mev)} × 1.783e-36 kg = {f(mev * EV_KG)} kg. lambda = h/(m v) = 6.626e-34 / ({f(mev * EV_KG)} × {f(v * 1e3)}) "
            f"= {f(lam * KPC)} m = {f(lam)} kpc.", f(lam))


def bonferroni(r):
    n, a = r.randint(5, 400), pick(r, 0.05, 0.01)
    return (f"{n} hypotheses are each tested once. With a Bonferroni correction at overall level {a}, what p-value must a "
            f"single test beat?", f"Divide the level by the number of tests: {a}/{n} = {f(a / n)}.", f(a / n))


def significant(r):
    p, n = pick(r, 0.0001, 0.0003, 0.001, 0.004, 0.02, 0.2), r.randint(10, 300)
    thr = 0.05 / n
    ok = p < thr
    return (f"A halo shape gives p = {p} on held-out galaxies. It is one of {n} shapes tried, so the threshold is 0.05/{n}. "
            f"Is it significant? Answer yes or no.",
            f"Threshold = 0.05/{n} = {f(thr)}. p = {p} is {'below' if ok else 'above'} it.", "yes" if ok else "no")


def winrate(r):
    n = r.randint(20, 120)
    w = r.randint(0, n)
    return (f"A new halo model fits {w} of {n} held-out galaxies better than the standard model. What fraction does it win, "
            f"and is that more than half? Answer the fraction.",
            f"{w}/{n} = {f(w / n)}, which is {'more' if w / n > 0.5 else 'not more'} than one half.", f(w / n))


def units(r):
    k = r.randrange(5)
    if k == 0:
        x = pick(r, 1, 8, 50, 100)
        return (f"How many metres are {x} kpc?", f"1 kpc = 3.086e19 m, so {x} kpc = {f(x * KPC)} m.", f(x * KPC))
    if k == 1:
        x = pick(r, 1e6, 1e9, 1e12)
        return (f"How many kilograms are {f(x)} solar masses?", f"1 Msun = 1.989e30 kg, so {f(x * MSUN)} kg.", f(x * MSUN))
    if k == 2:
        x = pick(r, 0.5, 1, 13.8)
        return (f"How many seconds are {x} billion years?", f"1 Gyr = 3.156e16 s, so {x} Gyr = {f(x * GYR)} s.", f(x * GYR))
    if k == 3:
        v, rk = pick(r, 100, 200, 250), pick(r, 8, 10, 20)
        t = 2 * math.pi * rk * KPC / (v * 1e3) / GYR * 1e3
        return (f"How long does one orbit take at {rk} kpc and {v} km/s, in millions of years?",
                f"T = 2 pi r / v = 2 pi × {f(rk * KPC)} m / {f(v * 1e3)} m/s = {f(t * GYR / 1e3)} s = {f(t)} Myr.", f(t))
    m, rk = pick(r, 1e11, 1e12), pick(r, 10, 50, 100)
    ve = math.sqrt(2 * G_KPC * m / rk)
    return (f"What is the escape speed at {rk} kpc from a point mass of {f(m)} solar masses, in km/s?",
            f"v_esc = sqrt(2 G M / r) = sqrt(2 × 4.30e-6 × {f(m)} / {rk}) = {f(ve)} km/s.", f(ve))


def arithmetic(r):
    k = r.randrange(6)
    a, b = r.randint(2, 999), r.randint(2, 999)
    if k == 0:
        return (f"What is {a} × {b}?", f"{a} × {b} = {a * b}.", str(a * b))
    if k == 1:
        return (f"What is {a} + {b} - {b // 3}?", f"{a} + {b} = {a + b}; minus {b // 3} gives {a + b - b // 3}.", str(a + b - b // 3))
    if k == 2:
        e = r.randint(2, 5)
        a = r.randint(2, 12)
        return (f"What is {a}^{e}?", f"{a}^{e} = {a ** e}.", str(a ** e))
    if k == 3:
        x = pick(r, 10, 100, 1000, 1e6, 0.01)
        return (f"What is log10({f(x)})?", f"{f(x)} = 10^{f(math.log10(x))}.", f(math.log10(x)))
    if k == 4:
        return (f"What is {a}/{b} as a decimal?", f"{a}/{b} = {f(a / b)}.", f(a / b))
    return (f"What is the square root of {a * a}?", f"{a} × {a} = {a * a}, so the root is {a}.", str(a))


def algebra(r):
    a, b, c = r.randint(2, 12), r.randint(-20, 20), r.randint(-50, 50)
    x = (c - b) / a
    return (f"Solve for x: {a}x + {b} = {c}.", f"{a}x = {c} - ({b}) = {c - b}; x = {c - b}/{a} = {f(x)}.", f(x))


def derivative(r):
    a, n = r.randint(1, 9), r.randint(2, 6)
    x = r.randint(1, 4)
    d = a * n * x ** (n - 1)
    return (f"What is the derivative of {a}x^{n} at x = {x}?", f"d/dx {a}x^{n} = {a * n}x^{n - 1}; at x = {x}: {a * n} × {x ** (n - 1)} = {d}.", str(d))


def logic(r):
    A, B = pick(r, ("galaxies in list A", "galaxies in list B"), ("dwarf galaxies", "galaxies with cores"),
                ("tested shapes", "published shapes"), ("WIMP models", "particle models"))
    k = r.randrange(3)
    if k == 0:
        return (f"All {A} are {B}. Some objects are not {B}. Must some of those objects be outside the {A}? Answer yes or no.",
                f"Anything that is not {B} cannot be one of the {A}, since all {A} are {B}.", "yes")
    if k == 1:
        return (f"All {A} are {B}. Is every one of the {B} also one of the {A}? Answer yes or no.",
                f"'All {A} are {B}' says nothing about {B} that are not {A}.", "no")
    return (f"No {A} are {B}. Some {B} are bright. Must some bright things be outside the {A}? Answer yes or no.",
            f"The bright {B} cannot be {A}, because no {A} are {B}.", "yes")


FACTS = [
    ("What is a density cusp?", "Density rising steeply toward the centre of a halo, like rho ∝ 1/r in the NFW profile.", "a central density spike"),
    ("What is a density core?", "Density that is flat (constant) near the centre of a halo.", "a flat central density"),
    ("Which kind of dark matter makes cores by itself: cold collisionless or self-interacting?", "Self-interactions move heat inward and flatten the centre; collisionless cold dark matter alone makes cusps.", "self-interacting"),
    ("Can supernova feedback turn a cusp into a core?", "Yes, repeated gas blow-outs shake the potential; it works best in galaxies of about 1e10-1e11 solar masses.", "yes"),
    ("Does MOND need dark-matter particles in galaxies?", "No, MOND changes the force law instead of adding unseen mass; it is a competing explanation.", "no"),
    ("Which counts against MOND: Newtonian wide binaries at very low acceleration, or flat rotation curves?", "MOND predicts boosted orbits at accelerations below a0, so Newtonian wide binaries count against it.", "Newtonian wide binaries"),
    ("What is the Gaia-Sausage-Enceladus?", "Debris of a dwarf galaxy that merged with the Milky Way about 8-11 billion years ago; its stars move on very radial orbits.", "an ancient merger"),
    ("What does a radial velocity anisotropy beta near 1 mean?", "Stars move mostly in and out along radial orbits, as merger debris does.", "radial orbits"),
    ("Why test a model on a held-out half of the data?", "A model tuned on the same data can look good by chance; a held-out half checks it on data it never saw.", "to avoid fooling ourselves"),
    ("What is the Bullet Cluster evidence?", "The mass seen through lensing is offset from the hot gas, which holds most of the normal matter, so most mass is not normal matter.", "mass offset from gas"),
    ("What does fuzzy dark matter predict in dwarf galaxies?", "A solitonic core about the size of the de Broglie wavelength, so dwarfs have cores.", "solitonic cores"),
    ("What does warm dark matter suppress?", "Small structures: fewer small satellite galaxies and subhalos below a mass set by the particle's free-streaming.", "small-scale structure"),
]


def concept(r):
    q, w, a = r.choice(FACTS)
    return (pick(r, q, "Briefly: " + q[0].lower() + q[1:], q.replace("?", ", in a few words?")), w, a)


MAKERS = [mass_slope, zhao_slope, nfw, core_speed, kepler, enclosed, mond, scatter, de_broglie, bonferroni, significant,
          winrate, units, arithmetic, arithmetic, algebra, derivative, logic, concept]


def generate(n: int, seed=0) -> list[str]:
    r = random.Random(seed)
    out = []
    for _ in range(n):
        q, w, a = r.choice(MAKERS)(r)
        out.append(f"Question: {q}\nWork: {w}\nAnswer: {a}")
    return out


if __name__ == "__main__":
    for d in generate(12, seed=1):
        print(d, end="\n\n")
