# Dark matter — what Euresis has found so far

_Updated 2026-12-27 06:32 UTC. Full log: `space/dark_matter_log.md`._

## Halo models, tested by predicting the outer 30% of each rotation curve

| model | median outer χ²/N (discovery half) | (replication half) | wins (A) |
|---|---|---|---|
| NFW (cold dark matter cusp) | 2.57 | 2.79 | 20 |
| Burkert (cored) | 2.40 | 2.86 | 17 |
| pseudo-isothermal (cored) | 1.87 | 1.88 | 10 |
| RAR / MOND | 7.12 | 8.08 | 15 |

Global MOND/RAR constant a0 = 1.16e-10 m/s² (literature: 1.2e-10).

**Halo surface density**: log10(ρ0·r0) = 2.23 ± 0.28 dex Msun/pc² (56 galaxies); slope vs log L = 0.143 (95% CI 0.099…0.190).

## The collision (Gaia-Sausage-Enceladus) in Gaia DR3

10898 local halo stars; radial debris component = 61%, β = 0.86, σ(R, φ, z) = 165/44/75 km/s.

**What it means for dark-matter detectors** (xenon, >1 keV, rate relative to the Standard Halo Model, if a fraction η of local dark matter moves like the debris):

| η | 5 GeV | 10 GeV | 20 GeV | 50 GeV | 100 GeV | 1000 GeV |
|---|---|---|---|---|---|---|
| 0.1 | ×0.90 | ×0.96 | ×0.99 | ×1.01 | ×1.01 | ×1.00 |
| 0.2 | ×0.81 | ×0.92 | ×0.98 | ×1.02 | ×1.03 | ×1.01 |
| 0.3 | ×0.71 | ×0.87 | ×0.98 | ×1.03 | ×1.04 | ×1.01 |

## Open search: 197 halo shapes tried

| shape | ρ(x) | median outer χ²/N (A) | passes A |
|---|---|---|---|
| Zhao (α,β,γ)=(3,2.5,0) | `x**(-0)*(1+x**3)**((0-2.5)/3)` | 1.41 | no |
| model: Baryonic Feedback Halo | `1/(x**2 + exp(-x**2))` | 1.42 | yes |
| model: Baryonic-Feedback Halo #185 | `1/(x**2 + x**2.5 + 1)` | 1.49 | yes |
| Zhao (α,β,γ)=(2,2.5,0) | `x**(-0)*(1+x**2)**((0-2.5)/2)` | 1.51 | yes |
| model: Fuzzy-Wave Halo #193 | `1/(x**2 + 0.5*x**3 + 2)` | 1.76 | no |
| model: Fuzzy-Wave Halo #161 | `1/(1+x**2.5)` | 1.79 | no |
| model: Warm-Interacting Halo #46 | `1/(x**2 + exp(-x) + log(1 + x))` | 1.80 | no |
| model: Fuzzy-Wave Halo #167 | `1/(x**2 + sqrt(x) + 1.2)` | 1.82 | no |
| model: Fuzzy-Feedback Halo #22 | `1/(x**2 + (1+x)**(1.2))` | 1.82 | no |
| model: Warm Dark Matter Halo | `1/(x**2 + 0.75*x**3 + 1.2)` | 1.84 | no |
| model: Self-Interacting Halo #184 | `1/(x**2 + x**1.3 + 1)` | 1.85 | no |
| model: Fuzzy-Wave Halo | `1/(x**2 + sqrt(x) + 1)` | 1.86 | no |
| model: Warm-Interacting Halo #1 | `1/(x**2 + x**0.5 + 1)` | 1.86 | no |
| model: Baryonic-Feedback Halo #134 | `1/(x**2 + 1.4*x + 1.0)` | 1.87 | no |
| model: Fuzzy-Wave Halo #191 | `1/(x**2 + x**3 + 0.8)` | 1.88 | no |

