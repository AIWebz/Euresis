# Dark matter — what Euresis has found so far

_Updated 2026-12-27 13:40 UTC. Full log: `space/dark_matter_log.md`._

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

## Open search: 2048 halo shapes tried

| shape | ρ(x) | median outer χ²/N (A) | passes A |
|---|---|---|---|
| Zhao (α,β,γ)=(4.6,1.95,0.01) | `x**(-0.01)*(1+x**4.6)**((0.01-1.95)/4.6)` | 1.27 | yes |
| Zhao (α,β,γ)=(4.95,1.71,0.02) with cut-off at 23.4 r_s | `x**(-0.02)*(1+x**4.95)**((0.02-1.71)/4.95)*exp(-x/23.4)` | 1.28 | yes |
| Zhao (α,β,γ)=(4.81,1.8,0.03) with cut-off at 11.0 r_s | `x**(-0.03)*(1+x**4.81)**((0.03-1.8)/4.81)*exp(-x/11.0)` | 1.36 | yes |
| model: Fuzzy Wave Halo #361 | `1/(x**2 + sqrt(1 + x**4))` | 1.36 | yes |
| Zhao (α,β,γ)=(3.65,2.03,0.05) | `x**(-0.05)*(1+x**3.65)**((0.05-2.03)/3.65)` | 1.38 | yes |
| Zhao (α,β,γ)=(3.37,2.29,0.01) | `x**(-0.01)*(1+x**3.37)**((0.01-2.29)/3.37)` | 1.38 | yes |
| Zhao (α,β,γ)=(3,2,0) | `x**(-0)*(1+x**3)**((0-2)/3)` | 1.40 | yes |
| Zhao (α,β,γ)=(3,2.5,0) | `x**(-0)*(1+x**3)**((0-2.5)/3)` | 1.41 | no |
| model: Baryonic Feedback Halo | `1/(x**2 + exp(-x**2))` | 1.42 | yes |
| model: Warm Dark Matter Halo #214 | `1/(x**2 + x**4 + 1) ** 0.5` | 1.43 | yes |
| model: Fuzzy Dark Matter Wave #265 | `1/(x**2 + exp(-x**2) + log(1 + x**2))` | 1.47 | yes |
| model: Warm-Interacting Halo #447 | `1/(x**2 + x**3 + 1) ** 0.75` | 1.47 | yes |
| model: Baryonic-Feedback Halo #205 | `1/(x**2 + x**3 + 1) ** 0.8` | 1.48 | yes |
| model: Baryonic Feedback Halo #330 | `1/(1+x**2.3)` | 1.48 | yes |
| Zhao (α,β,γ)=(4.49,2.04,0.17) | `x**(-0.17)*(1+x**4.49)**((0.17-2.04)/4.49)` | 1.49 | yes |

