# Dark matter — what Euresis has found so far

_Updated 2027-01-02 10:10 UTC. Full log: `space/dark_matter_log.md`._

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

## What each kind of dark matter predicts — tested on held-out data

- **free-ml**: FINDING (refuted): with free stellar mass-to-light ratios (no-preference), cored halos beat NFW cusps in 52% of galaxies (half A, p = 0.48); replication half B: 65% (p = 0.014); median fitted Υdisk = 0.50 [dar-3c25a3dcb69b] — halves disagree (no-preference vs cored) — the cored preference is not robust to free Υ
- **free-ml**: RESULT (verified-numeric): held-out likelihood (free Υ) — half A: total lnL NFW -7142, Burkert -4856, pseudo-isothermal -4813, Zhao -3825, MOND / RAR -3711; votes NFW 20, Burkert 16, pseudo-isothermal 3, Zhao 9, MOND / RAR 14; half B best by lnL MOND / RAR (no dark matter), by votes Burkert (cored) [dar-3c7d6b1e702a]
- **free-ml**: RECHECK: Euresis Zhao (3.09,1.94,0.18) shape with free Υ on half B — median χ²/N 2.055 vs pseudo-isothermal 2.554, wins 70%, one-sided Wilcoxon p = 0.00181
- **sidm**: RESULT (verified-numeric): self-interacting dark matter — σ/m ≈ 0.12 cm²/g at ⟨v⟩ ≈ 198 km/s, slope -0.99±0.45 (59 galaxies, half A); half B: 0.071 cm²/g, slope -0.94±0.43 [dar-c7fa77f07d3d] — KNOWN METHOD (Kaplinghat+2016)
- **fdm**: RESULT (verified-numeric): fuzzy dark matter — core radius ∝ M^0.19±0.08 (soliton predicts −0.33; 6.8σ off); particle mass from dwarfs 4.7 vs spirals 0.092 ×1e-22 eV (half A); half B ratio ×260, 6.9σ [dar-4ce3237664ef] — KNOWN TENSION
- **dwarfs**: FINDING (verified-numeric): dwarf galaxies — median M/L within r1/2 = 204, M ∝ r^1.45±0.25 (18 dwarfs, half A); half B: M/L 402, slope 1.35 [dar-93810d1c9c8c] — KNOWN
- **gamma**: RESULT (verified-numeric): gamma rays at dwarfs — 2 sources vs 2.39 expected (p = 0.69, half A); half B: 1 vs 3.08 (p = 0.95) [dar-77a9b8d94b09] — KNOWN (no signal)
- **gd1**: RESULT (verified-numeric): GD-1 gaps (half A) at φ1 = -19°; half B at -41°, -21°; matched: -19° [dar-6d0a4e7ecdd1] — KNOWN
- **lz**: RESULT (verified-numeric): LZ 2024 limit with the collision debris (η = 0.2) — 9 GeV: 1e-46 → 1.3e-46 cm², 11 GeV: 2.8e-47 → 3.4e-47 cm², 16 GeV: 6e-48 → 7e-48 cm², 21 GeV: 3.3e-48 → 3.7e-48 cm², 40 GeV: 2.1e-48 → 2.1e-48 cm²; replication half max difference 0.3% [dar-c98c51c74ec8]
- **wide-binaries**: RESULT (verified-numeric): wide binaries — ratio 1.023 (CI 0.964–1.120; 2614 close, 752 wide pairs, half A) → newtonian; half B 1.035 → newtonian [dar-7e714f539fe3] — KNOWN QUESTION

What Euresis is thinking and asking for: `space/dark_matter_thinking.md`.

## Open search: 32529 halo shapes tried

| shape | ρ(x) | median outer χ²/N (A) | passes A |
|---|---|---|---|
| Zhao (α,β,γ)=(5.6,1.62,0.02) with cut-off at 12.8 r_s | `x**(-0.02)*(1+x**5.6)**((0.02-1.62)/5.6)*exp(-x/12.8)` | 1.19 | yes |
| model: Fuzzy Dark Matter with Exponential Decay #20630 | `1/(x**2 + exp(-x**2) + 1.2)` | 1.23 | yes |
| model: Self-Interacting Halo #16036 | `1/(x**2 + exp(-x**2) + 0.3)` | 1.23 | yes |
| Zhao (α,β,γ)=(4.24,1.71,0.0) with cut-off at 25.0 r_s | `x**(-0.0)*(1+x**4.24)**((0.0-1.71)/4.24)*exp(-x/25.0)` | 1.27 | yes |
| Zhao (α,β,γ)=(4.6,1.95,0.01) | `x**(-0.01)*(1+x**4.6)**((0.01-1.95)/4.6)` | 1.27 | yes |
| Zhao (α,β,γ)=(5.66,1.69,0.03) with cut-off at 12.9 r_s | `x**(-0.03)*(1+x**5.66)**((0.03-1.69)/5.66)*exp(-x/12.9)` | 1.27 | yes |
| Zhao (α,β,γ)=(5.37,1.66,0.08) with cut-off at 11.5 r_s | `x**(-0.08)*(1+x**5.37)**((0.08-1.66)/5.37)*exp(-x/11.5)` | 1.27 | yes |
| Zhao (α,β,γ)=(3.76,1.93,0.03) | `x**(-0.03)*(1+x**3.76)**((0.03-1.93)/3.76)` | 1.28 | yes |
| Zhao (α,β,γ)=(4.95,1.71,0.02) with cut-off at 23.4 r_s | `x**(-0.02)*(1+x**4.95)**((0.02-1.71)/4.95)*exp(-x/23.4)` | 1.28 | yes |
| Zhao (α,β,γ)=(4.19,1.95,0.05) | `x**(-0.05)*(1+x**4.19)**((0.05-1.95)/4.19)` | 1.30 | yes |
| Zhao (α,β,γ)=(5.73,1.73,0.05) with cut-off at 23.7 r_s | `x**(-0.05)*(1+x**5.73)**((0.05-1.73)/5.73)*exp(-x/23.7)` | 1.30 | yes |
| Zhao (α,β,γ)=(5.88,1.74,0.04) with cut-off at 26.9 r_s | `x**(-0.04)*(1+x**5.88)**((0.04-1.74)/5.88)*exp(-x/26.9)` | 1.31 | yes |
| Zhao (α,β,γ)=(4.76,1.83,0.07) with cut-off at 23.6 r_s | `x**(-0.07)*(1+x**4.76)**((0.07-1.83)/4.76)*exp(-x/23.6)` | 1.31 | yes |
| Zhao (α,β,γ)=(4.61,1.92,0.0) | `x**(-0.0)*(1+x**4.61)**((0.0-1.92)/4.61)` | 1.32 | yes |
| Zhao (α,β,γ)=(3.54,1.99,0.04) | `x**(-0.04)*(1+x**3.54)**((0.04-1.99)/3.54)` | 1.32 | yes |

