# NS_E2 Masked-Gabor Orientation Working Memory Analysis (`dcircmix` / `dcircmix_vp`)

Self-contained replication of the NS Bayesian Thurstonian representational geometry and mixture modeling pipeline (`jags-circmix`: `dcircmix` and `dcircmix_vp`) on **NS_E2** — orientation working memory with **masked Gabor gratings** designed to remove visual aftereffects and bring low-set-size performance off ceiling.

## Dataset Overview

* **Design**: 5 participants (`BB`, `EM`, `MB`, `NS`, `WN`) × 5 sessions (`S1`–`S5`) × 600 trials = **15,000 total trials** (3,000 trials per participant; 500 trials/set-size per participant; **2,500 pooled trials per set size** across Set Sizes 1–6):
  * `BB`: 3,000 trials (500/SS) — CircSD SS1 = `9.55°`, SS6 = `48.1°`
  * `EM`: 3,000 trials (500/SS) — CircSD SS1 = `9.42°`, SS6 = `41.9°`
  * `MB`: 3,000 trials (500/SS) — CircSD SS1 = `7.32°`, SS6 = `42.3°`
  * `NS`: 3,000 trials (500/SS) — CircSD SS1 = `10.30°`, SS6 = `59.8°`
  * `WN`: 3,000 trials (500/SS) — CircSD SS1 = `5.03°`, SS6 = `31.4°`
* **Stimulus space**: Oriented Gabor gratings on $[0, \pi)$ radians ($[0^\circ, 180^\circ)$), cardinal axes at $0^\circ$ and $90^\circ$, discretized into $N = 72$ physical orientation bins ($2.5^\circ$ resolution, reflection anchor $q_{\text{idx}} = 19 \equiv 45^\circ$; `min_bin >= 24` per participant and `min_bin >= 20` per pooled set size).
* **Data loader safeguard**: `dcircmix/scripts/factorial_2x2x2_helpers.R` identifies participants strictly from CSV filename prefixes (`BB`, `EM`, `MB`, `NS`, `WN`) and assigns canonical IDs `1..5` (independent of CSV column 1).

## Analyses & Reports (60 Cached MCMC Fits)

All models use the local compiled C++ JAGS 4.x module **`jags-circmix/circmix.so`** (`dcircmix` fixed-precision wrapped-Normal + exact $1/\pi$ uniform guess; `dcircmix_vp` analytically marginalized Gamma-precision wrapped Student-$t$ + exact $1/\pi$ uniform guess), with SHA-256 hash-verified `.rds` caches in `dcircmix/outputs/mcmc/`:

1. **Per-Participant $2 \times 2 \times 2$ Factorial Comparison** (`Precision [EP vs. VP shared tau]` $\times$ `Swaps [No-Swap vs. Swap]` $\times$ `Guessing [No-Guess vs. Guess]`):
   * **40 per-participant fits** (`5 subjects × 8 models`, `CFG_BYSS`: $4 \times [1{,}000 + 3{,}000 + 2{,}000 \times 5] = 8{,}000$ draws each; all converged with $\max\hat{R} \le 1.021$, $\min\text{ESS} \ge 352$) + **8 pooled fits** (`CFG_POOLED`: $4 \times [1{,}000 + 3{,}000 + 2{,}500 \times 6] = 10{,}000$ draws each; all converged with $\max\hat{R} \le 1.028$, $\min\text{ESS} \ge 222$).
   * **Report**: `dcircmix/outputs/knits/memoryReproductionNSE2_2x2x2_per_participant_comparison.html`
   * **Tables & Figures**: `dcircmix/outputs/{tables,figures}/factorial_2x2x2_per_participant/`
2. **Pooled By-Set-Size `VP / Swap / Guess` Representational Geometry Comparison (Set Sizes 1–6)**:
   * **6 By-Set-Size `VP / Swap / Guess` fits** + **6 By-Set-Size `EP / Swap / Guess` benchmarks** (2,500 trials/SS; `CFG_BYSS`), compared against `Pooled: VP / Swap / Guess` and `Pooled: EP / Swap / Guess`. All `SS1`–`SS5` VP fits converged cleanly across every parameter including all 71 bins ($\max\hat{R} \le 1.027$); at `SS6`, 3/71 bins show localized bimodality (worst `mu[28]`, $\hat{R} = 1.180$; scalar worst `omega[7]`, $\hat{R} = 1.066$).
   * **Report**: `dcircmix/outputs/knits/memoryReproductionNSE2_VP_by_setsize_geometry.html`
   * **Tables & Figures**: `dcircmix/outputs/{tables,figures}/vp_by_setsize_geometry/`

## Key Findings (Full 15,000-Trial Dataset)

### 1. Per-Participant 2 × 2 × 2 Factorial Comparison
* **Variable Precision (`VP`) dominates Fixed Precision (`EP`) within subjects (`5/5` winners are VP)**: Summed across the 5 independent subjects, all 4 VP models outrank all 4 EP models, with `VP - EP = +105.19 ± 14.76` ($z = +7.15$, `5/5` positive, `3/5` individually $z \ge 2.0$: `WN` `+73.5`, `MB` `+19.0`, `EM` `+7.9`) under `Swap / Guess` (108.9% of the pooled `+96.58 ± 14.80` VP advantage) and `+115.90 ± 16.03` ($z = +7.23$) under `No-Swap / Guess`.
* **Uniform guessing disappears under VP**: Under fixed precision (`EP`), guessing is decisive in `5/5` subjects (`+503.3`, $z = +9.09$ with swaps; `+1259.1`, $z = +18.1$ without). Once VP is included, uniform guessing adds zero reliable out-of-sample predictive power in any participant (`0/5` with $z > 2$; group sum `+5.36 ± 7.99`, $z = +0.67$ under `VP / Swap`; `−1.17 ± 6.71`, $z = −0.17$ under `VP / No-Swap`).
* **Swaps are driven exclusively by `NS`**: `NS` exhibits a massive swap effect (`+75.5 ± 12.0`, $z = +6.29$ under `VP / Guess`; SS6 `pSwap = 0.630 [0.523, 0.720]`), making `VP / Swap / Guess` the group-summed winner (`ELPD = −6520.93`, `+1168.78` over pooled), whereas `BB`, `EM`, `MB`, and `WN` show zero evidence for swaps (`ΔELPD ∈ [−1.1, +0.4]`).
* **Individual winners**: `BB` (`VP / No-Swap / Guess`), `EM` (`VP / Swap / Guess`), `MB` (`VP / No-Swap / No-Guess`), `NS` (`VP / Swap / Guess`), `WN` (`VP / Swap / No-Guess`).
* **Individual geometry splits into two bias phenotypes**: Cardinal repulsion in `EM` (`a4 = +4.66° [+3.78°, +5.51°]`), `NS` (`+3.95° [+3.07°, +4.89°]`), and `BB` (`+2.77° [+1.75°, +3.76°]`), contrasted with credible **cardinal attraction** in `MB` (`−2.95° [−3.70°, −2.21°]`) and `WN` (`−1.07° [−1.45°, −0.67°]`).

### 2. Representational Geometry Across Set Size (Pooled `VP / Swap / Guess`)
* **Shared geometry wins unanimously across all 6 set sizes**: `Pooled: VP / Swap / Guess` (`ELPD = −7689.70`, `p_LOO = 90.0`) strongly beats `By-Set-Size: VP / Swap / Guess` (`−7844.54`, `ΔELPD = −154.83 ± 24.84`, $z = −6.23$, `p_LOO = 551.5`), winning at every single set size 1–6 (including SS6: `−27.97 ± 13.11`, $z = −2.13$).
* **Geometry changes opposite to NS E1's load-amplified oblique clustering**:
  * **SS1 baseline** shows modest cardinal repulsion / oblique clustering ($a_4 = +1.66^\circ\;[+1.19^\circ, +2.12^\circ]$, $C_4 = +0.061\;[+0.044, +0.078]$, mean distance to oblique $= 21.30^\circ$, cardinal slope $= 1.25$).
  * **Immediate low-load drop (`SS1 -> SS2`)**: Where all 72 bins are tightly constrained ($\max\hat{R} = 1.007$), $a_4$ drops to `−0.26°` ($\Delta_{\text{SS2}-\text{SS1}} = -1.92^\circ\;[-2.85^\circ, -1.04^\circ]$, $P(\text{inc}) = 0.000$) and $C_4$ drops to `−0.016` ($\Delta = -0.077$, $P = 0.000$).
  * **Full SS1 → SS6 trend**: Oblique clustering $C_4$ decreases and reverses sign (`+0.061 -> −0.104`, slope = `−0.026/item [−0.039, −0.012]`, $P(\text{slope} > 0) = 0.000$) and mean distance to oblique increases past uniform (`21.30° -> 24.40°`, $P = 1.000$), while symmetric `a4` remains flat across SS2–SS6 (slope = `+0.017°/item`, $P = 0.514$).
  * **High-load non-uniform guessing audit (Part 6)**: At SS4–SS6, empirical responses peak asymmetrically around `0°/180°` with a trough at `90°`, driven by non-uniform high-load large-error ($|\text{error}| > 45^\circ$) responding in `NS` (`60.5%` in `[150°, 30°)`, `0.5%` in `[60°, 90°)`, Rayleigh $R = 0.529$), `BB` (`50.0%`), and `MB` (`41.6%`), which the uniform-$1/\pi$-guess model absorbs into unconstrained $\mu_j^{(5)}, \mu_j^{(6)}$ bins.

## Reproducing the Analyses

```bash
# Fit any missing cached models (4-core lanes)
Rscript dcircmix/scripts/fit_2x2x2_per_participant.R all
Rscript dcircmix/scripts/fit_2x2x2_factorial_models.R all
Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --family both --setsizes 1,2,3,4,5,6

# Re-knit HTML reports from cached chains
RSTUDIO_PANDOC="/Applications/RStudio.app/Contents/Resources/app/quarto/bin/tools/aarch64" \
  Rscript -e 'rmarkdown::render("dcircmix/scripts/memoryReproductionNSE2_2x2x2_per_participant_comparison.Rmd", output_dir = "dcircmix/outputs/knits", envir = new.env(parent = globalenv()))'
RSTUDIO_PANDOC="/Applications/RStudio.app/Contents/Resources/app/quarto/bin/tools/aarch64" \
  Rscript -e 'rmarkdown::render("dcircmix/scripts/memoryReproductionNSE2_VP_by_setsize_geometry.Rmd", output_dir = "dcircmix/outputs/knits", envir = new.env(parent = globalenv()))'
```
