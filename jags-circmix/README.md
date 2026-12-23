# `jags-circmix`: Exact 1-D Circular Wrapped-Normal & Variable-Precision Mixture Module for JAGS

Lightweight custom JAGS 4.x module implementing:

1. **`dcircmix`** — Exact analytically marginalized fixed-precision wrapped-Normal + continuous Uniform mixture on arbitrary period $P > 0$:
   $$f(y \mid \boldsymbol{\mu}, \sigma, \mathbf{w}, p_{\text{guess}}, P) = \frac{1}{Z}\left[\sum_{m=1}^{M} w_m \, f_{\text{WN}}(y \mid \mu_m, \sigma, P) + p_{\text{guess}} \frac{1}{P}\right], \qquad Z = p_{\text{guess}} + \sum_{m=1}^{M} w_m.$$
2. **`dcircmix_vp`** — Exact analytically marginalized **Variable-Precision** (van den Berg et al., 2012, 2014) circular mixture, where trial/item encoding precision $J = 1/\sigma_t^2 \sim \operatorname{Gamma}(\text{mean} = 1/\sigma^2, \text{scale} = \tau)$ is integrated out in closed form to an exact wrapped Student-$t$ mixture with scale $\sigma$ and degrees of freedom $\nu = 2/(\sigma^2 \tau)$:
   $$f_{\text{VP}}(y \mid \boldsymbol{\mu}, \sigma, \tau, \mathbf{w}, p_{\text{guess}}, P) = \frac{1}{Z}\left[\sum_{m=1}^{M} w_m \, f_{\text{Wt}}(y \mid \mu_m, \sigma, \nu, P) + p_{\text{guess}} \frac{1}{P}\right], \qquad \nu = \frac{2}{\sigma^2 \tau}.$$
   At $\tau = 0$ ($\nu \to \infty$), `dcircmix_vp` collapses **identically** to fixed-precision `dcircmix`.

## Features

* **Machine-precision wrapped Normal (`< 1e-15`) and wrapped Student-$t$ (`< 1e-12`)**:
  * `dcircmix` switches smoothly between the spatial wrap sum ($\sigma / P \le 0.4$) and Jacobi $\vartheta_3$ Fourier dual series ($\sigma / P > 0.4$).
  * `dcircmix_vp` switches smoothly across the full $(\sigma/P, \nu)$ plane between the spatial sum + Euler–Maclaurin tail correction ($\min(\sigma/P, \sqrt{\nu}\sigma/P) \le 0.30$), the Fourier Bessel-$K$ dual series ($\nu \le 100$), and convex saddlepoint quadrature ($\nu > 100$), hoisting all component-independent constants across all $M$ mixture components.
* **Exact $1/P$ uniform guessing & exact normalization on $[0, P)$ or $[a, b)$**: integrates to $1$ over one period — JAGS `"deviance"`, `rjags::dic.samples()`, and posterior predictive draws `yP[t] ~ dcircmix(...)` / `dcircmix_vp(...)` operate directly on the true circular domain with zero ones-trick constants.
* **Zero weights allowed**: unused swap slots can carry weight `0` directly.
* **Sparse trial-level graph updates**: marginalizing $J$ inside C++ avoids trial-level latent variables, keeping JAGS graph size compact and slice updates fast.

## JAGS Distribution Signatures

### Fixed Precision (`dcircmix`)
* **5-argument form (domain $[0, P)$ — e.g., orientation on $[0, \pi)$)**:
  ```bugs
  y[t] ~ dcircmix(mu_vec[1:M], sigma, w_vec[1:M], p_guess, pi)
  ```
* **6-argument form (domain $[a, b)$ with period $P = b - a$ — e.g., color on $[-\pi, \pi)$)**:
  ```bugs
  y[t] ~ dcircmix(mu_vec[1:M], sigma, w_vec[1:M], p_guess, -pi, pi)
  ```

### Variable Precision (`dcircmix_vp`)
* **6-argument form (domain $[0, P)$)**:
  ```bugs
  y[t] ~ dcircmix_vp(mu_vec[1:M], sigma, tau, w_vec[1:M], p_guess, pi)
  ```
* **7-argument form (domain $[a, b)$ with period $P = b - a$)**:
  ```bugs
  y[t] ~ dcircmix_vp(mu_vec[1:M], sigma, tau, w_vec[1:M], p_guess, -pi, pi)
  ```
* Set `tau = 0` for fixed precision (exact `dcircmix` limit); set `p_guess = 0` for No-Guess models; set non-target weights to `0` (or pass scalar `mu[s[t]]` and `w = 1`) for No-Swap models.

## Build & Test

```bash
cd jags-circmix
make clean && make
make test
```

Load locally in R without `sudo` (loads both `dcircmix` and `dcircmix_vp`):

```r
rjags::load.module("circmix", path = here::here("jags-circmix"))
```
