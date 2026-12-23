#!/usr/bin/env Rscript
# Comprehensive test suite for the jags-circmix module (dcircmix).

suppressPackageStartupMessages({
  library(rjags)
  library(coda)
})

mod_dir <- normalizePath(".", mustWork = TRUE)
load.module("circmix", path = mod_dir)
load.module("dic")

# High-precision R reference for exact wrapped-Normal + uniform mixture log-density
r_log_wrapnorm <- function(y, mu, sigma, period) {
  d <- (y - mu) - period * round((y - mu) / period)
  s <- sigma / period
  if (s <= 0.4) {
    ks <- -12:12
    z  <- -0.5 * ((d + ks * period) / sigma)^2
    zm <- max(z)
    -0.5 * log(2 * pi) - log(sigma) + zm + log(sum(exp(z - zm)))
  } else {
    ns <- 1:20
    alpha <- 2 * pi^2 * s^2
    phi   <- 2 * pi * d / period
    -log(period) + log(1 + 2 * sum(exp(-alpha * ns^2) * cos(ns * phi)))
  }
}

r_log_circmix <- function(y, mu_vec, sigma, w_vec, p_guess, period) {
  Z <- p_guess + sum(w_vec)
  lterms <- numeric(0)
  for (m in seq_along(mu_vec)) {
    if (w_vec[m] > 0) {
      lterms <- c(lterms, log(w_vec[m] / Z) + r_log_wrapnorm(y, mu_vec[m], sigma, period))
    }
  }
  if (p_guess > 0) {
    lterms <- c(lterms, log(p_guess / Z) - log(period))
  }
  mmax <- max(lterms)
  mmax + log(sum(exp(lterms - mmax)))
}

# Helper to query exact JAGS dcircmix log-density via JAGS deviance on fixed parameters
jags_dcircmix_logdens <- function(y_vec, mu_vec, sigma, w_vec, p_guess,
                                  period = NULL, lower = NULL, upper = NULL) {
  M <- length(mu_vec)
  N <- length(y_vec)
  if (!is.null(period)) {
    call_str <- if (M == 1L) {
      "y[i] ~ dcircmix(mu[1], sigma, w[1], p_guess, period)"
    } else {
      sprintf("y[i] ~ dcircmix(mu[1:%d], sigma, w[1:%d], p_guess, period)", M, M)
    }
    dat <- list(y = y_vec, mu = mu_vec, sigma = sigma, w = w_vec,
                p_guess = p_guess, period = period, N = N)
  } else {
    call_str <- if (M == 1L) {
      "y[i] ~ dcircmix(mu[1], sigma, w[1], p_guess, lower, upper)"
    } else {
      sprintf("y[i] ~ dcircmix(mu[1:%d], sigma, w[1:%d], p_guess, lower, upper)", M, M)
    }
    dat <- list(y = y_vec, mu = mu_vec, sigma = sigma, w = w_vec,
                p_guess = p_guess, lower = lower, upper = upper, N = N)
  }
  # Dummy unobserved parameter so jags.model compiles cleanly and deviance is queryable
  m_txt <- sprintf("
    model {
      dummy ~ dnorm(0, 1)
      for (i in 1:N) {
        %s
      }
    }
  ", call_str)
  jm <- jags.model(textConnection(m_txt), data = dat, n.chains = 1, n.adapt = 0, quiet = TRUE)
  s  <- coda.samples(jm, "deviance", n.iter = 1, progress.bar = "none")
  -0.5 * as.numeric(s[[1]][1, "deviance"])
}

cat("=== Test 1: Exact log-density match across regimes, domains, & edge cases ===\n")
y_ori <- c(0.0, 0.25, 1.1, pi / 2, 2.7, pi)
y_col <- c(-pi, -2.1, -0.3, 0.0, 1.4, pi)

cases <- list(
  list(name = "SS1 target-only (M=1, p_guess=0, [0,pi))",
       y = y_ori, mu = c(0.8), sigma = 0.15, w = c(1.0), pg = 0.0, P = pi, lo = NULL, hi = NULL),
  list(name = "SS1 tiny sigma=0.01 (underflow stress)",
       y = y_ori, mu = c(0.8), sigma = 0.01, w = c(1.0), pg = 0.0, P = pi, lo = NULL, hi = NULL),
  list(name = "SS6 Swap+Guess with zero-padded weights",
       y = y_ori, mu = c(0.4, 1.2, 2.5, 0.0, 0.0, 0.0), sigma = 0.22,
       w = c(0.70, 0.15, 0.05, 0.0, 0.0, 0.0), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "Pure Uniform Guess (w=0, p_guess=1)",
       y = y_ori, mu = c(0.4, 1.2), sigma = 0.2, w = c(0.0, 0.0), pg = 1.0, P = pi, lo = NULL, hi = NULL),
  list(name = "Crossover s=0.3999 (spatial branch)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.3999 * pi, w = c(0.6, 0.3), pg = 0.1, P = pi, lo = NULL, hi = NULL),
  list(name = "Crossover s=0.4001 (Jacobi theta branch)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.4001 * pi, w = c(0.6, 0.3), pg = 0.1, P = pi, lo = NULL, hi = NULL),
  list(name = "Huge sigma=3*pi (near-uniform limit)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 3.0 * pi, w = c(0.7, 0.2), pg = 0.1, P = pi, lo = NULL, hi = NULL),
  list(name = "6-arg color domain [-pi, pi), P=2*pi",
       y = y_col, mu = c(-2.5, 0.2, 2.9), sigma = 0.35, w = c(0.65, 0.15, 0.05), pg = 0.15,
       P = NULL, lo = -pi, hi = pi)
)

for (tc in cases) {
  P_eff <- if (!is.null(tc$P)) tc$P else (tc$hi - tc$lo)
  ll_jags <- jags_dcircmix_logdens(tc$y, tc$mu, tc$sigma, tc$w, tc$pg,
                                   period = tc$P, lower = tc$lo, upper = tc$hi)
  ll_ref  <- sum(vapply(tc$y, function(yv) r_log_circmix(yv, tc$mu, tc$sigma, tc$w, tc$pg, P_eff), numeric(1L)))
  err     <- abs(ll_jags - ll_ref)
  cat(sprintf("  %-44s  JAGS=%11.5f  Ref=%11.5f  |diff|=%.2e\n", tc$name, ll_jags, ll_ref, err))
  # CODA prints deviance to ~6 significant digits (tolerance 1e-3 relative or 1e-4 abs)
  stopifnot(err <= max(1e-3, 1e-5 * abs(ll_ref)))
}

# Direct crossover smoothness check across s = 0.4
ll_lo <- jags_dcircmix_logdens(y_ori, c(0.5, 2.1), 0.399999 * pi, c(0.6, 0.3), 0.1, period = pi)
ll_hi <- jags_dcircmix_logdens(y_ori, c(0.5, 2.1), 0.400001 * pi, c(0.6, 0.3), 0.1, period = pi)
cat(sprintf("  Crossover continuity check (s=0.399999 vs 0.400001): |diff| = %.2e\n", abs(ll_lo - ll_hi)))
stopifnot(abs(ll_lo - ll_hi) < 1e-4)

cat("\n=== Test 2: Exact normalization (integral over 1 period == 1.0) ===\n")
n_grid <- 200L
dx_ori <- pi / n_grid
grid_ori <- seq(0.5 * dx_ori, pi - 0.5 * dx_ori, length.out = n_grid)
dens_ori <- vapply(grid_ori, function(yv) {
  exp(jags_dcircmix_logdens(yv, c(0.05, 1.8, 3.05), 0.25, c(0.55, 0.20, 0.10), 0.15, period = pi))
}, numeric(1L))
int_ori <- sum(dens_ori) * dx_ori
cat(sprintf("  Midpoint integral on [0, pi) (N=%d): %.8f (|err| = %.2e)\n", n_grid, int_ori, abs(int_ori - 1)))
stopifnot(abs(int_ori - 1.0) < 1e-4)

dx_col <- (2 * pi) / n_grid
grid_col <- seq(-pi + 0.5 * dx_col, pi - 0.5 * dx_col, length.out = n_grid)
dens_col <- vapply(grid_col, function(yv) {
  exp(jags_dcircmix_logdens(yv, c(-3.0, 0.5, 2.9), 0.45, c(0.6, 0.2, 0.1), 0.1, lower = -pi, upper = pi))
}, numeric(1L))
int_col <- sum(dens_col) * dx_col
cat(sprintf("  Midpoint integral on [-pi, pi) (N=%d): %.8f (|err| = %.2e)\n", n_grid, int_col, abs(int_col - 1)))
stopifnot(abs(int_col - 1.0) < 1e-4)

cat("\n=== Test 3: randomSample() bounds & KS test against exact mixture CDF ===\n")
# Test 5-arg [0, pi) and 6-arg [-pi, pi) predictive sampling inside JAGS
m_sim <- "
model {
  for (i in 1:N) {
    y_ori[i] ~ dcircmix(mu_o[1:3], sig_o, w_o[1:3], pg_o, pi_val)
    y_col[i] ~ dcircmix(mu_c[1:2], sig_c, w_c[1:2], pg_c, neg_pi, pi_val)
  }
}
"
dat_sim <- list(
  N = 5000L, pi_val = pi, neg_pi = -pi,
  mu_o = c(0.15, 1.6, 3.0), sig_o = 0.22, w_o = c(0.60, 0.15, 0.10), pg_o = 0.15,
  mu_c = c(-2.9, 0.8),      sig_c = 0.40, w_c = c(0.70, 0.15),       pg_c = 0.15
)
jm_sim <- jags.model(textConnection(m_sim), data = dat_sim, n.chains = 1, n.adapt = 0, quiet = TRUE)
s_sim  <- coda.samples(jm_sim, c("y_ori", "y_col"), n.iter = 1, progress.bar = "none")
vec_all <- as.numeric(s_sim[[1]][1, ])
nms     <- colnames(s_sim[[1]])
ys_ori  <- vec_all[grep("^y_ori\\[", nms)]
ys_col  <- vec_all[grep("^y_col\\[", nms)]

stopifnot(all(ys_ori >= 0 & ys_ori < pi))
stopifnot(all(ys_col >= -pi & ys_col < pi))

# Compare against independent R draws via 2-sample KS test
set.seed(999)
r_draw_mix <- function(n, mu_v, sig, w_v, pg, lo, P) {
  probs <- c(w_v, pg); probs <- probs / sum(probs)
  comp <- sample.int(length(probs), n, replace = TRUE, prob = probs)
  out <- numeric(n)
  is_g <- (comp == length(probs))
  out[is_g]  <- lo + P * runif(sum(is_g))
  out[!is_g] <- lo + ((mu_v[comp[!is_g]] + rnorm(sum(!is_g), 0, sig) - lo) %% P)
  out
}
ks_o <- suppressWarnings(ks.test(ys_ori, r_draw_mix(50000, dat_sim$mu_o, dat_sim$sig_o, dat_sim$w_o, dat_sim$pg_o, 0, pi)))
ks_c <- suppressWarnings(ks.test(ys_col, r_draw_mix(50000, dat_sim$mu_c, dat_sim$sig_c, dat_sim$w_c, dat_sim$pg_c, -pi, 2*pi)))
cat(sprintf("  5-arg [0, pi)  sample range=[%.4f, %.4f], KS D=%.4f (p=%.3f)\n", min(ys_ori), max(ys_ori), ks_o$statistic, ks_o$p.value))
cat(sprintf("  6-arg [-pi,pi) sample range=[%.4f, %.4f], KS D=%.4f (p=%.3f)\n", min(ys_col), max(ys_col), ks_c$statistic, ks_c$p.value))
stopifnot(ks_o$p.value > 0.01 && ks_c$p.value > 0.01)

cat("\n=== Test 4: Pooled single-loop recovery & native rjags::dic.samples() ===\n")
set.seed(2026)
nStim <- 24L
muTruth <- seq(0, pi, length.out = nStim + 1L)[-(nStim + 1L)]
q_idx   <- 7L
# Simulate 1,200 trials across Set Sizes 1..6 (200/SS) with known parameters
N_tot <- 1200L
ss_vec <- rep(1:6, each = 200L)
s_mat  <- matrix(1L, N_tot, 6L)
y_vec  <- numeric(N_tot)
sig_true <- c(0.12, 0.18, 0.20, 0.22, 0.24, 0.26)
pg_true  <- c(0.02, 0.05, 0.08, 0.10, 0.12, 0.15)
ps_true  <- c(0.00, 0.03, 0.06, 0.09, 0.12, 0.15)
for (t in seq_len(N_tot)) {
  k <- ss_vec[t]
  s_mat[t, 1:k] <- sample.int(nStim, k, replace = TRUE)
  w_items <- if (k == 1L) (1 - pg_true[1]) else c(1 - pg_true[k] - ps_true[k], rep(ps_true[k] / (k - 1), k - 1))
  y_vec[t] <- r_draw_mix(1L, muTruth[s_mat[t, 1:k]], sig_true[k], w_items, pg_true[k], 0, pi)
}

m_rec <- "
data { pi <- 3.141592653589793 }
model {
  mu[1] <- 0
  for (j in 2:(q_idx - 1)) {
    mu_raw[j] ~ dunif(muTruth[j] - pi/2, muTruth[j] + pi/2)
    mu[j] <- mu_raw[j] - pi * round((mu_raw[j] - pi/2) / pi)
  }
  mu_raw[q_idx] ~ dunif(0, pi/2)
  mu[q_idx] <- mu_raw[q_idx]
  for (j in (q_idx + 1):nStim) {
    mu_raw[j] ~ dunif(muTruth[j] - pi/2, muTruth[j] + pi/2)
    mu[j] <- mu_raw[j] - pi * round((mu_raw[j] - pi/2) / pi)
  }
  for (k in 1:6) { sigma[k] ~ dunif(0.001, pi) }

  pComp1 ~ ddirch(c(1, 1))
  w[1, 1] <- pComp1[1]
  for (m in 2:6) { w[1, m] <- 0 }
  pGuess[1] <- pComp1[2]

  pComp2 ~ ddirch(c(1, 1, 1))
  w[2, 1] <- pComp2[1]
  w[2, 2] <- pComp2[2]
  for (m in 3:6) { w[2, m] <- 0 }
  pGuess[2] <- pComp2[3]

  pComp3 ~ ddirch(c(1, 1, 1))
  wSwap3 ~ ddirch(c(1, 1))
  w[3, 1] <- pComp3[1]
  for (m in 1:2) { w[3, m + 1] <- pComp3[2] * wSwap3[m] }
  for (m in 4:6) { w[3, m] <- 0 }
  pGuess[3] <- pComp3[3]

  pComp4 ~ ddirch(c(1, 1, 1))
  wSwap4 ~ ddirch(c(1, 1, 1))
  w[4, 1] <- pComp4[1]
  for (m in 1:3) { w[4, m + 1] <- pComp4[2] * wSwap4[m] }
  for (m in 5:6) { w[4, m] <- 0 }
  pGuess[4] <- pComp4[3]

  pComp5 ~ ddirch(c(1, 1, 1))
  wSwap5 ~ ddirch(c(1, 1, 1, 1))
  w[5, 1] <- pComp5[1]
  for (m in 1:4) { w[5, m + 1] <- pComp5[2] * wSwap5[m] }
  w[5, 6] <- 0
  pGuess[5] <- pComp5[3]

  pComp6 ~ ddirch(c(1, 1, 1))
  wSwap6 ~ ddirch(c(1, 1, 1, 1, 1))
  w[6, 1] <- pComp6[1]
  for (m in 1:5) { w[6, m + 1] <- pComp6[2] * wSwap6[m] }
  pGuess[6] <- pComp6[3]

  # Single unified trial loop across Set Sizes 1..6 (zero weights handled natively!)
  for (t in 1:N) {
    for (m in 1:6) { mu_t[t, m] <- mu[s[t, m]] }
    y[t] ~ dcircmix(mu_t[t, 1:6], sigma[ss[t]], w[ss[t], 1:6], pGuess[ss[t]], pi)
  }
}
"
inits_rec <- lapply(1:2, function(ch) {
  mr <- rep(NA_real_, nStim); mr[2:nStim] <- muTruth[2:nStim]
  list(mu_raw = mr, sigma = rep(0.25, 6),
       pComp1 = c(0.95, 0.05), pComp2 = c(0.9, 0.05, 0.05),
       pComp3 = c(0.85, 0.07, 0.08), wSwap3 = rep(0.5, 2),
       pComp4 = c(0.8, 0.1, 0.1),    wSwap4 = rep(1/3, 3),
       pComp5 = c(0.75, 0.12, 0.13), wSwap5 = rep(0.25, 4),
       pComp6 = c(0.7, 0.15, 0.15),  wSwap6 = rep(0.2, 5))
})
t0 <- proc.time()
jm_rec <- jags.model(textConnection(m_rec),
                     data = list(N = N_tot, nStim = nStim, muTruth = muTruth, q_idx = q_idx, s = s_mat, ss = ss_vec, y = y_vec),
                     inits = inits_rec, n.chains = 2, n.adapt = 200, quiet = TRUE)
update(jm_rec, 200, progress.bar = "none")
s_rec <- coda.samples(jm_rec, c("sigma", "pGuess", "deviance"), n.iter = 200, progress.bar = "none")
ds_rec <- dic.samples(jm_rec, n.iter = 100, type = "pD", progress.bar = "none")
t1 <- proc.time()
cat(sprintf("  2-chain recovery + dic.samples (N=1200, SS1..6) elapsed: %.2f s\n", (t1 - t0)[3]))
cat("  Sampler types:\n"); print(table(names(list.samplers(jm_rec))))
est <- summary(s_rec)$statistics
cat("  Sigma recovery (true vs est):\n")
for (k in 1:6) cat(sprintf("    SS%d: true=%.3f, est=%.3f (SD=%.3f)\n", k, sig_true[k], est[sprintf("sigma[%d]", k), 1], est[sprintf("sigma[%d]", k), 2]))
cat("  Native Plummer DIC (on exact [0, pi) scale):\n"); print(ds_rec)
stopifnot(all(abs(est[paste0("sigma[", 1:6, "]"), 1] - sig_true) < 0.06))
stopifnot(is.finite(sum(ds_rec$deviance)) && is.finite(sum(ds_rec$penalty)) && sum(ds_rec$penalty) > 0)

# ==============================================================================
# Variable-Precision (`dcircmix_vp`) Comprehensive Verification Suite
# ==============================================================================

# Independent ground-truth wrapped Student-t log-density via exact numerical
# integration / closed-form wrapped Cauchy / high-order Fourier Bessel-K
r_log_wrapt_ref <- function(y, mu, sigma, tau, period) {
  if (tau <= 0.0) return(r_log_wrapnorm(y, mu, sigma, period))
  nu <- 2.0 / (sigma * sigma * tau)
  if (!is.finite(nu) || nu > 1e12) return(r_log_wrapnorm(y, mu, sigma, period))
  d <- (y - mu) - period * round((y - mu) / period)
  u <- d / period
  s <- sigma / period
  # Exact closed-form wrapped Cauchy at nu = 1
  if (abs(nu - 1.0) < 1e-12) {
    rho <- exp(-2.0 * pi * s)
    return(-log(period) + log((1.0 - rho^2) / (1.0 - 2.0 * rho * cos(2.0 * pi * u) + rho^2)))
  }
  a <- sqrt(nu) * s
  # Direct Gamma-precision numerical integral of f_WN(y | mu, 1/sqrt(J), P)
  if (s > 0.25 && a > 0.15 && nu <= 150.0) {
    sm <- 1.0
    al <- 0.5 * nu
    for (n in 1:250) {
      z <- 2.0 * pi * n * a
      bk <- besselK(z, al, expon.scaled = TRUE)
      phi_n <- exp(log(2.0) - lgamma(al) + al * log(0.5 * z) - z + log(bk))
      if (phi_n < 1e-17) break
      sm <- sm + 2.0 * phi_n * cos(2.0 * pi * n * u)
    }
    return(-log(period) + log(sm))
  }
  if (nu > 150.0 && s > 0.25) {
    al <- 0.5 * nu
    wn_u <- function(sv) {
      alpha <- 2.0 * pi^2 * sv^2
      ns <- 1:30
      1.0 + 2.0 * sum(exp(-alpha * ns^2) * cos(2.0 * pi * ns * u))
    }
    log_c <- 0.5 * log(al / (2.0 * pi)) - (1.0 / (12.0 * al)) + (1.0 / (360.0 * al^3))
    w <- min(4.0, 10.0 / sqrt(al))
    integrand <- function(zv) {
      vapply(zv, function(z) {
        gv <- exp(z)
        dens_z <- exp(log_c + al * (z - expm1(z)))
        dens_z * wn_u(s / sqrt(gv))
      }, numeric(1L))
    }
    return(-log(period) + log(integrate(integrand, -w, w, rel.tol = 1e-11, abs.tol = 0)$value))
  }
  K <- 2000L
  ks <- -K:K
  lterms <- dt((u + ks) / s, df = nu, log = TRUE) - log(s)
  ltp <- pt(-(K + 0.5 + u) / s, df = nu, lower.tail = TRUE, log.p = TRUE)
  ltm <- pt(-(K + 0.5 - u) / s, df = nu, lower.tail = TRUE, log.p = TRUE)
  all_lt <- c(lterms, ltp, ltm)
  mx <- max(all_lt)
  -log(period) + mx + log(sum(exp(all_lt - mx)))
}

r_log_circmix_vp <- function(y, mu_vec, sigma, tau, w_vec, p_guess, period) {
  Z <- p_guess + sum(w_vec)
  lterms <- numeric(0)
  for (m in seq_along(mu_vec)) {
    if (w_vec[m] > 0) {
      lterms <- c(lterms, log(w_vec[m] / Z) + r_log_wrapt_ref(y, mu_vec[m], sigma, tau, period))
    }
  }
  if (p_guess > 0) {
    lterms <- c(lterms, log(p_guess / Z) - log(period))
  }
  mmax <- max(lterms)
  mmax + log(sum(exp(lterms - mmax)))
}

jags_dcircmix_vp_logdens <- function(y_vec, mu_vec, sigma, tau, w_vec, p_guess,
                                     period = NULL, lower = NULL, upper = NULL) {
  M <- length(mu_vec)
  N <- length(y_vec)
  if (!is.null(period)) {
    call_str <- if (M == 1L) {
      "y[i] ~ dcircmix_vp(mu[1], sigma, tau, w[1], p_guess, period)"
    } else {
      sprintf("y[i] ~ dcircmix_vp(mu[1:%d], sigma, tau, w[1:%d], p_guess, period)", M, M)
    }
    dat <- list(y = y_vec, mu = mu_vec, sigma = sigma, tau = tau, w = w_vec,
                p_guess = p_guess, period = period, N = N)
  } else {
    call_str <- if (M == 1L) {
      "y[i] ~ dcircmix_vp(mu[1], sigma, tau, w[1], p_guess, lower, upper)"
    } else {
      sprintf("y[i] ~ dcircmix_vp(mu[1:%d], sigma, tau, w[1:%d], p_guess, lower, upper)", M, M)
    }
    dat <- list(y = y_vec, mu = mu_vec, sigma = sigma, tau = tau, w = w_vec,
                p_guess = p_guess, lower = lower, upper = upper, N = N)
  }
  m_txt <- sprintf("
    model {
      dummy ~ dnorm(0, 1)
      for (i in 1:N) {
        %s
      }
    }
  ", call_str)
  jm <- jags.model(textConnection(m_txt), data = dat, n.chains = 1, n.adapt = 0, quiet = TRUE)
  s  <- coda.samples(jm, "deviance", n.iter = 1, progress.bar = "none")
  -0.5 * as.numeric(s[[1]][1, "deviance"])
}

cat("\n=== Test 5: dcircmix_vp exact log-density, wrapped Cauchy, EP limit, & crossovers ===\n")
vp_cases <- list(
  list(name = "VP EP nested limit (tau=0, M=3)",
       y = y_ori, mu = c(0.4, 1.2, 2.5), sigma = 0.22, tau = 0.0,
       w = c(0.70, 0.15, 0.05), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "VP wrapped Cauchy exact (nu=1, [0,pi))",
       y = y_ori, mu = c(0.8), sigma = 0.25, tau = 2.0 / (0.25^2),
       w = c(1.0), pg = 0.0, P = pi, lo = NULL, hi = NULL),
  list(name = "VP wrapped Cauchy exact (nu=1, [-pi,pi))",
       y = y_col, mu = c(-2.2, 0.5), sigma = 0.50, tau = 2.0 / (0.50^2),
       w = c(0.7, 0.2), pg = 0.1, P = NULL, lo = -pi, hi = pi),
  list(name = "VP extreme heavy tail (nu=0.05, spatial+EM)",
       y = y_ori, mu = c(0.3, 1.7, 2.9), sigma = 0.20, tau = 2.0 / (0.20^2 * 0.05),
       w = c(0.6, 0.25, 0.15), pg = 0.0, P = pi, lo = NULL, hi = NULL),
  list(name = "VP realistic NS heavy tail (nu=0.5, SS6)",
       y = y_ori, mu = c(0.4, 1.2, 2.5, 0.0, 0.0, 0.0), sigma = 0.22, tau = 2.0 / (0.22^2 * 0.5),
       w = c(0.70, 0.15, 0.05, 0.0, 0.0, 0.0), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "VP moderate tail (nu=3.0, spatial+EM)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.18, tau = 2.0 / (0.18^2 * 3.0),
       w = c(0.75, 0.15), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "VP Fourier Bessel-K branch (s=0.45, nu=4)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.45 * pi, tau = 2.0 / ((0.45 * pi)^2 * 4.0),
       w = c(0.65, 0.25), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "VP Fourier saddlepoint branch (s=0.45, nu=250)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.45 * pi, tau = 2.0 / ((0.45 * pi)^2 * 250.0),
       w = c(0.65, 0.25), pg = 0.10, P = pi, lo = NULL, hi = NULL),
  list(name = "VP sharp tiny sigma=0.02 (nu=5, underflow test)",
       y = y_ori, mu = c(0.8), sigma = 0.02, tau = 2.0 / (0.02^2 * 5.0),
       w = c(1.0), pg = 0.0, P = pi, lo = NULL, hi = NULL),
  list(name = "VP large nu=1e5 (Stirling + spatial)",
       y = y_ori, mu = c(0.5, 2.1), sigma = 0.20, tau = 2.0 / (0.20^2 * 1e5),
       w = c(0.7, 0.2), pg = 0.1, P = pi, lo = NULL, hi = NULL),
  list(name = "VP 7-arg color [-pi, pi) Fourier branch",
       y = y_col, mu = c(-2.5, 0.2, 2.9), sigma = 0.45 * (2 * pi), tau = 2.0 / ((0.45 * 2 * pi)^2 * 6.0),
       w = c(0.65, 0.15, 0.05), pg = 0.15, P = NULL, lo = -pi, hi = pi)
)

for (tc in vp_cases) {
  P_eff <- if (!is.null(tc$P)) tc$P else (tc$hi - tc$lo)
  ll_jags <- jags_dcircmix_vp_logdens(tc$y, tc$mu, tc$sigma, tc$tau, tc$w, tc$pg,
                                      period = tc$P, lower = tc$lo, upper = tc$hi)
  ll_ref  <- sum(vapply(tc$y, function(yv) r_log_circmix_vp(yv, tc$mu, tc$sigma, tc$tau, tc$w, tc$pg, P_eff), numeric(1L)))
  err     <- abs(ll_jags - ll_ref)
  cat(sprintf("  %-48s JAGS=%10.5f Ref=%10.5f |diff|=%.2e\n", tc$name, ll_jags, ll_ref, err))
  stopifnot(err <= max(1e-3, 1e-5 * abs(ll_ref)))
}

# Exact tau = 0 identity against dcircmix
ll_ep_orig <- jags_dcircmix_logdens(y_ori, c(0.4, 1.2, 2.5), 0.22, c(0.70, 0.15, 0.05), 0.10, period = pi)
ll_vp_zero <- jags_dcircmix_vp_logdens(y_ori, c(0.4, 1.2, 2.5), 0.22, 0.0, c(0.70, 0.15, 0.05), 0.10, period = pi)
cat(sprintf("  Exact EP identity check (dcircmix vs dcircmix_vp tau=0): |diff| = %.2e\n", abs(ll_ep_orig - ll_vp_zero)))
stopifnot(abs(ll_ep_orig - ll_vp_zero) < 1e-10)

# Branch boundary continuity checks
s_b <- 0.30
ll_c1_lo <- jags_dcircmix_vp_logdens(y_ori, c(0.5, 2.1), (s_b - 1e-6) * pi, 2.0 / (((s_b - 1e-6) * pi)^2 * 4.0), c(0.6, 0.3), 0.1, period = pi)
ll_c1_hi <- jags_dcircmix_vp_logdens(y_ori, c(0.5, 2.1), (s_b + 1e-6) * pi, 2.0 / (((s_b + 1e-6) * pi)^2 * 4.0), c(0.6, 0.3), 0.1, period = pi)
cat(sprintf("  Crossover spatial <-> Fourier (s=0.30, nu=4): |diff| = %.2e\n", abs(ll_c1_lo - ll_c1_hi)))
stopifnot(abs(ll_c1_lo - ll_c1_hi) < 1e-4)

ll_c2_lo <- jags_dcircmix_vp_logdens(y_ori, c(0.5, 2.1), 0.45 * pi, 2.0 / ((0.45 * pi)^2 * 99.999), c(0.6, 0.3), 0.1, period = pi)
ll_c2_hi <- jags_dcircmix_vp_logdens(y_ori, c(0.5, 2.1), 0.45 * pi, 2.0 / ((0.45 * pi)^2 * 100.001), c(0.6, 0.3), 0.1, period = pi)
cat(sprintf("  Crossover Bessel-K <-> saddlepoint (nu=100):  |diff| = %.2e\n", abs(ll_c2_lo - ll_c2_hi)))
stopifnot(abs(ll_c2_lo - ll_c2_hi) < 1e-4)

cat("\n=== Test 6: dcircmix_vp exact normalization over 1 period ===\n")
for (nu_t in c(0.3, 4.0)) {
  sig_t <- 0.25
  tau_t <- 2.0 / (sig_t^2 * nu_t)
  dens_vp <- vapply(grid_ori, function(yv) {
    exp(jags_dcircmix_vp_logdens(yv, c(0.05, 1.8, 3.05), sig_t, tau_t, c(0.55, 0.20, 0.10), 0.15, period = pi))
  }, numeric(1L))
  int_vp <- sum(dens_vp) * dx_ori
  cat(sprintf("  [0, pi) midpoint integral (nu=%.1f): %.8f (|err| = %.2e)\n", nu_t, int_vp, abs(int_vp - 1.0)))
  stopifnot(abs(int_vp - 1.0) < 1e-4)
}
dens_vp_col <- vapply(grid_col, function(yv) {
  exp(jags_dcircmix_vp_logdens(yv, c(-3.0, 0.5, 2.9), 0.45, 2.0 / (0.45^2 * 0.8), c(0.6, 0.2, 0.1), 0.1, lower = -pi, upper = pi))
}, numeric(1L))
int_vp_col <- sum(dens_vp_col) * dx_col
cat(sprintf("  [-pi, pi) midpoint integral (nu=0.8): %.8f (|err| = %.2e)\n", int_vp_col, abs(int_vp_col - 1.0)))
stopifnot(abs(int_vp_col - 1.0) < 1e-4)

cat("\n=== Test 7: dcircmix_vp randomSample() KS test against hierarchical Gamma-Normal draws ===\n")
m_sim_vp <- "
model {
  for (i in 1:N) {
    y_ori[i]  ~ dcircmix_vp(mu_o[1:3], sig_o, tau_o, w_o[1:3], pg_o, pi_val)
    y_col[i]  ~ dcircmix_vp(mu_c[1:2], sig_c, tau_c, w_c[1:2], pg_c, neg_pi, pi_val)
    y_tiny[i] ~ dcircmix_vp(mu_o[1], sig_o, tau_tiny, one, zero, pi_val)
  }
}
"
dat_sim_vp <- list(
  N = 5000L, pi_val = pi, neg_pi = -pi, one = 1.0, zero = 0.0,
  mu_o = c(0.15, 1.6, 3.0), sig_o = 0.20, tau_o = 40.0, w_o = c(0.60, 0.15, 0.10), pg_o = 0.15,
  mu_c = c(-2.9, 0.8),      sig_c = 0.40, tau_c = 15.0, w_c = c(0.70, 0.15),       pg_c = 0.15,
  tau_tiny = 2.0 / (0.20^2 * 0.05)  # nu = 0.05 extreme tail stress test
)
jm_sim_vp <- jags.model(
  textConnection(m_sim_vp), data = dat_sim_vp,
  inits = list(.RNG.name = "base::Mersenne-Twister", .RNG.seed = 202607L),
  n.chains = 1, n.adapt = 0, quiet = TRUE
)
s_sim_vp  <- coda.samples(jm_sim_vp, c("y_ori", "y_col", "y_tiny"), n.iter = 1, progress.bar = "none")
vec_vp <- as.numeric(s_sim_vp[[1]][1, ])
nms_vp <- colnames(s_sim_vp[[1]])
ys_vp_o <- vec_vp[grep("^y_ori\\[", nms_vp)]
ys_vp_c <- vec_vp[grep("^y_col\\[", nms_vp)]
ys_vp_t <- vec_vp[grep("^y_tiny\\[", nms_vp)]

stopifnot(all(is.finite(ys_vp_o) & ys_vp_o >= 0 & ys_vp_o < pi))
stopifnot(all(is.finite(ys_vp_c) & ys_vp_c >= -pi & ys_vp_c < pi))
stopifnot(all(is.finite(ys_vp_t) & ys_vp_t >= 0 & ys_vp_t < pi))

r_draw_mix_vp <- function(n, mu_v, sig, tau, w_v, pg, lo, P) {
  probs <- c(w_v, pg); probs <- probs / sum(probs)
  comp <- sample.int(length(probs), n, replace = TRUE, prob = probs)
  out <- numeric(n)
  is_g <- (comp == length(probs))
  out[is_g] <- lo + P * runif(sum(is_g))
  n_m <- sum(!is_g)
  if (n_m > 0) {
    # Draw J ~ Gamma(shape = 1/(sig^2 * tau), scale = tau) directly!
    shape_J <- 1.0 / (sig^2 * tau)
    J_draw  <- rgamma(n_m, shape = shape_J, scale = tau)
    sig_t   <- 1.0 / sqrt(pmax(J_draw, 1e-300))
    eps     <- rnorm(n_m, 0, sig_t)
    big     <- !is.finite(eps) | abs(eps) > 1e9 * P
    y_m     <- numeric(n_m)
    y_m[big]  <- lo + P * runif(sum(big))
    y_m[!big] <- lo + ((mu_v[comp[!is_g]][!big] + eps[!big] - lo) %% P)
    out[!is_g] <- y_m
  }
  out
}

set.seed(1234)
ks_vp_o <- suppressWarnings(ks.test(ys_vp_o, r_draw_mix_vp(50000, dat_sim_vp$mu_o, dat_sim_vp$sig_o, dat_sim_vp$tau_o, dat_sim_vp$w_o, dat_sim_vp$pg_o, 0, pi)))
ks_vp_c <- suppressWarnings(ks.test(ys_vp_c, r_draw_mix_vp(50000, dat_sim_vp$mu_c, dat_sim_vp$sig_c, dat_sim_vp$tau_c, dat_sim_vp$w_c, dat_sim_vp$pg_c, -pi, 2*pi)))
ks_vp_t <- suppressWarnings(ks.test(ys_vp_t, r_draw_mix_vp(50000, dat_sim_vp$mu_o[1], dat_sim_vp$sig_o, dat_sim_vp$tau_tiny, c(1.0), 0.0, 0, pi)))
cat(sprintf("  6-arg [0, pi)   KS D=%.4f (p=%.3f)\n", ks_vp_o$statistic, ks_vp_o$p.value))
cat(sprintf("  7-arg [-pi, pi) KS D=%.4f (p=%.3f)\n", ks_vp_c$statistic, ks_vp_c$p.value))
cat(sprintf("  Tiny nu=0.05    KS D=%.4f (p=%.3f)\n", ks_vp_t$statistic, ks_vp_t$p.value))
stopifnot(ks_vp_o$p.value > 0.01 && ks_vp_c$p.value > 0.01 && ks_vp_t$p.value > 0.01)

cat("\n=== Test 8: dcircmix_vp Parameter Recovery, dic.samples(), & Hierarchical J[t] Cross-Check ===\n")
set.seed(202604)
# 8A. Independent ground-truth cross-check: marginalized dcircmix_vp vs explicit J[t] ~ dgamma
N_hc <- 400L
sig_hc_true <- 0.18
tau_hc_true <- 25.0
pg_hc_true  <- 0.12
mu_hc_true  <- runif(N_hc, 0, pi)
y_hc <- vapply(seq_len(N_hc), function(i) {
  r_draw_mix_vp(1L, mu_hc_true[i], sig_hc_true, tau_hc_true, c(1 - pg_hc_true), pg_hc_true, 0, pi)
}, numeric(1L))

m_marg <- "
data { pi <- 3.141592653589793 }
model {
  sigma ~ dunif(0.02, 1.5)
  tau   ~ dt(0, 0.0004, 1) T(0, )
  pg    ~ dunif(0, 1)
  w1    <- 1 - pg
  for (t in 1:N) {
    y[t] ~ dcircmix_vp(mu[t], sigma, tau, w1, pg, pi)
  }
}
"
m_hier <- "
data { pi <- 3.141592653589793 }
model {
  sigma ~ dunif(0.02, 1.5)
  tau   ~ dt(0, 0.0004, 1) T(0, )
  pg    ~ dunif(0, 1)
  w1    <- 1 - pg
  alpha <- 1 / (sigma * sigma * tau)
  rate  <- 1 / tau
  for (t in 1:N) {
    J[t] ~ dgamma(alpha, rate)
    sig_t[t] <- 1 / sqrt(J[t])
    y[t] ~ dcircmix(mu[t], sig_t[t], w1, pg, pi)
  }
}
"
dat_hc <- list(N = N_hc, mu = mu_hc_true, y = y_hc)
inits_hc <- lapply(1:2, function(ch) {
  list(sigma = 0.20, tau = 20.0, pg = 0.10,
       .RNG.name = "base::Mersenne-Twister", .RNG.seed = 4000L + ch)
})

t0 <- proc.time()
jm_marg <- jags.model(textConnection(m_marg), data = dat_hc, inits = inits_hc, n.chains = 2, n.adapt = 400, quiet = TRUE)
update(jm_marg, 800, progress.bar = "none")
s_marg <- coda.samples(jm_marg, c("sigma", "tau", "pg", "deviance"), n.iter = 2000, progress.bar = "none")
ds_marg <- dic.samples(jm_marg, n.iter = 200, type = "pD", progress.bar = "none")
t_marg <- (proc.time() - t0)[3]

t0 <- proc.time()
jm_hier <- jags.model(textConnection(m_hier), data = dat_hc, inits = inits_hc, n.chains = 2, n.adapt = 400, quiet = TRUE)
update(jm_hier, 1000, progress.bar = "none")
s_hier <- coda.samples(jm_hier, c("sigma", "tau", "pg"), n.iter = 4000, progress.bar = "none")
t_hier <- (proc.time() - t0)[3]

st_marg  <- summary(s_marg)$statistics
st_hier  <- summary(s_hier)$statistics
ess_marg <- effectiveSize(s_marg[, c("sigma", "tau", "pg")])
ess_hier <- effectiveSize(s_hier[, c("sigma", "tau", "pg")])
cat(sprintf("  Cross-check runtime (N=%d): marginalized=%.2fs (2k iter) vs explicit-J[t]=%.2fs (4k iter)\n",
            N_hc, t_marg, t_hier))
for (p_nm in c("sigma", "tau", "pg")) {
  cat(sprintf("    %-6s | marg = %7.4f (SD=%.4f, ESS=%4.0f) | hier = %7.4f (SD=%.4f, ESS=%4.0f)\n",
              p_nm, st_marg[p_nm, 1], st_marg[p_nm, 2], ess_marg[p_nm],
              st_hier[p_nm, 1], st_hier[p_nm, 2], ess_hier[p_nm]))
  stopifnot(abs(st_marg[p_nm, 1] - st_hier[p_nm, 1]) < 0.75 * max(st_marg[p_nm, 2], st_hier[p_nm, 2]))
}
stopifnot(is.finite(sum(ds_marg$deviance)) && is.finite(sum(ds_marg$penalty)) && sum(ds_marg$penalty) > 0)

# 8B. Pooled SS1..6 VP Swap + Guess recovery with shared tau
set.seed(202605)
tau_pool_true <- 20.0
y_vec_vp <- numeric(N_tot)
for (t in seq_len(N_tot)) {
  k <- ss_vec[t]
  w_items <- if (k == 1L) (1 - pg_true[1]) else c(1 - pg_true[k] - ps_true[k], rep(ps_true[k] / (k - 1), k - 1))
  y_vec_vp[t] <- r_draw_mix_vp(1L, muTruth[s_mat[t, 1:k]], sig_true[k], tau_pool_true, w_items, pg_true[k], 0, pi)
}

m_rec_vp <- gsub(
  "for \\(k in 1:6\\) \\{ sigma\\[k\\] ~ dunif\\(0.001, pi\\) \\}",
  "for (k in 1:6) { sigma[k] ~ dunif(0.001, pi) }\n  tau ~ dt(0, 0.0004, 1) T(0, )",
  m_rec
)
m_rec_vp <- gsub(
  "dcircmix\\(mu_t\\[t, 1:6\\], sigma\\[ss\\[t\\]\\], w\\[ss\\[t\\], 1:6\\], pGuess\\[ss\\[t\\]\\], pi\\)",
  "dcircmix_vp(mu_t[t, 1:6], sigma[ss[t]], tau, w[ss[t], 1:6], pGuess[ss[t]], pi)",
  m_rec_vp
)
inits_rec_vp <- lapply(inits_rec, function(x) { x$tau <- 15.0; x })
t0 <- proc.time()
jm_rec_vp <- jags.model(textConnection(m_rec_vp),
                        data = list(N = N_tot, nStim = nStim, muTruth = muTruth, q_idx = q_idx, s = s_mat, ss = ss_vec, y = y_vec_vp),
                        inits = inits_rec_vp, n.chains = 2, n.adapt = 200, quiet = TRUE)
update(jm_rec_vp, 200, progress.bar = "none")
s_rec_vp  <- coda.samples(jm_rec_vp, c("sigma", "tau", "pGuess", "deviance"), n.iter = 200, progress.bar = "none")
ds_rec_vp <- dic.samples(jm_rec_vp, n.iter = 100, type = "pD", progress.bar = "none")
t1 <- proc.time()
est_vp <- summary(s_rec_vp)$statistics
cat(sprintf("  2-chain VP pooled recovery + dic.samples (N=1200, SS1..6) elapsed: %.2f s\n", (t1 - t0)[3]))
cat(sprintf("  Shared tau recovery: true=%.1f, est=%.2f (SD=%.2f)\n", tau_pool_true, est_vp["tau", 1], est_vp["tau", 2]))
for (k in 1:6) cat(sprintf("    SS%d sigma: true=%.3f, est=%.3f (SD=%.3f)\n", k, sig_true[k], est_vp[sprintf("sigma[%d]", k), 1], est_vp[sprintf("sigma[%d]", k), 2]))
stopifnot(abs(est_vp["tau", 1] - tau_pool_true) < 3.5 * est_vp["tau", 2])
stopifnot(all(abs(est_vp[paste0("sigma[", 1:6, "]"), 1] - sig_true) < 0.08))
stopifnot(is.finite(sum(ds_rec_vp$deviance)) && is.finite(sum(ds_rec_vp$penalty)) && sum(ds_rec_vp$penalty) > 0)

cat("\nALL JAGS-CIRCMIX (EP + VP) TESTS PASSED!\n")
