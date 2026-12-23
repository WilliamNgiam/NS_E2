#ifndef CIRCMIX_MATH_H_
#define CIRCMIX_MATH_H_

#include <cmath>
#include <vector>

#include <JRmath.h>
#include <util/nainf.h>

namespace jags {
namespace circmix {

static constexpr double kPi = 3.141592653589793238462643383279502884;
static constexpr double kLog2Pi = 1.837877066409345483560659472811235279;
static constexpr double kLogPi = 1.144729885849400174143427351353058712;

// Wrap signed difference delta onto [-period/2, +period/2].
inline double wrap_centered(double delta, double period) {
  return delta - period * std::round(delta / period);
}

// Wrap value x onto [lower, lower + period).
inline double wrap_to_interval(double x, double lower, double period) {
  double u = std::fmod(x - lower, period);
  if (u < 0.0) u += period;
  if (u >= period) u = 0.0;
  return lower + u;
}

// Cancellation-free helpers for large-nu saddlepoint quadrature
inline double expm1_minus_x(double x) {
  if (std::abs(x) < 1e-3) {
    return x * x *
           (0.5 + x * (1.0 / 6.0 +
                       x * (1.0 / 24.0 + x * (1.0 / 120.0 + x / 720.0))));
  }
  return std::expm1(x) - x;
}

inline double x_minus_log1p(double x) {
  if (std::abs(x) < 1e-3) {
    return x * x *
           (0.5 - x * (1.0 / 3.0 - x * (0.25 - x * (0.2 - x / 6.0))));
  }
  return x - std::log1p(x);
}

// Exact log probability density of the wrapped Normal distribution on period P > 0:
//   f_WN(y | mu, sigma, P) = sum_{k=-inf}^{inf} N(y | mu + k*P, sigma^2)
//                          = (1/P) * [1 + 2 * sum_{n=1}^{inf} exp(-2*pi^2*n^2*(sigma/P)^2) * cos(2*pi*n*(y-mu)/P)]
//
// Uses the spatial sum for sigma/P <= 0.4 and the Jacobi theta_3 Fourier dual sum
// for sigma/P > 0.4, achieving full IEEE-754 double precision (< 1e-15 relative error)
// across all sigma in (0, inf) with zero underflow even at extreme outliers.
inline double log_wrapnorm_pdf(double y, double mu, double sigma, double period) {
  const double d = wrap_centered(y - mu, period);
  const double s = sigma / period;

  if (s <= 0.4) {
    const double inv_2sig2 = 0.5 / (sigma * sigma);
    const double z0 = -(d * d) * inv_2sig2;
    double sum = 1.0;
    for (int k = 1; k <= 16; ++k) {
      const double kp = static_cast<double>(k) * period;
      const double dp = d + kp;
      const double dm = d - kp;
      const double zp = -(dp * dp) * inv_2sig2 - z0;
      const double zm = -(dm * dm) * inv_2sig2 - z0;
      const double max_z = (zp > zm) ? zp : zm;
      if (max_z < -38.0) break;
      if (zp > -38.0) sum += std::exp(zp);
      if (zm > -38.0) sum += std::exp(zm);
    }
    return -0.5 * kLog2Pi - std::log(sigma) + z0 + std::log(sum);
  }

  // Jacobi theta_3 dual series for s > 0.4 (converges in <= 4 terms to < 1e-16)
  const double alpha = 2.0 * kPi * kPi * s * s;
  const double phi = (2.0 * kPi * d) / period;
  double sum = 1.0;
  for (int n = 1; n <= 16; ++n) {
    const double dn = static_cast<double>(n);
    const double ex = std::exp(-alpha * dn * dn);
    if (ex < 1e-16) break;
    sum += 2.0 * ex * std::cos(dn * phi);
  }
  if (sum <= 0.0) return JAGS_NEGINF;
  return -std::log(period) + std::log(sum);
}

// Exact log probability density of the circular wrapped-Normal + continuous Uniform mixture:
//   f(y) = [ sum_{m=0}^{M-1} w_m * f_WN(y | mu_m, sigma, P) + p_guess * (1 / P) ] / Z
// where Z = p_guess + sum_{m=0}^{M-1} w_m > 0 and all w_m >= 0, p_guess >= 0.
inline double log_circmix_pdf(double y, double const *mu_vec, unsigned int M,
                              double sigma, double const *w_vec, double p_guess,
                              double period) {
  double Z = p_guess;
  unsigned int active_count = 0;
  unsigned int single_idx = 0;
  for (unsigned int m = 0; m < M; ++m) {
    const double wm = w_vec[m];
    Z += wm;
    if (wm > 0.0) {
      ++active_count;
      single_idx = m;
    }
  }
  if (!(Z > 0.0) || !std::isfinite(Z)) return JAGS_NEGINF;

  // Fast path: pure uniform guess (no active wrapped-Normal components)
  if (active_count == 0) {
    if (p_guess > 0.0) return -std::log(period);
    return JAGS_NEGINF;
  }

  const double inv_period = 1.0 / period;
  const double s = sigma * inv_period;

  // Fast path: single active wrapped-Normal component (e.g., Set Size 1 or No-Swap)
  if (active_count == 1) {
    const double d0 = y - mu_vec[single_idx];
    const double d = d0 - period * std::round(d0 * inv_period);
    double log_wn;
    if (s <= 0.4) {
      const double inv_2sig2 = 0.5 / (sigma * sigma);
      const double z0 = -(d * d) * inv_2sig2;
      double wrap_corr = 0.0;
      const double z_near = -period * (period - 2.0 * std::abs(d)) * inv_2sig2;
      if (z_near > -38.0) {
        double sm = 1.0;
        for (int k = 1; k <= 16; ++k) {
          const double kp = static_cast<double>(k) * period;
          const double dp = d + kp;
          const double dm = d - kp;
          const double zp = -(dp * dp) * inv_2sig2 - z0;
          const double zm = -(dm * dm) * inv_2sig2 - z0;
          const double max_z = (zp > zm) ? zp : zm;
          if (max_z < -38.0) break;
          if (zp > -38.0) sm += std::exp(zp);
          if (zm > -38.0) sm += std::exp(zm);
        }
        wrap_corr = std::log(sm);
      }
      log_wn = -0.5 * kLog2Pi - std::log(sigma) + z0 + wrap_corr;
    } else {
      log_wn = log_wrapnorm_pdf(y, mu_vec[single_idx], sigma, period);
    }
    if (p_guess <= 0.0) return log_wn;
    const double log_Z = std::log(Z);
    const double lt_wn = (std::log(w_vec[single_idx]) - log_Z) + log_wn;
    const double lt_gu = (std::log(p_guess) - log_Z) - std::log(period);
    const double mx = (lt_wn > lt_gu) ? lt_wn : lt_gu;
    const double diff = -std::abs(lt_wn - lt_gu);
    return (diff > -745.0) ? (mx + std::log1p(std::exp(diff))) : mx;
  }

  // Multi-component fast path for s <= 0.4 (hoists sigma constants and avoids per-component log(w_m))
  if (s <= 0.4) {
    const double inv_2sig2 = 0.5 / (sigma * sigma);
    double stack_e[16];
    double stack_w[16];
    std::vector<double> heap_e, heap_w;
    double *e_arr = stack_e;
    double *w_arr = stack_w;
    if (M > 16) {
      heap_e.resize(M);
      heap_w.resize(M);
      e_arr = heap_e.data();
      w_arr = heap_w.data();
    }

    unsigned int n_act = 0;
    double max_e = JAGS_NEGINF;
    for (unsigned int m = 0; m < M; ++m) {
      const double wm = w_vec[m];
      if (wm <= 0.0) continue;
      const double d0 = y - mu_vec[m];
      const double d = d0 - period * std::round(d0 * inv_period);
      const double z0 = -(d * d) * inv_2sig2;
      double em = z0;
      const double z_near = -period * (period - 2.0 * std::abs(d)) * inv_2sig2;
      if (z_near > -38.0) {
        double sm = 1.0;
        for (int k = 1; k <= 16; ++k) {
          const double kp = static_cast<double>(k) * period;
          const double dp = d + kp;
          const double dm = d - kp;
          const double zp = -(dp * dp) * inv_2sig2 - z0;
          const double zm = -(dm * dm) * inv_2sig2 - z0;
          const double max_z = (zp > zm) ? zp : zm;
          if (max_z < -38.0) break;
          if (zp > -38.0) sm += std::exp(zp);
          if (zm > -38.0) sm += std::exp(zm);
        }
        em += std::log(sm);
      }
      e_arr[n_act] = em;
      w_arr[n_act] = wm;
      if (em > max_e) max_e = em;
      ++n_act;
    }

    double sum_wn = 0.0;
    for (unsigned int i = 0; i < n_act; ++i) {
      const double diff = e_arr[i] - max_e;
      if (diff == 0.0) {
        sum_wn += w_arr[i];
      } else if (diff > -745.0) {
        sum_wn += w_arr[i] * std::exp(diff);
      }
    }

    if (sum_wn > 0.0 && std::isfinite(sum_wn)) {
      const double log_Z = std::log(Z);
      const double log_wn_mix =
          (-0.5 * kLog2Pi - std::log(sigma) - log_Z) + max_e + std::log(sum_wn);
      if (p_guess <= 0.0) return log_wn_mix;
      const double log_gu = (std::log(p_guess) - log_Z) - std::log(period);
      const double mx = (log_wn_mix > log_gu) ? log_wn_mix : log_gu;
      const double diff = -std::abs(log_wn_mix - log_gu);
      return (diff > -745.0) ? (mx + std::log1p(std::exp(diff))) : mx;
    }
  }

  // General fallback (s > 0.4 Jacobi theta_3 branch, or extreme underflow weights)
  double stack_terms[17];
  std::vector<double> heap_terms;
  double *terms = stack_terms;
  if (M > 16) {
    heap_terms.resize(M + 1u);
    terms = heap_terms.data();
  }

  unsigned int n_terms = 0;
  double max_log = JAGS_NEGINF;
  const double log_Z = std::log(Z);

  for (unsigned int m = 0; m < M; ++m) {
    const double wm = w_vec[m];
    if (wm <= 0.0) continue;
    const double lt =
        (std::log(wm) - log_Z) + log_wrapnorm_pdf(y, mu_vec[m], sigma, period);
    terms[n_terms++] = lt;
    if (lt > max_log) max_log = lt;
  }

  if (p_guess > 0.0) {
    const double lt = (std::log(p_guess) - log_Z) - std::log(period);
    terms[n_terms++] = lt;
    if (lt > max_log) max_log = lt;
  }

  if (n_terms == 0 || !std::isfinite(max_log)) return JAGS_NEGINF;
  if (n_terms == 1) return terms[0];

  double sum_exp = 0.0;
  for (unsigned int i = 0; i < n_terms; ++i) {
    const double diff = terms[i] - max_log;
    if (diff > -745.0) {
      sum_exp += std::exp(diff);
    }
  }
  return max_log + std::log(sum_exp);
}

// =============================================================================
// Variable-Precision (van den Berg et al., 2012, 2014) Exact Wrapped Student-t
// =============================================================================
//
// Precision J = 1 / sigma_t^2 ~ Gamma(mean = 1/sigma^2, scale = tau)
//   => shape alpha = 1 / (sigma^2 * tau), rate beta = 1 / tau
//   => marginalizing J analytically over the wrapped-Normal kernel yields the
//      exact wrapped Student-t distribution with scale sigma and degrees of
//      freedom nu = 2 * alpha = 2 / (sigma^2 * tau) in (0, inf).
//   => as tau -> 0+ (nu -> inf), collapses identically to wrapped-Normal(sigma).

// Log normalizing constant on unit period:
//   log( Gamma((nu+1)/2) / (Gamma(nu/2) * sqrt(pi * nu) * s) )
inline double log_wrapt_norm_const(double s, double nu) {
  if (nu > 1e4) {
    const double al = 0.5 * nu;
    const double inv_a = 1.0 / al;
    const double inv_a2 = inv_a * inv_a;
    return -0.5 * kLog2Pi - std::log(s) +
           inv_a * (-0.125 + inv_a2 * (1.0 / 192.0 - inv_a2 / 640.0));
  }
  return lgammafn(0.5 * (nu + 1.0)) - lgammafn(0.5 * nu) -
         0.5 * std::log(kPi * nu) - std::log(s);
}

// Exact log of tail sum: log( sum_{k=K+1}^{inf} (1 + (k + shift)^2 / a2)^(-p) ),
// where X = K + 1 + shift >= K + 0.5, a2 = nu * s^2, p = (nu + 1) / 2.
inline double log_wrapt_em_tail(double X, double a2, double inv_a2, double s,
                                double nu, double p, double log_norm_unit) {
  const double X2 = X * X;
  const double log_g0 = -p * std::log1p(X2 * inv_a2);
  const double r = a2 + X2;
  const double inv_r = 1.0 / r;

  // Exact derivative ratios d_n = g^(n)(X) / g(X) via 2-term Leibniz recurrence
  const double d0 = 1.0;
  const double d1 = (-2.0 * p * X) * inv_r;
  const double d2 = (-2.0 * (p + 1.0) * X * d1 - 1.0 * (2.0 * p) * d0) * inv_r;
  const double d3 =
      (-2.0 * (p + 2.0) * X * d2 - 2.0 * (2.0 * p + 1.0) * d1) * inv_r;
  const double d4 =
      (-2.0 * (p + 3.0) * X * d3 - 3.0 * (2.0 * p + 2.0) * d2) * inv_r;
  const double d5 =
      (-2.0 * (p + 4.0) * X * d4 - 4.0 * (2.0 * p + 3.0) * d3) * inv_r;
  const double d6 =
      (-2.0 * (p + 5.0) * X * d5 - 5.0 * (2.0 * p + 4.0) * d4) * inv_r;
  const double d7 =
      (-2.0 * (p + 6.0) * X * d6 - 6.0 * (2.0 * p + 5.0) * d5) * inv_r;

  const double c1 = -d1 / 12.0;
  const double c3 = d3 / 720.0;
  const double c5 = -d5 / 30240.0;
  const double c7 = d7 / 1209600.0;

  // Optimal asymptotic truncation of Euler-Maclaurin correction terms
  double em_corr = 0.5 + c1;
  if (std::abs(c3) < 0.5 * std::abs(c1)) {
    em_corr += c3;
    if (std::abs(c5) < 0.5 * std::abs(c3)) {
      em_corr += c5;
      if (std::abs(c7) < 0.5 * std::abs(c5)) {
        em_corr += c7;
      }
    }
  }

  const double ratio = a2 / X2;
  double I_over_g;
  if (ratio < 0.25) {
    // Exact alternating binomial series for int_X^inf (1 + t^2/a2)^(-p) dt / g(X)
    double coef = 1.0;
    double s_int = 1.0 / nu;
    for (int j = 1; j <= 40; ++j) {
      const double dj = static_cast<double>(j);
      coef = -coef * (p + dj - 1.0) / dj * ratio;
      const double term = coef / (nu + 2.0 * dj);
      s_int += term;
      if (std::abs(term) < 1e-16 * std::abs(s_int)) break;
    }
    I_over_g = X * std::exp(p * std::log1p(ratio)) * s_int;
  } else {
    // Exact log-space fallback via Rmath pt()
    const double log_I =
        jags_pt(-X / s, nu, 1, 1) - log_norm_unit;
    I_over_g = std::exp(log_I - log_g0);
  }

  return log_g0 + std::log(I_over_g + em_corr);
}

// Exact Fourier coefficient phi_n(s, nu) for nu > 100 via cancellation-free
// convex saddlepoint trapezoidal quadrature.
inline double wrapt_phi_saddle(double c_n, double nu) {
  const double alpha = 0.5 * nu;
  const double ct = c_n / alpha;
  const double psi2 = std::sqrt(1.0 + 4.0 * ct);
  const double delta_star = (2.0 * ct) / (1.0 + psi2);
  const double eu_star = 1.0 + delta_star;
  const double ct_emustar = ct / eu_star;

  const double neg_alpha_psi_m1 =
      -c_n + (c_n * delta_star) / eu_star - alpha * x_minus_log1p(delta_star);
  const double inv_a = 1.0 / alpha;
  const double inv_a2 = inv_a * inv_a;
  const double log_pref =
      0.5 * std::log(alpha / (2.0 * kPi)) -
      inv_a * (1.0 / 12.0 - inv_a2 * (1.0 / 360.0 - inv_a2 / 1260.0));
  const double h = 0.45 / std::sqrt(alpha * psi2);

  double sm = 1.0;
  for (int j = 1; j <= 40; ++j) {
    const double v = static_cast<double>(j) * h;
    const double dp =
        -alpha * (eu_star * expm1_minus_x(v) + ct_emustar * expm1_minus_x(-v));
    const double dm =
        -alpha * (eu_star * expm1_minus_x(-v) + ct_emustar * expm1_minus_x(v));
    const double tp = (dp > -40.0) ? std::exp(dp) : 0.0;
    const double tm = (dm > -40.0) ? std::exp(dm) : 0.0;
    sm += tp + tm;
    if (tp + tm < 1e-16 * sm) break;
  }
  return std::exp(log_pref + neg_alpha_psi_m1) * h * sm;
}

// Compute Fourier coefficients phi[0..n_phi-1] for n = 1..n_phi (depends ONLY on s, nu).
inline unsigned int compute_wrapt_fourier_coeffs(double s, double nu, double a,
                                                 double *phi_out,
                                                 unsigned int max_n) {
  unsigned int count = 0;
  if (nu <= 100.0) {
    const double al = 0.5 * nu;
    const double log_2_m_lg = std::log(2.0) - lgammafn(al);
    const double two_pi_a = 2.0 * kPi * a;
    for (unsigned int n = 1; n <= max_n; ++n) {
      const double z = static_cast<double>(n) * two_pi_a;
      const double bk = bessel_k(z, al, 2.0);
      if (!(bk > 0.0) || !std::isfinite(bk)) break;
      const double lphi = log_2_m_lg + al * std::log(0.5 * z) - z + std::log(bk);
      if (lphi < -37.0) break;  // exp(-37) < 1e-16
      const double phi_n = std::exp(lphi);
      if (phi_n < 1e-16) break;
      phi_out[count++] = phi_n;
    }
  } else {
    const double base_c = 2.0 * kPi * kPi * s * s;
    for (unsigned int n = 1; n <= max_n; ++n) {
      const double dn = static_cast<double>(n);
      const double phi_n = wrapt_phi_saddle(base_c * dn * dn, nu);
      if (!(phi_n >= 1e-16) || !std::isfinite(phi_n)) break;
      phi_out[count++] = phi_n;
    }
  }
  return count;
}

// Exact log( sum_{|k| >= 2} (1 + (k + u)^2 / a2)^(-p) ) for Chebyshev cache construction
inline double log_wrapt_delta_ge2(double u, double s, double nu, double a2,
                                  double inv_a2, double p,
                                  double log_norm_unit) {
  const int K_cap = (nu > 10.0) ? 16 : 8;
  const double x_ref = 2.0 - std::abs(u);
  const double lref = -p * std::log1p(x_ref * x_ref * inv_a2);

  double sm = 0.0;
  bool converged = false;
  int k_used = K_cap;
  for (int k = 2; k <= K_cap; ++k) {
    const double dk = static_cast<double>(k);
    const double xp = dk + u;
    const double xm = dk - u;
    const double lp = -p * std::log1p(xp * xp * inv_a2) - lref;
    const double lm = -p * std::log1p(xm * xm * inv_a2) - lref;
    if (lp > -40.0) sm += std::exp(lp);
    if (lm > -40.0) sm += std::exp(lm);
    const double max_l = (lp > lm) ? lp : lm;
    if (max_l < -38.0) {
      const double x_min = dk + 0.5;
      const double tb =
          std::log(2.0 * x_min * (1.0 + a2 / (x_min * x_min)) / nu) + max_l;
      if (tb < -38.0) {
        converged = true;
        k_used = k;
        break;
      }
    }
  }

  if (!converged) {
    const double x_base = static_cast<double>(k_used + 1);
    const double ltp =
        log_wrapt_em_tail(x_base + u, a2, inv_a2, s, nu, p, log_norm_unit) -
        lref;
    const double ltm =
        log_wrapt_em_tail(x_base - u, a2, inv_a2, s, nu, p, log_norm_unit) -
        lref;
    double mx = 0.0;
    if (ltp > mx) mx = ltp;
    if (ltm > mx) mx = ltm;
    double sm_tot = sm * std::exp(-mx);
    if (ltp - mx > -745.0) sm_tot += std::exp(ltp - mx);
    if (ltm - mx > -745.0) sm_tot += std::exp(ltm - mx);
    return lref + mx + std::log(sm_tot);
  }

  return lref + std::log(sm);
}

// Precomputed Chebyshev degree-7 (N = 8 nodes) transform table on z = 8*u^2 - 1 in [-1, 1]
struct WraptChebTable {
  static constexpr unsigned int kN = 8u;
  double u_nodes[kN];
  double cos_mat[kN][kN];  // (2/N) * cos(k * theta_j), halved for k = 0

  WraptChebTable() {
    for (unsigned int j = 0; j < kN; ++j) {
      const double theta =
          kPi * (static_cast<double>(j) + 0.5) / static_cast<double>(kN);
      const double z = std::cos(theta);
      u_nodes[j] = 0.5 * std::sqrt(0.5 * (z + 1.0));
      for (unsigned int k = 0; k < kN; ++k) {
        double w = (2.0 / static_cast<double>(kN)) *
                   std::cos(static_cast<double>(k) * theta);
        if (k == 0) w *= 0.5;
        cos_mat[k][j] = w;
      }
    }
  }
};

inline WraptChebTable const &get_wrapt_cheb_table() {
  static const WraptChebTable tbl;
  return tbl;
}

// Per-(sigma, tau, period) precomputed evaluation plan (thread-local 8-slot cache
// keeps all set sizes resident simultaneously across slice-sampling loops).
struct WraptParamCacheEntry {
  bool valid = false;
  double sigma = 0.0;
  double tau = 0.0;
  double period = 0.0;

  // Derived regime & shared constants
  int mode = 0;  // 0 = EP (nu > 1e12), 1 = Uniform (nu < 1e-10), 2 = Fourier, 3 = Spatial+Cheb
  double inv_period = 0.0;
  double log_period = 0.0;
  double nu = 0.0;
  double a2 = 0.0;
  double inv_a2 = 0.0;
  double p = 0.0;
  double log_norm_period = 0.0;

  // Fourier mode (mode == 2)
  unsigned int n_phi = 0;
  double phi_arr[40];

  // Spatial + Chebyshev mode (mode == 3): Delta(u) = exp(ld_max) * cheb(8*u^2 - 1)
  double lm1_max = 0.0;  // upper bound on log h_{-1}(u) over |u| <= 0.5 (attained at |u| = 0.5)
  double lp1_max = 0.0;  // upper bound on log h_{+1}(u) over |u| <= 0.5 (attained at u = 0)
  double ld_max = 0.0;
  double cheb_c[WraptChebTable::kN];
};

inline WraptParamCacheEntry const &get_wrapt_plan(double sigma, double tau,
                                                  double period) {
  static constexpr unsigned int kSlots = 8u;
  thread_local WraptParamCacheEntry slots[kSlots];
  thread_local unsigned int next_slot = 0u;

  for (unsigned int i = 0; i < kSlots; ++i) {
    if (slots[i].valid && slots[i].sigma == sigma && slots[i].tau == tau &&
        slots[i].period == period) {
      return slots[i];
    }
  }

  WraptParamCacheEntry &e = slots[next_slot];
  next_slot = (next_slot + 1u) & (kSlots - 1u);

  e.valid = true;
  e.sigma = sigma;
  e.tau = tau;
  e.period = period;
  e.inv_period = 1.0 / period;
  e.log_period = std::log(period);

  if (tau <= 0.0) {
    e.mode = 0;
    return e;
  }
  const double nu = 2.0 / (sigma * sigma * tau);
  if (!std::isfinite(nu) || nu > 1e12) {
    e.mode = 0;
    return e;
  }
  e.nu = nu;
  const double s = sigma * e.inv_period;
  const double a = std::sqrt(nu) * s;
  const double a2 = a * a;
  if (nu < 1e-10 || !(a2 > 0.0)) {
    e.mode = 1;
    return e;
  }

  e.a2 = a2;
  e.inv_a2 = 1.0 / a2;
  e.p = 0.5 * (nu + 1.0);

  if (s > 0.30 && a > 0.30) {
    e.mode = 2;
    e.n_phi = compute_wrapt_fourier_coeffs(s, nu, a, e.phi_arr, 40u);
    return e;
  }

  e.mode = 3;
  const double log_norm_unit = log_wrapt_norm_const(s, nu);
  e.log_norm_period = log_norm_unit - e.log_period;
  e.lm1_max = -e.p * std::log1p(0.25 * e.inv_a2);
  e.lp1_max = -e.p * std::log1p(e.inv_a2);
  e.ld_max = log_wrapt_delta_ge2(0.5, s, nu, a2, e.inv_a2, e.p, log_norm_unit);

  WraptChebTable const &tbl = get_wrapt_cheb_table();
  double fv[WraptChebTable::kN];
  for (unsigned int j = 0; j < WraptChebTable::kN; ++j) {
    const double ld_j = log_wrapt_delta_ge2(tbl.u_nodes[j], s, nu, a2, e.inv_a2,
                                            e.p, log_norm_unit);
    const double diff = ld_j - e.ld_max;
    fv[j] = (diff > -745.0) ? std::exp(diff) : 0.0;
  }
  for (unsigned int k = 0; k < WraptChebTable::kN; ++k) {
    double acc = 0.0;
    for (unsigned int j = 0; j < WraptChebTable::kN; ++j) {
      acc += tbl.cos_mat[k][j] * fv[j];
    }
    e.cheb_c[k] = acc;
  }
  return e;
}

// Fast exact spatial unnormalized log-density using cached Chebyshev |k| >= 2 tail:
//   |k| <= 1 evaluated directly + 7-FMA Clenshaw recurrence for sum_{|k| >= 2} (< 5.2e-13 error).
inline double log_wrapt_spatial_cached(double u, WraptParamCacheEntry const &pl) {
  const double u2 = u * u;
  const double t0 = u2 * pl.inv_a2;
  const double l0 = -pl.p * ((t0 > 1.0) ? std::log(1.0 + t0) : std::log1p(t0));

  const double au = std::abs(u);
  const double xm = 1.0 - au;
  const double tm1 = (xm * xm) * pl.inv_a2;
  const double lm1 =
      -pl.p * ((tm1 > 1.0) ? std::log(1.0 + tm1) : std::log1p(tm1));

  // Ultra-fast sharp-peak exit: if both k = +-1 and entire |k| >= 2 tail are < 1e-16 of k = 0
  if (lm1 - l0 < -38.0 && pl.ld_max - l0 < -38.0) {
    return l0;
  }

  const double xp = 1.0 + au;
  const double tp1 = (xp * xp) * pl.inv_a2;
  const double lp1 =
      -pl.p * ((tp1 > 1.0) ? std::log(1.0 + tp1) : std::log1p(tp1));

  double mx = l0;
  if (lm1 > mx) mx = lm1;
  if (lp1 > mx) mx = lp1;

  // Evaluate Chebyshev polynomial for Delta(u) / exp(ld_max) only when non-negligible
  double tail_contrib = 0.0;
  if (pl.ld_max - mx > -38.0) {
    const double z = 8.0 * u2 - 1.0;
    const double two_z = 2.0 * z;
    double b1 = 0.0;
    double b2 = 0.0;
    for (int k = static_cast<int>(WraptChebTable::kN) - 1; k >= 1; --k) {
      const double b0 = two_z * b1 - b2 + pl.cheb_c[k];
      b2 = b1;
      b1 = b0;
    }
    const double rat = z * b1 - b2 + pl.cheb_c[0];
    if (rat > 0.0) {
      if (pl.ld_max > mx) {
        // Re-scale to ld_max to prevent overflow when tail exceeds k=0 (tiny nu)
        double sm = rat;
        if (l0 - pl.ld_max > -745.0) sm += std::exp(l0 - pl.ld_max);
        if (lm1 - pl.ld_max > -745.0) sm += std::exp(lm1 - pl.ld_max);
        if (lp1 - pl.ld_max > -745.0) sm += std::exp(lp1 - pl.ld_max);
        return pl.ld_max + std::log(sm);
      }
      tail_contrib = rat * std::exp(pl.ld_max - mx);
    }
  }

  double sm = tail_contrib;
  if (l0 == mx) {
    sm += 1.0;
  } else if (l0 - mx > -745.0) {
    sm += std::exp(l0 - mx);
  }
  if (lm1 == mx) {
    sm += 1.0;
  } else if (lm1 - mx > -745.0) {
    sm += std::exp(lm1 - mx);
  }
  if (lp1 == mx) {
    sm += 1.0;
  } else if (lp1 - mx > -745.0) {
    sm += std::exp(lp1 - mx);
  }
  return mx + std::log(sm);
}

// Single-component exact log wrapped Student-t density on period P > 0.
inline double log_wrapt_pdf(double y, double mu, double sigma, double nu,
                            double period) {
  if (!std::isfinite(nu) || nu > 1e12) {
    return log_wrapnorm_pdf(y, mu, sigma, period);
  }
  const double tau = 2.0 / (sigma * sigma * nu);
  WraptParamCacheEntry const &pl = get_wrapt_plan(sigma, tau, period);
  if (pl.mode == 0) return log_wrapnorm_pdf(y, mu, sigma, period);
  if (pl.mode == 1) return -pl.log_period;

  const double d0 = y - mu;
  const double u = (d0 - period * std::round(d0 * pl.inv_period)) * pl.inv_period;

  if (pl.mode == 2) {
    const double cos1 = std::cos(2.0 * kPi * u);
    const double two_cos1 = 2.0 * cos1;
    double c_prev2 = 1.0;
    double c_prev1 = cos1;
    double sm = 1.0;
    for (unsigned int i = 0; i < pl.n_phi; ++i) {
      const double c_curr = (i == 0) ? c_prev1 : (two_cos1 * c_prev1 - c_prev2);
      sm += 2.0 * pl.phi_arr[i] * c_curr;
      if (i > 0) {
        c_prev2 = c_prev1;
        c_prev1 = c_curr;
      }
    }
    if (!(sm > 0.0) || !std::isfinite(sm)) return JAGS_NEGINF;
    return std::log(sm) - pl.log_period;
  }

  return pl.log_norm_period + log_wrapt_spatial_cached(u, pl);
}

// Exact log probability density of the variable-precision circular mixture:
//   J_t = 1 / sigma_t^2 ~ Gamma(mean = 1/sigma^2, scale = tau)
//   f_VP(y) = [ sum_{m=0}^{M-1} w_m * f_Wt(y | mu_m, sigma, nu, P) + p_guess * (1 / P) ] / Z
// where nu = 2 / (sigma^2 * tau), Z = p_guess + sum_{m=0}^{M-1} w_m > 0.
inline double log_circmix_vp_pdf(double y, double const *mu_vec, unsigned int M,
                                 double sigma, double tau, double const *w_vec,
                                 double p_guess, double period) {
  // Exact fixed-precision nested boundary at tau = 0
  if (tau <= 0.0) {
    return log_circmix_pdf(y, mu_vec, M, sigma, w_vec, p_guess, period);
  }

  WraptParamCacheEntry const &pl = get_wrapt_plan(sigma, tau, period);
  if (pl.mode == 0) {
    return log_circmix_pdf(y, mu_vec, M, sigma, w_vec, p_guess, period);
  }

  double Z = p_guess;
  unsigned int active_count = 0;
  unsigned int single_idx = 0;
  for (unsigned int m = 0; m < M; ++m) {
    const double wm = w_vec[m];
    Z += wm;
    if (wm > 0.0) {
      ++active_count;
      single_idx = m;
    }
  }
  if (!(Z > 0.0) || !std::isfinite(Z)) return JAGS_NEGINF;

  if (active_count == 0) {
    return (p_guess > 0.0) ? -pl.log_period : JAGS_NEGINF;
  }

  // Exact uniform limit as nu -> 0+ (all memory components approach 1/P)
  if (pl.mode == 1) {
    return -pl.log_period;
  }

  // Fourier dual branch (mode == 2): uses cached phi_n across all M components
  if (pl.mode == 2) {
    double mix_val = p_guess;
    for (unsigned int m = 0; m < M; ++m) {
      const double wm = w_vec[m];
      if (wm <= 0.0) continue;
      const double d0 = y - mu_vec[m];
      const double u =
          (d0 - period * std::round(d0 * pl.inv_period)) * pl.inv_period;
      const double cos1 = std::cos(2.0 * kPi * u);
      const double two_cos1 = 2.0 * cos1;
      double c_prev2 = 1.0;
      double c_prev1 = cos1;
      double sm = 1.0;
      for (unsigned int i = 0; i < pl.n_phi; ++i) {
        const double c_curr =
            (i == 0) ? c_prev1 : (two_cos1 * c_prev1 - c_prev2);
        sm += 2.0 * pl.phi_arr[i] * c_curr;
        if (i > 0) {
          c_prev2 = c_prev1;
          c_prev1 = c_curr;
        }
      }
      if (sm > 0.0) {
        mix_val += wm * sm;
      }
    }
    if (mix_val > 0.0 && std::isfinite(mix_val)) {
      return std::log(mix_val) - std::log(Z) - pl.log_period;
    }
    return JAGS_NEGINF;
  }

  // Spatial + Chebyshev branch (mode == 3)
  if (active_count == 1) {
    const double d0 = y - mu_vec[single_idx];
    const double u =
        (d0 - period * std::round(d0 * pl.inv_period)) * pl.inv_period;
    const double log_wt = pl.log_norm_period + log_wrapt_spatial_cached(u, pl);
    if (p_guess <= 0.0) return log_wt;
    const double log_Z = std::log(Z);
    const double lt_wt = (std::log(w_vec[single_idx]) - log_Z) + log_wt;
    const double lt_gu = (std::log(p_guess) - log_Z) - pl.log_period;
    const double mx = (lt_wt > lt_gu) ? lt_wt : lt_gu;
    const double diff = -std::abs(lt_wt - lt_gu);
    return (diff > -745.0) ? (mx + std::log1p(std::exp(diff))) : mx;
  }

  // Multi-component spatial path (zero heap allocation for M <= 16; hoists all wrap checks)
  double stack_u[16];
  double stack_l0[16];
  double stack_w[16];
  std::vector<double> heap_u, heap_l0, heap_w;
  double *u_arr = stack_u;
  double *l0_arr = stack_l0;
  double *w_arr = stack_w;
  if (M > 16) {
    heap_u.resize(M);
    heap_l0.resize(M);
    heap_w.resize(M);
    u_arr = heap_u.data();
    l0_arr = heap_l0.data();
    w_arr = heap_w.data();
  }

  unsigned int n_act = 0;
  double max_l0 = JAGS_NEGINF;
  for (unsigned int m = 0; m < M; ++m) {
    const double wm = w_vec[m];
    if (wm <= 0.0) continue;
    const double d0 = y - mu_vec[m];
    const double u =
        (d0 - period * std::round(d0 * pl.inv_period)) * pl.inv_period;
    const double t0 = (u * u) * pl.inv_a2;
    const double l0 =
        -pl.p * ((t0 > 1.0) ? std::log(1.0 + t0) : std::log1p(t0));
    u_arr[n_act] = u;
    l0_arr[n_act] = l0;
    w_arr[n_act] = wm;
    if (l0 > max_l0) max_l0 = l0;
    ++n_act;
  }

  // Exact common scale across k=0 and |k|>=2 tail
  double mx = max_l0;
  if (pl.ld_max > mx) mx = pl.ld_max;

  double sum_wt = 0.0;
  for (unsigned int i = 0; i < n_act; ++i) {
    const double diff = l0_arr[i] - mx;
    if (diff == 0.0) {
      sum_wt += w_arr[i];
    } else if (diff > -745.0) {
      sum_wt += w_arr[i] * std::exp(diff);
    }
  }

  // Rigorous trial-wide upper bounds skip k = -1, k = +1, and |k| >= 2 whenever < 1e-16 of k = 0 sum
  const double log_w_sum = (sum_wt > 0.0) ? std::log(sum_wt) : JAGS_NEGINF;
  const double log_Z = std::log(Z);
  const double thresh = mx + log_w_sum - log_Z - 38.0;

  if (pl.lm1_max > thresh) {
    for (unsigned int i = 0; i < n_act; ++i) {
      const double xm = 1.0 - std::abs(u_arr[i]);
      const double tm1 = (xm * xm) * pl.inv_a2;
      const double lm1 =
          -pl.p * ((tm1 > 1.0) ? std::log(1.0 + tm1) : std::log1p(tm1));
      const double diff = lm1 - mx;
      if (diff > -745.0) {
        sum_wt += w_arr[i] * std::exp(diff);
      }
    }
  }

  if (pl.lp1_max > thresh) {
    for (unsigned int i = 0; i < n_act; ++i) {
      const double xp = 1.0 + std::abs(u_arr[i]);
      const double tp1 = (xp * xp) * pl.inv_a2;
      const double lp1 =
          -pl.p * ((tp1 > 1.0) ? std::log(1.0 + tp1) : std::log1p(tp1));
      const double diff = lp1 - mx;
      if (diff > -745.0) {
        sum_wt += w_arr[i] * std::exp(diff);
      }
    }
  }

  if (pl.ld_max > thresh) {
    double sum_tail_w = 0.0;
    for (unsigned int i = 0; i < n_act; ++i) {
      const double z = 8.0 * (u_arr[i] * u_arr[i]) - 1.0;
      const double two_z = 2.0 * z;
      double b1 = 0.0;
      double b2 = 0.0;
      for (int k = static_cast<int>(WraptChebTable::kN) - 1; k >= 1; --k) {
        const double b0 = two_z * b1 - b2 + pl.cheb_c[k];
        b2 = b1;
        b1 = b0;
      }
      const double rat = z * b1 - b2 + pl.cheb_c[0];
      if (rat > 0.0) {
        sum_tail_w += w_arr[i] * rat;
      }
    }
    const double tail_diff = pl.ld_max - mx;
    if (sum_tail_w > 0.0 && tail_diff > -745.0) {
      sum_wt += sum_tail_w * std::exp(tail_diff);
    }
  }

  if (sum_wt > 0.0 && std::isfinite(sum_wt)) {
    const double log_wt_mix =
        (pl.log_norm_period - log_Z) + mx + std::log(sum_wt);
    if (p_guess <= 0.0) return log_wt_mix;
    const double log_gu = (std::log(p_guess) - log_Z) - pl.log_period;
    const double mx2 = (log_wt_mix > log_gu) ? log_wt_mix : log_gu;
    const double diff = -std::abs(log_wt_mix - log_gu);
    return (diff > -745.0) ? (mx2 + std::log1p(std::exp(diff))) : mx2;
  }

  if (p_guess > 0.0) return (std::log(p_guess) - log_Z) - pl.log_period;
  return JAGS_NEGINF;
}

}  // namespace circmix
}  // namespace jags

#endif  // CIRCMIX_MATH_H_
