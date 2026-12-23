#include "DCircMixVP.h"

#include <cmath>
#include <vector>

#include <JRmath.h>
#include <rng/RNG.h>
#include <util/nainf.h>

#include "../CircMixMath.h"

namespace jags {
namespace circmix {

namespace {

inline void extract_vp_domain(std::vector<double const *> const &par,
                              std::vector<unsigned int> const &lengths,
                              double &lower, double &upper, double &period) {
  if (lengths.size() == 6) {
    lower = 0.0;
    period = par[5][0];
    upper = period;
  } else {
    lower = par[5][0];
    upper = par[6][0];
    period = upper - lower;
  }
}

}  // namespace

// npar = 0 enables variadic 6-argument ([0, period)) and 7-argument ([lower, upper)) calls
DCircMixVP::DCircMixVP(std::string const &name) : VectorDist(name, 0) {}

bool DCircMixVP::checkParameterLength(
    std::vector<unsigned int> const &lengths) const {
  const std::size_t npar = lengths.size();
  if (npar != 6 && npar != 7) return false;
  const unsigned int M = lengths[0];
  if (M < 1) return false;            // mu_vec[1:M]
  if (lengths[1] != 1) return false;  // sigma
  if (lengths[2] != 1) return false;  // tau
  if (lengths[3] != M) return false;  // w_vec[1:M]
  if (lengths[4] != 1) return false;  // p_guess
  if (lengths[5] != 1) return false;  // period (6-arg) or lower (7-arg)
  if (npar == 7 && lengths[6] != 1) return false;  // upper (7-arg)
  return true;
}

bool DCircMixVP::checkParameterValue(
    std::vector<double const *> const &par,
    std::vector<unsigned int> const &lengths) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double sigma = par[1][0];
  const double tau = par[2][0];
  const double *w_vec = par[3];
  const double p_guess = par[4][0];

  if (!std::isfinite(sigma) || sigma <= 0.0) return false;
  if (!std::isfinite(tau) || tau < 0.0) return false;
  if (!std::isfinite(p_guess) || p_guess < 0.0) return false;

  double Z = p_guess;
  for (unsigned int m = 0; m < M; ++m) {
    if (!std::isfinite(mu_vec[m])) return false;
    if (!std::isfinite(w_vec[m]) || w_vec[m] < 0.0) return false;
    Z += w_vec[m];
  }
  if (!std::isfinite(Z) || Z <= 0.0) return false;

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_vp_domain(par, lengths, lower, upper, period);
  if (!std::isfinite(lower) || !std::isfinite(upper) ||
      !std::isfinite(period)) {
    return false;
  }
  if (period <= 0.0) return false;

  return true;
}

unsigned int DCircMixVP::length(
    std::vector<unsigned int> const & /*lengths*/) const {
  return 1u;
}

double DCircMixVP::logDensity(double const *x, unsigned int /*length*/,
                              PDFType /*type*/,
                              std::vector<double const *> const &par,
                              std::vector<unsigned int> const &lengths,
                              double const *lbound,
                              double const *ubound) const {
  const double y = x[0];
  if (!std::isfinite(y)) return JAGS_NEGINF;

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_vp_domain(par, lengths, lower, upper, period);

  // Allow tiny tolerance on exact periodic boundary endpoints (e.g. response = 180 deg -> pi)
  const double tol = 1e-12 * period;
  if (y < lower - tol || y > upper + tol) return JAGS_NEGINF;
  if (lbound != nullptr && y < *lbound) return JAGS_NEGINF;
  if (ubound != nullptr && y > *ubound) return JAGS_NEGINF;

  return log_circmix_vp_pdf(y, par[0], lengths[0], par[1][0], par[2][0], par[3],
                            par[4][0], period);
}

void DCircMixVP::randomSample(double *x, unsigned int /*length*/,
                              std::vector<double const *> const &par,
                              std::vector<unsigned int> const &lengths,
                              double const * /*lbound*/,
                              double const * /*ubound*/, RNG *rng) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double sigma = par[1][0];
  const double tau = par[2][0];
  const double *w_vec = par[3];
  const double p_guess = par[4][0];

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_vp_domain(par, lengths, lower, upper, period);

  double Z = p_guess;
  for (unsigned int m = 0; m < M; ++m) {
    Z += w_vec[m];
  }

  const double u = rng->uniform() * Z;
  double cum = 0.0;
  for (unsigned int m = 0; m < M; ++m) {
    cum += w_vec[m];
    if (u < cum) {
      double eps;
      if (tau <= 0.0) {
        eps = sigma * rng->normal();
      } else {
        const double nu = 2.0 / (sigma * sigma * tau);
        if (!std::isfinite(nu) || nu > 1e12) {
          eps = sigma * rng->normal();
        } else if (nu < 1e-10) {
          x[0] = lower + period * rng->uniform();
          return;
        } else {
          // Exact Student-t draw via hierarchical Gamma precision:
          // g ~ Gamma(shape = nu/2, scale = 2/nu) => E[g] = 1, eps = sigma * Z / sqrt(g)
          const double g = rgamma(0.5 * nu, 2.0 / nu, rng);
          if (!(g > 0.0) || !std::isfinite(g)) {
            x[0] = lower + period * rng->uniform();
            return;
          }
          eps = sigma * rng->normal() / std::sqrt(g);
        }
      }
      // Guard against fmod precision loss for huge outliers at tiny nu
      if (!std::isfinite(eps) || std::abs(eps) > 1e9 * period) {
        x[0] = lower + period * rng->uniform();
      } else {
        x[0] = wrap_to_interval(mu_vec[m] + eps, lower, period);
      }
      return;
    }
  }

  // Uniform guess component on [lower, upper)
  x[0] = lower + period * rng->uniform();
}

void DCircMixVP::typicalValue(double *x, unsigned int /*length*/,
                              std::vector<double const *> const &par,
                              std::vector<unsigned int> const &lengths,
                              double const * /*lbound*/,
                              double const * /*ubound*/) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double *w_vec = par[3];

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_vp_domain(par, lengths, lower, upper, period);

  double best_w = 0.0;
  unsigned int best_m = 0;
  for (unsigned int m = 0; m < M; ++m) {
    if (w_vec[m] > best_w) {
      best_w = w_vec[m];
      best_m = m;
    }
  }

  if (best_w > 0.0) {
    x[0] = wrap_to_interval(mu_vec[best_m], lower, period);
  } else {
    x[0] = lower + 0.5 * period;
  }
}

void DCircMixVP::support(double *lower_out, double *upper_out,
                         unsigned int /*length*/,
                         std::vector<double const *> const &par,
                         std::vector<unsigned int> const &lengths) const {
  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_vp_domain(par, lengths, lower, upper, period);
  lower_out[0] = lower;
  upper_out[0] = upper;
}

bool DCircMixVP::isSupportFixed(std::vector<bool> const &fixmask) const {
  if (fixmask.size() == 6) {
    return fixmask[5];
  }
  return fixmask[5] && fixmask[6];
}

}  // namespace circmix
}  // namespace jags
