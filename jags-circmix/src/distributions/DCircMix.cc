#include "DCircMix.h"

#include <cmath>
#include <vector>

#include <rng/RNG.h>
#include <util/nainf.h>

#include "../CircMixMath.h"

namespace jags {
namespace circmix {

namespace {

inline void extract_domain(std::vector<double const *> const &par,
                           std::vector<unsigned int> const &lengths,
                           double &lower, double &upper, double &period) {
  if (lengths.size() == 5) {
    lower = 0.0;
    period = par[4][0];
    upper = period;
  } else {
    lower = par[4][0];
    upper = par[5][0];
    period = upper - lower;
  }
}

}  // namespace

// npar = 0 enables variadic 5-argument ([0, period)) and 6-argument ([lower, upper)) calls
DCircMix::DCircMix(std::string const &name) : VectorDist(name, 0) {}

bool DCircMix::checkParameterLength(
    std::vector<unsigned int> const &lengths) const {
  const std::size_t npar = lengths.size();
  if (npar != 5 && npar != 6) return false;
  const unsigned int M = lengths[0];
  if (M < 1) return false;          // mu_vec[1:M]
  if (lengths[1] != 1) return false;  // sigma
  if (lengths[2] != M) return false;  // w_vec[1:M]
  if (lengths[3] != 1) return false;  // p_guess
  if (lengths[4] != 1) return false;  // period (5-arg) or lower (6-arg)
  if (npar == 6 && lengths[5] != 1) return false;  // upper (6-arg)
  return true;
}

bool DCircMix::checkParameterValue(
    std::vector<double const *> const &par,
    std::vector<unsigned int> const &lengths) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double sigma = par[1][0];
  const double *w_vec = par[2];
  const double p_guess = par[3][0];

  if (!std::isfinite(sigma) || sigma <= 0.0) return false;
  if (!std::isfinite(p_guess) || p_guess < 0.0) return false;

  double Z = p_guess;
  for (unsigned int m = 0; m < M; ++m) {
    if (!std::isfinite(mu_vec[m])) return false;
    if (!std::isfinite(w_vec[m]) || w_vec[m] < 0.0) return false;
    Z += w_vec[m];
  }
  if (!std::isfinite(Z) || Z <= 0.0) return false;

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_domain(par, lengths, lower, upper, period);
  if (!std::isfinite(lower) || !std::isfinite(upper) || !std::isfinite(period)) {
    return false;
  }
  if (period <= 0.0) return false;

  return true;
}

unsigned int DCircMix::length(
    std::vector<unsigned int> const & /*lengths*/) const {
  return 1u;
}

double DCircMix::logDensity(double const *x, unsigned int /*length*/,
                            PDFType /*type*/,
                            std::vector<double const *> const &par,
                            std::vector<unsigned int> const &lengths,
                            double const *lbound, double const *ubound) const {
  const double y = x[0];
  if (!std::isfinite(y)) return JAGS_NEGINF;

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_domain(par, lengths, lower, upper, period);

  // Allow tiny tolerance on exact periodic boundary endpoints (e.g. response = 180 deg -> pi)
  const double tol = 1e-12 * period;
  if (y < lower - tol || y > upper + tol) return JAGS_NEGINF;
  if (lbound != nullptr && y < *lbound) return JAGS_NEGINF;
  if (ubound != nullptr && y > *ubound) return JAGS_NEGINF;

  return log_circmix_pdf(y, par[0], lengths[0], par[1][0], par[2], par[3][0],
                         period);
}

void DCircMix::randomSample(double *x, unsigned int /*length*/,
                            std::vector<double const *> const &par,
                            std::vector<unsigned int> const &lengths,
                            double const * /*lbound*/,
                            double const * /*ubound*/, RNG *rng) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double sigma = par[1][0];
  const double *w_vec = par[2];
  const double p_guess = par[3][0];

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_domain(par, lengths, lower, upper, period);

  double Z = p_guess;
  for (unsigned int m = 0; m < M; ++m) {
    Z += w_vec[m];
  }

  const double u = rng->uniform() * Z;
  double cum = 0.0;
  for (unsigned int m = 0; m < M; ++m) {
    cum += w_vec[m];
    if (u < cum) {
      const double raw = mu_vec[m] + sigma * rng->normal();
      x[0] = wrap_to_interval(raw, lower, period);
      return;
    }
  }

  // Uniform guess component on [lower, upper)
  x[0] = lower + period * rng->uniform();
}

void DCircMix::typicalValue(double *x, unsigned int /*length*/,
                            std::vector<double const *> const &par,
                            std::vector<unsigned int> const &lengths,
                            double const * /*lbound*/,
                            double const * /*ubound*/) const {
  const unsigned int M = lengths[0];
  const double *mu_vec = par[0];
  const double *w_vec = par[2];

  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_domain(par, lengths, lower, upper, period);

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

void DCircMix::support(double *lower_out, double *upper_out,
                       unsigned int /*length*/,
                       std::vector<double const *> const &par,
                       std::vector<unsigned int> const &lengths) const {
  double lower = 0.0, upper = 0.0, period = 0.0;
  extract_domain(par, lengths, lower, upper, period);
  lower_out[0] = lower;
  upper_out[0] = upper;
}

bool DCircMix::isSupportFixed(std::vector<bool> const &fixmask) const {
  if (fixmask.size() == 5) {
    return fixmask[4];
  }
  return fixmask[4] && fixmask[5];
}

}  // namespace circmix
}  // namespace jags
