#ifndef DCIRCMIX_VP_H_
#define DCIRCMIX_VP_H_

#include <distribution/VectorDist.h>
#include <string>
#include <vector>

namespace jags {
namespace circmix {

// Exact Variable-Precision Circular Wrapped-Normal + Continuous Uniform Mixture
// distribution (van den Berg et al., 2012, 2014):
//
// Precision J = 1 / sigma_t^2 is drawn from Gamma(mean = 1/sigma^2, scale = tau),
// analytically marginalized to a wrapped Student-t mixture with scale sigma and
// degrees of freedom nu = 2 / (sigma^2 * tau). Collapses identically to fixed-
// precision dcircmix at tau = 0.
//
//   6-argument form (domain [0, period)):
//     y ~ dcircmix_vp(mu_vec, sigma, tau, w_vec, p_guess, period)
//
//   7-argument form (domain [lower, upper), period = upper - lower):
//     y ~ dcircmix_vp(mu_vec, sigma, tau, w_vec, p_guess, lower, upper)
//
// Parameters:
//   0: mu_vec  [M >= 1] - component means (any real values)
//   1: sigma   [1]      - characteristic SD at mean precision: sigma = 1/sqrt(J_bar) (> 0)
//   2: tau     [1]      - Gamma scale parameter on precision J (>= 0; 0 = fixed precision)
//   3: w_vec   [M]      - non-negative component weights (zeros allowed)
//   4: p_guess [1]      - non-negative uniform guess weight (0 for No-Guess models)
//   5: period  [1]      - (6-arg) circular period P > 0  |  (7-arg) domain lower bound
//   6: upper   [1]      - (7-arg only) domain upper bound (> lower)
//
// Observed / sampled value:
//   y          [1]      - scalar circular angle on [0, period] or [lower, upper]
class DCircMixVP : public VectorDist {
 public:
  explicit DCircMixVP(std::string const &name);

  double logDensity(double const *x, unsigned int length, PDFType type,
                    std::vector<double const *> const &parameters,
                    std::vector<unsigned int> const &lengths,
                    double const *lbound, double const *ubound) const override;

  void randomSample(double *x, unsigned int length,
                    std::vector<double const *> const &parameters,
                    std::vector<unsigned int> const &lengths,
                    double const *lbound, double const *ubound,
                    RNG *rng) const override;

  void typicalValue(double *x, unsigned int length,
                    std::vector<double const *> const &parameters,
                    std::vector<unsigned int> const &lengths,
                    double const *lbound, double const *ubound) const override;

  void support(double *lower, double *upper, unsigned int length,
               std::vector<double const *> const &params,
               std::vector<unsigned int> const &lengths) const override;

  bool isSupportFixed(std::vector<bool> const &fixmask) const override;

  bool checkParameterLength(
      std::vector<unsigned int> const &lengths) const override;

  bool checkParameterValue(
      std::vector<double const *> const &parameters,
      std::vector<unsigned int> const &lengths) const override;

  unsigned int length(std::vector<unsigned int> const &lengths) const override;
};

}  // namespace circmix
}  // namespace jags

#endif  // DCIRCMIX_VP_H_
