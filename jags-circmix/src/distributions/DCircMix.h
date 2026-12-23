#ifndef DCIRCMIX_H_
#define DCIRCMIX_H_

#include <distribution/VectorDist.h>
#include <string>
#include <vector>

namespace jags {
namespace circmix {

// Exact Circular Wrapped-Normal + Continuous Uniform Mixture distribution:
//
//   5-argument form (domain [0, period)):
//     y ~ dcircmix(mu_vec, sigma, w_vec, p_guess, period)
//
//   6-argument form (domain [lower, upper), period = upper - lower):
//     y ~ dcircmix(mu_vec, sigma, w_vec, p_guess, lower, upper)
//
// Parameters:
//   0: mu_vec  [M >= 1] - wrapped-Normal component means (any real values)
//   1: sigma   [1]      - wrapped-Normal standard deviation (> 0)
//   2: w_vec   [M]      - non-negative component weights (zeros allowed)
//   3: p_guess [1]      - non-negative uniform guess weight (0 for Pure-Swap H0)
//   4: period  [1]      - (5-arg) circular period P > 0  |  (6-arg) domain lower bound
//   5: upper   [1]      - (6-arg only) domain upper bound (> lower)
//
// Observed / sampled value:
//   y          [1]      - scalar circular angle on [0, period] or [lower, upper]
class DCircMix : public VectorDist {
 public:
  explicit DCircMix(std::string const &name);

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

#endif  // DCIRCMIX_H_
