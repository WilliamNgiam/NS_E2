#include <module/Module.h>

#include "distributions/DCircMix.h"
#include "distributions/DCircMixVP.h"

namespace jags {
namespace circmix {

class CIRCMIXModule : public Module {
 public:
  CIRCMIXModule();
  ~CIRCMIXModule() override;
};

CIRCMIXModule::CIRCMIXModule() : Module("circmix") {
  insert(new DCircMix("dcircmix"));
  insert(new DCircMixVP("dcircmix_vp"));
}

CIRCMIXModule::~CIRCMIXModule() {
  std::vector<Distribution *> const &dvec = distributions();
  for (unsigned int i = 0; i < dvec.size(); ++i) {
    delete dvec[i];
  }
}

}  // namespace circmix
}  // namespace jags

jags::circmix::CIRCMIXModule _circmix_module;
