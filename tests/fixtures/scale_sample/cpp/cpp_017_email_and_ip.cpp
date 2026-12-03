#include "agent/endpoint.h"

#include <string>

namespace agent {

namespace {
constexpr char kOperatorEmail[] = "j.rivera@acme-corp.io";
constexpr char kCollectorHost[] = "10.42.7.19";
constexpr int kCollectorPort = 9090;
}  // namespace

std::string MetricsEndpoint() {
  return std::string("http://") + kCollectorHost + ":" +
         std::to_string(kCollectorPort) + "/metrics";
}

std::string OperatorContact() { return kOperatorEmail; }

}  // namespace agent
