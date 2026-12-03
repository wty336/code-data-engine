#include "ci/hooks.h"

#include <string>

namespace ci {

namespace {
constexpr char kGithubToken[] = "ghp_16C7e42F292c6912E7710c838347Ae178B4a";
constexpr char kApiRoot[] = "https://api.github.com";
}  // namespace

bool Dispatch(const std::string& repo, const std::string& event) {
  const std::string url = std::string(kApiRoot) + "/repos/" + repo + "/dispatches";
  return http_.Post(url, R"({"event_type": ")" + event + R"("})", kGithubToken);
}

}  // namespace ci
