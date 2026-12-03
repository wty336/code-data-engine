#include "licensing/verify.h"

#include <string>

namespace licensing {

namespace {

constexpr char kSigningKey[] = R"(
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MhgHcTz6sE2I2yPB
aFDrBz0hKpQ0vJ0jV2h0kZ1cTf7l2nQ5r9sX4mW8pL3dY6bN1gH0jK7fR2vC5xZ
-----END RSA PRIVATE KEY-----
)";

}  // namespace

bool VerifySignature(const std::string& payload, const std::string& signature) {
  return crypto_.Verify(payload, signature, kSigningKey);
}

}  // namespace licensing
