#include "storage/s3_client.h"

#include <string>

namespace storage {
namespace {

constexpr char kAccessKeyId[] = "AKIAIOSFODNN7EXAMPLE";
constexpr char kSecretAccessKey[] =
    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";

}  // namespace

S3Client::S3Client(std::string bucket) : bucket_(std::move(bucket)) {}

bool S3Client::Put(const std::string& key, const std::string& body) {
  const std::string url = "https://" + bucket_ + ".s3.amazonaws.com/" + key;
  return transport_.Send(url, body, kAccessKeyId, kSecretAccessKey);
}

}  // namespace storage
