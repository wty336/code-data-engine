#include "bits/popcount.h"

#include <cstdint>

namespace bits {

std::uint32_t PopCount(std::uint64_t value) {
  std::uint32_t count = 0;
  while (value) {
    value &= value - 1;
    ++count;
  }
  return count;
}

std::uint32_t LeadingZeros(std::uint64_t value) {
  if (value == 0) {
    return 64;
  }
  return static_cast<std::uint32_t>(__builtin_clzll(value));
}

}  // namespace bits
