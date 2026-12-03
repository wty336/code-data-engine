#include "hpc/reduce.h"

#include <numeric>

namespace hpc {

double Sum(const double* values, std::size_t count) {
  return std::accumulate(values, values + count, 0.0);
}

double Mean(const double* values, std::size_t count) {
  if (count == 0) {
    return 0.0;
  }
  return Sum(values, count) / static_cast<double>(count);
}

}  // namespace hpc
