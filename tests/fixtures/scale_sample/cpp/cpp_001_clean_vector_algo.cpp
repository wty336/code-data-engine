#include "numeric/percentile.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace numeric {

std::vector<double> Percentiles(const std::vector<double>& values,
                                const std::vector<double>& fractions) {
  if (values.empty() || fractions.empty()) {
    return {};
  }
  std::vector<double> sorted(values);
  std::sort(sorted.begin(), sorted.end());

  std::vector<double> result;
  result.reserve(fractions.size());
  for (const double fraction : fractions) {
    if (fraction < 0.0 || fraction > 1.0) {
      continue;
    }
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(sorted.size() - 1));
    result.push_back(sorted[index]);
  }
  return result;
}

double Median(const std::vector<double>& values) {
  const std::vector<double> medians = Percentiles(values, {0.5});
  return medians.empty() ? 0.0 : medians.front();
}

}  // namespace numeric
