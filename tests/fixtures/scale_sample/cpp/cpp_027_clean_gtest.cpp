#include "numeric/percentile.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

class PercentileTest : public ::testing::Test {
 protected:
  std::vector<double> values_ = {3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0};
};

TEST_F(PercentileTest, MedianOfEvenSampleIsInterior) {
  const double median = numeric::Median(values_);
  EXPECT_GE(median, 3.0);
  EXPECT_LE(median, 4.0);
}

TEST_F(PercentileTest, RejectsFractionOutsideUnitInterval) {
  const std::vector<double> result = numeric::Percentiles(values_, {-0.5, 1.5});
  EXPECT_TRUE(result.empty());
}

TEST_F(PercentileTest, EmptyInputYieldsEmptyOutput) {
  const std::vector<double> empty;
  EXPECT_TRUE(numeric::Percentiles(empty, {0.5}).empty());
  EXPECT_DOUBLE_EQ(numeric::Median(empty), 0.0);
}

}  // namespace
