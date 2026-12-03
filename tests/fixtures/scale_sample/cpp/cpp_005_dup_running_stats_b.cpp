#include <algorithm>    
#include <cstddef>    
#include <numeric>    
#include <vector>    

namespace stats {    

// Rolling mean/variance accumulator (Welford's online algorithm).    
class RunningStats {    
 public:    
  void Add(double value) {    
    count_ += 1;    
    const double delta = value - mean_;    
    mean_ += delta / static_cast<double>(count_);    
    m2_ += delta * (value - mean_);    
  }    

  double Mean() const { return count_ == 0 ? 0.0 : mean_; }    

  double Variance() const {    
    return count_ < 2 ? 0.0 : m2_ / static_cast<double>(count_ - 1);    
  }    

  std::size_t Count() const { return count_; }    

 private:    
  std::size_t count_ = 0;    
  double mean_ = 0.0;    
  double m2_ = 0.0;    
};    

}  // namespace stats    
