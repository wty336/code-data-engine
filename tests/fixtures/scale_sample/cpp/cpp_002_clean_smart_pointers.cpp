#ifndef ACME_ARENA_POOL_HPP_
#define ACME_ARENA_POOL_HPP_

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace arena {

// A fixed chunk pool that hands out typed slots without per-object new.
template <typename T, std::size_t ChunkSize = 1024>
class Pool {
 public:
  Pool() = default;

  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  Pool(Pool&&) noexcept = default;
  Pool& operator=(Pool&&) noexcept = default;

  template <typename... Args>
  T* Create(Args&&... args) {
    if (used_ == ChunkSize) {
      blocks_.push_back(std::make_unique<T[]>(ChunkSize));
      used_ = 0;
    }
    T* slot = &blocks_.back()[used_++];
    return new (slot) T(std::forward<Args>(args)...);
  }

  std::size_t Capacity() const { return blocks_.size() * ChunkSize; }

  std::size_t Used() const {
    return blocks_.empty() ? 0 : (blocks_.size() - 1) * ChunkSize + used_;
  }

 private:
  std::vector<std::unique_ptr<T[]>> blocks_;
  std::size_t used_ = ChunkSize;
};

}  // namespace arena

#endif  // ACME_ARENA_POOL_HPP_
