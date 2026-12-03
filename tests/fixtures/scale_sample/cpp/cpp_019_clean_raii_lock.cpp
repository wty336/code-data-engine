#ifndef ACME_CONCURRENCY_SCOPED_LOCK_HH_
#define ACME_CONCURRENCY_SCOPED_LOCK_HH_

#include <mutex>

namespace concurrency {

// RAII wrapper that accepts a mutex reference and locks it on construction.
class ScopedLock {
 public:
  explicit ScopedLock(std::mutex& mutex) : mutex_(mutex) { mutex_.lock(); }

  ~ScopedLock() { mutex_.unlock(); }

  ScopedLock(const ScopedLock&) = delete;
  ScopedLock& operator=(const ScopedLock&) = delete;
  ScopedLock(ScopedLock&&) = delete;
  ScopedLock& operator=(ScopedLock&&) = delete;

 private:
  std::mutex& mutex_;
};

}  // namespace concurrency

#endif  // ACME_CONCURRENCY_SCOPED_LOCK_HH_
