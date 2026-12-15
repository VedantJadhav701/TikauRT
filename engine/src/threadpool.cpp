#include "mie/threadpool.h"

#include <chrono>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <unistd.h>
#endif

namespace mie {

namespace {
// Spin this long after the last job before sleeping. Long enough to cover the gap between two kernels in a
// decode step, short enough that an idle engine stops using the CPU almost at once.
constexpr auto kSpinFor = std::chrono::microseconds(2000);

inline void cpu_relax() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}
}  // namespace

bool pin_current_thread(int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
  (void)cpu;
  return false;
#endif
}

ThreadPool::ThreadPool(int n_threads, const std::vector<int>& cpus, bool pin_caller)
    : n_(n_threads < 1 ? 1 : n_threads), cpus_(cpus) {
  if (pin_caller && !cpus_.empty()) pin_current_thread(cpus_[0]);
  for (int i = 1; i < n_; ++i) threads_.emplace_back(&ThreadPool::worker, this, i);
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_.store(true);
    generation_.fetch_add(1);
  }
  cv_.notify_all();
  for (auto& t : threads_) t.join();
}

void ThreadPool::run(const std::function<void(int, int)>& fn) {
  if (n_ == 1) {
    fn(0, 1);
    return;
  }
  job_ = &fn;
  pending_.store(n_ - 1, std::memory_order_relaxed);
  {
    // Publishing under the mutex guarantees a worker that is about to sleep sees the new generation.
    std::lock_guard<std::mutex> lock(mu_);
    generation_.fetch_add(1, std::memory_order_release);
  }
  cv_.notify_all();
  fn(0, n_);
  while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
  job_ = nullptr;
}

void ThreadPool::worker(int id) {
  if (!cpus_.empty()) pin_current_thread(cpus_[static_cast<size_t>(id) % cpus_.size()]);
  uint64_t seen = 0;
  for (;;) {
    // Spin for a while, then sleep until the generation changes.
    const auto spin_until = std::chrono::steady_clock::now() + kSpinFor;
    uint64_t g = generation_.load(std::memory_order_acquire);
    while (g == seen && std::chrono::steady_clock::now() < spin_until) {
      for (int i = 0; i < 64 && g == seen; ++i) {
        cpu_relax();
        g = generation_.load(std::memory_order_acquire);
      }
    }
    if (g == seen) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
      g = generation_.load(std::memory_order_acquire);
    }
    seen = g;
    if (stop_.load()) return;
    (*job_)(id, n_);
    pending_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

}  // namespace mie
