// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/threadpool.h"

#include <chrono>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <unistd.h>
#endif

namespace tikau {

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

namespace {
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool pin_thread(int tid, int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(tid, sizeof(set), &set) == 0;
#else
  (void)tid;
  (void)cpu;
  return false;
#endif
}
}  // namespace

bool pin_current_thread(int cpu) { return pin_thread(0, cpu); }

ThreadPool::ThreadPool(int n_threads, const std::vector<int>& cpus, bool pin_caller)
    : n_(n_threads < 1 ? 1 : n_threads > 255 ? 255 : n_threads), tids_(static_cast<size_t>(n_)), cpus_(cpus), speeds_(static_cast<size_t>(n_), 1), busy_(static_cast<size_t>(n_), 0.0) {
  active_.store(n_);
  for (auto& t : tids_) t.store(0);
  if (pin_caller && !cpus_.empty()) pin_current_thread(cpus_[0]);
  for (int i = 1; i < n_; ++i) threads_.emplace_back(&ThreadPool::worker, this, i);
  // Wait until every worker has published its thread id, so repin() can reach all of them.
  for (int i = 1; i < n_; ++i)
    while (tids_[static_cast<size_t>(i)].load(std::memory_order_acquire) == 0) std::this_thread::yield();
}

void ThreadPool::set_active(int n) {
  n = n < 1 ? 1 : n > n_ ? n_ : n;
  {
    std::lock_guard<std::mutex> lock(mu_);
    active_.store(n, std::memory_order_release);
    active_gen_ = state_.load(std::memory_order_acquire) >> 8;
  }
  cv_idle_.notify_all();  // reactivated workers wake up
  cv_.notify_all();       // deactivated ones that were waiting for a job move over
}

bool ThreadPool::repin(const std::vector<int>& cpus) {
  if (cpus.empty()) return false;
  cpus_ = cpus;
  bool ok = pin_thread(0, cpus[0]);
  for (int i = 1; i < n_; ++i) ok = pin_thread(tids_[static_cast<size_t>(i)].load(), cpus[static_cast<size_t>(i) % cpus.size()]) && ok;
  return ok;
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_.store(true);
    state_.store(((state_.load() >> 8) + 1) << 8);  // a new generation that includes nobody
  }
  cv_.notify_all();
  cv_idle_.notify_all();
  for (auto& t : threads_) t.join();
}

void ThreadPool::run(const std::function<void(int, int)>& fn) {
  const int na = active_.load(std::memory_order_relaxed);
  if (na == 1) {
    if (timing_) {
      const double t = now_s();
      fn(0, 1);
      busy_[0] += now_s() - t;
    } else {
      fn(0, 1);
    }
    return;
  }
  job_ = &fn;
  pending_.store(na - 1, std::memory_order_relaxed);
  {
    // Publishing under the mutex guarantees a worker that is about to sleep sees the new generation.
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t g = (state_.load(std::memory_order_relaxed) >> 8) + 1;
    state_.store((g << 8) | static_cast<uint64_t>(na), std::memory_order_release);
  }
  cv_.notify_all();
  if (timing_) {
    const double t = now_s();
    fn(0, na);
    busy_[0] += now_s() - t;
  } else {
    fn(0, na);
  }
  while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
  job_ = nullptr;
}

void ThreadPool::worker(int id) {
#if defined(__linux__) || defined(__ANDROID__)
  const int tid = static_cast<int>(gettid());
#else
  const int tid = id;
#endif
  if (!cpus_.empty()) pin_current_thread(cpus_[static_cast<size_t>(id) % cpus_.size()]);
  uint64_t seen = state_.load(std::memory_order_acquire) >> 8;
  tids_[static_cast<size_t>(id)].store(tid, std::memory_order_release);
  for (;;) {
    if (id >= active_.load(std::memory_order_acquire)) {
      // Inactive: sleep (no spinning on a core the active threads may need) until reactivated or stopped.
      std::unique_lock<std::mutex> lock(mu_);
      cv_idle_.wait(lock, [&] { return stop_.load() || id < active_.load(std::memory_order_acquire); });
      if (stop_.load()) return;
      seen = active_gen_;  // jobs published after set_active are ours (one may already be out)
      continue;
    }
    // Spin for a while, then sleep until the generation changes.
    const auto spin_until = std::chrono::steady_clock::now() + kSpinFor;
    uint64_t s = state_.load(std::memory_order_acquire);
    while ((s >> 8) == seen && std::chrono::steady_clock::now() < spin_until) {
      for (int i = 0; i < 64 && (s >> 8) == seen; ++i) {
        cpu_relax();
        s = state_.load(std::memory_order_acquire);
      }
    }
    if ((s >> 8) == seen) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] {
        return (state_.load(std::memory_order_acquire) >> 8) != seen || id >= active_.load(std::memory_order_acquire);
      });
      s = state_.load(std::memory_order_acquire);
    }
    if (stop_.load()) return;
    if ((s >> 8) == seen) continue;  // woken by set_active: deactivated, or nothing new yet
    seen = s >> 8;
    // Take part only if this generation's own thread count includes us. That count was published together with the
    // generation, so it cannot be a later one: a worker paused here while the caller finished this job, changed the
    // count and published the next job must not run that next job as if it were this one. If we are included, the
    // caller waits for us, so job_ stays this generation's job until we decrement pending_.
    const int na = static_cast<int>(s & 0xff);
    if (id >= na) continue;
    if (timing_) {
      const double t = now_s();
      (*job_)(id, na);
      busy_[static_cast<size_t>(id)] += now_s() - t;
    } else {
      (*job_)(id, na);
    }
    pending_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

}  // namespace tikau
