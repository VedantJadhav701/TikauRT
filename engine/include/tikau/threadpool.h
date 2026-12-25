// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fixed-size thread pool for data-parallel kernels. The calling thread takes part as thread 0, so a pool of
// size 1 runs everything inline with no synchronisation.
//
// Workers spin briefly after each job (decode issues hundreds of small jobs per token, and waking a sleeping
// thread costs tens of microseconds), then fall back to sleeping on a condition variable so an idle engine
// does not burn battery.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tikau {

class ThreadPool {
 public:
  // cpus: optional CPU ids to pin threads to (thread i -> cpus[i % size]); pinning applies to the workers
  // and, if pin_caller is true, to the calling thread as well. Pinning is best effort (Linux/Android only).
  explicit ThreadPool(int n_threads, const std::vector<int>& cpus = {}, bool pin_caller = false);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_; }
  int active() const { return active_.load(std::memory_order_relaxed); }

  // Threads 0..active-1 call fn(thread_id, active) once; returns when all have finished.
  void run(const std::function<void(int, int)>& fn);

  // Use only the first n threads (1..size()) from the next run() on; the others sleep until reactivated.
  // Call between runs, from the thread that calls run().
  void set_active(int n);

  // Re-pin thread i (0 = the calling thread) to cpus[i % cpus.size()]. Best effort; call between runs from the
  // thread that calls run(). Returns false if any pinning was refused.
  bool repin(const std::vector<int>& cpus);

  // Relative speed of the core thread i is on, for dealing out work (any scale; 1 for all until set). Same rules as repin().
  void set_speeds(const std::vector<int>& s) {
    for (size_t i = 0; i < speeds_.size(); ++i) speeds_[i] = i < s.size() && s[i] > 0 ? s[i] : 1;
  }
  int speed(int id) const { return speeds_[static_cast<size_t>(id)]; }

  // Per-thread time spent inside jobs (seconds), accumulated across runs while timing is on. Read and reset between
  // runs, from the thread that calls run().
  void set_timing(bool on) { timing_ = on; }
  const std::vector<double>& busy() const { return busy_; }
  void reset_busy() { busy_.assign(busy_.size(), 0.0); }

 private:
  void worker(int id);

  int n_;
  std::atomic<int> active_{1};
  uint64_t active_gen_ = 0;  // job generation when set_active last ran (guarded by mu_)
  std::vector<std::atomic<int>> tids_;  // kernel thread id of each worker (0 for the caller's slot)
  std::vector<std::thread> threads_;
  const std::function<void(int, int)>* job_ = nullptr;
  // (job generation << 8) | number of threads taking part in that job, published together so a worker judges
  // whether a job is its own by that job's thread count, never by a count set after it (see worker()).
  std::atomic<uint64_t> state_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;       // active threads waiting for a job
  std::condition_variable cv_idle_;  // inactive ones: not woken by every job, only by set_active
  std::vector<int> cpus_;
  std::vector<int> speeds_;
  bool timing_ = false;
  std::vector<double> busy_;  // slot i written only by thread i during a run
};

// Deals out [0, n) to threads of different speed: each take is the thread's share of half of what is left, at least 1 and
// at most `most` for the fastest and in proportion less for slower ones. So a slow core never sits on a large piece while
// the others wait at the end.
class Dealer {
 public:
  Dealer(const ThreadPool& pool, int64_t n, int64_t most) : pool_(pool), n_(n), most_(most) {
    for (int i = 0; i < pool.active(); ++i) {
      total_ += pool.speed(i);
      top_ = std::max<int64_t>(top_, pool.speed(i));
    }
  }
  bool take(int id, int64_t* begin, int64_t* end) {
    const int64_t s = pool_.speed(id), cap = std::max<int64_t>(1, most_ * s / top_);
    int64_t b = next_.load(std::memory_order_relaxed), e;
    do {
      if (b >= n_) return false;
      e = b + std::min(cap, std::max<int64_t>(1, (n_ - b) * s / (2 * total_)));
    } while (!next_.compare_exchange_weak(b, e, std::memory_order_relaxed));
    *begin = b;
    *end = e;
    return true;
  }

 private:
  const ThreadPool& pool_;
  const int64_t n_, most_;
  int64_t total_ = 0, top_ = 1;
  std::atomic<int64_t> next_{0};
};

// Best-effort: pin the calling thread to one CPU. Returns false if unsupported or refused.
bool pin_current_thread(int cpu);

// fn(begin, end) over ranges that cover [0, n), begin a multiple of step; on the pool's threads if there is a pool with
// more than one active thread and more than one step to do, otherwise one call here. Threads take ranges from a shared
// counter, so a slower one does fewer. fn must give the same result however the ranges are cut.
template <typename Fn>
void parallel_ranges(ThreadPool* pool, int64_t n, int64_t step, const Fn& fn) {
  if (!pool || pool->active() <= 1 || n <= step) {
    if (n > 0) fn(int64_t{0}, n);
    return;
  }
  std::atomic<int64_t> next{0};
  pool->run([&](int, int) {
    for (int64_t b; (b = next.fetch_add(step, std::memory_order_relaxed)) < n;) fn(b, std::min(n, b + step));
  });
}

}  // namespace tikau
