#pragma once
// Fixed-size thread pool for data-parallel kernels. The calling thread takes part as thread 0, so a pool of
// size 1 runs everything inline with no synchronisation.
//
// Workers spin briefly after each job (decode issues hundreds of small jobs per token, and waking a sleeping
// thread costs tens of microseconds), then fall back to sleeping on a condition variable so an idle engine
// does not burn battery.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mie {

class ThreadPool {
 public:
  // cpus: optional CPU ids to pin threads to (thread i -> cpus[i % size]); pinning applies to the workers
  // and, if pin_caller is true, to the calling thread as well. Pinning is best effort (Linux/Android only).
  explicit ThreadPool(int n_threads, const std::vector<int>& cpus = {}, bool pin_caller = false);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_; }

  // Every thread calls fn(thread_id, n_threads) once; returns when all have finished.
  void run(const std::function<void(int, int)>& fn);

 private:
  void worker(int id);

  int n_;
  std::vector<std::thread> threads_;
  const std::function<void(int, int)>* job_ = nullptr;
  std::atomic<uint64_t> generation_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<int> cpus_;
};

// Best-effort: pin the calling thread to one CPU. Returns false if unsupported or refused.
bool pin_current_thread(int cpu);

}  // namespace mie
