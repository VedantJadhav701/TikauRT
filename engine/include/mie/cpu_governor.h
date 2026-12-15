#pragma once
// CPU governor: keeps the engine's threads on the fastest cores Android currently allows.
//
// Android moves an app between cpusets as it goes to the background and back (on the Moto G54, "top-app" is
// cpu 0-7 and "foreground" cpu 0-6: one of the two big cores goes away). The kernel then resets every thread's
// affinity to the new set, silently: our pinning is gone and an even split of the work waits on a little core
// (measured: -64% decode, bench/results/2026-12-15_app_background.md). The governor notices (one
// sched_getaffinity per eval), finds the allowed cores, and re-plans: as many threads as there are cores in the
// fastest tier, pinned to them. Thread count never changes results (rows and attention queries are computed
// independently of how they are split).
#include <string>
#include <vector>

namespace mie {

class ThreadPool;

struct CpuCore {
  int id;
  int capacity;  // relative speed: the kernel's cpu_capacity, else the max clock in MHz, else 1
};

// The cores to run on, fastest first: those of the allowed cores whose capacity is at least 80% of the fastest
// allowed core's (one tier: big or prime+big, never mixed with little), at most max_threads of them. Ties: higher
// id first. Pure function, for tests.
std::vector<int> plan_cpus(std::vector<CpuCore> allowed, int max_threads);

// The CPUs this process may run on now, with their capacities (probes by widening the calling thread's affinity
// and reading back what the kernel allows, then restores it).
std::vector<CpuCore> allowed_cores();

class CpuGovernor {
 public:
  // max_threads: the most threads to use (the pool's size).
  explicit CpuGovernor(int max_threads) : max_threads_(max_threads) {}

  // Call before each batch of work from the thread that calls pool.run(). Re-plans (set_active + repin) when the
  // calling thread's affinity is no longer the one this governor set, or on the first call. Returns true if it
  // re-planned.
  bool check(ThreadPool& pool);

  const std::vector<int>& cpus() const { return cpus_; }
  int replans() const { return replans_; }
  // e.g. "2 threads on cpu7,6 (allowed 0-7)"
  const std::string& describe() const { return desc_; }

 private:
  int max_threads_;
  std::vector<int> cpus_;
  int replans_ = 0;
  std::string desc_;
};

}  // namespace mie
