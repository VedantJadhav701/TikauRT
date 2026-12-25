// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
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
#include <cstdint>
#include <string>
#include <vector>

namespace tikau {

class ThreadPool;

struct CpuCore {
  int id;
  int capacity;  // relative speed: the kernel's cpu_capacity, else the max clock in MHz, else 1
};

// The cores to run on, fastest first: those of the allowed cores whose capacity is at least 80% of the fastest
// allowed core's (one tier: big or prime+big, never mixed with little), at most max_threads of them. Ties: higher
// id first. Pure function, for tests.
std::vector<int> plan_cpus(std::vector<CpuCore> allowed, int max_threads);

// Slower cores that help the planned ones (`main`, from plan_cpus) to read a prompt, fastest first, at most max_helpers.
// Two of the allowed cores are always left alone, for the app's own screen and the system. Empty if `main` are already
// the slowest kind (app in the background). Not for one-token decode: it is limited by memory, and slower cores only
// hold it up. Pure function, for tests.
std::vector<int> plan_helpers(std::vector<CpuCore> allowed, const std::vector<int>& main, int max_helpers);

// The CPUs this process may run on now, with their capacities (probes by widening the calling thread's affinity
// and reading back what the kernel allows, then restores it).
std::vector<CpuCore> allowed_cores();

// Which of the planned cores one-token decode runs on. A core can be allowed and fast on paper but give us only part
// of its time (another app is busy on it) or run slower (throttled). Decode splits each matmul evenly, so one such
// core holds every step back, and with decode steps of ~0.2 ms per matmul a thread the OS pauses delays all of them
// (measured: 2 A78 with one busy 13.4 tok/s, the free A78 alone 17.8). The tuner watches how long each thread takes
// for its equal share; when one is consistently slowest it tries decoding without that core for a window and keeps
// the change only if tokens got faster. While reduced it re-tries the full set now and then. Prompt processing is not
// affected (it deals work out dynamically, so a slow core just does less). Pure logic, for tests.
class DecodeTuner {
 public:
  static constexpr int kWindow = 16;          // tokens per measurement window
  static constexpr double kImbalance = 1.25;  // slowest / fastest share, two windows in a row, triggers a trial
  static constexpr double kGain = 0.95;       // a trial is kept if its token time is below 95% of the baseline
  static constexpr int kRetryFull = 256;      // tokens between trials of the full set while reduced
  static constexpr int kBackoff = 8;          // windows without trials after a trial that did not help

  void reset(int n_cores);
  // Plan indices (ascending) of the cores decode uses now.
  const std::vector<int>& cores() const { return cur_trial_ ? trial_ : cur_; }
  // A decode token took `seconds`; share[i] is the time thread i spent on its share (threads in cores() order).
  // Returns true if cores() changed.
  bool record(double seconds, const std::vector<double>& share);
  int changes() const { return changes_; }

 private:
  void clear_window();
  int n_ = 0;
  std::vector<int> cur_, trial_;
  bool cur_trial_ = false;
  double base_ = 0;  // mean token time before the trial
  int win_n_ = 0;
  double win_t_ = 0;
  std::vector<double> win_share_;
  int since_full_ = 0, backoff_ = 0, changes_ = 0;
  int prev_slow_ = -1;     // slowest thread of the previous window if it was imbalanced, else -1
  double prev_mean_ = 0;   // mean token time of the previous window
};

class CpuGovernor {
 public:
  // max_threads: the most threads to use; max_helpers: the most slower cores to add for prompts. The pool's size is the
  // sum of both.
  explicit CpuGovernor(int max_threads, int max_helpers = 0) : max_threads_(max_threads), max_helpers_(max_helpers) {}

  // Call before each eval of n_tok tokens, from the thread that calls pool.run(). Re-plans (set_active + repin) when
  // the calling thread's affinity is no longer the one this governor set, or on the first call; then puts the pool
  // on the planned cores (prompt; with the helpers from kHelpFrom tokens on) or the tuner's cores (one-token decode). Returns true if it re-planned.
  bool check(ThreadPool& pool, int64_t n_tok = 1);
  // After a one-token eval that took `seconds`: feed the decode tuner.
  void decode_done(ThreadPool& pool, double seconds);

  static constexpr int64_t kHelpFrom = 16;

  const std::vector<int>& cpus() const { return cpus_; }
  const std::vector<int>& helpers() const { return helpers_; }
  int replans() const { return replans_; }
  // e.g. "2 thread(s) on cpu7,6 (allowed 0-7)", plus "; decode on cpu6" while the tuner has dropped a core.
  std::string describe() const;

 private:
  void apply(ThreadPool& pool, const std::vector<int>& use);
  int max_threads_, max_helpers_;
  std::vector<int> cpus_;     // planned cores, fastest first
  std::vector<int> helpers_;  // slower ones, for prompts
  std::vector<CpuCore> allowed_;
  std::vector<int> applied_;  // cores the pool is on now
  DecodeTuner tuner_;
  int replans_ = 0;
  std::string desc_;
};

}  // namespace tikau
