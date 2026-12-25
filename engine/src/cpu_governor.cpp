// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/cpu_governor.h"

#include <algorithm>
#include <cstdio>
#include <thread>

#include "tikau/threadpool.h"

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace tikau {
namespace {

long read_long(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return -1;
  long v = -1;
  if (std::fscanf(f, "%ld", &v) != 1) v = -1;
  std::fclose(f);
  return v;
}

int core_capacity(int cpu) {
  const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
  long c = read_long(base + "/cpu_capacity");
  if (c > 0) return static_cast<int>(c);
  c = read_long(base + "/cpufreq/cpuinfo_max_freq");
  if (c > 0) return static_cast<int>(c / 1000);
  return 1;
}

std::string ranges(std::vector<int> ids) {
  std::sort(ids.begin(), ids.end());
  std::string s;
  for (size_t i = 0; i < ids.size();) {
    size_t j = i;
    while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1) ++j;
    if (!s.empty()) s += ",";
    s += std::to_string(ids[i]);
    if (j > i) s += "-" + std::to_string(ids[j]);
    i = j + 1;
  }
  return s;
}

}  // namespace

std::vector<int> plan_cpus(std::vector<CpuCore> allowed, int max_threads) {
  std::vector<int> out;
  if (allowed.empty() || max_threads < 1) return out;
  std::sort(allowed.begin(), allowed.end(), [](const CpuCore& a, const CpuCore& b) {
    return a.capacity != b.capacity ? a.capacity > b.capacity : a.id > b.id;
  });
  const int top = allowed[0].capacity;
  for (const CpuCore& c : allowed) {
    if (static_cast<long>(c.capacity) * 5 < static_cast<long>(top) * 4) break;  // below 80% of the fastest
    if (static_cast<int>(out.size()) == max_threads) break;
    out.push_back(c.id);
  }
  return out;
}

std::vector<int> plan_helpers(std::vector<CpuCore> allowed, const std::vector<int>& main, int max_helpers) {
  constexpr int kLeaveFree = 2;
  std::vector<int> out;
  if (allowed.empty()) return out;
  std::sort(allowed.begin(), allowed.end(), [](const CpuCore& a, const CpuCore& b) {
    return a.capacity != b.capacity ? a.capacity > b.capacity : a.id > b.id;
  });
  const int top = allowed[0].capacity;
  int left = static_cast<int>(allowed.size()) - static_cast<int>(main.size()) - kLeaveFree;
  for (const CpuCore& c : allowed) {
    if (static_cast<long>(c.capacity) * 5 >= static_cast<long>(top) * 4) continue;  // fast tier: plan_cpus decides
    if (left-- <= 0 || static_cast<int>(out.size()) >= max_helpers) break;
    out.push_back(c.id);
  }
  return out;
}

std::vector<CpuCore> allowed_cores() {
  std::vector<CpuCore> out;
#if defined(__linux__) || defined(__ANDROID__)
  cpu_set_t old_set, all, got;
  if (sched_getaffinity(0, sizeof(old_set), &old_set) != 0) return out;
  CPU_ZERO(&all);
  const int n = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  for (int i = 0; i < std::max(n, 16) && i < CPU_SETSIZE; ++i) CPU_SET(i, &all);
  // The kernel intersects the request with the cpuset, so reading it back gives exactly the allowed CPUs.
  if (sched_setaffinity(0, sizeof(all), &all) == 0 && sched_getaffinity(0, sizeof(got), &got) == 0) {
    for (int i = 0; i < CPU_SETSIZE; ++i)
      if (CPU_ISSET(i, &got)) out.push_back({i, core_capacity(i)});
  }
  sched_setaffinity(0, sizeof(old_set), &old_set);
#endif
  return out;
}

// ---------------------------------------------------------------------------------------------- DecodeTuner

void DecodeTuner::reset(int n_cores) {
  n_ = n_cores;
  cur_.clear();
  for (int i = 0; i < n_; ++i) cur_.push_back(i);
  cur_trial_ = false;
  since_full_ = backoff_ = 0;
  prev_slow_ = -1;
  clear_window();
}

void DecodeTuner::clear_window() {
  win_n_ = 0;
  win_t_ = 0;
  win_share_.assign(cores().size(), 0.0);
}

bool DecodeTuner::record(double seconds, const std::vector<double>& share) {
  if (n_ <= 1) return false;
  ++win_n_;
  win_t_ += seconds;
  for (size_t i = 0; i < win_share_.size() && i < share.size(); ++i) win_share_[i] += share[i];
  if (win_n_ < kWindow) return false;
  const double mean = win_t_ / win_n_;
  bool changed = false;
  if (cur_trial_) {
    cur_trial_ = false;
    if (mean < kGain * base_) {
      cur_ = trial_;  // keep the trial: cores() stays the same
      ++changes_;
    } else {
      backoff_ = kBackoff;
      changed = true;  // back to cur_
    }
    since_full_ = 0;
  } else {
    since_full_ += win_n_;
    if (static_cast<int>(cur_.size()) < n_ && since_full_ >= kRetryFull) {
      trial_.clear();
      for (int i = 0; i < n_; ++i) trial_.push_back(i);
      base_ = mean;
      cur_trial_ = changed = true;
    } else if (backoff_ > 0) {
      --backoff_;
    } else if (cur_.size() > 1) {
      size_t slow = 0, fast = 0;
      for (size_t i = 1; i < win_share_.size(); ++i) {
        if (win_share_[i] > win_share_[slow]) slow = i;
        if (win_share_[i] < win_share_[fast]) fast = i;
      }
      // A trial needs the same core slowest in two windows in a row (one disturbed window is not enough), and is
      // judged against the better of the two.
      const bool imbalanced = win_share_[slow] > kImbalance * win_share_[fast];
      if (imbalanced && prev_slow_ == static_cast<int>(slow)) {
        trial_ = cur_;
        trial_.erase(trial_.begin() + static_cast<std::ptrdiff_t>(slow));
        base_ = std::min(mean, prev_mean_);
        cur_trial_ = changed = true;
        prev_slow_ = -1;
      } else {
        prev_slow_ = imbalanced ? static_cast<int>(slow) : -1;
        prev_mean_ = mean;
      }
    }
  }
  if (changed) prev_slow_ = -1;
  clear_window();
  return changed;
}

// ---------------------------------------------------------------------------------------------- CpuGovernor

void CpuGovernor::apply(ThreadPool& pool, const std::vector<int>& use) {
  if (use == applied_) return;
  pool.set_active(static_cast<int>(use.size()));
  pool.repin(use);
  std::vector<int> speeds;
  for (int id : use)
    for (const CpuCore& c : allowed_)
      if (c.id == id) speeds.push_back(c.capacity);
  pool.set_speeds(speeds);
  applied_ = use;
}

bool CpuGovernor::check(ThreadPool& pool, int64_t n_tok) {
#if defined(__linux__) || defined(__ANDROID__)
  bool replanned = false;
  cpu_set_t cur;
  const bool same = !applied_.empty() && sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1 &&
                    CPU_ISSET(applied_[0], &cur);  // still exactly where we put it
  if (!same) {
    const std::vector<CpuCore> allowed = allowed_cores();
    if (allowed.empty()) return false;
    allowed_ = allowed;
    cpus_ = plan_cpus(allowed, std::min(max_threads_, pool.size()));
    helpers_ = plan_helpers(allowed, cpus_, std::min(max_helpers_, pool.size() - static_cast<int>(cpus_.size())));
    tuner_.reset(static_cast<int>(cpus_.size()));
    applied_.clear();
    pool.set_timing(true);
    ++replans_;
    std::vector<int> ids;
    for (const CpuCore& c : allowed) ids.push_back(c.id);
    std::string on;
    for (size_t i = 0; i < cpus_.size(); ++i) on += (i ? "," : "") + std::to_string(cpus_[i]);
    desc_ = std::to_string(cpus_.size()) + " thread(s) on cpu" + on + " (allowed " + ranges(ids) + ")";
    if (!helpers_.empty()) desc_ += ", prompts also on cpu" + ranges(helpers_);
    replanned = true;
  }
  if (n_tok > 1) {
    // Prompt uses every planned core (work is dealt out dynamically, so a slow core just does less), but the calling
    // thread, which issues every job and runs the single-threaded steps, goes on a core decode still trusts.
    std::vector<int> use;
    for (int i : tuner_.cores()) use.push_back(cpus_[static_cast<size_t>(i)]);
    for (int c : cpus_)
      if (std::find(use.begin(), use.end(), c) == use.end()) use.push_back(c);
    if (n_tok >= kHelpFrom) use.insert(use.end(), helpers_.begin(), helpers_.end());
    apply(pool, use);
  } else {
    std::vector<int> use;
    for (int i : tuner_.cores()) use.push_back(cpus_[static_cast<size_t>(i)]);
    apply(pool, use);
  }
  pool.reset_busy();
  return replanned;
#else
  (void)pool;
  (void)n_tok;
  return false;
#endif
}

void CpuGovernor::decode_done(ThreadPool& pool, double seconds) {
  if (cpus_.empty()) return;
  std::vector<double> share(pool.busy().begin(), pool.busy().begin() + pool.active());
  tuner_.record(seconds, share);
}

std::string CpuGovernor::describe() const {
  std::string s = desc_;
  if (!cpus_.empty() && tuner_.cores().size() < cpus_.size()) {
    s += "; decode on cpu";
    for (size_t i = 0; i < tuner_.cores().size(); ++i)
      s += (i ? "," : "") + std::to_string(cpus_[static_cast<size_t>(tuner_.cores()[i])]);
  }
  return s;
}

}  // namespace tikau
