// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Clock monitor: how fast the cores we run on are really clocked.
//
// On the Moto G54 the big cores are cut from 2.05 to 1.85 or 1.65 GHz under sustained load while Android's thermal
// status stays 0, its headroom stays near 0 and its cpufreq cooling device stays at 0: the cut comes from the SoC
// vendor's own power/thermal control, below Android's thermal API (whose "severe" thresholds here are 85 C CPU and
// 80 C skin). The only place an app can see it is the clock itself. The kernel's per-frequency time counters
// (cpufreq/stats/time_in_state) are readable by apps; this class diffs them over a window and reports the highest
// frequency the cores really used, against their hardware maximum.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tikau {

struct ClockStatus {
  bool valid = false;
  int cpu = -1;            // a core of the monitored cluster
  int64_t max_khz = 0;     // hardware maximum (cpuinfo_max_freq)
  int64_t top_khz = 0;     // highest frequency used for a meaningful share of the window
  int64_t avg_khz = 0;     // time-weighted mean over the window (includes idle periods)
  double window_s = 0;     // length of the window the figures cover
  double frac() const { return max_khz > 0 ? static_cast<double>(top_khz) / static_cast<double>(max_khz) : 0.0; }
  std::string describe() const;  // e.g. "cpu6 cluster at 1.85 of 2.20 GHz (84%)"
};

// Pure part, for tests: from two time_in_state snapshots {khz, ticks}, the highest frequency holding at least
// min_share of the elapsed ticks, and the time-weighted mean. Returns false if nothing elapsed.
bool clock_from_diff(const std::vector<std::pair<int64_t, int64_t>>& before,
                     const std::vector<std::pair<int64_t, int64_t>>& after, double min_share, int64_t* top_khz,
                     int64_t* avg_khz);

class ClockMonitor {
 public:
  // Monitor the cluster of `cpu`. Returns false if its counters are not readable.
  bool init(int cpu);
  // Call often (e.g. after each eval); takes a new reading when at least min_window_s has passed since the last.
  // Returns true when status() was updated.
  bool poll(double min_window_s = 2.0);
  const ClockStatus& status() const { return st_; }
  int cpu() const { return cpu_; }

 private:
  int cpu_ = -1;
  int64_t max_khz_ = 0;
  std::vector<std::pair<int64_t, int64_t>> last_;
  double last_t_ = 0;
  ClockStatus st_;
};

// Reads cpufreq/stats/time_in_state of `cpu` ({khz, ticks of 10 ms}); empty if unreadable.
std::vector<std::pair<int64_t, int64_t>> read_time_in_state(int cpu);

}  // namespace tikau
