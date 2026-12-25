// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/clock_monitor.h"

#include <chrono>
#include <cstdio>
#include <map>

namespace tikau {
namespace {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int64_t read_i64(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return -1;
  long long v = -1;
  if (std::fscanf(f, "%lld", &v) != 1) v = -1;
  std::fclose(f);
  return static_cast<int64_t>(v);
}

}  // namespace

std::vector<std::pair<int64_t, int64_t>> read_time_in_state(int cpu) {
  std::vector<std::pair<int64_t, int64_t>> out;
  const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/stats/time_in_state";
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return out;
  long long khz = 0, ticks = 0;
  while (std::fscanf(f, "%lld %lld", &khz, &ticks) == 2) out.emplace_back(khz, ticks);
  std::fclose(f);
  return out;
}

bool clock_from_diff(const std::vector<std::pair<int64_t, int64_t>>& before,
                     const std::vector<std::pair<int64_t, int64_t>>& after, double min_share, int64_t* top_khz,
                     int64_t* avg_khz) {
  std::map<int64_t, int64_t> b(before.begin(), before.end());
  std::map<int64_t, int64_t> d;  // khz -> elapsed ticks, ascending khz
  int64_t total = 0;
  for (const auto& kv : after) {
    const auto it = b.find(kv.first);
    const int64_t dt = kv.second - (it == b.end() ? 0 : it->second);
    if (dt > 0) {
      d[kv.first] = dt;
      total += dt;
    }
  }
  if (total <= 0) return false;
  double sum = 0;
  int64_t top = 0;
  for (const auto& kv : d) {
    sum += static_cast<double>(kv.first) * static_cast<double>(kv.second);
    if (static_cast<double>(kv.second) >= min_share * static_cast<double>(total)) top = kv.first;  // ascending: last wins
  }
  if (top == 0) top = d.rbegin()->first;
  *top_khz = top;
  *avg_khz = static_cast<int64_t>(sum / static_cast<double>(total));
  return true;
}

std::string ClockStatus::describe() const {
  if (!valid) return "";
  char buf[96];
  std::snprintf(buf, sizeof(buf), "cpu%d cluster at %.2f of %.2f GHz (%.0f%%)", cpu, top_khz / 1e6, max_khz / 1e6,
                100.0 * frac());
  return buf;
}

bool ClockMonitor::init(int cpu) {
  cpu_ = cpu;
  max_khz_ = read_i64("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
  last_ = read_time_in_state(cpu);
  last_t_ = now_s();
  st_ = ClockStatus();
  return max_khz_ > 0 && !last_.empty();
}

bool ClockMonitor::poll(double min_window_s) {
  if (cpu_ < 0 || last_.empty()) return false;
  const double t = now_s();
  if (t - last_t_ < min_window_s) return false;
  std::vector<std::pair<int64_t, int64_t>> cur = read_time_in_state(cpu_);
  int64_t top = 0, avg = 0;
  // A frequency counts as used if it held at least 10% of the window: the cluster's own top step under our load,
  // not a brief boost or the idle steps between evals.
  const bool ok = clock_from_diff(last_, cur, 0.10, &top, &avg);
  const double w = t - last_t_;
  last_ = std::move(cur);
  last_t_ = t;
  if (!ok) return false;
  st_.valid = true;
  st_.cpu = cpu_;
  st_.max_khz = max_khz_;
  st_.top_khz = top;
  st_.avg_khz = avg;
  st_.window_s = w;
  return true;
}

}  // namespace tikau
