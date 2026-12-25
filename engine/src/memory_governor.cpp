// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/memory_governor.h"

#include <algorithm>

namespace tikau {

const char* memory_level_name(MemoryLevel l) {
  return l == MemoryLevel::Normal ? "normal" : l == MemoryLevel::Tight ? "tight" : "critical";
}

void MemoryGovernor::start(const MemoryRule& rule, int64_t full_limit) {
  *this = MemoryGovernor();
  r_ = rule;
  full_ = limit_ = full_limit;
}

bool MemoryGovernor::update(double t, const MemoryStatus& m) {
  if (m.mem_available_kb < 0 || m.mem_total_kb <= 0) return false;  // not readable: change nothing
  const auto line = [&](double ram, double thr) {
    return static_cast<int64_t>(std::max(ram * static_cast<double>(m.mem_total_kb), thr * static_cast<double>(r_.threshold_kb)));
  };
  tight_kb_ = line(r_.tight_ram, r_.tight_thr);
  critical_kb_ = line(r_.critical_ram, r_.critical_thr);
  const auto avail = static_cast<double>(m.mem_available_kb);
  const auto under = [&](int64_t kb, MemoryLevel l) { return avail < static_cast<double>(kb) * (level_ >= l ? r_.leave : 1.0); };
  const double swap_line = r_.swap_low * (level_ >= MemoryLevel::Tight ? r_.leave : 1.0);
  const bool swap_low = m.swap_total_kb > 0 && static_cast<double>(m.swap_free_kb) < swap_line * static_cast<double>(m.swap_total_kb);
  MemoryLevel now = MemoryLevel::Normal;
  if (under(tight_kb_, MemoryLevel::Tight) || swap_low) now = MemoryLevel::Tight;
  if (under(critical_kb_, MemoryLevel::Critical)) now = MemoryLevel::Critical;

  const MemoryLevel old_level = level_;
  const int64_t old_limit = limit_;
  level_ = now;
  if (now == MemoryLevel::Normal) {
    if (calm_since_ < 0) calm_since_ = t;
    if (t - calm_since_ >= r_.calm_s) limit_ = full_;
  } else {
    calm_since_ = -1;
  }
  if (now == MemoryLevel::Critical && t - last_step_ >= r_.step_s) {
    const int64_t next = std::max(std::min(r_.min_limit, full_), limit_ / 2);
    if (next < limit_) {
      limit_ = next;
      last_step_ = t;
    }
  }
  return level_ != old_level || limit_ != old_limit;
}

}  // namespace tikau
