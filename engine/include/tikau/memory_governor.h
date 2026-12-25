// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Memory governor: what to do about the KV cache while the phone runs short of memory.
//
// Cheapest first. Android gives a running app no warning (from Android 14 on), so the level comes from MemAvailable and
// free swap, compared with lines derived from Android's own low-memory threshold and the RAM size:
//   Normal    nothing.
//   Tight     save the session now and more often, so that a kill costs little, and free the working buffers left from
//             the prompt. No effect on the text.
//   Critical  also shrink the cache: halve its limit, wait, halve again, down to min_limit. Forgets old text (a 1024
//             window costs about 11% perplexity against 2048 on Llama-3.2-1B, 512 about 27%), so only here.
// A level is left only when memory is clearly above its line, and the full limit returns after a calm period.
// The background is a separate case: there the app should park the session and release the weights' pages.
//
// The lines are starting values. Under real pressure on a 12 GB phone they were never reached: Android killed something first,
// far above them (bench/results/2026-12-24_front_kill.md). Phones with less memory are not tested yet.
#include <cstdint>

#include "tikau/memory_monitor.h"

namespace tikau {

struct MemoryRule {
  int64_t threshold_kb = 0;   // ActivityManager.MemoryInfo.threshold, 0 if unknown
  double tight_ram = 1.0 / 12, critical_ram = 1.0 / 24;  // lines as shares of the RAM ...
  double tight_thr = 4, critical_thr = 2;                // ... or multiples of the threshold, whichever is higher
  double swap_low = 0.10;     // free swap under this share: at least Tight (lmkd's usual "swap is low" setting)
  double leave = 1.25;        // leave a level at this multiple of its line
  double step_s = 3;          // between two halvings: freed pages need a moment to show
  double calm_s = 30;         // Normal for this long: full limit again
  int64_t max_limit = 0;      // the full limit, in positions; 0: the session's n_ctx
  int64_t min_limit = 512;    // positions the cache may always use
};

enum class MemoryLevel { Normal = 0, Tight = 1, Critical = 2 };
const char* memory_level_name(MemoryLevel l);

class MemoryGovernor {
 public:
  void start(const MemoryRule& rule, int64_t full_limit);
  // Feed a reading at time t (seconds, any origin). Returns true if level() or limit() changed.
  bool update(double t, const MemoryStatus& m);
  MemoryLevel level() const { return level_; }
  int64_t limit() const { return limit_; }  // positions the cache may use now
  int64_t tight_kb() const { return tight_kb_; }
  int64_t critical_kb() const { return critical_kb_; }

 private:
  MemoryRule r_;
  MemoryLevel level_ = MemoryLevel::Normal;
  int64_t full_ = 0, limit_ = 0, tight_kb_ = 0, critical_kb_ = 0;
  double last_step_ = -1e18, calm_since_ = -1;
};

}  // namespace tikau
