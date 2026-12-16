#pragma once
// Memory monitor: the process's own memory as the kernel accounts it, and signs of pressure.
//
// What counts on Android: the low-memory killer and the app memory limiter look at anonymous memory (RssAnon +
// swap); the model's weights are a read-only file mapping (RssFile), which the kernel can drop and re-read instead of
// killing anyone. Under pressure that shows up as major page faults (weights being re-read from flash) long before a
// kill, and as a slower engine. This reads /proc/self/status, /proc/self/stat and, where readable, /proc/meminfo.
#include <cstdint>
#include <string>

namespace mie {

struct MemoryStatus {
  bool valid = false;
  int64_t rss_anon_kb = 0;    // RssAnon: heap, KV cache, scratch
  int64_t rss_file_kb = 0;    // RssFile: mapped files resident (mostly the model's weights)
  int64_t swap_kb = 0;        // VmSwap: our anonymous pages in swap / zram
  int64_t majflt = 0;         // major page faults since start (pages read back from storage)
  double majflt_per_s = 0;    // over the last window (0 before the first window)
  int64_t mem_available_kb = -1;  // system MemAvailable, -1 if not readable
  double window_s = 0;
  std::string describe() const;  // e.g. "anon 142 MB, file 410 MB, swap 0 MB, 0.0 major faults/s, avail 3120 MB"
};

// One reading of the counters (majflt_per_s and window_s left 0).
MemoryStatus read_memory_status();

class MemoryMonitor {
 public:
  // Call often; takes a new reading when at least min_window_s has passed. Returns true when status() changed.
  bool poll(double min_window_s = 2.0);
  const MemoryStatus& status() const { return st_; }

 private:
  double last_t_ = -1;
  int64_t last_majflt_ = 0;
  MemoryStatus st_;
};

}  // namespace mie
