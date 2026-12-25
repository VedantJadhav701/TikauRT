// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/memory_monitor.h"

#include <chrono>
#include <cstdio>
#include <cstring>

namespace tikau {
namespace {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Value in kB of a "Key:   123 kB" line, or -1.
int64_t kb_field(const char* path, const char* key) {
  FILE* f = std::fopen(path, "r");
  if (!f) return -1;
  char line[256];
  const size_t n = std::strlen(key);
  int64_t v = -1;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, key, n) == 0 && line[n] == ':') {
      long long x = 0;
      if (std::sscanf(line + n + 1, "%lld", &x) == 1) v = static_cast<int64_t>(x);
      break;
    }
  }
  std::fclose(f);
  return v;
}

// Field 12 of /proc/self/stat (majflt). The command name (field 2) is in parentheses and may contain spaces.
int64_t read_majflt() {
  FILE* f = std::fopen("/proc/self/stat", "r");
  if (!f) return -1;
  char buf[1024];
  const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
  std::fclose(f);
  buf[n] = 0;
  const char* p = std::strrchr(buf, ')');
  if (!p) return -1;
  // After ") ": state(3) ppid(4) pgrp(5) session(6) tty_nr(7) tpgid(8) flags(9) minflt(10) cminflt(11) majflt(12)
  char state = 0;
  long long f4, f5, f6, f7, f8, f9, f10, f11, majflt;
  if (std::sscanf(p + 1, " %c %lld %lld %lld %lld %lld %lld %lld %lld %lld", &state, &f4, &f5, &f6, &f7, &f8, &f9,
                  &f10, &f11, &majflt) != 10)
    return -1;
  return static_cast<int64_t>(majflt);
}

}  // namespace

MemoryStatus read_memory_status(const char* meminfo) {
  MemoryStatus s;
  s.rss_anon_kb = kb_field("/proc/self/status", "RssAnon");
  s.rss_file_kb = kb_field("/proc/self/status", "RssFile");
  s.swap_kb = kb_field("/proc/self/status", "VmSwap");
  s.majflt = read_majflt();
  s.mem_available_kb = kb_field(meminfo, "MemAvailable");
  s.mem_total_kb = kb_field(meminfo, "MemTotal");
  s.swap_total_kb = kb_field(meminfo, "SwapTotal");
  s.swap_free_kb = kb_field(meminfo, "SwapFree");
  s.valid = s.rss_anon_kb >= 0 && s.rss_file_kb >= 0;
  if (s.swap_kb < 0) s.swap_kb = 0;
  return s;
}

std::string MemoryStatus::describe() const {
  if (!valid) return "";
  char buf[160];
  std::snprintf(buf, sizeof(buf), "anon %lld MB, file %lld MB, swap %lld MB, %.1f major faults/s",
                static_cast<long long>(rss_anon_kb / 1024), static_cast<long long>(rss_file_kb / 1024),
                static_cast<long long>(swap_kb / 1024), majflt_per_s);
  std::string s = buf;
  if (mem_available_kb >= 0) s += ", avail " + std::to_string(mem_available_kb / 1024) + " MB";
  return s;
}

bool MemoryMonitor::poll(double min_window_s) {
  const double t = now_s();
  if (last_t_ >= 0 && t - last_t_ < min_window_s) return false;
  MemoryStatus s = read_memory_status();
  if (!s.valid) return false;
  if (last_t_ >= 0 && s.majflt >= last_majflt_) {
    s.window_s = t - last_t_;
    s.majflt_per_s = static_cast<double>(s.majflt - last_majflt_) / s.window_s;
  }
  last_t_ = t;
  last_majflt_ = s.majflt;
  st_ = s;
  return true;
}

}  // namespace tikau
