#include "mie/cpu_governor.h"

#include <algorithm>
#include <cstdio>
#include <thread>

#include "mie/threadpool.h"

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace mie {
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

bool CpuGovernor::check(ThreadPool& pool) {
#if defined(__linux__) || defined(__ANDROID__)
  if (!cpus_.empty()) {
    cpu_set_t cur;
    if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1 && CPU_ISSET(cpus_[0], &cur))
      return false;  // still exactly where we put it
  }
  const std::vector<CpuCore> allowed = allowed_cores();
  if (allowed.empty()) return false;
  cpus_ = plan_cpus(allowed, std::min(max_threads_, pool.size()));
  pool.set_active(static_cast<int>(cpus_.size()));
  pool.repin(cpus_);
  ++replans_;
  std::vector<int> ids;
  for (const CpuCore& c : allowed) ids.push_back(c.id);
  std::string on;
  for (size_t i = 0; i < cpus_.size(); ++i) on += (i ? "," : "") + std::to_string(cpus_[i]);
  desc_ = std::to_string(cpus_.size()) + " thread(s) on cpu" + on + " (allowed " + ranges(ids) + ")";
  return true;
#else
  (void)pool;
  return false;
#endif
}

}  // namespace mie
