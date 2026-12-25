// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_bandwidth: STREAM-style memory bandwidth test (read, copy, triad) on chosen CPU cores.
// Token generation streams every weight once per token, so the read bandwidth is the ceiling for
// decode speed: tok/s <= read_GBps / model_bytes.
//   tikau_bandwidth [mb_per_array=256] [cpu,cpu,...] [repeats=5]
// Example (Moto G54: big A78 cores are cpu6, cpu7):  tikau_bandwidth 256 6,7
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace {

bool pin_to_cpu(int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
  (void)cpu;
  return false;
#endif
}

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum Kernel { READ, COPY, TRIAD };

// Each thread works on its own contiguous slice [lo, hi).
double kernel(Kernel k, float* a, const float* b, const float* c, size_t lo, size_t hi) {
  double sink = 0.0;
  switch (k) {
    case READ: {
      float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (size_t i = lo; i + 4 <= hi; i += 4) {
        s0 += b[i]; s1 += b[i + 1]; s2 += b[i + 2]; s3 += b[i + 3];
      }
      sink = s0 + s1 + s2 + s3;
      break;
    }
    case COPY:
      std::memcpy(a + lo, b + lo, (hi - lo) * sizeof(float));
      break;
    case TRIAD:
      for (size_t i = lo; i < hi; ++i) a[i] = b[i] + 1.5f * c[i];
      break;
  }
  return sink;
}

}  // namespace

int main(int argc, char** argv) {
  const size_t mb = argc > 1 ? static_cast<size_t>(std::atol(argv[1])) : 256;
  std::vector<int> cpus;
  if (argc > 2) {
    std::string s = argv[2];
    size_t p = 0;
    while (p < s.size()) {
      const size_t q = s.find(',', p);
      cpus.push_back(std::atoi(s.substr(p, q - p).c_str()));
      if (q == std::string::npos) break;
      p = q + 1;
    }
  }
  if (cpus.empty()) cpus.push_back(-1);  // one unpinned thread
  const int reps = argc > 3 ? std::atoi(argv[3]) : 5;

  const size_t n = mb * 1024 * 1024 / sizeof(float);
  std::vector<float> a(n, 0.0f), b(n, 1.0f), c(n, 2.0f);
  const int nt = static_cast<int>(cpus.size());

  std::printf("arrays: %zu MB each, threads: %d (cpus:", mb, nt);
  for (int cpu : cpus) std::printf(" %d", cpu);
  std::printf("), best of %d\n", reps);

  const char* names[] = {"read ", "copy ", "triad"};
  const double bytes_per_elem[] = {4.0, 8.0, 12.0};  // bytes moved per element
  for (Kernel k : {READ, COPY, TRIAD}) {
    double best = 0.0;
    for (int r = 0; r < reps; ++r) {
      std::atomic<int> ready{0};
      std::atomic<bool> go{false};
      std::vector<double> sinks(static_cast<size_t>(nt));
      std::vector<std::thread> th;
      double t0 = 0.0;
      for (int t = 0; t < nt; ++t) {
        th.emplace_back([&, t] {
          if (cpus[static_cast<size_t>(t)] >= 0) pin_to_cpu(cpus[static_cast<size_t>(t)]);
          const size_t lo = n * static_cast<size_t>(t) / static_cast<size_t>(nt);
          const size_t hi = n * static_cast<size_t>(t + 1) / static_cast<size_t>(nt);
          ready.fetch_add(1);
          while (!go.load()) {
          }
          sinks[static_cast<size_t>(t)] = kernel(k, a.data(), b.data(), c.data(), lo, hi);
        });
      }
      while (ready.load() < nt) {
      }
      t0 = now_s();
      go.store(true);
      for (auto& x : th) x.join();
      const double dt = now_s() - t0;
      const double gbps = bytes_per_elem[k] * static_cast<double>(n) / dt / 1e9;
      best = std::max(best, gbps);
      if (sinks[0] == -1.0) std::printf(" ");  // keep the read loop from being optimised away
    }
    std::printf("%s %7.2f GB/s\n", names[k], best);
  }
  return 0;
}
