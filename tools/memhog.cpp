// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_memhog: put a phone under real memory pressure, for the low-memory-killer test. ANDROID WILL CLOSE BACKGROUND APPS.
//   tikau_memhog <watched pid> [max MB = 9000] [floor MB = 400] [hold s = 10] [step MB = 128]
// Fills memory with random data (zram cannot shrink it) in steps, one line per step, until the watched process dies,
// max is reached, or MemAvailable falls under the floor; then holds that long and exits, which frees everything.
// A hard timer ends it after 150 s in any case. If the kernel itself runs out, it is chosen before visible apps.
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static long meminfo_mb(const char* key) {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return -1;
  char line[160];
  long kb = -1;
  while (std::fgets(line, sizeof line, f))
    if (!std::strncmp(line, key, std::strlen(key)) && line[std::strlen(key)] == ':') kb = std::atol(line + std::strlen(key) + 1);
  std::fclose(f);
  return kb < 0 ? -1 : kb / 1024;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  alarm(150);
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int pid = std::atoi(argv[1]);
  const long max_mb = argc > 2 ? std::atol(argv[2]) : 9000, floor_mb = argc > 3 ? std::atol(argv[3]) : 400;
  const int hold = argc > 4 ? std::atoi(argv[4]) : 10;
  const long step = argc > 5 ? std::atol(argv[5]) : 128;
  if (pid <= 0 || floor_mb < 250 || hold > 60 || step < 16 || step > 512) return 2;
  if (FILE* f = std::fopen("/proc/self/oom_score_adj", "w")) {
    std::fputs("899", f);
    std::fclose(f);
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto alive = [&] { return kill(pid, 0) == 0 || errno == EPERM; };
  uint64_t x = 88172645463325252ull;
  const char* why = "max reached";
  long mb = 0;
  auto report = [&] {
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool a = alive();
    std::printf("%5.1f s  hog %5ld MB  available %5ld MB  swap free %5ld MB  app %s\n", t, mb, meminfo_mb("MemAvailable"),
                meminfo_mb("SwapFree"), a ? "alive" : "GONE");
    return a;
  };
  bool up = report();
  if (!up) return 1;
  while (mb < max_mb) {
    if (meminfo_mb("MemAvailable") < floor_mb) { why = "floor"; break; }
    void* p = mmap(nullptr, static_cast<size_t>(step) << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { why = "mmap failed"; break; }
    auto* w = static_cast<uint64_t*>(p);
    for (size_t i = 0; i < (static_cast<size_t>(step) << 17); ++i) {
      x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      w[i] = x;
    }
    mb += step;
    usleep(400000);
    if (!(up = report())) { why = "the app was killed"; break; }
  }
  for (int i = 0; up && i < hold; ++i) {
    sleep(1);
    if (!(up = report())) why = "the app was killed";
  }
  std::printf("stop: %s\n", why);
  return 0;
}
