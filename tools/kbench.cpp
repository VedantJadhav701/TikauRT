// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_kbench: time one fast matmul kernel on a real weight tensor, single thread.
// Usage: tikau_kbench model.gguf tensor_name... [-t n_tok] [-r reps] [--cpu N] [--k32] [--plain]
// Prints the best time over the reps and the integer multiply-accumulate rate. Activations are random.
// --k32 skips the per-256 activation quantization (Q6_Kx4 then runs its per-32 kernel).
// --plain skips the interleaved copy of the activations (the packed types then run their plain kernels).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include "tikau/gguf.h"
#include "tikau/kernels_fast.h"
#include "tikau/tensor.h"

using namespace tikau;

#if defined(__aarch64__)
// Peak rate of the by-element sdot (8 independent accumulator chains), in GMAC/s.
static double sdot_peak(int chains) {
  const long iters = 50'000'000;
  const auto t0 = std::chrono::steady_clock::now();
  if (chains == 8) {
    asm volatile(
        ".arch_extension dotprod\n"
        "movi v0.4s, #0\n movi v1.4s, #0\n movi v2.4s, #0\n movi v3.4s, #0\n"
        "movi v4.4s, #0\n movi v5.4s, #0\n movi v6.4s, #0\n movi v7.4s, #0\n"
        "mov x9, %0\n"
        "1:\n"
        "sdot v0.4s, v16.16b, v20.4b[0]\n sdot v1.4s, v17.16b, v20.4b[1]\n"
        "sdot v2.4s, v18.16b, v20.4b[2]\n sdot v3.4s, v19.16b, v20.4b[3]\n"
        "sdot v4.4s, v16.16b, v21.4b[0]\n sdot v5.4s, v17.16b, v21.4b[1]\n"
        "sdot v6.4s, v18.16b, v21.4b[2]\n sdot v7.4s, v19.16b, v21.4b[3]\n"
        "subs x9, x9, #1\n b.ne 1b\n" ::"r"(iters)
        : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc");
  } else {
    asm volatile(
        ".arch_extension dotprod\n"
        "movi v0.4s, #0\n movi v1.4s, #0\n movi v2.4s, #0\n movi v3.4s, #0\n"
        "mov x9, %0\n"
        "1:\n"
        "sdot v0.4s, v16.16b, v20.4b[0]\n sdot v1.4s, v17.16b, v20.4b[1]\n"
        "sdot v2.4s, v18.16b, v20.4b[2]\n sdot v3.4s, v19.16b, v20.4b[3]\n"
        "sdot v0.4s, v16.16b, v21.4b[0]\n sdot v1.4s, v17.16b, v21.4b[1]\n"
        "sdot v2.4s, v18.16b, v21.4b[2]\n sdot v3.4s, v19.16b, v21.4b[3]\n"
        "subs x9, x9, #1\n b.ne 1b\n" ::"r"(iters)
        : "x9", "v0", "v1", "v2", "v3", "cc");
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return iters * 8.0 * 16.0 / s / 1e9;
}
#endif

int main(int argc, char** argv) {
#if defined(__aarch64__)
  if (argc == 2 && std::string(argv[1]) == "--peak") {
    for (int c : {4, 8}) std::printf("sdot peak, %d chains: %.2f GMAC/s\n", c, sdot_peak(c));
    return 0;
  }
#endif
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.gguf tensor_name... [-t n_tok] [-r reps] [--cpu N] [--k32] [--plain]\n", argv[0]);
    return 2;
  }
  int n_tok = 64, reps = 7, cpu = -1;
  bool k32 = false, plain = false;
  std::vector<std::string> names;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-t" && i + 1 < argc) n_tok = std::atoi(argv[++i]);
    else if (a == "-r" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--cpu" && i + 1 < argc) cpu = std::atoi(argv[++i]);
    else if (a == "--k32") k32 = true;
    else if (a == "--plain") plain = true;
    else names.push_back(a);
  }
#if defined(__linux__)
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) std::fprintf(stderr, "warning: could not pin to cpu %d\n", cpu);
  }
#endif
  GGUFFile g;
  std::string err;
  if (!g.load(argv[1], &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  const fast::Isa isa = fast::detect_isa();
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (const std::string& name : names) {
    const Tensor* W = g.find_tensor(name);
    if (!W) {
      std::fprintf(stderr, "no tensor %s\n", name.c_str());
      return 1;
    }
    const int64_t n_in = W->ne[0], n_out = W->ne[1];
    std::vector<float> X(static_cast<size_t>(n_tok * n_in)), Y(static_cast<size_t>(n_tok * n_out));
    for (float& v : X) v = nd(rng);
    fast::QuantAct qa;
    fast::quantize_act(X.data(), n_tok, n_in, &qa, isa);
    if (!k32 && fast::uses_k_act(W->type)) fast::quantize_act_k(X.data(), &qa, isa);
    if (!plain) fast::interleave_act(W->type, &qa, isa);
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      fast::matmul_rows(*W, qa, Y.data(), 0, n_out, isa);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      best = std::min(best, s);
    }
    double chk = 0.0;
    for (float v : Y) chk += v;
    const double macs = static_cast<double>(n_in) * n_out * n_tok;
    std::printf("%-28s %-8s %5lld x %5lld  t=%3d  %8.3f ms  %6.2f GMAC/s  (chk %.6g)\n", name.c_str(),
                type_traits(W->type).name, static_cast<long long>(n_out), static_cast<long long>(n_in), n_tok,
                best * 1e3, macs / best / 1e9, chk);
  }
  return 0;
}
