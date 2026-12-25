// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_bench: prompt and generation speed, measured the way llama-bench does it so the numbers compare.
//   tikau_bench <model.gguf> [-p 512] [-n 128] [-r 3] [-t 1] [--cpus 6,7] [--adapt] [--kv-f16] [-d depth] [--ref] [--csv]
// pp: one batch of p random tokens into an empty context. tg: n single-token steps from an empty context.
// --slide: also time one slide of a cache filled to `depth` (drop half, see Session::drop), and the memory it returns.
// --verify: time one eval of k = 1..16 tokens with logits for all of them (what checking k - 1 guessed tokens costs in
//   speculative decoding), on top of `depth` positions; median of 5 * reps.
// --background: fill the cache to `depth`, then do what an app should do when it leaves the screen (free the cache, release
//   the weights' pages) and report the process's memory before and after, and what the first tokens cost on return.
// Each test is repeated r times (after one untimed warm-up of each); mean and standard deviation are printed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "tikau/gguf.h"
#include "tikau/memory_monitor.h"
#include "tikau/model.h"

namespace {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::vector<int> parse_cpus(const char* s) {
  std::vector<int> cpus;
  for (const char* p = s; *p;) {
    cpus.push_back(std::atoi(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return cpus;
}

struct Stat {
  double mean = 0, sd = 0;
};
Stat stat(const std::vector<double>& v) {
  Stat s;
  for (double x : v) s.mean += x;
  s.mean /= static_cast<double>(v.size());
  for (double x : v) s.sd += (x - s.mean) * (x - s.mean);
  s.sd = v.size() > 1 ? std::sqrt(s.sd / static_cast<double>(v.size() - 1)) : 0.0;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: tikau_bench <model.gguf> [-p 512] [-n 128] [-r 3] [-t 1] [--cpus 6,7] [--adapt] [--helpers 4] [--kv-f16] [-d depth] [--ref] [--csv]\n");
    return 2;
  }
  int n_prompt = 512, n_gen = 128, reps = 3, depth = 0;
  bool csv = false, slide = false, verify = false, background = false;
  tikau::SessionOptions opt;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-p" && i + 1 < argc) n_prompt = std::atoi(argv[++i]);
    else if (a == "-n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
    else if (a == "-r" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "-d" && i + 1 < argc) depth = std::atoi(argv[++i]);
    else if (a == "-t" && i + 1 < argc) opt.n_threads = std::atoi(argv[++i]);
    else if (a == "--cpus" && i + 1 < argc) { opt.cpus = parse_cpus(argv[++i]); opt.pin_caller = true; }
    else if (a == "--adapt") opt.adapt_cpus = true;
    else if (a == "--helpers" && i + 1 < argc) opt.prompt_helpers = std::atoi(argv[++i]);
    else if (a == "--kv-f16") opt.kv_f16 = true;
    else if (a == "--ref") opt.fast = false;
    else if (a == "--csv") csv = true;
    else if (a == "--slide") slide = true;
    else if (a == "--verify") verify = true;
    else if (a == "--background") background = true;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }

  std::string err;
  tikau::GGUFFile gguf;
  tikau::Model model;
  if (!gguf.load(argv[1], &err) || !model.load(gguf, &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const int64_t n_vocab = model.config().n_vocab;
  tikau::Session s;
  if (!s.init(model, depth + std::max({n_prompt, n_gen, verify || background ? 16 : 0}) + 1, &err, opt)) {
    std::fprintf(stderr, "session: %s\n", err.c_str());
    return 1;
  }

  uint32_t seed = 1234;
  auto rnd_tok = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<int32_t>((seed >> 8) % static_cast<uint32_t>(n_vocab));
  };
  std::vector<float> logits;

  // -d N: fill the cache with N tokens (untimed) before each measurement, as llama-bench's -d does, so the timed
  // prompt / generation attends to N earlier positions.
  auto fill = [&]() {
    s.reset();
    for (int done = 0; done < depth;) {
      const int k = std::min(512, depth - done);
      std::vector<int32_t> toks(static_cast<size_t>(k));
      for (auto& t : toks) t = rnd_tok();
      if (!s.eval(toks.data(), k, false, &logits, &err)) return false;
      done += k;
    }
    return true;
  };
  auto run_pp = [&]() {
    std::vector<int32_t> toks(static_cast<size_t>(n_prompt));
    for (auto& t : toks) t = rnd_tok();
    if (!fill()) return -1.0;
    const double t0 = now_s();
    if (!s.eval(toks.data(), n_prompt, false, &logits, &err)) return -1.0;
    return n_prompt / (now_s() - t0);
  };
  auto run_tg = [&]() {
    if (!fill()) return -1.0;
    int32_t tok = rnd_tok();
    const double t0 = now_s();
    for (int i = 0; i < n_gen; ++i) {
      if (!s.eval(&tok, 1, false, &logits, &err)) return -1.0;
      tok = tikau::argmax(logits.data(), n_vocab);
    }
    return n_gen / (now_s() - t0);
  };

  std::vector<double> pp, tg;
  if (n_prompt > 0) {
    run_pp();  // warm-up: page in the weights, spin up the threads
    for (int r = 0; r < reps; ++r) pp.push_back(run_pp());
  }
  if (n_gen > 0) {
    run_tg();
    for (int r = 0; r < reps; ++r) tg.push_back(run_tg());
  }
  if (background) {
    auto mem = [](const char* what) {
      const tikau::MemoryStatus m = tikau::read_memory_status();
      std::printf("%s: anonymous %.0f MB + file %.0f MB = %.0f MB resident\n", what, m.rss_anon_kb / 1024.0, m.rss_file_kb / 1024.0,
                  (m.rss_anon_kb + m.rss_file_kb) / 1024.0);
    };
    auto tokens = [&](const char* what) {
      std::printf("%s:", what);
      int32_t tok = 1;
      for (int i = 0; i < 4; ++i) {
        const double t0 = now_s();
        if (!s.eval(&tok, 1, false, &logits, &err)) std::printf(" %s", err.c_str());
        std::printf(" %.0f", 1e3 * (now_s() - t0));
      }
      std::printf(" ms per token\n");
    };
    for (int r = 0; r < reps; ++r) {
      if (!fill()) { std::fprintf(stderr, "eval failed: %s\n", err.c_str()); return 1; }
      tokens("in use");
      mem("in use");
      const double t0 = now_s();
      s.reset();
      s.trim_scratch();
      gguf.release_pages();
      std::printf("released in %.1f ms\n", 1e3 * (now_s() - t0));
      mem("background");
      tokens("back");
    }
  }
  if (verify) {
    if (!fill()) { std::fprintf(stderr, "eval failed: %s\n", err.c_str()); return 1; }
    double one = 0;
    for (int k : {1, 1, 2, 3, 4, 5, 6, 8, 12, 16}) {  // the first k = 1 is a warm-up
      std::vector<int32_t> toks(static_cast<size_t>(k));
      std::vector<double> ms;
      for (int r = 0; r < 5 * reps; ++r) {
        for (auto& t : toks) t = rnd_tok();
        const double t0 = now_s();
        const bool ok = s.eval(toks.data(), k, true, &logits, &err);
        ms.push_back(1e3 * (now_s() - t0));
        if (!ok || !s.drop(s.n_past() - k, k, &err)) { std::fprintf(stderr, "verify failed: %s\n", err.c_str()); return 1; }
      }
      std::sort(ms.begin(), ms.end());
      const double med = ms[ms.size() / 2];
      if (k == 1) {
        const bool first = one == 0;
        one = med;
        if (first) continue;
      }
      std::printf("verify k=%d: %.1f ms, %.2fx one token\n", k, med, med / one);
    }
  }
  if (slide && depth > 1) {
    std::vector<double> ms;
    int64_t before = 0, after = 0;
    for (int r = 0; r < reps; ++r) {
      if (!fill()) { std::fprintf(stderr, "eval failed: %s\n", err.c_str()); return 1; }
      before = tikau::read_memory_status().rss_anon_kb;
      const double t0 = now_s();
      if (!s.drop(0, depth / 2, &err)) { std::fprintf(stderr, "drop failed: %s\n", err.c_str()); return 1; }
      ms.push_back(1e3 * (now_s() - t0));
      after = tikau::read_memory_status().rss_anon_kb;
    }
    const Stat a = stat(ms);
    std::printf("slide %d -> %d positions: %.1f ms (sd %.1f), anonymous memory %.1f -> %.1f MB\n", depth, depth - depth / 2,
                a.mean, a.sd, before / 1024.0, after / 1024.0);
  }
  for (double x : pp)
    if (x < 0) { std::fprintf(stderr, "eval failed: %s\n", err.c_str()); return 1; }
  for (double x : tg)
    if (x < 0) { std::fprintf(stderr, "eval failed: %s\n", err.c_str()); return 1; }

  const int nth = opt.fast ? opt.n_threads : 1;
  const std::string at = depth > 0 ? " @ d" + std::to_string(depth) : "";
  if (!s.cpu_plan().empty()) std::fprintf(stderr, "cpu plan: %s (%d plan(s))\n", s.cpu_plan().c_str(), s.cpu_replans());
  if (s.clock_status().valid) std::fprintf(stderr, "clock: %s\n", s.clock_status().describe().c_str());
  if (s.memory_status().valid)
    std::fprintf(stderr, "memory: %s; engine buffers %.1f MB\n", s.memory_status().describe().c_str(), s.own_bytes() / 1048576.0);
  if (csv) {
    std::printf("engine,isa,threads,test,tok_s,sd\n");
    if (!pp.empty()) { Stat a = stat(pp); std::printf("tikau,%s,%d,pp%d%s,%.3f,%.3f\n", s.isa_name(), nth, n_prompt, at.c_str(), a.mean, a.sd); }
    if (!tg.empty()) { Stat a = stat(tg); std::printf("tikau,%s,%d,tg%d%s,%.3f,%.3f\n", s.isa_name(), nth, n_gen, at.c_str(), a.mean, a.sd); }
  } else {
    std::printf("| model | isa | threads | test | t/s |\n|---|---|---|---|---|\n");
    if (!pp.empty()) { Stat a = stat(pp); std::printf("| %s | %s | %d | pp%d%s | %.2f ± %.2f |\n", argv[1], s.isa_name(), nth, n_prompt, at.c_str(), a.mean, a.sd); }
    if (!tg.empty()) { Stat a = stat(tg); std::printf("| %s | %s | %d | tg%d%s | %.2f ± %.2f |\n", argv[1], s.isa_name(), nth, n_gen, at.c_str(), a.mean, a.sd); }
  }
  return 0;
}
