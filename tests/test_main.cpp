// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Self-contained unit tests (no external framework, so they also run on the phone via adb).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "tikau/arena.h"
#include "tikau/clock_monitor.h"
#include "tikau/cpu_governor.h"
#include "tikau/mapped_file.h"
#include "tikau/memory_governor.h"
#include "tikau/memory_monitor.h"
#include "tikau/model.h"
#include "tikau/zero_buffer.h"
#include "tikau/gguf.h"
#include "tikau/json_schema.h"
#include "tikau/kernels_fast.h"
#include "tikau/kernels_ref.h"
#include "tikau/lookup.h"
#include "tikau/pack.h"
#include "tikau/chat.h"
#include "tikau/resumable.h"
#include "tikau/session_file.h"
#include "tikau/threadpool.h"
#include "tikau/tensor.h"
#include "tikau/tokenizer.h"

using namespace tikau;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      ++g_failures;                                                     \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
    }                                                                   \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                                   \
  do {                                                                                          \
    ++g_checks;                                                                                 \
    const double _a = (a), _b = (b);                                                            \
    if (!(std::fabs(_a - _b) <= (tol))) {                                                       \
      ++g_failures;                                                                             \
      std::printf("  FAIL %s:%d: %s=%.9g vs %s=%.9g (tol %g)\n", __FILE__, __LINE__, #a, _a, #b, \
                  _b, static_cast<double>(tol));                                                \
    }                                                                                           \
  } while (0)

// Deterministic pseudo-random numbers in [-1, 1).
struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ull;
  float next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((s >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
  }
};

static void test_type_traits() {
  CHECK(row_size(DType::F32, 10) == 40);
  CHECK(row_size(DType::F16, 10) == 20);
  CHECK(row_size(DType::Q8_0, 64) == 68);
  CHECK(row_size(DType::Q4_0, 64) == 36);
  CHECK(row_size(DType::Q4_K, 256) == 144);
  CHECK(row_size(DType::Q4_0, 33) == 0);  // not a multiple of the block
  CHECK(row_size(static_cast<DType>(99), 32) == 0);
}

static void test_arena() {
  Arena a(1024);
  CHECK(a.valid());
  void* p1 = a.alloc(10);
  void* p2 = a.alloc(10);
  CHECK(p1 && p2);
  CHECK(reinterpret_cast<uintptr_t>(p1) % 64 == 0);
  CHECK(reinterpret_cast<uintptr_t>(p2) % 64 == 0);
  CHECK(a.used() == 64 + 10);
  CHECK(a.alloc(2000) == nullptr);         // too big: fails cleanly
  CHECK(a.alloc(8, 3) == nullptr);         // bad alignment
  CHECK(a.alloc(1024 - 128) != nullptr);   // exactly fills the rest
  CHECK(a.alloc(1) == nullptr);
  CHECK(a.peak() == 1024);
  a.reset();
  CHECK(a.used() == 0);
  CHECK(a.peak() == 1024);
}

static void test_fp16() {
  CHECK(ref::fp32_to_fp16(1.0f) == 0x3C00);
  CHECK(ref::fp32_to_fp16(-2.0f) == 0xC000);
  CHECK(ref::fp32_to_fp16(0.5f) == 0x3800);
  CHECK(ref::fp32_to_fp16(65504.0f) == 0x7BFF);
  CHECK(ref::fp32_to_fp16(1e6f) == 0x7C00);              // overflow -> inf
  CHECK(ref::fp32_to_fp16(std::ldexp(1.0f, -24)) == 0x0001);  // smallest subnormal
  CHECK(ref::fp16_to_fp32(0x3555) > 0.333f && ref::fp16_to_fp32(0x3555) < 0.334f);

  // Every finite half must survive half -> float -> half exactly.
  int mismatches = 0;
  for (uint32_t h = 0; h < 0x10000; ++h) {
    const uint16_t hh = static_cast<uint16_t>(h);
    const bool is_nan = (hh & 0x7C00) == 0x7C00 && (hh & 0x03FF) != 0;
    if (is_nan) continue;
    if (ref::fp32_to_fp16(ref::fp16_to_fp32(hh)) != hh) ++mismatches;
  }
  CHECK(mismatches == 0);
}

static void test_quant_roundtrip() {
  Rng rng;
  const int64_t n = 256;
  std::vector<float> x(n), y(n);
  for (auto& v : x) v = rng.next() * 3.0f;

  std::vector<uint8_t> q8(row_size(DType::Q8_0, n));
  ref::quantize_row_q8_0(x.data(), q8.data(), n);
  CHECK(ref::dequantize_row(DType::Q8_0, q8.data(), y.data(), n));
  double max_err8 = 0;
  for (int64_t i = 0; i < n; ++i) max_err8 = std::max(max_err8, double(std::fabs(x[i] - y[i])));
  CHECK(max_err8 <= 3.0 / 127.0 * 0.51 + 1e-3);  // half a step (+ fp16 scale rounding)

  std::vector<uint8_t> q4(row_size(DType::Q4_0, n));
  ref::quantize_row_q4_0(x.data(), q4.data(), n);
  CHECK(ref::dequantize_row(DType::Q4_0, q4.data(), y.data(), n));
  double max_err4 = 0;
  for (int64_t i = 0; i < n; ++i) max_err4 = std::max(max_err4, double(std::fabs(x[i] - y[i])));
  CHECK(max_err4 <= 3.0 / 8.0 + 1e-3);  // at most one step

  // The extreme value of each block is reproduced (it maps to -8 * d).
  for (int64_t b = 0; b < n / 32; ++b) {
    int64_t arg = b * 32;
    for (int64_t j = b * 32; j < b * 32 + 32; ++j)
      if (std::fabs(x[j]) > std::fabs(x[arg])) arg = j;
    CHECK_NEAR(y[arg], x[arg], std::fabs(x[arg]) * 1e-3);
  }

  std::vector<float> z(n);
  CHECK(!ref::dequantize_row(DType::Q2_K, q4.data(), z.data(), n));  // unsupported: reports failure
}

// Hand-built K-quant super-blocks with known values (layouts as in ggml-common.h).
static void test_kquants() {
  const uint16_t one = 0x3C00;  // fp16 1.0
  std::vector<float> y(256);
  {  // Q4_K: d=1, dmin=1, scale 1 and min 2 for every sub-block, nibbles lo=3 hi=5 -> 1*3-2=1, 1*5-2=3
    uint8_t b[144] = {};
    std::memcpy(b, &one, 2);
    std::memcpy(b + 2, &one, 2);
    uint8_t* sc = b + 4;
    for (int j = 0; j < 4; ++j) { sc[j] = 1; sc[j + 4] = 2; }
    for (int j = 8; j < 12; ++j) sc[j] = 0x21;  // sub-blocks 4..7: scale low nibble 1, min high nibble 2
    for (int i = 0; i < 128; ++i) b[16 + i] = 0x53;
    CHECK(ref::dequantize_row(DType::Q4_K, b, y.data(), 256));
    bool ok = true;
    for (int j = 0; j < 256; j += 64)
      for (int l = 0; l < 32; ++l) ok = ok && y[j + l] == 1.0f && y[j + 32 + l] == 3.0f;
    CHECK(ok);
  }
  {  // Q5_K: same, plus the high bit set for the first 32 values only -> 1*(3+16)-2 = 17
    uint8_t b[176] = {};
    std::memcpy(b, &one, 2);
    std::memcpy(b + 2, &one, 2);
    uint8_t* sc = b + 4;
    for (int j = 0; j < 4; ++j) { sc[j] = 1; sc[j + 4] = 2; }
    for (int j = 8; j < 12; ++j) sc[j] = 0x21;
    for (int i = 0; i < 32; ++i) b[16 + i] = 0x01;  // qh bit 0 -> first sub-block of 32
    for (int i = 0; i < 128; ++i) b[48 + i] = 0x53;
    CHECK(ref::dequantize_row(DType::Q5_K, b, y.data(), 256));
    CHECK(y[0] == 17.0f && y[31] == 17.0f && y[32] == 3.0f && y[64] == 1.0f && y[255] == 3.0f);
  }
  {  // Q6_K: d=1, scales 2, all quants 0 -> (0 - 32) * 2 = -64; then low nibble 5 -> (5 - 32) * 2 = -54
    uint8_t b[210] = {};
    for (int i = 0; i < 16; ++i) b[192 + i] = 2;
    std::memcpy(b + 208, &one, 2);
    CHECK(ref::dequantize_row(DType::Q6_K, b, y.data(), 256));
    CHECK(y[0] == -64.0f && y[255] == -64.0f);
    b[0] = 0x05;  // ql[0] low nibble -> element 0
    CHECK(ref::dequantize_row(DType::Q6_K, b, y.data(), 256));
    CHECK(y[0] == -54.0f && y[1] == -64.0f);
  }
  {  // Q4_1: d=1, m=1 (fp16), nibbles lo=2 hi=7 -> 3 and 8
    uint8_t b[20] = {};
    std::memcpy(b, &one, 2);
    std::memcpy(b + 2, &one, 2);
    for (int i = 0; i < 16; ++i) b[4 + i] = 0x72;
    CHECK(ref::dequantize_row(DType::Q4_1, b, y.data(), 32));
    CHECK(y[0] == 3.0f && y[15] == 3.0f && y[16] == 8.0f && y[31] == 8.0f);
  }
  {  // Q5_0: d=1, nibbles lo=2 hi=7, high bits set for elements 0 and 16 only
     // -> y[0] = 2+16-16 = 2, y[1] = 2-16 = -14, y[16] = 7+16-16 = 7, y[17] = 7-16 = -9
    uint8_t b[22] = {};
    std::memcpy(b, &one, 2);
    b[2] = 0x01;  // qh bit 0
    b[4] = 0x01;  // qh bit 16
    for (int i = 0; i < 16; ++i) b[6 + i] = 0x72;
    CHECK(ref::dequantize_row(DType::Q5_0, b, y.data(), 32));
    CHECK(y[0] == 2.0f && y[1] == -14.0f && y[16] == 7.0f && y[17] == -9.0f);
  }
  {  // Q5_1: d=1, m=1, same nibbles, high bit 15 and 31 -> y[15] = 2+16+1 = 19, y[31] = 7+16+1 = 24
    uint8_t b[24] = {};
    std::memcpy(b, &one, 2);
    std::memcpy(b + 2, &one, 2);
    b[5] = 0x80;  // qh bit 15
    b[7] = 0x80;  // qh bit 31
    for (int i = 0; i < 16; ++i) b[8 + i] = 0x72;
    CHECK(ref::dequantize_row(DType::Q5_1, b, y.data(), 32));
    CHECK(y[0] == 3.0f && y[15] == 19.0f && y[16] == 8.0f && y[31] == 24.0f);
  }
}

static void test_matmul() {
  // [2x3] * [3] for 2 tokens, checked by hand.
  const float W[6] = {1, 2, 3, 4, 5, 6};
  const float X[6] = {1, 0, -1, 0.5f, 0.5f, 0.5f};
  float Y[4];
  ref::matmul_f32(W, X, Y, 3, 2, 2);
  CHECK_NEAR(Y[0], -2.0, 1e-6);
  CHECK_NEAR(Y[1], -2.0, 1e-6);
  CHECK_NEAR(Y[2], 3.0, 1e-6);
  CHECK_NEAR(Y[3], 7.5, 1e-6);

  // Quantized weights must give exactly the result of the dequantized f32 weights.
  Rng rng;
  const int64_t n_in = 64, n_out = 8, n_tok = 3;
  std::vector<float> w(n_in * n_out), x(n_in * n_tok), wdq(n_in * n_out);
  for (auto& v : w) v = rng.next();
  for (auto& v : x) v = rng.next();
  for (DType qt : {DType::Q8_0, DType::Q4_0, DType::F16}) {
    std::vector<uint8_t> qw(row_size(qt, n_in) * n_out);
    for (int64_t o = 0; o < n_out; ++o) {
      uint8_t* dst = qw.data() + o * row_size(qt, n_in);
      if (qt == DType::Q8_0) ref::quantize_row_q8_0(&w[o * n_in], dst, n_in);
      if (qt == DType::Q4_0) ref::quantize_row_q4_0(&w[o * n_in], dst, n_in);
      if (qt == DType::F16)
        for (int64_t i = 0; i < n_in; ++i) reinterpret_cast<uint16_t*>(dst)[i] = ref::fp32_to_fp16(w[o * n_in + i]);
      ref::dequantize_row(qt, dst, &wdq[o * n_in], n_in);
    }
    Tensor t;
    t.type = qt;
    t.n_dims = 2;
    t.ne[0] = n_in;
    t.ne[1] = n_out;
    t.data = qw.data();
    std::vector<float> y1(n_out * n_tok), y2(n_out * n_tok), scratch(n_in);
    CHECK(ref::matmul(t, x.data(), y1.data(), n_tok, scratch.data()));
    ref::matmul_f32(wdq.data(), x.data(), y2.data(), n_in, n_out, n_tok);
    for (int64_t i = 0; i < n_out * n_tok; ++i) CHECK_NEAR(y1[i], y2[i], 1e-5);
  }
}

static void test_rmsnorm() {
  const float x[4] = {1, 2, 3, 4};
  const float w[4] = {1, 1, 2, 0.5f};
  float y[4];
  ref::rmsnorm(x, w, y, 4, 1e-6f);
  const double s = 1.0 / std::sqrt(7.5 + 1e-6);
  CHECK_NEAR(y[0], 1 * s, 1e-6);
  CHECK_NEAR(y[2], 3 * s * 2, 1e-6);
  CHECK_NEAR(y[3], 4 * s * 0.5, 1e-6);
}

static void test_rope() {
  // pos 0 is the identity.
  float v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  float c[8];
  std::memcpy(c, v, sizeof v);
  ref::rope(v, 2, 4, 4, 0, 10000.0f, ref::RopeMode::Normal);
  for (int i = 0; i < 8; ++i) CHECK_NEAR(v[i], c[i], 1e-7);

  // First pair has frequency 1: pos=1 rotates (1,0) by exactly 1 radian.
  float r[2] = {1, 0};
  ref::rope(r, 1, 2, 2, 1, 10000.0f, ref::RopeMode::Normal);
  CHECK_NEAR(r[0], std::cos(1.0), 1e-6);
  CHECK_NEAR(r[1], std::sin(1.0), 1e-6);

  // Rotation preserves the norm of each head.
  Rng rng;
  float h[64];
  for (auto& e : h) e = rng.next();
  double n0 = 0, n1 = 0;
  for (float e : h) n0 += double(e) * e;
  ref::rope(h, 1, 64, 64, 37, 10000.0f, ref::RopeMode::NeoX);
  for (float e : h) n1 += double(e) * e;
  CHECK_NEAR(n0, n1, 1e-4);

  // NeoX == Normal after interleaving the halves.
  float a[16], b[16];
  for (int i = 0; i < 16; ++i) a[i] = rng.next();
  for (int i = 0; i < 8; ++i) {
    b[2 * i] = a[i];
    b[2 * i + 1] = a[i + 8];
  }
  ref::rope(a, 1, 16, 16, 5, 10000.0f, ref::RopeMode::NeoX);
  ref::rope(b, 1, 16, 16, 5, 10000.0f, ref::RopeMode::Normal);
  for (int i = 0; i < 8; ++i) {
    CHECK_NEAR(a[i], b[2 * i], 1e-6);
    CHECK_NEAR(a[i + 8], b[2 * i + 1], 1e-6);
  }

  // n_rot < head_dim leaves the tail untouched.
  float p[6] = {1, 2, 3, 4, 5, 6};
  ref::rope(p, 1, 6, 4, 3, 10000.0f, ref::RopeMode::Normal);
  CHECK(p[4] == 5 && p[5] == 6);

  // Frequency factors (Llama 3 rope_freqs) divide each pair's frequency: factor f at position pos rotates
  // like factor 1 at position pos / f.
  const float ff[2] = {1.0f, 4.0f};
  CHECK_NEAR(ref::rope_freq(1, 4, 10000.0f, ff), 0.01 / 4.0, 1e-12);
  float r1[4] = {1, 0, 1, 0}, r2[4] = {1, 0, 1, 0};
  ref::rope(r1, 1, 4, 4, 8, 10000.0f, ref::RopeMode::Normal, ff);
  ref::rope(r2, 1, 4, 4, 2, 10000.0f, ref::RopeMode::Normal);
  CHECK_NEAR(r1[2], r2[2], 1e-6);
  CHECK_NEAR(r1[3], r2[3], 1e-6);
}

static void test_activations() {
  float x[3] = {1000.0f, 1001.0f, 1002.0f};  // must not overflow
  ref::softmax_inplace(x, 3);
  CHECK_NEAR(x[0] + x[1] + x[2], 1.0, 1e-6);
  CHECK_NEAR(x[2] / x[1], std::exp(1.0), 1e-4);

  float s[2] = {0.0f, 2.0f};
  ref::silu_inplace(s, 2);
  CHECK_NEAR(s[0], 0.0, 1e-7);
  CHECK_NEAR(s[1], 2.0 / (1.0 + std::exp(-2.0)), 1e-6);

  const float g[2] = {2.0f, -1.0f}, u[2] = {3.0f, 4.0f};
  float o[2];
  ref::swiglu(g, u, o, 2);
  CHECK_NEAR(o[0], 3.0 * 2.0 / (1.0 + std::exp(-2.0)), 1e-5);
  CHECK_NEAR(o[1], 4.0 * -1.0 / (1.0 + std::exp(1.0)), 1e-5);

  // GeGLU (Gemma): GELU with the tanh approximation, times up.
  const float gg[4] = {-3.0f, -0.5f, 0.0f, 2.0f}, uu[4] = {1.0f, 2.0f, 3.0f, -1.5f};
  float go[4];
  ref::geglu(gg, uu, go, 4);
  for (int i = 0; i < 4; ++i) {
    const double x = gg[i];
    const double gelu = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    CHECK_NEAR(go[i], gelu * uu[i], 1e-6);
  }
}

// ---------- GGUF ----------

struct GGUFWriter {
  std::vector<uint8_t> b;
  template <typename T>
  void put(T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
  }
  void str(const std::string& s) {
    put<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
  void pad(size_t align) {
    while (b.size() % align) b.push_back(0);
  }
};

static std::vector<uint8_t> make_test_gguf() {
  GGUFWriter w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(2);  // tensors
  w.put<uint64_t>(5);  // kvs

  w.str("general.architecture");
  w.put<uint32_t>(8);
  w.str("llama");
  w.str("general.alignment");
  w.put<uint32_t>(4);
  w.put<uint32_t>(32);
  w.str("llama.block_count");
  w.put<uint32_t>(4);
  w.put<uint32_t>(2);
  w.str("tokenizer.ggml.tokens");
  w.put<uint32_t>(9);
  w.put<uint32_t>(8);
  w.put<uint64_t>(3);
  w.str("a");
  w.str("bb");
  w.str("ccc");
  w.str("test.scores");
  w.put<uint32_t>(9);
  w.put<uint32_t>(6);
  w.put<uint64_t>(3);
  w.put<float>(1.5f);
  w.put<float>(-2.0f);
  w.put<float>(0.25f);

  // tensor "w": F32 [4 x 2] at offset 0 (32 bytes); tensor "q": Q8_0 [32] at offset 32.
  w.str("w");
  w.put<uint32_t>(2);
  w.put<uint64_t>(4);
  w.put<uint64_t>(2);
  w.put<uint32_t>(0);
  w.put<uint64_t>(0);
  w.str("q");
  w.put<uint32_t>(1);
  w.put<uint64_t>(32);
  w.put<uint32_t>(8);
  w.put<uint64_t>(32);

  w.pad(32);
  for (int i = 0; i < 8; ++i) w.put<float>(static_cast<float>(i));
  std::vector<float> qsrc(32);
  for (int i = 0; i < 32; ++i) qsrc[i] = (i - 16) * 0.1f;
  std::vector<uint8_t> qb(34);
  ref::quantize_row_q8_0(qsrc.data(), qb.data(), 32);
  w.b.insert(w.b.end(), qb.begin(), qb.end());
  return w.b;
}

static bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
  std::fclose(f);
  return ok;
}

static void test_gguf(const std::string& dir) {
  const std::string path = dir + "/tikau_test.gguf";
  const std::vector<uint8_t> bytes = make_test_gguf();
  CHECK(write_file(path, bytes));

  {
    GGUFFile g;
    std::string err;
    const bool ok = g.load(path, &err);
    CHECK(ok);
    if (!ok) std::printf("  load error: %s\n", err.c_str());
    if (ok) {
      CHECK(g.version() == 3);
      CHECK(g.alignment() == 32);
      CHECK(g.get_string("general.architecture", "") == "llama");
      CHECK(g.get_int("llama.block_count", -1) == 2);
      CHECK(g.get_int("missing.key", 7) == 7);
      const GGUFKV* tok = g.find_kv("tokenizer.ggml.tokens");
      CHECK(tok && tok->arr_str.size() == 3 && tok->arr_str[2] == "ccc");
      const GGUFKV* sc = g.find_kv("test.scores");
      CHECK(sc && sc->arr_n == 3 && sc->arr_type == GGUFType::FLOAT32);
      if (sc && sc->arr_data) {
        float f;
        std::memcpy(&f, sc->arr_data + 4, 4);
        CHECK(f == -2.0f);
      }
      const Tensor* t = g.find_tensor("w");
      CHECK(t && t->type == DType::F32 && t->ne[0] == 4 && t->ne[1] == 2);
      if (t) CHECK(t->f32()[7] == 7.0f);
      const Tensor* q = g.find_tensor("q");
      CHECK(q && q->type == DType::Q8_0);
      if (q) {
        float out[32];
        CHECK(ref::dequantize_row(DType::Q8_0, q->data, out, 32));
        CHECK_NEAR(out[0], -1.6, 0.01);
      }
    }
  }

  // Every truncation must be rejected cleanly (no crash, no out-of-bounds read).
  int accepted = 0;
  for (size_t cut = 1; cut < bytes.size(); ++cut) {
    std::vector<uint8_t> partial(bytes.begin(), bytes.begin() + static_cast<long>(cut));
    write_file(path, partial);
    GGUFFile g;
    std::string err;
    if (g.load(path, &err)) ++accepted;
  }
  CHECK(accepted == 0);

  // Corrupt magic and an absurd string length.
  std::vector<uint8_t> bad = bytes;
  bad[0] = 'X';
  write_file(path, bad);
  {
    GGUFFile g;
    std::string err;
    CHECK(!g.load(path, &err));
  }
  bad = bytes;
  bad[24] = 0xFF;  // high byte region of the first key length
  bad[31] = 0x7F;
  write_file(path, bad);
  {
    GGUFFile g;
    std::string err;
    CHECK(!g.load(path, &err));
  }
  std::remove(path.c_str());
}

static bool split_is(const std::string& text, tikau::PreTokenizer pre, const std::vector<std::string>& want) {
  const std::vector<std::string> got = tikau::pretokenize(text, pre);
  if (got != want) {
    std::printf("  pretokenize(\"%s\"):", text.c_str());
    for (const auto& g : got) std::printf(" [%s]", g.c_str());
    std::printf("\n");
  }
  return got == want;
}

static void test_pretokenize() {
  using P = tikau::PreTokenizer;
  CHECK(split_is("Hello world!", P::GPT2, {"Hello", " world", "!"}));
  CHECK(split_is("It's they'll", P::GPT2, {"It", "'s", " they", "'ll"}));
  CHECK(split_is("a  b", P::GPT2, {"a", " ", " b"}));
  CHECK(split_is("x   ", P::GPT2, {"x", "   "}));
  CHECK(split_is("price 42", P::GPT2, {"price", " 42"}));
  CHECK(split_is("caf\xC3\xA9 ok", P::GPT2, {"caf\xC3\xA9", " ok"}));  // e-acute is a letter
  CHECK(split_is("abc123", P::SmolLM, {"abc", "1", "2", "3"}));
  CHECK(split_is("price 42", P::SmolLM, {"price", " ", "4", "2"}));
  CHECK(split_is("x \xD9\xA1\xD9\xA2", P::SmolLM, {"x", " \xD9\xA1\xD9\xA2"}));  // Arabic-Indic digits: not split
  CHECK(split_is("Hello\n\nworld", P::Qwen2, {"Hello", "\n\n", "world"}));
  CHECK(split_is("DON'T", P::Qwen2, {"DON", "'T"}));
  CHECK(split_is("abc123", P::Qwen2, {"abc", "1", "2", "3"}));
  CHECK(split_is("a.\nb", P::Qwen2, {"a", ".\n", "b"}));
  CHECK(split_is("(hello", P::Qwen2, {"(hello"}));
  // Llama 3: the same rules, but digits in runs of up to three.
  CHECK(split_is("abc1234567", P::Llama3, {"abc", "123", "456", "7"}));
  CHECK(split_is("Hello\n\nworld", P::Llama3, {"Hello", "\n\n", "world"}));
  CHECK(split_is("", P::GPT2, {}));
}

// ---- fast kernels -------------------------------------------------------------------------------------------

// Random but valid weight rows: random bytes, with every fp16 scale/offset field replaced by a sane value.
static std::vector<uint8_t> make_weights(DType t, int64_t n_in, int64_t n_out, Rng& r) {
  const size_t rb = row_size(t, n_in);
  std::vector<uint8_t> w(rb * static_cast<size_t>(n_out));
  for (auto& b : w) b = static_cast<uint8_t>(static_cast<int>((r.next() + 1.0f) * 128.0f) & 0xFF);
  auto put = [&](size_t off, float v) {
    const uint16_t h = ref::fp32_to_fp16(v);
    std::memcpy(&w[off], &h, 2);
  };
  const TypeTraits& tt = type_traits(t);
  const int64_t nblk = n_in / tt.block_size;
  for (int64_t o = 0; o < n_out; ++o) {
    for (int64_t b = 0; b < nblk; ++b) {
      const size_t base = static_cast<size_t>(o) * rb + static_cast<size_t>(b) * tt.type_size;
      switch (t) {
        case DType::Q8_0: case DType::Q4_0: case DType::Q5_0: put(base, 0.02f * r.next()); break;
        case DType::Q4_1: case DType::Q5_1: case DType::Q4_K: case DType::Q5_K:
          put(base, 0.02f * r.next());
          put(base + 2, 0.02f * r.next());
          break;
        case DType::Q6_K: put(base + 208, 0.02f * r.next()); break;
        default: break;
      }
    }
  }
  return w;
}

static void test_fast_kernels() {
  using namespace tikau::fast;
  const DType types[] = {DType::Q8_0, DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1,
                         DType::Q4_K, DType::Q5_K, DType::Q6_K};
  const int64_t n_in = 512, n_out = 13;  // 13 rows: three groups of 4 and a tail row
  const Isa best = detect_isa();
  Rng r;
  for (DType t : types) {
    std::vector<uint8_t> wb = make_weights(t, n_in, n_out, r);
    Tensor W;
    W.type = t;
    W.n_dims = 2;
    W.ne[0] = n_in;
    W.ne[1] = n_out;
    W.data = wb.data();
    for (int64_t n_tok : {1, 3, 21}) {  // 21 tokens: a full 16-token tile and a partial one
      std::vector<float> X(static_cast<size_t>(n_tok * n_in));
      for (auto& v : X) v = r.next();
      QuantAct qa;
      quantize_act(X.data(), n_tok, n_in, &qa, Isa::Scalar);

      // Expected: dequantized weights times dequantized activations, in double.
      std::vector<float> wrow(static_cast<size_t>(n_in));
      std::vector<float> Ys(static_cast<size_t>(n_tok * n_out));
      matmul_rows(W, qa, Ys.data(), 0, n_out, Isa::Scalar);
      double max_err = 0.0, max_ref = 0.0;
      for (int64_t o = 0; o < n_out; ++o) {
        CHECK(ref::dequantize_row(t, wb.data() + static_cast<size_t>(o) * W.row_bytes(), wrow.data(), n_in));
        for (int64_t k = 0; k < n_tok; ++k) {
          double acc = 0.0;
          for (int64_t i = 0; i < n_in; ++i)
            acc += static_cast<double>(wrow[i]) * qa.q[static_cast<size_t>(k * n_in + i)] * qa.d[static_cast<size_t>(k * (n_in / 32) + i / 32)];
          max_err = std::max(max_err, std::fabs(acc - Ys[static_cast<size_t>(k * n_out + o)]));
          max_ref = std::max(max_ref, std::fabs(acc));
        }
      }
      if (!(max_err <= 1e-5 * std::max(1.0, max_ref)))
        std::printf("  %s n_tok=%lld: max err %.3g (max |y| %.3g)\n", type_traits(t).name, static_cast<long long>(n_tok), max_err, max_ref);
      CHECK(max_err <= 1e-5 * std::max(1.0, max_ref));

      if (best != Isa::Scalar) {
        // The NEON kernels must match the scalar ones bit for bit, including activation quantization.
        QuantAct qn;
        quantize_act(X.data(), n_tok, n_in, &qn, best);
        CHECK(qn.q == qa.q && qn.d == qa.d && qn.sx == qa.sx);
        std::vector<float> Yn(Ys.size());
        matmul_rows(W, qa, Yn.data(), 0, n_out, best);
        CHECK(std::memcmp(Yn.data(), Ys.data(), Ys.size() * sizeof(float)) == 0);
        // Row ranges that do not start on a group of 4 (as a thread split can produce).
        std::vector<float> Yp(Ys.size(), 0.0f);
        matmul_rows(W, qa, Yp.data(), 0, 5, best);
        matmul_rows(W, qa, Yp.data(), 5, n_out, best);
        CHECK(std::memcmp(Yp.data(), Ys.data(), Ys.size() * sizeof(float)) == 0);
      }
    }
  }
  std::printf("  fast kernels: %s\n", isa_name(best));

  // Threaded matmul must equal the single-threaded result exactly.
  std::vector<uint8_t> wb = make_weights(DType::Q4_0, 256, 37, r);
  Tensor W;
  W.type = DType::Q4_0;
  W.n_dims = 2;
  W.ne[0] = 256;
  W.ne[1] = 37;
  W.data = wb.data();
  std::vector<float> X(2 * 256);
  for (auto& v : X) v = r.next();
  QuantAct qa;
  quantize_act(X.data(), 2, 256, &qa, best);
  std::vector<float> y1(2 * 37), y3(2 * 37);
  ThreadPool p1(1), p3(3);
  CHECK(matmul(W, qa, y1.data(), p1, best));
  CHECK(matmul(W, qa, y3.data(), p3, best));
  CHECK(std::memcmp(y1.data(), y3.data(), y1.size() * sizeof(float)) == 0);
  CHECK(!supported(DType::F32) && !supported(DType::Q2_K));
}

static void test_packed_kernels() {
  using namespace tikau::fast;
  const DType bases[] = {DType::Q4_0, DType::Q4_1, DType::Q8_0, DType::Q6_K, DType::Q4_K, DType::Q5_K, DType::Q5_0, DType::Q5_1};
  const int64_t n_in = 512, n_out = 12;  // two K-quant super-blocks per row
  const Isa best = detect_isa();
  Rng r;
  for (DType bt : bases) {
    std::vector<uint8_t> wb = make_weights(bt, n_in, n_out, r);
    Tensor W;
    W.type = bt;
    W.n_dims = 2;
    W.ne[0] = n_in;
    W.ne[1] = n_out;
    W.data = wb.data();
    const size_t rb = W.row_bytes();
    const DType pt = packed_type_for(bt);
    CHECK(pt != bt && packed_rows(pt) == 4 && base_type(pt) == bt && row_size(pt, n_in) == rb);
    std::vector<uint8_t> pb(wb.size());
    for (int64_t g = 0; g < n_out / 4; ++g)
      CHECK(pack_group(pt, wb.data() + static_cast<size_t>(g) * 4 * rb, rb, n_in, pb.data() + static_cast<size_t>(g) * 4 * rb));
    Tensor P = W;
    P.type = pt;
    P.data = pb.data();
    // Every row unpacks to the original bytes, and dequantizes identically.
    std::vector<uint8_t> row(rb);
    std::vector<float> fa(static_cast<size_t>(n_in)), fb(static_cast<size_t>(n_in));
    bool same = true;
    for (int64_t o = 0; o < n_out; ++o) {
      same = same && unpack_row(P, o, row.data()) && std::memcmp(row.data(), wb.data() + static_cast<size_t>(o) * rb, rb) == 0;
      same = same && dequantize_tensor_row(P, o, fa.data()) && dequantize_tensor_row(W, o, fb.data()) && fa == fb;
    }
    CHECK(same);
    for (int64_t n_tok : {1, 3, 8, 13, 21}) {
      std::vector<float> X(static_cast<size_t>(n_tok * n_in));
      for (auto& v : X) v = r.next();
      // Each packed type with the per-32 activations and, where it can use them, with the per-256 ones.
      for (bool kact : {false, true}) {
      if (kact && !uses_k_act(pt)) continue;
      QuantAct qa;
      if (!kact && needs_k_act(pt)) {  // without the per-256 activations these must refuse, not read empty buffers
        quantize_act(X.data(), n_tok, n_in, &qa, Isa::Scalar);
        std::vector<float> Yx(static_cast<size_t>(n_tok * n_out));
        ThreadPool pool1(1);
        CHECK(!matmul(P, qa, Yx.data(), pool1, Isa::Scalar));
        continue;
      }
      quantize_act(X.data(), n_tok, n_in, &qa, Isa::Scalar);
      if (kact) quantize_act_k(X.data(), &qa, Isa::Scalar);
      if (best != Isa::Scalar) {  // both quantizers bit-identical
        QuantAct qb;
        quantize_act(X.data(), n_tok, n_in, &qb, best);
        if (kact) quantize_act_k(X.data(), &qb, best);
        CHECK(qb.q == qa.q && qb.d == qa.d && qb.sx == qa.sx && qb.s16 == qa.s16 && qb.qk == qa.qk &&
              qb.dk == qa.dk && qb.sk16 == qa.sk16);
      }
      {  // on several threads: the same
        ThreadPool pool(3);
        QuantAct qb, qc;
        quantize_act(X.data(), n_tok, n_in, &qb, best, &pool);
        if (kact) quantize_act_k(X.data(), &qb, best, &pool);
        CHECK(qb.q == qa.q && qb.d == qa.d && qb.sx == qa.sx && qb.s16 == qa.s16 && qb.qk == qa.qk &&
              qb.dk == qa.dk && qb.sk16 == qa.sk16 && qb.kb == qa.kb);
        qc = qa;
        interleave_act(pt, &qb, best, &pool);
        interleave_act(pt, &qc, best);
        CHECK(qb.q8 == qc.q8 && qb.d8 == qc.d8 && qb.sx8 == qc.sx8 && qb.qk8 == qc.qk8);
      }
      std::vector<float> Yp(static_cast<size_t>(n_tok * n_out)), Yu(Yp.size());
      matmul_rows(P, qa, Yp.data(), 0, n_out, Isa::Scalar);
      if (kact) {
        // Reference: double dot product of the dequantized weights and the dequantized per-256 activations.
        for (int64_t t = 0; t < n_tok; ++t)
          for (int64_t o = 0; o < n_out; ++o) {
            CHECK(dequantize_tensor_row(W, o, fb.data()));
            double s = 0.0;
            for (int64_t i = 0; i < n_in; ++i)
              s += static_cast<double>(fb[static_cast<size_t>(i)]) * qa.qk[static_cast<size_t>(t * n_in + i)] *
                   qa.dk[static_cast<size_t>(t * (n_in / 256) + i / 256)];
            Yu[static_cast<size_t>(t * n_out + o)] = static_cast<float>(s);
          }
      } else {
        matmul_rows(W, qa, Yu.data(), 0, n_out, Isa::Scalar);
      }
      double max_err = 0.0, max_ref = 0.0;
      for (size_t i = 0; i < Yp.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(Yp[i] - Yu[i])));
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(Yu[i])));
      }
      CHECK(max_err <= 1e-5 * std::max(1.0, max_ref));
      if (best != Isa::Scalar) {
        std::vector<float> Yn(Yp.size());
        matmul_rows(P, qa, Yn.data(), 0, n_out, best);
        CHECK(std::memcmp(Yn.data(), Yp.data(), Yp.size() * sizeof(float)) == 0);
        std::vector<float> Yt(Yp.size());
        for (int nth : {2, 3}) {
          ThreadPool pool(nth);
          CHECK(matmul(P, qa, Yt.data(), pool, best));
          CHECK(std::memcmp(Yt.data(), Yp.data(), Yp.size() * sizeof(float)) == 0);
        }
        if (uses_interleaved(pt)) {  // the interleaved activations change the speed, not one bit of the result
          QuantAct qi = qa;
          interleave_act(pt, &qi, best);
#if defined(__aarch64__)
          CHECK((uses_k_act(pt) ? qi.qk8 : qi.q8).empty() == (n_tok < 8 || (uses_k_act(pt) && !kact)));
#endif
          std::fill(Yt.begin(), Yt.end(), -1.0f);
          matmul_rows(P, qi, Yt.data(), 0, n_out, best);
          CHECK(std::memcmp(Yt.data(), Yp.data(), Yp.size() * sizeof(float)) == 0);
          quantize_act(X.data(), n_tok, n_in, &qi, best);  // new activations drop the old copy
          CHECK(qi.q8.empty() && qi.qk8.empty());
        }
      }
      }
    }
  }
}


static void test_threadpool() {
  for (int n : {1, 2, 4}) {
    ThreadPool pool(n);
    CHECK(pool.size() == n);
    std::vector<int> hits(static_cast<size_t>(n), 0);
    for (int rep = 0; rep < 200; ++rep)  // many short jobs, as in decode
      pool.run([&](int tid, int nth) {
        if (nth == n) hits[static_cast<size_t>(tid)]++;
      });
    bool all = true;
    for (int h : hits) all = all && h == 200;
    CHECK(all);
  }
}

// set_active between runs: each run reaches exactly threads 0..active-1, once each, with nth == active. Switching
// often (as the governor may) must never lose a job or hang.
static void test_threadpool_active() {
  ThreadPool pool(4);
  const int pattern[] = {4, 1, 2, 4, 3, 1, 4, 2, 2, 3};
  bool ok = true;
  for (int rep = 0; rep < 300; ++rep) {
    const int na = pattern[rep % 10];
    pool.set_active(na);
    ok = ok && pool.active() == na;
    std::vector<int> hits(4, 0);
    int bad_nth = 0;
    for (int j = 0; j < 5; ++j)
      pool.run([&](int tid, int nth) {
        hits[static_cast<size_t>(tid)]++;
        if (nth != na) bad_nth++;
      });
    for (int t = 0; t < 4; ++t) ok = ok && hits[static_cast<size_t>(t)] == (t < na ? 5 : 0);
    ok = ok && bad_nth == 0;
  }
  CHECK(ok);
  pool.set_active(0);  // clamped
  CHECK(pool.active() == 1);
  pool.set_active(9);
  CHECK(pool.active() == 4);
}

// The race fixed on 2026-12-16: a worker left out of a job, paused before checking, must not run the next job (which
// may include it) as if it were the one it saw. Tiny jobs, the count changing after every job; under load (other
// threads busy) this crashed or double-counted within a few thousand jobs before the fix.
static void test_threadpool_switch_race() {
  ThreadPool pool(4);
  bool ok = true;
  std::atomic<int> calls{0};
  for (int rep = 0; rep < 20000 && ok; ++rep) {
    const int na = 1 + (rep * 7) % 4;
    pool.set_active(na);
    calls = 0;
    std::vector<std::atomic<int>> hits(4);
    for (auto& h : hits) h = 0;
    pool.run([&](int tid, int nth) {
      hits[static_cast<size_t>(tid)]++;
      calls++;
      if (nth != na) ok = false;
    });
    ok = ok && calls == na;
    for (int t = 0; t < 4; ++t) ok = ok && hits[static_cast<size_t>(t)] == (t < na ? 1 : 0);
  }
  CHECK(ok);
}

static void test_cpu_plan() {
  // Moto G54 (Dimensity 7020): cpu0-5 A55 (capacity 1024 * 2.0/2.2 * A55/A78 ~ 400), cpu6-7 A78 (1024).
  std::vector<CpuCore> g54;
  for (int i = 0; i < 6; ++i) g54.push_back({i, 400});
  g54.push_back({6, 1024});
  g54.push_back({7, 1024});
  CHECK((plan_cpus(g54, 2) == std::vector<int>{7, 6}));  // top-app cpuset: both big cores
  CHECK((plan_cpus(g54, 4) == std::vector<int>{7, 6}));  // never spill onto little cores
  CHECK((plan_cpus(g54, 1) == std::vector<int>{7}));
  std::vector<CpuCore> fg(g54.begin(), g54.begin() + 7);  // foreground cpuset 0-6 (background app)
  CHECK((plan_cpus(fg, 2) == std::vector<int>{6}));
  std::vector<CpuCore> little(g54.begin(), g54.begin() + 4);  // background cpuset 0-3
  CHECK((plan_cpus(little, 2) == std::vector<int>{3, 2}));
  // prime + big + little (e.g. 1x X1 @1024, 3x A78 @ 860, 4x A55 @ 250): prime and big form one tier (>= 80%)
  std::vector<CpuCore> tri = {{0, 250}, {1, 250}, {2, 250}, {3, 250}, {4, 860}, {5, 860}, {6, 860}, {7, 1024}};
  CHECK((plan_cpus(tri, 8) == std::vector<int>{7, 6, 5, 4}));
  CHECK((plan_cpus(tri, 3) == std::vector<int>{7, 6, 5}));
  CHECK(plan_cpus({}, 2).empty());
  CHECK(plan_cpus(g54, 0).empty());

  // Helpers for prompts: slower cores only, two cores stay free.
  CHECK((plan_helpers(g54, {7, 6}, 4) == std::vector<int>{5, 4, 3, 2}));
  CHECK((plan_helpers(g54, {7, 6}, 8) == std::vector<int>{5, 4, 3, 2}));
  CHECK((plan_helpers(g54, {7, 6}, 1) == std::vector<int>{5}));
  CHECK(plan_helpers(g54, {7, 6}, 0).empty());
  CHECK((plan_helpers(fg, {6}, 4) == std::vector<int>{5, 4, 3, 2}));
  CHECK(plan_helpers(little, {3, 2}, 4).empty());
  CHECK(plan_helpers({}, {}, 4).empty());

  // Dealer: every item once, whatever the speeds; slow threads take less at a time.
  for (int nth : {1, 2, 6}) {
    ThreadPool pool(nth);
    if (nth == 6) pool.set_speeds({1024, 1024, 299, 299, 299, 299});
    for (int64_t n : {1, 5, 64, 2048}) {
      std::vector<std::atomic<int>> seen(static_cast<size_t>(n));
      for (auto& s : seen) s.store(0);
      Dealer deal(pool, n, 100);
      std::atomic<bool> fits{true};
      pool.run([&](int id, int) {
        for (int64_t b, e; deal.take(id, &b, &e);) {
          if (e <= b || e - b > (id < 2 ? 100 : 29)) fits.store(false);
          for (int64_t i = b; i < e; ++i) seen[static_cast<size_t>(i)].fetch_add(1);
        }
      });
      bool once = true;
      for (auto& s : seen) once = once && s.load() == 1;
      CHECK(once && fits.load());
    }
  }
#if defined(__linux__) || defined(__ANDROID__)
  // Live: the governor plans on this machine and does not re-plan while nothing changes.
  CHECK(!allowed_cores().empty());
  ThreadPool pool(2);
  CpuGovernor gov(2);
  CHECK(gov.check(pool));
  CHECK(!gov.cpus().empty() && pool.active() == static_cast<int>(gov.cpus().size()));
  CHECK(!gov.check(pool));
  CHECK(gov.replans() == 1);
  int runs = 0;
  pool.run([&](int, int) { __atomic_fetch_add(&runs, 1, __ATOMIC_RELAXED); });
  CHECK(runs == pool.active());
#endif
}

// Decode tuner with synthetic timings: core 0 of {0, 1} gets half its time (another app is busy on it).
static void test_decode_tuner() {
  const int W = DecodeTuner::kWindow;
  DecodeTuner t;
  t.reset(2);
  CHECK((t.cores() == std::vector<int>{0, 1}));
  // Balanced: nothing changes over many windows.
  for (int i = 0; i < 20 * W; ++i) CHECK(!t.record(0.040, {0.030, 0.029}));
  CHECK((t.cores() == std::vector<int>{0, 1}) && t.changes() == 0);
  // One disturbed window: no trial.
  for (int i = 0; i < W; ++i) CHECK(!t.record(0.075, {0.060, 0.030}));
  for (int i = 0; i < W; ++i) CHECK(!t.record(0.040, {0.030, 0.029}));
  CHECK((t.cores() == std::vector<int>{0, 1}));
  // Core 0 slow (its share takes 2x) two windows in a row: the tuner tries core 1 alone.
  bool changed = false;
  for (int i = 0; i < 2 * W; ++i) changed = t.record(0.075, {0.060, 0.030}) || changed;
  CHECK(changed && (t.cores() == std::vector<int>{1}));
  // Core 1 alone is faster (0.056 < 0.95 * 0.075): kept.
  for (int i = 0; i < W; ++i) t.record(0.056, {0.055});
  CHECK((t.cores() == std::vector<int>{1}) && t.changes() == 1);
  // After kRetryFull tokens it re-tries both; the other app has gone, both are faster now: back to {0, 1}.
  for (int i = 0; i < DecodeTuner::kRetryFull; ++i) t.record(0.056, {0.055});
  CHECK((t.cores() == std::vector<int>{0, 1}));
  for (int i = 0; i < W; ++i) t.record(0.040, {0.030, 0.029});
  CHECK((t.cores() == std::vector<int>{0, 1}) && t.changes() == 2);
  // A trial that does not help is undone, and no new trial starts during the back-off.
  DecodeTuner u;
  u.reset(2);
  for (int i = 0; i < 2 * W; ++i) u.record(0.050, {0.045, 0.030});  // thread 0 slow -> trial {1}
  CHECK((u.cores() == std::vector<int>{1}));
  for (int i = 0; i < W; ++i) u.record(0.070, {0.069});  // slower alone -> back to both
  CHECK((u.cores() == std::vector<int>{0, 1}) && u.changes() == 0);
  for (int i = 0; i < DecodeTuner::kBackoff * W; ++i) u.record(0.050, {0.045, 0.030});
  CHECK((u.cores() == std::vector<int>{0, 1}));
  // One core: nothing to tune.
  DecodeTuner one;
  one.reset(1);
  for (int i = 0; i < 4 * W; ++i) CHECK(!one.record(0.05, {0.05}));
}

static void test_clock_from_diff() {
  // G54 big cluster: 2.05 GHz until the cut, then 1.85 GHz for most of the window, idle steps between evals.
  std::vector<std::pair<int64_t, int64_t>> a = {{2200000, 100}, {2050000, 1000}, {1850000, 500}, {500000, 9000}};
  std::vector<std::pair<int64_t, int64_t>> b = {{2200000, 101}, {2050000, 1010}, {1850000, 650}, {500000, 9040}};
  int64_t top = 0, avg = 0;
  CHECK(clock_from_diff(a, b, 0.10, &top, &avg));
  CHECK(top == 1850000);  // 2.2 GHz (1 tick) and 2.05 GHz (10 ticks of 201) are under 10%
  CHECK(avg > 500000 && avg < 1850000);
  CHECK(!clock_from_diff(a, a, 0.10, &top, &avg));  // nothing elapsed
  CHECK(clock_from_diff({}, b, 0.10, &top, &avg) && top == 500000);  // counts since boot: mostly idle
#if defined(__linux__)
  ClockMonitor m;
  if (m.init(0)) {  // counters readable on this machine: a first window is reported
    CHECK(!m.poll(1e9));
    volatile double x = 0;
    for (int i = 0; i < 20000000; ++i) x = x + 1.0;
    m.poll(0.0);
    CHECK(!m.status().valid || m.status().top_khz > 0);
  }
#endif
}

static void test_memory_monitor() {
#if defined(__linux__)
  const MemoryStatus a = read_memory_status();
  CHECK(a.valid && a.rss_anon_kb > 0 && a.majflt >= 0);
  {
    std::vector<char> big(64u << 20);  // 64 MB, touched: must show up as anonymous memory
    for (size_t i = 0; i < big.size(); i += 4096) big[i] = static_cast<char>(i);
    const MemoryStatus b = read_memory_status();
    CHECK(b.rss_anon_kb - a.rss_anon_kb > 50 * 1024);
    CHECK(big[4096] == static_cast<char>(4096));
  }
  MemoryMonitor m;
  CHECK(m.poll(0.0) && m.status().valid && m.status().majflt_per_s == 0.0);
  CHECK(!m.poll(1e9));
  CHECK(m.poll(0.0) && m.status().majflt_per_s >= 0.0);
  CHECK(!m.status().describe().empty());
#endif
}

static void test_zero_buffer() {
  ZeroBuffer z;
  const size_t n = 16u << 20;  // 16 M floats = 64 MB
  const int64_t a0 = read_memory_status().rss_anon_kb;
  CHECK(z.allocate(n) && z.size() == n && z.data() != nullptr);
  CHECK(z.data()[0] == 0.0f && z.data()[n - 1] == 0.0f);
#if defined(__linux__)
  CHECK(read_memory_status().rss_anon_kb - a0 < 4 * 1024);  // reserved, not resident
#endif
  for (size_t i = 0; i < n / 4; ++i) z.data()[i] = 1.0f;  // write the first quarter
#if defined(__linux__)
  const int64_t a1 = read_memory_status().rss_anon_kb - a0;
  CHECK(a1 > 14 * 1024 && a1 < 20 * 1024);  // ~16 MB resident
#endif
  z.release();
  CHECK(z.data()[0] == 0.0f && z.data()[n / 4 - 1] == 0.0f && z.size() == n);
#if defined(__linux__)
  CHECK(read_memory_status().rss_anon_kb - a0 < 4 * 1024);  // handed back
#endif
  z.data()[5] = 2.0f;  // still usable after release
  CHECK(z.data()[5] == 2.0f);
  // Part of the buffer: the pages inside go back, everything outside the range keeps its value.
  for (size_t i = 0; i < n / 2; ++i) z.data()[i] = 3.0f;  // 32 MB
  z.release_bytes(1001 * sizeof(float), (n / 4 + 1001) * sizeof(float));
  CHECK(z.data()[1000] == 3.0f && z.data()[n / 4 + 1001] == 3.0f && z.data()[n / 2 - 1] == 3.0f);
#if defined(__linux__)
  const int64_t a2 = read_memory_status().rss_anon_kb - a0;
  CHECK(a2 > 14 * 1024 && a2 < 20 * 1024);
#endif
  z.release_bytes(0, n * sizeof(float) * 2);  // past the end: up to the end
  CHECK(z.data()[n / 2 - 1] == 0.0f);
}

// A tiny random FP32 model (vocab 64, 4 heads of 16, 2 KV heads) of the given architecture.
static std::vector<uint8_t> make_tiny_model(const std::string& arch, int64_t n_layer, int64_t n_swa) {
  const uint64_t V = 64, D = 64, HD = 16, NH = 4, NKV = 2, FF = 96;
  struct T { std::string name; uint64_t a, b; };  // b = 0: one-dimensional
  std::vector<T> ts = {{"token_embd.weight", D, V}, {"output_norm.weight", D, 0}};
  for (int64_t l = 0; l < n_layer; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    ts.insert(ts.end(), {{p + "attn_norm.weight", D, 0}, {p + "attn_q.weight", D, NH * HD},
                         {p + "attn_k.weight", D, NKV * HD}, {p + "attn_v.weight", D, NKV * HD},
                         {p + "attn_output.weight", NH * HD, D}, {p + "ffn_norm.weight", D, 0},
                         {p + "ffn_gate.weight", D, FF}, {p + "ffn_up.weight", D, FF}, {p + "ffn_down.weight", FF, D}});
    if (arch == "gemma3")
      ts.insert(ts.end(), {{p + "attn_q_norm.weight", HD, 0}, {p + "attn_k_norm.weight", HD, 0},
                           {p + "post_attention_norm.weight", D, 0}, {p + "post_ffw_norm.weight", D, 0}});
  }
  GGUFWriter w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(ts.size());
  std::vector<std::pair<std::string, uint32_t>> kv = {
      {"embedding_length", D}, {"block_count", static_cast<uint32_t>(n_layer)}, {"feed_forward_length", FF},
      {"attention.head_count", NH}, {"attention.head_count_kv", NKV}, {"attention.key_length", HD},
      {"attention.value_length", HD}};
  if (n_swa > 0) kv.push_back({"attention.sliding_window", static_cast<uint32_t>(n_swa)});
  w.put<uint64_t>(kv.size() + 2);
  w.str("general.architecture");
  w.put<uint32_t>(8);
  w.str(arch);
  w.str(arch + ".rope.freq_base");
  w.put<uint32_t>(6);
  w.put<float>(500.0f);
  for (auto& e : kv) {
    w.str(arch + "." + e.first);
    w.put<uint32_t>(4);
    w.put<uint32_t>(e.second);
  }
  uint64_t off = 0;
  for (auto& t : ts) {
    w.str(t.name);
    w.put<uint32_t>(t.b ? 2 : 1);
    w.put<uint64_t>(t.a);
    if (t.b) w.put<uint64_t>(t.b);
    w.put<uint32_t>(0);
    w.put<uint64_t>(off);
    off += (t.a * (t.b ? t.b : 1) * 4 + 31) / 32 * 32;
  }
  w.pad(32);
  Rng rng;
  for (auto& t : ts) {
    const bool norm = t.b == 0;
    for (uint64_t i = 0; i < t.a * (t.b ? t.b : 1); ++i) w.put<float>(norm ? 1.0f + 0.2f * rng.next() : 0.3f * rng.next());
    w.pad(32);
  }
  return w.b;
}

static double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  return m;
}

// Sliding-window layers free what they can no longer see. A session that keeps everything is the measure: the same random
// mix of evals, rewinds, drops, window changes and restarts from a file must give the same logits, bit for bit, also when
// freed values are overwritten with NaN, and when the text is evaluated one token at a time.
static void test_old_local(const std::string& dir) {
  using Old = SessionOptions::OldLocal;
  std::string err;
  Rng rng;
  auto pick = [&](int64_t n) { return std::min<int64_t>(n - 1, static_cast<int64_t>((rng.next() + 1.0f) * 0.5f * static_cast<float>(n))); };
  int refused = 0, restarts = 0, went_far = 0, smaller = 0, evals = 0;
  for (int64_t w : {6, 25}) {
    CHECK(write_file(dir + "/tiny.gguf", make_tiny_model("gemma3", 7, w)));  // layer 5 is global, the others local
    GGUFFile g;
    Model m;
    const bool loaded = g.load(dir + "/tiny.gguf", &err) && m.load(g, &err);
    CHECK(loaded && m.config().is_swa(4) && !m.config().is_swa(5));
    if (!loaded) return;
    for (int mode = 0; mode < 3; ++mode) {  // reference, fast FP32 cache, fast FP16 cache
      for (int trial = 0; trial < 8; ++trial) {
        // Session 3 takes one token at a time. It frees at other moments, so only rewinds that must always work are compared.
        const bool single = trial % 2 == 0;
        const int n_s = single ? 4 : 3;
        const Old kinds[4] = {Old::Keep, Old::Poison, Old::Release, Old::Poison};
        std::unique_ptr<Session> s[4];
        SessionFile f[4];
        int64_t limit = 260;
        auto path = [&](int k) { return dir + "/local" + std::to_string(k) + ".kv"; };
        auto make = [&](int k) {
          SessionOptions o;
          o.fast = mode > 0;
          o.kv_f16 = mode == 2;
          o.old_local = kinds[k];
          f[k].close();
          s[k].reset(new Session);
          CHECK(s[k]->init(m, 260, &err, o) && s[k]->set_window(limit, 4, &err));
          if (k > 0) CHECK(f[k].open(path(k), *s[k], &err));
        };
        for (int k = 0; k < n_s; ++k) {
          std::remove(path(k).c_str());
          make(k);
        }
        bool same = true;
        int64_t peak = 0, dropped = 0;  // the furthest position evaluated, moved along when gaps close
        for (int step = 0; step < 50; ++step) {
          const int64_t n = s[0]->n_past(), what = pick(10);
          peak = std::max(n, peak - (s[0]->n_dropped() - dropped));
          dropped = s[0]->n_dropped();
          const int64_t room = Session::kRewindRoom - (peak - n);
          if (what == 0 && n > 0) {
            if (single && room < 1) continue;
            const int64_t back = std::min(n, 1 + pick(single ? room : 150));
            const bool ok = s[1]->rewind(back, &err);
            CHECK(ok || back > room || dropped > 0);
            if (ok && back > room) ++went_far;
            if (ok && back == n) peak = 0;
            refused += !ok;
            for (int k = 0; k < n_s; ++k)
              if (k != 1 && (ok || k > 0)) CHECK(s[k]->rewind(back, &err) == ok);
            for (int k = 0; k < n_s; ++k) CHECK(s[k]->n_past() == (ok ? n - back : n));
          } else if (what == 1 && n > 8) {  // something stays behind the gap
            const int64_t b = pick(n - 2), c = 1 + pick(n - b - 1);
            for (int k = 0; k < n_s; ++k) CHECK(s[k]->drop(b, c, &err));
          } else if (what == 2) {
            limit = 60 + pick(201);
            for (int k = 0; k < n_s; ++k) CHECK(s[k]->set_window(limit, 4, &err));
          } else if (what <= 4) {
            for (int k = 1; k < n_s; ++k) CHECK(f[k].save("", &err));
            if (what == 4) {
              for (int k = 1; k < n_s; ++k) {
                make(k);
                CHECK(s[k]->n_past() == n && s[k]->tokens() == s[0]->tokens());
              }
              ++restarts;
            }
          } else {
            std::vector<int32_t> t(static_cast<size_t>(1 + pick(what == 9 ? 90 : 12)));
            for (int32_t& id : t) id = static_cast<int32_t>(pick(64));
            const auto len = static_cast<int64_t>(t.size());
            std::vector<float> want, got;
            CHECK(s[0]->eval(t.data(), len, true, &want, &err));
            for (int k = 1; k < 3; ++k) {
              CHECK(s[k]->eval(t.data(), len, true, &got, &err));
              same = same && got == want;  // NaN is equal to nothing, so a freed value cannot pass
            }
            for (int64_t i = 0; single && i < len; ++i) {
              CHECK(s[3]->eval(&t[static_cast<size_t>(i)], 1, false, &got, &err));
              same = same && std::equal(got.begin(), got.end(), want.begin() + i * 64);
            }
            ++evals;
          }
          CHECK(s[2]->kv_bytes_in_use() <= s[0]->kv_bytes_in_use());
          smaller += s[2]->kv_bytes_in_use() < s[0]->kv_bytes_in_use();
        }
        CHECK(same);
      }
      // The check can fail: a session whose freed values are still needed gives something else.
      Session a, b;
      SessionOptions o;
      o.fast = mode > 0;
      o.kv_f16 = mode == 2;
      o.old_local = Old::Keep;
      std::vector<int32_t> t(100, 7);
      for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<int32_t>(i * 13 % 64);
      std::vector<float> x, y;
      CHECK(a.init(m, 128, &err, o) && a.eval(t.data(), 100, false, &x, &err) && a.rewind(90, &err));
      o.old_local = Old::Release;
      CHECK(b.init(m, 128, &err, o) && b.eval(t.data(), 100, false, &y, &err) && x == y);
      // Six local layers and one global: the local ones hold the window and the room to rewind.
      CHECK(a.kv_bytes_in_use() * (100 + 6 * (w - 1 + Session::kRewindRoom)) == b.kv_bytes_in_use() * 700);
      CHECK(!b.rewind(90, &err) && err.find("too far") != std::string::npos && b.n_past() == 100);
      CHECK(!b.drop(10, 90, &err) && b.rewind(Session::kRewindRoom, &err) && b.rewind(b.n_past(), &err));
      CHECK(b.eval(t.data(), 100, false, &y, &err) && x == y);
    }
  }
  CHECK(refused > 5 && restarts > 50 && went_far > 5 && smaller > 300 && evals > 1000);
}

static void test_kv_window(const std::string& dir) {
  std::string err;
  std::vector<int32_t> toks;
  Rng rng;
  for (int i = 0; i < 200; ++i) toks.push_back(static_cast<int32_t>((rng.next() + 1.0f) * 31.9f));
  struct Case { const char* arch; int64_t n_swa; };
  for (const Case& cs : {Case{"llama", 0}, Case{"qwen2", 0}, Case{"gemma3", 6}}) {
    for (int64_t n_layer : {1, 3}) {
      const std::string path = dir + "/tiny.gguf";
      CHECK(write_file(path, make_tiny_model(cs.arch, n_layer, cs.n_swa)));
      GGUFFile g;
      Model m;
      const bool loaded = g.load(path, &err) && m.load(g, &err);
      CHECK(loaded);
      if (!loaded) {
        std::printf("  %s\n", err.c_str());
        continue;
      }
      for (int mode = 0; mode < 3; ++mode) {  // reference, fast FP32 cache, fast FP16 cache
        SessionOptions o;
        o.fast = mode > 0;
        o.kv_f16 = mode == 2;
        std::vector<float> a, b;
        if (n_layer == 1) {
          // With one layer, K and V depend only on the token and its position, not on earlier text, so dropping
          // positions must give what evaluating the remaining tokens from scratch gives (up to rounding).
          Session s, f;
          CHECK(s.init(m, 64, &err, o) && f.init(m, 64, &err, o));
          CHECK(s.eval(toks.data(), 50, false, &a, &err) && s.drop(5, 21, &err) && s.n_past() == 29);
          std::vector<int32_t> rest(toks.begin(), toks.begin() + 5);
          rest.insert(rest.end(), toks.begin() + 26, toks.begin() + 50);
          CHECK(f.eval(rest.data(), 29, false, &b, &err));
          CHECK(s.eval(&toks[50], 1, false, &a, &err) && f.eval(&toks[50], 1, false, &b, &err));
          CHECK(max_diff(a, b) < (mode == 2 ? 2e-2 : 1e-4));
          // The check can fail: without the gap closed the answer is different.
          Session full;
          CHECK(full.init(m, 64, &err, o) && full.eval(toks.data(), 51, false, &b, &err));
          if (cs.n_swa == 0) CHECK(max_diff(a, b) > 1e-1);
        }
        // Same output for one batch, uneven batches and one token at a time, and for 1 and 3 threads.
        Session s1, s2, s3;
        o.n_threads = 1;
        CHECK(s1.init(m, 40, &err, o) && s1.set_window(32, 4, &err));
        CHECK(s1.eval(toks.data(), 200, true, &a, &err) && a.size() == 200u * 64u);
        CHECK(s1.n_past() <= 32 && s1.n_slides() == 12 && s1.n_past() + s1.n_dropped() == 200);
        o.n_threads = 3;
        CHECK(s2.init(m, 40, &err, o) && s2.set_window(32, 4, &err));
        b.clear();
        std::vector<float> part;
        for (int64_t i = 0, k = 1; i < 200; i += k, k = k % 45 + 7) {
          k = std::min<int64_t>(k, 200 - i);
          CHECK(s2.eval(&toks[static_cast<size_t>(i)], k, true, &part, &err));
          b.insert(b.end(), part.begin(), part.end());
        }
        CHECK(max_diff(a, b) == 0.0);
        const int64_t own = s1.own_bytes();
        s1.trim_scratch();
        if (o.fast) CHECK(s1.own_bytes() < own);
        CHECK(s1.eval(toks.data(), 9, true, &a, &err) && s2.eval(toks.data(), 9, true, &b, &err) && a == b);
        a.assign(1, 0.0f);
        CHECK(s1.init(m, 40, &err, o) && s1.set_window(32, 4, &err) && s1.eval(toks.data(), 200, true, &a, &err));
        CHECK(s3.init(m, 40, &err, o) && s3.set_window(32, 4, &err));
        for (int i = 0; i < 200; ++i) CHECK(s3.eval(&toks[static_cast<size_t>(i)], 1, false, &part, &err));
        CHECK(max_diff(std::vector<float>(a.end() - 64, a.end()), part) == 0.0);
      }
    }
  }
  // Limits, and shrinking a full cache at run time.
  GGUFFile g;
  Model m;
  CHECK(write_file(dir + "/tiny.gguf", make_tiny_model("llama", 3, 0)));
  CHECK(g.load(dir + "/tiny.gguf", &err) && m.load(g, &err));
  Session s;
  std::vector<float> l;
  CHECK(s.init(m, 100, &err));
  CHECK(!s.set_window(101, 0, &err) && !s.set_window(10, 9, &err) && !s.set_window(10, -1, &err));
  CHECK(s.eval(toks.data(), 100, false, &l, &err) && !s.eval(toks.data(), 1, false, &l, &err));  // no window: full
  CHECK(!s.drop(90, 11, &err) && !s.drop(-1, 1, &err) && s.drop(100, 0, &err) && s.n_past() == 100);
  const int64_t full = s.kv_bytes_in_use();
  CHECK(s.set_window(40, 8, &err) && s.n_past() == 24 && s.kv_bytes_in_use() == full * 24 / 100);
  CHECK(s.eval(toks.data(), 60, false, &l, &err) && s.n_past() <= 40);
  CHECK(s.set_window(0, 8, &err) && s.kv_limit() == 100);  // room again
  s.reset();
  CHECK(s.n_slides() == 0 && s.n_dropped() == 0 && s.eval(toks.data(), 100, false, &l, &err) && s.n_slides() == 0);
}

static void test_lookup(const std::string& dir) {
  int32_t d[8];
  // Longest match wins over a later shorter one; the latest wins among equals; the draft stops at the end of the text.
  CHECK(lookup_draft({1, 2, 3, 4, 5, 6, 9, 2, 3, 4, 8, 1, 2, 3, 4}, 3, 6, 3, d) == 3 && d[0] == 5 && d[1] == 6 && d[2] == 9);
  CHECK(lookup_draft({1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3}, 3, 6, 2, d) == 2 && d[0] == 8 && d[1] == 1);
  CHECK(lookup_draft({5, 5, 5, 5}, 3, 6, 7, d) == 1 && d[0] == 5);
  CHECK(lookup_draft({1, 2, 3, 4, 1, 2}, 3, 6, 7, d) == 0 && lookup_draft({}, 3, 6, 7, d) == 0 && lookup_draft({1}, 3, 6, 7, d) == 0);

  // Same tokens as plain greedy decoding, with and without a sliding window, for prompts that repeat and that do not.
  std::string err;
  int64_t drafted = 0, accepted = 0;
  CHECK(write_file(dir + "/tiny.gguf", make_tiny_model("llama", 2, 0)));
  GGUFFile g;
  Model m;
  CHECK(g.load(dir + "/tiny.gguf", &err) && m.load(g, &err));
  Rng rng;
  for (int trial = 0; trial < 12; ++trial) {
    std::vector<int32_t> prompt;
    const int period = trial % 2 ? 7 : 1000;
    for (int i = 0; i < 30; ++i)
      prompt.push_back(i < period ? static_cast<int32_t>((rng.next() + 1.0f) * 31.9f) : prompt[static_cast<size_t>(i - period)]);
    for (int64_t window : {0, 40}) {
      std::vector<int32_t> want, got;
      for (bool on : {false, true}) {
        Session s;
        SessionOptions o;
        o.kv_f16 = true;
        o.n_threads = 2;
        CHECK(s.init(m, window ? window : 200, &err, o) && (!window || s.set_window(window, 3, &err)));
        LookupGenerator gen(s);
        gen.enabled = on;
        std::vector<int32_t>& out = on ? got : want;
        CHECK(gen.begin(prompt, &err));
        while (out.size() < 100) CHECK(gen.step(&out, &err));
        out.resize(100);
        if (on) drafted += gen.n_drafted(), accepted += gen.n_accepted();
        else CHECK(gen.n_drafted() == 0 && gen.n_evals() == 100);
      }
      CHECK(want == got);
    }
  }
  CHECK(accepted > 0 && accepted < drafted);  // both outcomes were exercised
}

static void test_sampler(const std::string& dir) {
  const std::vector<float> l = {1.0f, 3.0f, -1.0f, 2.0f, 3.0f, 0.0f};
  const auto V = static_cast<int64_t>(l.size());
  Sampling s;
  CHECK(sample(l.data(), V, s, nullptr, 0, 7) == 1);  // greedy, lowest id of a tie
  s.repeat_penalty = 2.0f;
  const int32_t said[] = {4, 1, 1, 4};
  CHECK(sample(l.data(), V, s, said, 4, 7) == 3 && sample(l.data(), V, s, said, 1, 7) == 1);
  s.repeat_last = 1;
  CHECK(sample(l.data(), V, s, said, 4, 7) == 1);  // only the last one (4) counts
  const std::vector<float> neg = {-1.0f, -1.5f};
  const int32_t zero = 0;
  CHECK(sample(neg.data(), 2, s, &zero, 1, 0) == 1);  // a negative logit gets lower, not higher
  // How often each token comes: exp(l / T) over what top-k and top-p leave.
  auto shares = [&](const Sampling& o, const int32_t* recent, int64_t n_recent) {
    std::vector<double> c(l.size());
    const int N = 40000;
    for (int i = 0; i < N; ++i) c[static_cast<size_t>(sample(l.data(), V, o, recent, n_recent, static_cast<uint64_t>(i)))] += 1.0 / N;
    return c;
  };
  auto want = [&](const std::vector<double>& got, std::vector<double> w) {
    double sum = 0, worst = 0;
    for (double x : w) sum += x;
    for (size_t i = 0; i < w.size(); ++i) worst = std::max(worst, std::fabs(got[i] - w[i] / sum));
    return worst < 0.012;  // about five standard deviations
  };
  Sampling t;
  t.temperature = 0.8f;
  t.top_k = 0;
  t.top_p = 1.0f;
  t.seed = 42;
  std::vector<double> e;
  for (float x : l) e.push_back(std::exp(x / 0.8));
  CHECK(want(shares(t, nullptr, 0), e));
  t.top_k = 3;
  CHECK(want(shares(t, nullptr, 0), {0, e[1], 0, e[3], e[4], 0}));
  t.top_p = 0.8f;  // the two best have 0.87 together, one alone 0.44
  CHECK(want(shares(t, nullptr, 0), {0, e[1], 0, 0, e[4], 0}));
  t.top_p = 0.1f;
  CHECK(want(shares(t, nullptr, 0), {0, 1, 0, 0, 0, 0}));
  t.top_p = 1.0f;
  t.top_k = 2;
  t.repeat_penalty = 3.0f;  // 1 and 4 go from 3 to 1, so 3 is the best and 0 (1.0, lowest id) the second
  CHECK(want(shares(t, said, 4), {std::exp(1 / 0.8), 0, 0, e[3], 0, 0}));
  // Another seed, another sequence; the same seed, the same.
  Sampling t2 = t;
  t2.seed = 43;
  int differ = 0;
  for (uint64_t i = 0; i < 200; ++i) {
    differ += sample(l.data(), V, t, nullptr, 0, i) != sample(l.data(), V, t2, nullptr, 0, i);
    CHECK(sample(l.data(), V, t, nullptr, 0, i) == sample(l.data(), V, t, nullptr, 0, i));
  }
  CHECK(differ > 50);

  // On a model: guessing ahead changes nothing, and neither does stopping and going on.
  std::string err;
  GGUFFile g;
  Model m;
  CHECK(write_file(dir + "/sample.gguf", make_tiny_model("llama", 2, 0)) && g.load(dir + "/sample.gguf", &err) && m.load(g, &err));
  std::vector<int32_t> prompt;
  for (int i = 0; i < 60; ++i) prompt.push_back(i % 12);
  int64_t accepted = 0;
  for (uint64_t seed = 0; seed < 6; ++seed) {
    Sampling o;
    o.temperature = 0.3f;
    o.top_k = 8;
    o.repeat_penalty = seed % 2 ? 1.1f : 1.0f;
    o.seed = seed;
    std::vector<int32_t> plain, looked;
    for (bool lookup : {false, true}) {
      Session ses;
      LookupGenerator gen(ses);
      gen.enabled = lookup;
      gen.sampling = o;
      std::vector<int32_t>& out = lookup ? looked : plain;
      CHECK(ses.init(m, 400, &err) && gen.begin(prompt, &err));
      while (out.size() < 150) CHECK(gen.step(&out, &err));
      out.resize(150);
      accepted += gen.n_accepted();
    }
    CHECK(plain == looked);
    Session ses;
    LookupGenerator gen(ses);
    gen.sampling = o;
    std::vector<int32_t> text = prompt, rest;
    text.insert(text.end(), plain.begin(), plain.begin() + 70);
    CHECK(ses.init(m, 400, &err) && gen.begin(text, &err, 0, static_cast<int64_t>(prompt.size())));
    while (rest.size() < 80) CHECK(gen.step(&rest, &err));
    CHECK(std::equal(plain.begin() + 70, plain.end(), rest.begin()));
  }
  CHECK(accepted > 0);
}

static std::vector<uint8_t> read_file(const std::string& path) {
  std::vector<uint8_t> d;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    uint8_t buf[4096];
    for (size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) d.insert(d.end(), buf, buf + r);
    std::fclose(f);
  }
  return d;
}

static void test_session_file(const std::string& dir) {
  std::string err;
  const std::string path = dir + "/chat.kv";
  Rng rng;
  std::vector<int32_t> toks;
  for (int i = 0; i < 160; ++i) toks.push_back(static_cast<int32_t>((rng.next() + 1.0f) * 31.9f));
  CHECK(write_file(dir + "/tiny.gguf", make_tiny_model("llama", 2, 0)) && write_file(dir + "/tiny2.gguf", make_tiny_model("qwen2", 2, 0)));
  GGUFFile g, g2;
  Model m, m2;
  CHECK(g.load(dir + "/tiny.gguf", &err) && m.load(g, &err) && g2.load(dir + "/tiny2.gguf", &err) && m2.load(g2, &err));

  std::vector<std::vector<float>> want;  // FP16, window: logits after each token of an uninterrupted run
  for (int mode = 0; mode < 3; ++mode) {
    SessionOptions o;
    o.fast = mode > 0;
    o.kv_f16 = mode == 2;
    for (int64_t window : {0, 40}) {
      auto make = [&](std::unique_ptr<Session>& s) {
        s.reset(new Session);
        CHECK(s->init(m, 170, &err, o) && (!window || s->set_window(window, 4, &err)));
      };
      std::unique_ptr<Session> a, b;
      make(a);
      want.assign(toks.size(), {});
      for (size_t i = 0; i < toks.size(); ++i) CHECK(a->eval(&toks[i], 1, false, &want[i], &err));
      // The same text, but the "app" saves every few tokens and is killed and restarted at random points.
      std::remove(path.c_str());
      std::unique_ptr<SessionFile> f;
      size_t i = 0;
      int restarts = 0;
      std::vector<float> l;
      bool same = true;
      for (int guard = 0; i < toks.size() && guard < 1000; ++guard) {
        if (!f || rng.next() > 0.9f) {
          f.reset();
          make(b);
          f.reset(new SessionFile);
          CHECK(f->open(path, *b, &err));
          i = f->note().empty() ? 0 : static_cast<size_t>(std::stoi(f->note()));  // back to the last save
          CHECK(b->n_past() == f->restored() && static_cast<int64_t>(b->tokens().size()) == b->n_past());
          ++restarts;
        }
        CHECK(b->eval(&toks[i], 1, false, &l, &err));
        same = same && l == want[i];
        ++i;
        if (rng.next() > 0.3f) CHECK(f->save(std::to_string(i), &err));
      }
      CHECK(same && i == toks.size() && restarts > 2);
      CHECK(b->tokens() == a->tokens());
      f.reset();
    }
  }

  // Damage: cut the file anywhere, or flip a byte anywhere. The state must be one of the saves, complete with its note,
  // and go on exactly like the uninterrupted run.
  SessionOptions o;
  o.kv_f16 = true;
  std::remove(path.c_str());
  std::vector<int64_t> ends;
  {
    Session s;
    SessionFile f;
    std::vector<float> l;
    CHECK(s.init(m, 170, &err, o) && s.set_window(40, 4, &err) && f.open(path, s, &err));
    for (int n = 0; n < 60; n += 10) {
      CHECK(s.eval(&toks[static_cast<size_t>(n)], 10, false, &l, &err) && f.save(std::to_string(n + 10), &err));
      ends.push_back(f.file_bytes());
    }
  }
  const std::vector<uint8_t> good = read_file(path);
  CHECK(static_cast<int64_t>(good.size()) == ends.back() && ends.size() == 6 && ends[4] < ends[5]);
  const std::string bad = dir + "/bad.kv";
  auto check_damaged = [&](const std::vector<uint8_t>& data, int64_t good_bytes) {
    int64_t n_want = 0;
    for (size_t k = 0; k < ends.size(); ++k)
      if (ends[k] <= good_bytes) n_want = static_cast<int64_t>(k + 1) * 10;
    Session s;
    SessionFile f;
    std::vector<float> l;
    CHECK(write_file(bad, data) && s.init(m, 170, &err, o) && s.set_window(40, 4, &err) && f.open(bad, s, &err));
    const int64_t n = f.note().empty() ? 0 : std::stoi(f.note());
    CHECK(n == n_want && (n > 0) == (s.n_past() > 0));
    CHECK(s.eval(&toks[static_cast<size_t>(n)], 1, false, &l, &err) && l == want[static_cast<size_t>(n)]);
    // Saving goes on after the damage, and that save can be read.
    CHECK(f.save(std::to_string(n + 1), &err));
    f.close();
    Session s2;
    SessionFile f2;
    CHECK(s2.init(m, 170, &err, o) && s2.set_window(40, 4, &err) && f2.open(bad, s2, &err) && f2.note() == std::to_string(n + 1));
    CHECK(s2.eval(&toks[static_cast<size_t>(n + 1)], 1, false, &l, &err) && l == want[static_cast<size_t>(n + 1)]);
  };
  const auto N = static_cast<int64_t>(good.size());
  for (int64_t cut = 0; cut <= N; cut += cut < 200 ? 7 : N / 41)
    check_damaged(std::vector<uint8_t>(good.begin(), good.begin() + cut), cut);
  for (int64_t e : ends) {
    check_damaged(std::vector<uint8_t>(good.begin(), good.begin() + e), e);
    check_damaged(std::vector<uint8_t>(good.begin(), good.begin() + e - 1), e - 1);
  }
  for (int k = 0; k < 60; ++k) {
    std::vector<uint8_t> d = good;
    const auto at = static_cast<size_t>((rng.next() + 1.0f) * 0.4999f * static_cast<float>(N));
    d[at] ^= static_cast<uint8_t>(1u << (k % 8));
    check_damaged(d, static_cast<int64_t>(at));
  }

  // A file that does not fit is not used, and is replaced by the first save.
  auto refused = [&](const Model& mm, const SessionOptions& oo, int64_t n_ctx, const char* why) {
    Session s;
    SessionFile f;
    CHECK(write_file(bad, good) && s.init(mm, n_ctx, &err, oo) && f.open(bad, s, &err));
    CHECK(s.n_past() == 0 && f.note().empty() && f.why().find(why) != std::string::npos);
    std::vector<float> l;
    CHECK(s.eval(toks.data(), 5, false, &l, &err) && f.save("x", &err));
    f.close();
    CHECK(f.open(bad, s, &err) && s.n_past() == 5 && f.note() == "x");
  };
  SessionOptions o32;
  refused(m2, o, 170, "another model");
  refused(m, o32, 170, "cache format");
  refused(m, o, 20, "context");

  Session s;
  SessionFile f, f2;
  std::vector<float> l;
  CHECK(s.init(m, 170, &err, o) && !f.open(dir + "/no/such/dir/x", s, &err) && !f.save("", &err));
  std::remove(path.c_str());
  CHECK(f.open(path, s, &err) && !f2.open(path, s, &err));  // in use
  // Park: memory back, then exactly the same state.
  CHECK(s.eval(toks.data(), 30, false, &l, &err) && f.park("p", &err) && s.n_past() == 0 && s.kv_bytes_in_use() == 0);
  CHECK(!f.save("q", &err) && f.unpark(&err) && s.n_past() == 30 && f.note() == "p");
  Session t;
  std::vector<float> l2;
  CHECK(t.init(m, 170, &err, o) && t.eval(toks.data(), 30, false, &l2, &err));
  CHECK(s.eval(&toks[30], 1, false, &l, &err) && t.eval(&toks[30], 1, false, &l2, &err) && l == l2);
  f.close();
  // Generation with saves, stopped at any point and started again (also in the middle of the prompt, and parked),
  // writes the same tokens as without a file; another prompt starts over.
  std::vector<int32_t> prompt(toks.begin(), toks.begin() + 140);
  for (int64_t window : {0, 60}) {
    auto prep = [&](Session& x) { CHECK(x.init(m, 300, &err, o) && (!window || x.set_window(window, 4, &err))); };
    Session plain;
    prep(plain);
    ResumableGenerator ref(plain, nullptr);
    CHECK(ref.start(prompt, &err) && ref.n_saves() == 0);
    while (ref.written().size() < 100) CHECK(ref.step(&err));
    std::remove(path.c_str());
    size_t n = 0;
    for (int life = 0; life < 30 && n < 100; ++life) {
      Session x;
      prep(x);
      SessionFile fx;
      CHECK(fx.open(path, x, &err));
      ResumableGenerator r(x, &fx, 5);
      int asked = 0;
      const bool ok = r.start(prompt, &err, [](void* a) { return ++*static_cast<int*>(a) > 0; }, &asked);
      if (life == 0) {  // stopped before the first piece: nothing saved
        CHECK(!ok && err == "stopped");
        CHECK(r.start(prompt, &err) && r.restored_prompt() == 0);
      } else {
        CHECK(ok && r.restored_prompt() == 140 && r.written().size() + 12 > n);
      }
      for (int k = 0; k < 7 + life && r.written().size() < 100; ++k) CHECK(r.step(&err));
      n = r.written().size();
      CHECK(std::equal(ref.written().begin(), ref.written().begin() + 90, r.written().begin()) || n < 90);
      CHECK(std::equal(r.written().begin(), r.written().begin() + static_cast<int64_t>(std::min<size_t>(n, 100)), ref.written().begin()));
      if (life == 3) {
        r.save();
        CHECK(fx.in_sync());  // what the app's park() asks for before it keeps the session
        CHECK(fx.park(fx.note(), &err) && r.start(prompt, &err) && r.written().size() == n);
      }
    }
    CHECK(n >= 100);
    Session x;
    prep(x);
    SessionFile fx;
    CHECK(fx.open(path, x, &err));
    ResumableGenerator r(x, &fx);
    CHECK(r.start(std::vector<int32_t>(toks.begin() + 1, toks.begin() + 141), &err) && r.restored_prompt() == 0 && r.written().empty());
  }
  CHECK(f.open(path, s, &err) && s.eval(toks.data(), 3, false, &l, &err));
  // Nothing new: nothing written. Many rewinds and new texts: the file stays bounded.
  CHECK(f.save("p", &err));
  const int64_t w = f.written_bytes();
  CHECK(f.save("p", &err) && f.written_bytes() == w);
  int64_t biggest = 0;
  s.reset();
  CHECK(s.eval(toks.data(), 160, false, &l, &err));
  for (int k = 0; k < 600; ++k) {
    CHECK(s.rewind(100, &err) && s.eval(toks.data(), 100, false, &l, &err) && f.save("r", &err));
    biggest = std::max(biggest, f.file_bytes());
  }
  CHECK(biggest < (6 << 20) && f.written_bytes() > biggest);
}

// Answers in a JSON form. What fits is checked against lists of texts, and for random texts by reading them back.
static bool fits(GrammarState* st, const std::string& text) {
  st->reset();
  return st->advance(text) && st->complete();
}

static void test_json_schema(const std::string& dir) {
  std::string err;
  auto grammar = [&](const char* schema) {
    err.clear();
    auto g = Grammar::from_json_schema(schema, &err);
    if (!g) std::fprintf(stderr, "%s: %s\n", schema, err.c_str());
    CHECK(g != nullptr);
    return g;
  };
  struct Case {
    const char* schema;
    std::vector<std::string> yes, no;
  };
  const std::vector<Case> cases = {
      {R"({"type": "integer"})", {"0", "-7", "120"}, {"", "-", "01", "1.5", "+1", " 1", "1 ", "a"}},
      {R"({"type": "number"})", {"0.5", "-12e3", "1E-07", "3"}, {".5", "1.", "1e", "1e+", "--1"}},
      {R"({"type": ["boolean", "null"]})", {"true", "false", "null"}, {"tru", "nul", "truefalse", "\"true\""}},
      {R"({"type": "string"})", {"\"\"", "\"a b\"", "\"\\n\\\"\"", "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\""},
       {"\"", "\"a\"b", "\"\n\"", "\"\\x\"", "\"\xC3\"", "\"\xC0\x80\"", "\"\xED\xA0\x80\"", "\"\xF4\x90\x80\x80\"", "\"\x80\""}},
      {R"({"type": "string", "minLength": 2, "maxLength": 3})", {"\"ab\"", "\"\xE2\x82\xAC\\n\xC3\xA9\""}, {"\"a\"", "\"abcd\""}},
      {R"({"type": "string", "pattern": "^\\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])$"})", {"\"2026-12-24\"", "\"1999-01-31\""}, {"\"2026-13-01\"", "\"2026-1-01\"", "\"2026-12-32\"", "\"\"", "\"2026-12-24 \""}},
      {R"({"type": "string", "pattern": "^\\+?[0-9][0-9 ()-]{5,14}$"})", {"\"+44 (0)20-7946\"", "\"0431 555 210\""}, {"\"+\"", "\"12345\"", "\"0431 555 210 12345\"", "\"abc123456\""}},
      {R"({"type": "string", "pattern": "^(?:ab|c)*d?[^a-z]+(e|)$"})", {"\"1\"", "\"ababcd!E\"", "\"ccc- e\""}, {"\"abd\"", "\"d\"", "\"1ee\"", "\"dd1\""}},
      {R"({"type": "string", "pattern": "^\\w+@[\\w.-]+\\.[a-z]{2,}$"})", {"\"a_1@b-c.example.org\""}, {"\"a@b\"", "\"a@b.c\"", "\"@b.org\"", "\"a b@c.org\""}},
      {R"({"type": "string", "pattern": "^é+\"\\\\.\\.(a*)*$"})", {"\"\xC3\xA9\xC3\xA9\\\"\\\\x.aaa\"", "\"\xC3\xA9\\\"\\\\\xE2\x82\xAC.\""}, {"\"\xC3\xA9\"", "\"\\\"\\\\x.\"", "\"\xC3\xA9\\\"\\\\xx\""}},
      {R"({"type": "string", "pattern": "^$"})", {"\"\""}, {"\"a\""}},
      {R"({"enum": ["red", "re", 5, null, {"a": [1, "x"]}]})", {"\"red\"", "\"re\"", "5", "null", "{\"a\": [1, \"x\"]}"}, {"\"r\"", "red", "55"}},
      {R"({"const": "a\u00e9\ud83d\ude00\"\n"})", {"\"a\xC3\xA9\xF0\x9F\x98\x80\\\"\\n\""}, {"\"a\""}},
      {R"({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3})", {"[1]", "[1, 2]", "[1,2, 3]"}, {"[]", "[1, 2, 3, 4]", "[1,]", "[,1]", "[1 ,2]"}},
      {R"({"type": "array", "items": {"type": "integer"}, "maxItems": 0})", {"[]"}, {"[1]"}},
      {R"({"type": "array", "items": {"type": "boolean"}})", {"[]", "[true]", "[true, false, true, true, false]"}, {"[1]", "[true true]"}},
      {R"({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "null"}}, "required": ["b"]})",
       {"{\"b\": \"\"}", "{\"a\": 1, \"b\":\"x\"}", "{\"a\": 1, \"b\": \"x\", \"c\": null}", "{\"b\": \"x\", \"c\": null}"},
       {"{}", "{\"a\": 1}", "{\"b\": \"\", \"a\": 1}", "{\"b\": \"\",}", "{, \"b\": \"\"}", "{\"b\": \"\", \"d\": 1}", "{\"b\": \"\"", "{\"b\": \"\"}}"}},
      {R"({"properties": {"a": {"const": 1}, "b": {"const": 2}, "c": {"const": 3}}})",
       {"{}", "{\"a\": 1}", "{\"b\": 2}", "{\"c\": 3}", "{\"a\": 1, \"c\": 3}", "{\"b\": 2, \"c\": 3}", "{\"a\": 1, \"b\": 2, \"c\": 3}"},
       {"{\"c\": 3, \"a\": 1}", "{\"a\": 1, \"a\": 1}", "{\"a\": 1 \"b\": 2}"}},
      {R"({"type": "object", "properties": {}, "additionalProperties": false})", {"{}"}, {"{\"a\": 1}"}},
      // A name with a slash is not a way into another object.
      {R"({"properties": {"a/b": {"type": "integer"}, "a": {"properties": {"b": {"type": "string"}}, "required": ["b"]}}, "required": ["a/b", "a"]})",
       {"{\"a/b\": 1, \"a\": {\"b\": \"x\"}}"}, {"{\"a/b\": 1, \"a\": {\"b\": 1}}", "{\"a/b\": \"x\", \"a\": {\"b\": \"x\"}}"}},
      {R"({"anyOf": [{"type": "integer"}, {"properties": {"n": {"$ref": "#"}}, "required": ["n"]}]})", {"1", "{\"n\": 1}", "{\"n\": {\"n\": {\"n\": 5}}}"}, {"{\"n\": {\"n\": 5}", "{\"n\": 5}}"}},
      {R"({"$ref": "#/$defs/list", "$defs": {"list": {"type": "array", "items": {"$ref": "#/$defs/list"}}}})", {"[]", "[[], [[]]]"}, {"[1]", "[[]"}},
      {"{}", {"1", "\"a\"", "[1, \"b\", {\"c\": [null]}]", "{\"x\": {}, \"y\": true}"}, {"[1", "{\"x\"}", "{x: 1}", "nul"}},
      {R"({"type": "object"})", {"{}", "{\"any\": [1]}"}, {"1", "[]"}},
      {"true", {"0"}, {""}},
  };
  for (const Case& c : cases) {
    const auto g = grammar(c.schema);
    if (!g) continue;
    GrammarState st(g);
    for (const std::string& t : c.yes) {
      if (!fits(&st, t)) std::fprintf(stderr, "%s should take %s\n", c.schema, t.c_str());
      CHECK(fits(&st, t));
      // In any pieces, and asking changes nothing.
      for (size_t cut = 0; cut <= t.size(); ++cut) {
        st.reset();
        CHECK(st.accepts(t) && !st.accepts(t + "\x01") && st.advance(t.substr(0, cut)) && st.accepts(t.substr(cut)) && st.advance(t.substr(cut)) && st.complete());
      }
    }
    for (const std::string& t : c.no) {
      if (fits(&st, t)) std::fprintf(stderr, "%s should not take %s\n", c.schema, t.c_str());
      CHECK(!fits(&st, t));
    }
  }
  // Limits of whole numbers: every number near them.
  const std::vector<std::pair<int64_t, int64_t>> limits = {{0, 0}, {0, 9}, {1, 10}, {7, 123}, {18, 99}, {100, 100}, {199, 1001}, {2026, 2030}, {-5, 5}, {-120, -7}, {-1, 0}, {-1000, 45}, {3, 3000}};
  for (const auto& l : limits)
    for (bool exclusive : {false, true}) {
      const std::string lo = std::to_string(exclusive ? l.first - 1 : l.first), hi = std::to_string(exclusive ? l.second + 1 : l.second);
      const auto g = grammar(exclusive ? ("{\"type\": \"integer\", \"exclusiveMinimum\": " + lo + ", \"exclusiveMaximum\": " + hi + "}").c_str()
                                       : ("{\"type\": \"integer\", \"minimum\": " + lo + ", \"maximum\": " + hi + "}").c_str());
      if (!g) continue;
      GrammarState st(g);
      int wrong = 0;
      for (int64_t v = -1300; v <= 3300; ++v) wrong += fits(&st, std::to_string(v)) != (v >= l.first && v <= l.second);
      CHECK(wrong == 0);
      CHECK(!fits(&st, "-0") && !fits(&st, "007") && !fits(&st, "") && !fits(&st, "-"));
    }
  {
    GrammarState from(grammar(R"({"type": "integer", "minimum": 18})")), to(grammar(R"({"type": "integer", "maximum": -3})"));
    CHECK(fits(&from, "18") && fits(&from, "999999999999999999") && !fits(&from, "17") && !fits(&from, "-20"));
    CHECK(fits(&to, "-3") && fits(&to, "-999999999999999999") && !fits(&to, "-2") && !fits(&to, "0"));
  }

  // What it cannot do is an error, not something silently left out.
  for (const char* bad : {"", "{", "{\"type\": \"integer\"} x", "[]", "false", R"({"type": "number", "minimum": 3})", R"({"type": "integer", "minimum": 3, "maximum": 2})", R"({"type": "integer", "minimum": 0.5})",
                          R"({"type": "integer", "exclusiveMinimum": 3, "exclusiveMaximum": 4})", R"({"minimum": 3})", R"({"type": "text"})", R"({"type": "string", "pattern": "a+"})", R"({"type": "string", "pattern": "^a|b$"})", R"({"type": "string", "pattern": "^(a$"})",
                          R"({"type": "string", "pattern": "^[a$"})", R"({"type": "string", "pattern": "^a{3,2}$"})", R"({"type": "string", "pattern": "^a{x}$"})", R"({"type": "string", "pattern": "^*$"})",
                          R"({"type": "string", "pattern": "^(?=a)b$"})", R"({"type": "string", "pattern": "^\\bword$"})", R"({"type": "string", "pattern": "^[z-a]$"})", R"({"type": "string", "pattern": "^a\\$"})",
                          R"({"type": "string", "pattern": "^[\"]$"})", R"({"type": "string", "pattern": "^a+?$"})", R"({"type": "string", "pattern": "^a\u0000$"})", R"({"type": "string", "pattern": "^a$", "maxLength": 3})", R"({"pattern": "^a$"})",
                          R"({"type": "string", "pattern": "^((a{1000}){1000}){1000}$"})",
                          R"({"properties": {"a": {}}, "required": ["b"]})", R"({"$ref": "#/$defs/none"})", R"({"$ref": "other.json"})", R"({"$ref": "#"})",
                          R"({"anyOf": [{"type": "null"}, {"$ref": "#"}]})", R"({"type": "string", "minLength": 3, "maxLength": 2})", R"({"type": "string", "maxLength": -1})",
                          R"({"type": "object", "additionalProperties": true})", R"({"anyOf": [{"type": "null"}], "type": "string"})", R"({"minLength": 2})", R"({"enum": []})",
                          R"({"type": "array", "items": {"type": "array", "items": {"type": "string", "minLength": 10000}, "minItems": 10000}, "minItems": 10000, "maxItems": 01})"}) {
    err.clear();
    CHECK(Grammar::from_json_schema(bad, &err) == nullptr && !err.empty());
  }

  // Random texts: go on with any byte that is allowed. Whatever ends is JSON.
  std::mt19937 rng(5);
  int ended = 0;
  for (const Case& c : cases) {
    const auto g = grammar(c.schema);
    if (!g) continue;
    GrammarState st(g);
    for (int rep = 0; rep < 30; ++rep) {
      st.reset();
      std::string t;
      while (t.size() < 300 && st.can_go_on() && !(st.complete() && rng() % 4 == 0)) {
        std::vector<char> can;
        for (int b = 0; b < 256; ++b)
          if (st.accepts(std::string(1, static_cast<char>(b)))) can.push_back(static_cast<char>(b));
        CHECK(!can.empty());
        // Mostly the end of a string or list, or the texts would hardly ever end.
        char b = can[rng() % can.size()];
        for (char e : {'"', ']', '}'})
          if (rng() % 3 == 0 && std::find(can.begin(), can.end(), e) != can.end()) b = e;
        t.push_back(b);
        CHECK(st.advance(std::string(1, b)));
      }
      if (!st.complete()) continue;
      ++ended;
      CHECK(Grammar::from_json_schema("{\"const\": " + t + "}", &err) != nullptr);
    }
  }
  CHECK(ended > 300);

  // On a model: with and without guessing ahead, stopped and gone on at any token, always the same text, and it fits.
  GGUFFile gg;
  Model m;
  CHECK(write_file(dir + "/json.gguf", make_tiny_model("llama", 2, 0)) && gg.load(dir + "/json.gguf", &err) && m.load(gg, &err));
  const auto g = grammar(R"({"properties": {"ab": {"type": "integer"}, "c": {"type": "array", "items": {"enum": ["a", "ab", "b"]}, "maxItems": 4}, "d": {"type": "boolean"}}, "required": ["ab", "d"]})");
  const std::vector<std::string> words = {"{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "c", "d", "ab", "\"ab\"", "\"a\"", "\": ", ", \"", "\", \"", "1", "2", "0", "12", "-", "t", "r", "u", "e", "true", "f", "l", "s", "false", "\"}", "x", "\n"};
  auto text = [&](int32_t id) { return id < static_cast<int32_t>(words.size()) ? words[static_cast<size_t>(id)] : std::string(); };
  auto is_end = [](int32_t id) { return id == 63; };
  std::vector<int32_t> prompt;
  for (int i = 0; i < 40; ++i) prompt.push_back(i % 10);
  int finished = 0;
  for (uint64_t seed = 0; seed < 24; ++seed) {
    Sampling o;
    o.temperature = seed % 4 == 0 ? 0.0f : 1.5f;
    o.top_k = seed % 3 == 0 ? 0 : 6;
    o.repeat_penalty = seed % 2 ? 1.2f : 1.0f;
    o.seed = seed;
    JsonConstraint only(g, text, is_end);
    std::vector<int32_t> first;
    for (int way = 0; way < 4; ++way) {  // plain, guessing, stopped and gone on, killed and restored
      Session ses;
      CHECK(ses.init(m, 400, &err));
      const std::string path = dir + "/json.kv";
      std::remove(path.c_str());
      SessionFile file;
      if (way == 3) CHECK(file.open(path, ses, &err));
      auto run = std::make_unique<ResumableGenerator>(ses, &file, 4);
      auto set = [&](ResumableGenerator* r) {
        r->generator().enabled = way > 0;
        r->generator().sampling = o;
        r->generator().only = &only;
      };
      set(run.get());
      CHECK(run->start(prompt, &err));
      std::vector<int32_t> out;
      Session again;
      SessionFile file2;
      for (int steps = 0;; ++steps) {
        out = run->written();
        const auto end = std::find_if(out.begin(), out.end(), is_end);
        if (end != out.end()) {
          out.erase(end, out.end());
          break;
        }
        if (out.size() >= 90) {
          out.resize(90);
          break;
        }
        if (way == 2 && steps % 5 == 4) {
          LookupGenerator& gen = run->generator();
          std::vector<int32_t> all = prompt;
          all.insert(all.end(), out.begin(), out.end());
          CHECK(gen.begin(all, &err, static_cast<int64_t>(all.size()), static_cast<int64_t>(prompt.size())));
        }
        if (way == 3 && steps == 6) {  // as after a kill: another session from the file's last save
          CHECK(again.init(m, 400, &err));
          file.close();
          CHECK(file2.open(path, again, &err));
          run = std::make_unique<ResumableGenerator>(again, &file2, 4);
          set(run.get());
          CHECK(run->start(prompt, &err) && run->restored_written() > 0);
          continue;
        }
        CHECK(run->step(&err));
      }
      if (way == 0) {
        first = out;
        std::string t;
        for (int32_t id : out) t += text(id);
        GrammarState st(g);
        CHECK(st.advance(t));
        if (out.size() < 90) {
          CHECK(st.complete());
          ++finished;
        }
      }
      CHECK(out == first);
    }
  }
  CHECK(finished > 5);
}

// Chat memory. A toy tokenizer for the 64-token model: letters are tokens, 60 / 61 / 62 are the turn markers < = >, and
// tokens 30..55 are pairs "a?" that encode() never produces, as a real model may write a text in other tokens than its
// tokenizer would.
static ChatCodec toy_codec() {
  ChatCodec c;
  c.bos = {59};
  c.encode = [](const std::string& s) {
    std::vector<int32_t> v;
    for (char ch : s) v.push_back(ch >= 'a' ? ch - 'a' : ch == ' ' ? 26 : ch >= '<' ? 60 + ch - '<' : ch >= '7' ? 56 + ch - '7' : 27 + ch - '0');
    return v;
  };
  c.decode = [](int32_t id) {
    if (id < 26) return std::string(1, static_cast<char>('a' + id));
    if (id == 26) return std::string(" ");
    if (id < 30) return std::string(1, static_cast<char>('0' + id - 27));
    if (id < 56) return std::string("a") + static_cast<char>('a' + id - 30);
    return std::string(1, static_cast<char>(id < 60 ? '7' + id - 56 : '<' + id - 60));
  };
  return c;
}

static void test_chat(const std::string& dir) {
  std::string err;
  const ChatCodec c = toy_codec();
  const ChatFormat fmt = {"<", "=", ">"};
  auto cat = [](std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
  };
  // The prompt alone.
  {
    std::vector<ChatTurn> t = {{"hi", "abc"}, {"yo", "de"}, {"so", "ignored"}};
    ChatPrompt p = make_chat_prompt(c, fmt, t, {}, 100);
    CHECK(p.ids == cat({{59}, c.encode("<hi=abc><yo=de><so=")}) && p.first == 0 && p.cut_count == 0);
    // Held, with "ab" written as one token: taken over like that, also when the end marker was never written.
    const std::vector<int32_t> odd = cat({{59}, c.encode("<hi="), {31, 2}});
    p = make_chat_prompt(c, fmt, t, odd, 100);
    CHECK(p.ids == cat({odd, c.encode("><yo=de><so=")}) && p.cut_count == 0);
    // Too long: whole turns go, oldest first; the question stays whatever its length.
    p = make_chat_prompt(c, fmt, t, {}, 12);
    CHECK(p.ids == cat({{59}, c.encode("<yo=de><so=")}) && p.first == 1 && p.cut_count == 0);
    CHECK(make_chat_prompt(c, fmt, t, {}, 19).first == 1 && make_chat_prompt(c, fmt, t, {}, 20).first == 0);
    CHECK(make_chat_prompt(c, fmt, t, {}, 2).ids == cat({{59}, c.encode("<so=")}));
    const std::vector<int32_t> held = cat({odd, c.encode("><yo=de>")});
    p = make_chat_prompt(c, fmt, t, held, 12);
    CHECK(p.first == 1 && p.cut_begin == 2 && p.cut_count == 7 && p.ids == cat({{59}, c.encode("<yo=de><so=")}));
    // What is left out does not come back while the rest is held, but does when nothing is.
    p = make_chat_prompt(c, fmt, t, cat({{59}, c.encode("<yo=de>")}), 100);
    CHECK(p.first == 1 && p.cut_count == 0);
    CHECK(make_chat_prompt(c, fmt, t, cat({{59}, c.encode("<yo=dx>")}), 100).first == 0);
    // Without a BOS the first token held must survive a cut (a model writes nonsense without it), and the text be the same.
    ChatCodec nobos = c;
    nobos.bos.clear();
    const std::vector<int32_t> bare(held.begin() + 1, held.end());
    p = make_chat_prompt(nobos, fmt, t, bare, 11);
    CHECK(p.first == 1 && p.cut_begin == 1 && p.cut_count == 7 && p.ids == c.encode("<yo=de><so="));
    std::vector<int32_t> left = bare;
    left.erase(left.begin() + p.cut_begin, left.begin() + p.cut_begin + p.cut_count);
    CHECK(std::equal(left.begin(), left.end(), p.ids.begin()));
    // The caller has forgotten the oldest turn, the session has not.
    p = make_chat_prompt(c, fmt, {t[1], t[2]}, held, 100);
    CHECK(p.first == 0 && p.cut_begin == 2 && p.cut_count == 7 && p.ids == cat({{59}, c.encode("<yo=de><so=")}));
  }

  // Whole chats on tiny models: each question answered from the cache of the turns before must give the tokens that reading
  // the whole prompt from the start gives (as long as nothing is left out); with kills at any point, the same as without,
  // also when old turns are left out.
  CHECK(write_file(dir + "/chat_l.gguf", make_tiny_model("llama", 2, 0)) && write_file(dir + "/chat_g.gguf", make_tiny_model("gemma3", 3, 24)));
  const std::string path = dir + "/turns.kv";
  Rng rng;
  int kills = 0, cuts = 0, reused = 0;
  for (const char* name : {"/chat_l.gguf", "/chat_g.gguf"}) {
    GGUFFile g;
    Model m;
    CHECK(g.load(dir + name, &err) && m.load(g, &err));
    SessionOptions o;
    o.kv_f16 = true;
    std::vector<std::string> questions;
    for (int i = 0; i < 14; ++i) {
      std::string q;
      const int len = i == 6 ? 200 : 3 + static_cast<int>((rng.next() + 1.0f) * 12);
      for (int k = 0; k < len; ++k) q.push_back(static_cast<char>('a' + static_cast<int>((rng.next() + 1.0f) * 12.9f)));
      questions.push_back(q);
    }
    for (int64_t ctx : {1000, 330}) {
      // Every other question is answered by sampling, with its own seed.
      auto pick = [](size_t t) {
        Sampling o;
        o.temperature = t % 2 ? 0.7f : 0.0f;
        o.repeat_penalty = t % 4 == 1 ? 1.1f : 1.0f;
        o.seed = t;
        return o;
      };
      // Returns the tokens written for every question. life: evals until the next kill (0: never).
      auto chat = [&](bool kill, bool check_fresh) {
        std::vector<std::vector<int32_t>> all;
        std::vector<ChatTurn> turns;
        std::remove(path.c_str());
        std::unique_ptr<Session> s;
        std::unique_ptr<SessionFile> f;
        auto begin = [&] {
          f.reset();
          s.reset(new Session);
          f.reset(new SessionFile);
          CHECK(s->init(m, ctx, &err, o) && f->open(path, *s, &err));
        };
        begin();
        for (size_t t = 0; t < questions.size(); ++t) {
          turns.push_back({questions[t], ""});
          const size_t want = 20 + 3 * t;
          std::vector<int32_t> out;
          for (bool done = false; !done;) {
            int life = kill && rng.next() > -0.4f ? static_cast<int>((rng.next() + 1.0f) * 14) : 1 << 30;
            ResumableGenerator r(*s, f.get(), 4);
            r.generator().sampling = pick(t);
            const ChatPrompt p = make_chat_prompt(c, fmt, turns, r.held(), ctx - 80);
            CHECK(static_cast<int64_t>(p.ids.size()) <= ctx - 80);
            r.set_cut(p.cut_begin, p.cut_count);
            bool ok = r.start(p.ids, &err, [](void* a) { return --*static_cast<int*>(a) < 0; }, &life);
            CHECK(ok || err == "stopped");
            if (ok) {
              if (!kill && t > 0) CHECK(r.reused() > 0 || p.first == static_cast<int64_t>(t));
              reused += r.reused() > 0;
              cuts += p.cut_count > 0;
              while (r.written().size() < want && --life >= 0) CHECK(r.step(&err));
              done = r.written().size() >= want;
            }
            if (!done) {
              ++kills;
              begin();
              continue;
            }
            out = r.written();
            r.save();
            CHECK(s->n_past() == static_cast<int64_t>(p.ids.size() + out.size()));
            if (check_fresh && p.first == 0) {
              Session x;
              CHECK(x.init(m, ctx, &err, o));
              ResumableGenerator ref(x, nullptr);
              ref.generator().sampling = pick(t);
              CHECK(ref.start(p.ids, &err));
              while (ref.written().size() < want) CHECK(ref.step(&err));
              CHECK(std::equal(out.begin(), out.begin() + static_cast<int64_t>(want), ref.written().begin()));
            }
          }
          out.resize(want);
          for (int32_t id : out) turns.back().answer += c.decode(id);
          all.push_back(out);
          if (t == 4) CHECK(f->park(f->note(), &err));  // to the background and back
          if (t == 8) {                                 // a speed test in between
            std::vector<float> l;
            s->reset();
            CHECK(s->eval(out.data(), 9, false, &l, &err));
          }
        }
        return all;
      };
      const auto calm = chat(false, true);
      for (int k = 0; k < 6; ++k) CHECK(chat(true, false) == calm);
    }
  }
  CHECK(kills > 100 && cuts > 10 && reused > 100);

  // A new answer to the same prompt; a fresh start; forgetting.
  GGUFFile g;
  Model m;
  Session s;
  SessionFile f;
  std::remove(path.c_str());
  CHECK(g.load(dir + "/chat_l.gguf", &err) && m.load(g, &err) && s.init(m, 400, &err) && f.open(path, s, &err));
  const std::vector<int32_t> prompt = c.encode("the same question again and again");
  auto ask = [&](bool fresh, bool take, int64_t want_reused, int64_t want_restored) {
    ResumableGenerator r(s, &f);
    r.set_reuse(fresh, take);
    CHECK(r.start(prompt, &err) && r.reused() == want_reused && r.restored_prompt() == want_restored);
    while (r.written().size() < 30) CHECK(r.step(&err));
    r.save();
    std::vector<int32_t> w = r.written();
    w.resize(30);
    return w;
  };
  const auto n = static_cast<int64_t>(prompt.size());
  const auto w = ask(false, true, 0, 0);
  CHECK(ask(false, true, 0, n) == w && ask(false, false, n - 1, 0) == w && ask(true, true, 0, 0) == w);
  CHECK(f.park(f.note(), &err) && ask(true, true, 0, 0) == w);
  f.forget();
  CHECK(s.n_past() == 0 && f.note().empty() && read_file(path).empty() && ask(false, true, 0, 0) == w && !read_file(path).empty());
}

static MemoryStatus fake_memory(int64_t avail_mb, int64_t total_mb = 12000, int64_t swap_free_mb = 4000) {
  MemoryStatus m;
  m.valid = true;
  m.mem_available_kb = avail_mb << 10;
  m.mem_total_kb = total_mb << 10;
  m.swap_total_kb = 8000 << 10;
  m.swap_free_kb = swap_free_mb << 10;
  return m;
}

static void test_memory_governor() {
  using L = MemoryLevel;
  MemoryRule r;
  r.threshold_kb = 144 << 10;
  MemoryGovernor g;
  g.start(r, 2048);
  CHECK(!g.update(0, fake_memory(6000)) && g.level() == L::Normal && g.limit() == 2048);
  CHECK(g.tight_kb() == 1000 << 10 && g.critical_kb() == 500 << 10);
  CHECK(!g.update(1, fake_memory(1001)));
  CHECK(g.update(2, fake_memory(999)) && g.level() == L::Tight && g.limit() == 2048);
  CHECK(!g.update(3, fake_memory(1200)) && g.level() == L::Tight);   // not clearly above the line yet
  CHECK(g.update(4, fake_memory(1251)) && g.level() == L::Normal);
  // Critical: a halving at once, the next only after step_s, never under min_limit.
  CHECK(g.update(10, fake_memory(400)) && g.level() == L::Critical && g.limit() == 1024);
  CHECK(!g.update(11, fake_memory(400)) && !g.update(12.9, fake_memory(400)));
  CHECK(g.update(13, fake_memory(400)) && g.limit() == 512);
  CHECK(!g.update(20, fake_memory(100)) && g.limit() == 512);
  CHECK(!g.update(21, fake_memory(600)) && g.level() == L::Critical);
  CHECK(g.update(22, fake_memory(700)) && g.level() == L::Tight && g.limit() == 512);
  // The full limit comes back after calm_s of Normal, and an interruption starts the wait again.
  CHECK(g.update(30, fake_memory(5000)) && g.level() == L::Normal && g.limit() == 512);
  CHECK(g.update(50, fake_memory(900)) && g.update(51, fake_memory(5000)) && !g.update(80, fake_memory(5000)));
  CHECK(g.update(81, fake_memory(5000)) && g.limit() == 2048);
  // Swap nearly used up: Tight, never more by itself.
  CHECK(g.update(90, fake_memory(5000, 12000, 700)) && g.level() == L::Tight && g.limit() == 2048);
  CHECK(!g.update(91, fake_memory(5000, 12000, 900)) && g.update(92, fake_memory(5000, 12000, 1100)) && g.level() == L::Normal);
  MemoryStatus none = fake_memory(5000);
  none.swap_total_kb = none.swap_free_kb = 0;
  CHECK(!g.update(93, none));  // no swap at all is not "swap is low"
  // Not readable: no change, whatever the state.
  CHECK(g.update(100, fake_memory(400)) && !g.update(200, MemoryStatus()) && g.level() == L::Critical);
  // A 2 GB phone: Android's threshold sets the lines. A small context is never shrunk.
  MemoryGovernor h;
  h.start(r, 400);
  CHECK(h.update(0, fake_memory(280, 2000)) && h.level() == L::Critical && h.limit() == 400);
  CHECK(h.tight_kb() == 576 << 10 && h.critical_kb() == 288 << 10);
}

static void write_meminfo(const std::string& path, int64_t avail_mb) {
  const std::string s = "MemTotal:       12288000 kB\nMemFree:          100000 kB\nMemAvailable:   " + std::to_string(avail_mb << 10) +
                        " kB\nSwapTotal:       8000000 kB\nSwapFree:        4000000 kB\n";
  write_file(path, std::vector<uint8_t>(s.begin(), s.end()));
}

static void test_memory_rule(const std::string& dir) {
  std::string err;
  const std::string info = dir + "/meminfo", path = dir + "/rule.kv";
  GGUFFile g;
  Model m;
  CHECK(write_file(dir + "/tiny.gguf", make_tiny_model("llama", 2, 0)) && g.load(dir + "/tiny.gguf", &err) && m.load(g, &err));
  Rng rng;
  std::vector<int32_t> prompt;
  for (int i = 0; i < 300; ++i) prompt.push_back(static_cast<int32_t>((rng.next() + 1.0f) * 31.9f));
  auto run = [&](int64_t avail_mb, std::vector<int32_t>* out, Session& s, std::vector<std::string>* events) {
    write_meminfo(info, avail_mb);
    std::remove(path.c_str());
    SessionOptions o;
    o.kv_f16 = true;
    SessionFile f;
    CHECK(s.init(m, 512, &err, o) && f.open(path, s, &err));
    ResumableGenerator r(s, &f);
    if (avail_mb > 0) {
      MemoryRule rule;
      rule.min_limit = 128;
      r.watch_memory(rule, 8, info);
    }
    CHECK(r.start(prompt, &err));
    while (r.written().size() < 60) CHECK(r.step(&err));
    *out = r.written();
    out->resize(60);
    *events = r.memory_events();
    r.save();
    // What was saved while memory was short can be restored.
    Session s2;
    SessionFile f2;
    f.close();
    CHECK(s2.init(m, 512, &err, o) && f2.open(path, s2, &err) && s2.tokens() == s.tokens() && s2.n_past() > 0);
  };
  std::vector<int32_t> plain, normal, tight, critical;
  std::vector<std::string> ev;
  Session s0, s1, s2, s3;
  run(0, &plain, s0, &ev);
  run(6000, &normal, s1, &ev);
  CHECK(normal == plain && ev.empty() && s1.kv_limit() == 512);
  run(900, &tight, s2, &ev);
  CHECK(tight == plain && ev.size() == 1 && s2.n_slides() == 0);
  run(300, &critical, s3, &ev);  // one halving at the first check; the next would come after 3 s
  CHECK(ev.size() == 1 && s3.kv_limit() == 256 && s3.n_past() <= 256 && s3.n_slides() > 0);
  CHECK(std::equal(prompt.begin(), prompt.begin() + 8, s3.tokens().begin()));  // the start is kept
}

static void test_release_pages(const std::string& dir) {
  const std::string path = dir + "/pages.bin";
  std::vector<uint8_t> d(32u << 20);
  for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<uint8_t>(i * 2654435761u >> 24);
  std::string err;
  CHECK(write_file(path, d));
  auto f = MappedFile::open(path, &err);
  CHECK(f != nullptr);
  if (!f) return;
  CHECK(std::memcmp(f->data(), d.data(), d.size()) == 0);
  const int64_t before = read_memory_status().rss_file_kb;
  f->release_pages();
  const int64_t after = read_memory_status().rss_file_kb;
#if defined(__linux__)
  CHECK(before - after > 28 * 1024);
#endif
  CHECK(std::memcmp(f->data(), d.data(), d.size()) == 0);  // still there
  f.reset();
  std::remove(path.c_str());
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep every line if a test crashes
  // tikau_tests [directory for files] [test names ...]: all tests, or only these (parts can run side by side, each with its
  // own directory).
  const std::string dir = argc > 1 ? argv[1] : ".";
  struct {
    const char* name;
    std::function<void()> fn;
  } tests[] = {
      {"type_traits", test_type_traits},
      {"arena", test_arena},
      {"fp16", test_fp16},
      {"quant_roundtrip", test_quant_roundtrip},
      {"kquants", test_kquants},
      {"matmul", test_matmul},
      {"rmsnorm", test_rmsnorm},
      {"rope", test_rope},
      {"activations", test_activations},
      {"pretokenize", test_pretokenize},
      {"threadpool", test_threadpool},
      {"threadpool_active", test_threadpool_active},
      {"threadpool_switch_race", test_threadpool_switch_race},
      {"cpu_plan", test_cpu_plan},
      {"decode_tuner", test_decode_tuner},
      {"memory_governor", test_memory_governor},
      {"clock_from_diff", test_clock_from_diff},
      {"memory_monitor", test_memory_monitor},
      {"zero_buffer", test_zero_buffer},
      {"fast_kernels", test_fast_kernels},
      {"packed_kernels", test_packed_kernels},
      {"gguf", [&] { test_gguf(dir); }},
      {"kv_window", [&] { test_kv_window(dir); }},
      {"lookup", [&] { test_lookup(dir); }},
      {"sampler", [&] { test_sampler(dir); }},
      {"json_schema", [&] { test_json_schema(dir); }},
      {"session_file", [&] { test_session_file(dir); test_old_local(dir); }},
      {"chat", [&] { test_chat(dir); }},
      {"memory_rule", [&] { test_memory_rule(dir); test_release_pages(dir); }},
  };
  std::printf("kernels: %s\n", fast::isa_name(fast::detect_isa()));
  int n_run = 0;
  for (auto& t : tests) {
    bool wanted = argc <= 2;
    for (int i = 2; i < argc; ++i) wanted = wanted || std::string(argv[i]) == t.name;
    if (!wanted) continue;
    const int before = g_failures;
    t.fn();
    ++n_run;
    std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", t.name);
  }
  if (n_run < std::max(1, argc - 2)) {
    std::printf("no such test\n");
    return 2;
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
