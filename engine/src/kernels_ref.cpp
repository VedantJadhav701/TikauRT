// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Parts follow the work of others: see THIRD_PARTY_NOTICES.md
#include "tikau/kernels_ref.h"

#include "tikau/pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tikau {
namespace ref {

namespace {

inline float fp32_from_bits(uint32_t w) {
  float f;
  std::memcpy(&f, &w, sizeof f);
  return f;
}
inline uint32_t fp32_to_bits(float f) {
  uint32_t w;
  std::memcpy(&w, &f, sizeof w);
  return w;
}

constexpr int64_t QK = 32;

struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[QK];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");

struct BlockQ4_0 {
  uint16_t d;
  uint8_t qs[QK / 2];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block layout");

}  // namespace

// Bit-exact conversions after the FP16 library by Marat Dukhan (also used by ggml).
float fp16_to_fp32(uint16_t h) {
  const uint32_t w = static_cast<uint32_t>(h) << 16;
  const uint32_t sign = w & 0x80000000u;
  const uint32_t two_w = w + w;

  const uint32_t exp_offset = 0xE0u << 23;
  const float exp_scale = 0x1.0p-112f;
  const float normalized = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

  const uint32_t magic_mask = 126u << 23;
  const float magic_bias = 0.5f;
  const float denormalized = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

  const uint32_t denormalized_cutoff = 1u << 27;
  const uint32_t result =
      sign | (two_w < denormalized_cutoff ? fp32_to_bits(denormalized) : fp32_to_bits(normalized));
  return fp32_from_bits(result);
}

uint16_t fp32_to_fp16(float f) {
  const float scale_to_inf = 0x1.0p+112f;
  const float scale_to_zero = 0x1.0p-110f;
  float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

  const uint32_t w = fp32_to_bits(f);
  const uint32_t shl1_w = w + w;
  const uint32_t sign = w & 0x80000000u;
  uint32_t bias = shl1_w & 0xFF000000u;
  if (bias < 0x71000000u) bias = 0x71000000u;

  base = fp32_from_bits((bias >> 1) + 0x07800000u) + base;
  const uint32_t bits = fp32_to_bits(base);
  const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
  const uint32_t mantissa_bits = bits & 0x00000FFFu;
  const uint32_t nonsign = exp_bits + mantissa_bits;
  return static_cast<uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

void quantize_row_q8_0(const float* x, void* dst, int64_t n) {
  auto* y = static_cast<BlockQ8_0*>(dst);
  for (int64_t b = 0; b < n / QK; ++b) {
    float amax = 0.0f;
    for (int64_t j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(x[b * QK + j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[b].d = fp32_to_fp16(d);
    for (int64_t j = 0; j < QK; ++j)
      y[b].qs[j] = static_cast<int8_t>(std::lround(x[b * QK + j] * id));
  }
}

void quantize_row_q4_0(const float* x, void* dst, int64_t n) {
  auto* y = static_cast<BlockQ4_0*>(dst);
  for (int64_t b = 0; b < n / QK; ++b) {
    // Signed value with the largest magnitude maps to -8 (as in ggml).
    float amax = 0.0f, maxv = 0.0f;
    for (int64_t j = 0; j < QK; ++j) {
      const float v = x[b * QK + j];
      if (std::fabs(v) > amax) {
        amax = std::fabs(v);
        maxv = v;
      }
    }
    const float d = maxv / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[b].d = fp32_to_fp16(d);
    for (int64_t j = 0; j < QK / 2; ++j) {
      const float x0 = x[b * QK + j] * id;
      const float x1 = x[b * QK + QK / 2 + j] * id;
      const uint8_t q0 = static_cast<uint8_t>(std::min(15, static_cast<int>(x0 + 8.5f)));
      const uint8_t q1 = static_cast<uint8_t>(std::min(15, static_cast<int>(x1 + 8.5f)));
      y[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

namespace {
constexpr int64_t QK_K = 256;
uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
// Unpack the j-th 6-bit scale and min of a Q4_K/Q5_K super-block (ggml get_scale_min_k4).
void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}
}  // namespace

bool dequantize_row(DType type, const void* src, float* dst, int64_t n) {
  switch (type) {
    case DType::F32:
      std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
      return true;
    case DType::F16: {
      const auto* s = static_cast<const uint16_t*>(src);
      for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(s[i]);
      return true;
    }
    case DType::Q8_0: {
      const auto* s = static_cast<const BlockQ8_0*>(src);
      for (int64_t b = 0; b < n / QK; ++b) {
        const float d = fp16_to_fp32(s[b].d);
        for (int64_t j = 0; j < QK; ++j) dst[b * QK + j] = s[b].qs[j] * d;
      }
      return true;
    }
    case DType::Q4_0: {
      const auto* s = static_cast<const BlockQ4_0*>(src);
      for (int64_t b = 0; b < n / QK; ++b) {
        const float d = fp16_to_fp32(s[b].d);
        for (int64_t j = 0; j < QK / 2; ++j) {
          dst[b * QK + j] = (static_cast<int>(s[b].qs[j] & 0x0F) - 8) * d;
          dst[b * QK + QK / 2 + j] = (static_cast<int>(s[b].qs[j] >> 4) - 8) * d;
        }
      }
      return true;
    }
    case DType::Q4_1: {  // 20-byte block: d (fp16), m (fp16), 16 bytes of nibbles; x = q*d + m
      const auto* p = static_cast<const uint8_t*>(src);
      for (int64_t b = 0; b < n / QK; ++b, p += 20) {
        const float d = fp16_to_fp32(load_u16(p)), m = fp16_to_fp32(load_u16(p + 2));
        for (int64_t j = 0; j < QK / 2; ++j) {
          dst[b * QK + j] = (p[4 + j] & 0x0F) * d + m;
          dst[b * QK + QK / 2 + j] = (p[4 + j] >> 4) * d + m;
        }
      }
      return true;
    }
    case DType::Q5_0:
    case DType::Q5_1: {
      // Q5_0: 22-byte block: d (fp16), qh (32 high bits), 16 bytes of nibbles; x = (q - 16) * d.
      // Q5_1: 24-byte block: d, m (fp16), qh, 16 bytes of nibbles;             x = q * d + m.
      // Element j takes high bit j, element j + 16 takes high bit j + 16.
      const bool q51 = type == DType::Q5_1;
      const size_t bs = q51 ? 24 : 22;
      const auto* p = static_cast<const uint8_t*>(src);
      for (int64_t b = 0; b < n / QK; ++b, p += bs) {
        const float d = fp16_to_fp32(load_u16(p));
        const float m = q51 ? fp16_to_fp32(load_u16(p + 2)) : 0.0f;
        const uint8_t* h = p + (q51 ? 4 : 2);
        const uint32_t qh = static_cast<uint32_t>(h[0]) | static_cast<uint32_t>(h[1]) << 8 |
                            static_cast<uint32_t>(h[2]) << 16 | static_cast<uint32_t>(h[3]) << 24;
        const uint8_t* qs = h + 4;
        const int off = q51 ? 0 : 16;
        for (int64_t j = 0; j < QK / 2; ++j) {
          const int x0 = static_cast<int>((qs[j] & 0x0F) | (((qh >> j) & 1u) << 4)) - off;
          const int x1 = static_cast<int>((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - off;
          dst[b * QK + j] = x0 * d + m;
          dst[b * QK + QK / 2 + j] = x1 * d + m;
        }
      }
      return true;
    }
    case DType::Q4_K:
    case DType::Q5_K: {
      // 256-element super-blocks: d, dmin (fp16), 12 bytes of packed 6-bit scales/mins,
      // [Q5_K: 32 bytes of high bits], 128 bytes of low nibbles.
      const bool q5 = type == DType::Q5_K;
      const size_t bs = q5 ? 176 : 144;
      const auto* p = static_cast<const uint8_t*>(src);
      for (int64_t b = 0; b < n / QK_K; ++b, p += bs) {
        const float d = fp16_to_fp32(load_u16(p)), dmin = fp16_to_fp32(load_u16(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qh = q5 ? p + 16 : nullptr;
        const uint8_t* ql = p + (q5 ? 48 : 16);
        float* y = dst + b * QK_K;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2) {
          uint8_t s1, m1, s2, m2;
          scale_min_k4(is, sc, &s1, &m1);
          scale_min_k4(is + 1, sc, &s2, &m2);
          const float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
          for (int l = 0; l < 32; ++l) {
            const int hi1 = (q5 && (qh[l] & u1)) ? 16 : 0;
            const int hi2 = (q5 && (qh[l] & u2)) ? 16 : 0;
            y[j + l] = d1 * ((ql[l] & 0x0F) + hi1) - mm1;
            y[j + 32 + l] = d2 * ((ql[l] >> 4) + hi2) - mm2;
          }
          ql += 32;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      return true;
    }
    case DType::Q6_K: {
      // 210-byte super-block: ql[128] low nibbles, qh[64] high 2 bits, scales[16] (int8), d (fp16).
      const auto* p = static_cast<const uint8_t*>(src);
      for (int64_t b = 0; b < n / QK_K; ++b, p += 210) {
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = fp16_to_fp32(load_u16(p + 208));
        float* y = dst + b * QK_K;
        for (int n128 = 0; n128 < QK_K; n128 += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
          }
          y += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return true;
    }
    default:
      return false;
  }
}

void matmul_f32(const float* W, const float* X, float* Y, int64_t n_in, int64_t n_out, int64_t n_tok) {
  for (int64_t t = 0; t < n_tok; ++t) {
    const float* x = X + t * n_in;
    for (int64_t o = 0; o < n_out; ++o) {
      const float* w = W + o * n_in;
      double acc = 0.0;  // double accumulator: this is the reference, not the fast path
      for (int64_t i = 0; i < n_in; ++i) acc += static_cast<double>(w[i]) * x[i];
      Y[t * n_out + o] = static_cast<float>(acc);
    }
  }
}

bool matmul(const Tensor& W, const float* X, float* Y, int64_t n_tok, float* scratch) {
  const int64_t n_in = W.ne[0];
  const int64_t n_out = W.ne[1];
  const size_t rb = W.row_bytes();
  if (rb == 0) return false;
  for (int64_t o = 0; o < n_out; ++o) {
    if (!dequantize_tensor_row(W, o, scratch)) return false;
    for (int64_t t = 0; t < n_tok; ++t) {
      const float* x = X + t * n_in;
      double acc = 0.0;
      for (int64_t i = 0; i < n_in; ++i) acc += static_cast<double>(scratch[i]) * x[i];
      Y[t * n_out + o] = static_cast<float>(acc);
    }
  }
  return true;
}

void rmsnorm(const float* x, const float* w, float* y, int64_t n, float eps) {
  double ss = 0.0;
  for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float scale = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

double rope_freq(int64_t i, int64_t n_rot, float theta_base, const float* freq_factors) {
  double f = std::pow(static_cast<double>(theta_base), -2.0 * i / static_cast<double>(n_rot));
  if (freq_factors) f /= static_cast<double>(freq_factors[i]);
  return f;
}

// tanh(y) = 1 - 2 / (exp(2y) + 1) with float exp: the same libm call the SiLU uses, which gives identical results
// on the phone (bionic) and the desktop (glibc); a double tanh could differ in the last bit between the two.
void geglu(const float* gate, const float* up, float* out, int64_t n) {
  const float k = 0.7978845608028654f;  // sqrt(2 / pi)
  for (int64_t i = 0; i < n; ++i) {
    const float x = gate[i];
    const float y = k * (x + 0.044715f * x * x * x);
    const float t = 1.0f - 2.0f / (std::exp(2.0f * y) + 1.0f);
    out[i] = 0.5f * x * (1.0f + t) * up[i];
  }
}

void rope(float* x, int64_t n_heads, int64_t head_dim, int64_t n_rot, int64_t pos, float theta_base,
          RopeMode mode, const float* freq_factors) {
  const int64_t half = n_rot / 2;
  for (int64_t h = 0; h < n_heads; ++h) {
    float* v = x + h * head_dim;
    for (int64_t i = 0; i < half; ++i) {
      const double freq = rope_freq(i, n_rot, theta_base, freq_factors);
      const double angle = static_cast<double>(pos) * freq;
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const int64_t a = mode == RopeMode::Normal ? 2 * i : i;
      const int64_t b = mode == RopeMode::Normal ? 2 * i + 1 : i + half;
      const float x0 = v[a], x1 = v[b];
      v[a] = x0 * c - x1 * s;
      v[b] = x0 * s + x1 * c;
    }
  }
}

void silu_inplace(float* x, int64_t n) {
  for (int64_t i = 0; i < n; ++i) x[i] = x[i] / (1.0f + std::exp(-x[i]));
}

void swiglu(const float* gate, const float* up, float* out, int64_t n) {
  for (int64_t i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

void softmax_inplace(float* x, int64_t n) {
  if (n <= 0) return;
  const float mx = *std::max_element(x, x + n);
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += x[i];
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace ref
}  // namespace tikau
