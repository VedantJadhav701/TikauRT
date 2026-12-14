#include "mie/kernels_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mie {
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
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t o = 0; o < n_out; ++o) {
    if (!dequantize_row(W.type, base + static_cast<size_t>(o) * rb, scratch, n_in)) return false;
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

void rope(float* x, int64_t n_heads, int64_t head_dim, int64_t n_rot, int64_t pos, float theta_base,
          RopeMode mode) {
  const int64_t half = n_rot / 2;
  for (int64_t h = 0; h < n_heads; ++h) {
    float* v = x + h * head_dim;
    for (int64_t i = 0; i < half; ++i) {
      const double freq = std::pow(static_cast<double>(theta_base), -2.0 * i / static_cast<double>(n_rot));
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
}  // namespace mie
