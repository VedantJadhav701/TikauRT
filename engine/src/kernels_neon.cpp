// NEON dotprod implementation of the fast quantized matmul (arm64, built with -march=armv8.2-a+dotprod and
// only called when the CPU reports ASIMDDP). Must stay bit-identical to the scalar code in kernels_fast.cpp:
// same unpacked values, exact integer sums, and the same float operations in the same order.
#include <arm_neon.h>

#include <algorithm>
#include <cstring>

#include "kernels_neon.h"

namespace mie {
namespace fast {
namespace neon {

namespace {

constexpr int64_t QK = 32;

inline float h2f(const uint8_t* p) {
  __fp16 h;
  std::memcpy(&h, p, 2);
  return static_cast<float>(h);  // exact, same value as ref::fp16_to_fp32
}

inline void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

struct BV {
  int8x16_t lo, hi;  // elements 0-15 and 16-31
  int32_t m0, m1;
  float d, m;
};

// Expand 16 bits (two bytes) to 16 bytes holding 0x10 where the bit is set (Q5_0/Q5_1 high bits).
inline uint8x16_t bits_to_0x10(uint8_t b0, uint8_t b1) {
  static const uint8_t kMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t v = vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1));
  return vandq_u8(vtstq_u8(v, vld1q_u8(kMask)), vdupq_n_u8(0x10));
}

template <DType T>
inline void unpack(const uint8_t* row, int64_t b, BV* k);

template <>
inline void unpack<DType::Q8_0>(const uint8_t* row, int64_t b, BV* k) {
  const uint8_t* p = row + b * 34;
  k->d = h2f(p);
  k->lo = vld1q_s8(reinterpret_cast<const int8_t*>(p + 2));
  k->hi = vld1q_s8(reinterpret_cast<const int8_t*>(p + 18));
  k->m0 = k->m1 = 1;
  k->m = 0.0f;
}

template <>
inline void unpack<DType::Q4_0>(const uint8_t* row, int64_t b, BV* k) {
  const uint8_t* p = row + b * 18;
  k->d = h2f(p);
  const uint8x16_t v = vld1q_u8(p + 2);
  const int8x16_t eight = vdupq_n_s8(8);
  k->lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), eight);
  k->hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
  k->m0 = k->m1 = 1;
  k->m = 0.0f;
}

template <>
inline void unpack<DType::Q4_1>(const uint8_t* row, int64_t b, BV* k) {
  const uint8_t* p = row + b * 20;
  k->d = h2f(p);
  k->m = h2f(p + 2);
  const uint8x16_t v = vld1q_u8(p + 4);
  k->lo = vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F)));
  k->hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
  k->m0 = k->m1 = 1;
}

template <>
inline void unpack<DType::Q5_0>(const uint8_t* row, int64_t b, BV* k) {
  const uint8_t* p = row + b * 22;
  k->d = h2f(p);
  const uint8_t* qh = p + 2;
  const uint8x16_t v = vld1q_u8(p + 6);
  const int8x16_t sixteen = vdupq_n_s8(16);
  k->lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, vdupq_n_u8(0x0F)), bits_to_0x10(qh[0], qh[1]))), sixteen);
  k->hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), bits_to_0x10(qh[2], qh[3]))), sixteen);
  k->m0 = k->m1 = 1;
  k->m = 0.0f;
}

template <>
inline void unpack<DType::Q5_1>(const uint8_t* row, int64_t b, BV* k) {
  const uint8_t* p = row + b * 24;
  k->d = h2f(p);
  k->m = h2f(p + 2);
  const uint8_t* qh = p + 4;
  const uint8x16_t v = vld1q_u8(p + 8);
  k->lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, vdupq_n_u8(0x0F)), bits_to_0x10(qh[0], qh[1])));
  k->hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), bits_to_0x10(qh[2], qh[3])));
  k->m0 = k->m1 = 1;
}

template <bool kFive>
inline void unpack_k45(const uint8_t* row, int64_t b, BV* k) {
  const int64_t sb = b / 8;
  const int j = static_cast<int>(b % 8);
  const uint8_t* p = row + sb * (kFive ? 176 : 144);
  int sc, mn;
  scale_min_k4(j, p + 4, &sc, &mn);
  k->d = h2f(p) * static_cast<float>(sc);
  k->m = -(h2f(p + 2) * static_cast<float>(mn));
  const uint8_t* ql = p + (kFive ? 48 : 16) + (j / 2) * 32;
  uint8x16_t a = vld1q_u8(ql), c = vld1q_u8(ql + 16);
  if (j % 2 == 0) {
    a = vandq_u8(a, vdupq_n_u8(0x0F));
    c = vandq_u8(c, vdupq_n_u8(0x0F));
  } else {
    a = vshrq_n_u8(a, 4);
    c = vshrq_n_u8(c, 4);
  }
  if (kFive) {
    const uint8_t* qh = p + 16;
    const uint8x16_t bit = vdupq_n_u8(static_cast<uint8_t>(1u << j));
    const uint8x16_t s = vdupq_n_u8(0x10);
    a = vorrq_u8(a, vandq_u8(vtstq_u8(vld1q_u8(qh), bit), s));
    c = vorrq_u8(c, vandq_u8(vtstq_u8(vld1q_u8(qh + 16), bit), s));
  }
  k->lo = vreinterpretq_s8_u8(a);
  k->hi = vreinterpretq_s8_u8(c);
  k->m0 = k->m1 = 1;
}

template <>
inline void unpack<DType::Q4_K>(const uint8_t* row, int64_t b, BV* k) {
  unpack_k45<false>(row, b, k);
}
template <>
inline void unpack<DType::Q5_K>(const uint8_t* row, int64_t b, BV* k) {
  unpack_k45<true>(row, b, k);
}

template <>
inline void unpack<DType::Q6_K>(const uint8_t* row, int64_t b, BV* k) {
  const int64_t sb = b / 8;
  const int j = static_cast<int>(b % 8), h = j / 4, g = j % 4;
  const uint8_t* p = row + sb * 210;
  const uint8_t* ql = p + 64 * h + (g & 1) * 32;
  const uint8_t* qh = p + 128 + 32 * h;
  const auto* sc = reinterpret_cast<const int8_t*>(p + 192 + 8 * h + 2 * g);
  k->d = h2f(p + 208);
  k->m0 = sc[0];
  k->m1 = sc[1];
  k->m = 0.0f;
  uint8x16_t a = vld1q_u8(ql), c = vld1q_u8(ql + 16);
  if (g >= 2) {
    a = vshrq_n_u8(a, 4);
    c = vshrq_n_u8(c, 4);
  } else {
    a = vandq_u8(a, vdupq_n_u8(0x0F));
    c = vandq_u8(c, vdupq_n_u8(0x0F));
  }
  const int8x16_t shr = vdupq_n_s8(static_cast<int8_t>(-2 * g));
  const uint8x16_t three = vdupq_n_u8(3);
  const uint8x16_t ha = vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(qh), shr), three), 4);
  const uint8x16_t hc = vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(qh + 16), shr), three), 4);
  const int8x16_t thirty_two = vdupq_n_s8(32);
  k->lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(a, ha)), thirty_two);
  k->hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(c, hc)), thirty_two);
}

// Integer lanes of one block (lane i: elements 4i..4i+3 and 16+4i..16+4i+3), exact.
template <bool kUnitMul>
inline int32x4_t block_lanes(const BV& k, int8x16_t xl, int8x16_t xh) {
  const int32x4_t z = vdupq_n_s32(0);
  if (kUnitMul) return vdotq_s32(vdotq_s32(z, k.lo, xl), k.hi, xh);
  return vaddq_s32(vmulq_n_s32(vdotq_s32(z, k.lo, xl), k.m0), vmulq_n_s32(vdotq_s32(z, k.hi, xh), k.m1));
}

// acc = acc + float(lanes) * (d * dx): separate multiply and add, as in the scalar kernel.
inline float32x4_t lane_accumulate(float32x4_t acc, int32x4_t lanes, float dd) {
  return vaddq_f32(acc, vmulq_n_f32(vcvtq_f32_s32(lanes), dd));
}

// ((a0 + a1) + (a2 + a3)) + off, in exactly that order.
inline float finish(float32x4_t a, float off) {
  const float a0 = vgetq_lane_f32(a, 0), a1 = vgetq_lane_f32(a, 1);
  const float a2 = vgetq_lane_f32(a, 2), a3 = vgetq_lane_f32(a, 3);
  return ((a0 + a1) + (a2 + a3)) + off;
}

// One token (decode): four rows at a time, all accumulators in registers.
template <DType T, bool kOffset, bool kUnitMul>
void mm_one_token(const Tensor& W, const QuantAct& X, int64_t t, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  const int8_t* xq = X.q.data() + t * n_in;
  const float* xd = X.d.data() + t * nb;
  const float* xs = X.sx.data() + t * nb;
  float* y = Y + t * n_out;
  int64_t o = o0;
  for (; o + 4 <= o1; o += 4) {
    const uint8_t* r0 = base + static_cast<size_t>(o) * rb;
    const uint8_t* r1 = r0 + rb;
    const uint8_t* r2 = r1 + rb;
    const uint8_t* r3 = r2 + rb;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
      const int8x16_t xl = vld1q_s8(xq + b * QK), xh = vld1q_s8(xq + b * QK + 16);
      const float dx = xd[b];
      BV k0, k1, k2, k3;
      unpack<T>(r0, b, &k0);
      unpack<T>(r1, b, &k1);
      unpack<T>(r2, b, &k2);
      unpack<T>(r3, b, &k3);
      a0 = lane_accumulate(a0, block_lanes<kUnitMul>(k0, xl, xh), k0.d * dx);
      a1 = lane_accumulate(a1, block_lanes<kUnitMul>(k1, xl, xh), k1.d * dx);
      a2 = lane_accumulate(a2, block_lanes<kUnitMul>(k2, xl, xh), k2.d * dx);
      a3 = lane_accumulate(a3, block_lanes<kUnitMul>(k3, xl, xh), k3.d * dx);
      if (kOffset) {
        const float sx = xs[b];
        f0 = f0 + k0.m * sx;
        f1 = f1 + k1.m * sx;
        f2 = f2 + k2.m * sx;
        f3 = f3 + k3.m * sx;
      }
    }
    y[o] = finish(a0, f0);
    y[o + 1] = finish(a1, f1);
    y[o + 2] = finish(a2, f2);
    y[o + 3] = finish(a3, f3);
  }
  for (; o < o1; ++o) {
    const uint8_t* r0 = base + static_cast<size_t>(o) * rb;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float f0 = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
      BV k0;
      unpack<T>(r0, b, &k0);
      a0 = lane_accumulate(a0, block_lanes<kUnitMul>(k0, vld1q_s8(xq + b * QK), vld1q_s8(xq + b * QK + 16)), k0.d * xd[b]);
      if (kOffset) f0 = f0 + k0.m * xs[b];
    }
    y[o] = finish(a0, f0);
  }
}

// Several tokens (prefill): each weight block is unpacked once and used for a tile of tokens.
template <DType T, bool kOffset, bool kUnitMul>
void mm(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  if (X.n_tok == 1) {
    mm_one_token<T, kOffset, kUnitMul>(W, X, 0, Y, o0, o1);
    return;
  }
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  const int8_t* xq_all = X.q.data();
  const float* xd_all = X.d.data();
  const float* xs_all = X.sx.data();

  for (int64_t t0 = 0; t0 < X.n_tok; t0 += kTokTile) {
    const int64_t nt = std::min(kTokTile, X.n_tok - t0);
    for (int64_t o = o0; o < o1; o += 2) {
      const int64_t nr = std::min<int64_t>(2, o1 - o);  // two rows per pass keeps the accumulators small
      float32x4_t acc[2][kTokTile];
      float off[2][kTokTile];
      for (int r = 0; r < 2; ++r)
        for (int64_t t = 0; t < kTokTile; ++t) {
          acc[r][t] = vdupq_n_f32(0.0f);
          off[r][t] = 0.0f;
        }
      const uint8_t* r0 = base + static_cast<size_t>(o) * rb;
      const uint8_t* r1 = nr > 1 ? r0 + rb : r0;
      for (int64_t b = 0; b < nb; ++b) {
        BV k0, k1;
        unpack<T>(r0, b, &k0);
        unpack<T>(r1, b, &k1);
        for (int64_t t = 0; t < nt; ++t) {
          const int64_t tt = t0 + t;
          const int8_t* xq = xq_all + tt * n_in + b * QK;
          const int8x16_t xl = vld1q_s8(xq), xh = vld1q_s8(xq + 16);
          const float dx = xd_all[tt * nb + b];
          acc[0][t] = lane_accumulate(acc[0][t], block_lanes<kUnitMul>(k0, xl, xh), k0.d * dx);
          acc[1][t] = lane_accumulate(acc[1][t], block_lanes<kUnitMul>(k1, xl, xh), k1.d * dx);
          if (kOffset) {
            const float sx = xs_all[tt * nb + b];
            off[0][t] = off[0][t] + k0.m * sx;
            off[1][t] = off[1][t] + k1.m * sx;
          }
        }
      }
      for (int64_t t = 0; t < nt; ++t)
        for (int64_t r = 0; r < nr; ++r) Y[(t0 + t) * n_out + o + r] = finish(acc[r][t], off[r][t]);
    }
  }
}

}  // namespace

void quantize_act(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out) {
  const int64_t nb = n_in / QK;
  const float32x4_t lo_clamp = vdupq_n_f32(-127.0f), hi_clamp = vdupq_n_f32(127.0f);
  for (int64_t t = 0; t < n_tok; ++t) {
    for (int64_t b = 0; b < nb; ++b) {
      const float* x = X + t * n_in + b * QK;
      float32x4_t v[8];
      float32x4_t mx = vdupq_n_f32(0.0f);
      for (int i = 0; i < 8; ++i) {
        v[i] = vld1q_f32(x + 4 * i);
        mx = vmaxq_f32(mx, vabsq_f32(v[i]));
      }
      const float amax = vmaxvq_f32(mx);
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      int8_t* q = out->q.data() + t * n_in + b * QK;
      int32x4_t s = vdupq_n_s32(0);
      for (int i = 0; i < 8; i += 2) {
        // vcvtnq: round to nearest, ties to even (matches std::nearbyint in the default rounding mode).
        const float32x4_t f0 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(v[i], id))));
        const float32x4_t f1 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(v[i + 1], id))));
        const int32x4_t i0 = vcvtq_s32_f32(f0), i1 = vcvtq_s32_f32(f1);
        s = vaddq_s32(s, vaddq_s32(i0, i1));
        const int16x8_t h = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
        vst1_s8(q + 4 * i, vmovn_s16(h));
      }
      const int32_t sum = vaddvq_s32(s);
      out->d[static_cast<size_t>(t * nb + b)] = d;
      out->sx[static_cast<size_t>(t * nb + b)] = d * static_cast<float>(sum);
    }
  }
}

bool matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  switch (W.type) {
    case DType::Q8_0: mm<DType::Q8_0, false, true>(W, X, Y, o0, o1); return true;
    case DType::Q4_0: mm<DType::Q4_0, false, true>(W, X, Y, o0, o1); return true;
    case DType::Q4_1: mm<DType::Q4_1, true, true>(W, X, Y, o0, o1); return true;
    case DType::Q5_0: mm<DType::Q5_0, false, true>(W, X, Y, o0, o1); return true;
    case DType::Q5_1: mm<DType::Q5_1, true, true>(W, X, Y, o0, o1); return true;
    case DType::Q4_K: mm<DType::Q4_K, true, true>(W, X, Y, o0, o1); return true;
    case DType::Q5_K: mm<DType::Q5_K, true, true>(W, X, Y, o0, o1); return true;
    case DType::Q6_K: mm<DType::Q6_K, false, false>(W, X, Y, o0, o1); return true;
    default: return false;
  }
}

}  // namespace neon
}  // namespace fast
}  // namespace mie
