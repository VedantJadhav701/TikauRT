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

// ---- packed types (mie/pack.h): one lane per row ----------------------------------------------------------

// 8 weight vectors of one packed block: w[j] pairs with activation lane j of xl (j < 4) or of xh (j >= 4).
template <DType T>
inline void unpack_packed(const uint8_t* v, int8x16_t w[8]) {
  if (T == DType::Q8_0x4) {
    for (int j = 0; j < 8; ++j) w[j] = vld1q_s8(reinterpret_cast<const int8_t*>(v + 16 * j));
  } else if (T == DType::Q4_0x4) {
    // Bytes were stored ^ 0x88: the shifted nibbles are 16 * (q - 8); the sum is divided by 16 afterwards.
    for (int j = 0; j < 4; ++j) {
      const int8x16_t b = vld1q_s8(reinterpret_cast<const int8_t*>(v + 16 * j));
      w[j] = vshlq_n_s8(b, 4);
      w[j + 4] = vandq_s8(b, vdupq_n_s8(static_cast<int8_t>(0xF0)));
    }
  } else {  // Q4_1x4: unsigned nibbles
    for (int j = 0; j < 4; ++j) {
      const uint8x16_t b = vld1q_u8(v + 16 * j);
      w[j] = vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(0x0F)));
      w[j + 4] = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
    }
  }
}

template <DType T>
inline int32x4_t packed_dot(const int8x16_t w[8], int8x16_t xl, int8x16_t xh) {
  int32x4_t s = vdupq_n_s32(0);
  s = vdotq_laneq_s32(s, w[0], xl, 0);
  s = vdotq_laneq_s32(s, w[1], xl, 1);
  s = vdotq_laneq_s32(s, w[2], xl, 2);
  s = vdotq_laneq_s32(s, w[3], xl, 3);
  s = vdotq_laneq_s32(s, w[4], xh, 0);
  s = vdotq_laneq_s32(s, w[5], xh, 1);
  s = vdotq_laneq_s32(s, w[6], xh, 2);
  s = vdotq_laneq_s32(s, w[7], xh, 3);
  if (T == DType::Q4_0x4) s = vshrq_n_s32(s, 4);  // exact: every product is a multiple of 16
  return s;
}

inline float32x4_t load_h4(const uint8_t* p) {
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(p))));
}

// One group of 4 rows times NT tokens. NT is a compile-time constant so the loops unroll and the accumulators
// stay in registers; the NT dot-product chains are independent, so they overlap in the pipeline.
// Per (row, token) the arithmetic is acc = acc + float(s) * (d * xd[b]) in block order, identical for every NT.
template <DType T, int NT>
inline void packed_tile(const uint8_t* grp, size_t gblock, int64_t nb, int64_t n_in, const int8_t* xq,
                        const float* xd, const float* xs, float* y, int64_t n_out) {
  constexpr bool kOff = T == DType::Q4_1x4;
  constexpr size_t kHdr = kOff ? 16 : 8;
  float32x4_t acc[NT], off[NT];
  for (int t = 0; t < NT; ++t) acc[t] = off[t] = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nb; ++b) {
    const uint8_t* blk = grp + static_cast<size_t>(b) * gblock;
    int8x16_t w[8];
    unpack_packed<T>(blk + kHdr, w);
    const float32x4_t d = load_h4(blk);
    const float32x4_t m = kOff ? load_h4(blk + 8) : d;
    for (int t = 0; t < NT; ++t) {
      const int8_t* x = xq + t * n_in + b * QK;
      const int32x4_t s = packed_dot<T>(w, vld1q_s8(x), vld1q_s8(x + 16));
      acc[t] = vaddq_f32(acc[t], vmulq_f32(vcvtq_f32_s32(s), vmulq_n_f32(d, xd[t * nb + b])));
      if (kOff) off[t] = vaddq_f32(off[t], vmulq_n_f32(m, xs[t * nb + b]));
    }
  }
  for (int t = 0; t < NT; ++t) vst1q_f32(y + t * n_out, kOff ? vaddq_f32(acc[t], off[t]) : acc[t]);
}

template <DType T>
void mm_packed(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const size_t gblock = 4 * static_cast<size_t>(type_traits(T).type_size);
  const auto* base = static_cast<const uint8_t*>(W.data);
  // Rows are taken in chunks of about 64 KB of weights; all token tiles run over one chunk before the next, so
  // the weights come from DRAM once per matmul instead of once per token tile (the activations are much smaller).
  const int64_t chunk = X.n_tok > 1 ? std::max<int64_t>(4, static_cast<int64_t>(65536 / rb) / 4 * 4) : o1 - o0;

  for (int64_t c0 = o0; c0 < o1; c0 += chunk) {
    const int64_t c1 = std::min(o1, c0 + chunk);
    for (int64_t t0 = 0; t0 < X.n_tok;) {
      const int64_t left = X.n_tok - t0;
      const int nt = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
      const int8_t* xq = X.q.data() + t0 * n_in;
      const float* xd = X.d.data() + t0 * nb;
      const float* xs = X.sx.data() + t0 * nb;
      for (int64_t o = c0; o < c1; o += 4) {
        const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
        float* y = Y + t0 * n_out + o;
        switch (nt) {
          case 8: packed_tile<T, 8>(grp, gblock, nb, n_in, xq, xd, xs, y, n_out); break;
          case 4: packed_tile<T, 4>(grp, gblock, nb, n_in, xq, xd, xs, y, n_out); break;
          case 2: packed_tile<T, 2>(grp, gblock, nb, n_in, xq, xd, xs, y, n_out); break;
          default: packed_tile<T, 1>(grp, gblock, nb, n_in, xq, xd, xs, y, n_out); break;
        }
      }
      t0 += nt;
    }
  }
}

// Q6_Kx4 (layout in pack.cpp). Per sub-block: 8 weight vectors of unsigned 6-bit values, the -32 offset applied
// to the two 16-element dot products through the activation sums s16, then the two int8 sub-scales.
struct Q6Sub {
  int8x16_t w[8];
};

inline void unpack_q6kx4_sub(const uint8_t* v, Q6Sub* s) {
  const uint8x16_t m30 = vdupq_n_u8(0x30), m0f = vdupq_n_u8(0x0F);
  for (int a = 0; a < 2; ++a) {
    const uint8x16_t h = vld1q_u8(v + 64 + 16 * a);
    const uint8x16_t hb[4] = {vandq_u8(vshlq_n_u8(h, 4), m30), vandq_u8(vshlq_n_u8(h, 2), m30), vandq_u8(h, m30),
                              vandq_u8(vshrq_n_u8(h, 2), m30)};
    for (int i = 0; i < 4; ++i) {
      const uint8x16_t b = vld1q_u8(v + 16 * i);
      const uint8x16_t lo = a == 0 ? vandq_u8(b, m0f) : vshrq_n_u8(b, 4);
      s->w[4 * a + i] = vreinterpretq_s8_u8(vorrq_u8(lo, hb[i]));
    }
  }
}

// Integer result of one sub-block for 4 rows (exact).
inline int32x4_t q6kx4_int(const Q6Sub& s, int32x4_t sc0, int32x4_t sc1, const int8_t* xq, const int32_t* s16) {
  const int8x16_t xl = vld1q_s8(xq), xh = vld1q_s8(xq + 16);
  int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
  d0 = vdotq_laneq_s32(d0, s.w[0], xl, 0);
  d0 = vdotq_laneq_s32(d0, s.w[1], xl, 1);
  d0 = vdotq_laneq_s32(d0, s.w[2], xl, 2);
  d0 = vdotq_laneq_s32(d0, s.w[3], xl, 3);
  d1 = vdotq_laneq_s32(d1, s.w[4], xh, 0);
  d1 = vdotq_laneq_s32(d1, s.w[5], xh, 1);
  d1 = vdotq_laneq_s32(d1, s.w[6], xh, 2);
  d1 = vdotq_laneq_s32(d1, s.w[7], xh, 3);
  d0 = vsubq_s32(d0, vdupq_n_s32(32 * s16[0]));
  d1 = vsubq_s32(d1, vdupq_n_s32(32 * s16[1]));
  return vaddq_s32(vmulq_s32(sc0, d0), vmulq_s32(sc1, d1));
}

// The packed K-quant kernels below read the per-256 activations (QuantAct::qk, dk, sk16); the arithmetic is
// defined in kernels_fast.cpp. Tiles of NT tokens share each unpacked weight vector; integer sums per super-block,
// then one float step per super-block.
template <int NT>
inline void q6k_tile(const uint8_t* grp, int64_t n_sb, int64_t n_in, const int8_t* xq, const float* dk,
                     const int32_t* s16, float* y, int64_t n_out) {
  float32x4_t acc[NT];
  for (int t = 0; t < NT; ++t) acc[t] = vdupq_n_f32(0.0f);
  for (int64_t s = 0; s < n_sb; ++s) {
    const uint8_t* sb = grp + static_cast<size_t>(s) * 840;
    int32x4_t isum[NT];
    for (int t = 0; t < NT; ++t) isum[t] = vdupq_n_s32(0);
    for (int j = 0; j < 8; ++j) {
      Q6Sub sub;
      unpack_q6kx4_sub(sb + 72 + 96 * j, &sub);
      const int16x8_t sc16 = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t*>(sb + 8 + 8 * j)));
      const int32x4_t sc0 = vmovl_s16(vget_low_s16(sc16)), sc1 = vmovl_s16(vget_high_s16(sc16));
      for (int t = 0; t < NT; ++t)
        isum[t] = vaddq_s32(isum[t], q6kx4_int(sub, sc0, sc1, xq + t * n_in + s * 256 + 32 * j,
                                               s16 + t * (n_in / 16) + s * 16 + 2 * j));
    }
    const float32x4_t d = load_h4(sb);
    for (int t = 0; t < NT; ++t)
      acc[t] = vaddq_f32(acc[t], vmulq_f32(vcvtq_f32_s32(isum[t]), vmulq_n_f32(d, dk[t * n_sb + s])));
  }
  for (int t = 0; t < NT; ++t) vst1q_f32(y + t * n_out, acc[t]);
}

// Q6_Kx4 with the per-32 activations (see kernels_fast.cpp).
void mm_q6kx4_act32(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  constexpr int64_t kTile = 8;
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t t0 = 0; t0 < X.n_tok; t0 += kTile) {
    const int64_t nt = std::min(kTile, X.n_tok - t0);
    for (int64_t o = o0; o < o1; o += 4) {
      const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
      float32x4_t acc[kTile];
      for (int64_t t = 0; t < kTile; ++t) acc[t] = vdupq_n_f32(0.0f);
      for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* sb = grp + static_cast<size_t>(b / 8) * 840;
        const int j = static_cast<int>(b % 8);
        Q6Sub s;
        unpack_q6kx4_sub(sb + 72 + 96 * j, &s);
        const int16x8_t sc16 = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t*>(sb + 8 + 8 * j)));
        const int32x4_t sc0 = vmovl_s16(vget_low_s16(sc16)), sc1 = vmovl_s16(vget_high_s16(sc16));
        const float32x4_t d = load_h4(sb);
        for (int64_t t = 0; t < nt; ++t) {
          const int64_t tt = t0 + t;
          const int32x4_t is = q6kx4_int(s, sc0, sc1, X.q.data() + tt * n_in + b * QK, X.s16.data() + 2 * (tt * nb + b));
          acc[t] = vaddq_f32(acc[t], vmulq_f32(vcvtq_f32_s32(is), vmulq_n_f32(d, X.d[static_cast<size_t>(tt * nb + b)])));
        }
      }
      for (int64_t t = 0; t < nt; ++t) vst1q_f32(Y + (t0 + t) * n_out + o, acc[t]);
    }
  }
}

// ---- Q4_Kx4 / Q5_Kx4 (layout in pack.cpp) --------------------------------------------------------------------

// Integer 6-bit scales and mins of one super-block for its 8 sub-blocks, one lane per row. All 4 rows decode
// together (scale byte i of row r is at 4i + r).
struct QkScales {
  int32x4_t sc[8], mn[8];
};

inline void qk_scales(const uint8_t* sb, QkScales* s) {
  const uint8x16_t q0 = vld1q_u8(sb + 16), q1 = vld1q_u8(sb + 32), q2 = vld1q_u8(sb + 48);
  const uint8x16_t m63 = vdupq_n_u8(63), m0f = vdupq_n_u8(0x0F);
  // Lane 4j + r (j < 4) of the "lo" vectors and 4(j - 4) + r of the "hi" vectors: ggml get_scale_min_k4.
  const uint8x16_t sc_lo = vandq_u8(q0, m63), mn_lo = vandq_u8(q1, m63);
  const uint8x16_t sc_hi = vorrq_u8(vandq_u8(q2, m0f), vshlq_n_u8(vshrq_n_u8(q0, 6), 4));
  const uint8x16_t mn_hi = vorrq_u8(vshrq_n_u8(q2, 4), vshlq_n_u8(vshrq_n_u8(q1, 6), 4));
  const uint8x16_t src_sc[2] = {sc_lo, sc_hi}, src_mn[2] = {mn_lo, mn_hi};
  for (int h = 0; h < 2; ++h) {
    const uint16x8_t sl = vmovl_u8(vget_low_u8(src_sc[h])), sh = vmovl_u8(vget_high_u8(src_sc[h]));
    const uint16x8_t ml = vmovl_u8(vget_low_u8(src_mn[h])), mh = vmovl_u8(vget_high_u8(src_mn[h]));
    const uint16x4_t scp[4] = {vget_low_u16(sl), vget_high_u16(sl), vget_low_u16(sh), vget_high_u16(sh)};
    const uint16x4_t mnp[4] = {vget_low_u16(ml), vget_high_u16(ml), vget_low_u16(mh), vget_high_u16(mh)};
    for (int i = 0; i < 4; ++i) {
      s->sc[4 * h + i] = vreinterpretq_s32_u32(vmovl_u16(scp[i]));
      s->mn[4 * h + i] = vreinterpretq_s32_u32(vmovl_u16(mnp[i]));
    }
  }
}

// Weight vectors of sub-block 2p + a from pair p's V0..V7 (and H_a for Q5_K): unsigned 4- or 5-bit values.
template <bool kFive>
inline void unpack_qk_sub(const uint8x16_t V[8], uint8x16_t H, int a, int8x16_t w[8]) {
  const uint8x16_t m0f = vdupq_n_u8(0x0F), m10 = vdupq_n_u8(0x10);
  for (int G = 0; G < 8; ++G) {
    uint8x16_t q = a == 0 ? vandq_u8(V[G], m0f) : vshrq_n_u8(V[G], 4);
    // bit G of H moved to bit 4: shift left by 4 - G (a negative count shifts right)
    if (kFive) q = vorrq_u8(q, vandq_u8(vshlq_u8(H, vdupq_n_s8(static_cast<int8_t>(4 - G))), m10));
    w[G] = vreinterpretq_s8_u8(q);
  }
}

template <bool kFive, int NT>
inline void qk_tile(const uint8_t* grp, size_t sbb, int64_t n_sb, int64_t n_in, const int8_t* xq, const float* dk,
                    const int32_t* s16, float* y, int64_t n_out) {
  const size_t pair = kFive ? 160 : 128;
  float32x4_t acc[NT], off[NT];
  for (int t = 0; t < NT; ++t) acc[t] = off[t] = vdupq_n_f32(0.0f);
  for (int64_t s = 0; s < n_sb; ++s) {
    const uint8_t* sb = grp + static_cast<size_t>(s) * sbb;
    QkScales sc;
    qk_scales(sb, &sc);
    int32x4_t isum[NT];
    for (int t = 0; t < NT; ++t) isum[t] = vdupq_n_s32(0);
    for (int p = 0; p < 4; ++p) {
      const uint8_t* v = sb + 64 + static_cast<size_t>(p) * pair;
      uint8x16_t V[8];
      for (int G = 0; G < 8; ++G) V[G] = vld1q_u8(v + 16 * G);
      for (int a = 0; a < 2; ++a) {
        const int j = 2 * p + a;
        int8x16_t w[8];
        unpack_qk_sub<kFive>(V, kFive ? vld1q_u8(v + 128 + 16 * a) : vdupq_n_u8(0), a, w);
        for (int t = 0; t < NT; ++t) {
          const int8_t* x = xq + t * n_in + s * 256 + 32 * j;
          isum[t] = vmlaq_s32(isum[t], packed_dot<DType::Q8_0x4>(w, vld1q_s8(x), vld1q_s8(x + 16)), sc.sc[j]);
        }
      }
    }
    const float32x4_t d = load_h4(sb), dmin = load_h4(sb + 8);
    for (int t = 0; t < NT; ++t) {
      const int32_t* g = s16 + t * (n_in / 16) + s * 16;
      int32x4_t imin = vdupq_n_s32(0);
      for (int j = 0; j < 8; ++j) imin = vmlaq_n_s32(imin, sc.mn[j], g[2 * j] + g[2 * j + 1]);
      const float dkv = dk[t * n_sb + s];
      acc[t] = vaddq_f32(acc[t], vmulq_f32(vcvtq_f32_s32(isum[t]), vmulq_n_f32(d, dkv)));
      off[t] = vaddq_f32(off[t], vmulq_f32(vcvtq_f32_s32(imin), vmulq_n_f32(dmin, dkv)));
    }
  }
  for (int t = 0; t < NT; ++t) vst1q_f32(y + t * n_out, vsubq_f32(acc[t], off[t]));
}

// Shared driver for the packed K-quant kernels: 64 KB row chunks, tiles of 4/2/1 tokens.
template <typename Tile>
void mm_k_driver(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1, Tile tile) {
  const int64_t n_in = W.ne[0];
  const size_t rb = W.row_bytes();
  const int64_t chunk = X.n_tok > 1 ? std::max<int64_t>(4, static_cast<int64_t>(65536 / rb) / 4 * 4) : o1 - o0;
  for (int64_t c0 = o0; c0 < o1; c0 += chunk) {
    const int64_t c1 = std::min(o1, c0 + chunk);
    for (int64_t t0 = 0; t0 < X.n_tok;) {
      const int64_t left = X.n_tok - t0;
      const int nt = left >= 4 ? 4 : left >= 2 ? 2 : 1;
      for (int64_t o = c0; o < c1; o += 4) tile(nt, o, t0, n_in);
      t0 += nt;
    }
  }
}

void mm_q6kx4(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], n_sb = n_in / 256;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  mm_k_driver(W, X, Y, o0, o1, [&](int nt, int64_t o, int64_t t0, int64_t) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int8_t* xq = X.qk.data() + t0 * n_in;
    const float* dk = X.dk.data() + t0 * n_sb;
    const int32_t* s16 = X.sk16.data() + t0 * (n_in / 16);
    float* y = Y + t0 * n_out + o;
    if (nt == 4) q6k_tile<4>(grp, n_sb, n_in, xq, dk, s16, y, n_out);
    else if (nt == 2) q6k_tile<2>(grp, n_sb, n_in, xq, dk, s16, y, n_out);
    else q6k_tile<1>(grp, n_sb, n_in, xq, dk, s16, y, n_out);
  });
}

template <bool kFive>
void mm_qkx4(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], n_sb = n_in / 256;
  const size_t rb = W.row_bytes(), sbb = 4 * static_cast<size_t>(type_traits(W.type).type_size);
  const auto* base = static_cast<const uint8_t*>(W.data);
  mm_k_driver(W, X, Y, o0, o1, [&](int nt, int64_t o, int64_t t0, int64_t) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int8_t* xq = X.qk.data() + t0 * n_in;
    const float* dk = X.dk.data() + t0 * n_sb;
    const int32_t* s16 = X.sk16.data() + t0 * (n_in / 16);
    float* y = Y + t0 * n_out + o;
    if (nt == 4) qk_tile<kFive, 4>(grp, sbb, n_sb, n_in, xq, dk, s16, y, n_out);
    else if (nt == 2) qk_tile<kFive, 2>(grp, sbb, n_sb, n_in, xq, dk, s16, y, n_out);
    else qk_tile<kFive, 1>(grp, sbb, n_sb, n_in, xq, dk, s16, y, n_out);
  });
}

// ---- Q5_0x4 / Q5_1x4 (layout in pack.cpp) ---------------------------------------------------------------------
template <bool kOne, int NT>
inline void q5_tile(const uint8_t* grp, size_t gblock, int64_t nb, int64_t n_in, const int8_t* xq, const float* xd,
                    const float* xs, const int32_t* s16, float* y, int64_t n_out) {
  constexpr size_t vo = kOne ? 16 : 8;
  const uint8x16_t m0f = vdupq_n_u8(0x0F), m10 = vdupq_n_u8(0x10);
  float32x4_t acc[NT], off[NT];
  for (int t = 0; t < NT; ++t) acc[t] = off[t] = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nb; ++b) {
    const uint8_t* blk = grp + static_cast<size_t>(b) * gblock;
    const uint8x16_t H = vld1q_u8(blk + vo + 64);
    int8x16_t w[8];
    for (int j = 0; j < 4; ++j) {
      const uint8x16_t v = vld1q_u8(blk + vo + 16 * j);
      const uint8x16_t hl = vandq_u8(vshlq_u8(H, vdupq_n_s8(static_cast<int8_t>(4 - j))), m10);
      const uint8x16_t hh = vandq_u8(vshlq_u8(H, vdupq_n_s8(static_cast<int8_t>(-j))), m10);  // bit j + 4
      w[j] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, m0f), hl));
      w[j + 4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), hh));
    }
    const float32x4_t d = load_h4(blk);
    const float32x4_t m = kOne ? load_h4(blk + 8) : d;
    for (int t = 0; t < NT; ++t) {
      const int8_t* x = xq + t * n_in + b * QK;
      int32x4_t is = packed_dot<DType::Q8_0x4>(w, vld1q_s8(x), vld1q_s8(x + 16));
      if (!kOne) {
        const int32_t* s = s16 + 2 * (t * nb + b);
        is = vsubq_s32(is, vdupq_n_s32(16 * (s[0] + s[1])));
      }
      acc[t] = vaddq_f32(acc[t], vmulq_f32(vcvtq_f32_s32(is), vmulq_n_f32(d, xd[t * nb + b])));
      if (kOne) off[t] = vaddq_f32(off[t], vmulq_n_f32(m, xs[t * nb + b]));
    }
  }
  for (int t = 0; t < NT; ++t) vst1q_f32(y + t * n_out, kOne ? vaddq_f32(acc[t], off[t]) : acc[t]);
}

template <bool kOne>
void mm_q5x4(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const size_t gblock = 4 * static_cast<size_t>(type_traits(W.type).type_size);
  const auto* base = static_cast<const uint8_t*>(W.data);
  const int64_t chunk = X.n_tok > 1 ? std::max<int64_t>(4, static_cast<int64_t>(65536 / rb) / 4 * 4) : o1 - o0;
  for (int64_t c0 = o0; c0 < o1; c0 += chunk) {
    const int64_t c1 = std::min(o1, c0 + chunk);
    for (int64_t t0 = 0; t0 < X.n_tok;) {
      const int64_t left = X.n_tok - t0;
      const int nt = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
      const int8_t* xq = X.q.data() + t0 * n_in;
      const float* xd = X.d.data() + t0 * nb;
      const float* xs = X.sx.data() + t0 * nb;
      const int32_t* s16 = X.s16.data() + 2 * t0 * nb;
      for (int64_t o = c0; o < c1; o += 4) {
        const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
        float* y = Y + t0 * n_out + o;
        switch (nt) {
          case 8: q5_tile<kOne, 8>(grp, gblock, nb, n_in, xq, xd, xs, s16, y, n_out); break;
          case 4: q5_tile<kOne, 4>(grp, gblock, nb, n_in, xq, xd, xs, s16, y, n_out); break;
          case 2: q5_tile<kOne, 2>(grp, gblock, nb, n_in, xq, xd, xs, s16, y, n_out); break;
          default: q5_tile<kOne, 1>(grp, gblock, nb, n_in, xq, xd, xs, s16, y, n_out); break;
        }
      }
      t0 += nt;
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
      int32x4_t s = vdupq_n_s32(0), s_lo = vdupq_n_s32(0);
      for (int i = 0; i < 8; i += 2) {
        if (i == 4) s_lo = s;  // elements 0..15 done
        // vcvtnq: round to nearest, ties to even (matches std::nearbyint in the default rounding mode).
        const float32x4_t f0 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(v[i], id))));
        const float32x4_t f1 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(v[i + 1], id))));
        const int32x4_t i0 = vcvtq_s32_f32(f0), i1 = vcvtq_s32_f32(f1);
        s = vaddq_s32(s, vaddq_s32(i0, i1));
        const int16x8_t h = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
        vst1_s8(q + 4 * i, vmovn_s16(h));
      }
      const int32_t sum = vaddvq_s32(s), sum_lo = vaddvq_s32(s_lo);
      out->s16[static_cast<size_t>(2 * (t * nb + b))] = sum_lo;
      out->s16[static_cast<size_t>(2 * (t * nb + b) + 1)] = sum - sum_lo;
      out->d[static_cast<size_t>(t * nb + b)] = d;
      out->sx[static_cast<size_t>(t * nb + b)] = d * static_cast<float>(sum);
    }
  }
}

void quantize_act_k(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out) {
  const int64_t n_sb = n_in / 256;
  const float32x4_t lo_clamp = vdupq_n_f32(-127.0f), hi_clamp = vdupq_n_f32(127.0f);
  for (int64_t t = 0; t < n_tok; ++t) {
    for (int64_t s = 0; s < n_sb; ++s) {
      const float* x = X + t * n_in + s * 256;
      float32x4_t mx = vdupq_n_f32(0.0f);
      for (int i = 0; i < 64; ++i) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + 4 * i)));
      const float d = vmaxvq_f32(mx) / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      int8_t* q = out->qk.data() + t * n_in + s * 256;
      int32_t* s16 = out->sk16.data() + t * (n_in / 16) + s * 16;
      for (int g = 0; g < 16; ++g) {
        int32x4_t sum = vdupq_n_s32(0);
        for (int i = 0; i < 4; i += 2) {
          const float* p = x + 16 * g + 4 * i;
          const float32x4_t f0 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(vld1q_f32(p), id))));
          const float32x4_t f1 = vminq_f32(hi_clamp, vmaxq_f32(lo_clamp, vrndnq_f32(vmulq_n_f32(vld1q_f32(p + 4), id))));
          const int32x4_t i0 = vcvtq_s32_f32(f0), i1 = vcvtq_s32_f32(f1);
          sum = vaddq_s32(sum, vaddq_s32(i0, i1));
          vst1_s8(q + 16 * g + 4 * i, vmovn_s16(vcombine_s16(vmovn_s32(i0), vmovn_s32(i1))));
        }
        s16[g] = vaddvq_s32(sum);
      }
      out->dk[static_cast<size_t>(t * n_sb + s)] = d;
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
    case DType::Q4_0x4: mm_packed<DType::Q4_0x4>(W, X, Y, o0, o1); return true;
    case DType::Q4_1x4: mm_packed<DType::Q4_1x4>(W, X, Y, o0, o1); return true;
    case DType::Q8_0x4: mm_packed<DType::Q8_0x4>(W, X, Y, o0, o1); return true;
    case DType::Q6_Kx4:
      if (X.has_k()) mm_q6kx4(W, X, Y, o0, o1);
      else mm_q6kx4_act32(W, X, Y, o0, o1);
      return true;
    case DType::Q4_Kx4: mm_qkx4<false>(W, X, Y, o0, o1); return true;
    case DType::Q5_Kx4: mm_qkx4<true>(W, X, Y, o0, o1); return true;
    case DType::Q5_0x4: mm_q5x4<false>(W, X, Y, o0, o1); return true;
    case DType::Q5_1x4: mm_q5x4<true>(W, X, Y, o0, o1); return true;
    default: return false;
  }
}

}  // namespace neon
}  // namespace fast
}  // namespace mie
