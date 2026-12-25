// Portable implementation of the fast quantized matmul, and dispatch to the NEON one. The scalar code here is
// the definition: kernels_neon.cpp must produce bit-identical results (see kernels_fast.h).
#include "tikau/kernels_fast.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "tikau/kernels_ref.h"

#if defined(TIKAU_HAVE_NEON_DOTPROD)
#include "kernels_neon.h"
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#endif
#endif

namespace tikau {
namespace fast {

namespace {

constexpr int64_t QK = 32;
constexpr int64_t QK_K = 256;

inline float h2f(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return ref::fp16_to_fp32(v);
}

// ggml get_scale_min_k4: the j-th 6-bit scale and min of a Q4_K/Q5_K super-block.
inline void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

struct Blk {
  int8_t q[QK];
  int32_t m0 = 1, m1 = 1;
  float d = 0.0f, m = 0.0f;
};

bool has_offset(DType t) {
  return t == DType::Q4_1 || t == DType::Q5_1 || t == DType::Q4_K || t == DType::Q5_K;
}

// Unpack the b-th 32-element block of a row.
void unpack(DType t, const uint8_t* row, int64_t b, Blk* k) {
  switch (t) {
    case DType::Q8_0: {
      const uint8_t* p = row + b * 34;
      k->d = h2f(p);
      std::memcpy(k->q, p + 2, QK);
      break;
    }
    case DType::Q4_0:
    case DType::Q4_1: {
      const bool o = t == DType::Q4_1;
      const uint8_t* p = row + b * (o ? 20 : 18);
      k->d = h2f(p);
      if (o) k->m = h2f(p + 2);
      const uint8_t* qs = p + (o ? 4 : 2);
      const int off = o ? 0 : 8;
      for (int j = 0; j < 16; ++j) {
        k->q[j] = static_cast<int8_t>((qs[j] & 0x0F) - off);
        k->q[j + 16] = static_cast<int8_t>((qs[j] >> 4) - off);
      }
      break;
    }
    case DType::Q5_0:
    case DType::Q5_1: {
      const bool o = t == DType::Q5_1;
      const uint8_t* p = row + b * (o ? 24 : 22);
      k->d = h2f(p);
      if (o) k->m = h2f(p + 2);
      const uint8_t* qh = p + (o ? 4 : 2);
      const uint8_t* qs = qh + 4;
      const int off = o ? 0 : 16;
      for (int j = 0; j < 16; ++j) {
        const int h0 = (qh[j / 8] >> (j % 8)) & 1;
        const int h1 = (qh[2 + j / 8] >> (j % 8)) & 1;
        k->q[j] = static_cast<int8_t>(((qs[j] & 0x0F) | (h0 << 4)) - off);
        k->q[j + 16] = static_cast<int8_t>(((qs[j] >> 4) | (h1 << 4)) - off);
      }
      break;
    }
    case DType::Q4_K:
    case DType::Q5_K: {
      const bool five = t == DType::Q5_K;
      const int64_t sb = b / 8;
      const int j = static_cast<int>(b % 8);
      const uint8_t* p = row + sb * (five ? 176 : 144);
      int sc, mn;
      scale_min_k4(j, p + 4, &sc, &mn);
      k->d = h2f(p) * static_cast<float>(sc);
      k->m = -(h2f(p + 2) * static_cast<float>(mn));
      const uint8_t* ql = p + (five ? 48 : 16) + (j / 2) * 32;
      const uint8_t* qh = p + 16;
      for (int l = 0; l < QK; ++l) {
        int v = (j % 2 == 0) ? (ql[l] & 0x0F) : (ql[l] >> 4);
        if (five && ((qh[l] >> j) & 1)) v += 16;
        k->q[l] = static_cast<int8_t>(v);
      }
      break;
    }
    case DType::Q6_K: {
      const int64_t sb = b / 8;
      const int j = static_cast<int>(b % 8), h = j / 4, g = j % 4;
      const uint8_t* p = row + sb * 210;
      const uint8_t* ql = p + 64 * h + (g & 1) * 32;
      const uint8_t* qh = p + 128 + 32 * h;
      const auto* sc = reinterpret_cast<const int8_t*>(p + 192 + 8 * h + 2 * g);
      k->d = h2f(p + 208);
      k->m0 = sc[0];
      k->m1 = sc[1];
      for (int l = 0; l < QK; ++l) {
        const int nib = (g >= 2) ? (ql[l] >> 4) : (ql[l] & 0x0F);
        const int hb = (qh[l] >> (2 * g)) & 3;
        k->q[l] = static_cast<int8_t>((nib | (hb << 4)) - 32);
      }
      break;
    }
    default:
      break;
  }
}

constexpr int64_t kTokenStep = 4;  // tokens a thread quantizes at a time

void quantize_act_scalar(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out) {
  const int64_t nb = n_in / QK;
  for (int64_t t = t0; t < t1; ++t) {
    for (int64_t b = 0; b < nb; ++b) {
      const float* x = X + t * n_in + b * QK;
      float amax = 0.0f;
      for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(x[j]));
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      int8_t* q = out->q.data() + t * n_in + b * QK;
      int32_t sum = 0, sum_lo = 0;
      for (int j = 0; j < QK; ++j) {
        float v = std::nearbyint(x[j] * id);  // round half to even, like NEON vrndnq
        v = std::min(127.0f, std::max(-127.0f, v));
        q[j] = static_cast<int8_t>(v);
        sum += q[j];
        if (j < 16) sum_lo += q[j];
      }
      out->s16[static_cast<size_t>(2 * (t * nb + b))] = sum_lo;
      out->s16[static_cast<size_t>(2 * (t * nb + b) + 1)] = sum - sum_lo;
      out->d[static_cast<size_t>(t * nb + b)] = d;
      out->sx[static_cast<size_t>(t * nb + b)] = d * static_cast<float>(sum);
    }
  }
}

// Per-256 quantization for the packed K-quant kernels (same rounding as above, one scale per 256 elements).
void quantize_act_k_scalar(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out) {
  const int64_t n_sb = n_in / QK_K;
  for (int64_t t = t0; t < t1; ++t) {
    for (int64_t s = 0; s < n_sb; ++s) {
      const float* x = X + t * n_in + s * QK_K;
      float amax = 0.0f;
      for (int j = 0; j < QK_K; ++j) amax = std::max(amax, std::fabs(x[j]));
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      int8_t* q = out->qk.data() + t * n_in + s * QK_K;
      int32_t* s16 = out->sk16.data() + t * (n_in / 16) + s * 16;
      for (int g = 0; g < 16; ++g) {
        int32_t sum = 0;
        for (int j = 16 * g; j < 16 * g + 16; ++j) {
          float v = std::nearbyint(x[j] * id);
          v = std::min(127.0f, std::max(-127.0f, v));
          q[j] = static_cast<int8_t>(v);
          sum += q[j];
        }
        s16[g] = sum;
      }
      out->dk[static_cast<size_t>(t * n_sb + s)] = d;
    }
  }
}

void matmul_rows_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const bool off = has_offset(W.type);
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  Blk k;
  for (int64_t o = o0; o < o1; ++o) {
    const uint8_t* row = base + static_cast<size_t>(o) * rb;
    for (int64_t t = 0; t < X.n_tok; ++t) {
      const int8_t* xq = X.q.data() + t * n_in;
      const float* xd = X.d.data() + t * nb;
      const float* xs = X.sx.data() + t * nb;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc_off = 0.0f;
      for (int64_t b = 0; b < nb; ++b) {
        unpack(W.type, row, b, &k);
        const int8_t* x = xq + b * QK;
        const float dd = k.d * xd[b];
        for (int i = 0; i < 4; ++i) {
          int32_t s0 = 0, s1 = 0;
          for (int j = 4 * i; j < 4 * i + 4; ++j) {
            s0 += k.q[j] * x[j];
            s1 += k.q[16 + j] * x[16 + j];
          }
          const int32_t lane = k.m0 * s0 + k.m1 * s1;
          acc[i] = acc[i] + static_cast<float>(lane) * dd;
        }
        if (off) acc_off = acc_off + k.m * xs[b];
      }
      Y[t * n_out + o] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + acc_off;
    }
  }
}

// Packed types (see tikau/pack.h): each output row is accumulated block by block,
//   acc = acc + float(dot(q, xq)) * (d * dx)        [and off = off + m * sx;  y = acc + off]
// The NEON kernel computes the same thing with one lane per row.
//
// Packed K-quants use the per-256 activations (QuantAct::qk, dk, sk16); per super-block s and row, all exact
// integers until the last step:
// Q4_Kx4 / Q5_Kx4, with q the unsigned 4/5-bit values and sc_j, mn_j the 6-bit scale and min of sub-block j:
//   isum = sum_j sc_j * dot(q_j, qk_j)      imin = sum_j mn_j * sum(qk_j)
//   acc = acc + float(isum) * (d * dk)      off = off + float(imin) * (dmin * dk)      y = acc - off
// Q6_Kx4, with q the unsigned 6-bit values and sc_g the int8 scale of 16-element group g:
//   isum = sum_g sc_g * (dot(q_g, qk_g) - 32 * sum(qk_g))
//   acc = acc + float(isum) * (d * dk)                                                 y = acc
void matmul_rows_q6kx4_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], n_sb = n_in / QK_K;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t o = o0; o < o1; ++o) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int r = static_cast<int>(o % 4);
    for (int64_t t = 0; t < X.n_tok; ++t) {
      float acc = 0.0f;
      for (int64_t s = 0; s < n_sb; ++s) {
        const uint8_t* sb = grp + static_cast<size_t>(s) * 840;
        const int8_t* xs = X.qk.data() + t * n_in + s * QK_K;
        const int32_t* s16 = X.sk16.data() + t * (n_in / 16) + s * 16;
        int32_t isum = 0;
        for (int j = 0; j < 8; ++j) {
          const uint8_t* v = sb + 72 + 96 * j;
          const int8_t* x = xs + 32 * j;
          int32_t dot[2] = {0, 0};
          for (int G = 0; G < 8; ++G)
            for (int k = 0; k < 4; ++k) {
              const int lo = G < 4 ? (v[16 * G + 4 * r + k] & 15) : (v[16 * (G - 4) + 4 * r + k] >> 4);
              const int hb = (v[64 + 16 * (G / 4) + 4 * r + k] >> (2 * (G % 4))) & 3;
              const int e = G < 4 ? 4 * G + k : 16 + 4 * (G - 4) + k;
              dot[G / 4] += (lo | hb << 4) * x[e];
            }
          for (int h = 0; h < 2; ++h) {
            const int32_t sc = static_cast<int8_t>(sb[8 + (2 * j + h) * 4 + r]);
            isum += sc * (dot[h] - 32 * s16[2 * j + h]);
          }
        }
        acc = acc + static_cast<float>(isum) * (h2f(sb + 2 * r) * X.dk[static_cast<size_t>(t * n_sb + s)]);
      }
      Y[t * n_out + o] = acc;
    }
  }
}

// Q6_Kx4 with the per-32 activations (used when no per-256 quantization was made, e.g. for the output layer,
// whose logits are the most sensitive to activation rounding): per 32-element sub-block j, with q the unsigned 6-bit values,
//   is  = sc0 * (dot(q[0:16], xq[0:16]) - 32 * s16[0]) + sc1 * (dot(q[16:32], xq[16:32]) - 32 * s16[1])
//   acc = acc + float(is) * (d * dx)
void matmul_rows_q6kx4_act32_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t o = o0; o < o1; ++o) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int r = static_cast<int>(o % 4);
    for (int64_t t = 0; t < X.n_tok; ++t) {
      const int8_t* xq = X.q.data() + t * n_in;
      float acc = 0.0f;
      for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* sb = grp + static_cast<size_t>(b / 8) * 840;
        const int j = static_cast<int>(b % 8);
        const uint8_t* v = sb + 72 + 96 * j;
        const int8_t* x = xq + b * QK;
        int32_t dot[2] = {0, 0};
        for (int G = 0; G < 8; ++G)
          for (int k = 0; k < 4; ++k) {
            const int lo = G < 4 ? (v[16 * G + 4 * r + k] & 15) : (v[16 * (G - 4) + 4 * r + k] >> 4);
            const int hb = (v[64 + 16 * (G / 4) + 4 * r + k] >> (2 * (G % 4))) & 3;
            const int e = G < 4 ? 4 * G + k : 16 + 4 * (G - 4) + k;
            dot[G / 4] += (lo | hb << 4) * x[e];
          }
        const int32_t* s16 = X.s16.data() + 2 * (t * nb + b);
        const int32_t sc0 = static_cast<int8_t>(sb[8 + (2 * j) * 4 + r]);
        const int32_t sc1 = static_cast<int8_t>(sb[8 + (2 * j + 1) * 4 + r]);
        const int32_t is = sc0 * (dot[0] - 32 * s16[0]) + sc1 * (dot[1] - 32 * s16[1]);
        acc = acc + static_cast<float>(is) * (h2f(sb + 2 * r) * X.d[static_cast<size_t>(t * nb + b)]);
      }
      Y[t * n_out + o] = acc;
    }
  }
}

void matmul_rows_qkx4_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const bool five = W.type == DType::Q5_Kx4;
  const int64_t n_in = W.ne[0], n_out = W.ne[1], n_sb = n_in / QK_K;
  const size_t rb = W.row_bytes(), sbb = 4 * static_cast<size_t>(type_traits(W.type).type_size);
  const size_t pair = five ? 160 : 128;
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t o = o0; o < o1; ++o) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int r = static_cast<int>(o % 4);
    for (int64_t t = 0; t < X.n_tok; ++t) {
      float acc = 0.0f, off = 0.0f;
      for (int64_t s = 0; s < n_sb; ++s) {
        const uint8_t* sb = grp + static_cast<size_t>(s) * sbb;
        const int8_t* xs = X.qk.data() + t * n_in + s * QK_K;
        const int32_t* s16 = X.sk16.data() + t * (n_in / 16) + s * 16;
        uint8_t scales[12];
        for (int i = 0; i < 12; ++i) scales[i] = sb[16 + 4 * i + r];
        int32_t isum = 0, imin = 0;
        for (int j = 0; j < 8; ++j) {
          int sc, mn;
          scale_min_k4(j, scales, &sc, &mn);
          const uint8_t* v = sb + 64 + static_cast<size_t>(j / 2) * pair;
          const int8_t* x = xs + 32 * j;
          int32_t dot = 0;
          for (int G = 0; G < 8; ++G)
            for (int k = 0; k < 4; ++k) {
              const uint8_t byte = v[16 * G + 4 * r + k];
              int q = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
              if (five) q |= ((v[128 + 16 * (j % 2) + 4 * r + k] >> G) & 1) << 4;
              dot += q * x[4 * G + k];
            }
          isum += sc * dot;
          imin += mn * (s16[2 * j] + s16[2 * j + 1]);
        }
        const float dk = X.dk[static_cast<size_t>(t * n_sb + s)];
        acc = acc + static_cast<float>(isum) * (h2f(sb + 2 * r) * dk);
        off = off + static_cast<float>(imin) * (h2f(sb + 8 + 2 * r) * dk);
      }
      Y[t * n_out + o] = acc - off;
    }
  }
}

// Q5_0x4 / Q5_1x4 (layout in pack.cpp), with q the unsigned 5-bit values:
//   is  = dot(q, xq) - 16 * sum(xq)    [Q5_0; Q5_1 has no -16]    acc = acc + float(is) * (d * dx)
//   off = off + m * sx  [Q5_1]                                     y = acc (+ off)
void matmul_rows_q5x4_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  const bool one = W.type == DType::Q5_1x4;
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes(), gblock = 4 * static_cast<size_t>(type_traits(W.type).type_size);
  const size_t vo = one ? 16 : 8;
  const auto* base = static_cast<const uint8_t*>(W.data);
  for (int64_t o = o0; o < o1; ++o) {
    const uint8_t* grp = base + static_cast<size_t>(o / 4) * 4 * rb;
    const int r = static_cast<int>(o % 4);
    for (int64_t t = 0; t < X.n_tok; ++t) {
      const int8_t* xq = X.q.data() + t * n_in;
      float acc = 0.0f, off = 0.0f;
      for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = grp + static_cast<size_t>(b) * gblock;
        const int8_t* x = xq + b * QK;
        int32_t is = 0;
        for (int G = 0; G < 8; ++G)
          for (int k = 0; k < 4; ++k) {
            const uint8_t byte = blk[vo + 16 * (G % 4) + 4 * r + k];
            const int q = (G < 4 ? (byte & 0x0F) : (byte >> 4)) | (((blk[vo + 64 + 4 * r + k] >> G) & 1) << 4);
            is += q * x[4 * G + k];
          }
        const size_t tb = static_cast<size_t>(t * nb + b);
        if (!one) is -= 16 * (X.s16[2 * tb] + X.s16[2 * tb + 1]);
        acc = acc + static_cast<float>(is) * (h2f(blk + 2 * r) * X.d[tb]);
        if (one) off = off + h2f(blk + 8 + 2 * r) * X.sx[tb];
      }
      Y[t * n_out + o] = one ? acc + off : acc;
    }
  }
}

void matmul_rows_packed_scalar(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1) {
  if (W.type == DType::Q5_0x4 || W.type == DType::Q5_1x4) {
    matmul_rows_q5x4_scalar(W, X, Y, o0, o1);
    return;
  }
  if (W.type == DType::Q6_Kx4) {
    if (X.has_k()) matmul_rows_q6kx4_scalar(W, X, Y, o0, o1);
    else matmul_rows_q6kx4_act32_scalar(W, X, Y, o0, o1);
    return;
  }
  if (W.type == DType::Q4_Kx4 || W.type == DType::Q5_Kx4) {
    matmul_rows_qkx4_scalar(W, X, Y, o0, o1);
    return;
  }
  const int64_t n_in = W.ne[0], n_out = W.ne[1], nb = n_in / QK;
  const size_t rb = W.row_bytes();
  const auto* base = static_cast<const uint8_t*>(W.data);
  const bool q8 = W.type == DType::Q8_0x4, q41 = W.type == DType::Q4_1x4;
  const size_t gblock = 4 * static_cast<size_t>(type_traits(W.type).type_size);
  const size_t hdr = q41 ? 16 : 8;
  for (int64_t o = o0; o < o1; ++o) {
    const int64_t g = o / 4;
    const int r = static_cast<int>(o % 4);
    const uint8_t* grp = base + static_cast<size_t>(g) * 4 * rb;
    for (int64_t t = 0; t < X.n_tok; ++t) {
      const int8_t* xq = X.q.data() + t * n_in;
      float acc = 0.0f, off = 0.0f;
      for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = grp + static_cast<size_t>(b) * gblock;
        const float d = h2f(blk + 2 * r);
        const uint8_t* v = blk + hdr;
        const int8_t* x = xq + b * QK;
        int32_t is = 0;
        for (int j = 0; j < 4; ++j)
          for (int k = 0; k < 4; ++k) {
            if (q8) {
              is += static_cast<int8_t>(v[j * 16 + 4 * r + k]) * x[4 * j + k];
              is += static_cast<int8_t>(v[(j + 4) * 16 + 4 * r + k]) * x[16 + 4 * j + k];
            } else {
              const uint8_t byte = v[j * 16 + 4 * r + k];
              const int lo = q41 ? (byte & 0x0F) : static_cast<int8_t>(static_cast<uint8_t>(byte << 4)) >> 4;
              const int hi = q41 ? (byte >> 4) : static_cast<int8_t>(byte) >> 4;
              is += lo * x[4 * j + k] + hi * x[16 + 4 * j + k];
            }
          }
        acc = acc + static_cast<float>(is) * (d * X.d[static_cast<size_t>(t * nb + b)]);
        if (q41) off = off + h2f(blk + 8 + 2 * r) * X.sx[static_cast<size_t>(t * nb + b)];
      }
      Y[t * n_out + o] = q41 ? acc + off : acc;
    }
  }
}

}  // namespace

Isa detect_isa() {
  if (const char* e = std::getenv("TIKAU_ISA")) {
    if (std::strcmp(e, "scalar") == 0) return Isa::Scalar;
  }
#if defined(TIKAU_HAVE_NEON_DOTPROD)
#if defined(__linux__) || defined(__ANDROID__)
  constexpr unsigned long kHwcapAsimdDp = 1ul << 20;  // HWCAP_ASIMDDP
  if (getauxval(AT_HWCAP) & kHwcapAsimdDp) return Isa::NeonDotprod;
#elif defined(__APPLE__)
  return Isa::NeonDotprod;  // every Apple arm64 core has dotprod
#endif
#endif
  return Isa::Scalar;
}

const char* isa_name(Isa isa) { return isa == Isa::NeonDotprod ? "neon-dotprod" : "scalar"; }

bool supported(DType t) {
  switch (t) {
    case DType::Q8_0:
    case DType::Q4_0:
    case DType::Q4_1:
    case DType::Q5_0:
    case DType::Q5_1:
    case DType::Q4_K:
    case DType::Q5_K:
    case DType::Q6_K:
    case DType::Q4_0x4:
    case DType::Q4_1x4:
    case DType::Q8_0x4:
    case DType::Q6_Kx4:
    case DType::Q4_Kx4:
    case DType::Q5_Kx4:
    case DType::Q5_0x4:
    case DType::Q5_1x4:
      return true;
    default:
      return false;
  }
}

void quantize_act(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out, Isa isa, ThreadPool* pool) {
  const int64_t nb = n_in / QK;
  out->n_in = n_in;
  out->n_tok = n_tok;
  out->q.resize(static_cast<size_t>(n_tok * n_in));
  out->d.resize(static_cast<size_t>(n_tok * nb));
  out->sx.resize(static_cast<size_t>(n_tok * nb));
  out->s16.resize(static_cast<size_t>(2 * n_tok * nb));
  out->k_valid = false;
  out->q8.clear();
  out->qk8.clear();
  parallel_ranges(pool, n_tok, kTokenStep, [&](int64_t t0, int64_t t1) {
#if defined(TIKAU_HAVE_NEON_DOTPROD)
    if (isa == Isa::NeonDotprod) {
      neon::quantize_act(X, t0, t1, n_in, out);
      return;
    }
#endif
    quantize_act_scalar(X, t0, t1, n_in, out);
  });
  (void)isa;
}

void interleave_act(DType w, QuantAct* a, Isa isa, ThreadPool* pool) {
#if defined(TIKAU_HAVE_NEON_DOTPROD)
  if (isa != Isa::NeonDotprod || a->n_tok < 8 || !uses_interleaved(w)) return;
  const int64_t tiles = a->n_tok / 8, n_in = a->n_in, nb = n_in / QK;
  if (uses_k_act(w)) {
    if (!a->has_k() || !a->qk8.empty()) return;
    a->qk8.resize(static_cast<size_t>(tiles * 8 * n_in));
    parallel_ranges(pool, tiles, 1, [&](int64_t k0, int64_t k1) {
      for (int64_t k = k0; k < k1; ++k) neon::interleave8(a->qk.data() + k * 8 * n_in, n_in, a->qk8.data() + k * 8 * n_in);
    });
    return;
  }
  if (!a->q8.empty()) return;
  a->q8.resize(static_cast<size_t>(tiles * 8 * n_in));
  a->d8.resize(static_cast<size_t>(tiles * 8 * nb));
  a->sx8.resize(a->d8.size());
  parallel_ranges(pool, tiles, 1, [&](int64_t k0, int64_t k1) {
    for (int64_t k = k0; k < k1; ++k) {
      neon::interleave8(a->q.data() + k * 8 * n_in, n_in, a->q8.data() + k * 8 * n_in);
      for (int64_t t = 0; t < 8; ++t)
        for (int64_t b = 0; b < nb; ++b) {
          a->d8[static_cast<size_t>((k * nb + b) * 8 + t)] = a->d[static_cast<size_t>((k * 8 + t) * nb + b)];
          a->sx8[static_cast<size_t>((k * nb + b) * 8 + t)] = a->sx[static_cast<size_t>((k * 8 + t) * nb + b)];
        }
    }
  });
#endif
  (void)w;
  (void)a;
  (void)isa;
  (void)pool;
}

void quantize_act_k(const float* X, QuantAct* out, Isa isa, ThreadPool* pool) {
  const int64_t n_tok = out->n_tok, n_in = out->n_in;
  if (n_in % QK_K != 0) return;
  out->qk.resize(static_cast<size_t>(n_tok * n_in));
  out->dk.resize(static_cast<size_t>(n_tok * (n_in / QK_K)));
  out->sk16.resize(static_cast<size_t>(n_tok * (n_in / 16)));
  out->k_valid = true;
  out->qk8.clear();
  out->kb.resize(static_cast<size_t>(n_tok * (n_in / QK_K) * 16));
  const int64_t n_sb = n_in / QK_K;
  parallel_ranges(pool, n_tok, kTokenStep, [&](int64_t t0, int64_t t1) {
#if defined(TIKAU_HAVE_NEON_DOTPROD)
    if (isa == Isa::NeonDotprod) neon::quantize_act_k(X, t0, t1, n_in, out);
    else
#endif
      quantize_act_k_scalar(X, t0, t1, n_in, out);
    // Sub-block sums b (|b| <= 32 * 127 < 2^12) split exactly into b = 128 * hi + lo, lo in [0, 127].
    const int32_t* s16 = out->sk16.data();
    for (size_t g = static_cast<size_t>(t0 * n_sb); g < static_cast<size_t>(t1 * n_sb); ++g) {
      for (int j = 0; j < 8; ++j) {
        const int32_t b = s16[16 * g + 2 * j] + s16[16 * g + 2 * j + 1];
        out->kb[16 * g + j] = static_cast<int8_t>(b & 127);
        out->kb[16 * g + 8 + j] = static_cast<int8_t>((b - (b & 127)) / 128);
      }
    }
  });
  (void)isa;
}

void matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1, Isa isa) {
#if defined(TIKAU_HAVE_NEON_DOTPROD)
  if (isa == Isa::NeonDotprod && neon::matmul_rows(W, X, Y, o0, o1)) return;
#endif
  (void)isa;
  if (packed_rows(W.type) > 1) matmul_rows_packed_scalar(W, X, Y, o0, o1);
  else matmul_rows_scalar(W, X, Y, o0, o1);
}

bool dynamic_split(int64_t n_tok) {
  static const int mode = [] {  // 0 auto, 1 static, 2 dynamic
    const char* e = std::getenv("TIKAU_SPLIT");
    if (e && std::strcmp(e, "static") == 0) return 1;
    if (e && std::strcmp(e, "dynamic") == 0) return 2;
    return 0;
  }();
  return mode == 2 || (mode == 0 && n_tok > 1);
}

bool matmul(const Tensor& W, const QuantAct& X, float* Y, ThreadPool& pool, Isa isa) {
  if (!supported(W.type) || W.ne[0] != X.n_in) return false;
  if (needs_k_act(W.type) && !X.has_k()) return false;  // caller did not make the per-256 activations
  const int64_t blk = type_traits(W.type).block_size;  // 32, or 256 for K-quants
  (void)QK_K;
  if (W.ne[0] % blk != 0) return false;
  const int64_t n_out = W.ne[1];
  const int64_t groups = (n_out + kRowGroup - 1) / kRowGroup;
  const int nth_run = pool.active();
  if (nth_run <= 1) {
    matmul_rows(W, X, Y, 0, n_out, isa);
    return true;
  }
  if (!dynamic_split(X.n_tok)) {
    pool.run([&](int tid, int nth) {
      const int64_t g0 = groups * tid / nth, g1 = groups * (tid + 1) / nth;
      const int64_t o0 = g0 * kRowGroup, o1 = std::min(n_out, g1 * kRowGroup);
      if (o0 < o1) matmul_rows(W, X, Y, o0, o1, isa);
    });
    return true;
  }
  // Prompt: threads take chunks of row groups from a shared counter, so a thread on a slower or busier core simply
  // does fewer chunks instead of holding the others up (an even split waits for the slowest thread). Rows are
  // independent, so the result is the same however they are dealt out. Chunks match the kernels' own weight
  // chunks (chunk_bytes). (Measured on the G54, Qwen2.5-0.5B: prompt +6% on 2 A78, +25% with one A78 busy, 2x on A78+A55.
  // For one-token decode the even split stays: one contiguous stream per thread keeps the prefetchers going, and
  // chunks lost 17% there.)
  const size_t rb = std::max<size_t>(1, W.row_bytes());
  const int64_t target = (X.n_tok > 1 ? chunk_bytes(X) : 16384) / static_cast<int64_t>(rb) / kRowGroup;
  const int64_t even = (groups + 4 * nth_run - 1) / (4 * nth_run);  // at least ~4 chunks per thread
  const int64_t chunk = std::max<int64_t>(1, std::min(target, even));
  std::atomic<int64_t> next{0};
  pool.run([&](int, int) {
    for (;;) {
      const int64_t g0 = next.fetch_add(chunk, std::memory_order_relaxed);
      if (g0 >= groups) break;
      const int64_t o0 = g0 * kRowGroup, o1 = std::min(n_out, (g0 + chunk) * kRowGroup);
      matmul_rows(W, X, Y, o0, o1, isa);
    }
  });
  return true;
}

}  // namespace fast
}  // namespace tikau
