// Portable implementation of the fast quantized matmul, and dispatch to the NEON one. The scalar code here is
// the definition: kernels_neon.cpp must produce bit-identical results (see kernels_fast.h).
#include "mie/kernels_fast.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "mie/kernels_ref.h"

#if defined(MIE_HAVE_NEON_DOTPROD)
#include "kernels_neon.h"
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#endif
#endif

namespace mie {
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

void quantize_act_scalar(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out) {
  const int64_t nb = n_in / QK;
  for (int64_t t = 0; t < n_tok; ++t) {
    for (int64_t b = 0; b < nb; ++b) {
      const float* x = X + t * n_in + b * QK;
      float amax = 0.0f;
      for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(x[j]));
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      int8_t* q = out->q.data() + t * n_in + b * QK;
      int32_t sum = 0;
      for (int j = 0; j < QK; ++j) {
        float v = std::nearbyint(x[j] * id);  // round half to even, like NEON vcvtnq
        v = std::min(127.0f, std::max(-127.0f, v));
        q[j] = static_cast<int8_t>(v);
        sum += q[j];
      }
      out->d[static_cast<size_t>(t * nb + b)] = d;
      out->sx[static_cast<size_t>(t * nb + b)] = d * static_cast<float>(sum);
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

}  // namespace

Isa detect_isa() {
  if (const char* e = std::getenv("MIE_ISA")) {
    if (std::strcmp(e, "scalar") == 0) return Isa::Scalar;
  }
#if defined(MIE_HAVE_NEON_DOTPROD)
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
      return true;
    default:
      return false;
  }
}

void quantize_act(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out, Isa isa) {
  const int64_t nb = n_in / QK;
  out->n_in = n_in;
  out->n_tok = n_tok;
  out->q.resize(static_cast<size_t>(n_tok * n_in));
  out->d.resize(static_cast<size_t>(n_tok * nb));
  out->sx.resize(static_cast<size_t>(n_tok * nb));
#if defined(MIE_HAVE_NEON_DOTPROD)
  if (isa == Isa::NeonDotprod) {
    neon::quantize_act(X, n_tok, n_in, out);
    return;
  }
#endif
  (void)isa;
  quantize_act_scalar(X, n_tok, n_in, out);
}

void matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1, Isa isa) {
#if defined(MIE_HAVE_NEON_DOTPROD)
  if (isa == Isa::NeonDotprod && neon::matmul_rows(W, X, Y, o0, o1)) return;
#endif
  (void)isa;
  matmul_rows_scalar(W, X, Y, o0, o1);
}

bool matmul(const Tensor& W, const QuantAct& X, float* Y, ThreadPool& pool, Isa isa) {
  if (!supported(W.type) || W.ne[0] != X.n_in) return false;
  const int64_t blk = (W.type == DType::Q4_K || W.type == DType::Q5_K || W.type == DType::Q6_K) ? QK_K : QK;
  if (W.ne[0] % blk != 0) return false;
  const int64_t n_out = W.ne[1];
  const int64_t groups = (n_out + kRowGroup - 1) / kRowGroup;
  pool.run([&](int tid, int nth) {
    const int64_t g0 = groups * tid / nth, g1 = groups * (tid + 1) / nth;
    const int64_t o0 = g0 * kRowGroup, o1 = std::min(n_out, g1 * kRowGroup);
    if (o0 < o1) matmul_rows(W, X, Y, o0, o1, isa);
  });
  return true;
}

}  // namespace fast
}  // namespace mie
