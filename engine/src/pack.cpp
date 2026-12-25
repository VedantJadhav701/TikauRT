// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Parts follow the work of others: see THIRD_PARTY_NOTICES.md
#include "tikau/pack.h"

#include <cstring>
#include <vector>

#include "tikau/kernels_ref.h"

namespace tikau {

namespace {

struct Layout {
  size_t base_block;  // bytes per block of the base type
  size_t n_scales;    // fp16 values per row in the block header (d, or d and m)
  size_t n_quant;     // quant bytes per row per block
  uint8_t xor_mask;
};

bool layout_of(DType packed, Layout* l) {
  switch (packed) {
    case DType::Q4_0x4: *l = {18, 1, 16, 0x88}; return true;
    case DType::Q4_1x4: *l = {20, 2, 16, 0x00}; return true;
    case DType::Q8_0x4: *l = {34, 1, 32, 0x00}; return true;
    default: return false;
  }
}


// ---- Q6_Kx4 ------------------------------------------------------------------------------------------------
// Q6_K super-block (210 B): ql[128] | qh[64] | sc[16] int8 | d fp16. Element e (0..255): h = e / 128,
// g = (e % 128) / 32, l = e % 32; low 4 bits in ql[64h + (g & 1) * 32 + l] (high nibble if g >= 2), high 2 bits
// at bit 2g of qh[32h + l]; value d * sc[e / 16] * (q - 32).
inline int q6_get(const uint8_t* sb, int e) {
  const int h = e / 128, g = (e % 128) / 32, l = e % 32;
  const uint8_t ql = sb[64 * h + (g & 1) * 32 + l];
  const int nib = g >= 2 ? (ql >> 4) : (ql & 0x0F);
  return nib | (((sb[128 + 32 * h + l] >> (2 * g)) & 3) << 4);
}
inline void q6_put(uint8_t* sb, int e, int q) {
  const int h = e / 128, g = (e % 128) / 32, l = e % 32;
  uint8_t& ql = sb[64 * h + (g & 1) * 32 + l];
  ql = static_cast<uint8_t>(ql | (g >= 2 ? (q & 0x0F) << 4 : (q & 0x0F)));
  sb[128 + 32 * h + l] = static_cast<uint8_t>(sb[128 + 32 * h + l] | (((q >> 4) & 3) << (2 * g)));
}

// Packed super-block (840 B = 4 x 210): d[4] fp16 | sc[(2j + half) * 4 + r] int8 (64 B) | 8 sub-blocks of 96 B.
// Sub-block j (elements 32j..32j+31): V0..V3 then H0, H1, 16 B each, with x = 32j:
//   V_G[4r + k] = (q_r[x + 4G + k] & 15) | (q_r[x + 16 + 4G + k] & 15) << 4
//   H_a[4r + k] = sum over i of ((q_r[x + 16a + 4i + k] >> 4) & 3) << 2i
void pack_q6k_group(const uint8_t* src, size_t row_bytes, int64_t n_in, uint8_t* dst) {
  for (int64_t s = 0; s < n_in / 256; ++s) {
    uint8_t* out = dst + static_cast<size_t>(s) * 840;
    const uint8_t* sb[4];
    for (int r = 0; r < 4; ++r) sb[r] = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(s) * 210;
    for (int r = 0; r < 4; ++r) std::memcpy(out + 2 * r, sb[r] + 208, 2);
    for (int j = 0; j < 8; ++j)
      for (int half = 0; half < 2; ++half)
        for (int r = 0; r < 4; ++r) out[8 + (2 * j + half) * 4 + r] = sb[r][192 + 2 * j + half];
    for (int j = 0; j < 8; ++j) {
      uint8_t* v = out + 72 + 96 * j;
      for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) {
          for (int G = 0; G < 4; ++G)
            v[16 * G + 4 * r + k] = static_cast<uint8_t>((q6_get(sb[r], 32 * j + 4 * G + k) & 15) |
                                                         (q6_get(sb[r], 32 * j + 16 + 4 * G + k) & 15) << 4);
          for (int a = 0; a < 2; ++a) {
            int hb = 0;
            for (int i = 0; i < 4; ++i) hb |= ((q6_get(sb[r], 32 * j + 16 * a + 4 * i + k) >> 4) & 3) << (2 * i);
            v[64 + 16 * a + 4 * r + k] = static_cast<uint8_t>(hb);
          }
        }
    }
  }
}

void unpack_q6k_row(const uint8_t* grp, int r, int64_t n_in, uint8_t* dst) {
  for (int64_t s = 0; s < n_in / 256; ++s) {
    const uint8_t* in = grp + static_cast<size_t>(s) * 840;
    uint8_t* sb = dst + static_cast<size_t>(s) * 210;
    std::memset(sb, 0, 192);
    std::memcpy(sb + 208, in + 2 * r, 2);
    for (int j = 0; j < 8; ++j)
      for (int half = 0; half < 2; ++half) sb[192 + 2 * j + half] = in[8 + (2 * j + half) * 4 + r];
    for (int j = 0; j < 8; ++j) {
      const uint8_t* v = in + 72 + 96 * j;
      for (int k = 0; k < 4; ++k)
        for (int G = 0; G < 8; ++G) {
          const int lo = G < 4 ? (v[16 * G + 4 * r + k] & 15) : (v[16 * (G - 4) + 4 * r + k] >> 4);
          const int hb = (v[64 + 16 * (G / 4) + 4 * r + k] >> (2 * (G % 4))) & 3;
          q6_put(sb, 32 * j + (G < 4 ? 4 * G : 16 + 4 * (G - 4)) + k, lo | hb << 4);
        }
    }
  }
}

// ---- Q4_Kx4 / Q5_Kx4 -----------------------------------------------------------------------------------------
// Q4_K super-block (144 B): d fp16 | dmin fp16 | scales[12] (8 6-bit scales and mins) | qs[128].
// Q5_K (176 B): the same with qh[32] before qs. Sub-block j (elements 32j..32j+31) of pair p = j / 2 has its low
// 4 bits in qs[32p + l] (low nibble for even j, high for odd), its 5th bit (Q5_K) at bit j of qh[l].
// Packed super-block (4 x 144 or 4 x 176 B): d[4] | dmin[4] fp16 | scales[12 x 4] (byte i of row r at 4i + r)
// | 4 pairs. Pair p: V0..V7 (16 B each) then, for Q5_K, H0 and H1:
//   V_G[4r + k] = qs_r[32p + 4G + k]          (low nibble: sub-block 2p, high nibble: 2p + 1; element 4G + k)
//   H_a[4r + k] bit G = 5th bit of element 4G + k of sub-block 2p + a
// With the scale bytes interleaved, the 6-bit scales and mins of all 4 rows decode with a few vector ops.
size_t qk_pair_bytes(bool five) { return five ? 160 : 128; }

void pack_qk_group(bool five, const uint8_t* src, size_t row_bytes, int64_t n_in, uint8_t* dst) {
  const size_t sbb = five ? 176 : 144, qs_off = five ? 48 : 16;
  for (int64_t s = 0; s < n_in / 256; ++s) {
    uint8_t* out = dst + static_cast<size_t>(s) * 4 * sbb;
    for (int r = 0; r < 4; ++r) {
      const uint8_t* sb = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(s) * sbb;
      std::memcpy(out + 2 * r, sb, 2);
      std::memcpy(out + 8 + 2 * r, sb + 2, 2);
      for (int i = 0; i < 12; ++i) out[16 + 4 * i + r] = sb[4 + i];
      for (int p = 0; p < 4; ++p) {
        uint8_t* v = out + 64 + static_cast<size_t>(p) * qk_pair_bytes(five);
        for (int G = 0; G < 8; ++G)
          for (int k = 0; k < 4; ++k) v[16 * G + 4 * r + k] = sb[qs_off + 32 * p + 4 * G + k];
        if (five)
          for (int a = 0; a < 2; ++a)
            for (int k = 0; k < 4; ++k) {
              int h = 0;
              for (int G = 0; G < 8; ++G) h |= ((sb[16 + 4 * G + k] >> (2 * p + a)) & 1) << G;
              v[128 + 16 * a + 4 * r + k] = static_cast<uint8_t>(h);
            }
      }
    }
  }
}

void unpack_qk_row(bool five, const uint8_t* grp, int r, int64_t n_in, uint8_t* dst) {
  const size_t sbb = five ? 176 : 144, qs_off = five ? 48 : 16;
  for (int64_t s = 0; s < n_in / 256; ++s) {
    const uint8_t* in = grp + static_cast<size_t>(s) * 4 * sbb;
    uint8_t* sb = dst + static_cast<size_t>(s) * sbb;
    std::memcpy(sb, in + 2 * r, 2);
    std::memcpy(sb + 2, in + 8 + 2 * r, 2);
    for (int i = 0; i < 12; ++i) sb[4 + i] = in[16 + 4 * i + r];
    if (five) std::memset(sb + 16, 0, 32);
    for (int p = 0; p < 4; ++p) {
      const uint8_t* v = in + 64 + static_cast<size_t>(p) * qk_pair_bytes(five);
      for (int G = 0; G < 8; ++G)
        for (int k = 0; k < 4; ++k) sb[qs_off + 32 * p + 4 * G + k] = v[16 * G + 4 * r + k];
      if (five)
        for (int a = 0; a < 2; ++a)
          for (int k = 0; k < 4; ++k)
            for (int G = 0; G < 8; ++G)
              sb[16 + 4 * G + k] = static_cast<uint8_t>(sb[16 + 4 * G + k] |
                                                        (((v[128 + 16 * a + 4 * r + k] >> G) & 1) << (2 * p + a)));
    }
  }
}

// ---- Q5_0x4 / Q5_1x4 ------------------------------------------------------------------------------------------
// Q5_0 block (22 B): d fp16 | qh[4] (bit e = 5th bit of element e) | qs[16] (element l low nibble of qs[l],
// element 16 + l high nibble). Q5_1 (24 B): d | m | qh | qs. Value: d * ((nibble | bit << 4) - 16), or + m.
// Packed block (4 x 22 or 4 x 24 B): d[4] | (m[4]) fp16 | V0..V3 | H, 16 B each:
//   V_j[4r + k] = qs_r[4j + k]            (elements 4j + k and 16 + 4j + k)
//   H[4r + k] bit G = 5th bit of element 4G + k
inline int q5_hbit(const uint8_t* qh, int e) { return (qh[e / 8] >> (e % 8)) & 1; }

void pack_q5_group(bool one, const uint8_t* src, size_t row_bytes, int64_t n_in, uint8_t* dst) {
  const size_t bb = one ? 24 : 22, hdr = one ? 4 : 2;
  for (int64_t b = 0; b < n_in / 32; ++b) {
    uint8_t* out = dst + static_cast<size_t>(b) * 4 * bb;
    const size_t vo = one ? 16 : 8;
    for (int r = 0; r < 4; ++r) {
      const uint8_t* blk = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * bb;
      std::memcpy(out + 2 * r, blk, 2);
      if (one) std::memcpy(out + 8 + 2 * r, blk + 2, 2);
      const uint8_t* qh = blk + hdr;
      const uint8_t* qs = qh + 4;
      for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k) out[vo + 16 * j + 4 * r + k] = qs[4 * j + k];
      for (int k = 0; k < 4; ++k) {
        int h = 0;
        for (int G = 0; G < 8; ++G) h |= q5_hbit(qh, 4 * G + k) << G;
        out[vo + 64 + 4 * r + k] = static_cast<uint8_t>(h);
      }
    }
  }
}

void unpack_q5_row(bool one, const uint8_t* grp, int r, int64_t n_in, uint8_t* dst) {
  const size_t bb = one ? 24 : 22, hdr = one ? 4 : 2, vo = one ? 16 : 8;
  for (int64_t b = 0; b < n_in / 32; ++b) {
    const uint8_t* in = grp + static_cast<size_t>(b) * 4 * bb;
    uint8_t* blk = dst + static_cast<size_t>(b) * bb;
    std::memcpy(blk, in + 2 * r, 2);
    if (one) std::memcpy(blk + 2, in + 8 + 2 * r, 2);
    uint8_t* qh = blk + hdr;
    uint8_t* qs = qh + 4;
    std::memset(qh, 0, 4);
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) qs[4 * j + k] = in[vo + 16 * j + 4 * r + k];
    for (int k = 0; k < 4; ++k)
      for (int G = 0; G < 8; ++G) {
        const int e = 4 * G + k;
        qh[e / 8] = static_cast<uint8_t>(qh[e / 8] | (((in[vo + 64 + 4 * r + k] >> G) & 1) << (e % 8)));
      }
  }
}

}  // namespace

DType packed_type_for(DType base) {
  switch (base) {
    case DType::Q4_0: return DType::Q4_0x4;
    case DType::Q4_1: return DType::Q4_1x4;
    case DType::Q8_0: return DType::Q8_0x4;
    case DType::Q6_K: return DType::Q6_Kx4;
    case DType::Q4_K: return DType::Q4_Kx4;
    case DType::Q5_K: return DType::Q5_Kx4;
    case DType::Q5_0: return DType::Q5_0x4;
    case DType::Q5_1: return DType::Q5_1x4;
    default: return base;
  }
}

bool pack_group(DType packed, const uint8_t* src, size_t row_bytes, int64_t n_in, uint8_t* dst) {
  if (packed == DType::Q6_Kx4) {
    if (n_in % 256 != 0) return false;
    pack_q6k_group(src, row_bytes, n_in, dst);
    return true;
  }
  if (packed == DType::Q4_Kx4 || packed == DType::Q5_Kx4) {
    if (n_in % 256 != 0) return false;
    pack_qk_group(packed == DType::Q5_Kx4, src, row_bytes, n_in, dst);
    return true;
  }
  if (packed == DType::Q5_0x4 || packed == DType::Q5_1x4) {
    if (n_in % 32 != 0) return false;
    pack_q5_group(packed == DType::Q5_1x4, src, row_bytes, n_in, dst);
    return true;
  }
  Layout L;
  if (!layout_of(packed, &L) || n_in % 32 != 0) return false;
  const int64_t nb = n_in / 32;
  const size_t gblock = 4 * L.base_block;  // bytes of one packed block (4 rows)
  for (int64_t b = 0; b < nb; ++b) {
    uint8_t* out = dst + static_cast<size_t>(b) * gblock;
    // Header: scale s of row r at (s * 4 + r) * 2.
    for (int r = 0; r < 4; ++r) {
      const uint8_t* blk = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * L.base_block;
      for (size_t s = 0; s < L.n_scales; ++s) std::memcpy(out + (s * 4 + r) * 2, blk + s * 2, 2);
    }
    uint8_t* v = out + L.n_scales * 8;
    const size_t n_vec = L.n_quant / 4;  // 4 bytes per row per vector
    for (size_t j = 0; j < n_vec; ++j)
      for (int r = 0; r < 4; ++r) {
        const uint8_t* qs = src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * L.base_block + L.n_scales * 2;
        for (int k = 0; k < 4; ++k) v[j * 16 + static_cast<size_t>(r) * 4 + k] = qs[j * 4 + k] ^ L.xor_mask;
      }
  }
  return true;
}

bool unpack_row(const Tensor& W, int64_t o, uint8_t* dst) {
  const size_t rb = W.row_bytes();
  if (rb == 0 || o < 0 || o >= W.ne[1]) return false;
  const auto* base = static_cast<const uint8_t*>(W.data);
  if (W.type == DType::Q6_Kx4) {
    unpack_q6k_row(base + static_cast<size_t>(o / 4) * 4 * rb, static_cast<int>(o % 4), W.ne[0], dst);
    return true;
  }
  if (W.type == DType::Q4_Kx4 || W.type == DType::Q5_Kx4) {
    unpack_qk_row(W.type == DType::Q5_Kx4, base + static_cast<size_t>(o / 4) * 4 * rb, static_cast<int>(o % 4),
                  W.ne[0], dst);
    return true;
  }
  if (W.type == DType::Q5_0x4 || W.type == DType::Q5_1x4) {
    unpack_q5_row(W.type == DType::Q5_1x4, base + static_cast<size_t>(o / 4) * 4 * rb, static_cast<int>(o % 4),
                  W.ne[0], dst);
    return true;
  }
  Layout L;
  if (!layout_of(W.type, &L)) {
    std::memcpy(dst, base + static_cast<size_t>(o) * rb, rb);
    return true;
  }
  const int64_t nb = W.ne[0] / 32;
  const int64_t g = o / 4;
  const int r = static_cast<int>(o % 4);
  const uint8_t* grp = base + static_cast<size_t>(g) * 4 * rb;
  const size_t gblock = 4 * L.base_block;
  for (int64_t b = 0; b < nb; ++b) {
    const uint8_t* in = grp + static_cast<size_t>(b) * gblock;
    uint8_t* blk = dst + static_cast<size_t>(b) * L.base_block;
    for (size_t s = 0; s < L.n_scales; ++s) std::memcpy(blk + s * 2, in + (s * 4 + static_cast<size_t>(r)) * 2, 2);
    const uint8_t* v = in + L.n_scales * 8;
    uint8_t* qs = blk + L.n_scales * 2;
    for (size_t j = 0; j < L.n_quant / 4; ++j)
      for (int k = 0; k < 4; ++k) qs[j * 4 + k] = v[j * 16 + static_cast<size_t>(r) * 4 + k] ^ L.xor_mask;
  }
  return true;
}

bool dequantize_tensor_row(const Tensor& W, int64_t o, float* dst) {
  if (packed_rows(W.type) == 1) {
    const size_t rb = W.row_bytes();
    if (rb == 0) return false;
    return ref::dequantize_row(W.type, static_cast<const uint8_t*>(W.data) + static_cast<size_t>(o) * rb, dst, W.ne[0]);
  }
  std::vector<uint8_t> row(W.row_bytes());
  return unpack_row(W, o, row.data()) && ref::dequantize_row(base_type(W.type), row.data(), dst, W.ne[0]);
}

}  // namespace tikau
