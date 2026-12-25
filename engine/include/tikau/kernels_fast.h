// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fast quantized matmul: weights stay in their GGUF block format (read straight from the memory-mapped file,
// never copied), activations are quantized to 8 bits in blocks of 32, and the inner products are integer.
//
// Determinism contract: the portable (Scalar) and the NEON dotprod (NeonDotprod) implementations return
// bit-identical results. Integer block sums are exact, and the float steps are done in the same order with
// no fused multiply-add (the build uses -ffp-contract=off). That keeps "phone output == desktop output" a
// valid test for the fast path, as it is for the reference path.
//
// Per 32-element block, every weight format is reduced to: int8 q[32], integer multipliers m0 (elements
// 0-15) and m1 (16-31), a float scale d and an optional float offset m. The integer products are summed
// into 4 lanes the way NEON sdot does it: lane i covers elements 4i..4i+3 and 16+4i..16+4i+3, so
//     lane[i] = m0 * dot(q[4i:4i+4], xq[4i:4i+4]) + m1 * dot(q[16+4i:16+4i+4], xq[16+4i:16+4i+4])
// Each row keeps 4 float lane accumulators, acc[i] = acc[i] + float(lane[i]) * (d * dx), plus one offset
// accumulator off = off + m * sx, where dx is the activation block scale and sx = dx * sum(xq).
// The result is ((acc[0] + acc[1]) + (acc[2] + acc[3])) + off.
#include <cstdint>
#include <vector>

#include "tikau/tensor.h"
#include "tikau/threadpool.h"

namespace tikau {
namespace fast {

enum class Isa { Scalar, NeonDotprod };

// Best implementation available on this CPU.
Isa detect_isa();
const char* isa_name(Isa isa);

// Activations quantized to int8, blocks of 32 along n_in, one float scale per block.
struct QuantAct {
  int64_t n_in = 0;
  int64_t n_tok = 0;
  std::vector<int8_t> q;  // [n_tok][n_in]
  std::vector<float> d;   // [n_tok][n_in / 32]   block scale
  std::vector<float> sx;  // [n_tok][n_in / 32]   d * sum(q), used by formats with an offset
  std::vector<int32_t> s16;  // [n_tok][n_in / 16] sum(q) over each 16 elements (Q5_0x4's -16 offset)

  // The same q, d and sx again for whole tiles of 8 tokens, interleaved so that the packed kernels read one stream:
  // per tile and block, 8 groups of [8 tokens][4 elements], and the 8 tokens' scales side by side. Made by
  // interleave_act; empty when there are fewer than 8 tokens or no such reader. qk8 is the same for qk.
  std::vector<int8_t> q8;  // [n_tok / 8][n_in / 4][8][4]
  std::vector<int8_t> qk8;
  std::vector<float> d8;   // [n_tok / 8][n_in / 32][8]
  std::vector<float> sx8;  // [n_tok / 8][n_in / 32][8]

  // Second quantization with one scale per 256 elements (like ggml's Q8_K), made on demand by quantize_act_k
  // (n_in % 256 == 0); quantize_act invalidates it. The packed K-quant kernels (Q4_Kx4, Q5_Kx4, Q6_Kx4) use it: with one activation scale per
  // super-block, the 8 sub-block products combine exactly in integers and only one float step per 256 elements
  // remains. Quantization: dk = amax / 127, qk = clamp(nearbyint(x / dk), -127, 127).
  bool k_valid = false;
  std::vector<int8_t> qk;     // [n_tok][n_in]
  std::vector<float> dk;      // [n_tok][n_in / 256]
  std::vector<int32_t> sk16;  // [n_tok][n_in / 16]  sum(qk) over each 16 elements
  // [n_tok][n_in / 256][16]: per super-block, the 8 sub-block sums b_j = sum(qk) over 32 elements, split as
  // b_j = 128 * kb[8 + j] + kb[j] with kb[j] in [0, 127] (so both fit int8 and the min term is a dot product).
  std::vector<int8_t> kb;
  bool has_k() const { return k_valid; }
};

// Packed K-quant types that can use QuantAct's per-256 quantization (faster), and those that require it.
// Q6_Kx4 falls back to the per-32 activations when no per-256 quantization was made; the model does that for
// the output layer, whose logits are the most sensitive to activation rounding.
inline bool uses_k_act(DType t) { return t == DType::Q4_Kx4 || t == DType::Q5_Kx4 || t == DType::Q6_Kx4; }
inline bool needs_k_act(DType t) { return t == DType::Q4_Kx4 || t == DType::Q5_Kx4; }
// Packed types whose NEON kernels read the interleaved activations when there are any: q8, or qk8 for K-quants.
inline bool uses_interleaved(DType t) {
  return t == DType::Q4_0x4 || t == DType::Q4_1x4 || t == DType::Q8_0x4 || t == DType::Q5_0x4 ||
         t == DType::Q5_1x4 || uses_k_act(t);
}

// Weights taken at a time when there are several tokens: every token tile runs over one chunk before the next, so the
// weights come from DRAM once and the activations once per chunk. With 128 or more tokens the activations of a wide
// matrix no longer fit the second-level cache either, so the faster interleaved kernel wants larger chunks.
// (Measured on the G54, Qwen2.5-1.5B Q4_0, prompt of 128 on 2 A78: 34.3 / 35.6 / 35.8 tok/s with 64 / 128 / 256 KB.)
inline int64_t chunk_bytes(const QuantAct& X) { return X.q8.empty() && X.qk8.empty() ? 65536 : 262144; }

// Weight types the quantized matmul handles (n_in must also be a multiple of 32, or of 256 for K-quants).
bool supported(DType t);

// X is [n_tok][n_in] float, n_in % 32 == 0.
// With a pool, this and the next two split the tokens between its threads (same results).
void quantize_act(const float* X, int64_t n_tok, int64_t n_in, QuantAct* out, Isa isa, ThreadPool* pool = nullptr);
// Add the interleaved copy (q8, d8, sx8; or qk8 if the per-256 activations are there) that the kernels for weights of
// type w read: same results, faster prompts. Does nothing if it is there already, if w has no such kernel, without NEON
// or for fewer than 8 tokens. Call it after quantize_act_k.
void interleave_act(DType w, QuantAct* a, Isa isa, ThreadPool* pool = nullptr);
// Add the per-256 quantization of the same X (same n_tok, n_in as the last quantize_act; n_in % 256 == 0).
void quantize_act_k(const float* X, QuantAct* out, Isa isa, ThreadPool* pool = nullptr);

// Y[t][o] = sum_i W[o][i] * X[t][i], for rows o in [o0, o1). Y is [n_tok][W.ne[1]].
void matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1, Isa isa);

// The whole matmul, rows split across the pool. Returns false if W's type is not supported.
// Whether work for n_tok tokens is dealt out in chunks from a shared counter (prompt) rather than split evenly
// (one-token decode). TIKAU_SPLIT=static / TIKAU_SPLIT=dynamic force one scheme, for comparisons.
bool dynamic_split(int64_t n_tok);

bool matmul(const Tensor& W, const QuantAct& X, float* Y, ThreadPool& pool, Isa isa);

// Rows per thread are rounded to this, so each thread works on whole row groups.
constexpr int64_t kRowGroup = 4;
// Tokens processed per pass over the weights during prefill.
constexpr int64_t kTokTile = 16;

}  // namespace fast
}  // namespace tikau
