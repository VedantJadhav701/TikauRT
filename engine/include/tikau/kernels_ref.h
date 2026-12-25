// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Reference (scalar, portable) kernels. These are the ground truth that every
// optimised NEON / GPU kernel is tested against. Clarity over speed.
#include <cstdint>

#include "tikau/tensor.h"

namespace tikau {
namespace ref {

// IEEE half <-> float, round-to-nearest-even.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

// GGML-compatible block quantization (32 elements per block). n % 32 == 0.
void quantize_row_q8_0(const float* x, void* dst, int64_t n);
void quantize_row_q4_0(const float* x, void* dst, int64_t n);

// Dequantize one row of n elements. Supports F32, F16, Q8_0, Q4_0.
// Returns false for unsupported types.
bool dequantize_row(DType type, const void* src, float* dst, int64_t n);

// Y[t][o] = sum_i W[o][i] * X[t][i]
// W is row-major [n_out][n_in] (GGUF: ne[0] = n_in, ne[1] = n_out).
void matmul_f32(const float* W, const float* X, float* Y, int64_t n_in, int64_t n_out, int64_t n_tok);

// Same, for a weight tensor of any supported type. scratch must hold W.ne[0] floats.
// Returns false for unsupported types.
bool matmul(const Tensor& W, const float* X, float* Y, int64_t n_tok, float* scratch);

// y = x / sqrt(mean(x^2) + eps) * w      (w may be nullptr: no scale)
void rmsnorm(const float* x, const float* w, float* y, int64_t n, float eps);

enum class RopeMode {
  Normal,  // rotate adjacent pairs (x[2i], x[2i+1])        -- llama.cpp LLaMA
  NeoX,    // rotate split halves   (x[i], x[i + n_rot/2])   -- Qwen2, GPT-NeoX
};

// Rotary position embedding, in place, on x laid out as [n_heads][head_dim].
// Only the first n_rot dims of each head are rotated (n_rot even, <= head_dim).
// freq_factors (n_rot / 2 values, may be null): frequency i is divided by freq_factors[i] (Llama 3 scaling).
void rope(float* x, int64_t n_heads, int64_t head_dim, int64_t n_rot, int64_t pos, float theta_base,
          RopeMode mode, const float* freq_factors = nullptr);

// Rotation frequency i of n_rot: theta_base^(-2i / n_rot) / freq_factors[i], in double. Shared by every path.
double rope_freq(int64_t i, int64_t n_rot, float theta_base, const float* freq_factors);

// out = gelu(gate) * up, GELU with the tanh approximation (PyTorch approximate="tanh", Gemma).
void geglu(const float* gate, const float* up, float* out, int64_t n);

void silu_inplace(float* x, int64_t n);

// out = silu(gate) * up
void swiglu(const float* gate, const float* up, float* out, int64_t n);

// Numerically stable softmax, in place.
void softmax_inplace(float* x, int64_t n);

}  // namespace ref
}  // namespace tikau
