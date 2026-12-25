// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Internal: NEON dotprod implementations (kernels_neon.cpp, built with +dotprod on arm64 only).
#include "tikau/kernels_fast.h"

namespace tikau {
namespace fast {
namespace neon {

// Tokens t0 .. t1 - 1 only; out has its final size, ranges may run in parallel.
void quantize_act(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out);
// 8 rows of n_in values at q to [n_in / 4][8 rows][4] at out (n_in % 16 == 0).
void interleave8(const int8_t* q, int64_t n_in, int8_t* out);
void quantize_act_k(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out);  // per-256 part (QuantAct::qk)
// Returns false for unsupported weight types.
bool matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1);

}  // namespace neon
}  // namespace fast
}  // namespace tikau
