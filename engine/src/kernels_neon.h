#pragma once
// Internal: NEON dotprod implementations (kernels_neon.cpp, built with +dotprod on arm64 only).
#include "mie/kernels_fast.h"

namespace mie {
namespace fast {
namespace neon {

// Tokens t0 .. t1 - 1 only (interleave_act: tiles of 8 tokens); out has its final size, ranges may run in parallel.
void quantize_act(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out);
void interleave_act(QuantAct* a, int64_t k0, int64_t k1);  // fills q8, d8 and sx8
void quantize_act_k(const float* X, int64_t t0, int64_t t1, int64_t n_in, QuantAct* out);  // per-256 part (QuantAct::qk)
// Returns false for unsupported weight types.
bool matmul_rows(const Tensor& W, const QuantAct& X, float* Y, int64_t o0, int64_t o1);

}  // namespace neon
}  // namespace fast
}  // namespace mie
