// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Choosing the next token. Greedy by default; with a temperature, a random choice among the likely ones, so that answers
// vary and small models get stuck in repetitions less easily.
//
// The random number for a token depends only on the seed and the token's position in the text, not on what was drawn before.
// So nothing has to be saved: an answer interrupted by a kill goes on with the same words, and prompt lookup (lookup.h),
// which looks at several positions at once, gives the same text as writing one token at a time.
#include <cstdint>

namespace tikau {

// In the order in which they are applied (as Hugging Face does, which model cards refer to).
struct Sampling {
  float repeat_penalty = 1.0f;  // > 1: tokens among the last repeat_last of the answer (not the prompt) get less likely
  int repeat_last = 64;
  float temperature = 0.0f;     // 0: always the most likely token
  int top_k = 40;               // only the k most likely (0: all, slow with a large vocabulary)
  float top_p = 0.9f;          // of those, the fewest that together reach this probability
  uint64_t seed = 0;
};

// Which tokens an answer may go on with (json_schema.h).
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  virtual void reset() = 0;           // to the start of an answer
  virtual void took(int32_t id) = 0;  // the answer goes on with this token
  virtual bool allowed(int32_t id) const = 0;
};

// logits: n values. recent: the last n_recent tokens of the answer. position: of the token to choose, in the whole text.
// only: choose among the allowed ones of the top_k; if there is none, the most likely allowed token of all.
int32_t sample(const float* logits, int64_t n, const Sampling& s, const int32_t* recent, int64_t n_recent, uint64_t position,
               const TokenConstraint* only = nullptr);

}  // namespace tikau
