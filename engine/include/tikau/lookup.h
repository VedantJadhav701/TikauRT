// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Generation with prompt lookup: speculative decoding without a second model.
//
// Writing one token at a time is limited by memory bandwidth: every token streams all the weights from DRAM. The
// kernels take 4 tokens per pass over the weights, so on a Moto G54 one eval of 4 tokens costs 1.6-1.8x an eval of one
// (bench/results/2026-12-23_lookup.md). When the last few tokens already occurred earlier in the text (names, code,
// quotes, anything being rewritten or summarised), guess that the same continuation follows, and evaluate the next
// token together with the guesses. Guesses that match the model's own choice are kept, the rest are rewound.
//
// The output is exactly that of one-token-at-a-time decoding: every token is chosen from the same logits, with the same
// random number if sampling is on (sampler.h).
#include <cstdint>
#include <string>
#include <vector>

#include "tikau/model.h"
#include "tikau/sampler.h"

namespace tikau {

// Guess up to max_draft tokens to follow `text`: what followed the latest earlier occurrence of its last n tokens, for
// the longest n in [min_n, max_n] that has one. Returns how many tokens were written to out (0: no match).
int64_t lookup_draft(const std::vector<int32_t>& text, int min_n, int max_n, int64_t max_draft, int32_t* out);

class LookupGenerator {
 public:
  explicit LookupGenerator(Session& s) : s_(s) {}

  // Start (or go on) after `text`, whose first `done` tokens the session has evaluated already: evaluates the rest.
  // With done == text.size() (a restored session) the last token is evaluated once more, for its logits. The session
  // must stay untouched by others until generation ends (saving it is fine).
  // n_prompt: the first token of the answer, for the repeat penalty (-1: text.size()).
  bool begin(const std::vector<int32_t>& text, std::string* err, int64_t done = 0, int64_t n_prompt = -1);
  // Append the next token(s) to out: one, plus the guesses that turned out right. The caller stops at end-of-text
  // tokens (which may be followed by more tokens in the same step) and at its own length limit.
  bool step(std::vector<int32_t>* out, std::string* err);

  bool enabled = true;  // false: one token at a time
  Sampling sampling;    // set before begin(); greedy by default
  TokenConstraint* only = nullptr;  // set before begin(): what the answer may be made of; must outlive the generation
  int64_t n_drafted() const { return drafted_; }
  int64_t n_accepted() const { return accepted_; }
  int64_t n_evals() const { return evals_; }

 private:
  int32_t choose(const float* logits, int64_t n) const;

  static constexpr int kMinN = 3, kMaxN = 6;     // tokens that must match
  static constexpr int64_t kShort = 3, kLong = 7;  // guesses per step: 4 or 8 tokens per eval, whole kernel tiles

  Session& s_;
  std::vector<int32_t> text_;
  std::vector<float> logits_;
  int32_t next_ = -1;
  int64_t n_prompt_ = 0;
  int64_t want_ = kShort;  // kLong while guesses keep coming out right
  int miss_ = 0, skip_ = 0;  // consecutive useless drafts; steps left without drafting
  int64_t drafted_ = 0, accepted_ = 0, evals_ = 0;
};

}  // namespace tikau
