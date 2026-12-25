// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/lookup.h"

#include <algorithm>

namespace tikau {

int64_t lookup_draft(const std::vector<int32_t>& text, int min_n, int max_n, int64_t max_draft, int32_t* out) {
  const int64_t len = static_cast<int64_t>(text.size());
  int64_t best_n = 0, best_end = 0;
  // One pass, latest candidate first: how many tokens before `e` equal the tail of the text (capped at max_n).
  for (int64_t e = len - 1; e >= min_n; --e) {
    int64_t n = 0;
    while (n < max_n && n < e && text[static_cast<size_t>(e - 1 - n)] == text[static_cast<size_t>(len - 1 - n)]) ++n;
    if (n > best_n) {
      best_n = n;
      best_end = e;
      if (n == max_n) break;
    }
  }
  if (best_n < min_n) return 0;
  const int64_t m = std::min(max_draft, len - best_end);
  for (int64_t i = 0; i < m; ++i) out[i] = text[static_cast<size_t>(best_end + i)];
  return m;
}

// The token to follow text_.
int32_t LookupGenerator::choose(const float* logits, int64_t n) const {
  return sample(logits, n, sampling, text_.data() + n_prompt_, static_cast<int64_t>(text_.size()) - n_prompt_, text_.size(), only);
}

bool LookupGenerator::begin(const std::vector<int32_t>& text, std::string* err, int64_t done, int64_t n_prompt) {
  const int64_t n = static_cast<int64_t>(text.size());
  if (n == 0 || done < 0 || done > n) {
    *err = "lookup: nothing to start from";
    return false;
  }
  if (done == n) {
    if (!s_.rewind(1, err)) return false;
    --done;
  }
  if (!s_.eval(text.data() + done, n - done, false, &logits_, err)) return false;
  text_ = text;
  n_prompt_ = n_prompt < 0 || n_prompt > n ? n : n_prompt;
  if (only) {
    only->reset();
    for (size_t i = static_cast<size_t>(n_prompt_); i < text_.size(); ++i) only->took(text_[i]);
  }
  next_ = choose(logits_.data(), static_cast<int64_t>(logits_.size()));
  want_ = kShort;
  miss_ = skip_ = 0;
  drafted_ = accepted_ = evals_ = 0;
  return true;
}

bool LookupGenerator::step(std::vector<int32_t>* out, std::string* err) {
  if (next_ < 0) {
    *err = "lookup: begin() first";
    return false;
  }
  text_.push_back(next_);
  if (only) only->took(next_);
  int32_t batch[1 + kLong];
  batch[0] = next_;
  int64_t n_draft = 0;
  if (enabled && skip_ > 0) --skip_;
  else if (enabled) {
    // Never draft across the cache limit: a window then slides at the same token as without drafting.
    const int64_t room = s_.kv_limit() - s_.n_past() - 1;
    if (room > 0) n_draft = lookup_draft(text_, kMinN, kMaxN, std::min(want_, room), batch + 1);
  }
  if (!s_.eval(batch, 1 + n_draft, n_draft > 0, &logits_, err)) return false;
  ++evals_;
  const int64_t V = static_cast<int64_t>(logits_.size()) / (1 + n_draft);
  int64_t ok = 0;
  int32_t choice = choose(logits_.data(), V);
  while (ok < n_draft && batch[1 + ok] == choice) {
    ++ok;
    text_.push_back(choice);
    if (only) only->took(choice);
    choice = choose(logits_.data() + ok * V, V);
  }
  if (ok < n_draft && !s_.rewind(n_draft - ok, err)) return false;
  out->insert(out->end(), batch, batch + 1 + ok);
  next_ = choice;
  if (n_draft > 0) {
    drafted_ += n_draft;
    accepted_ += ok;
    want_ = ok == n_draft ? kLong : kShort;
    // A draft with no hit costs most of an extra token. After two in a row, pause: 4, 8, ... 32 steps.
    if (ok > 0) miss_ = 0;
    else if (++miss_ >= 2) skip_ = std::min(32, 4 << std::min(miss_ - 2, 3));
  }
  return true;
}

}  // namespace tikau
