// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/chat.h"

#include <algorithm>

#include "tikau/tokenizer.h"

namespace tikau {

namespace {

using Ids = std::vector<int32_t>;

bool has_token(const Tokenizer& tok, const std::string& text) {
  Ids ids = tok.encode(text, true);
  if (!ids.empty() && tok.add_bos() && ids[0] == tok.bos_id()) ids.erase(ids.begin());
  return ids.size() == 1 && tok.token_text(ids[0]) == text;
}

bool found_at(const Ids& held, size_t at, const Ids& part) {
  return at <= held.size() && part.size() <= held.size() - at && std::equal(part.begin(), part.end(), held.begin() + static_cast<int64_t>(at));
}

// How many tokens from held[at] on spell exactly `text`; -1 if they spell something else.
int64_t spelled_at(const ChatCodec& c, const Ids& held, size_t at, const std::string& text) {
  size_t done = 0, i = at;
  for (; done < text.size(); ++i) {
    if (i >= held.size()) return -1;
    const std::string t = c.decode(held[i]);
    if (text.compare(done, t.size(), t) != 0) return -1;
    done += t.size();
  }
  return static_cast<int64_t>(i - at);
}

}  // namespace

bool detect_chat_format(const Tokenizer& tok, ChatFormat* f) {
  if (has_token(tok, "<|start_header_id|>"))
    *f = {"<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"};
  else if (has_token(tok, "<start_of_turn>"))
    *f = {"<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>\n"};
  else if (has_token(tok, "<|im_start|>"))
    *f = {"<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>\n"};
  else
    return false;
  return true;
}

ChatCodec chat_codec(const Tokenizer& tok) {
  ChatCodec c;
  if (tok.add_bos() && tok.bos_id() >= 0) c.bos = {tok.bos_id()};
  c.encode = [&tok](const std::string& s) {
    Ids ids = tok.encode(s, true);
    if (tok.add_bos() && !ids.empty() && ids[0] == tok.bos_id()) ids.erase(ids.begin());
    return ids;
  };
  c.decode = [&tok](int32_t id) { return tok.decode_token(id); };
  return c;
}

ChatPrompt make_chat_prompt(const ChatCodec& codec, const ChatFormat& f, const std::vector<ChatTurn>& turns, const Ids& held,
                            int64_t max_prompt) {
  ChatPrompt p;
  const size_t n = turns.size();
  if (n == 0) return p;
  std::vector<Ids> user(n), answer(n - 1);
  for (size_t i = 0; i < n; ++i) user[i] = codec.encode(f.before_user + turns[i].user + f.after_user);
  const Ids end = codec.encode(f.after_answer);

  // Where do the held tokens join the conversation? They start with one of the turns, or, when the caller has forgotten the
  // oldest ones, with something unknown before the first. The longest run of whole turns wins, then the oldest start.
  const size_t bos = codec.bos.size();
  size_t start = 0, at0 = 0, turns_held = 0;
  std::vector<int64_t> spelled;  // token count of each answer held
  auto try_at = [&](size_t h, size_t at) {
    std::vector<int64_t> len;
    size_t q = at;
    for (size_t i = h; i + 1 < n && found_at(held, q, user[i]); ++i) {
      q += user[i].size();
      const int64_t a = spelled_at(codec, held, q, turns[i].answer);
      if (a < 0) break;
      len.push_back(a);
      q += static_cast<size_t>(a);
      if (!found_at(held, q, end)) break;  // the last one held may lack its end marker
      q += end.size();
    }
    if (len.size() > turns_held) {
      turns_held = len.size();
      start = h;
      at0 = at;
      spelled = len;
    }
  };
  if (found_at(held, 0, codec.bos)) {
    for (size_t h = 0; h + 1 < n; ++h) try_at(h, bos);
    if (turns_held == 0 && n > 1)
      for (size_t at = bos + 1; at < held.size(); ++at) try_at(0, at);
  }
  size_t q = at0;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (i >= start && i - start < turns_held) {
      const size_t a = static_cast<size_t>(spelled[i - start]);
      q += user[i].size();
      answer[i].assign(held.begin() + static_cast<int64_t>(q), held.begin() + static_cast<int64_t>(q + a));
      q += a + end.size();
    } else {
      answer[i] = codec.encode(turns[i].answer);
    }
  }

  auto turn_size = [&](size_t i) { return static_cast<int64_t>(user[i].size() + answer[i].size() + end.size()); };
  int64_t size = static_cast<int64_t>(bos + user[n - 1].size());
  size_t first = n - 1;
  while (first > 0 && size + turn_size(first - 1) <= max_prompt) size += turn_size(--first);
  if (turns_held > 0) {
    first = std::max(first, start);
    if (first - start < turns_held) {  // otherwise nothing held is left in the prompt
      p.cut_begin = static_cast<int64_t>(bos);
      p.cut_count = static_cast<int64_t>(at0 - bos);
      for (size_t i = start; i < first; ++i) p.cut_count += turn_size(i);
      // The very first token must stay: models put much of their attention on it, whatever it is, and write nonsense without
      // it. Where there is no BOS it is the first turn's marker. All turns start with the same marker, so cutting from
      // behind the first one up to behind the next one leaves the same text.
      const int64_t marker = static_cast<int64_t>(codec.encode(f.before_user).size()), have = static_cast<int64_t>(held.size());
      if (p.cut_count > 0)
        for (int64_t k = 0; k < marker && p.cut_begin + p.cut_count < have; ++k, ++p.cut_begin)
          if (held[static_cast<size_t>(p.cut_begin)] != held[static_cast<size_t>(p.cut_begin + p.cut_count)]) break;
    }
  }
  p.first = static_cast<int64_t>(first);
  p.ids = codec.bos;
  for (size_t i = first; i < n; ++i) {
    p.ids.insert(p.ids.end(), user[i].begin(), user[i].end());
    if (i + 1 == n) break;
    p.ids.insert(p.ids.end(), answer[i].begin(), answer[i].end());
    p.ids.insert(p.ids.end(), end.begin(), end.end());
  }
  return p;
}

}  // namespace tikau
