#include "mie/tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstring>

#include "mie/gguf.h"

namespace mie {
namespace {

// ---------------------------------------------------------------- Unicode helpers

struct CodepointRange {
  uint32_t lo, hi;
};
#include "unicode_tables.inc"

template <size_t N>
bool in_ranges(const CodepointRange (&r)[N], uint32_t cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < r[mid].lo) hi = mid;
    else if (cp > r[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}

bool is_letter(uint32_t cp) { return in_ranges(kLetterRanges, cp); }
bool is_number(uint32_t cp) { return in_ranges(kNumberRanges, cp); }
// Unicode White_Space property (what \s means in the Rust/Oniguruma regex engines).
bool is_space(uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}
bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

// Decode UTF-8; invalid bytes become U+FFFD-like markers but keep their byte span so text round-trips.
struct CP {
  uint32_t cp;
  uint32_t off, len;  // byte span in the source string
};

std::vector<CP> utf8_decode(const std::string& s) {
  std::vector<CP> out;
  out.reserve(s.size());
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const uint8_t c = p[i];
    uint32_t cp = 0;
    size_t len = 1;
    if (c < 0x80) cp = c;
    else if ((c >> 5) == 0x6 && i + 1 < n) { cp = ((c & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu); len = 2; }
    else if ((c >> 4) == 0xE && i + 2 < n) {
      cp = ((c & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu); len = 3;
    } else if ((c >> 3) == 0x1E && i + 3 < n) {
      cp = ((c & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) | ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
      len = 4;
    } else cp = 0xFFFD;  // stray byte: classified as "other"
    out.push_back({cp, static_cast<uint32_t>(i), static_cast<uint32_t>(len)});
    i += len;
  }
  return out;
}

void utf8_append(std::string* s, uint32_t cp) {
  if (cp < 0x80) s->push_back(static_cast<char>(cp));
  else if (cp < 0x800) {
    s->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// GPT-2 byte <-> printable unicode mapping (bytes_to_unicode).
struct ByteMap {
  uint32_t byte_to_cp[256];
  std::unordered_map<uint32_t, uint8_t> cp_to_byte;
  ByteMap() {
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
      byte_to_cp[b] = keep ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
      cp_to_byte[byte_to_cp[b]] = static_cast<uint8_t>(b);
    }
  }
};
const ByteMap& byte_map() {
  static const ByteMap m;
  return m;
}

// ---------------------------------------------------------------- pre-tokenizers
// Each matcher returns the end index (exclusive) of the match starting at i, or i if none.

size_t match_gpt2(const std::vector<CP>& c, size_t i, size_t end) {
  auto at = [&](size_t k) -> uint32_t { return k < end ? c[k].cp : 0; };
  // 's|'t|'re|'ve|'m|'ll|'d   (case-sensitive)
  if (at(i) == '\'') {
    const uint32_t a = at(i + 1), b = at(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
  }
  const size_t j = (at(i) == ' ') ? i + 1 : i;
  //  ?\p{L}+
  if (j < end && is_letter(c[j].cp)) {
    size_t k = j;
    while (k < end && is_letter(c[k].cp)) ++k;
    return k;
  }
  //  ?\p{N}+
  if (j < end && is_number(c[j].cp)) {
    size_t k = j;
    while (k < end && is_number(c[k].cp)) ++k;
    return k;
  }
  //  ?[^\s\p{L}\p{N}]+
  auto other = [&](uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); };
  if (j < end && other(c[j].cp)) {
    size_t k = j;
    while (k < end && other(c[k].cp)) ++k;
    return k;
  }
  // \s+(?!\S) | \s+
  if (i < end && is_space(c[i].cp)) {
    size_t k = i;
    while (k < end && is_space(c[k].cp)) ++k;
    if (k == end || k - i == 1) return k;  // run reaches the end, or a lone space (\s+)
    return k - 1;                          // leave the last space to prefix the next word
  }
  return i;
}

size_t match_qwen2(const std::vector<CP>& c, size_t i, size_t end) {
  auto at = [&](size_t k) -> uint32_t { return k < end ? c[k].cp : 0; };
  auto lower = [](uint32_t cp) { return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp; };
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (at(i) == '\'') {
    const uint32_t a = lower(at(i + 1)), b = lower(at(i + 2));
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
  }
  // [^\r\n\p{L}\p{N}]?\p{L}+
  {
    size_t j = i;
    if (j < end && !is_newline(c[j].cp) && !is_letter(c[j].cp) && !is_number(c[j].cp) && j + 1 < end &&
        is_letter(c[j + 1].cp))
      ++j;
    if (j < end && is_letter(c[j].cp)) {
      while (j < end && is_letter(c[j].cp)) ++j;
      return j;
    }
  }
  // \p{N}
  if (i < end && is_number(c[i].cp)) return i + 1;
  //  ?[^\s\p{L}\p{N}]+[\r\n]*
  {
    const size_t j = (at(i) == ' ') ? i + 1 : i;
    auto other = [&](uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); };
    if (j < end && other(c[j].cp)) {
      size_t k = j;
      while (k < end && other(c[k].cp)) ++k;
      while (k < end && is_newline(c[k].cp)) ++k;
      return k;
    }
  }
  if (i < end && is_space(c[i].cp)) {
    size_t k = i;
    while (k < end && is_space(c[k].cp)) ++k;
    // \s*[\r\n]+ : up to and including the last newline in the whitespace run
    for (size_t m = k; m > i; --m)
      if (is_newline(c[m - 1].cp)) return m;
    // \s+(?!\S) | \s+
    if (k == end || k - i == 1) return k;
    return k - 1;
  }
  return i;
}

void split_with(const std::string& text, const std::vector<CP>& c, size_t begin, size_t end,
                size_t (*match)(const std::vector<CP>&, size_t, size_t), std::vector<std::string>* out) {
  size_t i = begin;
  while (i < end) {
    size_t j = match(c, i, end);
    if (j <= i) j = i + 1;  // unmatched code point: its own piece (llama.cpp / HF keep it)
    const size_t b0 = c[i].off, b1 = c[j - 1].off + c[j - 1].len;
    out->push_back(text.substr(b0, b1 - b0));
    i = j;
  }
}

// ---------------------------------------------------------------- GGUF helpers

int32_t kv_int(const GGUFFile& g, const char* key, int32_t def) {
  return static_cast<int32_t>(g.get_int(key, def));
}

}  // namespace

std::vector<std::string> pretokenize(const std::string& text, PreTokenizer pre) {
  const std::vector<CP> c = utf8_decode(text);
  std::vector<std::string> out;
  switch (pre) {
    case PreTokenizer::GPT2:
      split_with(text, c, 0, c.size(), match_gpt2, &out);
      break;
    case PreTokenizer::Qwen2:
      split_with(text, c, 0, c.size(), match_qwen2, &out);
      break;
    case PreTokenizer::SmolLM: {
      // Stage 1: every ASCII digit is its own piece (HF Digits(individual_digits) uses
      // char::is_ascii_digit; llama.cpp's \p{N} differs from HF for e.g. Arabic-Indic digits).
      // Stage 2: GPT-2 regex inside the gaps.
      auto digit = [](uint32_t cp) { return cp >= '0' && cp <= '9'; };
      size_t i = 0;
      while (i < c.size()) {
        if (digit(c[i].cp)) {
          out.push_back(text.substr(c[i].off, c[i].len));
          ++i;
          continue;
        }
        size_t j = i;
        while (j < c.size() && !digit(c[j].cp)) ++j;
        split_with(text, c, i, j, match_gpt2, &out);
        i = j;
      }
      break;
    }
  }
  return out;
}

bool Tokenizer::load(const GGUFFile& g, std::string* err) {
  const std::string model = g.get_string("tokenizer.ggml.model", "");
  if (model != "gpt2") {
    *err = "unsupported tokenizer model '" + model + "' (only byte-level BPE 'gpt2' is implemented)";
    return false;
  }
  const std::string pre = g.get_string("tokenizer.ggml.pre", "default");
  if (pre == "smollm") pre_ = PreTokenizer::SmolLM;
  else if (pre == "qwen2") pre_ = PreTokenizer::Qwen2;
  else if (pre == "gpt-2" || pre == "default") pre_ = PreTokenizer::GPT2;
  else {
    *err = "unsupported pre-tokenizer '" + pre + "'";
    return false;
  }

  const GGUFKV* toks = g.find_kv("tokenizer.ggml.tokens");
  if (!toks || toks->arr_type != GGUFType::STRING || toks->arr_str.empty()) {
    *err = "missing tokenizer.ggml.tokens";
    return false;
  }
  tokens_ = toks->arr_str;
  token_to_id_.reserve(tokens_.size());
  for (size_t i = 0; i < tokens_.size(); ++i) token_to_id_.emplace(tokens_[i], static_cast<int32_t>(i));

  token_types_.assign(tokens_.size(), 1);
  if (const GGUFKV* tt = g.find_kv("tokenizer.ggml.token_type")) {
    if (tt->arr_type == GGUFType::INT32 && tt->arr_n == tokens_.size()) {
      for (size_t i = 0; i < tokens_.size(); ++i) {
        int32_t v;
        std::memcpy(&v, tt->arr_data + 4 * i, 4);
        token_types_[i] = v;
      }
    }
  }
  // Control (3) and user-defined (4) tokens are matched literally in the input text.
  for (size_t i = 0; i < tokens_.size(); ++i)
    if ((token_types_[i] == 3 || token_types_[i] == 4) && !tokens_[i].empty())
      special_ids_.push_back(static_cast<int32_t>(i));
  std::sort(special_ids_.begin(), special_ids_.end(), [&](int32_t a, int32_t b) {
    return tokens_[static_cast<size_t>(a)].size() > tokens_[static_cast<size_t>(b)].size();
  });

  const GGUFKV* merges = g.find_kv("tokenizer.ggml.merges");
  if (!merges || merges->arr_type != GGUFType::STRING) {
    *err = "missing tokenizer.ggml.merges";
    return false;
  }
  merge_rank_.reserve(merges->arr_str.size());
  for (size_t i = 0; i < merges->arr_str.size(); ++i) merge_rank_.emplace(merges->arr_str[i], static_cast<int32_t>(i));

  bos_id_ = kv_int(g, "tokenizer.ggml.bos_token_id", -1);
  eos_id_ = kv_int(g, "tokenizer.ggml.eos_token_id", -1);
  add_bos_ = g.get_int("tokenizer.ggml.add_bos_token", 0) != 0;
  for (const char* k : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
    const int32_t id = kv_int(g, k, -1);
    if (id >= 0 && id < n_vocab()) eog_ids_.push_back(id);
  }
  for (const char* t : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>"}) {
    auto it = token_to_id_.find(t);
    if (it != token_to_id_.end()) eog_ids_.push_back(it->second);
  }
  return true;
}

bool Tokenizer::is_eog(int32_t id) const {
  return std::find(eog_ids_.begin(), eog_ids_.end(), id) != eog_ids_.end();
}

void Tokenizer::bpe_piece(const std::string& piece, std::vector<int32_t>* out) const {
  // Map bytes to the printable code points the vocabulary is written in; one symbol per byte.
  const ByteMap& bm = byte_map();
  std::vector<std::string> sym;
  sym.reserve(piece.size());
  for (unsigned char b : piece) {
    std::string s;
    utf8_append(&s, bm.byte_to_cp[b]);
    sym.push_back(std::move(s));
  }
  // Repeatedly merge the adjacent pair with the lowest merge rank.
  std::string key;
  while (sym.size() > 1) {
    int32_t best = INT32_MAX;
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      key.assign(sym[i]).append(" ").append(sym[i + 1]);
      auto it = merge_rank_.find(key);
      if (it != merge_rank_.end() && it->second < best) {
        best = it->second;
        best_i = i;
      }
    }
    if (best == INT32_MAX) break;
    sym[best_i] += sym[best_i + 1];
    sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(best_i) + 1);
  }
  for (const std::string& s : sym) {
    auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) {
      out->push_back(it->second);
    } else {
      // Not in the vocabulary as a whole: fall back to one token per byte symbol.
      for (const CP& cp : utf8_decode(s)) {
        std::string one;
        utf8_append(&one, cp.cp);
        auto jt = token_to_id_.find(one);
        if (jt != token_to_id_.end()) out->push_back(jt->second);
      }
    }
  }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
  std::vector<int32_t> out;
  if (add_bos_ && bos_id_ >= 0) out.push_back(bos_id_);

  // Split out special tokens first, then pre-tokenize and BPE each plain-text fragment.
  auto encode_plain = [&](const std::string& frag) {
    for (const std::string& p : pretokenize(frag, pre_)) bpe_piece(p, &out);
  };
  if (!parse_special || special_ids_.empty()) {
    encode_plain(text);
    return out;
  }
  size_t start = 0, i = 0;
  while (i < text.size()) {
    int32_t hit = -1;
    for (int32_t id : special_ids_) {  // longest first, so "<|im_start|>" wins over any shorter prefix
      const std::string& t = tokens_[static_cast<size_t>(id)];
      if (text.compare(i, t.size(), t) == 0) {
        hit = id;
        break;
      }
    }
    if (hit < 0) {
      ++i;
      continue;
    }
    if (i > start) encode_plain(text.substr(start, i - start));
    out.push_back(hit);
    i += tokens_[static_cast<size_t>(hit)].size();
    start = i;
  }
  if (start < text.size()) encode_plain(text.substr(start));
  return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
  if (id < 0 || id >= n_vocab()) return {};
  const std::string& t = tokens_[static_cast<size_t>(id)];
  const int32_t type = token_types_[static_cast<size_t>(id)];
  if (type == 3) return {};   // control tokens produce no text
  if (type == 4) return t;    // user-defined tokens are stored as plain text
  const ByteMap& bm = byte_map();
  std::string out;
  for (const CP& cp : utf8_decode(t)) {
    auto it = bm.cp_to_byte.find(cp.cp);
    if (it != bm.cp_to_byte.end()) out.push_back(static_cast<char>(it->second));
    else utf8_append(&out, cp.cp);
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string s;
  for (int32_t id : ids) s += decode_token(id);
  return s;
}

}  // namespace mie
