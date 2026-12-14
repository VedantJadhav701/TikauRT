#pragma once
// Byte-level BPE tokenizer (GPT-2 family: SmolLM2, Qwen2/2.5, Llama 3 style vocabularies), loaded
// from GGUF metadata. Matches llama.cpp / Hugging Face `tokenizers` output for the supported
// pre-tokenizers. Special (control) tokens in the text are matched literally when parse_special is set.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mie {

class GGUFFile;

enum class PreTokenizer {
  GPT2,    // GPT-2 regex
  SmolLM,  // every ASCII digit split off individually, then GPT-2 regex
  Qwen2,   // Qwen2 regex (case-insensitive contractions, single digits, newline handling)
};

class Tokenizer {
 public:
  bool load(const GGUFFile& gguf, std::string* err);

  // Encode UTF-8 text. add_bos follows the model's tokenizer.ggml.add_bos_token unless overridden.
  std::vector<int32_t> encode(const std::string& text, bool parse_special) const;
  // Raw UTF-8 bytes of one token (byte-level decoding applied).
  std::string decode_token(int32_t id) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  int32_t n_vocab() const { return static_cast<int32_t>(tokens_.size()); }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  bool add_bos() const { return add_bos_; }
  bool is_eog(int32_t id) const;  // end of generation (eos, eot, im_end, ...)
  PreTokenizer pre() const { return pre_; }
  const std::string& token_text(int32_t id) const { return tokens_[static_cast<size_t>(id)]; }

 private:
  void bpe_piece(const std::string& piece_utf8, std::vector<int32_t>* out) const;

  std::vector<std::string> tokens_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // "left right" -> rank
  std::vector<int32_t> special_ids_;                     // control / user-defined, longest first
  std::vector<int32_t> eog_ids_;
  PreTokenizer pre_ = PreTokenizer::GPT2;
  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  bool add_bos_ = false;
};

// Exposed for tests: split text into pre-tokens (UTF-8 pieces) the way the given pre-tokenizer does.
std::vector<std::string> pretokenize(const std::string& text, PreTokenizer pre);

}  // namespace mie
