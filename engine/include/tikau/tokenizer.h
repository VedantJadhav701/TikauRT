// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Tokenizers loaded from GGUF metadata, matching llama.cpp / Hugging Face `tokenizers` output:
//  - byte-level BPE ("gpt2": SmolLM2, Qwen2/2.5, Llama 3) with the supported pre-tokenizers;
//  - SentencePiece-style BPE ("llama": Gemma 3): score-ordered merges over UTF-8 characters, '▁' for space,
//    byte fallback (<0xXX>).
// Control tokens in the text are matched literally when parse_special is set; user-defined tokens always are.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tikau {

class GGUFFile;

enum class PreTokenizer {
  GPT2,    // GPT-2 regex
  SmolLM,  // every ASCII digit split off individually, then GPT-2 regex
  Qwen2,   // Qwen2 regex (case-insensitive contractions, single digits, newline handling)
  Llama3,  // Qwen2 regex with up to 3 digits per piece; whole pieces in the vocabulary skip the merges
};

class Tokenizer {
 public:
  bool load(const GGUFFile& gguf, std::string* err);

  // Encode UTF-8 text. Adds BOS when the model's tokenizer asks for it (tokenizer.ggml.add_bos_token, else the
  // llama.cpp default for the tokenizer type).
  std::vector<int32_t> encode(const std::string& text, bool parse_special) const;
  // Raw UTF-8 bytes of one token (byte-level / '▁' decoding applied).
  std::string decode_token(int32_t id) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  int32_t n_vocab() const { return static_cast<int32_t>(tokens_.size()); }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  bool add_bos() const { return add_bos_; }
  bool is_eog(int32_t id) const;  // end of generation (eos, eot, im_end, ...)
  PreTokenizer pre() const { return pre_; }
  bool is_spm() const { return spm_; }
  const std::string& token_text(int32_t id) const { return tokens_[static_cast<size_t>(id)]; }

 private:
  void bpe_piece(const std::string& piece_utf8, std::vector<int32_t>* out) const;
  void spm_fragment(const std::string& text, std::vector<int32_t>* out) const;
  void encode_plain(const std::string& frag, std::vector<int32_t>* out) const;

  std::vector<std::string> tokens_;
  std::vector<int32_t> token_types_;
  std::vector<float> scores_;  // SPM merge priorities
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> merge_rank_;  // "left right" -> rank
  std::vector<int32_t> special_ids_;                     // control / user-defined / unknown, longest first
  std::vector<int32_t> eog_ids_;
  int32_t byte_ids_[256] = {};  // SPM byte-fallback tokens <0xXX>
  PreTokenizer pre_ = PreTokenizer::GPT2;
  bool spm_ = false;
  bool add_space_prefix_ = false;
  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  bool add_bos_ = false;
};

// Exposed for tests: split text into pre-tokens (UTF-8 pieces) the way the given pre-tokenizer does.
std::vector<std::string> pretokenize(const std::string& text, PreTokenizer pre);

}  // namespace tikau
