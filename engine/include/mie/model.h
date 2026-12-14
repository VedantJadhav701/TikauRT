#pragma once
// Reference (correctness-first) decoder-only transformer for the Llama and Qwen2 architectures.
// Weights stay in the memory-mapped GGUF file and are dequantized one row at a time; activations and
// the KV cache are FP32. This is the golden path that the fast kernels are checked against.
#include <cstdint>
#include <string>
#include <vector>

#include "mie/gguf.h"
#include "mie/kernels_ref.h"

namespace mie {

struct ModelConfig {
  std::string arch;      // "llama" or "qwen2"
  int64_t n_vocab = 0;
  int64_t n_embd = 0;    // hidden size
  int64_t n_layer = 0;
  int64_t n_ff = 0;      // FFN inner size
  int64_t n_head = 0;
  int64_t n_head_kv = 0;
  int64_t head_dim = 0;
  int64_t n_rot = 0;     // rotated dims per head
  int64_t n_ctx_train = 0;
  float rms_eps = 1e-5f;
  float rope_theta = 10000.0f;
  ref::RopeMode rope_mode = ref::RopeMode::Normal;
};

struct LayerWeights {
  const Tensor* attn_norm = nullptr;
  const Tensor* wq = nullptr;
  const Tensor* wk = nullptr;
  const Tensor* wv = nullptr;
  const Tensor* wo = nullptr;
  const Tensor* bq = nullptr;  // Qwen2 only
  const Tensor* bk = nullptr;
  const Tensor* bv = nullptr;
  const Tensor* ffn_norm = nullptr;
  const Tensor* ffn_gate = nullptr;
  const Tensor* ffn_up = nullptr;
  const Tensor* ffn_down = nullptr;
};

class Model {
 public:
  // The GGUFFile must outlive the Model (weights point into its mapping).
  bool load(const GGUFFile& gguf, std::string* err);
  const ModelConfig& config() const { return cfg_; }

  const Tensor* tok_embd = nullptr;
  const Tensor* output_norm = nullptr;
  const Tensor* output = nullptr;  // == tok_embd when embeddings are tied
  std::vector<LayerWeights> layers;

 private:
  ModelConfig cfg_;
};

// One generation stream: owns the KV cache and scratch buffers.
class Session {
 public:
  bool init(const Model& model, int64_t n_ctx, std::string* err);

  // Run n tokens starting at position n_past(). If all_logits, writes n * n_vocab logits (one row per
  // token); otherwise only the last token's n_vocab logits. Returns false on overflow or bad weights.
  bool eval(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);

  int64_t n_past() const { return n_past_; }
  int64_t n_ctx() const { return n_ctx_; }
  void reset() { n_past_ = 0; }

 private:
  const Model* model_ = nullptr;
  int64_t n_ctx_ = 0;
  int64_t n_past_ = 0;
  std::vector<float> k_cache_;  // [layer][pos][n_head_kv * head_dim]
  std::vector<float> v_cache_;
  std::vector<float> row_scratch_;
};

// Greedy argmax (lowest index wins ties, like llama.cpp and HF).
int32_t argmax(const float* logits, int64_t n);

}  // namespace mie
