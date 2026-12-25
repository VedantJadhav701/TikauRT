// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Reference (correctness-first) decoder-only transformer for the Llama (incl. Llama 3 rope scaling), Qwen2 and
// Gemma 3 architectures.
// Weights stay in the memory-mapped GGUF file and are dequantized one row at a time; activations and
// the KV cache are FP32. This is the golden path that the fast kernels are checked against.
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tikau/clock_monitor.h"
#include "tikau/memory_monitor.h"
#include "tikau/zero_buffer.h"
#include "tikau/gguf.h"
#include "tikau/kernels_ref.h"

namespace tikau {

struct ModelConfig {
  std::string arch;      // "llama", "qwen2" or "gemma3"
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
  // Llama 3 rope scaling: per-frequency divisors (GGUF rope_freqs.weight), empty if none.
  std::vector<float> rope_freq_factors;

  // Gemma 3 specifics (defaults are Llama / Qwen2 behaviour).
  float embd_scale = 1.0f;     // token embeddings are multiplied by this (Gemma: sqrt(n_embd))
  float attn_scale = 0.0f;     // query scale; 0 means 1 / sqrt(head_dim)
  bool gelu_ffn = false;       // FFN gate activation: GELU (tanh approximation) instead of SiLU
  int64_t n_swa = 0;           // sliding-window size for layers with swa_layer[l] (0: none)
  std::vector<uint8_t> swa_layer;  // per layer: 1 = sliding-window attention
  float rope_theta_swa = 10000.0f;  // rope base of the sliding-window layers
  float logit_softcap = 0.0f;  // final logits: cap * tanh(logits / cap) if > 0

  bool is_swa(int64_t l) const { return n_swa > 0 && swa_layer[static_cast<size_t>(l)] != 0; }
  float layer_rope_theta(int64_t l) const { return is_swa(l) ? rope_theta_swa : rope_theta; }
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
  const Tensor* attn_q_norm = nullptr;     // Gemma 3: per-head RMS norm of Q and K (before rope)
  const Tensor* attn_k_norm = nullptr;
  const Tensor* attn_post_norm = nullptr;  // Gemma 3: RMS norm of the attention / FFN output before the residual
  const Tensor* ffn_post_norm = nullptr;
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

struct SessionOptions {
  // true: quantized kernels (int8 activations, NEON dotprod on arm64), threaded. false: the FP32/double
  // reference path that the golden tests compare against Hugging Face.
  bool fast = true;
  int n_threads = 1;
  std::vector<int> cpus;    // optional CPU ids to pin the worker threads to
  bool pin_caller = false;  // also pin the calling thread to cpus[0]
  // Keep the threads on the fastest cores Android allows (see cpu_governor.h): before each eval, check that the
  // calling thread is still where it was put and, if the OS moved it (app sent to the background), re-plan:
  // threads = fast cores allowed (at most n_threads), pinned to them. Ignores cpus / pin_caller. Results do not
  // depend on it.
  bool adapt_cpus = false;
  // With adapt_cpus: at most this many slower cores help while a prompt is read (see plan_helpers).
  int prompt_helpers = 4;
  // Fast path: keep the KV cache in FP16 (half the memory, and long-context attention reads half the bytes). The
  // reference path always uses FP32. Conversion is round-to-nearest-even on write (the same scalar code on every
  // platform) and exact on read, so phone and desktop still agree bit for bit.
  bool kv_f16 = false;
  // Sliding-window layers (Gemma 3: 22 of 26) only ever look at the last n_swa positions, so older cache pages of those
  // layers are given back as the text grows. Keep: hold everything, which allows rewind() by any distance. Poison: for
  // tests, overwrite with NaN instead, so that any use of a freed value shows.
  enum class OldLocal { Release, Keep, Poison };
  OldLocal old_local = OldLocal::Release;
};

// One generation stream: owns the KV cache and scratch buffers.
class Session {
 public:
  Session();
  ~Session();
  bool init(const Model& model, int64_t n_ctx, std::string* err, const SessionOptions& opt = SessionOptions());
  const SessionOptions& options() const { return opt_; }
  const char* isa_name() const;
  // With adapt_cpus: the current plan, e.g. "2 thread(s) on cpu7,6 (allowed 0-7)", and how often it changed
  // (the first plan counts). Empty / 0 otherwise.
  std::string cpu_plan() const;
  int cpu_replans() const;
  // With adapt_cpus: the real clock of the cluster the session runs on, over the last ~2 s window (see
  // clock_monitor.h). status.valid is false before the first window or where the counters are not readable.
  ClockStatus clock_status() const;
  // The process's memory (see memory_monitor.h), refreshed at most every ~2 s during evals; reads it now if no eval
  // has run yet.
  MemoryStatus memory_status() const;
  // Bytes this session allocated itself (KV cache, activations, scratch): the part of RssAnon the engine owns.
  int64_t own_bytes() const;
  // Free the working buffers (sized by the largest batch so far, so mostly left over from the prompt). They are
  // allocated again as needed; results do not change.
  void trim_scratch();

  // Run n tokens starting at position n_past(). If all_logits, writes n * n_vocab logits (one row per
  // token); otherwise only the last token's n_vocab logits. Returns false on overflow or bad weights.
  // With a window (set_window) there is no overflow: whenever the cache is full it slides and evaluation goes on. The
  // slides happen at the same tokens however the text is split into eval calls.
  bool eval(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);

  int64_t n_past() const { return n_past_; }
  int64_t n_ctx() const { return n_ctx_; }

  // Bound the KV cache: use at most `limit` positions (0 = n_ctx) and, when they are full, slide instead of failing.
  // A slide keeps the first n_keep positions (BOS + system prompt) and the newest half of the rest, and hands the
  // freed pages back to the system. May be called at any time: with a limit below n_past() it slides at once, in
  // place and without allocating, so it is safe to call when memory is short. Raising the limit again is allowed
  // (what was dropped is gone). Needs n_keep + 2 <= limit <= n_ctx. Stays in force across reset(); init() clears it.
  bool set_window(int64_t limit, int64_t n_keep, std::string* err);
  int64_t kv_limit() const { return kv_limit_; }
  int64_t n_keep() const { return n_keep_; }  // -1: no window
  // Remove positions [begin, begin + count) and close the gap, for a caller that knows the message boundaries.
  // Later keys are rotated to their new positions. What remains was computed with the dropped text in view, so
  // results are close to, not the same as, evaluating the remaining text from scratch. On sliding-window layers, text
  // that had already left the window stays out of it, also when the gap closes.
  bool drop(int64_t begin, int64_t count, std::string* err);
  // Forget the last `count` positions (tokens that were only tried, see lookup.h). Their pages are kept: the next
  // tokens go there. A model with sliding-window layers can go back kRewindRoom positions from the
  // furthest one evaluated (not past a closed gap), or to 0; further back it fails
  // and changes nothing once the values needed there have been freed (then reset() and evaluate the text again).
  bool rewind(int64_t count, std::string* err);
  static constexpr int64_t kRewindRoom = 32;
  // The token at each position held (n_past() of them), e.g. to find how much of a new prompt is already evaluated.
  const std::vector<int32_t>& tokens() const { return ids_; }
  int64_t n_slides() const { return n_slides_; }    // slides since the last reset
  int64_t n_dropped() const { return n_dropped_; }  // positions removed since the last reset
  // Start a new sequence. The KV cache's pages go back to the system (they are re-taken as the new sequence grows).
  void reset();
  // KV cache bytes in use: positions held (written and not dropped or freed since), all layers, K and V. The cache is reserved for
  // n_ctx positions but only written pages count as memory.
  int64_t kv_bytes_in_use() const;

 private:
  bool eval_ref(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);
  bool eval_fast(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);
  friend class SessionFile;  // saves and restores the cache
  void note_removed(int64_t begin, int64_t count);
  bool eval_piece(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);
  bool eval_any(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err);
  bool slide(std::string* err);
  bool can_end_at(int64_t n_past) const;  // are the values the next token needs there still held?
  void drop_range(int64_t begin, int64_t count);
  void free_old_local(int64_t min_count);
  void free_local_range(int64_t begin, int64_t end);
  bool embed(const int32_t* tokens, int64_t n, float* x, std::string* err);

  const Model* model_ = nullptr;
  SessionOptions opt_;
  int64_t n_ctx_ = 0;
  int64_t n_past_ = 0;
  ZeroBuffer k_cache_;  // [layer][pos][n_head_kv * head_dim]; pages taken from the system as positions are written
  ZeroBuffer v_cache_;
  int64_t kv_hwm_ = 0;  // positions with pages in use
  int64_t kv_limit_ = 0;  // positions the cache may use (<= n_ctx_)
  int64_t n_keep_ = -1;   // >= 0: window on, this many first positions are never dropped
  int64_t n_slides_ = 0;
  int64_t n_dropped_ = 0;
  // Sliding-window layers: positions below swa_floor_ had left the window when a gap was closed and stay invisible;
  // positions below swa_held_ have been freed. Always swa_held_ <= the first position the next token sees.
  int64_t swa_floor_ = 0;
  int64_t swa_held_ = 0;
  std::vector<int32_t> ids_;  // the token at each position
  // For SessionFile: the first saved_ positions are those in saver_'s file once edits_ (positions removed since the
  // last save: begin, count) are applied to it.
  const void* saver_ = nullptr;
  int64_t saved_ = 0;
  std::vector<std::pair<int64_t, int64_t>> edits_;
  bool kv16_ = false;   // cache holds FP16 (fast path with kv_f16)
  std::vector<float> row_scratch_;
  MemoryMonitor mem_;
  struct Fast;                   // fast-path state (thread pool, quantized activations, buffers)
  std::unique_ptr<Fast> fast_;
};

// Greedy argmax (lowest index wins ties, like llama.cpp and HF).
int32_t argmax(const float* logits, int64_t n);

}  // namespace tikau
