// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/model.h"

#if defined(__ANDROID__)
#include <malloc.h>
#endif

#include <atomic>

#include "tikau/kernels_fast.h"
#include "tikau/pack.h"
#include "tikau/threadpool.h"
#include "tikau/cpu_governor.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace tikau {
namespace {

const Tensor* need(const GGUFFile& g, const std::string& name, std::string* err) {
  const Tensor* t = g.find_tensor(name);
  if (!t && err->empty()) *err = "missing tensor " + name;
  return t;
}

bool check_shape(const Tensor* t, int64_t ne0, int64_t ne1, std::string* err) {
  if (!t) return false;
  if (t->ne[0] != ne0 || t->ne[1] != ne1) {
    *err = "tensor " + t->name + " has shape [" + std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) +
           "], expected [" + std::to_string(ne0) + ", " + std::to_string(ne1) + "]";
    return false;
  }
  return true;
}

// The small per-token work between the matrix products (norms, rotations, the feed-forward activation) is split between
// the threads in steps of this many tokens; a single token (writing) stays on one thread.
constexpr int64_t kTokenStep = 4;

// y[t] = rmsnorm(x[t]) * w  for each of n rows; w may be F32 or F16.
bool norm_rows(const float* x, const Tensor& w, float* y, int64_t n, int64_t d, float eps, float* wbuf,
               ThreadPool* pool = nullptr) {
  if (!ref::dequantize_row(w.type, w.data, wbuf, d)) return false;
  parallel_ranges(pool, n, kTokenStep, [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) ref::rmsnorm(x + t * d, wbuf, y + t * d, d, eps);
  });
  return true;
}

// Per-head RMS norm (Gemma 3 Q/K norm): every head_dim slice of x [n_tok][n_heads * head_dim], in place.
bool norm_heads(float* x, const Tensor* w, int64_t n_tok, int64_t n_heads, int64_t head_dim, float eps, float* wbuf,
                ThreadPool* pool = nullptr) {
  if (!w) return true;
  return norm_rows(x, *w, x, n_tok * n_heads, head_dim, eps, wbuf, n_tok > 1 ? pool : nullptr);
}

// Optional RMS norm of rows in place (Gemma 3 post-attention / post-FFN norms).
bool norm_opt(float* x, const Tensor* w, int64_t n, int64_t d, float eps, float* wbuf, ThreadPool* pool = nullptr) {
  return !w || norm_rows(x, *w, x, n, d, eps, wbuf, pool);
}

void softcap(float* x, int64_t n, float cap) {
  if (cap <= 0.0f) return;
  for (int64_t i = 0; i < n; ++i) x[i] = cap * std::tanh(x[i] / cap);
}

bool add_bias(const Tensor* b, float* y, int64_t n, int64_t d, float* buf) {
  if (!b) return true;
  if (!ref::dequantize_row(b->type, b->data, buf, d)) return false;
  for (int64_t t = 0; t < n; ++t)
    for (int64_t i = 0; i < d; ++i) y[t * d + i] += buf[i];
  return true;
}

}  // namespace

bool Model::load(const GGUFFile& g, std::string* err) {
  err->clear();
  cfg_.arch = g.get_string("general.architecture", "");
  const std::string& a = cfg_.arch;
  if (a == "llama") cfg_.rope_mode = ref::RopeMode::Normal;     // Q/K rows permuted by the converter
  else if (a == "qwen2" || a == "gemma3") cfg_.rope_mode = ref::RopeMode::NeoX;
  else {
    *err = "unsupported architecture '" + a + "' (llama, qwen2, gemma3 are implemented)";
    return false;
  }
  cfg_.n_embd = g.get_int(a + ".embedding_length", 0);
  cfg_.n_layer = g.get_int(a + ".block_count", 0);
  cfg_.n_ff = g.get_int(a + ".feed_forward_length", 0);
  cfg_.n_head = g.get_int(a + ".attention.head_count", 0);
  cfg_.n_head_kv = g.get_int(a + ".attention.head_count_kv", cfg_.n_head);
  cfg_.n_ctx_train = g.get_int(a + ".context_length", 2048);
  cfg_.rms_eps = static_cast<float>(g.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5));
  cfg_.rope_theta = static_cast<float>(g.get_float(a + ".rope.freq_base", 10000.0));
  if (cfg_.n_embd <= 0 || cfg_.n_layer <= 0 || cfg_.n_head <= 0 || cfg_.n_ff <= 0 || cfg_.n_head_kv <= 0 ||
      cfg_.n_head % cfg_.n_head_kv != 0) {
    *err = "invalid or missing model hyperparameters";
    return false;
  }
  cfg_.head_dim = g.get_int(a + ".attention.key_length", cfg_.n_embd / cfg_.n_head);
  cfg_.n_rot = g.get_int(a + ".rope.dimension_count", cfg_.head_dim);
  if (cfg_.n_rot > cfg_.head_dim || cfg_.n_rot % 2 != 0) {
    *err = "invalid rope dimension count";
    return false;
  }

  const int64_t d = cfg_.n_embd, hd = cfg_.head_dim;
  const int64_t q_dim = cfg_.n_head * hd, kv_dim = cfg_.n_head_kv * hd;
  if (g.get_int(a + ".attention.value_length", hd) != hd) {
    *err = "key and value head sizes differ (not supported)";
    return false;
  }

  if (const Tensor* rf = g.find_tensor("rope_freqs.weight")) {
    cfg_.rope_freq_factors.resize(static_cast<size_t>(cfg_.n_rot / 2));
    if (rf->ne[0] != cfg_.n_rot / 2 || !ref::dequantize_row(rf->type, rf->data, cfg_.rope_freq_factors.data(), rf->ne[0])) {
      *err = "rope_freqs.weight: unexpected shape or type";
      return false;
    }
  }

  if (a == "gemma3") {
    // As llama.cpp (src/models/gemma3.cpp): embeddings scaled by sqrt(n_embd); norm weights already include
    // Gemma's +1 (added by the GGUF converter); GELU-tanh FFN; query scale 1/sqrt(head_dim); sliding-window
    // attention on all layers but every 6th, those with their own rope base (default 10000).
    cfg_.embd_scale = std::sqrt(static_cast<float>(d));
    cfg_.gelu_ffn = true;
    cfg_.attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    cfg_.n_swa = g.get_int(a + ".attention.sliding_window", 0);
    cfg_.rope_theta_swa = static_cast<float>(g.get_float(a + ".rope.freq_base_swa", 10000.0));
    cfg_.logit_softcap = static_cast<float>(g.get_float(a + ".final_logit_softcapping", 0.0));
    cfg_.swa_layer.assign(static_cast<size_t>(cfg_.n_layer), 0);
    int64_t pattern = g.get_int(a + ".attention.sliding_window_pattern", 6);
    if (const GGUFKV* kv = g.find_kv(a + ".attention.sliding_window_pattern"); kv && kv->type == GGUFType::ARRAY) {
      if (kv->arr_n != static_cast<uint64_t>(cfg_.n_layer) || kv->arr_type != GGUFType::BOOL) {
        *err = "unsupported sliding_window_pattern array";
        return false;
      }
      for (int64_t l = 0; l < cfg_.n_layer; ++l) cfg_.swa_layer[static_cast<size_t>(l)] = kv->arr_data[l] != 0;
    } else {
      for (int64_t l = 0; l < cfg_.n_layer; ++l)
        cfg_.swa_layer[static_cast<size_t>(l)] = pattern == 0 || (l % pattern < pattern - 1);
    }
  }

  tok_embd = need(g, "token_embd.weight", err);
  output_norm = need(g, "output_norm.weight", err);
  output = g.find_tensor("output.weight");
  if (!output) output = tok_embd;  // tied embeddings
  if (!tok_embd || !output_norm) return false;
  cfg_.n_vocab = tok_embd->ne[1];
  if (!check_shape(tok_embd, d, cfg_.n_vocab, err) || !check_shape(output, d, cfg_.n_vocab, err)) return false;

  layers.resize(static_cast<size_t>(cfg_.n_layer));
  for (int64_t i = 0; i < cfg_.n_layer; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights& L = layers[static_cast<size_t>(i)];
    L.attn_norm = need(g, p + "attn_norm.weight", err);
    L.wq = need(g, p + "attn_q.weight", err);
    L.wk = need(g, p + "attn_k.weight", err);
    L.wv = need(g, p + "attn_v.weight", err);
    L.wo = need(g, p + "attn_output.weight", err);
    L.bq = g.find_tensor(p + "attn_q.bias");
    L.bk = g.find_tensor(p + "attn_k.bias");
    L.bv = g.find_tensor(p + "attn_v.bias");
    L.ffn_norm = need(g, p + "ffn_norm.weight", err);
    L.ffn_gate = need(g, p + "ffn_gate.weight", err);
    L.ffn_up = need(g, p + "ffn_up.weight", err);
    L.ffn_down = need(g, p + "ffn_down.weight", err);
    if (a == "gemma3") {
      L.attn_q_norm = need(g, p + "attn_q_norm.weight", err);
      L.attn_k_norm = need(g, p + "attn_k_norm.weight", err);
      L.attn_post_norm = need(g, p + "post_attention_norm.weight", err);
      L.ffn_post_norm = need(g, p + "post_ffw_norm.weight", err);
    }
    if (!err->empty()) return false;
    for (const Tensor* nq : {L.attn_q_norm, L.attn_k_norm})
      if (nq && nq->ne[0] != hd) {
        *err = "tensor " + nq->name + ": expected " + std::to_string(hd) + " values";
        return false;
      }
    if (!check_shape(L.wq, d, q_dim, err) || !check_shape(L.wk, d, kv_dim, err) ||
        !check_shape(L.wv, d, kv_dim, err) || !check_shape(L.wo, q_dim, d, err) ||
        !check_shape(L.ffn_gate, d, cfg_.n_ff, err) || !check_shape(L.ffn_up, d, cfg_.n_ff, err) ||
        !check_shape(L.ffn_down, cfg_.n_ff, d, err))
      return false;
  }
  return true;
}

struct Session::Fast {
  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<CpuGovernor> gov;
  ClockMonitor clock;
  int clock_cpu = -1;
  fast::Isa isa = fast::Isa::Scalar;
  fast::QuantAct qa;
  std::vector<float> x, h, q, k, v, att, o, g, u, wbuf;
  std::vector<float> rope_cos, rope_sin;  // [token][n_rot / 2]
  std::vector<float> scores;              // [thread][kAttnTile * group][n_ctx]
  // TIKAU_PROFILE=1: seconds spent per stage, printed when the session is destroyed.
  bool profile = false;
  double t_stage[8] = {};
};

namespace {
// Fast-path attention works on tiles of kAttnTile tokens times the query heads sharing one KV head, over blocks of
// kAttnBlock cache positions (64 positions x 128 floats = 32 KB of keys, which stays in L1).
constexpr int64_t kAttnTile = 4;
constexpr int64_t kAttnBlock = 64;
const char* const kStageNames[8] = {"quantize", "qkv", "attention", "attn_out", "ffn_gate_up", "ffn_down", "output", "other"};
double prof_now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

Session::Session() = default;
Session::~Session() {
  if (fast_ && fast_->profile) {
    double total = 0;
    for (double t : fast_->t_stage) total += t;
    std::fprintf(stderr, "profile (%.3f s):", total);
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s %.1f%%", kStageNames[i], total > 0 ? 100.0 * fast_->t_stage[i] / total : 0.0);
    std::fprintf(stderr, "\n");
  }
}

const char* Session::isa_name() const { return fast_ ? fast::isa_name(fast_->isa) : "reference"; }
std::string Session::cpu_plan() const { return fast_ && fast_->gov ? fast_->gov->describe() : std::string(); }
int Session::cpu_replans() const { return fast_ && fast_->gov ? fast_->gov->replans() : 0; }
ClockStatus Session::clock_status() const { return fast_ ? fast_->clock.status() : ClockStatus(); }
MemoryStatus Session::memory_status() const { return mem_.status().valid ? mem_.status() : read_memory_status(); }

void Session::reset() {
  note_removed(0, n_past_);
  n_past_ = 0;
  if (kv_hwm_ > 0) {
    k_cache_.release();
    v_cache_.release();
  }
  kv_hwm_ = 0;
  n_slides_ = n_dropped_ = 0;
  swa_floor_ = swa_held_ = 0;
}

int64_t Session::kv_bytes_in_use() const {
  if (!model_) return 0;
  const ModelConfig& c = model_->config();
  int64_t rows = 0;
  for (int64_t l = 0; l < c.n_layer; ++l) rows += kv_hwm_ - (c.is_swa(l) ? std::min(swa_held_, kv_hwm_) : 0);
  return 2 * rows * c.n_head_kv * c.head_dim * (kv16_ ? 2 : 4);
}

int64_t Session::own_bytes() const {
  auto b = [](const auto& v) { return static_cast<int64_t>(v.capacity() * sizeof(v[0])); };
  int64_t n = kv_bytes_in_use() + b(row_scratch_);
  if (fast_) {
    const Fast& F = *fast_;
    for (const std::vector<float>* v : {&F.x, &F.h, &F.q, &F.k, &F.v, &F.att, &F.o, &F.g, &F.u, &F.wbuf, &F.rope_cos,
                                        &F.rope_sin, &F.scores})
      n += b(*v);
    n += b(F.qa.q) + b(F.qa.d) + b(F.qa.sx) + b(F.qa.s16) + b(F.qa.qk) + b(F.qa.dk) + b(F.qa.sk16);
  }
  return n;
}

void Session::trim_scratch() {
  if (!fast_) return;
  Fast& F = *fast_;
  for (std::vector<float>* v : {&F.x, &F.h, &F.q, &F.k, &F.v, &F.att, &F.o, &F.g, &F.u, &F.wbuf, &F.rope_cos, &F.rope_sin})
    std::vector<float>().swap(*v);
  F.qa = fast::QuantAct();
#if defined(__ANDROID__) && defined(M_PURGE)
  mallopt(M_PURGE, 0);  // Android's allocator keeps freed blocks for reuse: hand them back now
#endif
}

bool Session::init(const Model& model, int64_t n_ctx, std::string* err, const SessionOptions& opt) {
  const ModelConfig& c = model.config();
  if (n_ctx <= 0) {
    *err = "n_ctx must be positive";
    return false;
  }
  model_ = &model;
  opt_ = opt;
  n_ctx_ = n_ctx;
  n_past_ = 0;
  const size_t kv = static_cast<size_t>(c.n_layer * n_ctx * c.n_head_kv * c.head_dim);
  kv16_ = opt_.fast && opt_.kv_f16;
  const size_t kv_floats = kv16_ ? (kv + 1) / 2 : kv;  // FP16: two values per float slot
  if (!k_cache_.allocate(kv_floats) || !v_cache_.allocate(kv_floats)) {
    *err = "cannot reserve the KV cache (" + std::to_string(2 * kv_floats * sizeof(float) >> 20) + " MB)";
    return false;
  }
  kv_hwm_ = 0;
  kv_limit_ = n_ctx;
  n_keep_ = -1;
  n_slides_ = n_dropped_ = 0;
  swa_floor_ = swa_held_ = 0;
  ids_.clear();
  saver_ = nullptr;
  saved_ = 0;
  edits_.clear();
  int64_t widest = c.n_embd;
  if (c.n_ff > widest) widest = c.n_ff;
  if (c.n_head * c.head_dim > widest) widest = c.n_head * c.head_dim;
  row_scratch_.assign(static_cast<size_t>(widest), 0.0f);
  fast_.reset();
  if (opt_.fast) {
    fast_.reset(new Fast);
    if (opt_.adapt_cpus) {
      const int helpers = std::max(0, opt_.prompt_helpers);
      fast_->pool.reset(new ThreadPool(opt_.n_threads + helpers));
      fast_->gov.reset(new CpuGovernor(opt_.n_threads, helpers));
    } else {
      fast_->pool.reset(new ThreadPool(opt_.n_threads, opt_.cpus, opt_.pin_caller));
    }
    fast_->isa = fast::detect_isa();
    fast_->scores.assign(static_cast<size_t>(fast_->pool->size() * kAttnTile * (c.n_head / c.n_head_kv) * n_ctx), 0.0f);
    const char* p = std::getenv("TIKAU_PROFILE");
    fast_->profile = p && p[0] == '1';
  }
  return true;
}

bool Session::embed(const int32_t* tokens, int64_t n, float* x, std::string* err) {
  const Model& M = *model_;
  const ModelConfig& c = M.config();
  for (int64_t t = 0; t < n; ++t) {
    const int32_t id = tokens[t];
    if (id < 0 || id >= c.n_vocab) {
      *err = "token id out of range: " + std::to_string(id);
      return false;
    }
    if (!dequantize_tensor_row(*M.tok_embd, id, x + t * c.n_embd)) {
      *err = "unsupported embedding type";
      return false;
    }
    if (c.embd_scale != 1.0f)
      for (int64_t i = 0; i < c.n_embd; ++i) x[t * c.n_embd + i] *= c.embd_scale;
  }
  return true;
}

bool Session::eval(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err) {
  if (!model_) {
    *err = "session not initialised";
    return false;
  }
  if (n <= 0) {
    *err = "no tokens";
    return false;
  }
  if (n_past_ + n <= kv_limit_) return eval_piece(tokens, n, all_logits, logits, err);
  if (n_keep_ < 0) {
    *err = "context full: " + std::to_string(n_past_ + n) + " > " + std::to_string(kv_limit_);
    return false;
  }
  // Fill the cache to the limit, slide, go on: the slides fall on the same tokens for any split into calls.
  std::vector<float> all;
  for (int64_t done = 0; done < n;) {
    if (n_past_ >= kv_limit_ && !slide(err)) return false;
    const int64_t m = std::min(n - done, kv_limit_ - n_past_);
    if (!eval_piece(tokens + done, m, all_logits, logits, err)) return false;
    if (all_logits) all.insert(all.end(), logits->begin(), logits->end());
    done += m;
  }
  if (all_logits) logits->swap(all);
  return true;
}

bool Session::set_window(int64_t limit, int64_t n_keep, std::string* err) {
  if (!model_) {
    *err = "session not initialised";
    return false;
  }
  if (limit == 0) limit = n_ctx_;
  if (n_keep < 0 || limit > n_ctx_ || n_keep + 2 > limit) {
    *err = "window: need 0 <= n_keep, n_keep + 2 <= limit <= n_ctx (limit " + std::to_string(limit) + ", n_keep " +
           std::to_string(n_keep) + ", n_ctx " + std::to_string(n_ctx_) + ")";
    return false;
  }
  kv_limit_ = limit;
  n_keep_ = n_keep;
  return n_past_ <= kv_limit_ || slide(err);
}

bool Session::rewind(int64_t count, std::string* err) {
  if (count < 0 || count > n_past_) {
    *err = "rewind: more positions than the cache holds";
    return false;
  }
  if (!can_end_at(n_past_ - count)) {
    *err = "rewind: too far back for this model's sliding-window layers; evaluate the text again";
    return false;
  }
  note_removed(n_past_ - count, count);
  n_past_ -= count;
  if (n_past_ == 0) swa_floor_ = swa_held_ = 0;
  return true;
}

bool Session::can_end_at(int64_t n_past) const {
  if (n_past == 0 || (swa_floor_ == 0 && swa_held_ == 0)) return true;
  return n_past >= swa_floor_ && swa_held_ <= std::max(swa_floor_, n_past + 1 - model_->config().n_swa);
}

// Free what the sliding-window layers can no longer see, if that is at least min_count positions.
void Session::free_old_local(int64_t min_count) {
  const int64_t w = model_->config().n_swa;
  if (w <= 0 || opt_.old_local == SessionOptions::OldLocal::Keep) return;
  const int64_t first = std::min(n_past_, std::max(swa_floor_, n_past_ + 1 - w - kRewindRoom));
  if (first < swa_held_ + std::max<int64_t>(1, min_count)) return;
  free_local_range(swa_held_, first);
  swa_held_ = first;
}

void Session::free_local_range(int64_t begin, int64_t end) {
  const ModelConfig& c = model_->config();
  const int64_t kv_dim = c.n_head_kv * c.head_dim;
  const size_t elem = kv16_ ? sizeof(uint16_t) : sizeof(float);
  for (int64_t l = 0; l < c.n_layer; ++l) {
    if (!c.is_swa(l)) continue;
    const size_t b0 = static_cast<size_t>((l * n_ctx_ + begin) * kv_dim), b1 = static_cast<size_t>((l * n_ctx_ + end) * kv_dim);
    for (ZeroBuffer* b : {&k_cache_, &v_cache_}) {
      if (opt_.old_local == SessionOptions::OldLocal::Poison) {
        if (kv16_) std::fill(b->data_u16() + b0, b->data_u16() + b1, static_cast<uint16_t>(0x7E00));
        else std::fill(b->data() + b0, b->data() + b1, NAN);
      } else {
        // From the start of begin's page: an earlier call left that page if it was only partly free then.
        b->release_bytes(b0 * elem - std::min(b0 * elem - static_cast<size_t>(l * n_ctx_ * kv_dim) * elem, size_t{65536}), b1 * elem);
      }
    }
  }
}

// Positions [begin, begin + count) are going away: update the token list, and what a session file still has of us.
void Session::note_removed(int64_t begin, int64_t count) {
  ids_.erase(ids_.begin() + begin, ids_.begin() + begin + count);
  const int64_t in_file = std::min(saved_, begin + count) - begin;
  if (!saver_ || in_file <= 0) return;
  edits_.push_back({begin, in_file});
  saved_ -= in_file;
}

bool Session::slide(std::string* err) {
  // Down to half of the sliding part, so slides are rare (every (limit - n_keep) / 2 tokens).
  const int64_t target = n_keep_ + (kv_limit_ - n_keep_) / 2;
  if (!drop(n_keep_, n_past_ - target, err)) return false;
  ++n_slides_;
  return true;
}

bool Session::eval_piece(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits,
                         std::string* err) {
  mem_.poll();
  const bool ok = eval_any(tokens, n, all_logits, logits, err);
  if (ok) {
    ids_.insert(ids_.end(), tokens, tokens + n);
    free_old_local(32);  // not at every token: a page holds several positions
  }
  return ok;
}

bool Session::eval_any(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err) {
  if (fast_ && fast_->gov) {
    fast_->gov->check(*fast_->pool, n);
    const double t0 = prof_now();
    const bool ok = eval_fast(tokens, n, all_logits, logits, err);
    if (ok && n == 1) fast_->gov->decode_done(*fast_->pool, prof_now() - t0);
    // Follow the cluster of the fastest planned core (re-initialised when a re-plan moves it).
    const std::vector<int>& cp = fast_->gov->cpus();
    if (!cp.empty() && cp[0] != fast_->clock_cpu) {
      fast_->clock_cpu = cp[0];
      fast_->clock.init(cp[0]);
    } else {
      fast_->clock.poll();
    }
    return ok;
  }
  return fast_ ? eval_fast(tokens, n, all_logits, logits, err) : eval_ref(tokens, n, all_logits, logits, err);
}

bool Session::eval_ref(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits,
                       std::string* err) {
  const Model& M = *model_;
  const ModelConfig& c = M.config();
  const int64_t d = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
  const int64_t q_dim = nh * hd, kv_dim = nkv * hd, group = nh / nkv;
  float* scr = row_scratch_.data();

  std::vector<float> x(static_cast<size_t>(n * d)), h(static_cast<size_t>(n * d));
  std::vector<float> q(static_cast<size_t>(n * q_dim)), k(static_cast<size_t>(n * kv_dim)),
      v(static_cast<size_t>(n * kv_dim)), att(static_cast<size_t>(n * q_dim)), o(static_cast<size_t>(n * d));
  std::vector<float> g(static_cast<size_t>(n * c.n_ff)), u(static_cast<size_t>(n * c.n_ff));
  std::vector<float> scores(static_cast<size_t>(n_past_ + n));

  if (!embed(tokens, n, x.data(), err)) return false;

  const float scale = c.attn_scale > 0.0f ? c.attn_scale : 1.0f / std::sqrt(static_cast<float>(hd));
  const float* ff = c.rope_freq_factors.empty() ? nullptr : c.rope_freq_factors.data();
  for (int64_t l = 0; l < c.n_layer; ++l) {
    const LayerWeights& L = M.layers[static_cast<size_t>(l)];
    bool ok = norm_rows(x.data(), *L.attn_norm, h.data(), n, d, c.rms_eps, scr);
    ok = ok && ref::matmul(*L.wq, h.data(), q.data(), n, scr) && add_bias(L.bq, q.data(), n, q_dim, scr);
    ok = ok && ref::matmul(*L.wk, h.data(), k.data(), n, scr) && add_bias(L.bk, k.data(), n, kv_dim, scr);
    ok = ok && ref::matmul(*L.wv, h.data(), v.data(), n, scr) && add_bias(L.bv, v.data(), n, kv_dim, scr);
    ok = ok && norm_heads(q.data(), L.attn_q_norm, n, nh, hd, c.rms_eps, scr) &&
         norm_heads(k.data(), L.attn_k_norm, n, nkv, hd, c.rms_eps, scr);
    if (!ok) {
      *err = "unsupported weight type in attention of layer " + std::to_string(l);
      return false;
    }

    float* kc = k_cache_.data() + static_cast<size_t>(l * n_ctx_ * kv_dim);
    float* vc = v_cache_.data() + static_cast<size_t>(l * n_ctx_ * kv_dim);
    const float theta = c.layer_rope_theta(l);
    for (int64_t t = 0; t < n; ++t) {
      const int64_t pos = n_past_ + t;
      ref::rope(q.data() + t * q_dim, nh, hd, c.n_rot, pos, theta, c.rope_mode, ff);
      ref::rope(k.data() + t * kv_dim, nkv, hd, c.n_rot, pos, theta, c.rope_mode, ff);
      std::memcpy(kc + pos * kv_dim, k.data() + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
      std::memcpy(vc + pos * kv_dim, v.data() + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
    }

    // Causal attention: token t attends to cache positions [p0, n_past + t], p0 = 0 or, for a sliding-window
    // layer, the oldest of the last n_swa positions.
    for (int64_t t = 0; t < n; ++t) {
      const int64_t n_kv_pos = n_past_ + t + 1;
      const int64_t p0 = c.is_swa(l) ? std::max(swa_floor_, n_kv_pos - c.n_swa) : 0;
      const int64_t cnt = n_kv_pos - p0;
      for (int64_t hh = 0; hh < nh; ++hh) {
        const float* qv = q.data() + t * q_dim + hh * hd;
        const int64_t kh = hh / group;
        for (int64_t p = p0; p < n_kv_pos; ++p) {
          const float* kv = kc + p * kv_dim + kh * hd;
          double s = 0.0;
          for (int64_t i = 0; i < hd; ++i) s += static_cast<double>(qv[i]) * kv[i];
          scores[static_cast<size_t>(p - p0)] = static_cast<float>(s) * scale;
        }
        ref::softmax_inplace(scores.data(), cnt);
        float* out = att.data() + t * q_dim + hh * hd;
        for (int64_t i = 0; i < hd; ++i) {
          double acc = 0.0;
          for (int64_t p = p0; p < n_kv_pos; ++p)
            acc += static_cast<double>(scores[static_cast<size_t>(p - p0)]) * vc[p * kv_dim + kh * hd + i];
          out[i] = static_cast<float>(acc);
        }
      }
    }
    if (!ref::matmul(*L.wo, att.data(), o.data(), n, scr) || !norm_opt(o.data(), L.attn_post_norm, n, d, c.rms_eps, scr)) {
      *err = "unsupported attn_output type";
      return false;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

    // Gated feed-forward: SwiGLU, or GeGLU (Gemma).
    ok = norm_rows(x.data(), *L.ffn_norm, h.data(), n, d, c.rms_eps, scr);
    ok = ok && ref::matmul(*L.ffn_gate, h.data(), g.data(), n, scr) && ref::matmul(*L.ffn_up, h.data(), u.data(), n, scr);
    if (!ok) {
      *err = "unsupported FFN weight type in layer " + std::to_string(l);
      return false;
    }
    if (c.gelu_ffn) ref::geglu(g.data(), u.data(), g.data(), n * c.n_ff);
    else ref::swiglu(g.data(), u.data(), g.data(), n * c.n_ff);
    if (!ref::matmul(*L.ffn_down, g.data(), o.data(), n, scr) || !norm_opt(o.data(), L.ffn_post_norm, n, d, c.rms_eps, scr)) {
      *err = "unsupported ffn_down type";
      return false;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
  }

  // Final norm and output projection (all rows, or just the last).
  const int64_t first = all_logits ? 0 : n - 1;
  const int64_t rows = n - first;
  if (!norm_rows(x.data() + first * d, *M.output_norm, h.data(), rows, d, c.rms_eps, scr)) {
    *err = "unsupported output_norm type";
    return false;
  }
  logits->assign(static_cast<size_t>(rows * c.n_vocab), 0.0f);
  if (!ref::matmul(*M.output, h.data(), logits->data(), rows, scr)) {
    *err = "unsupported output weight type";
    return false;
  }
  softcap(logits->data(), rows * c.n_vocab, c.logit_softcap);
  n_past_ += n;
  kv_hwm_ = std::max(kv_hwm_, n_past_);
  return true;
}

namespace {

// Apply a precomputed rotation (cos/sin for each of n_rot/2 frequencies) to every head of x.
void rope_apply(float* x, int64_t n_heads, int64_t head_dim, int64_t n_rot, const float* cs, const float* sn,
                ref::RopeMode mode) {
  const int64_t half = n_rot / 2;
  for (int64_t hh = 0; hh < n_heads; ++hh) {
    float* v = x + hh * head_dim;
    for (int64_t i = 0; i < half; ++i) {
      const int64_t a = mode == ref::RopeMode::Normal ? 2 * i : i;
      const int64_t b = mode == ref::RopeMode::Normal ? 2 * i + 1 : i + half;
      const float x0 = v[a], x1 = v[b];
      v[a] = x0 * cs[i] - x1 * sn[i];
      v[b] = x0 * sn[i] + x1 * cs[i];
    }
  }
}

// Close the gap [begin, begin + count) of one layer's cache of n_past positions: values move down as they are, keys
// are also rotated back by `count` positions (cs / sn: the rotation for -count), because a key carries its position.
// In place, lowest position first, so nothing is overwritten before it has been read. Positions below `held` hold nothing
// (freed) and are left alone.
inline float to_f32(float v) { return v; }
inline float to_f32(uint16_t v) { return ref::fp16_to_fp32(v); }
inline void store_f32(float v, float* p) { *p = v; }
inline void store_f32(float v, uint16_t* p) { *p = ref::fp32_to_fp16(v); }

template <class T>
void drop_layer(T* kc, T* vc, int64_t begin, int64_t count, int64_t n_past, int64_t held, int64_t nkv, int64_t hd, int64_t n_rot,
                const float* cs, const float* sn, ref::RopeMode mode, float* buf) {
  const int64_t kv_dim = nkv * hd, from = std::max(begin + count, held);
  for (int64_t p = from; p < n_past; ++p) {
    const T* src = kc + p * kv_dim;
    T* dst = kc + (p - count) * kv_dim;
    for (int64_t i = 0; i < kv_dim; ++i) buf[i] = to_f32(src[i]);
    rope_apply(buf, nkv, hd, n_rot, cs, sn, mode);
    for (int64_t i = 0; i < kv_dim; ++i) store_f32(buf[i], dst + i);
  }
  if (from < n_past)
    std::memmove(vc + (from - count) * kv_dim, vc + from * kv_dim, sizeof(T) * static_cast<size_t>((n_past - from) * kv_dim));
}

// Dot product with four partial sums (fixed order, so results do not depend on the compiler).
// The NEON versions below keep exactly these semantics: lane j of the accumulator is s_j, multiply and add are
// separate (no fused multiply-add), and the final sum is (s0 + s1) + (s2 + s3). So scalar and NEON agree bit for bit.
// They read floats: an FP16 cache is widened to float (exactly) block by block before it gets here.
inline float kv_at(const float* p, int64_t i) { return p[i]; }

template <class T>
inline float dot4(const float* a, const T* b, int64_t n);

#if defined(__ARM_NEON)
inline float hsum4(float32x4_t s) {
  return (vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1)) + (vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3));
}
inline float32x4_t kv_load4(const float* p) { return vld1q_f32(p); }
inline float32x4_t kv_load4(const uint16_t* p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
#endif

// scores[j] = dot4(q, k + j * stride, n) * scale for j in [0, count). With NEON four keys run at once so the
// additions of different keys overlap (one key alone is a single chain of dependent adds).
template <class T>
inline void dot4_rows(const float* q, const T* k, int64_t stride, int64_t n, int64_t count, float scale,
                      float* scores) {
  int64_t j = 0;
#if defined(__ARM_NEON)
  if (n % 4 == 0) {
    for (; j + 4 <= count; j += 4) {
      const T* k0 = k + j * stride;
      const T* k1 = k0 + stride;
      const T* k2 = k1 + stride;
      const T* k3 = k2 + stride;
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
      for (int64_t i = 0; i < n; i += 4) {
        const float32x4_t qv = vld1q_f32(q + i);
        a0 = vaddq_f32(a0, vmulq_f32(qv, kv_load4(k0 + i)));
        a1 = vaddq_f32(a1, vmulq_f32(qv, kv_load4(k1 + i)));
        a2 = vaddq_f32(a2, vmulq_f32(qv, kv_load4(k2 + i)));
        a3 = vaddq_f32(a3, vmulq_f32(qv, kv_load4(k3 + i)));
      }
      scores[j] = hsum4(a0) * scale;
      scores[j + 1] = hsum4(a1) * scale;
      scores[j + 2] = hsum4(a2) * scale;
      scores[j + 3] = hsum4(a3) * scale;
    }
  }
#endif
  for (; j < count; ++j) scores[j] = dot4(q, k + j * stride, n) * scale;
}

// out[i] = out[i] + w * v[i] (separate multiply and add).
template <class T>
inline void axpy(float w, const T* v, float* out, int64_t n) {
  int64_t i = 0;
#if defined(__ARM_NEON)
  const float32x4_t wv = vdupq_n_f32(w);
  for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vmulq_f32(wv, kv_load4(v + i))));
#endif
  for (; i < n; ++i) out[i] = out[i] + w * kv_at(v, i);
}

// out[i] = out[i] + (w[p] * inv) * v[p * stride + i] for p = 0, 1, ..., count - 1 in that order.
// Same additions in the same order as calling axpy per p; with NEON a 32-float slice of out stays in registers
// across all p instead of being loaded and stored once per position.
template <class T>
inline void weighted_acc(const float* w, float inv, const T* v, int64_t stride, int64_t count, float* out,
                         int64_t n) {
#if defined(__ARM_NEON)
  if (n % 32 == 0) {
    for (int64_t c = 0; c < n; c += 32) {
      float32x4_t a[8];
      for (int r = 0; r < 8; ++r) a[r] = vld1q_f32(out + c + 4 * r);
      const T* vp = v + c;
      for (int64_t p = 0; p < count; ++p, vp += stride) {
        const float32x4_t wv = vdupq_n_f32(w[p] * inv);
        for (int r = 0; r < 8; ++r) a[r] = vaddq_f32(a[r], vmulq_f32(wv, kv_load4(vp + 4 * r)));
      }
      for (int r = 0; r < 8; ++r) vst1q_f32(out + c + 4 * r, a[r]);
    }
    return;
  }
#endif
  for (int64_t p = 0; p < count; ++p) axpy(w[p] * inv, v + p * stride, out, n);
}

template <class T>
inline float dot4(const float* a, const T* b, int64_t n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 = s0 + a[i] * kv_at(b, i);
    s1 = s1 + a[i + 1] * kv_at(b, i + 1);
    s2 = s2 + a[i + 2] * kv_at(b, i + 2);
    s3 = s3 + a[i + 3] * kv_at(b, i + 3);
  }
  for (; i < n; ++i) s0 = s0 + a[i] * kv_at(b, i);
  return (s0 + s1) + (s2 + s3);
}

}  // namespace

bool Session::drop(int64_t begin, int64_t count, std::string* err) {
  if (!model_ || begin < 0 || count < 0 || begin + count > n_past_) {
    *err = "drop: positions out of range";
    return false;
  }
  if (count == 0) return true;
  if (begin + count == n_past_ && !can_end_at(begin)) {
    *err = "drop: too far back for this model's sliding-window layers; evaluate the text again";
    return false;
  }
  drop_range(begin, count);
  free_old_local(1);
  return true;
}

void Session::drop_range(int64_t begin, int64_t count) {
  const ModelConfig& c = model_->config();
  const int64_t kv_dim = c.n_head_kv * c.head_dim, half = c.n_rot / 2, left = n_past_ - count;
  const float* ff = c.rope_freq_factors.empty() ? nullptr : c.rope_freq_factors.data();
  std::vector<float> cs(static_cast<size_t>(2 * half)), sn(static_cast<size_t>(2 * half));  // [global, sliding-window]
  for (int64_t i = 0; i < 2 * half; ++i) {
    const float theta = i < half ? c.rope_theta : c.rope_theta_swa;
    const double angle = -static_cast<double>(count) * ref::rope_freq(i % half, c.n_rot, theta, ff);
    cs[static_cast<size_t>(i)] = static_cast<float>(std::cos(angle));
    sn[static_cast<size_t>(i)] = static_cast<float>(std::sin(angle));
  }
  const size_t elem = kv16_ ? sizeof(uint16_t) : sizeof(float);
  std::atomic<int64_t> next{0};
  auto job = [&](int, int) {
    std::vector<float> buf(static_cast<size_t>(kv_dim));
    for (int64_t l; (l = next.fetch_add(1, std::memory_order_relaxed)) < c.n_layer;) {
      const size_t off = static_cast<size_t>(l * n_ctx_ * kv_dim);
      const float* lcs = cs.data() + (c.is_swa(l) ? half : 0);
      const float* lsn = sn.data() + (c.is_swa(l) ? half : 0);
      const int64_t held = c.is_swa(l) ? swa_held_ : 0;
      if (kv16_)
        drop_layer(k_cache_.data_u16() + off, v_cache_.data_u16() + off, begin, count, n_past_, held, c.n_head_kv,
                   c.head_dim, c.n_rot, lcs, lsn, c.rope_mode, buf.data());
      else
        drop_layer(k_cache_.data() + off, v_cache_.data() + off, begin, count, n_past_, held, c.n_head_kv, c.head_dim,
                   c.n_rot, lcs, lsn, c.rope_mode, buf.data());
      const size_t b0 = (off + static_cast<size_t>(left * kv_dim)) * elem;
      const size_t b1 = (off + static_cast<size_t>(kv_hwm_ * kv_dim)) * elem;
      k_cache_.release_bytes(b0, b1);
      v_cache_.release_bytes(b0, b1);
    }
  };
  if (fast_) fast_->pool->run(job);
  else job(0, 1);
  if (c.n_swa > 0) {
    // Where a position is after the gap has closed (inside the gap: at its start).
    auto moved = [&](int64_t p) { return p <= begin ? p : std::max(begin, p - count); };
    // What the next token would have seen is all that the text after the gap may see of the text before it. This depends
    // only on the token count, never on what happens to be freed already, so results do not depend on how the text was
    // split into evals. Forgetting the end (begin + count == n_past_) is a rewind: the window moves back.
    if (left > begin) swa_floor_ = moved(std::max(swa_floor_, n_past_ + 1 - c.n_swa));
    swa_held_ = moved(swa_held_);
    if (left == 0) swa_floor_ = swa_held_ = 0;
  }
  note_removed(begin, count);
  n_past_ = kv_hwm_ = left;
  n_dropped_ += count;
}

bool Session::eval_fast(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits,
                        std::string* err) {
  const Model& M = *model_;
  const ModelConfig& c = M.config();
  Fast& F = *fast_;
  ThreadPool& pool = *F.pool;
  const int64_t d = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, ff = c.n_ff;
  const int64_t q_dim = nh * hd, kv_dim = nkv * hd, group = nh / nkv, half = c.n_rot / 2;
  float* scr = row_scratch_.data();

  auto sized = [](std::vector<float>& b, int64_t count) {
    if (b.size() < static_cast<size_t>(count)) b.resize(static_cast<size_t>(count));
    return b.data();
  };
  float* x = sized(F.x, n * d);
  float* h = sized(F.h, n * d);
  float* q = sized(F.q, n * q_dim);
  float* k = sized(F.k, n * kv_dim);
  float* v = sized(F.v, n * kv_dim);
  float* att = sized(F.att, n * q_dim);
  float* o = sized(F.o, n * d);
  float* g = sized(F.g, n * ff);
  float* u = sized(F.u, n * ff);
  float* wbuf = sized(F.wbuf, std::max(d, q_dim));
  // Two angle tables: [0, n*half) for layers at rope_theta, [n*half, 2*n*half) for sliding-window layers.
  float* rc = sized(F.rope_cos, 2 * n * half);
  float* rs = sized(F.rope_sin, 2 * n * half);

  // Quantize the activations once, then run every matmul that reads them. Weight types without a quantized
  // kernel fall back to the reference matmul.
  auto quantize = [&](const float* X, int64_t n_in) { fast::quantize_act(X, n, n_in, &F.qa, F.isa, &pool); };
  auto mm = [&](const Tensor& W, const float* X, float* Y) {
    if (fast::uses_k_act(W.type) && !F.qa.has_k()) fast::quantize_act_k(X, &F.qa, F.isa, &pool);  // first K-quant reader
    fast::interleave_act(W.type, &F.qa, F.isa, &pool);
    if (fast::matmul(W, F.qa, Y, pool, F.isa)) return true;
    return ref::matmul(W, X, Y, n, scr);
  };

  if (!embed(tokens, n, x, err)) return false;
  double tm = F.profile ? prof_now() : 0.0;
  auto mark = [&](int s) {
    if (!F.profile) return;
    const double t = prof_now();
    F.t_stage[s] += t - tm;
    tm = t;
  };

  // Rotation angles depend only on the position: compute them once per token, not per layer and head.
  const float* ff_rope = c.rope_freq_factors.empty() ? nullptr : c.rope_freq_factors.data();
  for (int tab = 0; tab < (c.n_swa > 0 ? 2 : 1); ++tab) {
    const float theta = tab == 0 ? c.rope_theta : c.rope_theta_swa;
    for (int64_t t = 0; t < n; ++t) {
      const int64_t pos = n_past_ + t;
      for (int64_t i = 0; i < half; ++i) {
        const double angle = static_cast<double>(pos) * ref::rope_freq(i, c.n_rot, theta, ff_rope);
        rc[(tab * n + t) * half + i] = static_cast<float>(std::cos(angle));
        rs[(tab * n + t) * half + i] = static_cast<float>(std::sin(angle));
      }
    }
  }

  const float scale = c.attn_scale > 0.0f ? c.attn_scale : 1.0f / std::sqrt(static_cast<float>(hd));
  for (int64_t l = 0; l < c.n_layer; ++l) {
    const LayerWeights& L = M.layers[static_cast<size_t>(l)];
    bool ok = norm_rows(x, *L.attn_norm, h, n, d, c.rms_eps, wbuf, &pool);
    mark(7);
    if (ok) quantize(h, d);
    mark(0);
    ok = ok && mm(*L.wq, h, q) && add_bias(L.bq, q, n, q_dim, wbuf);
    ok = ok && mm(*L.wk, h, k) && add_bias(L.bk, k, n, kv_dim, wbuf);
    ok = ok && mm(*L.wv, h, v) && add_bias(L.bv, v, n, kv_dim, wbuf);
    mark(1);
    ok = ok && norm_heads(q, L.attn_q_norm, n, nh, hd, c.rms_eps, wbuf, &pool) &&
         norm_heads(k, L.attn_k_norm, n, nkv, hd, c.rms_eps, wbuf, &pool);
    if (!ok) {
      *err = "unsupported weight type in attention of layer " + std::to_string(l);
      return false;
    }

    const size_t layer_off = static_cast<size_t>(l * n_ctx_ * kv_dim);
    float* kc = kv16_ ? nullptr : k_cache_.data() + layer_off;
    float* vc = kv16_ ? nullptr : v_cache_.data() + layer_off;
    uint16_t* kc16 = kv16_ ? k_cache_.data_u16() + layer_off : nullptr;
    uint16_t* vc16 = kv16_ ? v_cache_.data_u16() + layer_off : nullptr;
    const bool swa = c.is_swa(l);
    const float* lrc = rc + (swa ? n * half : 0);
    const float* lrs = rs + (swa ? n * half : 0);
    parallel_ranges(&pool, n, kTokenStep, [&](int64_t t0, int64_t t1) {
      for (int64_t t = t0; t < t1; ++t) {
        const int64_t pos = n_past_ + t;
        rope_apply(q + t * q_dim, nh, hd, c.n_rot, lrc + t * half, lrs + t * half, c.rope_mode);
        rope_apply(k + t * kv_dim, nkv, hd, c.n_rot, lrc + t * half, lrs + t * half, c.rope_mode);
        if (kv16_) {
          for (int64_t i = 0; i < kv_dim; ++i) {
            kc16[pos * kv_dim + i] = ref::fp32_to_fp16(k[t * kv_dim + i]);
            vc16[pos * kv_dim + i] = ref::fp32_to_fp16(v[t * kv_dim + i]);
          }
        } else {
          std::memcpy(kc + pos * kv_dim, k + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
          std::memcpy(vc + pos * kv_dim, v + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
        }
      }
    });

    mark(7);
    // Causal attention. A work item is (tile of kAttnTile tokens, KV head kh); its queries are those tokens times
    // the `group` query heads that share kh. Keys and values are read in kAttnBlock-position blocks and each block
    // is used by every query of the item while it is in L1, instead of every query streaming the whole cache from
    // DRAM. Per query the arithmetic and its order are exactly those of one query at a time. Later tiles attend to
    // more positions, so items are dealt out round-robin to balance the threads.
    const int64_t n_tiles = (n + kAttnTile - 1) / kAttnTile, n_items = n_tiles * nkv;
    const int64_t n_q_max = kAttnTile * group;
    std::atomic<int64_t> next_item{0};
    const bool dyn = fast::dynamic_split(n);
    pool.run([&](int tid, int nth) {
      float* S = F.scores.data() + static_cast<size_t>(tid * n_q_max * n_ctx_);
      std::vector<float> inv(static_cast<size_t>(n_q_max));
      // FP16 cache: each block of keys / values is widened to FP32 once here and then read by every query of the item
      // (up to kAttnTile * group of them) instead of each query converting it again. Widening is exact, so the
      // results are the same either way.
      std::vector<float> blk(kv16_ ? static_cast<size_t>(kAttnBlock * hd) : 0);
      auto widen = [&](const uint16_t* src, int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; ++p) {
          const uint16_t* r = src + p * kv_dim;
          float* o = blk.data() + (p - p0) * hd;
          int64_t i = 0;
#if defined(__ARM_NEON)
          for (; i + 4 <= hd; i += 4) vst1q_f32(o + i, kv_load4(r + i));
#endif
          for (; i < hd; ++i) o[i] = ref::fp16_to_fp32(r[i]);
        }
      };
      // Items are taken from a shared counter, largest (latest tiles) first, so a slow thread takes fewer and no
      // thread is left with a big item at the end; for one-token decode (or TIKAU_SPLIT=static): round-robin.
      for (int64_t k = dyn ? next_item.fetch_add(1, std::memory_order_relaxed) : tid; k < n_items;
           k = dyn ? next_item.fetch_add(1, std::memory_order_relaxed) : k + nth) {
        const int64_t it = dyn ? n_items - 1 - k : k;
        const int64_t t0 = (it / nkv) * kAttnTile, kh = it % nkv;
        const int64_t nq = std::min(kAttnTile, n - t0) * group;
        const int64_t kv_end = n_past_ + t0 + nq / group;  // positions seen by the tile's last token
        auto tok = [&](int64_t j) { return t0 + j / group; };
        auto head = [&](int64_t j) { return kh * group + j % group; };
        auto len = [&](int64_t j) { return n_past_ + tok(j) + 1; };
        // First visible position: 0, or on a sliding-window layer the oldest of the last n_swa.
        auto lo = [&](int64_t j) { return swa ? std::max(swa_floor_, len(j) - c.n_swa) : int64_t{0}; };
        const int64_t b_first = (lo(0) / kAttnBlock) * kAttnBlock;  // query 0 has the smallest window start
        const float* kb = kv16_ ? nullptr : kc + kh * hd;
        const float* vb = kv16_ ? nullptr : vc + kh * hd;
        const uint16_t* kb16 = kv16_ ? kc16 + kh * hd : nullptr;
        const uint16_t* vb16 = kv16_ ? vc16 + kh * hd : nullptr;

        for (int64_t p0 = b_first; p0 < kv_end; p0 += kAttnBlock) {
          if (kv16_) widen(kb16, p0, std::min(p0 + kAttnBlock, kv_end));
          for (int64_t j = 0; j < nq; ++j) {
            const int64_t a = std::max(p0, lo(j));
            const int64_t cnt = std::min(p0 + kAttnBlock, len(j)) - a;
            if (cnt > 0) {
              const float* qj = q + tok(j) * q_dim + head(j) * hd;
              if (kv16_) dot4_rows(qj, blk.data() + (a - p0) * hd, hd, hd, cnt, scale, S + j * n_ctx_ + a);
              else dot4_rows(qj, kb + a * kv_dim, kv_dim, hd, cnt, scale, S + j * n_ctx_ + a);
            }
          }
        }

        for (int64_t j = 0; j < nq; ++j) {
          float* s = S + j * n_ctx_;
          const int64_t m = len(j);
          float mx = -INFINITY;
          for (int64_t p = lo(j); p < m; ++p) mx = std::max(mx, s[p]);
          float sum = 0.0f;
          for (int64_t p = lo(j); p < m; ++p) {
            s[p] = std::exp(s[p] - mx);
            sum = sum + s[p];
          }
          inv[static_cast<size_t>(j)] = 1.0f / sum;
          float* out = att + tok(j) * q_dim + head(j) * hd;
          for (int64_t i = 0; i < hd; ++i) out[i] = 0.0f;
        }

        for (int64_t p0 = b_first; p0 < kv_end; p0 += kAttnBlock) {
          if (kv16_) widen(vb16, p0, std::min(p0 + kAttnBlock, kv_end));
          for (int64_t j = 0; j < nq; ++j) {
            const int64_t a = std::max(p0, lo(j));
            const int64_t cnt = std::min(p0 + kAttnBlock, len(j)) - a;
            if (cnt > 0) {
              float* oj = att + tok(j) * q_dim + head(j) * hd;
              if (kv16_) weighted_acc(S + j * n_ctx_ + a, inv[static_cast<size_t>(j)], blk.data() + (a - p0) * hd, hd, cnt, oj, hd);
              else weighted_acc(S + j * n_ctx_ + a, inv[static_cast<size_t>(j)], vb + a * kv_dim, kv_dim, cnt, oj, hd);
            }
          }
        }
      }
    });

    mark(2);
    quantize(att, q_dim);
    mark(0);
    if (!mm(*L.wo, att, o) || !norm_opt(o, L.attn_post_norm, n, d, c.rms_eps, wbuf, &pool)) {
      *err = "unsupported attn_output type";
      return false;
    }
    mark(3);
    for (int64_t i = 0; i < n * d; ++i) x[i] += o[i];

    // Gated feed-forward: SwiGLU, or GeGLU (Gemma).
    ok = norm_rows(x, *L.ffn_norm, h, n, d, c.rms_eps, wbuf, &pool);
    mark(7);
    if (ok) quantize(h, d);
    mark(0);
    ok = ok && mm(*L.ffn_gate, h, g) && mm(*L.ffn_up, h, u);
    mark(4);
    if (!ok) {
      *err = "unsupported FFN weight type in layer " + std::to_string(l);
      return false;
    }
    parallel_ranges(&pool, n, kTokenStep, [&](int64_t t0, int64_t t1) {
      if (c.gelu_ffn) ref::geglu(g + t0 * ff, u + t0 * ff, g + t0 * ff, (t1 - t0) * ff);
      else ref::swiglu(g + t0 * ff, u + t0 * ff, g + t0 * ff, (t1 - t0) * ff);
    });
    mark(7);
    quantize(g, ff);
    mark(0);
    if (!mm(*L.ffn_down, g, o) || !norm_opt(o, L.ffn_post_norm, n, d, c.rms_eps, wbuf, &pool)) {
      *err = "unsupported ffn_down type";
      return false;
    }
    mark(5);
    for (int64_t i = 0; i < n * d; ++i) x[i] += o[i];
  }

  // Final norm and output projection (all rows, or just the last).
  const int64_t first = all_logits ? 0 : n - 1;
  const int64_t rows = n - first;
  if (!norm_rows(x + first * d, *M.output_norm, h, rows, d, c.rms_eps, wbuf)) {
    *err = "unsupported output_norm type";
    return false;
  }
  logits->assign(static_cast<size_t>(rows * c.n_vocab), 0.0f);
  mark(7);
  fast::quantize_act(h, rows, d, &F.qa, F.isa);
  // The output layer gets the per-256 activations only if its type requires them: logits are the most sensitive
  // to activation rounding (per-256 here cost +0.2% perplexity on Qwen2.5-1.5B Q4_0, top-1 match 97.9% -> 95.3%).
  if (fast::needs_k_act(M.output->type)) fast::quantize_act_k(h, &F.qa, F.isa);
  if (!fast::matmul(*M.output, F.qa, logits->data(), pool, F.isa) &&
      !ref::matmul(*M.output, h, logits->data(), rows, scr)) {
    *err = "unsupported output weight type";
    return false;
  }
  softcap(logits->data(), rows * c.n_vocab, c.logit_softcap);
  mark(6);
  n_past_ += n;
  kv_hwm_ = std::max(kv_hwm_, n_past_);
  return true;
}

int32_t argmax(const float* logits, int64_t n) {
  int64_t best = 0;
  for (int64_t i = 1; i < n; ++i)
    if (logits[i] > logits[best]) best = i;
  return static_cast<int32_t>(best);
}

}  // namespace tikau
