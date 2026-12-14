#include "mie/model.h"

#include <cmath>
#include <cstring>

namespace mie {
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

// y[t] = rmsnorm(x[t]) * w  for each of n rows; w may be F32 or F16.
bool norm_rows(const float* x, const Tensor& w, float* y, int64_t n, int64_t d, float eps, float* wbuf) {
  if (!ref::dequantize_row(w.type, w.data, wbuf, d)) return false;
  for (int64_t t = 0; t < n; ++t) ref::rmsnorm(x + t * d, wbuf, y + t * d, d, eps);
  return true;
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
  else if (a == "qwen2") cfg_.rope_mode = ref::RopeMode::NeoX;
  else {
    *err = "unsupported architecture '" + a + "' (llama, qwen2 are implemented)";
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
    if (!err->empty()) return false;
    if (!check_shape(L.wq, d, q_dim, err) || !check_shape(L.wk, d, kv_dim, err) ||
        !check_shape(L.wv, d, kv_dim, err) || !check_shape(L.wo, q_dim, d, err) ||
        !check_shape(L.ffn_gate, d, cfg_.n_ff, err) || !check_shape(L.ffn_up, d, cfg_.n_ff, err) ||
        !check_shape(L.ffn_down, cfg_.n_ff, d, err))
      return false;
  }
  return true;
}

bool Session::init(const Model& model, int64_t n_ctx, std::string* err) {
  const ModelConfig& c = model.config();
  if (n_ctx <= 0) {
    *err = "n_ctx must be positive";
    return false;
  }
  model_ = &model;
  n_ctx_ = n_ctx;
  n_past_ = 0;
  const size_t kv = static_cast<size_t>(c.n_layer * n_ctx * c.n_head_kv * c.head_dim);
  k_cache_.assign(kv, 0.0f);
  v_cache_.assign(kv, 0.0f);
  int64_t widest = c.n_embd;
  if (c.n_ff > widest) widest = c.n_ff;
  if (c.n_head * c.head_dim > widest) widest = c.n_head * c.head_dim;
  row_scratch_.assign(static_cast<size_t>(widest), 0.0f);
  return true;
}

bool Session::eval(const int32_t* tokens, int64_t n, bool all_logits, std::vector<float>* logits, std::string* err) {
  const Model& M = *model_;
  const ModelConfig& c = M.config();
  if (n <= 0) {
    *err = "no tokens";
    return false;
  }
  if (n_past_ + n > n_ctx_) {
    *err = "context full: " + std::to_string(n_past_ + n) + " > " + std::to_string(n_ctx_);
    return false;
  }
  const int64_t d = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
  const int64_t q_dim = nh * hd, kv_dim = nkv * hd, group = nh / nkv;
  float* scr = row_scratch_.data();

  std::vector<float> x(static_cast<size_t>(n * d)), h(static_cast<size_t>(n * d));
  std::vector<float> q(static_cast<size_t>(n * q_dim)), k(static_cast<size_t>(n * kv_dim)),
      v(static_cast<size_t>(n * kv_dim)), att(static_cast<size_t>(n * q_dim)), o(static_cast<size_t>(n * d));
  std::vector<float> g(static_cast<size_t>(n * c.n_ff)), u(static_cast<size_t>(n * c.n_ff));
  std::vector<float> scores(static_cast<size_t>(n_past_ + n));

  // Token embeddings.
  const size_t erb = M.tok_embd->row_bytes();
  for (int64_t t = 0; t < n; ++t) {
    const int32_t id = tokens[t];
    if (id < 0 || id >= c.n_vocab) {
      *err = "token id out of range: " + std::to_string(id);
      return false;
    }
    const auto* row = static_cast<const uint8_t*>(M.tok_embd->data) + static_cast<size_t>(id) * erb;
    if (!ref::dequantize_row(M.tok_embd->type, row, x.data() + t * d, d)) {
      *err = "unsupported embedding type";
      return false;
    }
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  for (int64_t l = 0; l < c.n_layer; ++l) {
    const LayerWeights& L = M.layers[static_cast<size_t>(l)];
    bool ok = norm_rows(x.data(), *L.attn_norm, h.data(), n, d, c.rms_eps, scr);
    ok = ok && ref::matmul(*L.wq, h.data(), q.data(), n, scr) && add_bias(L.bq, q.data(), n, q_dim, scr);
    ok = ok && ref::matmul(*L.wk, h.data(), k.data(), n, scr) && add_bias(L.bk, k.data(), n, kv_dim, scr);
    ok = ok && ref::matmul(*L.wv, h.data(), v.data(), n, scr) && add_bias(L.bv, v.data(), n, kv_dim, scr);
    if (!ok) {
      *err = "unsupported weight type in attention of layer " + std::to_string(l);
      return false;
    }

    float* kc = k_cache_.data() + static_cast<size_t>(l * n_ctx_ * kv_dim);
    float* vc = v_cache_.data() + static_cast<size_t>(l * n_ctx_ * kv_dim);
    for (int64_t t = 0; t < n; ++t) {
      const int64_t pos = n_past_ + t;
      ref::rope(q.data() + t * q_dim, nh, hd, c.n_rot, pos, c.rope_theta, c.rope_mode);
      ref::rope(k.data() + t * kv_dim, nkv, hd, c.n_rot, pos, c.rope_theta, c.rope_mode);
      std::memcpy(kc + pos * kv_dim, k.data() + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
      std::memcpy(vc + pos * kv_dim, v.data() + t * kv_dim, sizeof(float) * static_cast<size_t>(kv_dim));
    }

    // Causal attention: token t attends to cache positions [0, n_past + t].
    for (int64_t t = 0; t < n; ++t) {
      const int64_t n_kv_pos = n_past_ + t + 1;
      for (int64_t hh = 0; hh < nh; ++hh) {
        const float* qv = q.data() + t * q_dim + hh * hd;
        const int64_t kh = hh / group;
        for (int64_t p = 0; p < n_kv_pos; ++p) {
          const float* kv = kc + p * kv_dim + kh * hd;
          double s = 0.0;
          for (int64_t i = 0; i < hd; ++i) s += static_cast<double>(qv[i]) * kv[i];
          scores[static_cast<size_t>(p)] = static_cast<float>(s) * scale;
        }
        ref::softmax_inplace(scores.data(), n_kv_pos);
        float* out = att.data() + t * q_dim + hh * hd;
        for (int64_t i = 0; i < hd; ++i) {
          double acc = 0.0;
          for (int64_t p = 0; p < n_kv_pos; ++p) acc += static_cast<double>(scores[static_cast<size_t>(p)]) * vc[p * kv_dim + kh * hd + i];
          out[i] = static_cast<float>(acc);
        }
      }
    }
    if (!ref::matmul(*L.wo, att.data(), o.data(), n, scr)) {
      *err = "unsupported attn_output type";
      return false;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

    // SwiGLU feed-forward.
    ok = norm_rows(x.data(), *L.ffn_norm, h.data(), n, d, c.rms_eps, scr);
    ok = ok && ref::matmul(*L.ffn_gate, h.data(), g.data(), n, scr) && ref::matmul(*L.ffn_up, h.data(), u.data(), n, scr);
    if (!ok) {
      *err = "unsupported FFN weight type in layer " + std::to_string(l);
      return false;
    }
    ref::swiglu(g.data(), u.data(), g.data(), n * c.n_ff);
    if (!ref::matmul(*L.ffn_down, g.data(), o.data(), n, scr)) {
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
  n_past_ += n;
  return true;
}

int32_t argmax(const float* logits, int64_t n) {
  int64_t best = 0;
  for (int64_t i = 1; i < n; ++i)
    if (logits[i] > logits[best]) best = i;
  return static_cast<int32_t>(best);
}

}  // namespace mie
