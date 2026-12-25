// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_run: drive the engine from the command line.
//   options (anywhere): --ref (reference FP32 path, as used by the golden checks; default is the fast path)
//                       -t N (threads, default 1)   --cpus 6,7 (pin threads to these CPUs)
//                       --adapt (follow the fastest allowed cores, at most N threads; see cpu_governor.h)
//                       --kv-f16 (fast path: FP16 KV cache)
//                       --window N [--keep K] (generate, perplexity: at most N cache positions; when full, keep the
//                         first K and the newest half of the rest, see Session::set_window)
//                       --refill (perplexity with --window: instead of sliding, evaluate the kept text again from an
//                         empty cache: the slow, exact alternative, as a quality baseline)
//                       --score-from N (perplexity: score from position N of every chunk, not from its middle)
//                       --lookup (generate: guess repeated phrases and check several tokens per pass; same output)
//                       --state FILE [--save-every N] (generate: keep the session in FILE, saved during the prompt and
//                         every N new tokens (default 32); run again after a kill to go on from the last save)
//                       --temp T [--top-k K] [--top-p P] [--repeat-penalty R] [--seed S] (generate, chat: random choice
//                         instead of the most likely token; see sampler.h. The same seed gives the same text)
//                       --json FILE (generate, chat: every answer is JSON that fits the schema in FILE; see json_schema.h)
//                       --mem-rule [--mem-threshold MB] [--meminfo FILE] (generate: watch the phone's memory, see
//                         memory_governor.h; --keep K applies; FILE replaces /proc/meminfo for tests)
//   tikau_run tokenize <model.gguf> <text>                    print token ids (special tokens parsed)
//   tikau_run logits   <model.gguf> <out.f32> <id> [id ...]   write n_tokens x n_vocab float32 logits
//   tikau_run generate <model.gguf> <prompt> [n_new]          greedy decode; prints ids, text and speed
//   tikau_run chat     <model.gguf> <questions> [n_new]       one question per line, each answered with the chat so far in
//                                                           view; prints what was read and what was taken over.
//                                                           --state FILE keeps it (run again after a kill), --ctx N sets
//                                                           the context (default 2048), --reread reads the whole chat for
//                                                           every question (to compare)
//   tikau_run dequant  <model.gguf> <tensor> <out.f32>         write one tensor dequantized to float32
//   tikau_run perplexity <model.gguf> <text> [n_ctx] [chunks] perplexity, same method as llama-perplexity
// Text arguments may use \n, \t and \\ escapes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "tikau/chat.h"
#include "tikau/gguf.h"
#include "tikau/json_schema.h"
#include "tikau/lookup.h"
#include "tikau/model.h"
#include "tikau/pack.h"
#include "tikau/resumable.h"
#include "tikau/session_file.h"
#include "tikau/tokenizer.h"

namespace {

std::string unescape(const char* s) {
  std::string out;
  for (; *s; ++s) {
    if (s[0] == '\\' && s[1] == 'n') { out.push_back('\n'); ++s; }
    else if (s[0] == '\\' && s[1] == 't') { out.push_back('\t'); ++s; }
    else if (s[0] == '\\' && s[1] == '\\') { out.push_back('\\'); ++s; }
    else out.push_back(*s);
  }
  return out;
}

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  tikau_run tokenize <model.gguf> <text>\n"
               "  tikau_run logits   <model.gguf> <out.f32> <id> [id ...]\n"
               "  tikau_run generate <model.gguf> <prompt> [n_new]\n"
               "  tikau_run chat     <model.gguf> <questions file> [n_new]\n"
               "  tikau_run perplexity <model.gguf> <text file> [n_ctx=512] [max_chunks] [first_chunk] [per_token.txt]\n"
               "  tikau_run dequant  <model.gguf> <tensor> <out.f32>\n");
  return 2;
}

std::vector<int> parse_cpus(const char* s) {
  std::vector<int> cpus;
  for (const char* p = s; *p;) {
    cpus.push_back(std::atoi(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return cpus;
}

}  // namespace

int main(int argc_in, char** argv_in) {
  // Pull the options out; what is left is positional.
  tikau::SessionOptions opt;
  int64_t window = 0, keep = 0;
  int64_t score_from = -1;
  bool refill = false, lookup = false;
  std::string state;
  int64_t chat_ctx = 2048;
  bool reread = false;
  tikau::Sampling sampling;
  std::string json_file;
  int save_every = 32;
  bool mem_rule = false;
  int64_t mem_threshold_mb = 0;
  std::string meminfo = "/proc/meminfo";
  std::vector<char*> pos;
  for (int i = 0; i < argc_in; ++i) {
    const std::string a = argv_in[i];
    if (a == "--ref") opt.fast = false;
    else if ((a == "-t" || a == "--threads") && i + 1 < argc_in) opt.n_threads = std::atoi(argv_in[++i]);
    else if (a == "--cpus" && i + 1 < argc_in) { opt.cpus = parse_cpus(argv_in[++i]); opt.pin_caller = true; }
    else if (a == "--adapt") opt.adapt_cpus = true;
    else if (a == "--helpers" && i + 1 < argc_in) opt.prompt_helpers = std::atoi(argv_in[++i]);
    else if (a == "--kv-f16") opt.kv_f16 = true;
    else if (a == "--window" && i + 1 < argc_in) window = std::atoi(argv_in[++i]);
    else if (a == "--keep" && i + 1 < argc_in) keep = std::atoi(argv_in[++i]);
    else if (a == "--refill") refill = true;
    else if (a == "--score-from" && i + 1 < argc_in) score_from = std::atoi(argv_in[++i]);
    else if (a == "--reread") reread = true;
    else if (a == "--temp" && i + 1 < argc_in) sampling.temperature = static_cast<float>(std::atof(argv_in[++i]));
    else if (a == "--top-k" && i + 1 < argc_in) sampling.top_k = std::atoi(argv_in[++i]);
    else if (a == "--top-p" && i + 1 < argc_in) sampling.top_p = static_cast<float>(std::atof(argv_in[++i]));
    else if (a == "--repeat-penalty" && i + 1 < argc_in) sampling.repeat_penalty = static_cast<float>(std::atof(argv_in[++i]));
    else if (a == "--seed" && i + 1 < argc_in) sampling.seed = std::strtoull(argv_in[++i], nullptr, 10);
    else if (a == "--ctx" && i + 1 < argc_in) chat_ctx = std::atoi(argv_in[++i]);
    else if (a == "--json" && i + 1 < argc_in) json_file = argv_in[++i];
    else if (a == "--lookup") lookup = true;
    else if (a == "--mem-rule") mem_rule = true;
    else if (a == "--mem-threshold" && i + 1 < argc_in) mem_threshold_mb = std::atoi(argv_in[++i]);
    else if (a == "--meminfo" && i + 1 < argc_in) meminfo = argv_in[++i];
    else if (a == "--state" && i + 1 < argc_in) state = argv_in[++i];
    else if (a == "--save-every" && i + 1 < argc_in) save_every = std::max(1, std::atoi(argv_in[++i]));
    else pos.push_back(argv_in[i]);
  }
  const int argc = static_cast<int>(pos.size());
  char** argv = pos.data();
  if (argc < 4) return usage();
  const std::string mode = argv[1];
  std::string err;
  tikau::GGUFFile gguf;
  if (!gguf.load(argv[2], &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }

  if (mode == "tokenize") {
    tikau::Tokenizer tok;
    if (!tok.load(gguf, &err)) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    for (int32_t id : tok.encode(unescape(argv[3]), true)) std::printf("%d ", id);
    std::printf("\n");
    return 0;
  }

  if (mode == "dequant") {
    if (argc < 5) return usage();
    const tikau::Tensor* t = gguf.find_tensor(argv[3]);
    if (!t) {
      std::fprintf(stderr, "no tensor %s\n", argv[3]);
      return 1;
    }
    std::vector<float> row(static_cast<size_t>(t->ne[0]));
    FILE* f = std::fopen(argv[4], "wb");
    if (!f) return 1;
    for (int64_t r = 0; r < t->nrows(); ++r) {
      if (!tikau::dequantize_tensor_row(*t, r, row.data())) {
        std::fprintf(stderr, "cannot dequantize type %s\n", tikau::type_traits(t->type).name);
        std::fclose(f);
        return 1;
      }
      std::fwrite(row.data(), sizeof(float), row.size(), f);
    }
    std::fclose(f);
    std::printf("%s %s rows=%lld\n", t->name.c_str(), tikau::type_traits(t->type).name, static_cast<long long>(t->nrows()));
    return 0;
  }

  tikau::Model model;
  if (!model.load(gguf, &err)) {
    std::fprintf(stderr, "model: %s\n", err.c_str());
    return 1;
  }
  const tikau::ModelConfig& c = model.config();

  if (mode == "logits") {
    if (argc < 5) return usage();
    std::vector<int32_t> ids;
    for (int i = 4; i < argc; ++i) ids.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    tikau::Session s;
    std::vector<float> logits;
    if (!s.init(model, static_cast<int64_t>(ids.size()), &err, opt) ||
        !s.eval(ids.data(), static_cast<int64_t>(ids.size()), true, &logits, &err)) {
      std::fprintf(stderr, "eval: %s\n", err.c_str());
      return 1;
    }
    FILE* f = std::fopen(argv[3], "wb");
    if (!f || std::fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
      std::fprintf(stderr, "cannot write %s\n", argv[3]);
      return 1;
    }
    std::fclose(f);
    std::printf("wrote %zu x %lld logits\n", ids.size(), static_cast<long long>(c.n_vocab));
    return 0;
  }

  if (mode == "perplexity") {
    // Same method as llama.cpp's llama-perplexity, so the numbers compare directly: tokenize the whole file
    // (BOS per the model), split into n_ctx-token chunks, evaluate each chunk from an empty cache, and score only
    // the second half (positions n_ctx/2 .. n_ctx-2 predict the next token), so every scored token has at least
    // n_ctx/2 tokens of context. The first token of a chunk becomes BOS if the model adds one.
    tikau::Tokenizer tok;
    if (!tok.load(gguf, &err)) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    FILE* f = std::fopen(argv[3], "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", argv[3]);
      return 1;
    }
    std::string text;
    char buf[1 << 16];
    for (size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, r);
    std::fclose(f);
    const int64_t n_ctx = argc > 4 ? std::atoi(argv[4]) : 512;
    const std::vector<int32_t> tokens = tok.encode(text, false);
    const int64_t total_chunks = static_cast<int64_t>(tokens.size()) / n_ctx;
    const int64_t ch0 = argc > 6 ? std::atoi(argv[6]) : 0;  // first chunk, to split a run across processes
    int64_t n_chunks = total_chunks - ch0;
    if (argc > 5 && std::atoi(argv[5]) > 0 && std::atoi(argv[5]) < n_chunks) n_chunks = std::atoi(argv[5]);
    FILE* per_tok = argc > 7 ? std::fopen(argv[7], "w") : nullptr;  // optional: chunk position nll top1 per line
    std::printf("%zu tokens, %lld chunks of %lld\n", tokens.size(), static_cast<long long>(n_chunks),
                static_cast<long long>(n_ctx));
    tikau::Session s;
    if (!s.init(model, window > 0 ? window : n_ctx, &err, opt) || (window > 0 && !s.set_window(window, keep, &err))) {
      std::fprintf(stderr, "session: %s\n", err.c_str());
      return 1;
    }
    const int64_t first = score_from >= 0 ? std::min(score_from, n_ctx - 1) : n_ctx / 2, V = c.n_vocab;
    double nll = 0.0, nll2 = 0.0;
    int64_t count = 0;
    std::vector<float> logits;
    // Evaluate chunk[i, i + m). With --refill, make room by starting over with the first `keep` tokens and the newest
    // half of the rest, the text a slide would keep.
    std::vector<int32_t> held;
    int64_t refills = 0;
    auto feed = [&](const int32_t* t, int64_t m, bool all) {
      if (!refill || window <= 0) return s.eval(t, m, all, &logits, &err);
      std::vector<float> out;
      for (int64_t done = 0; done < m;) {
        if (static_cast<int64_t>(held.size()) >= window) {
          held.erase(held.begin() + keep, held.end() - (window - keep) / 2);
          s.reset();
          ++refills;
          if (!s.eval(held.data(), static_cast<int64_t>(held.size()), false, &logits, &err)) return false;
        }
        const int64_t k = std::min(m - done, window - static_cast<int64_t>(held.size()));
        if (!s.eval(t + done, k, all, &logits, &err)) return false;
        held.insert(held.end(), t + done, t + done + k);
        if (all) out.insert(out.end(), logits.begin(), logits.end());
        done += k;
      }
      if (all) logits.swap(out);
      return true;
    };
    const double t0 = now_s();
    for (int64_t ch = ch0; ch < ch0 + n_chunks; ++ch) {
      std::vector<int32_t> chunk(tokens.begin() + ch * n_ctx, tokens.begin() + (ch + 1) * n_ctx);
      if (tok.add_bos() && tok.bos_id() >= 0) chunk[0] = tok.bos_id();
      s.reset();
      held.clear();
      // Logits only for the scored half, in pieces: results do not depend on the split, and a piece of 128 rows is
      // 63 MB for a 128k vocabulary where the whole chunk at n_ctx = 2048 was 1 GB.
      constexpr int64_t kPiece = 128;
      int64_t p0 = 0, p1 = 0;
      for (int64_t i = 0; i < n_ctx - 1; ++i) {
        if (i == p1) {
          p0 = p1;
          p1 = p0 < first ? first : std::min(p0 + kPiece, n_ctx - 1);
          if (!feed(chunk.data() + p0, p1 - p0, p0 >= first)) {
            std::fprintf(stderr, "eval: %s\n", err.c_str());
            return 1;
          }
        }
        if (i < first) continue;
        const float* l = logits.data() + (i - p0) * V;
        float mx = l[0];
        int64_t top = 0;
        for (int64_t v = 1; v < V; ++v)
          if (l[v] > mx) mx = l[v], top = v;
        double sum = 0.0;
        for (int64_t v = 0; v < V; ++v) sum += std::exp(static_cast<double>(l[v] - mx));
        const double x = std::log(sum) - static_cast<double>(l[chunk[static_cast<size_t>(i + 1)]] - mx);
        nll += x;
        nll2 += x * x;
        ++count;
        if (per_tok) std::fprintf(per_tok, "%lld %lld %.9g %lld\n", static_cast<long long>(ch), static_cast<long long>(i), x, static_cast<long long>(top));
      }
      std::printf("[%lld]%.4f,", static_cast<long long>(ch + 1), std::exp(nll / static_cast<double>(count)));
      std::fflush(stdout);
    }
    const double mean = nll / static_cast<double>(count);
    const double var = nll2 / static_cast<double>(count) - mean * mean;
    const double ppl = std::exp(mean);
    std::printf("\nFinal estimate: PPL = %.4f +/- %.5f  (%lld scored tokens, %s, %.1f s)\n", ppl,
                ppl * std::sqrt(var / static_cast<double>(count - 1)), static_cast<long long>(count), s.isa_name(),
                now_s() - t0);
    if (window > 0)
      std::printf("window %lld, keep %lld: last chunk %lld slides, %lld refills in all\n", static_cast<long long>(window),
                  static_cast<long long>(keep), static_cast<long long>(s.n_slides()), static_cast<long long>(refills));
    std::printf("sums: nll %.17g nll2 %.17g count %lld\n", nll, nll2, static_cast<long long>(count));
    if (per_tok) std::fclose(per_tok);
    return 0;
  }

  tikau::Tokenizer tok;
  std::unique_ptr<tikau::JsonConstraint> only;
  if (!json_file.empty() && (mode == "generate" || mode == "chat")) {
    std::string schema;
    FILE* f = std::fopen(json_file.c_str(), "rb");
    for (int ch; f && (ch = std::fgetc(f)) != EOF;) schema.push_back(static_cast<char>(ch));
    if (f) std::fclose(f);
    const auto g = tikau::Grammar::from_json_schema(schema, &err);
    if (!g) {
      std::fprintf(stderr, "%s: %s\n", json_file.c_str(), err.c_str());
      return 1;
    }
    only = std::make_unique<tikau::JsonConstraint>(g, [&tok](int32_t id) { return tok.decode_token(id); }, [&tok](int32_t id) { return tok.is_eog(id); });
  }

  if (mode == "generate") {
    if (!tok.load(gguf, &err)) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    const int n_new = argc > 4 ? std::atoi(argv[4]) : 32;
    std::vector<int32_t> prompt = tok.encode(unescape(argv[3]), true);
    tikau::Session s;
    const int64_t need = static_cast<int64_t>(prompt.size()) + n_new;
    if (!s.init(model, window > 0 ? std::min(window, need) : need, &err, opt) ||
        (window > 0 && window < need && !s.set_window(window, keep, &err))) {
      std::fprintf(stderr, "session: %s\n", err.c_str());
      return 1;
    }
    tikau::SessionFile file;
    double open_ms = 0;
    if (!state.empty()) {
      const double t = now_s();
      const bool ok = file.open(state, s, &err);
      open_ms = 1e3 * (now_s() - t);
      if (!ok) {
        std::fprintf(stderr, "state: %s\n", err.c_str());
        return 1;
      }
      if (!file.why().empty()) std::printf("[state: %s] ", file.why().c_str());
    }
    tikau::ResumableGenerator run(s, &file, save_every);
    tikau::LookupGenerator& gen = run.generator();
    gen.enabled = lookup;
    gen.sampling = sampling;
    gen.only = only.get();
    if (mem_rule) {
      tikau::MemoryRule rule;
      rule.threshold_kb = mem_threshold_mb << 10;
      rule.max_limit = s.kv_limit();
      run.watch_memory(rule, keep, meminfo);
    }
    const double t0 = now_s();
    if (!run.start(prompt, &err)) {
      std::fprintf(stderr, "eval: %s\n", err.c_str());
      return 1;
    }
    const double t1 = now_s();
    const size_t had = run.written().size();
    if (run.restored_prompt() > 0) {
      std::printf("[restored %lld prompt + %zu written tokens, %.1f MB, in %.1f ms] ", static_cast<long long>(run.restored_prompt()), had,
                  file.file_bytes() / 1048576.0, open_ms);
      std::fflush(stdout);
    }
    std::vector<int32_t> out = run.written();
    for (size_t i = 0;;) {
      bool stop = false;
      for (; i < out.size() && !stop; ++i)
        if (tok.is_eog(out[i])) {
          out.resize(i + 1);
          stop = true;
        }
      if (static_cast<int>(out.size()) >= n_new) {
        out.resize(static_cast<size_t>(n_new));
        stop = true;
      }
      if (stop) break;
      if (!run.step(&err)) {
        std::fprintf(stderr, "eval: %s\n", err.c_str());
        return 1;
      }
      out = run.written();
    }
    const double t2 = now_s();
    std::printf("prompt_ids:");
    for (int32_t id : prompt) std::printf(" %d", id);
    std::printf("\nout_ids:");
    for (int32_t id : out) std::printf(" %d", id);
    std::printf("\ntext: %s\n", tok.decode(out).c_str());
    for (const std::string& e : run.memory_events()) std::printf("[%s]\n", e.c_str());
    if (run.n_saves() > 0) std::printf("[%d saves, %.1f ms each, %.1f MB written] ", run.n_saves(), run.save_ms() / run.n_saves(), file.written_bytes() / 1048576.0);
    if (!run.save_error().empty()) std::printf("[save failed: %s] ", run.save_error().c_str());
    if (lookup) std::printf("[lookup: %lld evals, %lld of %lld guesses right] ", static_cast<long long>(gen.n_evals()),
                            static_cast<long long>(gen.n_accepted()), static_cast<long long>(gen.n_drafted()));
    if (window > 0) std::printf("[window %lld: %lld slide(s), %lld dropped] ", static_cast<long long>(window),
                                static_cast<long long>(s.n_slides()), static_cast<long long>(s.n_dropped()));
    if (!s.cpu_plan().empty()) std::printf("[cpu plan: %s, %d plan(s)] ", s.cpu_plan().c_str(), s.cpu_replans());
    std::printf("[%s, %d thread(s)] ", s.isa_name(), opt.fast ? opt.n_threads : 1);
    // Speeds of this process only: restored tokens cost no evaluation.
    const size_t n_pp = prompt.size() - static_cast<size_t>(run.restored_prompt()), n_tg = out.size() - std::min(had, out.size());
    std::printf("prefill: %zu tokens in %.2f s (%.2f tok/s) | decode: %zu tokens in %.2f s (%.2f tok/s)\n", n_pp, t1 - t0,
                static_cast<double>(n_pp) / (t1 - t0), n_tg, t2 - t1, n_tg == 0 ? 0.0 : static_cast<double>(n_tg) / (t2 - t1));
    return 0;
  }

  if (mode == "chat") {
    tikau::ChatFormat fmt;
    if (!tok.load(gguf, &err) || !tikau::detect_chat_format(tok, &fmt)) {
      std::fprintf(stderr, "tokenizer: %s\n", err.empty() ? "no known chat format" : err.c_str());
      return 1;
    }
    FILE* f = std::fopen(argv[3], "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", argv[3]);
      return 1;
    }
    std::vector<tikau::ChatTurn> all(1), turns;
    for (int ch; (ch = std::fgetc(f)) != EOF;) {
      if (ch == '\n') all.emplace_back();
      else if (ch != '\r') all.back().user.push_back(static_cast<char>(ch));
    }
    std::fclose(f);
    const int64_t n_new = argc > 4 ? std::atoi(argv[4]) : 64;
    const tikau::ChatCodec codec = tikau::chat_codec(tok);
    tikau::Session s;
    tikau::SessionFile file;
    if (state.empty()) state = std::string(argv[3]) + ".kv.tmp";
    if (!s.init(model, chat_ctx, &err, opt) || !file.open(state, s, &err)) {
      std::fprintf(stderr, "session: %s\n", err.c_str());
      return 1;
    }
    for (const tikau::ChatTurn& q : all) {
      if (q.user.empty()) continue;
      turns.push_back(q);
      tikau::ResumableGenerator run(s, &file, save_every);
      run.generator().enabled = lookup;
      run.generator().sampling = sampling;
      run.generator().only = only.get();
      const tikau::ChatPrompt p = tikau::make_chat_prompt(codec, fmt, turns, run.held(), chat_ctx - std::min(n_new, chat_ctx / 2));
      run.set_cut(p.cut_begin, p.cut_count);
      run.set_reuse(reread, true);
      const double t0 = now_s();
      if (!run.start(p.ids, &err)) {
        std::fprintf(stderr, "eval: %s\n", err.c_str());
        return 1;
      }
      const double t1 = now_s();
      const int64_t most = std::min<int64_t>(n_new, chat_ctx - static_cast<int64_t>(p.ids.size()));
      std::string text;
      int64_t n = 0;
      for (; n < most; ++n) {
        if (n >= static_cast<int64_t>(run.written().size()) && !run.step(&err)) {
          std::fprintf(stderr, "eval: %s\n", err.c_str());
          return 1;
        }
        const int32_t id = run.written()[static_cast<size_t>(n)];
        if (tok.is_eog(id)) break;
        text += tok.decode_token(id);
      }
      run.save();
      turns.back().answer = text;
      std::printf("Q%zu: %s\nA%zu: %s\n", turns.size(), q.user.c_str(), turns.size(), text.c_str());
      const int64_t n_read = static_cast<int64_t>(p.ids.size()) - run.reused() - run.restored_prompt();
      std::printf("[prompt %zu tokens: %lld read in %.2f s, %lld kept from the chat, %lld restored + %lld written; %lld old turns out, "
                  "cut %lld; wrote %lld in %.2f s; %d saves, %.1f ms each; file %.1f MB]\n",
                  p.ids.size(), static_cast<long long>(n_read), t1 - t0, static_cast<long long>(run.reused()),
                  static_cast<long long>(run.restored_prompt()), static_cast<long long>(run.restored_written()),
                  static_cast<long long>(p.first), static_cast<long long>(p.cut_count), static_cast<long long>(n), now_s() - t1,
                  run.n_saves(), run.n_saves() ? run.save_ms() / run.n_saves() : 0.0, file.file_bytes() / 1048576.0);
      std::fflush(stdout);
    }
    return 0;
  }
  return usage();
}
