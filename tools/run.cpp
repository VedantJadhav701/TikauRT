// mie_run: drive the engine from the command line.
//   options (anywhere): --ref (reference FP32 path, as used by the golden checks; default is the fast path)
//                       -t N (threads, default 1)   --cpus 6,7 (pin threads to these CPUs)
//   mie_run tokenize <model.gguf> <text>                    print token ids (special tokens parsed)
//   mie_run logits   <model.gguf> <out.f32> <id> [id ...]   write n_tokens x n_vocab float32 logits
//   mie_run generate <model.gguf> <prompt> [n_new]          greedy decode; prints ids, text and speed
//   mie_run dequant  <model.gguf> <tensor> <out.f32>         write one tensor dequantized to float32
// Text arguments may use \n, \t and \\ escapes.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mie/gguf.h"
#include "mie/model.h"
#include "mie/tokenizer.h"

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
               "  mie_run tokenize <model.gguf> <text>\n"
               "  mie_run logits   <model.gguf> <out.f32> <id> [id ...]\n"
               "  mie_run generate <model.gguf> <prompt> [n_new]\n"
               "  mie_run dequant  <model.gguf> <tensor> <out.f32>\n");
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
  mie::SessionOptions opt;
  std::vector<char*> pos;
  for (int i = 0; i < argc_in; ++i) {
    const std::string a = argv_in[i];
    if (a == "--ref") opt.fast = false;
    else if ((a == "-t" || a == "--threads") && i + 1 < argc_in) opt.n_threads = std::atoi(argv_in[++i]);
    else if (a == "--cpus" && i + 1 < argc_in) opt.cpus = parse_cpus(argv_in[++i]);
    else pos.push_back(argv_in[i]);
  }
  const int argc = static_cast<int>(pos.size());
  char** argv = pos.data();
  if (argc < 4) return usage();
  const std::string mode = argv[1];
  std::string err;
  mie::GGUFFile gguf;
  if (!gguf.load(argv[2], &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }

  if (mode == "tokenize") {
    mie::Tokenizer tok;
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
    const mie::Tensor* t = gguf.find_tensor(argv[3]);
    if (!t) {
      std::fprintf(stderr, "no tensor %s\n", argv[3]);
      return 1;
    }
    std::vector<float> row(static_cast<size_t>(t->ne[0]));
    FILE* f = std::fopen(argv[4], "wb");
    if (!f) return 1;
    for (int64_t r = 0; r < t->nrows(); ++r) {
      const auto* src = static_cast<const uint8_t*>(t->data) + static_cast<size_t>(r) * t->row_bytes();
      if (!mie::ref::dequantize_row(t->type, src, row.data(), t->ne[0])) {
        std::fprintf(stderr, "cannot dequantize type %s\n", mie::type_traits(t->type).name);
        std::fclose(f);
        return 1;
      }
      std::fwrite(row.data(), sizeof(float), row.size(), f);
    }
    std::fclose(f);
    std::printf("%s %s rows=%lld\n", t->name.c_str(), mie::type_traits(t->type).name, static_cast<long long>(t->nrows()));
    return 0;
  }

  mie::Model model;
  if (!model.load(gguf, &err)) {
    std::fprintf(stderr, "model: %s\n", err.c_str());
    return 1;
  }
  const mie::ModelConfig& c = model.config();

  if (mode == "logits") {
    if (argc < 5) return usage();
    std::vector<int32_t> ids;
    for (int i = 4; i < argc; ++i) ids.push_back(static_cast<int32_t>(std::atoi(argv[i])));
    mie::Session s;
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

  if (mode == "generate") {
    mie::Tokenizer tok;
    if (!tok.load(gguf, &err)) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    const int n_new = argc > 4 ? std::atoi(argv[4]) : 32;
    std::vector<int32_t> prompt = tok.encode(unescape(argv[3]), true);
    mie::Session s;
    if (!s.init(model, static_cast<int64_t>(prompt.size()) + n_new, &err, opt)) {
      std::fprintf(stderr, "session: %s\n", err.c_str());
      return 1;
    }
    std::vector<float> logits;
    const double t0 = now_s();
    if (!s.eval(prompt.data(), static_cast<int64_t>(prompt.size()), false, &logits, &err)) {
      std::fprintf(stderr, "eval: %s\n", err.c_str());
      return 1;
    }
    const double t1 = now_s();
    std::vector<int32_t> out;
    for (int i = 0; i < n_new; ++i) {
      const int32_t next = mie::argmax(logits.data(), c.n_vocab);
      out.push_back(next);
      if (tok.is_eog(next)) break;
      if (!s.eval(&next, 1, false, &logits, &err)) {
        std::fprintf(stderr, "eval: %s\n", err.c_str());
        return 1;
      }
    }
    const double t2 = now_s();
    std::printf("prompt_ids:");
    for (int32_t id : prompt) std::printf(" %d", id);
    std::printf("\nout_ids:");
    for (int32_t id : out) std::printf(" %d", id);
    std::printf("\ntext: %s\n", tok.decode(out).c_str());
    std::printf("[%s, %d thread(s)] ", s.isa_name(), opt.fast ? opt.n_threads : 1);
    std::printf("prefill: %zu tokens in %.2f s (%.2f tok/s) | decode: %zu tokens in %.2f s (%.2f tok/s)\n",
                prompt.size(), t1 - t0, static_cast<double>(prompt.size()) / (t1 - t0), out.size(), t2 - t1,
                out.empty() ? 0.0 : static_cast<double>(out.size()) / (t2 - t1));
    return 0;
  }
  return usage();
}
