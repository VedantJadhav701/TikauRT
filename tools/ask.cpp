// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_ask: measure how a model answers questions about passages of a text, and how well it can tell that the text has no
// answer (scripts/phone/question_test.sh). The wording is that of dev.tikaurt.TikauChat.
//   tikau_ask <model> <questions> [-t N] [--cpus 6,7] [-n 48] [--wording "..."] [--doubtful "..."] [--answers: without the checks]
// --doubtful is the wording for sets that end in "?": those questions have too few words in the passages (Document.doubtful).
// questions: records of "set <tab> yes|no <tab> question <tab> pattern" and, on the lines after it up to one with only "%%", the
// passages. Prints per record, tab-separated: set, yes|no, question, pattern, answer, the mean and the lowest log probability of its
// tokens, and for every check below log P(yes) - log P(no).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "tikau/chat.h"
#include "tikau/gguf.h"
#include "tikau/model.h"
#include "tikau/tokenizer.h"

namespace {

struct Record {
  std::string head, passages, question;
};

std::vector<Record> read_records(const char* path) {
  std::vector<Record> out;
  std::ifstream f(path, std::ios::binary);
  std::string line;
  while (std::getline(f, line)) {
    Record r;
    r.head = line;
    const size_t a = line.find('\t'), b = line.find('\t', a + 1), c = line.find('\t', b + 1);
    r.question = line.substr(b + 1, c - b - 1);
    while (std::getline(f, line) && line != "%%") r.passages += (r.passages.empty() ? "" : "\n") + line;
    out.push_back(r);
  }
  return out;
}

double log_sum(const std::vector<float>& logits, const std::vector<int32_t>& ids) {
  double top = -1e30, s = 0;
  for (int32_t i : ids) top = std::max(top, static_cast<double>(logits[static_cast<size_t>(i)]));
  for (int32_t i : ids) s += std::exp(logits[static_cast<size_t>(i)] - top);
  return top + std::log(s);
}

double log_prob(const std::vector<float>& logits, int32_t id) {
  float top = *std::max_element(logits.begin(), logits.end());
  double s = 0;
  for (float v : logits) s += std::exp(static_cast<double>(v - top));
  return logits[static_cast<size_t>(id)] - top - std::log(s);
}

}  // namespace

int main(int argc, char** argv) {
  tikau::SessionOptions opt;
  opt.old_local = tikau::SessionOptions::OldLocal::Keep;  // goes back to the passages for every check
  int n_new = 48;
  bool with_checks = true;
  std::string wording = "Use only the text above to answer in one or two sentences: ";
  std::string doubtful = "Use only the text above to answer in one or two sentences, or say that it is not mentioned: ";
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-t" && i + 1 < argc) opt.n_threads = std::atoi(argv[++i]);
    else if (a == "--answers") with_checks = false;
    else if (a == "--wording" && i + 1 < argc) wording = argv[++i];
    else if (a == "--doubtful" && i + 1 < argc) doubtful = argv[++i];
    else if (a == "-n" && i + 1 < argc) n_new = std::atoi(argv[++i]);
    else if (a == "--cpus" && i + 1 < argc) {
      for (const char* p = argv[++i]; *p; p += *p == ',') opt.cpus.push_back(static_cast<int>(std::strtol(p, const_cast<char**>(&p), 10)));
      opt.pin_caller = true;
    } else pos.push_back(argv[i]);
  }
  if (pos.size() != 2) {
    std::fprintf(stderr, "usage: tikau_ask <model> <questions> [-t N] [--cpus 6,7] [-n 48]\n");
    return 2;
  }
  std::string err;
  tikau::GGUFFile gguf;
  tikau::Model model;
  tikau::Tokenizer tok;
  tikau::ChatFormat fmt;
  tikau::Session s;
  if (!gguf.load(pos[0], &err) || !model.load(gguf, &err) || !tok.load(gguf, &err) || !tikau::detect_chat_format(tok, &fmt) ||
      !s.init(model, 2048, &err, opt)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  const tikau::ChatCodec codec = tikau::chat_codec(tok);
  std::vector<int32_t> yes, no;
  for (const char* w : {"yes", "Yes", "YES", " yes", " Yes"}) yes.push_back(codec.encode(w).front());
  for (const char* w : {"no", "No", "NO", " no", " No"}) no.push_back(codec.encode(w).front());
  for (auto* v : {&yes, &no}) {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }

  std::vector<int32_t> held;
  std::vector<float> logits;
  // Evaluates a prompt, going on from what is held of it.
  auto read = [&](const std::string& text) {
    std::vector<int32_t> ids = codec.bos;
    const std::vector<int32_t> t = codec.encode(text);
    ids.insert(ids.end(), t.begin(), t.end());
    size_t same = 0;
    while (same < held.size() && same + 1 < ids.size() && held[same] == ids[same]) ++same;
    if (same < held.size() && !s.rewind(static_cast<int64_t>(held.size() - same), &err)) return false;
    held = ids;
    return s.eval(ids.data() + same, static_cast<int64_t>(ids.size() - same), false, &logits, &err);
  };
  auto fail = [&] { std::fprintf(stderr, "eval: %s\n", err.c_str()); return 1; };

  for (const Record& r : read_records(pos[1])) {
    const std::string start = fmt.before_user + r.passages + "\n\n", q = r.question;
    const std::string& ask = r.head[r.head.find('\t') - 1] == '?' ? doubtful : wording;
    if (!read(start + ask + q + fmt.after_user)) return fail();
    std::string answer;
    double sum = 0, low = 0;
    int n = 0;
    for (; n < n_new; ++n) {
      const int32_t id = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      const double lp = log_prob(logits, id);
      sum += lp;
      low = std::min(low, lp);
      if (tok.is_eog(id)) break;
      answer += tok.decode_token(id);
      held.push_back(id);
      if (!s.eval(&id, 1, false, &logits, &err)) return fail();
    }
    for (char& c : answer) if (c == '\n' || c == '\t') c = ' ';
    std::printf("%s\t%s\t%.3f\t%.3f", r.head.c_str(), answer.c_str(), sum / (n + 1), low);
    if (!with_checks) {
      std::printf("\n");
      std::fflush(stdout);
      continue;
    }
    const std::string checks[] = {
        start + "Does the text above answer this question: " + q + " Answer yes or no." + fmt.after_user,
        start + "Question: " + q + "\nIs the answer to this question in the text above? Answer with yes or no only." + fmt.after_user,
        start + "Can the question \"" + q + "\" be answered with the text above alone? Yes or no?" + fmt.after_user,
        start + "Question: " + q + "\nAnswer: " + answer + "\nDoes the text above say this? Answer with yes or no only." + fmt.after_user,
        start + "Question: " + q + "\nAnswer: " + answer + "\nIs this answer supported by the text above, or is it made up? Answer yes if it is supported, no if it is made up." + fmt.after_user,
        start + ask + q + fmt.after_user + answer + fmt.after_answer + fmt.before_user +
            "Is that written in the text? Answer yes or no." + fmt.after_user,
    };
    for (const std::string& c : checks) {
      if (!read(c)) return fail();
      std::printf("\t%.3f", log_sum(logits, yes) - log_sum(logits, no));
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}
