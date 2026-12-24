#include "mie/sampler.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "mie/model.h"

namespace mie {

namespace {

struct Cand {
  float logit;
  int32_t id;
};
bool better(const Cand& a, const Cand& b) { return a.logit > b.logit || (a.logit == b.logit && a.id < b.id); }

uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Uniform in [0, 1).
double random_at(uint64_t seed, uint64_t position) {
  return static_cast<double>(splitmix(splitmix(seed) ^ position) >> 11) * 0x1.0p-53;
}

// The k best, best first.
std::vector<Cand> best_of(const float* logits, int64_t n, int64_t k) {
  std::vector<Cand> h;  // heap with the worst of the k in front
  h.reserve(static_cast<size_t>(k));
  for (int64_t i = 0; i < n; ++i) {
    const Cand c = {logits[i], static_cast<int32_t>(i)};
    if (static_cast<int64_t>(h.size()) < k) {
      h.push_back(c);
      std::push_heap(h.begin(), h.end(), better);
    } else if (c.logit > h.front().logit) {  // an equal one has a higher id
      std::pop_heap(h.begin(), h.end(), better);
      h.back() = c;
      std::push_heap(h.begin(), h.end(), better);
    }
  }
  std::sort(h.begin(), h.end(), better);
  return h;
}

}  // namespace

int32_t sample(const float* logits, int64_t n, const Sampling& s, const int32_t* recent, int64_t n_recent, uint64_t position) {
  std::vector<int32_t> seen;
  if (s.repeat_penalty > 1.0f && n_recent > 0 && s.repeat_last > 0) {
    const int64_t m = std::min<int64_t>(n_recent, s.repeat_last);
    seen.assign(recent + n_recent - m, recent + n_recent);
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
  }
  const bool greedy = s.temperature <= 0.0f;
  if (greedy && seen.empty()) return argmax(logits, n);
  int64_t k = greedy ? 1 : s.top_k > 0 ? std::min<int64_t>(s.top_k, n) : n;
  // The penalty only lowers, so the k best after it are among the k + |seen| best before it.
  std::vector<Cand> c = best_of(logits, n, std::min<int64_t>(n, k + static_cast<int64_t>(seen.size())));
  if (!seen.empty()) {
    for (Cand& x : c)
      if (std::binary_search(seen.begin(), seen.end(), x.id)) x.logit = x.logit > 0 ? x.logit / s.repeat_penalty : x.logit * s.repeat_penalty;
    std::sort(c.begin(), c.end(), better);
  }
  if (greedy) return c[0].id;
  c.resize(static_cast<size_t>(k));
  std::vector<double> p(c.size());
  double sum = 0;
  for (size_t i = 0; i < c.size(); ++i) sum += p[i] = std::exp(static_cast<double>(c[i].logit - c[0].logit) / static_cast<double>(s.temperature));
  if (s.top_p < 1.0f) {
    const double want = sum * static_cast<double>(s.top_p);
    double got = 0;
    size_t m = 0;
    while (m < p.size() && (m == 0 || got < want)) got += p[m++];
    p.resize(m);
    sum = got;
  }
  double r = random_at(s.seed, position) * sum;
  for (size_t i = 0; i < p.size(); ++i) {
    r -= p[i];
    if (r < 0) return c[i].id;
  }
  return c[0].id;  // rounding
}

}  // namespace mie
