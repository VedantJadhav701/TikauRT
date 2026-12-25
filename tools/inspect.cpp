// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau_inspect: print a GGUF model's metadata and tensors using the engine's loader.
// Usage: tikau_inspect model.gguf [--all-tensors]
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "tikau/gguf.h"
#include "tikau/tensor.h"

using namespace tikau;

static void print_kv(const GGUFKV& kv) {
  std::printf("  %-44s ", kv.key.c_str());
  switch (kv.type) {
    case GGUFType::STRING: {
      std::string s = kv.str.size() > 60 ? kv.str.substr(0, 60) + "..." : kv.str;
      for (char& c : s)
        if (c == '\n') c = ' ';
      std::printf("\"%s\"\n", s.c_str());
      break;
    }
    case GGUFType::ARRAY:
      std::printf("[array of %llu]%s\n", static_cast<unsigned long long>(kv.arr_n),
                  kv.arr_type == GGUFType::STRING ? " strings" : "");
      break;
    case GGUFType::FLOAT32:
    case GGUFType::FLOAT64:
      std::printf("%g\n", kv.f64);
      break;
    default:
      std::printf("%lld\n", static_cast<long long>(kv.i64));
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.gguf [--all-tensors]\n", argv[0]);
    return 2;
  }
  const bool all = argc > 2 && std::strcmp(argv[2], "--all-tensors") == 0;

  GGUFFile g;
  std::string err;
  if (!g.load(argv[1], &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }

  std::printf("GGUF v%u, %zu bytes, alignment %zu, data at offset %zu\n", g.version(), g.file_size(),
              g.alignment(), g.data_offset());
  std::printf("\nMetadata (%zu keys):\n", g.kvs().size());
  for (const auto& kv : g.kvs()) print_kv(kv);

  std::map<std::string, std::pair<int, size_t>> by_type;
  size_t total = 0;
  for (const auto& t : g.tensors()) {
    auto& e = by_type[type_traits(t.type).name];
    e.first++;
    e.second += t.nbytes();
    total += t.nbytes();
  }
  std::printf("\nTensors: %zu, %.1f MB of weights\n", g.tensors().size(), total / 1e6);
  for (const auto& [name, e] : by_type)
    std::printf("  %-6s %4d tensors  %8.1f MB\n", name.c_str(), e.first, e.second / 1e6);

  std::printf("\n%s:\n", all ? "All tensors" : "First tensors (use --all-tensors for all)");
  size_t shown = 0;
  for (const auto& t : g.tensors()) {
    if (!all && shown++ >= 12) break;
    std::printf("  %-32s %-6s [", t.name.c_str(), type_traits(t.type).name);
    for (int d = 0; d < t.n_dims; ++d) std::printf("%s%lld", d ? ", " : "", static_cast<long long>(t.ne[d]));
    std::printf("]\n");
  }
  return 0;
}
