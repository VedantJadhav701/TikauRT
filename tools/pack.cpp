// mie_pack: rewrite a GGUF so its Q4_0 / Q4_1 / Q8_0 / Q6_K matrices use the packed 4-row layouts (mie/pack.h).
//   mie_pack <in.gguf> <out.gguf>
// Run once, on the desktop or on the phone. The Android library does the same with a model it has downloaded.
#include <cstdio>
#include <string>

#include "mie/pack.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: mie_pack <in.gguf> <out.gguf>\n");
    return 2;
  }
  std::string err;
  mie::PackStats st;
  if (!mie::pack_file(argv[1], argv[2], &err, nullptr, &st)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::printf("packed %zu of %zu tensors (%.1f MB) -> %s, verified\n", st.packed, st.tensors, st.packed_bytes / 1e6, argv[2]);
  return 0;
}
