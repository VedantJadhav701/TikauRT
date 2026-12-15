// mie_pack: rewrite a GGUF so its Q4_0 / Q4_1 / Q8_0 matrices use the packed 4-row layouts (mie/pack.h).
//   mie_pack <in.gguf> <out.gguf>
// Metadata is copied byte for byte (plus a "mie.packed" key); tensors keep their names, shapes and sizes. The
// result is still memory-mapped by the engine, so the faster layout costs no private memory. Run once, on the
// desktop or on the phone.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mie/gguf.h"
#include "mie/pack.h"

namespace {

struct Writer {
  FILE* f;
  uint64_t pos = 0;
  bool ok = true;
  void bytes(const void* p, size_t n) {
    if (n && std::fwrite(p, 1, n, f) != n) ok = false;
    pos += n;
  }
  template <class T>
  void val(T v) { bytes(&v, sizeof v); }
  void str(const std::string& s) {
    val<uint64_t>(s.size());
    bytes(s.data(), s.size());
  }
  void pad_to(uint64_t align) {
    static const uint8_t zeros[256] = {};
    while (pos % align) bytes(zeros, static_cast<size_t>(std::min<uint64_t>(align - pos % align, sizeof zeros)));
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: mie_pack <in.gguf> <out.gguf>\n");
    return 2;
  }
  std::string err;
  mie::GGUFFile in;
  if (!in.load(argv[1], &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  if (in.find_kv("mie.packed")) {
    std::fprintf(stderr, "%s is already packed\n", argv[1]);
    return 1;
  }

  // Decide the output type of every tensor.
  const auto& ts = in.tensors();
  std::vector<mie::DType> out_type(ts.size());
  size_t n_packed = 0, bytes_packed = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    const mie::Tensor& t = ts[i];
    const mie::DType p = mie::packed_type_for(t.type);
    const bool ok = p != t.type && t.n_dims == 2 && t.ne[1] % 4 == 0 && t.ne[0] % 32 == 0;
    out_type[i] = ok ? p : t.type;
    if (ok) {
      ++n_packed;
      bytes_packed += t.nbytes();
    }
  }

  FILE* f = std::fopen(argv[2], "wb");
  if (!f) {
    std::fprintf(stderr, "cannot create %s\n", argv[2]);
    return 1;
  }
  Writer w{f};
  const uint64_t align = in.alignment();

  // Header and metadata (copied verbatim), plus mie.packed = 1.
  w.bytes("GGUF", 4);
  w.val<uint32_t>(in.version());
  w.val<uint64_t>(ts.size());
  w.val<uint64_t>(in.kvs().size() + 1);
  w.bytes(in.raw() + in.kv_begin(), in.kv_end() - in.kv_begin());
  w.str("mie.packed");
  w.val<uint32_t>(4);  // GGUF UINT32
  w.val<uint32_t>(1);

  // Tensor infos with offsets relative to the data section.
  uint64_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    const mie::Tensor& t = ts[i];
    w.str(t.name);
    w.val<uint32_t>(static_cast<uint32_t>(t.n_dims));
    for (int d = 0; d < t.n_dims; ++d) w.val<uint64_t>(static_cast<uint64_t>(t.ne[d]));
    w.val<uint32_t>(static_cast<uint32_t>(out_type[i]));
    w.val<uint64_t>(off);
    off += t.nbytes();
    off = (off + align - 1) / align * align;
  }
  w.pad_to(align);

  // Tensor data.
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < ts.size(); ++i) {
    const mie::Tensor& t = ts[i];
    const auto* src = static_cast<const uint8_t*>(t.data);
    if (out_type[i] == t.type) {
      w.bytes(src, t.nbytes());
    } else {
      const size_t rb = t.row_bytes();
      buf.resize(4 * rb);
      for (int64_t g = 0; g < t.ne[1] / 4; ++g) {
        if (!mie::pack_group(out_type[i], src + static_cast<size_t>(g) * 4 * rb, rb, t.ne[0], buf.data())) {
          std::fprintf(stderr, "packing failed for %s\n", t.name.c_str());
          std::fclose(f);
          return 1;
        }
        w.bytes(buf.data(), buf.size());
      }
    }
    w.pad_to(align);
  }
  const bool closed = std::fclose(f) == 0;
  if (!w.ok || !closed) {
    std::fprintf(stderr, "write error on %s\n", argv[2]);
    return 1;
  }

  // Check: reload, and every row of every packed tensor must unpack to the original bytes.
  mie::GGUFFile out;
  if (!out.load(argv[2], &err)) {
    std::fprintf(stderr, "written file does not load: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint8_t> row;
  for (size_t i = 0; i < ts.size(); ++i) {
    const mie::Tensor* o = out.find_tensor(ts[i].name);
    if (!o || o->type != out_type[i] || o->nbytes() != ts[i].nbytes()) {
      std::fprintf(stderr, "verify failed: %s\n", ts[i].name.c_str());
      return 1;
    }
    row.resize(ts[i].row_bytes());
    for (int64_t r = 0; r < ts[i].nrows(); ++r) {
      if (!mie::unpack_row(*o, r, row.data()) ||
          std::memcmp(row.data(), static_cast<const uint8_t*>(ts[i].data) + static_cast<size_t>(r) * ts[i].row_bytes(), row.size()) != 0) {
        std::fprintf(stderr, "verify failed: %s row %lld\n", ts[i].name.c_str(), static_cast<long long>(r));
        return 1;
      }
    }
  }
  std::printf("packed %zu of %zu tensors (%.1f MB) -> %s, verified\n", n_packed, ts.size(), bytes_packed / 1e6, argv[2]);
  return 0;
}
