// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tikau/gguf.h"
#include "tikau/pack.h"

namespace tikau {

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

bool is_packed_file(const GGUFFile& g) { return g.find_kv("tikau.packed") || g.find_kv("mie.packed"); }

bool pack_file(const std::string& from, const std::string& to, std::string* err, const std::function<bool(uint64_t, uint64_t)>& progress, PackStats* stats) {
  GGUFFile in;
  if (!in.load(from, err)) return false;
  if (is_packed_file(in)) {
    *err = from + " is already packed";
    return false;
  }

  // Decide the output type of every tensor.
  const auto& ts = in.tensors();
  std::vector<DType> out_type(ts.size());
  PackStats st;
  st.tensors = ts.size();
  uint64_t total = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    const Tensor& t = ts[i];
    const DType p = packed_type_for(t.type);
    const bool ok = p != t.type && t.n_dims == 2 && t.ne[1] % 4 == 0 && t.ne[0] % 32 == 0;
    out_type[i] = ok ? p : t.type;
    total += 2 * t.nbytes();  // written, then read back
    if (ok) {
      ++st.packed;
      st.packed_bytes += t.nbytes();
    }
  }
  uint64_t done = 0;
  auto go_on = [&](uint64_t n) {
    done += n;
    if (!progress || progress(done, total)) return true;
    *err = "stopped";
    return false;
  };

  FILE* f = std::fopen(to.c_str(), "wb");
  if (!f) {
    *err = "cannot create " + to;
    return false;
  }
  Writer w{f};
  const uint64_t align = in.alignment();

  // Header and metadata (copied verbatim), plus tikau.packed = 1.
  w.bytes("GGUF", 4);
  w.val<uint32_t>(in.version());
  w.val<uint64_t>(ts.size());
  w.val<uint64_t>(in.kvs().size() + 1);
  w.bytes(in.raw() + in.kv_begin(), in.kv_end() - in.kv_begin());
  w.str("tikau.packed");
  w.val<uint32_t>(4);  // GGUF UINT32
  w.val<uint32_t>(1);

  // Tensor infos with offsets relative to the data section.
  uint64_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    const Tensor& t = ts[i];
    w.str(t.name);
    w.val<uint32_t>(static_cast<uint32_t>(t.n_dims));
    for (int d = 0; d < t.n_dims; ++d) w.val<uint64_t>(static_cast<uint64_t>(t.ne[d]));
    w.val<uint32_t>(static_cast<uint32_t>(out_type[i]));
    w.val<uint64_t>(off);
    off += t.nbytes();
    off = (off + align - 1) / align * align;
  }
  w.pad_to(align);

  // Tensor data, about 1 MB at a time.
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < ts.size() && w.ok; ++i) {
    const Tensor& t = ts[i];
    const auto* src = static_cast<const uint8_t*>(t.data);
    const size_t rb = t.row_bytes(), group = 4 * rb;
    const bool pack = out_type[i] != t.type;
    const size_t unit = pack ? group : 1;
    const size_t piece = std::max<size_t>(1, (size_t{1} << 20) / unit) * unit;
    for (size_t at = 0; at < t.nbytes() && w.ok; at += piece) {
      const size_t n = std::min(piece, t.nbytes() - at);
      if (pack) {
        buf.resize(n);
        for (size_t g = 0; g < n; g += group)
          if (!pack_group(out_type[i], src + at + g, rb, t.ne[0], buf.data() + g)) {
            *err = "packing failed for " + t.name;
            std::fclose(f);
            return false;
          }
      }
      w.bytes(pack ? buf.data() : src + at, n);
      if (!go_on(n)) {
        std::fclose(f);
        return false;
      }
    }
    w.pad_to(align);
  }
  const bool flushed = std::fflush(f) == 0 && fsync(fileno(f)) == 0;
  if (std::fclose(f) != 0 || !flushed || !w.ok) {
    *err = "write error on " + to;
    return false;
  }

  // Check: reload, and every row of every packed tensor must unpack to the original bytes.
  GGUFFile out;
  if (!out.load(to, err)) return false;
  std::vector<uint8_t> row;
  for (size_t i = 0; i < ts.size(); ++i) {
    const Tensor* o = out.find_tensor(ts[i].name);
    bool same = o && o->type == out_type[i] && o->nbytes() == ts[i].nbytes();
    row.resize(ts[i].row_bytes());
    size_t told = 0;
    for (int64_t r = 0; same && r < ts[i].nrows(); ++r) {
      const size_t at = static_cast<size_t>(r) * row.size();
      same = unpack_row(*o, r, row.data()) && std::memcmp(row.data(), static_cast<const uint8_t*>(ts[i].data) + at, row.size()) == 0;
      if (at + row.size() - told < (size_t{1} << 20) && r + 1 < ts[i].nrows()) continue;
      if (!go_on(at + row.size() - told)) return false;
      told = at + row.size();
    }
    if (!same) {
      *err = "the written file differs in " + ts[i].name;
      return false;
    }
  }
  if (stats) *stats = st;
  return true;
}

}  // namespace tikau
