// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Parts follow the work of others: see THIRD_PARTY_NOTICES.md
#include "tikau/gguf.h"

#include <cstring>
#include <limits>

namespace tikau {

namespace {

constexpr uint32_t kMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint64_t kMaxStringLen = 1u << 24;
constexpr uint64_t kMaxArrayLen = 1u << 28;
constexpr uint64_t kMaxCount = 1u << 20;

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  bool ok = true;

  size_t remaining() const { return static_cast<size_t>(end - p); }

  bool read_bytes(void* dst, size_t n) {
    if (!ok || n > remaining()) return ok = false;
    std::memcpy(dst, p, n);
    p += n;
    return true;
  }
  bool skip(size_t n) {
    if (!ok || n > remaining()) return ok = false;
    p += n;
    return true;
  }
  template <typename T>
  bool read(T* v) {
    return read_bytes(v, sizeof(T));
  }
  bool read_string(std::string* s) {
    uint64_t n = 0;
    if (!read(&n) || n > kMaxStringLen || n > remaining()) return ok = false;
    s->assign(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
    p += n;
    return true;
  }
};

size_t scalar_size(GGUFType t) {
  switch (t) {
    case GGUFType::UINT8:
    case GGUFType::INT8:
    case GGUFType::BOOL:
      return 1;
    case GGUFType::UINT16:
    case GGUFType::INT16:
      return 2;
    case GGUFType::UINT32:
    case GGUFType::INT32:
    case GGUFType::FLOAT32:
      return 4;
    case GGUFType::UINT64:
    case GGUFType::INT64:
    case GGUFType::FLOAT64:
      return 8;
    default:
      return 0;
  }
}

bool read_scalar(Reader& r, GGUFType t, GGUFKV* kv) {
  switch (t) {
    case GGUFType::UINT8: { uint8_t v; if (!r.read(&v)) return false; kv->u64 = v; kv->i64 = v; kv->f64 = v; return true; }
    case GGUFType::INT8: { int8_t v; if (!r.read(&v)) return false; kv->i64 = v; kv->u64 = static_cast<uint64_t>(v); kv->f64 = v; return true; }
    case GGUFType::UINT16: { uint16_t v; if (!r.read(&v)) return false; kv->u64 = v; kv->i64 = v; kv->f64 = v; return true; }
    case GGUFType::INT16: { int16_t v; if (!r.read(&v)) return false; kv->i64 = v; kv->u64 = static_cast<uint64_t>(v); kv->f64 = v; return true; }
    case GGUFType::UINT32: { uint32_t v; if (!r.read(&v)) return false; kv->u64 = v; kv->i64 = v; kv->f64 = v; return true; }
    case GGUFType::INT32: { int32_t v; if (!r.read(&v)) return false; kv->i64 = v; kv->u64 = static_cast<uint64_t>(v); kv->f64 = v; return true; }
    case GGUFType::UINT64: { uint64_t v; if (!r.read(&v)) return false; kv->u64 = v; kv->i64 = static_cast<int64_t>(v); kv->f64 = static_cast<double>(v); return true; }
    case GGUFType::INT64: { int64_t v; if (!r.read(&v)) return false; kv->i64 = v; kv->u64 = static_cast<uint64_t>(v); kv->f64 = static_cast<double>(v); return true; }
    case GGUFType::FLOAT32: { float v; if (!r.read(&v)) return false; kv->f64 = v; kv->i64 = static_cast<int64_t>(v); return true; }
    case GGUFType::FLOAT64: { double v; if (!r.read(&v)) return false; kv->f64 = v; kv->i64 = static_cast<int64_t>(v); return true; }
    case GGUFType::BOOL: { uint8_t v; if (!r.read(&v)) return false; kv->u64 = v ? 1 : 0; kv->i64 = kv->u64; return true; }
    case GGUFType::STRING: return r.read_string(&kv->str);
    default: return false;
  }
}

}  // namespace

bool GGUFFile::load(const std::string& path, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };

  file_ = MappedFile::open(path, err);
  if (!file_) return false;

  Reader r{file_->data(), file_->data() + file_->size()};
  uint32_t magic = 0;
  if (!r.read(&magic) || magic != kMagic) return fail("not a GGUF file (bad magic)");
  if (!r.read(&version_) || (version_ != 2 && version_ != 3))
    return fail("unsupported GGUF version " + std::to_string(version_));

  uint64_t n_tensors = 0, n_kv = 0;
  if (!r.read(&n_tensors) || !r.read(&n_kv)) return fail("truncated header");
  if (n_tensors > kMaxCount || n_kv > kMaxCount) return fail("implausible tensor/kv count");

  kv_begin_ = static_cast<size_t>(r.p - file_->data());
  kvs_.clear();
  kvs_.reserve(static_cast<size_t>(n_kv));
  for (uint64_t k = 0; k < n_kv; ++k) {
    GGUFKV kv;
    uint32_t type = 0;
    if (!r.read_string(&kv.key) || !r.read(&type)) return fail("truncated key/value header");
    kv.type = static_cast<GGUFType>(type);
    if (kv.type == GGUFType::ARRAY) {
      uint32_t at = 0;
      if (!r.read(&at) || !r.read(&kv.arr_n)) return fail("truncated array header: " + kv.key);
      kv.arr_type = static_cast<GGUFType>(at);
      if (kv.arr_n > kMaxArrayLen) return fail("array too long: " + kv.key);
      if (kv.arr_type == GGUFType::STRING) {
        kv.arr_str.resize(static_cast<size_t>(kv.arr_n));
        for (auto& s : kv.arr_str)
          if (!r.read_string(&s)) return fail("truncated string array: " + kv.key);
      } else {
        const size_t es = scalar_size(kv.arr_type);
        if (es == 0) return fail("unsupported array element type in " + kv.key);
        kv.arr_data = r.p;
        if (!r.skip(es * static_cast<size_t>(kv.arr_n))) return fail("truncated array data: " + kv.key);
      }
    } else {
      if (!read_scalar(r, kv.type, &kv)) return fail("bad value for key: " + kv.key);
    }
    kvs_.push_back(std::move(kv));
  }
  kv_end_ = static_cast<size_t>(r.p - file_->data());

  const int64_t align = get_int("general.alignment", 32);
  if (align <= 0 || (align & (align - 1)) != 0) return fail("invalid general.alignment");
  alignment_ = static_cast<size_t>(align);

  struct Info {
    uint64_t offset;
  };
  std::vector<Info> infos;
  tensors_.clear();
  tensors_.reserve(static_cast<size_t>(n_tensors));
  infos.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t t = 0; t < n_tensors; ++t) {
    Tensor tensor;
    uint32_t n_dims = 0, type = 0;
    if (!r.read_string(&tensor.name) || !r.read(&n_dims)) return fail("truncated tensor info");
    if (n_dims == 0 || n_dims > static_cast<uint32_t>(kMaxDims))
      return fail("bad dimension count for tensor " + tensor.name);
    tensor.n_dims = static_cast<int>(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      uint64_t v = 0;
      if (!r.read(&v) || v == 0 || v > (1ull << 40)) return fail("bad shape for tensor " + tensor.name);
      tensor.ne[d] = static_cast<int64_t>(v);
    }
    uint64_t offset = 0;
    if (!r.read(&type) || !r.read(&offset)) return fail("truncated tensor info: " + tensor.name);
    tensor.type = static_cast<DType>(type);
    if (type_traits(tensor.type).block_size == 0)
      return fail("unsupported tensor type " + std::to_string(type) + " for " + tensor.name);
    if (tensor.row_bytes() == 0)
      return fail("row length not a multiple of block size for " + tensor.name);
    if (packed_rows(tensor.type) > 1 && (tensor.n_dims != 2 || tensor.ne[1] % packed_rows(tensor.type) != 0))
      return fail("packed tensor needs 2 dims and a row count divisible by 4: " + tensor.name);
    tensors_.push_back(std::move(tensor));
    infos.push_back({offset});
  }

  const size_t header_end = static_cast<size_t>(r.p - file_->data());
  data_offset_ = (header_end + alignment_ - 1) / alignment_ * alignment_;
  if (data_offset_ > file_->size()) return fail("tensor data section starts past end of file");

  const size_t data_size = file_->size() - data_offset_;
  for (size_t i = 0; i < tensors_.size(); ++i) {
    Tensor& t = tensors_[i];
    const uint64_t off = infos[i].offset;
    const size_t nb = t.nbytes();
    if (off % alignment_ != 0) return fail("misaligned tensor data: " + t.name);
    if (off > data_size || nb > data_size - off) return fail("tensor data out of bounds: " + t.name);
    t.data = const_cast<uint8_t*>(file_->data() + data_offset_ + off);
  }
  return true;
}

const GGUFKV* GGUFFile::find_kv(const std::string& key) const {
  for (const auto& kv : kvs_)
    if (kv.key == key) return &kv;
  return nullptr;
}

const Tensor* GGUFFile::find_tensor(const std::string& name) const {
  for (const auto& t : tensors_)
    if (t.name == name) return &t;
  return nullptr;
}

int64_t GGUFFile::get_int(const std::string& key, int64_t def) const {
  const GGUFKV* kv = find_kv(key);
  if (!kv || kv->type == GGUFType::STRING || kv->type == GGUFType::ARRAY ||
      kv->type == GGUFType::FLOAT32 || kv->type == GGUFType::FLOAT64)
    return def;
  return kv->i64;
}

double GGUFFile::get_float(const std::string& key, double def) const {
  const GGUFKV* kv = find_kv(key);
  if (!kv || kv->type == GGUFType::STRING || kv->type == GGUFType::ARRAY) return def;
  return kv->f64;
}

std::string GGUFFile::get_string(const std::string& key, const std::string& def) const {
  const GGUFKV* kv = find_kv(key);
  if (!kv || kv->type != GGUFType::STRING) return def;
  return kv->str;
}

}  // namespace tikau
