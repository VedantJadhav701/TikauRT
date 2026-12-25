// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// GGUF (v2/v3) reader. Tensor data points straight into the memory-mapped
// file: zero copies, and the weights stay file-backed.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tikau/mapped_file.h"
#include "tikau/tensor.h"

namespace tikau {

enum class GGUFType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
};

struct GGUFKV {
  std::string key;
  GGUFType type = GGUFType::UINT8;

  // Scalars: integers in i64/u64, floats in f64, bools in u64, strings in str.
  int64_t i64 = 0;
  uint64_t u64 = 0;
  double f64 = 0.0;
  std::string str;

  // Arrays: element type and count. Scalar arrays point into the mapped
  // file (arr_data); string arrays are copied into arr_str.
  GGUFType arr_type = GGUFType::UINT8;
  uint64_t arr_n = 0;
  const uint8_t* arr_data = nullptr;
  std::vector<std::string> arr_str;
};

class GGUFFile {
 public:
  // Returns false and fills *err on any malformed or out-of-bounds input.
  bool load(const std::string& path, std::string* err);

  uint32_t version() const { return version_; }
  size_t alignment() const { return alignment_; }
  size_t data_offset() const { return data_offset_; }
  size_t file_size() const { return file_ ? file_->size() : 0; }
  // See MappedFile::release_pages.
  void release_pages() const { if (file_) file_->release_pages(); }
  // The raw key/value section [kv_begin, kv_end) of the file, for tools that copy metadata verbatim.
  const uint8_t* raw() const { return file_ ? file_->data() : nullptr; }
  size_t kv_begin() const { return kv_begin_; }
  size_t kv_end() const { return kv_end_; }

  const std::vector<GGUFKV>& kvs() const { return kvs_; }
  const std::vector<Tensor>& tensors() const { return tensors_; }

  const GGUFKV* find_kv(const std::string& key) const;
  const Tensor* find_tensor(const std::string& name) const;

  // Typed getters with a default when the key is missing or has the wrong type.
  int64_t get_int(const std::string& key, int64_t def) const;
  double get_float(const std::string& key, double def) const;
  std::string get_string(const std::string& key, const std::string& def) const;

 private:
  std::unique_ptr<MappedFile> file_;
  uint32_t version_ = 0;
  size_t alignment_ = 32;
  size_t data_offset_ = 0;
  size_t kv_begin_ = 0;
  size_t kv_end_ = 0;
  std::vector<GGUFKV> kvs_;
  std::vector<Tensor> tensors_;
};

}  // namespace tikau
