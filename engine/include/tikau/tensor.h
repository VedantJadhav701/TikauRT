// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core tensor description. Element type ids match GGML/GGUF so GGUF files
// can be used without conversion.
#include <cstddef>
#include <cstdint>
#include <string>

namespace tikau {

enum class DType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  BF16 = 30,
  // tikau packed formats (written by tikau_pack; not GGML types). Four consecutive rows are interleaved block by
  // block so one NEON sdot (by-lane) instruction serves all four rows; same bytes per row as the base type.
  Q4_0x4 = 1024,
  Q4_1x4 = 1025,
  Q8_0x4 = 1026,
  Q6_Kx4 = 1027,
  Q4_Kx4 = 1028,
  Q5_Kx4 = 1029,
  Q5_0x4 = 1030,
  Q5_1x4 = 1031,
};

// Rows interleaved per group for packed types (4), 1 for ordinary types.
int packed_rows(DType t);
// The ordinary type a packed type was made from (itself for ordinary types).
DType base_type(DType t);

struct TypeTraits {
  int64_t block_size;  // elements per block (1 for plain types); 0 = unknown type
  size_t type_size;    // bytes per block
  const char* name;
};

const TypeTraits& type_traits(DType t);

// Bytes needed for n elements of type t (n must be a multiple of the block size).
// Returns 0 for unknown types or a non-multiple n.
size_t row_size(DType t, int64_t n);

constexpr int kMaxDims = 4;

struct Tensor {
  std::string name;
  DType type = DType::F32;
  int n_dims = 0;
  int64_t ne[kMaxDims] = {1, 1, 1, 1};  // ne[0] is the fastest-varying dimension
  void* data = nullptr;                  // not owned

  int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
  int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
  size_t row_bytes() const { return row_size(type, ne[0]); }
  size_t nbytes() const { return row_bytes() * static_cast<size_t>(nrows()); }

  float* f32() { return static_cast<float*>(data); }
  const float* f32() const { return static_cast<const float*>(data); }
};

}  // namespace tikau
