// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Packed weight layouts (Q4_0x4, Q4_1x4, Q8_0x4, Q6_Kx4). Four consecutive rows are stored as one group, block by block:
//
//   Q4_0x4 block (72 B):  d[4] fp16 | V0..V3 (16 B each)       V_j[4r + k] = qs_r[4j + k] ^ 0x88
//   Q4_1x4 block (80 B):  d[4] fp16 | m[4] fp16 | V0..V3        V_j[4r + k] = qs_r[4j + k]
//   Q8_0x4 block (136 B): d[4] fp16 | V0..V7 (16 B each)        V_j[4r + k] = qs_r[4j + k]
//   Q6_Kx4 super-block (840 B): see pack.cpp (low nibbles as in Q4, high 2 bits gathered in two vectors)
//
// where r is the row within the group, qs_r the base block's quant bytes and k = 0..3. With this order one
// sdot-by-lane instruction multiplies 4 bytes of each of the 4 rows by the same 4 activation bytes. The ^ 0x88
// makes Q4_0's nibbles signed (q - 8) after a shift, saving the subtraction. Packing only reorders bytes, so a
// packed tensor has exactly the size of the original and unpacks to identical rows.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "tikau/tensor.h"

namespace tikau {

class GGUFFile;

// Packed type for a base type, or the base type itself if it has no packed form.
DType packed_type_for(DType base);

// Pack one group of 4 rows (each row_bytes long, contiguous in src) into dst (4 * row_bytes).
bool pack_group(DType packed, const uint8_t* src, size_t row_bytes, int64_t n_in, uint8_t* dst);

// Reconstruct the original (base type) bytes of row o of W, packed or not.
bool unpack_row(const Tensor& W, int64_t o, uint8_t* dst);

// Dequantize row o of W to float, for packed and ordinary types alike.
bool dequantize_tensor_row(const Tensor& W, int64_t o, float* dst);

struct PackStats {
  size_t tensors = 0, packed = 0;
  uint64_t packed_bytes = 0;
};

// Whether a file has been through pack_file. Files made before the engine got its name say "mie.packed"; the layout is the same.
bool is_packed_file(const GGUFFile& g);

// Rewrite the GGUF `from` as `to`, with every matrix that has a packed form in it, and check the result against the original.
// Metadata is copied byte for byte (plus a "tikau.packed" key); tensors keep their names, shapes and sizes. The result is
// memory-mapped by the engine like any GGUF, so the faster layout costs no private memory. progress(done, total) returns false
// to stop. After a failure `to` may be left incomplete.
bool pack_file(const std::string& from, const std::string& to, std::string* err,
               const std::function<bool(uint64_t, uint64_t)>& progress = nullptr, PackStats* stats = nullptr);

}  // namespace tikau
