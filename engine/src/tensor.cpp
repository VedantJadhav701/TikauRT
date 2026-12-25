// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/tensor.h"

namespace tikau {

const TypeTraits& type_traits(DType t) {
  static const TypeTraits kF32{1, 4, "F32"};
  static const TypeTraits kF16{1, 2, "F16"};
  static const TypeTraits kBF16{1, 2, "BF16"};
  static const TypeTraits kQ4_0{32, 18, "Q4_0"};
  static const TypeTraits kQ4_1{32, 20, "Q4_1"};
  static const TypeTraits kQ5_0{32, 22, "Q5_0"};
  static const TypeTraits kQ5_1{32, 24, "Q5_1"};
  static const TypeTraits kQ8_0{32, 34, "Q8_0"};
  static const TypeTraits kQ8_1{32, 36, "Q8_1"};
  static const TypeTraits kQ2_K{256, 84, "Q2_K"};
  static const TypeTraits kQ3_K{256, 110, "Q3_K"};
  static const TypeTraits kQ4_K{256, 144, "Q4_K"};
  static const TypeTraits kQ5_K{256, 176, "Q5_K"};
  static const TypeTraits kQ6_K{256, 210, "Q6_K"};
  static const TypeTraits kQ8_K{256, 292, "Q8_K"};
  static const TypeTraits kQ4_0x4{32, 18, "Q4_0x4"};
  static const TypeTraits kQ4_1x4{32, 20, "Q4_1x4"};
  static const TypeTraits kQ8_0x4{32, 34, "Q8_0x4"};
  static const TypeTraits kQ6_Kx4{256, 210, "Q6_Kx4"};
  static const TypeTraits kQ4_Kx4{256, 144, "Q4_Kx4"};
  static const TypeTraits kQ5_Kx4{256, 176, "Q5_Kx4"};
  static const TypeTraits kQ5_0x4{32, 22, "Q5_0x4"};
  static const TypeTraits kQ5_1x4{32, 24, "Q5_1x4"};
  static const TypeTraits kUnknown{0, 0, "UNKNOWN"};

  switch (t) {
    case DType::F32: return kF32;
    case DType::F16: return kF16;
    case DType::BF16: return kBF16;
    case DType::Q4_0: return kQ4_0;
    case DType::Q4_1: return kQ4_1;
    case DType::Q5_0: return kQ5_0;
    case DType::Q5_1: return kQ5_1;
    case DType::Q8_0: return kQ8_0;
    case DType::Q8_1: return kQ8_1;
    case DType::Q2_K: return kQ2_K;
    case DType::Q3_K: return kQ3_K;
    case DType::Q4_K: return kQ4_K;
    case DType::Q5_K: return kQ5_K;
    case DType::Q6_K: return kQ6_K;
    case DType::Q8_K: return kQ8_K;
    case DType::Q4_0x4: return kQ4_0x4;
    case DType::Q4_1x4: return kQ4_1x4;
    case DType::Q8_0x4: return kQ8_0x4;
    case DType::Q6_Kx4: return kQ6_Kx4;
    case DType::Q4_Kx4: return kQ4_Kx4;
    case DType::Q5_Kx4: return kQ5_Kx4;
    case DType::Q5_0x4: return kQ5_0x4;
    case DType::Q5_1x4: return kQ5_1x4;
  }
  return kUnknown;
}

int packed_rows(DType t) {
  return (t == DType::Q4_0x4 || t == DType::Q4_1x4 || t == DType::Q8_0x4 || t == DType::Q6_Kx4 ||
          t == DType::Q4_Kx4 || t == DType::Q5_Kx4 || t == DType::Q5_0x4 || t == DType::Q5_1x4) ? 4 : 1;
}

DType base_type(DType t) {
  switch (t) {
    case DType::Q4_0x4: return DType::Q4_0;
    case DType::Q4_1x4: return DType::Q4_1;
    case DType::Q8_0x4: return DType::Q8_0;
    case DType::Q6_Kx4: return DType::Q6_K;
    case DType::Q4_Kx4: return DType::Q4_K;
    case DType::Q5_Kx4: return DType::Q5_K;
    case DType::Q5_0x4: return DType::Q5_0;
    case DType::Q5_1x4: return DType::Q5_1;
    default: return t;
  }
}

size_t row_size(DType t, int64_t n) {
  const TypeTraits& tr = type_traits(t);
  if (tr.block_size == 0 || n < 0 || n % tr.block_size != 0) return 0;
  return static_cast<size_t>(n / tr.block_size) * tr.type_size;
}

}  // namespace tikau
