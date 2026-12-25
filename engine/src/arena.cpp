// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/arena.h"

#include <new>

namespace tikau {

Arena::Arena(size_t capacity_bytes) {
  if (capacity_bytes == 0) return;
  base_ = static_cast<uint8_t*>(
      ::operator new(capacity_bytes, std::align_val_t(kBaseAlign), std::nothrow));
  if (base_) capacity_ = capacity_bytes;
}

Arena::~Arena() {
  if (base_) ::operator delete(base_, std::align_val_t(kBaseAlign));
}

void* Arena::alloc(size_t bytes, size_t align) {
  if (!base_ || align == 0 || (align & (align - 1)) != 0 || align > kBaseAlign) return nullptr;
  const size_t start = (offset_ + (align - 1)) & ~(align - 1);
  if (start > capacity_ || bytes > capacity_ - start) return nullptr;
  offset_ = start + bytes;
  if (offset_ > peak_) peak_ = offset_;
  return base_ + start;
}

}  // namespace tikau
