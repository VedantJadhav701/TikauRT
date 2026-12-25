// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fixed-capacity bump allocator for activations and scratch buffers.
// All memory is reserved once up front, so the engine's anonymous-memory
// footprint is known before inference starts (key for avoiding Android LMK kills).
#include <cstddef>
#include <cstdint>

namespace tikau {

class Arena {
 public:
  explicit Arena(size_t capacity_bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  bool valid() const { return base_ != nullptr; }

  // Returns nullptr when the request does not fit; never throws.
  // align must be a power of two.
  void* alloc(size_t bytes, size_t align = 64);

  template <typename T>
  T* alloc_array(size_t count, size_t align = 64) {
    return static_cast<T*>(alloc(count * sizeof(T), align));
  }

  void reset() { offset_ = 0; }
  size_t used() const { return offset_; }
  size_t peak() const { return peak_; }
  size_t capacity() const { return capacity_; }

  static constexpr size_t kBaseAlign = 64;

 private:
  uint8_t* base_ = nullptr;
  size_t capacity_ = 0;
  size_t offset_ = 0;
  size_t peak_ = 0;
};

}  // namespace tikau
