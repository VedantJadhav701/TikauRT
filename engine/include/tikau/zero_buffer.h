// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// ZeroBuffer: a large float buffer that reads as zeros and costs memory only where it has been written.
//
// The KV cache is sized for the whole context (Llama-3.2-1B, 2048 tokens: 128 MB) but a chat usually fills a small
// part of it. A std::vector zero-fills the whole buffer at once, so all of it counts as the app's anonymous memory
// (what Android's low-memory killer judges) from the moment the model loads. Here the memory comes from an anonymous
// mapping: the kernel backs a page only when it is first written, and release() hands pages back.
#include <cstddef>
#include <cstdint>

namespace tikau {

class ZeroBuffer {
 public:
  ZeroBuffer() = default;
  ~ZeroBuffer();
  ZeroBuffer(const ZeroBuffer&) = delete;
  ZeroBuffer& operator=(const ZeroBuffer&) = delete;

  // Reserve n floats, all zero, none resident yet. Frees any earlier allocation. Returns false on failure.
  bool allocate(size_t n);
  // Return all pages to the system; the contents read as zeros again.
  void release();
  // Return the whole pages inside bytes [begin, end) to the system. What is left in that range is unspecified (zeros
  // in the released pages, old values at the edges), so only release what will be written before it is read.
  void release_bytes(size_t begin, size_t end);
  float* data() { return p_; }
  const float* data() const { return p_; }
  // The same memory as 16-bit values (2 * size() of them), e.g. an FP16 cache.
  uint16_t* data_u16() { return reinterpret_cast<uint16_t*>(p_); }
  const uint16_t* data_u16() const { return reinterpret_cast<const uint16_t*>(p_); }
  size_t size() const { return n_; }

 private:
  void free_all();
  float* p_ = nullptr;
  size_t n_ = 0;
  size_t bytes_ = 0;
  bool mapped_ = false;  // true: from mmap (else calloc fallback)
};

}  // namespace tikau
