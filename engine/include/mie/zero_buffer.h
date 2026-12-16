#pragma once
// ZeroBuffer: a large float buffer that reads as zeros and costs memory only where it has been written.
//
// The KV cache is sized for the whole context (Llama-3.2-1B, 2048 tokens: 128 MB) but a chat usually fills a small
// part of it. A std::vector zero-fills the whole buffer at once, so all of it counts as the app's anonymous memory
// (what Android's low-memory killer judges) from the moment the model loads. Here the memory comes from an anonymous
// mapping: the kernel backs a page only when it is first written, and release() hands pages back.
#include <cstddef>

namespace mie {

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
  float* data() { return p_; }
  const float* data() const { return p_; }
  size_t size() const { return n_; }

 private:
  void free_all();
  float* p_ = nullptr;
  size_t n_ = 0;
  size_t bytes_ = 0;
  bool mapped_ = false;  // true: from mmap (else calloc fallback)
};

}  // namespace mie
