// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/zero_buffer.h"

#include <cstdlib>
#include <cstring>

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define TIKAU_HAVE_MMAP 1
#endif

namespace tikau {

ZeroBuffer::~ZeroBuffer() { free_all(); }

void ZeroBuffer::free_all() {
  if (!p_) return;
#if defined(TIKAU_HAVE_MMAP)
  if (mapped_) munmap(p_, bytes_);
  else std::free(p_);
#else
  std::free(p_);
#endif
  p_ = nullptr;
  n_ = bytes_ = 0;
  mapped_ = false;
}

bool ZeroBuffer::allocate(size_t n) {
  free_all();
  if (n == 0) return true;
  bytes_ = n * sizeof(float);
#if defined(TIKAU_HAVE_MMAP)
  void* m = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m != MAP_FAILED) {
    p_ = static_cast<float*>(m);
    n_ = n;
    mapped_ = true;
    return true;
  }
#endif
  p_ = static_cast<float*>(std::calloc(n, sizeof(float)));
  if (!p_) {
    bytes_ = 0;
    return false;
  }
  n_ = n;
  return true;
}

void ZeroBuffer::release() {
  if (!p_) return;
#if defined(TIKAU_HAVE_MMAP)
  // Private anonymous mapping: MADV_DONTNEED frees the pages and later reads see zeros.
  if (mapped_ && madvise(p_, bytes_, MADV_DONTNEED) == 0) return;
#endif
  std::memset(p_, 0, bytes_);
}

void ZeroBuffer::release_bytes(size_t begin, size_t end) {
#if defined(TIKAU_HAVE_MMAP)
  if (!mapped_) return;
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));  // 4 KB, or 16 KB on newer Android devices
  end = end >= bytes_ ? (bytes_ + page - 1) / page * page : end / page * page;  // the mapping owns its last page
  begin = (begin + page - 1) / page * page;
  if (begin < end) madvise(reinterpret_cast<char*>(p_) + begin, end - begin, MADV_DONTNEED);
#else
  (void)begin;
  (void)end;
#endif
}

}  // namespace tikau
