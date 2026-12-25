// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// For HogService (low-memory test): takes memory and never gives it back.
#include <jni.h>
#include <sys/mman.h>

#include <cstdint>

extern "C" JNIEXPORT jboolean JNICALL Java_dev_tikaurt_testapp_HogService_takeMemory(JNIEnv*, jclass, jint mb) {
  static uint64_t x = 88172645463325252ull;
  const size_t bytes = static_cast<size_t>(mb) << 20;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return false;
  auto* w = static_cast<uint64_t*>(p);
  for (size_t i = 0; i < bytes / 8; ++i) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    w[i] = x;
  }
  return true;
}
