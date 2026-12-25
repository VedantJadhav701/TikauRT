// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Read-only memory-mapped file. Weights stay file-backed (page cache), so the
// OS can drop and re-read them under memory pressure instead of killing the app.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tikau {

class MappedFile {
 public:
  // Returns nullptr on failure and fills *err (if given).
  static std::unique_ptr<MappedFile> open(const std::string& path, std::string* err);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  // Take the file's pages out of this process (its RssFile drops to ~0). The data stays valid: the next access maps it
  // again, from the page cache while it is still there, else from storage. For the time in the background, where
  // Android may kill the app that looks largest.
  void release_pages() const;

 private:
  MappedFile() = default;
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#endif
};

}  // namespace tikau
