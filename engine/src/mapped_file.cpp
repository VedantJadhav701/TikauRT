// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/mapped_file.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tikau {

namespace {
void set_err(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}
}  // namespace

#if defined(_WIN32)

std::unique_ptr<MappedFile> MappedFile::open(const std::string& path, std::string* err) {
  HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    set_err(err, "cannot open file: " + path);
    return nullptr;
  }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(fh, &sz) || sz.QuadPart == 0) {
    CloseHandle(fh);
    set_err(err, "empty or unreadable file: " + path);
    return nullptr;
  }
  HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) {
    CloseHandle(fh);
    set_err(err, "CreateFileMapping failed: " + path);
    return nullptr;
  }
  void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (!p) {
    CloseHandle(mh);
    CloseHandle(fh);
    set_err(err, "MapViewOfFile failed: " + path);
    return nullptr;
  }
  std::unique_ptr<MappedFile> mf(new MappedFile());
  mf->data_ = static_cast<const uint8_t*>(p);
  mf->size_ = static_cast<size_t>(sz.QuadPart);
  mf->file_handle_ = fh;
  mf->map_handle_ = mh;
  return mf;
}

MappedFile::~MappedFile() {
  if (data_) UnmapViewOfFile(data_);
  if (map_handle_) CloseHandle(static_cast<HANDLE>(map_handle_));
  if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
}

void MappedFile::release_pages() const {}

#else

std::unique_ptr<MappedFile> MappedFile::open(const std::string& path, std::string* err) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    set_err(err, "cannot open file: " + path + " (" + std::strerror(errno) + ")");
    return nullptr;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    set_err(err, "empty or unreadable file: " + path);
    return nullptr;
  }
  const size_t size = static_cast<size_t>(st.st_size);
  void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping keeps its own reference to the file
  if (p == MAP_FAILED) {
    set_err(err, "mmap failed: " + path + " (" + std::strerror(errno) + ")");
    return nullptr;
  }
  std::unique_ptr<MappedFile> mf(new MappedFile());
  mf->data_ = static_cast<const uint8_t*>(p);
  mf->size_ = size;
  return mf;
}

MappedFile::~MappedFile() {
  if (data_) munmap(const_cast<uint8_t*>(data_), size_);
}

void MappedFile::release_pages() const {
  // A private, read-only file mapping: nothing of ours can be lost.
  if (data_) madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
}

#endif

}  // namespace tikau
