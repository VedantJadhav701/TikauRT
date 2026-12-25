// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#include "tikau/session_file.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>

#include "tikau/mapped_file.h"

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tikau {

namespace {

// Bump when the layout changes, or when the engine's arithmetic does (an old cache would then no longer be the one
// this build computes).
constexpr uint32_t kVersion = 2;
constexpr uint32_t kRecMagic = 0x3143524Du;  // "MRC1"
const char kMagic[8] = {'M', 'I', 'E', 'S', 'E', 'S', 'S', '1'};

struct FileHead {
  char magic[8];
  uint32_t version;
  uint32_t elem;  // bytes per cache value
  int64_t n_layer, kv_dim;
  uint64_t model;  // fingerprint
  uint64_t hash;   // of the fields above
};
static_assert(sizeof(FileHead) == 48, "file layout");

struct RecHead {
  uint32_t magic;
  uint32_t n_edits;
  int64_t begin, count;  // positions [begin, begin + count), after the edits
  int64_t swa_floor, swa_held;  // the session's, at the save (see Session)
  uint64_t note_len;
  uint64_t body_hash;
  uint64_t hash;  // of the fields above, chained from the previous record's (so leftovers of another file never fit)
};
static_assert(sizeof(RecHead) == 64, "file layout");

// 64-bit checksum against torn writes and bit rot (not against an attacker): four independent lanes, ~8 bytes each per
// step, so it keeps up with the flash.
uint64_t mix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9FB21C651E98DF25ull;
  return h ^ (h >> 32);
}
uint64_t hash_bytes(uint64_t seed, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t a[4] = {seed ^ 0x9E3779B185EBCA87ull, seed ^ 0xC2B2AE3D27D4EB4Full, seed ^ 0x165667B19E3779F9ull, seed + n};
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    uint64_t w[4];
    std::memcpy(w, p + i, 32);
    for (int l = 0; l < 4; ++l) a[l] = mix(a[l], w[l]);
  }
  for (; i < n; ++i) a[0] = mix(a[0], p[i]);
  return mix(mix(mix(a[0], a[1]), a[2]), a[3]);
}

uint64_t head_hash(const RecHead& r, uint64_t chain) { return hash_bytes(chain, &r, offsetof(RecHead, hash)); }

// The model, as far as the cache depends on it: its shape and a sample of every layer's weights.
uint64_t fingerprint(const Model& m, bool fast) {
  const ModelConfig& c = m.config();
  uint64_t h = hash_bytes(fast ? 1 : 2, c.arch.data(), c.arch.size());
  for (int64_t v : {c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_rot, c.n_ff, c.n_vocab, c.n_swa})
    h = mix(h, static_cast<uint64_t>(v));
  for (float v : {c.rope_theta, c.rope_theta_swa, c.rms_eps}) h = hash_bytes(h, &v, sizeof v);
  auto sample = [&](const Tensor* t) {
    if (!t) return;
    h = mix(h, static_cast<uint64_t>(t->type));
    h = hash_bytes(h, t->data, std::min<size_t>(256, row_size(t->type, t->ne[0])));
  };
  sample(m.tok_embd);
  for (const LayerWeights& L : m.layers) {
    sample(L.wq);
    sample(L.ffn_down);
  }
  return h;
}

#if !defined(_WIN32)
bool write_all(int fd, const void* data, size_t n, int64_t at) {
  const auto* p = static_cast<const char*>(data);
  while (n > 0) {
    const ssize_t w = ::pwrite(fd, p, n, static_cast<off_t>(at));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += w;
    at += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}
std::string sys_err(const std::string& what) { return what + ": " + std::strerror(errno); }
#endif

}  // namespace

SessionFile::~SessionFile() { close(); }

int64_t SessionFile::position_bytes() const {
  const ModelConfig& c = s_->model_->config();
  return 2 * c.n_layer * c.n_head_kv * c.head_dim * (s_->kv16_ ? 2 : 4);
}

#if defined(_WIN32)

bool SessionFile::open(const std::string&, Session&, std::string* err) { *err = "session files: not supported on Windows"; return false; }
void SessionFile::close() {}
bool SessionFile::save(const std::string&, std::string* err, bool) { *err = "no session file"; return false; }
bool SessionFile::park(const std::string&, std::string* err) { *err = "no session file"; return false; }
bool SessionFile::unpark(std::string* err) { *err = "no session file"; return false; }
bool SessionFile::reload(std::string* err) { *err = "no session file"; return false; }
void SessionFile::forget() {}

#else

void SessionFile::close() {
  if (fd_ >= 0) ::close(fd_);
  if (s_ && s_->saver_ == this) s_->saver_ = nullptr;
  fd_ = -1;
  s_ = nullptr;
  end_ = 0;
  parked_ = false;
}

bool SessionFile::open(const std::string& path, Session& s, std::string* err) {
  close();
  if (!s.model_) {
    *err = "session not initialised";
    return false;
  }
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  if (fd < 0) {
    *err = sys_err("cannot open " + path);
    return false;
  }
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    *err = sys_err("in use: " + path);
    ::close(fd);
    return false;
  }
  fd_ = fd;
  s_ = &s;
  path_ = path;
  written_ = 0;
  return load(err);
}

// Read the file into the session. First check every record without touching the session, then apply the good ones.
bool SessionFile::load(std::string* err) {
  Session& s = *s_;
  const ModelConfig& c = s.model_->config();
  s.reset();
  s.saver_ = nullptr;
  note_.clear();
  why_.clear();
  end_ = 0;
  restored_ = 0;
  struct stat st;
  if (::fstat(fd_, &st) != 0) {
    *err = sys_err("cannot read " + path_);
    return false;
  }
  if (st.st_size == 0) return true;  // new file
  std::unique_ptr<MappedFile> map = MappedFile::open(path_, err);
  if (!map) return false;
  const uint8_t* p = map->data();
  const int64_t size = static_cast<int64_t>(map->size());
  const int64_t kv_dim = c.n_head_kv * c.head_dim;
  const size_t elem = s.kv16_ ? 2 : 4;

  FileHead fh;
  if (size < static_cast<int64_t>(sizeof fh)) {
    why_ = "damaged header";
    return true;
  }
  std::memcpy(&fh, p, sizeof fh);
  if (std::memcmp(fh.magic, kMagic, 8) != 0 || fh.hash != hash_bytes(0, &fh, offsetof(FileHead, hash))) why_ = "damaged header";
  else if (fh.version != kVersion) why_ = "written by another version";
  else if (fh.model != fingerprint(*s.model_, s.opt_.fast)) why_ = "another model";
  else if (fh.elem != elem || fh.n_layer != c.n_layer || fh.kv_dim != kv_dim) why_ = "another cache format";
  if (!why_.empty()) return true;

  struct Rec {
    RecHead h;
    const uint8_t *edits, *ids, *note, *kv;
  };
  std::vector<Rec> recs;
  int64_t at = sizeof fh, held = 0;
  uint64_t chain = fh.hash;
  while (size - at >= static_cast<int64_t>(sizeof(RecHead))) {
    Rec r;
    std::memcpy(&r.h, p + at, sizeof r.h);
    if (r.h.magic != kRecMagic || r.h.hash != head_hash(r.h, chain)) break;
    const int64_t left = size - at - static_cast<int64_t>(sizeof(RecHead));
    if (r.h.begin < 0 || r.h.count < 0 || r.h.count > left / position_bytes() || r.h.note_len > static_cast<uint64_t>(left)) break;
    const int64_t body = 16 * static_cast<int64_t>(r.h.n_edits) + 4 * r.h.count + static_cast<int64_t>(r.h.note_len) +
                         r.h.count * position_bytes();
    if (body > left) break;
    r.edits = p + at + sizeof(RecHead);
    r.ids = r.edits + 16 * static_cast<size_t>(r.h.n_edits);
    r.note = r.ids + 4 * r.h.count;
    r.kv = r.note + r.h.note_len;
    // Same pieces, in the same order, as append() hashed them.
    uint64_t h = hash_bytes(0, r.edits, static_cast<size_t>(r.note - r.edits));
    h = hash_bytes(h, r.note, r.h.note_len);
    const size_t part = static_cast<size_t>(r.h.count * kv_dim) * elem;
    for (int64_t i = 0; i < 2 * c.n_layer; ++i) h = hash_bytes(h, r.kv + static_cast<size_t>(i) * part, part);
    if (h != r.h.body_hash) break;
    // The positions must add up.
    bool ok = true;
    for (uint32_t e = 0; e < r.h.n_edits; ++e) {
      int64_t v[2];
      std::memcpy(v, r.edits + 16 * e, 16);
      ok = ok && v[0] >= 0 && v[1] >= 0 && v[1] <= held && v[0] <= held - v[1];
      if (ok) held -= v[1];
    }
    if (!ok || r.h.begin != held) break;
    held += r.h.count;
    if (r.h.swa_held < 0 || r.h.swa_held > held || r.h.swa_floor < 0 || r.h.swa_floor > held) break;
    if (held > s.n_ctx_) {
      why_ = "longer than this session's context";
      return true;
    }
    at += static_cast<int64_t>(sizeof(RecHead)) + body;
    chain = r.h.hash;
    recs.push_back(r);
  }
  if (recs.empty()) {
    why_ = "no complete save";
    return true;
  }
  if (at < size) why_ = "last save incomplete, using the one before";

  for (const Rec& r : recs) {
    for (uint32_t e = 0; e < r.h.n_edits; ++e) {
      int64_t v[2];
      std::memcpy(v, r.edits + 16 * e, 16);
      // Values freed before a save are in the file as whatever was left there; move them along, they are never used.
      s.drop_range(v[0], v[1]);
      s.swa_floor_ = s.swa_held_ = 0;
    }
    const size_t part = static_cast<size_t>(r.h.count * kv_dim) * elem;
    for (int64_t l = 0; l < c.n_layer; ++l) {
      const size_t off = static_cast<size_t>((l * s.n_ctx_ + r.h.begin) * kv_dim) * elem;
      std::memcpy(reinterpret_cast<uint8_t*>(s.k_cache_.data()) + off, r.kv + static_cast<size_t>(2 * l) * part, part);
      std::memcpy(reinterpret_cast<uint8_t*>(s.v_cache_.data()) + off, r.kv + static_cast<size_t>(2 * l + 1) * part, part);
    }
    s.ids_.resize(static_cast<size_t>(r.h.begin + r.h.count));
    if (r.h.count > 0) std::memcpy(&s.ids_[static_cast<size_t>(r.h.begin)], r.ids, 4 * static_cast<size_t>(r.h.count));
    s.n_past_ = r.h.begin + r.h.count;
    s.kv_hwm_ = std::max(s.kv_hwm_, s.n_past_);
  }
  note_.assign(reinterpret_cast<const char*>(recs.back().note), recs.back().h.note_len);
  s.n_slides_ = s.n_dropped_ = 0;
  s.swa_floor_ = recs.back().h.swa_floor;
  s.swa_held_ = recs.back().h.swa_held;
  if (s.swa_held_ > 0) s.free_local_range(0, s.swa_held_);
  s.free_old_local(1);
  s.saver_ = this;
  s.saved_ = s.n_past_;
  s.edits_.clear();
  chain_ = chain;
  end_ = at;
  restored_ = s.n_past_;
  if (at < size && ::ftruncate(fd_, static_cast<off_t>(at)) != 0) end_ = 0;  // cannot cut it: next save starts a new file
  return true;
}

bool SessionFile::append(int fd, int64_t* end, int64_t from, bool with_edits, const std::string& note, std::string* err) {
  Session& s = *s_;
  const ModelConfig& c = s.model_->config();
  const int64_t kv_dim = c.n_head_kv * c.head_dim, count = s.n_past_ - from;
  const size_t elem = s.kv16_ ? 2 : 4, part = static_cast<size_t>(count * kv_dim) * elem;
  std::vector<uint8_t> head(sizeof(RecHead));
  auto put = [&](const void* d, size_t n) {
    const auto* b = static_cast<const uint8_t*>(d);
    head.insert(head.end(), b, b + n);
  };
  RecHead r{};
  r.magic = kRecMagic;
  r.begin = from;
  r.count = count;
  r.swa_floor = s.swa_floor_;
  r.swa_held = s.swa_held_;
  r.note_len = note.size();
  if (with_edits)
    for (const auto& e : s.edits_) {
      const int64_t v[2] = {e.first, e.second};
      put(v, sizeof v);
      ++r.n_edits;
    }
  if (count > 0) put(&s.ids_[static_cast<size_t>(from)], 4 * static_cast<size_t>(count));
  uint64_t h = hash_bytes(0, head.data() + sizeof r, head.size() - sizeof r);
  h = hash_bytes(h, note.data(), note.size());
  put(note.data(), note.size());
  auto block = [&](int64_t i) {
    ZeroBuffer& b = i % 2 ? s.v_cache_ : s.k_cache_;
    return reinterpret_cast<const uint8_t*>(b.data()) + static_cast<size_t>((i / 2 * s.n_ctx_ + from) * kv_dim) * elem;
  };
  for (int64_t i = 0; i < 2 * c.n_layer; ++i) h = hash_bytes(h, block(i), part);
  r.body_hash = h;
  r.hash = head_hash(r, chain_);
  std::memcpy(head.data(), &r, sizeof r);

  int64_t at = *end;
  bool ok = write_all(fd, head.data(), head.size(), at);
  at += static_cast<int64_t>(head.size());
  for (int64_t i = 0; ok && i < 2 * c.n_layer; ++i, at += static_cast<int64_t>(part)) ok = write_all(fd, block(i), part, at);
  if (!ok) {
    *err = sys_err("cannot write the session file");
    return false;
  }
  written_ += at - *end;
  *end = at;
  chain_ = r.hash;
  return true;
}

bool SessionFile::start_file(std::string* err) {
  Session& s = *s_;
  const ModelConfig& c = s.model_->config();
  const std::string tmp = path_ + ".tmp";
  const int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) {
    *err = sys_err("cannot create " + tmp);
    return false;
  }
  FileHead fh{};
  std::memcpy(fh.magic, kMagic, 8);
  fh.version = kVersion;
  fh.elem = s.kv16_ ? 2 : 4;
  fh.n_layer = c.n_layer;
  fh.kv_dim = c.n_head_kv * c.head_dim;
  fh.model = fingerprint(*s.model_, s.opt_.fast);
  fh.hash = hash_bytes(0, &fh, offsetof(FileHead, hash));
  const uint64_t old_chain = chain_;
  chain_ = fh.hash;
  int64_t end = sizeof fh;
  bool ok = ::flock(fd, LOCK_EX | LOCK_NB) == 0 && write_all(fd, &fh, sizeof fh, 0);
  if (!ok) *err = sys_err("cannot write " + tmp);
  ok = ok && append(fd, &end, 0, false, note_, err);
  if (ok && ::rename(tmp.c_str(), path_.c_str()) != 0) {
    *err = sys_err("cannot replace " + path_);
    ok = false;
  }
  if (!ok) {
    ::close(fd);
    ::unlink(tmp.c_str());
    chain_ = old_chain;
    return false;
  }
  ::close(fd_);
  fd_ = fd;
  end_ = end;
  return true;
}

bool SessionFile::save(const std::string& note, std::string* err, bool durable) {
  if (fd_ < 0 || parked_) {
    *err = parked_ ? "session file: parked" : "session file: not open";
    return false;
  }
  Session& s = *s_;
  const std::string old_note = note_;
  const bool ours = s.saver_ == this && end_ > 0;
  if (ours && s.saved_ == s.n_past_ && s.edits_.empty() && note == note_) return !durable || ::fdatasync(fd_) == 0;
  // Rewrite when there is nothing to continue, or when more than half of the file would be positions no longer held.
  const int64_t live = s.n_past_ * position_bytes();
  const int64_t grow = ours ? (s.n_past_ - s.saved_) * position_bytes() : 0;
  note_ = note;
  bool ok;
  if (!ours || s.saved_ == 0 || end_ + grow > 2 * live + (4 << 20)) {
    ok = start_file(err);
  } else {
    ok = append(fd_, &end_, s.saved_, true, note, err);
    if (!ok && ::ftruncate(fd_, static_cast<off_t>(end_)) != 0) {
      // The torn record stays behind the good ones; load() ignores it and the next save overwrites it.
    }
  }
  if (!ok) {
    note_ = old_note;
    return false;
  }
  s.saver_ = this;
  s.saved_ = s.n_past_;
  s.edits_.clear();
  if (durable && ::fdatasync(fd_) != 0) {
    *err = sys_err("fdatasync");
    return false;
  }
  return true;
}

bool SessionFile::park(const std::string& note, std::string* err) {
  if (!save(note, err)) return false;
  s_->reset();
  s_->saver_ = nullptr;
  parked_ = true;
  return true;
}

bool SessionFile::reload(std::string* err) {
  if (fd_ < 0) {
    *err = "session file: not open";
    return false;
  }
  parked_ = false;
  return load(err);
}

void SessionFile::forget() {
  if (fd_ < 0) return;
  s_->reset();
  s_->saver_ = nullptr;
  s_->saved_ = 0;
  s_->edits_.clear();
  note_.clear();
  parked_ = false;
  end_ = 0;
  if (::ftruncate(fd_, 0) != 0) {
    // Not cut: the next save replaces the file.
  }
}

bool SessionFile::unpark(std::string* err) {
  if (!parked_) {
    *err = "session file: not parked";
    return false;
  }
  const std::string note = note_;
  if (!load(err)) return false;
  parked_ = false;
  if (end_ == 0) {
    *err = "the parked session is gone: " + (why_.empty() ? "empty file" : why_);
    return false;
  }
  return true;
}

#endif

}  // namespace tikau
