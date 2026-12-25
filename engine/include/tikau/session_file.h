// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// SessionFile: a session's KV cache on flash, so a chat survives the app being killed.
//
// Android kills apps in the background without warning (SIGKILL: no callback runs). Without a saved cache the whole
// conversation has to be read again, at prompt speed. The cache is positional, so the file is an append-only log: each
// save writes one record with only the positions added since the last save, straight from the cache (no extra memory).
//  - Killed while saving: the last record is incomplete, its checksum fails, and the state is the save before it.
//  - Slides, drops and rewinds since the last save are written in the record and replayed, with the same code on the
//    same values, so a restored cache is bit for bit the saved one. A file with much dead weight is rewritten (to a
//    temporary file, then renamed over the old one).
//  - The file holds the conversation (token ids and cache). Keep it in the app's private, not-backed-up storage; it is
//    created readable by its owner only.
#include <cstdint>
#include <string>
#include <vector>

#include "tikau/model.h"

namespace tikau {

class SessionFile {
 public:
  SessionFile() = default;
  ~SessionFile();
  SessionFile(const SessionFile&) = delete;
  SessionFile& operator=(const SessionFile&) = delete;

  // Attach to a file and load what it holds into the session (replacing the session's contents). A missing file, or one
  // that does not fit (other model, other cache format, longer than n_ctx, damaged from the start), gives an empty
  // session and is replaced at the first save; why() then says what was wrong. False only if the path cannot be used
  // (no permission, or open in another process). The session must outlive this object or be close()d first.
  bool open(const std::string& path, Session& s, std::string* err);
  void close();

  // Write everything new since the last save as one record. `note` is the caller's own data (such as the transcript);
  // it is saved and restored together with the cache, never one without the other. On failure (disk full) the earlier
  // saves stay valid. durable: also wait for the flash (needed against power loss only; a killed app loses nothing
  // that was written).
  bool save(const std::string& note, std::string* err, bool durable = false);
  const std::string& note() const { return note_; }

  // Save, then give the cache's memory back to the system: a smaller target while in the background. unpark() reads it
  // back. In between, the session is empty and must not be used.
  bool park(const std::string& note, std::string* err);
  bool unpark(std::string* err);
  bool parked() const { return parked_; }
  // Back to the last save, after the session was used for something else.
  bool reload(std::string* err);
  // Empty the file and the session: nothing of the conversation stays in either.
  void forget();
  bool is_open() const { return fd_ >= 0; }
  // The session holds exactly what the last save (or open) had: note() describes it.
  bool in_sync() const { return s_ && !parked_ && s_->saver_ == this && s_->saved_ == s_->n_past_ && s_->edits_.empty(); }

  int64_t restored() const { return restored_; }     // positions loaded by the last open() / unpark()
  int64_t file_bytes() const { return end_; }
  int64_t written_bytes() const { return written_; }  // since open(), rewrites included (flash wear)
  const std::string& why() const { return why_; }

 private:
  bool load(std::string* err);
  bool start_file(std::string* err);  // a new file with one record holding the whole session
  bool append(int fd, int64_t* end, int64_t from, bool with_edits, const std::string& note, std::string* err);
  int64_t position_bytes() const;

  Session* s_ = nullptr;
  std::string path_, note_, why_;
  int fd_ = -1;
  uint64_t chain_ = 0;  // hash of the last good record
  int64_t end_ = 0;  // bytes of valid records; the next one goes here
  int64_t restored_ = 0, written_ = 0;
  bool parked_ = false;
};

}  // namespace tikau
