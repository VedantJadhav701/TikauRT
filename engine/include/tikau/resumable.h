// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// ResumableGenerator: generation that goes on after the app was killed, greedy or sampled (generator().sampling; a run must
// go on with the settings and the seed it was started with).
//
// Runs a LookupGenerator and keeps the session and the token ids so far in a SessionFile: during a long prompt, after
// it, and every save_every written tokens. start() with the prompt of an interrupted run goes on from its last save;
// the text is the one an uninterrupted run gives (scripts/phone/kill_test.sh checks this with SIGKILL on the phone).
//
// The next question of a chat starts the same way: its prompt (chat.h) begins with what the session already holds, so only
// the new part is evaluated.
#include <cstdint>
#include <string>
#include <vector>

#include "tikau/lookup.h"
#include "tikau/memory_governor.h"
#include "tikau/session_file.h"

namespace tikau {

class ResumableGenerator {
 public:
  // file: open (or parked) on the same session, or nullptr / not open to generate without saving.
  ResumableGenerator(Session& s, SessionFile* file, int save_every = 32) : s_(s), file_(file), every_(save_every), gen_(s) {}

  // Evaluate the prompt, except for what the session holds of it already. If the file has an interrupted run of this very
  // prompt, go on with it: written() then already holds the restored tokens.
  // should_stop (optional) is asked between pieces of a long prompt; true gives an error "stopped".
  bool start(const std::vector<int32_t>& prompt, std::string* err, bool (*should_stop)(void*) = nullptr, void* arg = nullptr);
  // Before start(): fresh = use nothing of what is held; take_written = false: use what is held of the prompt, but write the
  // answer anew.
  void set_reuse(bool fresh, bool take_written) { fresh_ = fresh; take_written_ = take_written; }
  // Before start(): the prompt goes on from the held tokens without [begin, begin + count) (see ChatPrompt).
  void set_cut(int64_t begin, int64_t count) { cut_begin_ = begin; cut_count_ = count; }
  // The text the file's session stands for: every prompt and written token, also those a full cache has dropped.
  std::vector<int32_t> held() const;
  bool step(std::string* err);  // append one or more tokens to written()
  // Watch the phone's memory while generating (checked about once a second, also during a long prompt) and act as
  // memory_governor.h says. n_keep: first positions a shrinking cache never drops (BOS + system prompt). The text
  // changes only if the level becomes Critical and the text is longer than the reduced limit. The session gets a window
  // (Session::set_window) whose limit follows the governor, so a text longer than the context slides instead of failing.
  // Call before start(). meminfo: for tests.
  void watch_memory(const MemoryRule& rule, int64_t n_keep, const std::string& meminfo = "/proc/meminfo");
  const MemoryGovernor& governor() const { return gov_; }
  // One line per change of level or limit, for logs.
  const std::vector<std::string>& memory_events() const { return events_; }
  // Save now (step() and start() do it by themselves). A failure is kept in save_error() and does not stop generation.
  void save();

  const std::vector<int32_t>& written() const { return out_; }
  LookupGenerator& generator() { return gen_; }
  int64_t reused() const { return reused_; }  // prompt tokens taken over from the chat so far (not from a run of this prompt)
  int64_t restored_prompt() const { return restored_prompt_; }
  int64_t restored_written() const { return restored_written_; }
  double restore_ms() const { return restore_ms_; }
  int n_saves() const { return n_saves_; }
  double save_ms() const { return save_ms_; }  // all saves together
  const std::string& save_error() const { return save_err_; }

 private:
  bool check_memory(std::string* err);
  int64_t go_on_from(const std::vector<int32_t>& held);

  static constexpr int64_t kPiece = 128;  // prompt tokens between saves

  Session& s_;
  SessionFile* file_;
  int every_;
  LookupGenerator gen_;
  std::vector<int32_t> prompt_, out_;
  int64_t done_ = 0;     // prompt tokens evaluated
  size_t saved_ = 0;     // written tokens at the last save
  int64_t restored_prompt_ = 0, restored_written_ = 0, reused_ = 0;
  bool fresh_ = false, take_written_ = true;
  int64_t cut_begin_ = 0, cut_count_ = 0;
  double restore_ms_ = 0, save_ms_ = 0;
  int n_saves_ = 0;
  std::string save_err_;
  bool watch_ = false;
  MemoryRule rule_;
  MemoryGovernor gov_;
  int64_t keep_ = 0;
  std::string meminfo_;
  double next_check_ = 0;  // ms
  std::vector<std::string> events_;
};

}  // namespace tikau
