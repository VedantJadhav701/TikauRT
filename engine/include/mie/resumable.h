#pragma once
// ResumableGenerator: greedy generation that goes on after the app was killed.
//
// Runs a LookupGenerator and keeps the session and the token ids so far in a SessionFile: during a long prompt, after
// it, and every save_every written tokens. start() with the prompt of an interrupted run goes on from its last save;
// the text is the one an uninterrupted run gives (tools/kill_test.sh checks this with SIGKILL on the phone).
#include <cstdint>
#include <string>
#include <vector>

#include "mie/lookup.h"
#include "mie/session_file.h"

namespace mie {

class ResumableGenerator {
 public:
  // file: open (or parked) on the same session, or nullptr / not open to generate without saving.
  ResumableGenerator(Session& s, SessionFile* file, int save_every = 32) : s_(s), file_(file), every_(save_every), gen_(s) {}

  // Evaluate the prompt, or what an earlier run left of it. written() then already holds the restored tokens.
  // should_stop (optional) is asked between pieces of a long prompt; true gives an error "stopped".
  bool start(const std::vector<int32_t>& prompt, std::string* err, bool (*should_stop)(void*) = nullptr, void* arg = nullptr);
  bool step(std::string* err);  // append one or more tokens to written()
  // Save now (step() and start() do it by themselves). A failure is kept in save_error() and does not stop generation.
  void save();

  const std::vector<int32_t>& written() const { return out_; }
  LookupGenerator& generator() { return gen_; }
  int64_t restored_prompt() const { return restored_prompt_; }
  int64_t restored_written() const { return restored_written_; }
  double restore_ms() const { return restore_ms_; }
  int n_saves() const { return n_saves_; }
  double save_ms() const { return save_ms_; }  // all saves together
  const std::string& save_error() const { return save_err_; }

 private:
  static constexpr int64_t kPiece = 128;  // prompt tokens between saves

  Session& s_;
  SessionFile* file_;
  int every_;
  LookupGenerator gen_;
  std::vector<int32_t> prompt_, out_;
  int64_t done_ = 0;     // prompt tokens evaluated
  size_t saved_ = 0;     // written tokens at the last save
  int64_t restored_prompt_ = 0, restored_written_ = 0;
  double restore_ms_ = 0, save_ms_ = 0;
  int n_saves_ = 0;
  std::string save_err_;
};

}  // namespace mie
