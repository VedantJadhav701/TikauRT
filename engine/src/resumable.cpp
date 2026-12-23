#include "mie/resumable.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace mie {

namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// The note saved with the cache: prompt length, then the ids of the prompt tokens evaluated and the tokens written.
void ResumableGenerator::save() {
  if (!file_ || !file_->is_open()) return;
  const double t = now_ms();
  std::vector<int32_t> ids = {static_cast<int32_t>(prompt_.size())};
  ids.insert(ids.end(), prompt_.begin(), prompt_.begin() + done_);
  ids.insert(ids.end(), out_.begin(), out_.end());
  std::string err;
  if (!file_->save(std::string(reinterpret_cast<const char*>(ids.data()), 4 * ids.size()), &err)) save_err_ = err;
  saved_ = out_.size();
  save_ms_ += now_ms() - t;
  ++n_saves_;
}

void ResumableGenerator::watch_memory(const MemoryRule& rule, int64_t n_keep, const std::string& meminfo) {
  watch_ = true;
  rule_ = rule;
  keep_ = n_keep;
  meminfo_ = meminfo;
}

bool ResumableGenerator::check_memory(std::string* err) {
  if (!watch_) return true;
  const double t = now_ms();
  if (t < next_check_) return true;
  next_check_ = t + 1000;
  const MemoryStatus m = read_memory_status(meminfo_.c_str());
  const MemoryLevel before = gov_.level();
  if (!gov_.update(t / 1000, m)) return true;
  const int64_t held = s_.n_past();
  // Save first: if this is the moment we are killed, nothing is lost. Not at every step of the way down.
  // Then what costs nothing: the prompt's working buffers.
  if (gov_.level() > before) {
    save();
    s_.trim_scratch();
  }
  if (gov_.limit() != s_.kv_limit()) {
    if (!s_.set_window(gov_.limit(), keep_, err)) return false;
    // A slide moved the cache: bring the file up to date with it.
    if (s_.n_past() < held) save();
  }
  events_.push_back(std::string("memory ") + memory_level_name(gov_.level()) + ": available " +
                    std::to_string(m.mem_available_kb >> 10) + " MB (tight under " + std::to_string(gov_.tight_kb() >> 10) +
                    ", critical under " + std::to_string(gov_.critical_kb() >> 10) + "), swap free " +
                    std::to_string(std::max<int64_t>(0, m.swap_free_kb) >> 10) + " MB; cache limit " +
                    std::to_string(gov_.limit()) + ", held " + std::to_string(held) + " -> " + std::to_string(s_.n_past()));
  return true;
}

bool ResumableGenerator::start(const std::vector<int32_t>& prompt, std::string* err, bool (*should_stop)(void*), void* arg) {
  if (prompt.empty()) {
    *err = "empty prompt";
    return false;
  }
  prompt_ = prompt;
  out_.clear();
  done_ = restored_prompt_ = restored_written_ = 0;
  saved_ = 0;
  save_ms_ = restore_ms_ = 0;
  n_saves_ = 0;
  save_err_.clear();
  const bool saving = file_ && file_->is_open();
  events_.clear();
  next_check_ = 0;
  if (watch_) {
    const int64_t full = rule_.max_limit > 0 ? rule_.max_limit : s_.n_ctx();
    if (rule_.min_limit < keep_ + 64) rule_.min_limit = keep_ + 64;
    gov_.start(rule_, full);
    if (!s_.set_window(full, keep_, err)) return false;  // also undoes a limit reduced in an earlier generation
  }
  if (saving) {
    const double t = now_ms();
    // A parked session that cannot be read back is a fresh start, not a failure.
    if (file_->parked() && !file_->unpark(&save_err_)) s_.reset();
    const std::string& note = file_->note();
    std::vector<int32_t> ids(note.size() / 4);
    if (!ids.empty()) std::memcpy(ids.data(), note.data(), 4 * ids.size());
    if (s_.n_past() > 0 && file_->in_sync() && ids.size() > 1 && ids[0] == static_cast<int32_t>(prompt.size())) {
      const size_t n = std::min(ids.size() - 1, prompt.size());
      if (std::equal(prompt.begin(), prompt.begin() + static_cast<int64_t>(n), ids.begin() + 1)) {
        done_ = restored_prompt_ = static_cast<int64_t>(n);
        out_.assign(ids.begin() + 1 + done_, ids.end());
        restored_written_ = static_cast<int64_t>(out_.size());
        saved_ = out_.size();
      }
    }
    restore_ms_ = now_ms() - t;
  }
  if (done_ == 0) s_.reset();
  const int64_t n = static_cast<int64_t>(prompt.size());
  for (std::vector<float> l; (saving || watch_) && n - done_ > kPiece;) {
    if (!check_memory(err)) return false;
    if (should_stop && should_stop(arg)) {
      *err = "stopped";
      return false;
    }
    if (!s_.eval(prompt.data() + done_, kPiece, false, &l, err)) return false;
    done_ += kPiece;
    save();
  }
  std::vector<int32_t> text = prompt;
  text.insert(text.end(), out_.begin(), out_.end());
  if (!gen_.begin(text, err, done_ + static_cast<int64_t>(out_.size()))) return false;
  if (done_ < n) {
    done_ = n;
    save();
  }
  return true;
}

bool ResumableGenerator::step(std::string* err) {
  if (!check_memory(err)) return false;
  if (!gen_.step(&out_, err)) return false;
  const int every = gov_.level() == MemoryLevel::Normal ? every_ : std::min(every_, 8);
  if (out_.size() - saved_ >= static_cast<size_t>(every)) save();
  return true;
}

}  // namespace mie
