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
  for (std::vector<float> l; saving && n - done_ > kPiece;) {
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
  if (!gen_.step(&out_, err)) return false;
  if (out_.size() - saved_ >= static_cast<size_t>(every_)) save();
  return true;
}

}  // namespace mie
