// JNI bridge between the test app (dev.mie.testapp.Engine) and the mie engine.
// One Handle per loaded model. The Java side calls a handle from one thread at a time; stop() is the only call that
// may come from another thread.
#include <jni.h>

#include <android/log.h>
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mie/gguf.h"
#include "mie/model.h"
#include "mie/resumable.h"
#include "mie/session_file.h"
#include "mie/tokenizer.h"

namespace {

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "mie", __VA_ARGS__)

struct Handle {
  mie::GGUFFile gguf;
  mie::Model model;
  mie::Tokenizer tok;
  mie::Session session;
  mie::SessionFile file;  // after session: closed first
  mie::SessionOptions opt;
  std::string path;
  std::atomic<bool> stop{false};
  std::string memory_events;  // of the last generate
};

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void throw_java(JNIEnv* env, const std::string& msg) {
  jclass cls = env->FindClass("java/lang/RuntimeException");
  env->ThrowNew(cls, msg.c_str());
}

std::string to_std(JNIEnv* env, jstring s) {
  // GetStringUTFChars returns *modified* UTF-8 (surrogate pairs as two 3-byte sequences): convert through a
  // byte array from String.getBytes("UTF-8") instead, so emoji and other non-BMP text reach the tokenizer intact.
  jclass cls = env->GetObjectClass(s);
  jmethodID get_bytes = env->GetMethodID(cls, "getBytes", "(Ljava/lang/String;)[B");
  jstring enc = env->NewStringUTF("UTF-8");
  auto bytes = static_cast<jbyteArray>(env->CallObjectMethod(s, get_bytes, enc));
  const jsize n = env->GetArrayLength(bytes);
  std::string out(static_cast<size_t>(n), '\0');
  env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte*>(&out[0]));
  env->DeleteLocalRef(bytes);
  env->DeleteLocalRef(enc);
  env->DeleteLocalRef(cls);
  return out;
}

Handle* H(jlong h) { return reinterpret_cast<Handle*>(h); }

// Length of the longest prefix of s that ends on a UTF-8 character boundary (a token can end mid-character).
size_t complete_utf8(const std::string& s) {
  size_t i = s.size();
  size_t back = 0;
  while (i > 0 && back < 4) {
    const auto c = static_cast<unsigned char>(s[i - 1]);
    if ((c & 0xC0) != 0x80) {  // lead byte (or ASCII) at i - 1
      size_t need = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
      return (back + 1 >= need) ? s.size() : i - 1;
    }
    --i;
    ++back;
  }
  return s.size();  // no lead byte in the last 4: invalid anyway, pass it through
}

bool has_token(const mie::Tokenizer& tok, const std::string& text) {
  std::vector<int32_t> ids = tok.encode(text, true);
  if (!ids.empty() && tok.add_bos() && ids[0] == tok.bos_id()) ids.erase(ids.begin());
  return ids.size() == 1 && tok.token_text(ids[0]) == text;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_dev_mie_testapp_Engine_load(JNIEnv* env, jclass, jstring jpath, jint threads,
                                                       jintArray jcpus, jint n_ctx, jboolean adapt,
                                                       jboolean kv_f16) {
  auto h = std::make_unique<Handle>();
  h->path = to_std(env, jpath);
  std::string err;
  if (!h->gguf.load(h->path, &err) || !h->model.load(h->gguf, &err) || !h->tok.load(h->gguf, &err)) {
    throw_java(env, "load " + h->path + ": " + err);
    return 0;
  }
  h->opt.n_threads = threads > 0 ? threads : 1;
  h->opt.adapt_cpus = adapt;
  h->opt.kv_f16 = kv_f16;
  if (jcpus && !adapt) {
    const jsize n = env->GetArrayLength(jcpus);
    std::vector<jint> c(static_cast<size_t>(n));
    env->GetIntArrayRegion(jcpus, 0, n, c.data());
    h->opt.cpus.assign(c.begin(), c.end());
    h->opt.pin_caller = !c.empty();
  }
  if (!h->session.init(h->model, n_ctx, &err, h->opt)) {
    throw_java(env, "session: " + err);
    return 0;
  }
  LOGI("loaded %s: %d threads, %s", h->path.c_str(), h->opt.n_threads, h->session.isa_name());
  return reinterpret_cast<jlong>(h.release());
}

JNIEXPORT void JNICALL Java_dev_mie_testapp_Engine_free(JNIEnv*, jclass, jlong h) { delete H(h); }

JNIEXPORT void JNICALL Java_dev_mie_testapp_Engine_stop(JNIEnv*, jclass, jlong h) { H(h)->stop = true; }

JNIEXPORT jstring JNICALL Java_dev_mie_testapp_Engine_info(JNIEnv* env, jclass, jlong jh) {
  Handle* h = H(jh);
  const mie::ModelConfig& c = h->model.config();
  std::string s = h->gguf.get_string("general.name", h->gguf.get_string("general.architecture", "?"));
  s += " | " + std::to_string(c.n_layer) + " layers, d=" + std::to_string(c.n_embd) + ", vocab " +
       std::to_string(c.n_vocab) + " | " + h->session.isa_name() + ", " + std::to_string(h->opt.n_threads) +
       " thread(s)";
  if (!h->opt.cpus.empty()) {
    s += " on cpu";
    for (size_t i = 0; i < h->opt.cpus.size(); ++i) s += (i ? "," : "") + std::to_string(h->opt.cpus[i]);
  }
  if (h->opt.adapt_cpus) s += ", following the fast cores";
  s += h->opt.kv_f16 ? ", KV FP16" : ", KV FP32";
  s += " | ctx " + std::to_string(h->session.n_ctx());
  return env->NewStringUTF(s.c_str());
}

// What the memory governor did during the last generate, one line per change ("" if nothing).
JNIEXPORT jstring JNICALL Java_dev_mie_testapp_Engine_memoryEvents(JNIEnv* env, jclass, jlong jh) {
  return env->NewStringUTF(H(jh)->memory_events.c_str());
}

// The CPU governor's current plan and how many plans it has made ("" without adapt_cpus).
JNIEXPORT jstring JNICALL Java_dev_mie_testapp_Engine_cpuPlan(JNIEnv* env, jclass, jlong jh) {
  Handle* h = H(jh);
  const std::string p = h->session.cpu_plan();
  return env->NewStringUTF(p.empty() ? "" : (p + " | plans " + std::to_string(h->session.cpu_replans())).c_str());
}

// The real clock of the cluster the engine runs on: {top kHz, hardware max kHz, mean kHz}; zeros if not known yet.
JNIEXPORT jlongArray JNICALL Java_dev_mie_testapp_Engine_clock(JNIEnv* env, jclass, jlong jh) {
  const mie::ClockStatus c = H(jh)->session.clock_status();
  const jlong v[3] = {c.valid ? c.top_khz : 0, c.valid ? c.max_khz : 0, c.valid ? c.avg_khz : 0};
  jlongArray a = env->NewLongArray(3);
  env->SetLongArrayRegion(a, 0, 3, v);
  return a;
}

// The process's memory as the kernel accounts it, plus the engine's own buffers:
// {RssAnon kB, RssFile kB, VmSwap kB, major faults, major faults per s x1000, engine buffer bytes}.
JNIEXPORT jlongArray JNICALL Java_dev_mie_testapp_Engine_memory(JNIEnv* env, jclass, jlong jh) {
  Handle* h = H(jh);
  // Read now: the session's own sample dates from the last eval, so it would miss what parking has freed since.
  const mie::MemoryStatus m = mie::read_memory_status();
  const jlong v[6] = {m.rss_anon_kb, m.rss_file_kb, m.swap_kb, m.majflt,
                      static_cast<jlong>(h->session.memory_status().majflt_per_s * 1000.0), h->session.own_bytes()};
  jlongArray a = env->NewLongArray(6);
  env->SetLongArrayRegion(a, 0, 6, v);
  return a;
}

JNIEXPORT jint JNICALL Java_dev_mie_testapp_Engine_cpuReplans(JNIEnv*, jclass, jlong jh) {
  return H(jh)->session.cpu_replans();
}

// The user's message wrapped in the model's chat format (picked by which turn markers its vocabulary has).
JNIEXPORT jstring JNICALL Java_dev_mie_testapp_Engine_chatPrompt(JNIEnv* env, jclass, jlong jh, jstring juser) {
  const mie::Tokenizer& tok = H(jh)->tok;
  const std::string user = to_std(env, juser);
  std::string p;
  if (has_token(tok, "<|start_header_id|>"))
    p = "<|start_header_id|>user<|end_header_id|>\n\n" + user +
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
  else if (has_token(tok, "<start_of_turn>"))
    p = "<start_of_turn>user\n" + user + "<end_of_turn>\n<start_of_turn>model\n";
  else if (has_token(tok, "<|im_start|>"))
    p = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
  else
    p = user;
  jbyteArray b = env->NewByteArray(static_cast<jsize>(p.size()));
  env->SetByteArrayRegion(b, 0, static_cast<jsize>(p.size()), reinterpret_cast<const jbyte*>(p.data()));
  jclass str = env->FindClass("java/lang/String");
  jmethodID ctor = env->GetMethodID(str, "<init>", "([BLjava/lang/String;)V");
  return static_cast<jstring>(env->NewObject(str, ctor, b, env->NewStringUTF("UTF-8")));
}

// Keep the session in this file (see session_file.h). Returns what was found there, for the log.
JNIEXPORT jstring JNICALL Java_dev_mie_testapp_Engine_openState(JNIEnv* env, jclass, jlong jh, jstring jpath) {
  Handle* h = H(jh);
  std::string err;
  const double t0 = now_s();
  if (!h->file.open(to_std(env, jpath), h->session, &err)) {
    throw_java(env, "state: " + err);
    return nullptr;
  }
  std::string s = std::to_string(h->file.restored()) + " positions (" + std::to_string(h->file.file_bytes() >> 20) +
                  " MB) in " + std::to_string(static_cast<int>(1e3 * (now_s() - t0) + 0.5)) + " ms";
  if (!h->file.why().empty()) s += "; " + h->file.why();
  return env->NewStringUTF(s.c_str());
}

// For the time in the background: save the session, then free the cache, the working buffers and the weights' pages (they
// come back by themselves at the next use). Android kills the largest background app first. Returns whether a session was
// saved to go on with.
JNIEXPORT jboolean JNICALL Java_dev_mie_testapp_Engine_park(JNIEnv*, jclass, jlong jh) {
  Handle* h = H(jh);
  // Only a session the file describes; anything else (a benchmark's random tokens) is not worth keeping.
  bool saved = false;
  if (h->file.is_open() && !h->file.parked()) {
    std::string err;
    if (h->file.in_sync() && h->session.n_past() > 0) {
      saved = h->file.park(h->file.note(), &err);
      if (!saved) LOGI("park: %s", err.c_str());
    } else {
      h->session.reset();
    }
  }
  h->session.trim_scratch();
  h->gguf.release_pages();
  return saved;
}

// Greedy generation, saved to the state file as it goes. resume: if the state file holds an interrupted run of this
// prompt, go on from its last save (its text is sent to the sink first); otherwise start from a fresh context. sink.onText(byte[]) receives UTF-8 text as it is produced (always whole
// characters) and returns false to stop. Returns {prompt tokens evaluated, prefill s, tokens written, decode s, prompt
// tokens restored, written tokens restored, restore ms, saves, save ms (all)}.
JNIEXPORT jdoubleArray JNICALL Java_dev_mie_testapp_Engine_generate(JNIEnv* env, jclass, jlong jh, jstring jprompt,
                                                                  jint n_new, jboolean resume, jlong threshold_kb,
                                                                  jobject sink) {
  Handle* h = H(jh);
  h->stop = false;
  std::string err;
  const std::vector<int32_t> prompt = h->tok.encode(to_std(env, jprompt), true);
  if (prompt.empty() || static_cast<int64_t>(prompt.size()) >= h->session.n_ctx()) {
    throw_java(env, "prompt has " + std::to_string(prompt.size()) + " tokens; context is " +
                        std::to_string(h->session.n_ctx()));
    return nullptr;
  }
  const int64_t max_new = std::min<int64_t>(n_new, h->session.n_ctx() - static_cast<int64_t>(prompt.size()));
  jmethodID on_text = env->GetMethodID(env->GetObjectClass(sink), "onText", "([B)Z");

  if (!resume) {
    if (h->file.parked() && !h->file.unpark(&err)) LOGI("unpark: %s", err.c_str());
    h->session.reset();
  }
  mie::ResumableGenerator run(h->session, &h->file);
  mie::MemoryRule rule;
  rule.threshold_kb = threshold_kb;
  run.watch_memory(rule, std::min<int64_t>(256, static_cast<int64_t>(prompt.size())));
  h->memory_events.clear();
  const double t0 = now_s();
  auto stopped = [](void* a) { return static_cast<Handle*>(a)->stop.load(); };
  if (!run.start(prompt, &err, stopped, h) && !h->stop) {
    throw_java(env, "eval: " + err);
    return nullptr;
  }
  const double t1 = now_s();
  std::string pending;
  int64_t n_gen = 0;
  double t_dec = 0.0;
  for (; n_gen < max_new && !h->stop; ++n_gen) {
    if (n_gen >= static_cast<int64_t>(run.written().size())) {
      const double td = now_s();
      if (!run.step(&err)) {
        throw_java(env, "eval: " + err);
        return nullptr;
      }
      t_dec += now_s() - td;
    }
    const int32_t next = run.written()[static_cast<size_t>(n_gen)];
    if (h->tok.is_eog(next)) break;
    pending += h->tok.decode_token(next);
    const size_t n = complete_utf8(pending);
    if (n > 0) {
      jbyteArray b = env->NewByteArray(static_cast<jsize>(n));
      env->SetByteArrayRegion(b, 0, static_cast<jsize>(n), reinterpret_cast<const jbyte*>(pending.data()));
      const bool go_on = env->CallBooleanMethod(sink, on_text, b);
      env->DeleteLocalRef(b);
      pending.erase(0, n);
      if (env->ExceptionCheck() || !go_on) {
        ++n_gen;
        break;
      }
    }
  }
  run.save();  // the tokens since the last regular save, so that park() finds the whole session on file
  for (const std::string& e : run.memory_events()) h->memory_events += (h->memory_events.empty() ? "" : "\n") + e;
  if (!run.save_error().empty()) LOGI("save: %s", run.save_error().c_str());
  const double r[9] = {static_cast<double>(static_cast<int64_t>(prompt.size()) - run.restored_prompt()), t1 - t0,
                       static_cast<double>(n_gen), t_dec, static_cast<double>(run.restored_prompt()),
                       static_cast<double>(run.restored_written()), run.restore_ms(), static_cast<double>(run.n_saves()),
                       run.save_ms()};
  jdoubleArray out = env->NewDoubleArray(9);
  env->SetDoubleArrayRegion(out, 0, 9, r);
  return out;
}

// For HogService (low-memory test): never freed.
JNIEXPORT jboolean JNICALL Java_dev_mie_testapp_Engine_takeMemory(JNIEnv*, jclass, jint mb) {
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

// Throughput as mie_bench measures it: n_prompt random tokens in one batch, then n_gen tokens one at a time.
// Returns {prompt tok/s, generation tok/s} (0 for a phase with no tokens).
JNIEXPORT jdoubleArray JNICALL Java_dev_mie_testapp_Engine_bench(JNIEnv* env, jclass, jlong jh, jint n_prompt,
                                                               jint n_gen) {
  Handle* h = H(jh);
  const int64_t n_vocab = h->model.config().n_vocab;
  if (n_prompt >= h->session.n_ctx() || n_gen >= h->session.n_ctx()) {
    throw_java(env, "bench sizes exceed the context");
    return nullptr;
  }
  static uint32_t seed = 1234;
  auto rnd_tok = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<int32_t>((seed >> 8) % static_cast<uint32_t>(n_vocab));
  };
  std::string err;
  std::vector<float> logits;
  double r[2] = {0.0, 0.0};
  if (n_prompt > 0) {
    std::vector<int32_t> toks(static_cast<size_t>(n_prompt));
    for (auto& t : toks) t = rnd_tok();
    h->session.reset();
    const double t0 = now_s();
    if (!h->session.eval(toks.data(), n_prompt, false, &logits, &err)) {
      throw_java(env, "eval: " + err);
      return nullptr;
    }
    r[0] = n_prompt / (now_s() - t0);
  }
  if (n_gen > 0) {
    h->session.reset();
    int32_t tok = rnd_tok();
    const double t0 = now_s();
    for (int i = 0; i < n_gen; ++i) {
      if (!h->session.eval(&tok, 1, false, &logits, &err)) {
        throw_java(env, "eval: " + err);
        return nullptr;
      }
      tok = mie::argmax(logits.data(), n_vocab);
    }
    r[1] = n_gen / (now_s() - t0);
  }
  jdoubleArray out = env->NewDoubleArray(2);
  env->SetDoubleArrayRegion(out, 0, 2, r);
  return out;
}

}  // extern "C"
