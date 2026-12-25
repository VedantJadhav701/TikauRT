# TikauRT — the phone inference engine

TikauRT (from Hindi *tikau*, "durable") is a C++17 engine for running small language models offline on budget and mid-range Android phones. The focus is **steady speed and never losing a chat**, not peak benchmark numbers.

Made from scratch by **[Vedant Jadhav](https://vedantjadhav-ai.vercel.app)**. The engine uses no outside libraries; the small pieces that follow the work of others
are named in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Until 2026-12-25 the code was called `mie`. Older results use that name (`mie_run`, `.mie.gguf`); model files from then still work.

- Overview with what we can claim, charts and architecture: [docs/TikauRT.md](docs/TikauRT.md), or docs/TikauRT.html in a browser
- Strategy, research and roadmap: [RESEARCH_AND_EXECUTION_PLAN.md](RESEARCH_AND_EXECUTION_PLAN.md)
- Pitch deck: [pitch-deck/](pitch-deck/)

## Status

- **Phase 0 (baselines): done.** llama.cpp, MNN and LiteRT-LM measured on a Moto G54 5G. Decision: go, leading with
  reliability. See [docs/PHASE0_REPORT.md](docs/PHASE0_REPORT.md) and [bench/results/](bench/results/).
- **Phase 1 (reference engine): gate met.** SmolLM2-135M and Qwen2.5-0.5B produce greedy output identical to Hugging Face on desktop and
  on the phone.
- **Phase 2 (fast kernels): speed and memory gate met** (decode >= 90% of llama.cpp, >= 70% of bandwidth, less private
  memory than llama.cpp). Quality checked: WikiText-2 perplexity of the fast path is within 0.16% (Q4_0) / 0.76% (Q4_K_M)
  of our exact path, and better than llama.cpp's (+1.3% / +1.7%). Q4_K_M prompt speed on 1.5B raised from 68% to
  85-88% of llama.cpp. Llama-3.2-1B and Gemma-3-1B added: identical to HF, phone = desktop; vs llama.cpp
  decode 96-101% / 103-108%, prompt 86-89% / 165-180% ([results](bench/results/2026-12-15_llama3.2_gemma3_1b.md)). Since
  2026-12-25 prompts are read faster: 102% / 240-247%, and 104-113% on Qwen 1.5B
  ([results](bench/results/2026-12-25_prompt_speed.md)), and four small cores now help: another 26-46%
  ([results](bench/results/2026-12-25_prompt_cores.md)), for 16% less battery with the screen on
  ([results](bench/results/2026-12-25_prompt_energy.md)).
  Android test app ([android/](android/README.md)): runs the sustained test unplugged and records how Android ended
  each run (low-memory kill, crash, ...); output identical to `tikau_run`. Q6_K prompt kernel +31-40% (now at Q4_K's rate).
  On battery with the app on screen, 20 min: writing steady at 12.8 tok/s, prompt speed -7% after the phone cut the clock
  ([results](bench/results/2026-12-23_app_battery_llama1b.md)).
  Low-memory kill experiment done: Android kills the app in the background, the interrupted answer goes on after reopening
  ([results](bench/results/2026-12-23_memory_rule.md)).
- **Phase 3 (reliability layer): goal met, "no chat is ever lost", on one phone.** CPU governor: when Android moves the app off a big core (sent to the
  background), the engine notices before the next step, re-plans threads onto the fastest cores still allowed and
  returns to both big cores when the app comes back. Background speed 2.1x writing / 1.9x prompt, at the one-core
  ceiling; output unchanged. A core that stays allowed but is busy with another app: prompt work is now dealt out in
  chunks (a slow core takes fewer; +8% normally, +35% with a busy core), and a decode tuner drops a core that keeps
  holding the others back, if that is measurably faster (busy A78: 11-12 -> 14-16 tok/s; no false trigger with no
  load) ([results](bench/results/2026-12-16_cpu_governor.md)).
  Thermal: on this phone Android's thermal API is blind to the throttling (thresholds 80-85 C; the SoC cuts the big
  cores to 1.85 / 1.65 GHz at ~48 C skin), so instead of the planned headroom-driven rate cap the engine reports the
  real clock from the kernel's per-frequency counters (validated against sampling); prompt loses 10% when cut, decode
  nothing ([results](bench/results/2026-12-16_thermal_signals.md)).
  Memory: the engine reports the process's anonymous / file-backed memory, major page faults and system memory (the
  app logs them, and every `onTrimMemory`); the KV cache now takes memory only for positions actually used and gives
  it back on reset: Llama-3.2-1B after a short chat 206 -> 78 MB anonymous memory, output unchanged
  ([results](bench/results/2026-12-16_memory_signals.md)).
  Overnight tests, 2026-12-23/24: in 50 stress runs the app was killed 60 times and every answer still finished with the right
  text; three 30-minute chats without a crash or slowdown ([results](bench/results/2026-12-24_app_stress.md)). The same 50 runs
  with the faster prompt code the next night: again 60 kills, all texts right ([results](bench/results/2026-12-25_app_stress.md)). On screen,
  the app lives when a background app takes too much memory (7 of 7 runs; Android kills that app)
  ([results](bench/results/2026-12-24_front_kill.md)). Android's battery saver changes neither the speed nor the text
  ([results](bench/results/2026-12-25_battery_saver.md)). Against llama.cpp over 20 minutes: writing level,
  prompt 3-4% slower, 32 against 913 MB private memory; the old target of 1.3x its sustained speed is not met
  ([results](bench/results/2026-12-24_compare_sustained.md)).

| Component | State |
|---|---|
| Tensor types (GGML-compatible ids), arena allocator, memory-mapped file, GGUF reader | done, tested |
| Dequantization: F32, F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K | done; bit-exact vs gguf-py on real models for F32, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q6_K; hand-built unit tests for the rest |
| Reference kernels: matmul, RMSNorm, RoPE (normal + NeoX, frequency factors), SiLU/SwiGLU, GELU-tanh/GeGLU, softmax | done, tested |
| Tokenizers: byte-level BPE (GPT-2, SmolLM, Qwen2, Llama 3 pre-tokenizers) and SentencePiece-style BPE with byte fallback (Gemma 3); special and user-defined tokens | done; 20/20 tricky strings identical to HF for SmolLM2, Qwen2.5, Llama 3.2 and Gemma 3 |
| Llama 3.2 and Gemma 3 (Q/K norms, post-norms, GeGLU, scaled embeddings, sliding-window attention with its own RoPE base) | done; vs HF on the GGUF's own weights (first 2 / 6 blocks, as the FP32 HF copy of the full model does not fit in this machine's memory; Gemma's window cut to 8 so the prompts cross it): max logits error 1.3e-5 / 1.9e-5, greedy output identical; full model: phone output identical to desktop on reference and fast paths |
| Llama / Qwen2 forward pass with GQA and KV cache | done; vs an FP64 HF reference: SmolLM2 max logits error 3.4e-5, Qwen2.5-0.5B (Q4_K_M) 4.5e-5; also 5.3e-5 vs HF on SmolLM2's original FP32 weights; greedy output identical; phone output identical to desktop (SmolLM2, Qwen2.5-0.5B, Qwen2.5-1.5B) |
| Fast path: int8 activations, NEON dotprod kernels for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K, thread pool, CPU governor (`--adapt`) | done. Bit-identical to the portable kernels; phone output = desktop output |
| KV cache in FP16 (`--kv-f16`, `SessionOptions::kv_f16`): half the cache memory | done. WikiText-2 perplexity within noise of FP32 (Llama-3.2-1B at 2048: -0.18%); same speed with an empty cache, +6-10% at 1536 positions; phone output = desktop output. See [results](bench/results/2026-12-16_kv_fp16.md) |
| Bounded KV cache (`--window N --keep K`, `Session::set_window`): when full, keep the system prompt and the newest half; the limit can shrink at run time | done. A 1024 -> 512 slide takes 18 ms on the G54 and returns 16 MB at once; costs 1-2% perplexity against reading again, and no more after 20 slides. See [results](bench/results/2026-12-23_kv_window.md), [long chats](bench/results/2026-12-25_long_chats.md) |
| Sliding-window layers (Gemma 3) free the cache they can no longer see (`SessionOptions::old_local`) | done. 104 -> 77 MB anonymous memory at 1800 positions on the G54, same text; going back more than 32 positions means reading the text again. See [results](bench/results/2026-12-23_gemma_old_pages.md) |
| Memory rule (`--mem-rule`, `tikau/memory_governor.h`; `GGUFFile::release_pages`): nearly no memory in the background, steps while in use | built. In the background 859 -> 15 MB resident (Llama-3.2-1B, command-line tool; the app 1050 -> 208 MB), first token back ~30 ms slower. In a real low-memory test Android killed the parked app too, only slightly later; the levels for an app in use never acted under real pressure on this 12 GB phone: Android kills something first ([results](bench/results/2026-12-24_front_kill.md)). See [results](bench/results/2026-12-23_memory_rule.md) |
| Surviving a kill (`--state FILE`, `tikau/session_file.h`, `tikau/resumable.h`): the session is saved as it grows, crash-safe, and an interrupted answer goes on from the last save | done for SIGKILL from the shell: identical text on the G54; a 1168-token chat is back in ~45 ms instead of 29.5 s. Also after a real low-memory kill of the app (one run). See [results](bench/results/2026-12-23_session_file.md) |
| Chat memory (`tikau_run chat`, `tikau/chat.h`): the model sees the chat so far and reads only the new question; the oldest turns are cut out when the context is full | done. Same answers as reading the whole chat again (Qwen2.5-0.5B, Gemma-3-1B, Llama-3.2-1B); on the G54 a fourth question is read in 0.4-0.6 s instead of 2.7-3.3 s. In the app, 6 kills in the middle of a chat change no answer (Llama, Gemma; `tools/chat_test.sh`). See [results](bench/results/2026-12-24_chat_memory.md) |
| Sampling (`--temp`, `tikau/sampler.h`): temperature, top-k, top-p, repeat penalty | done. The random number depends only on the seed and the position, so an answer interrupted by a kill goes on with the same words and prompt lookup changes nothing; both are unit-tested. Greedy by default; the app uses 0.6 / top-p 0.9 for questions typed on screen |
| Android library (`android/tikau`, Kotlin `Flow`, 0.5 MB): chats that are still there after a kill, stopping, several chats, memory given back in the background | built; tested on the G54 through a sample app (`tools/library_test.sh`). See [how to use it](docs/LIBRARY.md) |
| Answers in a JSON form (`--json schema.json`, `tikau/json_schema.h`; `jsonSchema` in the library): only tokens that still fit the schema can be written | done. Every complete answer parses; survives kills and works with prompt lookup and sampling (unit-tested). On the G54 11.8 against 12.2 tok/s without (Llama-3.2-1B, not the same texts). See [results](bench/results/2026-12-24_json_download_documents.md) |
| Model download (`ModelDownload` in the library): resumes, checks SHA-256, converts to the packed layout on the phone | done; tested on the G54 against a misbehaving server on the PC, with force-stops in every step, and with a 398 MB model over the internet with the app killed on the way (`tools/download_test.sh`, [results](bench/results/2026-12-25_download_internet.md)) |
| Questions about a document (`Document` in the library): BM25 over passages, no second model; `Turn.unsure` when the text may have no answer | done; made-up answers without a hint 47 -> 19 of 72, for 3 of 85 right answers ([results](bench/results/2026-12-25_document_answers.md)) |
| Prompt lookup (`--lookup`, `tikau/lookup.h`): guess repeated phrases, check several tokens per pass | done. Same output; +30-62% writing speed on three copy-heavy tasks, no change on free text. See [results](bench/results/2026-12-23_lookup.md) |
| Packed weight formats (Q4_0x4, Q4_1x4, Q5_0x4, Q5_1x4, Q8_0x4, Q4_Kx4, Q5_Kx4, Q6_Kx4) written once by `tikau_pack`, memory-mapped at run time | done. G54, 2 A78 threads vs llama.cpp: Qwen2.5-1.5B Q4_0 decode 10.2 tok/s (llama.cpp 10.3), pp512 25.9 (29.1), private memory **95 MB vs 1031 MB**; Qwen2.5-0.5B Q4_K_M decode **24.6 (21.5)**, pp512 **76.7 (44.2)**; Qwen2.5-1.5B Q4_K_M pp512 30.9 (35.2), decode at parity. See [phase 2 results](bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md), [quality](bench/results/2026-12-15_quality_perplexity.md) |

## Checks

```bash
tools/build_desktop.sh                                       # unit tests on desktop
build/desktop/tikau_tests /tmp/t chat session_file             # only some of them (parts can run side by side)
tools/chat_test.sh Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf     # a chat in the app, killed six times: same answers
tools/test_on_phone.sh                                       # unit tests on the phone
tools/phone_golden.sh SmolLM2-135M-Instruct-Q8_0.gguf        # phone output must equal desktop output
tools/build_app.sh install                                   # Android test app (see android/README.md)
# in WSL with torch + transformers (see tools/golden/):
python3 tools/golden/golden_check.py --hf-dir <hf model dir> --gguf <model.gguf> --tikau build/desktop/tikau_run --weights-from-gguf --ref-fp64
# --ref-fp64: Qwen2 logits reach ~23, where HF's own FP32 error (1.6e-4) exceeds the 1e-4 tolerance; FP64 is the exact reference
# strict form: HF loads its own safetensors, our engine loads an F32 GGUF converted from them
python3 tools/golden/golden_check.py --hf-dir <hf model dir> --gguf <model-F32.gguf> --tikau build/desktop/tikau_run
python3 tools/golden/check_dequant.py <model.gguf> build/desktop/tikau_run
```

## Layout

```
engine/include/tikau/   public headers
engine/src/           implementation
tests/                unit tests (no external framework; also run on the phone)
tools/                build, phone and benchmark scripts; tikau_inspect, tikau_run, tikau_bandwidth
tools/golden/         reference checks against Hugging Face and gguf-py
docs/                 phase reports; TikauRT.md/.html is the overview, made by tools/make_overview.py
bench/results/        every benchmark run, raw data + write-up
bench/devices/        device reports from tools/phone_info.sh
models/               downloaded models (not in git)
```

## Build

Requirements on Windows: Android SDK with NDK r27 and CMake 3.22 (via Android Studio), and WSL Ubuntu 24.04 with `g++` and `cmake` for desktop builds. Run the scripts from Git Bash.

```bash
tools/build_desktop.sh      # build in WSL and run unit tests
tools/build_android.sh      # cross-compile for arm64-v8a (16 KB page aligned)
tools/test_on_phone.sh      # build, push and run unit tests on the connected phone
tools/phone_info.sh         # record CPU cores, ISA features, RAM, GPU for the connected phone
```

Inspect a model, or run it:

```bash
build/desktop/tikau_inspect models/SmolLM2-135M-Instruct-Q8_0.gguf
build/desktop/tikau_run generate models/SmolLM2-135M-Instruct-Q8_0.gguf '<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n' 32
build/desktop/tikau_pack models/X.gguf models/X.tikau.gguf          # rewrite weights in the fast 4-row layout (lossless, verified)
tikau_bench X.tikau.gguf -p 512 -n 128 -t 2 --cpus 6,7              # on the phone: llama-bench style table; TIKAU_PROFILE=1 for a stage profile
tikau_kbench X.tikau.gguf blk.0.ffn_gate.weight -t 64 --cpu 7         # one kernel on one core, GMAC/s; `tikau_kbench --peak` = sdot peak
tikau_run perplexity X.tikau.gguf wiki.test.raw 512 20                # WikiText-2 perplexity, same method as llama-perplexity
tools/ppl_compare.sh <base per-token files> -- <test files>       # token-by-token comparison of two perplexity runs
```

Benchmark scripts (run against the connected phone): `tools/sustained_test.sh` (20-min heat test, llama.cpp or MNN),
`tools/memory_test.sh` (private vs file-backed memory of any engine). Both document their limits in the header; note that a
test started over USB adb dies if the cable is plugged or unplugged. For unplugged runs, connect over Wi-Fi debugging with
the cable already out (set `ANDROID_SERIAL` to the Wi-Fi device) and collect afterwards.

Test model used during development: [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (Apache-2.0).

## Licence

TikauRT is under the [Apache License 2.0](LICENSE). What comes from others is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Models are not
part of this repository and have licences of their own.
