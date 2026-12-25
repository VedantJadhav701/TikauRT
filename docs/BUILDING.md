# Building and testing the engine

To use TikauRT in an app you do not need this page: see [FIRST_APP.md](FIRST_APP.md).

## Build

Requirements on Windows: Android SDK with NDK r27 and CMake 3.22 (via Android Studio), and WSL Ubuntu 24.04 with `g++` and `cmake` for desktop builds. Run the scripts from Git Bash.

```bash
scripts/build_desktop.sh      # build in WSL and run unit tests
scripts/build_android.sh      # cross-compile for arm64-v8a (16 KB page aligned)
scripts/phone/test_on_phone.sh      # build, push and run unit tests on the connected phone
scripts/bench/phone_info.sh         # record CPU cores, ISA features, RAM, GPU for the connected phone
```

`tikau_tests` prints in its first line which kernels it tests: `scalar` on x86, `neon-dotprod` on arm64 processors that have it. On arm64 Linux it
builds with GCC 13 (tested in CI on Ubuntu 24.04).

Inspect a model, or run it:

```bash
build/desktop/tikau_inspect models/SmolLM2-135M-Instruct-Q8_0.gguf
build/desktop/tikau_run generate models/SmolLM2-135M-Instruct-Q8_0.gguf '<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n' 32
build/desktop/tikau_pack models/X.gguf models/X.tikau.gguf          # rewrite weights in the fast 4-row layout (lossless, verified)
tikau_bench X.tikau.gguf -p 512 -n 128 -t 2 --cpus 6,7              # on the phone: llama-bench style table; TIKAU_PROFILE=1 for a stage profile
tikau_kbench X.tikau.gguf blk.0.ffn_gate.weight -t 64 --cpu 7         # one kernel on one core, GMAC/s; `tikau_kbench --peak` = sdot peak
tikau_run perplexity X.tikau.gguf wiki.test.raw 512 20                # WikiText-2 perplexity, same method as llama-perplexity
scripts/bench/ppl_compare.sh <base per-token files> -- <test files>       # token-by-token comparison of two perplexity runs
```

Benchmark scripts (run against the connected phone): `scripts/bench/sustained_test.sh` (20-min heat test, llama.cpp or MNN),
`scripts/bench/memory_test.sh` (private vs file-backed memory of any engine). Both document their limits in the header; note that a
test started over USB adb dies if the cable is plugged or unplugged. For unplugged runs, connect over Wi-Fi debugging with
the cable already out (set `ANDROID_SERIAL` to the Wi-Fi device) and collect afterwards.

Test model used during development: [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (Apache-2.0).

## Checks

```bash
scripts/build_desktop.sh                                       # unit tests on desktop
build/desktop/tikau_tests /tmp/t chat session_file             # only some of them (parts can run side by side)
scripts/phone/chat_test.sh Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf     # a chat in the app, killed six times: same answers
scripts/phone/test_on_phone.sh                                       # unit tests on the phone
scripts/phone/phone_golden.sh SmolLM2-135M-Instruct-Q8_0.gguf        # phone output must equal desktop output
scripts/build_app.sh install                                   # Android test app (see android/README.md)
# in WSL with torch + transformers (see scripts/golden/):
python3 scripts/golden/golden_check.py --hf-dir <hf model dir> --gguf <model.gguf> --tikau build/desktop/tikau_run --weights-from-gguf --ref-fp64
# --ref-fp64: Qwen2 logits reach ~23, where HF's own FP32 error (1.6e-4) exceeds the 1e-4 tolerance; FP64 is the exact reference
# strict form: HF loads its own safetensors, our engine loads an F32 GGUF converted from them
python3 scripts/golden/golden_check.py --hf-dir <hf model dir> --gguf <model-F32.gguf> --tikau build/desktop/tikau_run
python3 scripts/golden/check_dequant.py <model.gguf> build/desktop/tikau_run
```

## Layout

```
engine/             the engine: public headers in include/tikau, code in src
android/tikau       the Android library (Kotlin)
android/sample      the smallest app on it, used by the tests
android/app         the test app with the chat screen
examples/first-app  the app of docs/FIRST_APP.md, a project of its own
tests/              unit tests (no outside framework; they also run on the phone) and their data
tools/              command-line programs: tikau_run, tikau_pack, tikau_bench, tikau_kbench, tikau_inspect, ...
scripts/            build scripts, the generator of docs/TikauRT.md
scripts/phone/      tests on a connected phone: kills, downloads, chats, documents
scripts/bench/      measurements on a connected phone: speed, heat, memory, battery, other engines
scripts/golden/     checks against Hugging Face and gguf-py
bench/results/      every measurement: a page, often with its raw data
bench/devices/      what phone_info.sh says about a phone
docs/               documentation; notes/ has older reports and research
```

Only on your computer, not in git: `build/`, `models/` (GGUF files for the tests) and `external/` (llama.cpp and MNN, to compare with).
