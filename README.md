# mie — mobile inference engine

A C++17 engine for running small language models offline on budget and mid-range Android phones. The focus is **sustained speed and no crashes**, not peak benchmark numbers.

- Strategy, research and roadmap: [RESEARCH_AND_EXECUTION_PLAN.md](RESEARCH_AND_EXECUTION_PLAN.md)
- Pitch deck: [pitch-deck/](pitch-deck/)

## Status

Phase 1 (reference engine) is in progress.

| Component | State |
|---|---|
| Tensor types (GGML-compatible ids) | done, tested |
| Arena allocator (fixed memory budget) | done, tested |
| Memory-mapped file (POSIX + Windows) | done, tested |
| GGUF reader (bounds-checked) | done, tested on synthetic and real models |
| Reference kernels: matmul (F32/F16/Q8_0/Q4_0), RMSNorm, RoPE, SiLU/SwiGLU, softmax | done, tested |
| Tokenizer (GPT-2 BPE) | next |
| LLaMA-family forward pass | next |
| Golden-output check against llama.cpp | next |

## Layout

```
engine/include/mie/   public headers
engine/src/           implementation
tests/                unit tests (no external framework; also run on the phone)
tools/                build and phone scripts, mie_inspect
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

Inspect a model:

```bash
build/desktop/mie_inspect models/SmolLM2-135M-Instruct-Q8_0.gguf
```

Test model used during development: [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (Apache-2.0).
