# mie — mobile inference engine

A C++17 engine for running small language models offline on budget and mid-range Android phones. The focus is **sustained speed and no crashes**, not peak benchmark numbers.

- Strategy, research and roadmap: [RESEARCH_AND_EXECUTION_PLAN.md](RESEARCH_AND_EXECUTION_PLAN.md)
- Pitch deck: [pitch-deck/](pitch-deck/)

## Status

- **Phase 0 (baselines): done.** llama.cpp, MNN and LiteRT-LM measured on a Moto G54 5G. Decision: go, leading with
  reliability. See [docs/PHASE0_REPORT.md](docs/PHASE0_REPORT.md) and [bench/results/](bench/results/).
- **Phase 1 (reference engine): gate met.** SmolLM2-135M produces greedy output identical to Hugging Face on desktop and
  on the phone.

| Component | State |
|---|---|
| Tensor types (GGML-compatible ids), arena allocator, memory-mapped file, GGUF reader | done, tested |
| Dequantization: F32, F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K | done; bit-exact vs gguf-py for every type in the test models |
| Reference kernels: matmul, RMSNorm, RoPE (normal + NeoX), SiLU/SwiGLU, softmax | done, tested |
| Byte-level BPE tokenizer (GPT-2, SmolLM, Qwen2 pre-tokenizers, special tokens) | done; 17/17 tricky strings identical to HF for SmolLM2 and Qwen2.5 |
| Llama / Qwen2 forward pass with GQA and KV cache | done; SmolLM2 logits within 5.3e-5 of HF's own FP32 weights (5.6e-5 via the Q8_0 file), greedy output identical; Qwen2.5-1.5B (Q4_1/Q6_K) answers correctly |
| Fast NEON / dotprod kernels | Phase 2 (reference path decodes at ~4 tok/s on the phone) |

## Checks

```bash
tools/build_desktop.sh                                       # unit tests on desktop (189 checks)
tools/test_on_phone.sh                                       # unit tests on the phone
tools/phone_golden.sh SmolLM2-135M-Instruct-Q8_0.gguf        # phone output must equal desktop output
# in WSL with torch + transformers (see tools/golden/):
python3 tools/golden/golden_check.py --hf-dir <hf model dir> --gguf <model.gguf> --mie build/desktop/mie_run --weights-from-gguf
# strict form: HF loads its own safetensors, our engine loads an F32 GGUF converted from them
python3 tools/golden/golden_check.py --hf-dir <hf model dir> --gguf <model-F32.gguf> --mie build/desktop/mie_run
python3 tools/golden/check_dequant.py <model.gguf> build/desktop/mie_run
```

## Layout

```
engine/include/mie/   public headers
engine/src/           implementation
tests/                unit tests (no external framework; also run on the phone)
tools/                build, phone and benchmark scripts; mie_inspect, mie_run, mie_bandwidth
tools/golden/         reference checks against Hugging Face and gguf-py
docs/                 phase reports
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
build/desktop/mie_inspect models/SmolLM2-135M-Instruct-Q8_0.gguf
build/desktop/mie_run generate models/SmolLM2-135M-Instruct-Q8_0.gguf '<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n' 32
```

Benchmark scripts (run against the connected phone): `tools/sustained_test.sh` (20-min heat test, llama.cpp or MNN),
`tools/memory_test.sh` (private vs file-backed memory of any engine). Both document their limits in the header; note that a
test started over USB adb dies if the cable is plugged or unplugged.

Test model used during development: [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (Apache-2.0).
