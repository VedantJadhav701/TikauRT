# Phase 0 engine comparison: llama.cpp vs MNN vs LiteRT-LM (Qwen2.5-1.5B-Instruct, CPU)

Device: Moto G54 5G (Dimensity 7020: 2x Cortex-A78 2.2 GHz + 6x A55, dotprod, no i8mm), 12 GB RAM, Android 15.
All runs from `adb shell` via `scripts/bench/memory_test.sh run` (memory sampled every 0.5 s). Prompt test = 512 tokens,
writing test = 128 tokens. Single phone, single session; speeds vary about ±5% run to run.

| Engine (version) | Model format | File size |
|---|---|---|
| llama.cpp (cc08aba, KleidiAI on) | GGUF Q4_0 (4-bit, block 32) / Q8_0 (8-bit) | 937 MB / 1,647 MB |
| MNN (3.6.2) | MNN 4-bit, block 128, asymmetric (HQQ) | 821 MB |
| LiteRT-LM (v0.20.2, built from source) | .litertlm, 8-bit weights, f32 activations, 4096 context | 1,598 MB |

LiteRT-LM publishes Qwen2.5-1.5B only in 8-bit, so the 8-bit comparison is the fair one for it.

## 4-bit: llama.cpp vs MNN (tok/s)

| Threads | llama.cpp prompt | MNN prompt | llama.cpp writing | MNN writing |
|---|---|---|---|---|
| 1 | 19.6 | **24.1** | 8.8 | **9.6** |
| 2 | 38.2 | **46.4** | 10.3 | **10.7** |
| 4 | 33-36 | **45.5** | **9.7-10.2** | 8.5 |

## 8-bit: llama.cpp vs LiteRT-LM (tok/s)

| Threads | llama.cpp prompt | LiteRT-LM prompt | llama.cpp writing | LiteRT-LM writing |
|---|---|---|---|---|
| 1 | **31.2** | 13.0 | **5.8** | 3.7 |
| 2 | **47.9** | 18.7 | **5.9** | 3.8 |
| 4 | **48.3** | 24.9 | **3.9** | 3.5 |

LiteRT-LM time to first token for a 512-token prompt: 39.6 s (1 thread), 27.7 s (2), 20.8 s (4).

## LiteRT-LM on the GPU (PowerVR BXM-8-256)

`--backend=gpu` registered the GPU accelerator and created an OpenCL device, logged "Running single-turn conversation",
then **hung silently**: no CPU time used, no error, no crash, no progress for more than 8 minutes, RSS flat at 100 MB.
It was stopped by hand. On this phone, an app using LiteRT-LM's GPU path would freeze with no error to catch.

## Memory (peak, during the runs above)

| Engine / setup | Private (anon) | File-backed | Total RSS |
|---|---|---|---|
| llama.cpp Q4_0 default (mmap + repack) | 1,031 MB | 899 MB | 1,924 MB |
| llama.cpp Q8_0 default | 1,607 MB | 1,576 MB | 3,179 MB |
| MNN 4-bit, default (no mmap) | 893-1,006 MB | 31 MB | 925-1,038 MB |
| MNN 4-bit, mmap | **101 MB** | 865 MB | 966 MB |
| LiteRT-LM 8-bit (weight cache) | 435 MB | 1,570 MB | 2,005 MB |

## Startup

- LiteRT-LM: 11.8-14.2 s on first run (it writes a 1.55 GB prepared-weight "XNNPack cache" to storage), then 0.86-0.90 s.
- llama.cpp and MNN load time was not separately measured in these runs.

## Findings

1. **On this phone's CPU, MNN is the fastest at 4-bit**: about 20% faster prompt reading than llama.cpp and slightly faster writing at 1-2 threads.
2. **LiteRT-LM is the slowest on CPU**: 2.5x slower prompt reading and about 35% slower writing than llama.cpp at the same 8-bit size.
   It is tuned mainly for GPU/NPU and for chips with i8mm. This phone's A78 cores do not have i8mm.
3. **Every engine is best at 2 threads for writing.** The slow A55 cores add little or hurt. Thread placement is something an engine should decide per device.
4. **Memory: MNN (mmap) and LiteRT-LM already keep the weights file-backed.** llama.cpp is the outlier, keeping a private copy.
   Low private memory is now normal, not a unique advantage for us.
5. **LiteRT-LM's GPU path hangs silently on this PowerVR GPU.** No error is raised, so an app cannot fall back to CPU.
   This is direct evidence for a device-capability database and watchdog-based fallback, which is part of our planned reliability layer.
6. **No engine reported or reacted to throttling.** None of the three exposes sustained-load behaviour. That is still the open gap (see the heavy 20-min test).

## Caveats

- adb shell process (oom_score_adj -1000): real app kill behaviour needs an Android app.
- Different quantization schemes mean output quality is not identical across engines.
- The LiteRT-LM v0.11 prebuilt binary could not tokenize this model correctly; its numbers were discarded.
