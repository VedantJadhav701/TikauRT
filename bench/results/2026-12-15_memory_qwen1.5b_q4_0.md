# Memory test: llama.cpp, Qwen2.5-1.5B Q4_0 (937 MB file), 4 threads

Device: Moto G54 5G, 12 GB RAM (about 6 GB available), Android 15. Tool: `scripts/bench/memory_test.sh`
(samples /proc/<pid>/status every 0.5 s). Raw data: `*_memory_<setup>.csv` in this folder.

| Setup | Peak RSS | Private (anon) | File-backed | Prompt pp512 | Writing tg128 |
|---|---|---|---|---|---|
| Default: mmap + repack | 1924 MB | **1031 MB** | 899 MB | 33.2 tok/s | 9.7 tok/s |
| Default, 2048-token prompt | 1969 MB | 1075 MB | 899 MB | 31.1 tok/s | 9.5 tok/s |
| mmap, repack off (`--repack 0`) | 1020 MB | **126 MB** | 893 MB | 16.0 tok/s | 8.2 tok/s |
| No mmap (`-lm none`) | 1244 MB | 1238 MB | 5 MB | 35.4 tok/s | 9.5 tok/s |

## Findings

1. **llama.cpp's fast path keeps the model in memory twice.** To use the fast ARM kernels it "repacks" the
   weights into a new layout in private memory at load time, so a 937 MB model costs about 1.03 GB of private
   memory plus 0.9 GB of mapped file pages. Memory-mapping, which should keep the model reclaimable, buys almost nothing.
2. **Turning repack off saves ~900 MB of private memory but halves prompt speed** (33 to 16 tok/s) and costs 16% of writing speed.
   Today a developer must choose: fast, or safe from Android's low-memory killer.
3. Private memory is what Android's low-memory killer counts. A chat app holding about 1 GB of private memory
   is a prime target when the user switches apps.
4. The KV cache is small at this size: 2048 vs 512 tokens of context adds only about 44 MB.

## What it means for our engine

Store the weights on disk **already in the fast layout** (our own model format) and memory-map them.
That gives the fast kernels' speed with about 126 MB of private memory instead of about 1 GB: roughly an 8x cut in kill-relevant memory at no speed cost.
This is a concrete, measurable advantage, and it is the core reason for a custom format.

## Caveats

- Runs were from `adb shell`, whose oom_score_adj is -1000 (never killed). A real app is killable, so
  actual kill behaviour must be tested from an Android app (Phase 2).
- Single runs; speeds vary ±5% between runs.
