# Memory: what an app can see, and a KV cache that costs only what is used (2026-12-16)

Phase 3, memory governor, step 1: signals first (so the low-memory kill experiment records them), then the
cheapest real reduction.

## Signals an app can read (Moto G54, Android 15, checked with `run-as` in the app's domain)

| Signal | App | Use |
|---|---|---|
| `/proc/self/status`: RssAnon, RssFile, VmSwap | yes | anonymous memory is what the low-memory killer and the app memory limiter count; RssFile is mostly the model's weights (a read-only file mapping the kernel can drop and re-read) |
| `/proc/self/stat`: majflt | yes | major faults = pages re-read from flash; a rising rate during decode means the weights are being evicted (slowdown before any kill) |
| `/proc/meminfo`: MemAvailable, swap | yes | system view (this phone: 11.9 GB RAM, 8.9 GB zram swap) |
| `ActivityManager.MemoryInfo` (availMem, threshold, lowMemory) | yes | Android's view (threshold here: 144 MB) |
| `onTrimMemory` | yes | from Android 14 only UI_HIDDEN and BACKGROUND reach apps (seen: both, a few seconds after leaving the app) |
| `/proc/pressure/memory` (PSI) | **no** | |

Engine: `MemoryMonitor` (`memory_monitor.h`), `Session::memory_status()` (refreshed every ~2 s during evals),
`Session::own_bytes()` (the engine's own buffers). `mie_bench` prints them; the test app logs them after each load
and generation, on every `onTrimMemory`, and per round in the sustained CSV (`rss_anon_mb, rss_file_mb, swap_mb,
majflt_per_s, engine_buffers_mb, sys_avail_mb, sys_low_memory`).

## The KV cache was the biggest part of our anonymous memory

Llama-3.2-1B in the app, context 2048: after one short chat answer (18 + 26 tokens) the process had **206 MB
anonymous memory, 130.6 MB of it the engine's buffers**, almost all KV cache (16 layers x 2048 positions x 512
values x 4 bytes, for K and for V = 128 MB). It was zero-filled for all 2048 positions at load, so all of it counted
from the start, whatever the conversation's length.

Change: the cache now comes from an anonymous mapping (`ZeroBuffer`): the kernel backs a page only when a position
is first written, and `Session::reset()` hands the pages back (`MADV_DONTNEED`). Same layout, same arithmetic.

| Llama-3.2-1B, app, after the same chat answer | Before | After |
|---|---|---|
| RssAnon (whole process) | 206 MB | **78 MB** |
| Engine buffers | 130.6 MB | **5.3 MB** |
| RssFile (weights resident) | 850 MB | 851 MB |

The cache still grows to 128 MB if a conversation fills the context; bounding that under pressure (window, lower
precision) is the next step. Output: unchanged (same ids desktop 1-4 threads; phone vs desktop below). Unit test:
64 MB reserved costs < 4 MB, writing a quarter costs ~16 MB, release hands it back and reads as zeros.
