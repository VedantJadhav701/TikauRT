# TikauRT and llama.cpp, 20 minutes of load each, twice (2026-12-24)

Moto G54, Llama-3.2-1B Q4_K_M, 2 threads on the two A78s, FP16 cache, rounds of 128 prompt + 128 written tokens back to back,
plugged in, a still picture on screen. Order: ours, llama.cpp, llama.cpp, ours. `scripts/bench/compare_sustained.sh`; every round is
in [the csv](2026-12-24_compare_sustained.csv).

| Run | Engine | Battery at start / highest | Writing, mean | median | Prompt, mean | median | Peak private memory |
|---|---|---|---|---|---|---|---|
| 1 | TikauRT | 38 / 41 C | 11.43 tok/s | 11.62 | 44.1 tok/s | 43.9 | **32 MB** |
| 2 | llama.cpp | 40 / 41 C | 11.68 | 11.57 | 45.8 | 45.6 | 913 MB |
| 3 | llama.cpp | 41 / 42 C | 11.89 | 11.61 | 45.9 | 45.5 | 913 MB |
| 4 | TikauRT | 41 / 43 C | 11.67 | 11.63 | 44.3 | 44.1 | **32 MB** |

- **Writing: level.** The medians are within 0.6%; llama.cpp's means are up to 4% higher because of some faster rounds.
- **Prompt: llama.cpp is 3-4% faster.**
- **Private memory: 32 against 913 MB.** llama.cpp's default makes a second, rearranged copy of the weights. It can be turned off
  (`--repack 0`); on Qwen2.5-1.5B that saved about 900 MB but halved its prompt speed ([measured earlier](2026-12-15_memory_qwen1.5b_q4_0.md)).
  Both engines also map the model file (about 800 MB), which Android can drop and read again. The texts here are short (128
  positions), so our cache is nearly empty.
- **Neither engine fades.** The big cores ran at 1.63-1.64 GHz (of 2.2) in all four runs, and the last 5 minutes were as fast as the first.

**The Phase 3 target of 1.3x llama.cpp's sustained speed is not met.** It assumed that llama.cpp slows down under heat much more
than we do. At this load, on this phone, it does not: both write as fast as the lowered clock allows.

## How even the comparison was

- The breaks for cooling to 34 C were cancelled by the phone's owner during the first one after run 1. Run 1 had a full 20-minute
  break before it, run 2 about 8 minutes, runs 3 and 4 none. Runs 3 and 4 are the best matched pair. (The log says "waited
  1200 s" for all: the waits were cut short, not counted differently.)
- Between timed rounds `mie_bench` does the same work once more, untimed, as a warm-up; `llama-bench` only warms up briefly but
  loads and rearranges the model. So ours computed more in the same 20 minutes (42 timed rounds plus 42 untimed, against 53 or 54).
- Run 1 had about ten slow rounds (down to 9.0 tok/s); run 4 had none. The cause is not known.
- One phone and one model.
