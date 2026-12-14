# Sustained heat test: llama.cpp, Qwen2.5-1.5B Q4_0, 2 threads, 20 min

Device: Moto G54 5G (Dimensity 7020), Android 15. Date 2026-12-14.
Load: llama-bench tg64 back to back, 74 runs over 1185 s. Raw data: `2026-12-14_sustained_qwen1.5b_t2_20min.csv`.
Conditions: started cool (57 C CPU), screen on, phone idle, **USB plugged in for the whole run** (charging heat included).

| Measure | Value |
|---|---|
| Decode speed, per-minute average | 9.4 - 10.3 tok/s, no downward trend |
| First run / last run | 9.0 / 10.0 tok/s |
| Slowest single run | 6.9 tok/s (one-off dip) |
| Peak CPU temperature | 65.4 C (HAL severe-throttle threshold is 85 C) |
| Android thermal status | 0 (none) for every run |
| Big-core clock during runs | 1.85 GHz in 66 of 74 runs; 2.05 GHz max seen |

## What it means

- At 2 threads, decode on this phone is **not thermally limited**: speed held flat for 20 minutes.
  Decode at this size is memory-bandwidth bound, so the two A78 cores don't produce enough heat to throttle.
- The big cores mostly sit at 1.85 GHz rather than 2.05-2.2 GHz, which is a DVFS/governor choice, not thermal throttling.
- Our "sustained throughput" claim has to be proven under harsher loads (more threads, long prompts/prefill,
  a hot environment, an app in the foreground) or on phones that throttle harder. This baseline alone does not show a gap.

## Fixes made during this test

- The first attempt died about a minute in when USB was unplugged: adbd kills its process group.
  The launcher now uses `setsid`, verified by dropping the adb connection mid-run.
- `status` now reports DIED when the test process is gone.
