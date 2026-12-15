# CPU governor: keeping speed when the app goes to the background (2026-12-16)

Phase 3, step 1. Problem ([2026-12-15_app_background.md](2026-12-15_app_background.md)): when the app leaves the
screen, Android moves it from the `top-app` cpuset (cpu 0-7) to `foreground` (cpu 0-6 on the Moto G54: one of the two
A78 is taken away) or `background` (cpu 0-5: little cores only). The kernel resets every thread's affinity to the new
set without telling the app, and an even split of the work then waits on an A55.

## What the engine does now (`SessionOptions::adapt_cpus`, `--adapt`, on by default in the test app)

- Before each `Session::eval`: one `sched_getaffinity` on the calling thread. If it is still pinned where the governor
  put it, nothing else happens.
- Otherwise: find the allowed CPUs (widen the thread's affinity, read back what the kernel allows, restore), rank them by
  the kernel's `cpu_capacity` (G54: A55 = 299, A78 = 1024), keep the fastest tier (>= 80% of the fastest allowed
  core), use as many threads as that tier has cores (at most the requested count), pin them, park the other threads.
- Results do not depend on it: work is split by rows and attention queries, so 1, 2 or 3 threads give bit-identical
  output (checked on desktop and on the phone, Llama-3.2-1B: same ids for `-t 1`, `-t 2 --cpus 6,7`, `-t 2 --adapt`,
  `-t 3 --adapt`).
- Cost when nothing changes: none measurable (shell, Qwen2.5-0.5B, 2 threads: tg64 23.4 / 24.1 tok/s with `--adapt`
  vs 23.3 / 23.2 pinned; pp128 within run-to-run noise).

## Test

Test app, Qwen2.5-0.5B Q4_K_M, 2 threads, rounds of 128 prompt + 128 generated tokens, phone charging, 4 minutes:
on screen for ~30 s, then `input keyevent HOME` (process moved to `/foreground`, `Cpus_allowed_list: 0-6`), back to
the front at ~150 s (`/top-app`, 0-7). Run twice back to back, governor on then off. Thermal status 0 throughout.
Data: `2026-12-16_cpu_governor_on.csv` (with the plan per round), `2026-12-16_cpu_governor_off.csv`.

| | governor off | governor on | |
|---|---|---|---|
| On screen: write / prompt tok/s | 23.8-24.7 / 100.6-103.2 | 24.4-25.7 / 97.4-104.3 | same |
| **Background: write tok/s** | 7.35 (6.8-7.6) | **15.5** (15.0-16.6) | **2.1x** |
| **Background: prompt tok/s** | 26.7 (24.0-28.1) | **51.0** (42.9-54.7) | **1.9x** |
| Back in front: write / prompt | 23.5 / 88.9 | 24.0 / 97.5 | recovers either way |

Plans logged by the app: `2 thread(s) on cpu7,6 (allowed 0-7)` at start, `1 thread(s) on cpu6 (allowed 0-6)` within
one round of going home, `2 thread(s) on cpu7,6 (allowed 0-7)` within one round of coming back.

In the background the best possible is one A78, and the governor reaches it: `mie_bench -t 1 --cpus 6` measures
tg128 15.95 / pp128 50.8 tok/s, against 15.5 / 51.0 in the app. Without it, the two threads share cpu6 with
the A55s and the slower one sets the pace.

## Not covered yet

- `background` cpuset (0-5, littles only, seen after the foreground service stopped): the governor then plans 2 threads
  on two A55; not measured.
- The rate-based side (a core that is allowed but slow, e.g. throttled or busy with another app) is the next step.
