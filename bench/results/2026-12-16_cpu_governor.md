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

- `background` cpuset (0-5, littles only, seen after the foreground service stopped or with the screen off): the
  governor then plans 2 threads on two A55; one data point below (4.4 tok/s), not compared.
- A core that is allowed but busy: step 2 below.

## Step 2: a core that is allowed but busy (same day)

A core can stay allowed yet give us only part of its time (another app spinning on it) or run slower (throttled).
Test: a spin loop of ours pinned to one A78 (`taskset 80` or `40`), `mie_bench` Qwen2.5-0.5B, 2 threads,
pp256 + tg128, 3 reps, shell. Measured first, before any change:

| Split | Normal: pp / tg | cpu7 busy: pp / tg | A78+A55 mixed (`-t 3 --cpus 5,6,7`): pp / tg |
|---|---|---|---|
| Even split (old) | 93-101 / 24.2-27.1 | 53-59 / 13.2-13.6 | 32 / 9.4 |
| Chunks from a shared counter, prompt and decode | 99-106 / **20.2-21.8** | 68-72 / **9.2-11.1** | 63 / 16.5 |
| One thread on the free A78 | | 49 / **16.8-17.8** | |

- **Prompt (compute-bound): deal the work out in chunks** from a shared counter, so a slow core simply takes fewer
  (chunks = the kernels' own ~64 KB weight chunks; attention items largest first). Kept: +8% normal, +35% with a
  busy core, 2x mixed; Llama-3.2-1B pp512 unchanged (41.0 / 41.1 vs 42.0 / 36.7).
- **Decode (memory-bound): chunks lose 17%** (one contiguous stream per thread keeps the prefetchers going), so decode
  keeps the even split. And with a busy core no split helps: a decode matmul takes ~0.2 ms, so whenever the OS
  pauses our thread on the shared core every step waits. One thread on the free core is faster than two.
- **Decode tuner** (`DecodeTuner`, part of the governor): the pool times each thread's equal share; when the same
  thread is slowest by >25% in two 16-token windows in a row, decode tries the plan without that core for a window
  and keeps it only if tokens are >5% faster; while reduced it re-tries the full set every 256 tokens; a failed trial
  backs off 8 windows. Prompt keeps all planned cores but puts the calling thread on a core the tuner trusts.

Result (`-t 2 --cpus 6,7` = fixed pinning vs `-t 2 --adapt`; tg128 tok/s):

| | Fixed pinning | Governor | Plan reported |
|---|---|---|---|
| No competing load (3 pairs) | 22.2 / 21.7 / 20.8 | 22.8 / 21.6 / 22.6 | both cores kept |
| cpu7 busy (2 pairs) | 12.0 / 11.6 | **15.4 / 14.3** | decode on cpu6 |
| cpu6 busy (2 pairs) | 11.4 / 10.7 | **16.1 / 14.8** | decode on cpu7 |

- First version triggered on one window and once dropped a core with no load (21.5 vs 25.9): fixed by the
  two-window rule and judging the trial against the better of the two windows; no false trigger since.
- Prompt with a busy core depends on where the calling thread sits until the tuner has seen decode: `mie_bench` runs
  all prompt reps first, so pinned vs governor swap places (cpu7 busy: 60-61 vs 52-53; cpu6 busy: 53-54 vs 57-62).
  In a chat the first answer teaches the tuner.
- Output: Llama-3.2-1B, 96 tokens with cpu7 busy and the tuner switching mid-generation: same ids as `-t 1`.
  Unit tests: tuner logic with synthetic timings (drop, keep, undo, back-off, restore). Phone: 2742 checks pass.
- App: with the screen off the process was in `background` (cpu 0-5, A55 only): Qwen2.5-0.5B wrote 4.4 tok/s on
  two A55, output correct.

## Bug found and fixed: race when the thread count changes (same day)

The phone golden check crashed once in its unit-test step (segmentation fault) while the phone was in use. Repeated
under load (busy loops on cpu6 and cpu7): 2 failures in 15 and 18 runs, all in the `set_active` stress test.

Cause: a worker left out of a job read the job signal, was paused by the OS before checking whether it took part,
and meanwhile the caller finished that job, raised the thread count and published the next job. The worker then
checked the *current* count, counted itself in and ran the next job as if it were the one it had seen, and later ran
it again: a double count, or a call through `job_` after it was cleared (the crash). Only possible when the count
changes between jobs, i.e. with the governor.

Fix: the job generation and that job's thread count are published together in one atomic word; a worker decides by
the count of the generation it saw. If it is not included it never touches the job; if it is, the caller waits for
it, so the job cannot change under it. Regression test `threadpool_switch_race` (20,000 one-shot jobs, count
changing every job). Phone, under load: old thread pool **8/8 runs crashed** in that test, fixed **0/15**.
Decode speed unchanged (tg128 23.8 / 21.3 pinned, 24.3 / 24.4 governor).
