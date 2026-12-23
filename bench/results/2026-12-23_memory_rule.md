# Memory rule: get small in the background, react in steps in use (2026-12-23)

Phase 3, memory governor, step 4: the policy. `engine/include/mie/memory_governor.h`.

## What this phone does when memory is short (Moto G54, Android 15, read over adb)

- 185 low-memory kills on record before our test, all at oom_adj above 900: cached background apps, none in use or visible.
- `ro.lmk.kill_heaviest_task = true`: the killer prefers the heaviest of them. As far as we know (AOSP's lmkd, not checked on
  this phone's Motorola version) it goes by resident size, which includes mapped files, so the model's weights count.
- `ro.lmk.swap_free_low_percentage = 10`; Android's own low-memory threshold for apps is 144 MB.

So the background is where the risk is, and there the weights matter far more than the KV cache (64 MB at most).

## In the background: park

Save the session, free the cache and the working buffers, and take the weights' pages out of the process
(`GGUFFile::release_pages`; the file stays mapped, and the data normally stays in the system's page cache).
`mie_bench -d 512 --background`, second of two rounds:

| | In use | Background | Time to release | First token back | Later tokens |
|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 859 MB resident | **15 MB** | 90 ms | 109 ms | 80 ms |
| Qwen2.5-1.5B Q4_K_M | 1025 MB | **12 MB** | 137 ms | 146 ms | 96 ms |

This is the command-line tool. The app adds its own memory (tokenizer, Java, UI): 1050 -> 208 MB with a 1500-token answer
in its cache, 180 MB after a short one. If Android has
meanwhile dropped the weights from the page cache, coming back means reading them from flash, which takes longer (not
measured). 66 MB of the anonymous part were working buffers left over from the prompt, now freed (`Session::trim_scratch`).

## In use: three levels

Checked about once a second while generating, also during a long prompt. Lines: a share of the RAM or a multiple of
Android's threshold, whichever is higher.

| Level | When (12 GB phone) | What happens | Effect on the text |
|---|---|---|---|
| Normal | | nothing | none |
| Tight | available < 1/12 of RAM (968 MB), or free swap < 10% | save now, then every 8 tokens; free working buffers | none |
| Critical | available < 1/24 of RAM (484 MB) | also halve the cache limit every 3 s, down to 512 positions | forgets old text |

A level is left at 1.25x its line, and the full limit returns after 30 calm seconds. Shrinking is last because it frees
little (16 MB per 512 positions on Llama-3.2-1B) and costs quality ([+11% / +27% perplexity](2026-12-23_kv_window.md)).

Simulated on the phone (a fake meminfo file, so no real app was put under pressure), an 851-token prompt while writing:

| Available | Level | Cache limit | Positions held |
|---|---|---|---|
| 800 MB | Tight | 1021 (full) | 862 |
| 300 MB | Critical | 512 | 884 -> 260 |
| 5000 MB | Normal | 512 | 319 |

## The real test: Android kills the app

The app with Llama-3.2-1B, sent to the background with Home; `mie_memhog` then takes 256 MB of random data at a time
(about 0.4 GB/s) until the app is gone. One run per row.

| App | Resident | Killed when the hog held | Available at the last reading | Other apps and ours killed |
|---|---|---|---|---|
| mid-answer, run 1 | about 1000 MB | 6144 MB | 1841 MB | 62 |
| mid-answer, run 2 | 983 MB | 5632 MB | 2067 MB | 38 |
| idle, parked | **208 MB** | 6656 MB | 1662 MB | 28 |

- **The answer survives.** Android recorded `LOW_MEMORY`. In run 2 the reopened app had 224 positions back in 16 ms and went
  on from written token 192. The finished 1500-token text is byte for byte that of a run nobody interrupted (6700 bytes).
- **Run 1 found a bug in the test app:** the saved session was fine, but Android recreates a killed app with the intent of
  its first launch, and the app acted on it: an old request started over and replaced the interrupted answer. Fixed.
- **Parking did not save the app.** It was killed 0.5 to 1 GB later than the heavy one, with one parked run and 0.5 GB between
  the two heavy runs. That is too little to claim that parking helps.
- **The levels never came into play.** The app was killed at 1.7 to 2.1 GB available, far above Tight (968 MB). It was still
  at oom_adj 700 (the app used last) in the last sample before the parked kill, not above 900 like the earlier 185.

So in the background, what protects a chat is the save, not the memory rule. The levels are for an app in use, which
Android did not kill in any record we have. They are left as they were: these runs say nothing about them.

**Correction, 2026-12-24:** an app in use is killed too. In ten runs with the app on screen and memory filled at 0.4 GB/s,
Android killed it every time, at 1.4 to 2.2 GB available, before any level was reached
([results](2026-12-24_app_stress.md)). But only because the memory hog came from `adb shell`, where Android cannot kill it; with a background
app as the hog, our app lived in 7 of 7 runs ([results](2026-12-24_front_kill.md)).

## Still open

- The levels in use, under real pressure (only simulated so far).
- Gentler pressure, as from a user switching between apps: this hog is faster than any normal use. Parking may matter there.
- Coming back when the weights have left the page cache.
