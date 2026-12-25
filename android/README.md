# TikauRT test app (`dev.tikaurt.testapp`)

A chat app around the engine, and the place for the tests the command-line tools cannot do:

<img src="../docs/img/app_chat.png" width="270" alt="An answer in the app; a knot in the line beside it marks where the app was killed and the answer went on">


- **Unplugged sustained runs.** Processes started from `adb shell` die when the USB cable is pulled (adbd restarts),
  and Wi-Fi debugging on the test phone is unreliable. The app runs the test itself: start it, unplug, collect the CSV later.
- **Low-memory-killer behaviour.** Android never kills `adb shell` processes. The app records how each of its runs
  ended from Android's own record (`ApplicationExitInfo`: `LOW_MEMORY`, `CRASH_NATIVE`, `ANR`, ...) together with
  what it was doing at the time.

The engine comes from the library in `tikau/` ([how to use it in an app](../docs/LIBRARY.md)); this app uses its low-level class
`NativeEngine`, because the tests need more than an app does. `sample/` is the smallest app on the library's normal interface.

Plain Java and platform widgets, no AndroidX. The native
library is the engine built from the repository sources with the same flags as the command-line build, and it
produces exactly the same text as `tikau_run` (checked on Qwen2.5-0.5B, Llama-3.2-1B and Gemma-3-1B).

## Build and install

```bash
scripts/build_app.sh install        # needs the Android SDK/NDK from scripts/env.sh and a JDK 17-21
adb push model.tikau.gguf /sdcard/Android/data/dev.tikaurt.testapp/files/
```

## Use

From the screen: ask a question; the model loads with the first one. The model's name at the top opens the list of models, the
button at the top right the settings and the speed test (the sustained test). The model sees the chat so far (chat format
applied from the model's vocabulary; random wording, which can be switched off) and reads only what is new; when the chat no longer fits its context of 2048 tokens, it loses the
oldest questions, and a line in the chat shows from where on the model still sees it. The questions and answers stay on screen until
they are cleared, in the app's private storage (`transcript.json`); clearing also empties the engine's own file (`session.kv`). Light and dark follow the phone.

Or from adb. Extras that are not given take their defaults, not what was chosen on screen:

```bash
# sustained test: 60 s countdown (unplug during it), then 20 min of {128 prompt + 128 generated tokens} rounds
adb shell am start -n dev.tikaurt.testapp/.MainActivity --es model Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf \
    --ei threads 2 --es action sustained --ei minutes 20 --ei delay 60 --ei pp 128 --ei tg 128
# one generation
adb shell am start -n dev.tikaurt.testapp/.MainActivity --es model X.tikau.gguf --es action generate \
    --es prompt "'What is the capital of France?'" --ei n 64
# the same as part of the chat on screen (without it a question from adb is answered on its own); --ef temp 0.6 --el seed 1
# for random wording (without it always the most likely words)
adb shell am start -n dev.tikaurt.testapp/.MainActivity --es model X.tikau.gguf --es action generate \
    --es prompt "'And of Spain?'" --ez keep true --ez chat true
adb pull /sdcard/Android/data/dev.tikaurt.testapp/files/   # results
```

Files in that directory:

| File | Content |
|---|---|
| `sustained_<time>_<model>.csv` | per round: `t_sec, tg_tps, pp_tps, thermal_status, thermal_headroom, battery_c, cpuN_khz_avg, cpuN_khz_min, plugged, battery_pct, cpu_plans, cpu_plan, engine_top_khz, engine_max_khz` (cpuN = the fastest core, sampled every 0.5 s during the round; cpu_plan = the CPU governor's current plan, cpu_plans = how many it has made; engine_top/max_khz = the real clock of the cluster the engine runs on, from the clock monitor; then rss_anon_mb, rss_file_mb, swap_mb, majflt_per_s, engine_buffers_mb, sys_avail_mb, sys_low_memory) |
| `exit_log.csv` | every earlier exit of the app's process, once: time, reason, importance, PSS/RSS, what the app was doing |
| `app_log.txt` | loads, generations (with the output text), memory after each load and generation, every `onTrimMemory`, CPU plan changes, test start/end and summaries |

"Follow the fast cores" (on by default, `--ez adapt false` to turn off) lets the engine's CPU governor keep the threads
on the fastest cores Android allows, re-planning when the app is moved between cpusets; app_log.txt records each plan.
With it off, threads are pinned to the fastest cores when they fit (cpu6,7 on the Moto G54). The screen is kept on while
a test runs.

"Compact chat memory" (the KV cache in FP16; on by default, `--ez kv16 false` to turn off) halves the cache's memory; see
[the results](../bench/results/2026-12-16_kv_fp16.md).

**Surviving a kill.** While it generates, the engine saves the session to the app's private storage (`session.kv`: during a
long prompt, after it, and every 32 tokens). If Android kills the app, the next launch offers "Continue the answer",
which goes on from the last save; a knot in the line beside the answer marks the place. When the app leaves the screen idle, it saves the session
and frees the KV cache, the working buffers and the model's pages until the next question (`parked` in app_log.txt). While
generating, the engine watches the phone's memory (`memory tight` / `memory critical` in app_log.txt).

**Low-memory tests.** `--ei hog 12000` makes a second process of the app (`HogService`) take that many MB, as a greedy background app would;
`scripts/phone/front_kill.sh` and `scripts/phone/stress_app.sh` run the tests. They make Android close background apps.

## First results (Moto G54, 2026-12-15)

- Output identical to `tikau_run` on the phone for Qwen2.5-0.5B, Llama-3.2-1B, Gemma-3-1B.
- Llama-3.2-1B, 2-minute run, charging: prompt 46.2 / write 12.7 tok/s in the app vs `tikau_bench` 46.8 / 12.7.
  Models read from the app's external files directory run at full speed once paged in (the first prompt after
  loading pays the page-in).
- The app can read the big cores' clock: during that run cpu7 sat at 1.65 GHz (max 2.2 GHz) with Android's thermal
  status at 0 and the battery at 41 C: the unreported throttling from Phase 0, now visible from inside an app.
- With the app in the background (foreground service + wake lock keep it running, screen off), writing fell from
  23 to 8.4 tok/s on Qwen2.5-0.5B: Android moves the process to a cpuset without one of the two big cores and the
  engine's even split waits on a little core. Details: [bench/results/2026-12-15_app_background.md](../bench/results/2026-12-15_app_background.md).
  So tests run on screen by default (the screen is kept on); "Keep going in the background"
  (`--ez background false` to turn off) only guards against an accidental screen-off.
- 2026-12-16: with the CPU governor, the same background test keeps 15.5 tok/s writing (7.4 without it, run back to
  back), the one-big-core ceiling: [bench/results/2026-12-16_cpu_governor.md](../bench/results/2026-12-16_cpu_governor.md).
- On battery with the app on screen, Llama-3.2-1B kept 12.0 / 45.4 tok/s for 8 min, same as plugged in:
  [bench/results/2026-12-16_app_unplugged_llama1b.md](../bench/results/2026-12-16_app_unplugged_llama1b.md).

- 2026-12-23: killed by Android for low memory in the middle of an answer, the app went on with it after reopening, same
  text: [bench/results/2026-12-23_memory_rule.md](../bench/results/2026-12-23_memory_rule.md).
- 2026-12-23: 20 min on battery and on screen, Llama-3.2-1B: writing 12.8 tok/s from start to end, prompt 54.7 -> 50.8 tok/s:
  [bench/results/2026-12-23_app_battery_llama1b.md](../bench/results/2026-12-23_app_battery_llama1b.md).

- 2026-12-24: new screen (chat, settings, speed test). Same text as before for the same adb command (Llama-3.2-1B, Gemma-3-1B), also after
  three kills in the middle of an answer; writing 12.3 / 12.0 tok/s. Private memory after a first answer with Llama-3.2-1B: 98-126 MB
  (3 runs) against 95 MB on average before (86-155, 48 runs). Text is redrawn at most ten times a second and nothing animates while the
  model works, because drawing takes time from it.

Not yet: sampling, and a model that sees the earlier questions.
