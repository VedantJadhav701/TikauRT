# App in the background: Android takes away a big core (2026-12-15)

Test app (`android/`), Qwen2.5-0.5B Q4_K_M, 2 threads pinned to cpu6,7 (the two A78), sustained rounds of 128
prompt + 128 generated tokens, phone charging (battery 40-41 C). At ~30 s the app was sent home and the screen
turned off (`input keyevent HOME`, `SLEEP`); the foreground service + partial wake lock kept the process running.
Data: `2026-12-15_app_background_qwen0.5b.csv`.

| | write tok/s | prompt tok/s |
|---|---|---|
| On screen (rounds 1-4) | 23.1-24.3 | 90.8-91.4 (first round 62, page-in) |
| Background, screen off (rounds 6-13) | 7.1-9.3 (**-64%**) | 21-40 (**-44 to -62%**) |

Android's thermal status stayed 0 and the battery did not warm up: this is not thermal. What changed:

- The process moved from the `top-app` cpuset (cpu 0-7) to `foreground`, which on this phone is **cpu 0-6**:
  cpu7, one of the two A78, is no longer allowed (`/proc/<pid>/status`: `Cpus_allowed_list: 0-6`).
- The kernel reset the threads' affinity to the new cpuset, so our pinning to 6,7 was gone; the two engine threads
  moved between cpu6 (A78) and the A55 cores, each getting ~75% of a core.
- The engine splits each matmul evenly between its threads, so the thread on an A55 sets the pace.

Nothing tells the app: no thermal event, no callback. A chat app that keeps generating after the user switches away
loses most of its speed silently. This is the reliability layer's job (Phase 3): watch the allowed CPUs
(`sched_getaffinity`) and the measured rate, re-pin to the best cores still allowed, and drop to fewer threads
instead of waiting on a little core. For now the app keeps the screen on during tests and runs them in the
foreground; background runs are a separate condition.
