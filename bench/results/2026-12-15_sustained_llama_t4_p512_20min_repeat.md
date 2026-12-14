# Heavy sustained test, repeat: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min

Device: Moto G54 5G (Dimensity 7020), Android 15. Raw data: `2026-12-15_sustained_llama_t4_p512_20min_repeat.csv`.
Same load as the first run (`2026-12-15_sustained_qwen1.5b_t4_p512_20min.md`): llama-bench pp512 + tg128 back to back;
30 runs over 1179 s. Run unattended overnight (05:05-05:25).
Conditions: **USB plugged in (charging) throughout**, screen on, phone idle otherwise. The script waited 810 s for the
battery to cool to 34 C before starting, so this run started cooler than the first one (CPU 52 C vs 57 C, skin 40.8 C vs 42.5 C).

| Measure | First 4 min | Last 6 min | Change | First run, for comparison |
|---|---|---|---|---|
| Prompt reading (pp512) | 45.0 tok/s | 41.1 tok/s | **-9%** | -13% |
| Writing (tg128) | 9.5 tok/s | 9.4 tok/s | -1% | -9% |
| Big-core clock | 2.05 GHz | 1.85 GHz (from t=760 s) | -10% | 1.65 GHz, from about 11 min |
| CPU temperature | 52-61 C | 57-63 C | flat (max 67.6 C) | flat |
| Skin temperature | 41-44 C | 46-47 C | +5 C | +7 C |
| Battery temperature | 34 C | 37 C | +3 C | +7 C |
| Android thermal status | 0 | 0 | never changed | never changed |

**No stall.** Runs took 39-43 s each; the longest gap was 51 s (t=278 s, one dip to 8.6 tok/s writing and 37.1 tok/s
prompt). The first run's 117-second stall did not come back in 30 runs.

## What it means

- **Throttling reproduces, and Android again says nothing.** The clock was cut to 1.85 GHz at 12.7 min and prompt speed
  dropped 9%, with thermal status at 0 the whole time. This is the third heavy run (two llama.cpp, one MNN) where that happened.
- **How much depends on where the phone starts.** Starting cooler, the cut came later (12.7 min vs about 6 min) and was
  one step instead of two. Battery and skin temperature (37 C / 47 C at the end, vs 40 C / 50 C) track the severity, as
  in the first run. A governor has to read these, not just the CPU sensor.
- **The 117-second stall was most likely a one-off** (a background task or a memory event), not something the load
  reliably causes. Stalls are still worth guarding against (a watchdog on per-token time is cheap), but we have not shown
  they happen often. We should not claim they do.
- Writing speed is memory-bound (see the bandwidth report), so a 10% clock cut barely touches it. Prompt reading is
  compute-bound and takes the hit. That explains why the two speeds throttle differently.

## Caveats

- Plugged in, like the first run. The unplugged run still needs Wi-Fi debugging (adbd restarts on every USB event).
- Two llama.cpp heavy runs are still a small sample.
