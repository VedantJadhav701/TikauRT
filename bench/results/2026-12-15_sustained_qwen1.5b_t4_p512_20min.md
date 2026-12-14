# Heavy sustained test: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min

Device: Moto G54 5G (Dimensity 7020), Android 15. Raw data: `2026-12-15_sustained_qwen1.5b_t4_p512_20min.csv`.
Load per run: llama-bench pp512 + tg128, back to back; 26 runs over 1170 s.
Conditions: started at 57 C CPU, phone idle, screen on, **USB plugged in (charging) throughout**.

| Measure | First 4 min | Last 6 min | Change |
|---|---|---|---|
| Prompt reading (pp512) | 42.5 tok/s | 36.8 tok/s | **-13%** |
| Writing (tg128) | 10.2 tok/s | 9.3 tok/s | **-9%** |
| Big-core clock (mid-run) | 2.05 GHz | 1.65 GHz | **-20%** |
| CPU temperature | 57-60 C | 59-64 C | flat |
| Skin temperature | 42-45 C | 50 C | +7 C |
| Battery temperature | 33-34 C | 40 C | +7 C |
| Android thermal status | 0 | 0 | never changed |

One severe stall at t=545 s: writing fell to 1.9 tok/s and prompt reading to 24.8 tok/s, and that run took 117 s
instead of about 45 s. Shorter dips to 7.3-7.4 tok/s at 162 s and 755 s.

## What it means

- Under heavy load the phone **does** slow down. The clock stepped 2.05 to 1.85 GHz (about 6 min) and then to 1.65 GHz (about 11 min).
- The CPU itself stayed far below its 85 C limit. The throttling tracks the **skin and battery** temperature,
  which keep rising slowly through the run. A short benchmark never sees this.
- **Android's thermal status stayed 0 ("none") the whole time.** An app that relies on the public thermal API
  would think nothing is wrong while losing 9-13% speed and suffering multi-second stalls.
  This is direct evidence for our governor: it has to watch real throughput, clocks and skin temperature, not just thermal status.
- The light 2-thread decode test (same day) showed no slowdown, so how hard the phone is pushed decides whether it throttles.

## Caveats

- Charging adds battery heat. An unplugged run is needed to separate charging heat from inference heat.
- Single run; the stall at 545 s needs repeating to tell if it is thermal, a background task or memory pressure.
