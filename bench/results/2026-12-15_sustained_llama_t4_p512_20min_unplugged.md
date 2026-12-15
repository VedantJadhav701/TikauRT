# Heavy sustained test, UNPLUGGED: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min

Device: Moto G54 5G (Dimensity 7020), Android 15. Raw data: `2026-12-15_sustained_llama_t4_p512_20min_unplugged.csv`.
Same load as the two plugged-in runs: llama-bench pp512 + tg128 back to back; 29 runs over 1191 s (14:43-15:03).
Conditions: **on battery the whole time** (`usb_powered=false` in every row), started and collected over Wi-Fi debugging,
screen on, phone idle otherwise. Battery 30% at the start, 25% at the end (about 15% per hour under this load).
Started at a battery temperature of 36 C: the room was warm and the battery did not cool in 8 min, and waiting longer would
have run the battery into the low-power range. The plugged-in runs started at 33-35 C.

| Measure | First 4 min | Last 6 min | Change | Plugged in: first run / repeat |
|---|---|---|---|---|
| Prompt reading (pp512) | 43.6 tok/s | 40.7 tok/s | **-7%** | -13% / -9% |
| Writing (tg128) | 9.7 tok/s | 9.3 tok/s | -4% (-1% without the high first run) | -9% / -1% |
| Big-core clock | 2.05 GHz | 1.85 GHz (first cut at 241 s, steady from 330 s) | -10% | 1.65 GHz / 1.85 GHz |
| CPU temperature | 53-57 C | 55-63 C | flat (max 62.6 C) | flat |
| Skin temperature | 43-45 C | 47-48 C | +5 C | +7 C / +5 C |
| Battery temperature | 36 C | 38 C | +2 C | +7 C / +3 C |
| Android thermal status | 0 | 0 | never changed | never changed |

No stall: runs took 40-48 s each. Single-run dips: writing 7.8 tok/s at 544 s, prompt 33.6 tok/s at 590 s.

## What it means

- **Throttling is not caused by charging.** On battery the phone still cut the big-core clock to 1.85 GHz and lost 7% prompt
  speed, with Android's thermal status at 0 throughout. That is the fourth heavy run (three llama.cpp, one MNN) in which
  this happened. The claim "the phone slows down and Android does not tell the app" now holds with and without the charger.
- **Charging does add heat, but the effect is modest.** The battery warmed 2 C here against 3-7 C plugged in, and the clock
  never reached the 1.65 GHz step seen in the hottest plugged-in run. The first cut came early (4 min), most likely because
  this run started 1-3 C warmer.
- As before, writing (memory-bound) barely moves when the clock drops; prompt reading (compute-bound) takes the hit.

## How the run survived

`adb shell` processes are killed when `adbd` restarts. Here the test was started over Wi-Fi with the cable already out, so
no USB event happened during the run. Wireless debugging switched itself off and on several times (the phone's Wi-Fi link
was unstable); the test kept running each time. A marker process started over Wi-Fi also survived a USB plug/unplug
earlier the same day without `adbd` restarting (`adbd` pid unchanged). Seen once, so not yet relied on.

## Caveats

- One unplugged run, started warmer than the plugged-in runs.
- Battery 30% to 25%: above the range where Android's low-battery limits apply, but not a full-battery run.
