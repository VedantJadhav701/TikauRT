# Test app on battery, on screen for the full 20 min: Llama-3.2-1B, 2 threads (2026-12-23)

The run that was cut short on [2026-12-16](2026-12-16_app_unplugged_llama1b.md), repeated with the CPU governor on. Test app on the
Moto G54, Llama-3.2-1B Q4_K_M (packed), FP16 KV cache, 2 threads, rounds of 128 prompt + 128 written tokens, unplugged for all
97 rounds. Data: `2026-12-23_app_battery_llama1b.csv`.

| Period | Rounds | Write tok/s | Prompt tok/s | Big-core clock |
|---|---|---|---|---|
| 13-458 s | 37 | 12.79 (12.59-12.90) | 54.7 (53.5-55.2) | 2.05 GHz |
| 482-1197 s | 58 | **12.78** (12.33-12.97) | **50.8** (50.3-52.2) | 1.85 GHz |

- **Writing lost nothing in 20 minutes.** Prompt speed fell 7% when the phone cut the big cores' clock by 10% at about 470 s,
  then stayed level to the end. Same pattern as in our earlier runs: writing is limited by memory, prompts by the clock.
- No round stalled. Not in the table: the first round (prompt 37.1, clock still rising) and the one in which the clock was cut.
  The app's own summary line compares with that first round ("prompt +37%"), which is wrong as a measure of loss.
- The app stayed on both big cores (one CPU plan). No major page faults. Private memory 93-106 MB, no growth over the run.
- Battery 43% -> 37%, 35-37 C. Android's thermal status stayed 0 throughout, also when the clock was cut.

llama.cpp on battery (2026-12-15) also lost 7% prompt speed at the same 1.85 GHz, but with another model, 4 threads and
512-token prompts, so the two runs do not compare the engines. A side-by-side 20-min run is still to be done.
