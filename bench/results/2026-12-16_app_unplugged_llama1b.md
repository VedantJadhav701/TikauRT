# Test app on battery: Llama-3.2-1B, 2 threads, 20 min (2026-12-16)

Test app, Llama-3.2-1B Q4_K_M (packed), 2 threads pinned to cpu6,7 (the two A78), rounds of 128 prompt + 128
generated tokens, started 01:05 with a 120 s countdown; the cable was pulled at ~60 s into the run. Before the CPU
governor (fixed pinning). Data: `2026-12-16_app_unplugged_llama1b.csv`.

| Period | Rounds | Write tok/s | Prompt tok/s | Big-core clock | Thermal status |
|---|---|---|---|---|---|
| Plugged in (0-54 s) | 5 | 12.5 | 45.3 | 1.65 GHz | 0 |
| **On battery, app on screen (67-534 s, ~8 min)** | 34 | **12.0** (11.5-13.0) | **45.4** | 1.65 GHz | 0 |
| On battery, app left the screen (548-1191 s) | 18 | 4.3 (3.4-4.7) | 15.4 | 1.65-1.85 GHz | 0 |

- **On battery with the app on screen, no loss:** writing and prompt speed match the plugged-in rounds (llama.cpp lost
  7% prompt speed in its unplugged run, Qwen2.5-1.5B, 4 threads). A few single rounds dipped (prompt 13-24 tok/s at
  196, 352 and 428 s, one writing round 6.7 at 174 s); the clock sampler shows a short drop to 550 MHz at 196 s.
- **At 548 s the app left the screen** (the phone was being used: the event log shows other apps in front from 01:19,
  and the process was in a reduced cpuset afterwards). Speed fell 65% with the clock high and thermal status 0, the same
  signature as [2026-12-15_app_background.md](2026-12-15_app_background.md). This is what the CPU governor fixes
  ([2026-12-16_cpu_governor.md](2026-12-16_cpu_governor.md)); the second half of this run is therefore not a battery
  measurement.
- Battery 100% -> 96% over 20 min. Battery temperature 37-41 C.

The full 20 min with the governor on and the app kept on screen: [2026-12-23_app_battery_llama1b.md](2026-12-23_app_battery_llama1b.md).
