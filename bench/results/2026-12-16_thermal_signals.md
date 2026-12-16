# Thermal: what an app can see on the Moto G54, and a clock monitor (2026-12-16)

The plan (§5.5) was to build the thermal governor on Android's `getThermalHeadroom()` forecast: cap the token
rate so headroom stays under ~0.8 and throttling never starts (EnerInfer-style). The data says that does not work on
this phone, so the thermal work was re-scoped.

## Android's thermal API does not see this phone's throttling

`dumpsys thermalservice` (Android 15, Moto G54):

- Hot thresholds: CPU 85 / 90 / 100 / 117 C, **skin 80** / 85 / 90 / 95 C, battery 50 / 55 / 59 / 90 C for
  statuses SEVERE / CRITICAL / EMERGENCY / SHUTDOWN. Headroom 1.0 = SEVERE.
- Under our heaviest loads CPU stays at 54-63 C and skin at 44-49 C: far from any threshold. Thermal status stays 0,
  headroom reads 0.00-0.16 (app CSVs of 2026-12-15/16), and the HAL's cpufreq cooling devices stay at 0 (Phase 0 CSVs,
  `cpufreq_cool_1`).
- Yet the big cores are cut in steps: 2.05 -> 1.85 -> 1.65 GHz (of 2.2). The cut comes from the SoC vendor's own
  power/thermal control, below Android's API.

What an app can read (checked with `run-as` in the app's own SELinux domain):

| Signal | App | adb shell |
|---|---|---|
| `cpufreq/scaling_cur_freq`, `cpuinfo_max_freq` | yes | yes |
| `cpufreq/stats/time_in_state` (time per frequency) | **yes** | yes |
| `scaling_max_freq` (the cap itself) | no | no |
| `/sys/class/thermal` zones | no | no |
| `/proc/pressure/cpu` | no | no |
| `getThermalHeadroom`, thermal status | yes (but blind to this, above) | `dumpsys thermalservice` |

## Clock monitor (`clock_monitor.h`)

Diffs `time_in_state` of the cluster we run on over ~2 s windows and reports the highest frequency that held >= 10%
of the window, against the hardware maximum. On with `adapt_cpus`; `Session::clock_status()`, `mie_bench` prints it,
the app's sustained CSV records it (`engine_top_khz, engine_max_khz`).

Validation: shell, Qwen2.5-0.5B, 2 threads `--adapt`, rounds of pp256 + tg128 for 6 min, charging; an independent
sampler read `scaling_cur_freq` every 0.5 s.

| Time | Monitor | Sampled cpu7 (median) | Prompt tok/s | Write tok/s | CPU / skin C |
|---|---|---|---|---|---|
| 0-16 s | 1.85 of 2.20 GHz (84%) at the end of the round | 2.05 GHz during it | 108.8 | 24.5 | 56 / 44.5 |
| 32-175 s | 1.85 (84%) | 1.85 | 98.8-100.1 | 23.9-24.8 | 55-60 / 45-48.7 |
| 192-376 s | **1.65 (75%)** | 1.65 | **88.3-89.9** | 22.8-24.4 | 57-58 / 47-48 |

The monitor matches the sampled clock in every round. Android's status: 0 throughout.

## What the throttling costs, and why there is no rate cap

- Prompt (compute-bound) follows the clock: 1.85 -> 1.65 GHz is -11% clock, -10% prompt.
- Decode (memory-bound) does not: 24.3 tok/s at 1.85 and at 1.65 GHz.
- A token-rate cap would give up decode speed (where throttling costs nothing) to protect prompt speed (where it
  costs ~10%), and the headroom signal it would be driven by never moves on this phone. Not built. On SoCs where
  decode does lose speed when throttled, revisit with the clock monitor as the signal rather than headroom.
- The value here is visibility: the engine can now tell the app (and a fleet dashboard) "running at 75% clock", which
  Android cannot.
