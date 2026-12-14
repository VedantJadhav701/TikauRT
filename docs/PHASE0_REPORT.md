# Phase 0 report: baselines on the Moto G54 5G, and the gate decision

Date: 2026-12-15. Device: Moto G54 5G (MediaTek Dimensity 7020: 2x Cortex-A78 @ 2.2 GHz + 6x Cortex-A55 @ 2.0 GHz,
dotprod, no i8mm/SME2; PowerVR BXM-8-256 GPU; 12 GB RAM; Android 15). All raw data is in `bench/results/`.

The plan's Phase 0 gate (RESEARCH_AND_EXECUTION_PLAN.md §6): *"a baseline that confirms or refutes the blueprint's pain
claims on your device. If llama.cpp/MNN already hold steady and never get killed on the G54, re-target to 4-6 GB devices
before writing engine code."*

## 1. What was measured

| Item | Status | Where |
|---|---|---|
| llama.cpp (KleidiAI) speed, Qwen2.5-1.5B Q4_0 / Q8_0, SmolLM2-135M, 1-8 threads | done | `*_llamacpp_*.md` |
| MNN 3.6.2 speed + memory, Qwen2.5-1.5B 4-bit | done | `2026-12-15_mnn_qwen1.5b_4bit.md` |
| LiteRT-LM v0.20.2 (built from source) speed + memory, CPU and GPU | done | `2026-12-15_engine_comparison_qwen1.5b.md` |
| Peak private (anon) vs file-backed memory for all three engines | done | `2026-12-15_memory_qwen1.5b_q4_0.md` |
| 20-min sustained test, light load (2 threads, decode only) | done | `2026-12-14_sustained_qwen1.5b_t2_20min.md` |
| 20-min sustained test, heavy load (4 threads, 512-token prompts), llama.cpp | done | `2026-12-15_sustained_qwen1.5b_t4_p512_20min.md` |
| 20-min heavy sustained test, MNN | SECTION_MNN_HEAT | |
| Repeat of the llama.cpp heavy test | SECTION_LLAMA_REPEAT | |
| Memory bandwidth (STREAM-style) on A78 / A55 cores | SECTION_BANDWIDTH | |
| Unplugged sustained run | **not done** (see §4) | |
| Background-app kill test, Llama-3.2-1B QAT | **not done** (needs an Android app; moved to Phase 2/3) | |
| 10 customer calls | **not started** (founder task) | |

## 2. Results in one table (Qwen2.5-1.5B, CPU, best thread count = 2 unless noted)

| Engine | Bits | Prompt tok/s (pp512) | Writing tok/s (tg128) | Private memory | Notes |
|---|---|---|---|---|---|
| MNN 3.6.2 | 4 | **46.4** | **10.7** | 101 MB (mmap) / ~0.9 GB (default) | fastest on this CPU |
| llama.cpp | 4 | 38.2 | 10.3 | 1,031 MB | repack keeps a private copy of the weights |
| llama.cpp | 8 | 47.9 | 5.9 | 1,607 MB | |
| LiteRT-LM v0.20.2 | 8 | 18.7 (24.9 at 4 thr) | 3.8 | 435 MB | GPU path hung silently |

## 3. The blueprint's pain claims, checked

| Claim | Verdict on the G54 | Evidence |
|---|---|---|
| Phones throttle under sustained LLM load | **Confirmed, under heavy load only.** Light decode-only load held flat for 20 min. Heavy load (4 threads, long prompts) lost 13% prompt speed and 9% writing speed as the big-core clock fell 2.05 to 1.65 GHz. | sustained reports |
| Android does not tell the app | **Confirmed.** Thermal status stayed 0 ("none") the whole time the clock was being cut. The throttling follows skin and battery temperature, not CPU temperature. | heavy sustained report |
| Engines stall unpredictably | **Seen once.** One 117-second stall in the heavy llama.cpp run (writing fell to 1.9 tok/s). SECTION_STALL_REPEAT | heavy sustained report |
| Engines use too much private memory and get killed | **Partly.** llama.cpp holds about 1 GB private for a 0.94 GB model. MNN (mmap) and LiteRT-LM already keep weights file-backed. Kill behaviour could not be measured from `adb shell` (oom_score_adj -1000). | memory report |
| Vendor GPU paths are unreliable on mid-range GPUs | **Confirmed for LiteRT-LM.** Its GPU backend hung with no error on the PowerVR GPU. An app cannot catch a hang that raises nothing. | comparison report |
| Using more cores makes things faster | **Refuted.** Every engine writes fastest on the 2 big cores; adding A55 cores cut writing speed by up to 60%. | thread sweeps |

## 4. Gaps and honest limits

- **Unplugged run:** Android restarts `adbd` on every USB plug or unplug and kills everything it started, so a test launched
  from `adb shell` cannot survive the cable being pulled. The earlier claim that `setsid` fixed this was wrong; it was
  verified against a PC-side disconnect, not a real unplug. An unplugged run needs Wi-Fi debugging, or our own app (Phase 2).
  Until then, all sustained numbers are with the phone charging, which adds battery heat.
- **No kill measurements:** processes started by `adb shell` are never killed by the low-memory killer. Real kill rates need an app.
- **One device.** The gate asks about the G54; the market claim needs 4-6 GB devices as well.

## 5. Gate decision

SECTION_DECISION
