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
| 20-min heavy sustained test, MNN | done | `2026-12-15_sustained_mnn_t4_p512_20min.md` |
| Repeat of the llama.cpp heavy test | done (no stall; prompt -9%, clock to 1.85 GHz) | `2026-12-15_sustained_llama_t4_p512_20min_repeat.md` |
| Memory bandwidth (STREAM-style) on A78 / A55 cores | done | `2026-12-15_bandwidth.md` |
| Unplugged sustained run (on battery, via Wi-Fi debugging) | done (throttles too: prompt -7%, clock to 1.85 GHz, status 0) | `2026-12-15_sustained_llama_t4_p512_20min_unplugged.md` |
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
| Phones throttle under sustained LLM load | **Confirmed, under heavy load, for both engines tested.** Light decode-only load held flat for 20 min. Under heavy load (4 threads, 512-token prompts) llama.cpp lost 13% prompt speed (clock 2.05 to 1.65 GHz; 9% and 1.85 GHz in a repeat that started cooler) and MNN lost 20% writing speed (clock 2.05 to 1.85 GHz). On battery (unplugged) llama.cpp still lost 7% prompt speed (clock to 1.85 GHz), so charging heat is not the cause. | sustained reports |
| Android does not tell the app | **Confirmed, in all five 20-min runs, plugged in and on battery.** Thermal status stayed 0 ("none") the whole time the clock was being cut. The throttling follows skin and battery temperature, not CPU temperature (CPU stayed under 68 C against an 85 C limit). | sustained reports |
| Engines stall unpredictably | **Seen once, not reproduced.** One 117-second stall in the first heavy llama.cpp run (writing fell to 1.9 tok/s). The repeat (30 runs) and the MNN run had none. Likely a one-off; we guard against it (per-token watchdog) but do not claim it is common. | heavy sustained report |
| Engines use too much private memory and get killed | **Partly.** llama.cpp holds about 1 GB private for a 0.94 GB model. MNN (mmap) and LiteRT-LM already keep weights file-backed. Kill behaviour could not be measured from `adb shell` (oom_score_adj -1000). | memory report |
| Vendor GPU paths are unreliable on mid-range GPUs | **Confirmed for LiteRT-LM.** Its GPU backend hung with no error on the PowerVR GPU. An app cannot catch a hang that raises nothing. | comparison report |
| Using more cores makes things faster | **Refuted, and explained.** Every engine writes fastest on the 2 big cores; adding A55 cores cut writing speed by up to 60%. The two A78 cores alone saturate DRAM (13.7 GB/s read), so extra cores only add overhead. | thread sweeps, bandwidth |
| There is a lot of raw speed left on the table | **Mostly refuted for decode.** llama.cpp already reaches 70% of the bandwidth ceiling (MNN 64%). Faster decode needs fewer bytes per token (quantization, KV compression), not faster arithmetic. Prompt processing (compute-bound) has more headroom. | bandwidth report |

## 4. Gaps and honest limits

- **Unplugged run: done, via Wi-Fi debugging.** `adb shell` processes die when `adbd` restarts on a USB event (and the earlier
  `setsid` "fix" was wrong: it was verified against a PC-side disconnect, not a real unplug). The unplugged run was started
  over Wi-Fi with the cable already out, so no USB event happened during it. It throttled too (prompt -7%, clock 2.05 to
  1.85 GHz, thermal status 0), so throttling is not a charging artefact; charging adds 1-5 C of battery heat. One run,
  started 1-3 C warmer than the plugged-in runs. Wi-Fi debugging on this phone is unstable, so routine unplugged tests
  should run from our own app (Phase 2).
- **No kill measurements:** processes started by `adb shell` are never killed by the low-memory killer. Real kill rates need an app.
- **One device.** The gate asks about the G54; the market claim needs 4-6 GB devices as well.

## 5. Gate decision

**GO: proceed to Phase 1, with the positioning narrowed.**

The gate's stop condition was "llama.cpp/MNN already hold steady and never get killed on the G54". They do not hold
steady: under sustained heavy load both lose 9-20% in one phase or the other, with one long stall seen in four runs, and
Android reports nothing. LiteRT-LM's GPU path fails silently. So the reliability problem is real on a 12 GB mid-range phone.

What changes:

1. **Lead with reliability, not memory.** Low private memory is already shipped by MNN (mmap) and LiteRT-LM; it is only
   an advantage over llama.cpp. The defensible product is the layer that (a) measures real throughput, clock and skin
   temperature instead of trusting Android's thermal status, (b) adapts threads/batch per phase before the slowdown, and
   (c) watches for stalls and hangs and falls back (e.g. GPU to CPU) with a per-device capability database.
2. **Don't promise big decode speedups.** Decode is at 64-71% of the DRAM ceiling already. Speed claims should focus on
   sustained (minute-20) throughput, prompt processing and smaller weights.
3. **Before Phase 3's headline benchmark:** build the minimal Android test app (needed anyway for the SDK) so that
   unplugged runs and low-memory-killer behaviour can be measured, and add a 4-6 GB device to the test set.
4. **Founder task still open:** the 10 customer calls. The technical evidence says the problem exists; only calls can say
   whether app developers will pay for it.

Phase 1 status at the time of writing: the reference engine (tokenizer + Llama/Qwen2 forward pass) already matches Hugging
Face (tokenizer 17/17 strings, logits max error 5.6e-5, greedy output identical) on desktop and on the G54. The strict
version also passes: against HF running SmolLM2 from its original safetensors (not from our file), max logits error
5.3e-5, top-1 agreement 100%, greedy output identical on 3 prompts x 32 tokens. Qwen2 (NeoX RoPE, QKV biases) passes
too: Qwen2.5-0.5B Q4_K_M within 4.5e-5 of an FP64 HF reference, and phone output equals desktop output for SmolLM2,
Qwen2.5-0.5B and Qwen2.5-1.5B. See README.
