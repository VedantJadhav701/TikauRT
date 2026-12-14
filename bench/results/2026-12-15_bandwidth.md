# Memory bandwidth, Moto G54 5G (Dimensity 7020, LPDDR4X)

Tool: `tools/bandwidth.cpp` (mie_bandwidth), 256 MB arrays, best of 5, threads pinned to the listed cores.
cpu0-5 = Cortex-A55 (2.0 GHz), cpu6-7 = Cortex-A78 (2.2 GHz). Phone plugged in, idle, 2026-12-15 ~05:00.

| Cores | Read | Copy | Triad |
|---|---|---|---|
| 1x A78 (cpu7) | 11.0 GB/s | 13.3 | 12.5 |
| **2x A78 (cpu6,7)** | **13.7 GB/s** | 13.1 | 12.8 |
| 1x A55 (cpu0) | 3.6 GB/s | 8.9 | 5.9 |
| 6x A55 | 12.6 GB/s | 12.7 | 11.6 |
| all 8 cores | 13.6 GB/s | 12.7 | 12.7 |

## What it means

- **The two A78 cores alone saturate DRAM (13.7 GB/s).** Adding A55 cores cannot raise the ceiling; it only adds
  synchronisation overhead. That is why every engine writes fastest at 2 threads.
- Token generation reads every weight once per token, so **decode tok/s <= 13.7 GB/s / model bytes**:

| Model | Weight bytes | Ceiling | Best measured | % of ceiling |
|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 (llama.cpp) | 0.94 GB | 14.6 tok/s | 10.3 | 70% |
| Qwen2.5-1.5B MNN 4-bit | 0.82 GB | 16.7 tok/s | 10.7 | 64% |
| Qwen2.5-1.5B Q8_0 (llama.cpp) | 1.65 GB | 8.3 tok/s | 5.9 | 71% |
| SmolLM2-135M Q8_0 (llama.cpp) | 0.14 GB | 96 tok/s | 64.2 | 67% |

The Phase 2 gate ("decode >= 70% of the measured bandwidth ceiling") is therefore at the level llama.cpp already reaches;
beating it on decode needs smaller weights (better quantization) rather than faster arithmetic.
