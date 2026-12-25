# Heavy sustained test: MNN 3.6.2, Qwen2.5-1.5B 4-bit, 4 threads, 512-token prompt, 20 min

Same load and harness as the llama.cpp heavy test (`scripts/bench/sustained_test.sh`, `ENGINE=mnn`): llm_bench pp512 + tg128
back to back, 19 runs over 1162 s. Raw data: `2026-12-15_sustained_mnn_t4_p512_20min.csv`.
Conditions: USB plugged in (charging), screen on. Waited the full 60 min for the battery to reach 34 C; it started at 35 C
(CPU 53 C, skin 41 C), slightly cooler than the llama.cpp run's start.

| 5-min window | Writing (tg128) | Prompt (pp512) | Big-core clock |
|---|---|---|---|
| 0-5 min | 9.26 tok/s | 47.9 tok/s | 2.05 GHz |
| 5-10 | 8.27 | 46.4 | 1.85 GHz (from ~6 min) |
| 10-15 | 7.64 | 47.8 | 1.85 GHz |
| 15-20 | **7.39 (-20%)** | 47.6 (flat) | 1.85 GHz |

Peak CPU 66 C, skin 50 C, battery 37 C. **Android thermal status 0 for every run.**

## Compared with llama.cpp (same load, earlier run)

| | MNN | llama.cpp |
|---|---|---|
| Writing speed, first 5 min to last 5 min | 9.26 to 7.39 (**-20%**) | 9.76 to 9.29 (-5%) |
| Prompt speed, first 5 min to last 5 min | 47.9 to 47.6 (flat) | 42.3 to 36.8 (**-13%**) |
| Lowest big-core clock | 1.85 GHz | 1.65 GHz |
| Thermal status reported | 0 | 0 |

- **Both engines slow down under sustained load, and neither notices.** The throttling problem is not specific to llama.cpp.
- They lose speed in different places: MNN's writing speed degrades steadily, llama.cpp's prompt speed does.
  A governor has to watch both phases separately.
- No multi-second stall like llama.cpp's 117 s one was seen with MNN in this run.
