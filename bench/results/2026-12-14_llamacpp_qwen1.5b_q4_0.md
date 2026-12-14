# llama.cpp — Qwen2.5-1.5B-Instruct Q4_0 — Moto G54 5G (Dimensity 7020), 2026-12-14
# llama.cpp build cc08aba, NDK r27, -march=armv8.2-a+dotprod+fp16, KleidiAI ON. llama-bench -r 3. Phone on USB, screen on.
# Runs for 4 and 8 threads did not complete: the phone disconnected from adb mid-run. To be re-run.

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           pp128 |         20.25 ± 0.03 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           pp512 |         19.63 ± 0.01 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           tg128 |          8.80 ± 0.01 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           pp128 |         39.52 ± 0.06 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           pp512 |         38.18 ± 0.05 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           tg128 |         10.31 ± 0.01 |
