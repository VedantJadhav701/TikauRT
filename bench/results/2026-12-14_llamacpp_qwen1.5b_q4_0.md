# llama.cpp — Qwen2.5-1.5B-Instruct Q4_0 — Moto G54 5G (Dimensity 7020), 2026-12-14
# llama.cpp build cc08aba, NDK r27, -march=armv8.2-a+dotprod+fp16, KleidiAI ON. llama-bench -r 3. Phone on USB, screen on.
# 4 and 8 thread rows: run detached on the phone (USB resets under 4+ thread load), -p 128 -n 64 -r 2.

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           pp128 |         20.25 ± 0.03 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           pp512 |         19.63 ± 0.01 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       1 |           tg128 |          8.80 ± 0.01 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           pp128 |         39.52 ± 0.06 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           pp512 |         38.18 ± 0.05 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       2 |           tg128 |         10.31 ± 0.01 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       4 |           pp128 |         36.06 ± 0.53 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       4 |            tg64 |         10.22 ± 0.40 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       8 |           pp128 |         40.98 ± 1.20 |
| qwen2 1.5B Q4_0                | 888.43 MiB |     1.54 B | CPU        |       8 |            tg64 |          4.83 ± 0.07 |
