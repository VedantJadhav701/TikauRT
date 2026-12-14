# llama.cpp thread sweep — Moto G54 5G (Dimensity 7020), 2026-12-14
# llama.cpp build cc08aba, Android NDK r27, -march=armv8.2-a+dotprod+fp16, KleidiAI ON, OpenMP OFF
# Model: SmolLM2-135M-Instruct Q8_0. llama-bench -p 128 -n 64 -r 3. Phone on USB, screen on.

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       1 |           pp128 |        361.48 ± 2.84 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       1 |            tg64 |         60.76 ± 0.79 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 |           pp128 |        605.38 ± 1.38 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 |            tg64 |         62.74 ± 2.11 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       4 |           pp128 |       467.83 ± 17.00 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       4 |            tg64 |         48.84 ± 0.25 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       6 |           pp128 |        588.48 ± 5.66 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       6 |            tg64 |         43.79 ± 0.97 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       8 |           pp128 |      299.26 ± 180.16 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       8 |            tg64 |         26.78 ± 0.96 |
--- pinned to the two A78 cores (mask 0xC0, strict)
| model                          |       size |     params | backend    | threads | cpu_mask   | cpu_strict |            test |                  t/s |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 | 0xC0       |          1 |           pp128 |        602.77 ± 5.63 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 | 0xC0       |          1 |            tg64 |         64.19 ± 1.85 |

