# llama.cpp baseline: Qwen2.5-1.5B-Instruct Q8_0 (8-bit), for comparison with LiteRT-LM's 8-bit model

Device: Moto G54 5G, Android 15. llama.cpp cc08aba (KleidiAI on). Model: bartowski Q8_0 GGUF
(1,646,573,312 bytes, SHA-256 7185d306...). `llama-bench -p 512 -n 128 -r 3`, via `scripts/bench/memory_test.sh run`.

| Threads | pp512 (tok/s) | tg128 (tok/s) |
|---|---|---|
| 1 | 31.2 | 5.8 |
| 2 | **47.9** | **5.9** |
| 4 | 48.3 | 3.9 |

Memory (whole sweep): peak RSS 3179 MB = 1607 MB private (anon) + 1576 MB file-backed. As with Q4_0,
repacking holds a second copy of the weights in private memory.

Compared with Q4_0 on the same phone: prompt reading is faster with 8-bit (48 vs 38 tok/s at 2 threads; simpler
dequantization), but writing is 43% slower (5.9 vs 10.3), because writing is limited by memory bandwidth and the 8-bit model is 1.75x larger.
