# TikauRT, llama.cpp and MNN in turns (2026-12-24)

Moto G54 (Dimensity 7020, 12 GB, Android 15), Qwen2.5-1.5B-Instruct in 4 bits, 2 threads on the two A78 cores, a prompt of 512 tokens and 64
written tokens. Four rounds, each starting with another engine, 15 s between runs, plugged in, battery 36-37 C, home screen on.
`scripts/bench/side_by_side_phone.sh`; every run is in [the csv file](2026-12-24_side_by_side.csv).

Medians of four runs (range):

| Engine | Prompt, tok/s | Writing, tok/s | Peak private memory |
|---|---|---|---|
| TikauRT, Q4_0 packed | 29.8 (29.1-31.9) | 10.4 (8.9-10.6) | 81 MB |
| llama.cpp, Q4_0, default | 31.1 (28.3-37.2) | 10.4 (9.0-10.4) | 1,030 MB |
| MNN 3.6.2, default | 47.2 (39.4-50.9) | 11.9 (10.4-12.3) | 889-1,041 MB |
| MNN 3.6.2, file mapped | 48.5 (44.5-55.7) | 10.6 (9.8-12.0) | 94 MB |

- **MNN reads prompts about 1.6 times as fast as TikauRT**, also in its mode that needs as little private memory as ours.
- Writing: MNN's default is 14% faster by the median; TikauRT, llama.cpp and MNN with the file mapped are level.
- Private memory: TikauRT and MNN with the file mapped are close, the defaults of MNN and llama.cpp need 11 to 13 times as much.
- Speeds rose by up to a quarter from round 1 to rounds 3 and 4 for all but TikauRT's prompts. The clock was not recorded, so the reason
  is open; the order changed every round so that no engine had the better places.

Not the same files: MNN's model has one scale per 128 weights and an offset, Q4_0 one scale per 32 weights. MNN's file is smaller
(783 against 894 MB), which helps its writing speed. Accuracy of the two was not compared.

## Where our time goes

Reading a prompt: 82% matrix products (`MIE_PROFILE=1`). One A78 does 24 GMAC/s in our 4-bit kernel with 8 tokens at a time
(`mie_kbench`, Q4_1x4, 1536 x 8960), against about 70 GMAC/s that two 16-byte dot products per cycle at 2.2 GHz would give. With one
scale per 32 weights, the conversion to float comes after every 8 dot products.
