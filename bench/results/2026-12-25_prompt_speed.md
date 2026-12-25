# Reading prompts faster (2026-12-25)

Moto G54 (Dimensity 7020, 12 GB, Android 15), 2 threads on the two A78 cores, plugged in, battery 36 C. MNN read prompts 1.6 times as fast as
TikauRT ([yesterday's comparison](2026-12-24_side_by_side.md)); these changes make that 1.4.

## What changed

Prompt of 128 tokens, tok/s, old and new build in turns in the same session (`mie_bench -p 128 -r 2`, two rounds each). Speeds drift between
sessions by up to 20%, so only the two numbers of a row can be compared.

| Change | Model | Before | After | |
|---|---|---|---|---|
| Q4_0: 8 tokens' activations interleaved, 256 KB weight chunks | Qwen2.5-1.5B Q4_0 | 35.8 | 41.3 | +15% |
| Norms, rotations and feed-forward activation on both threads | Qwen2.5-1.5B Q4_0 | 41.3 | 43.0 | +4% |
| Rounding the activations on both threads | Qwen2.5-1.5B Q4_0 | 42.8 | 43.4 | +1.3% |
| All three | Llama-3.2-1B Q4_K_M | 53.6 | 56.0 | +4.5% |
| All three | Gemma-3-1B Q4_K_M | 53.6 | 58.9 | +10% |
| Q4_K, Q5_K, Q6_K: interleaved | Llama-3.2-1B Q4_K_M | 56.2 | 60.9 | +8.5% |
| Q5_0: interleaved, unpacked once per chunk | Gemma-3-1B Q4_K_M | 58.9 | 66.6 | +13% |

Writing speed did not change (10.6-10.8 tok/s).

- **Interleaved:** the kernel multiplies one weight vector with 8 tokens. Their activations used to come from 8 places and need 8 registers;
  now they are stored side by side, 2 registers at a time, and all sums stay in registers.
- **256 KB chunks:** with 128 or more tokens the activations of a wide matrix do not fit the second-level cache; larger chunks of weights
  stream them in less often.
- Tried without success: working through wide matrices in segments that fit the first-level cache (no gain at 64 tokens, a loss at 512).

One A78, `mie_kbench`, 128 tokens unless noted, GMAC/s: Q4_0 29.4 -> 35.4, Q4_1 25 -> 30 (8 tokens), Q4_K 34.7 -> 37.0, Q6_K 30.0 -> 32.9,
Q5_0 23.2 -> 34.8.

**The results are the same, not only similar:** all logits of a 45-token prompt (Qwen Q4_0, Llama and Gemma Q4_K_M, 1 and 2 threads) are byte
for byte those of the build before, and the unit tests compare every kernel with the plain one bit by bit.

## Against llama.cpp and MNN

`scripts/bench/side_by_side_phone.sh`, as yesterday: Qwen2.5-1.5B in 4 bits, prompt of 512, 64 written tokens, four rounds in changing order
([csv](2026-12-25_side_by_side.csv)). With the first three changes; the other two do not touch this model. Medians (range):

| Engine | Prompt, tok/s | Writing, tok/s | Peak private memory |
|---|---|---|---|
| **TikauRT, Q4_0 packed** | **40.5** (40.2-40.6) | 10.8 (10.7-11.6) | 86 MB |
| llama.cpp, Q4_0, default | 36.9 (36.7-38.2) | 10.7 (10.4-10.9) | 1,030 MB |
| MNN 3.6.2, default | 56.1 (55.8-56.3) | 13.0 (8.4-13.6) | 888-950 MB |
| MNN 3.6.2, file mapped | 57.2 (51.4-57.4) | 12.4 (12.0-12.8) | 94 MB |

- TikauRT now reads prompts 10% faster than llama.cpp; yesterday it was 4% behind.
- MNN is 1.4 times as fast at prompts and 15-20% faster at writing. Yesterday its mapped mode wrote at our speed; today it did not.
- The interleaved copy costs memory: 86 MB instead of 81 for a prompt of 512 in one piece. The app reads prompts in pieces of 128.

The other models against llama.cpp, with all changes: prompt of 512 tokens, tok/s, both engines in turns, three rounds.

| Model | TikauRT | llama.cpp | |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 102.8, 101.2, 108.9 | 38.4, 41.2, 46.4 | 235-268% |
| Gemma-3-1B Q4_K_M | 54.9, 54.9, 56.3 | 22.8, 22.7, 22.8 | 240-247% |
| Qwen2.5-1.5B Q4_K_M | 33.4, 35.2, 33.5 | 31.4, 31.1, 32.2 | 104-113% |
| Llama-3.2-1B Q4_K_M | 43.7, 43.7, 43.6 | 43.0, 42.9, 42.8 | 102% |

The first two files hold many Q5_0 tensors, which this llama.cpp does not rearrange for its fast kernels. A first run of the Qwen models was
thrown away: the phone was downloading at the same time.

## What is left

Later the same day: [four small cores help with prompts](2026-12-25_prompt_cores.md), another 26-46%.

90% of the time is now in the matrix products. In Q4_0, 40 of 112 vector instructions per block turn integers into floats, because every 32
activations have their own scale. MNN's format has a scale per 128 weights.

**Tried and left out:** one scale per 256 activations, as our K-quant kernels have, for all layers except `ffn_down`. Perplexity over the
usual 20 chunks of WikiText-2 (5,100 tokens) rises from 11.5937 to 11.6364, that is from 0.16% to 0.52% above the exact calculation
(difference 0.0037 +- 0.0015 nats per token). For a guessed 10% of prompt speed that is a bad trade: accuracy is what the format is good at.
The kernel for it was never written; the numbers come from the present kernel with coarser scales put in.
