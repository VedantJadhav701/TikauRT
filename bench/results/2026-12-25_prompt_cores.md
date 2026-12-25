# Reading prompts on the small cores too (2026-12-25)

Moto G54 (Dimensity 7020: 2 Cortex-A78, 6 Cortex-A55; 12 GB, Android 15), plugged in, battery 39-42 C.

**In short:** TikauRT now lets four small cores help while it reads a prompt. That is 26-46% faster, without a measurable loss of writing speed,
without slowing down in three minutes of constant reading, and for at most 1 MB. The results are the same bit for bit. TikauRT is now level with
the best setting of MNN on this phone, or slightly ahead. Per core MNN is still ahead, and it writes faster.

## Why MNN was 1.4 times as fast

On the two A78 cores our Q4_0 kernel is close to what its format allows. A block of 8 tokens, 4 rows and 32 weights needs 114 vector
instructions: 64 products, 40 to turn sums into floats (every 32 weights have their own scale) and 10 to unpack. An A78 does two per cycle, so
57 cycles; measured: about 59. MNN's format has one scale per 128 weights, about 82 instructions for the same work: 1.4 times less.
Coarser scales cost accuracy, and we had [decided against that](2026-12-25_prompt_speed.md). So the speed had to come from more cores.

## What changed

- **Helpers.** From 16 new tokens on, up to four slower cores join, but only while two other cores stay free for the app's screen and the system.
  One token at a time (writing) still runs on the fast cores alone: it is limited by memory, and small cores hold it up.
- **Dealing by speed.** Each core takes a share of half of what is left, in proportion to its speed. A small core gets small pieces, and
  smaller ones towards the end, so the fast ones do not wait for it.
- **Sleeping helpers stay asleep.** At first every small job woke them, which cost 4-7% of the writing speed. Now only a prompt wakes them.

It is part of `adapt_cpus`, which the app and the library use. `--helpers N` in `tikau_run` and `tikau_bench` sets the number, 0 turns it off.

## Prompt speed, without and with four helpers

Prompt of 256 tokens, 2 rounds in turns, tok/s:

| Model | Without | With 4 helpers | |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 60.0, 56.4 | 86.6, 82.8 | +46% |
| Qwen2.5-1.5B Q4_0 | 40.9, 40.6 | 59.7, 59.6 | +46% |
| Qwen2.5-0.5B Q4_K_M | 129, 130 | 176, 169 | +33% |
| Gemma-3-1B Q4_K_M | 67.6, 67.4 | 84.2, 85.5 | +26% |

Two helpers instead of four: +17% (Llama). Writing: 12.80 and 12.73 tok/s without, 12.81 and 12.79 with (Llama); 24.4 and 24.0 against 23.3
and 24.1 (Qwen 0.5B).

**Longer use:** Llama, prompts of 1,024 tokens for more than three minutes without a break:

| | Prompt speed, start to end | Battery |
|---|---|---|
| With helpers, 6 prompts | 62.2, 61.6, 62.6, 62.7, 62.8, 61.7 | 41 -> 42 C |
| Without, 5 prompts, right afterwards | 43.0, 43.1, 42.6, 42.9, 43.0 | 42 C |

**Memory:** peak private memory with a 512-token prompt in one piece 100.2 -> 100.6 MB (Llama), 77.8 -> 78.8 MB (Gemma).

**Same results:** the logits of a 158-token prompt have the same checksum with 0 and 4 helpers (Llama, Gemma, Qwen 1.5B). All 88,194 checks pass
on the PC, and the thread tests pass on the phone.

## Against llama.cpp and MNN, with the cores each one likes best

`scripts/bench/cores_phone.sh`: Qwen2.5-1.5B in 4 bits, prompt of 512, 32 written tokens, four rounds, every second one backwards
([csv](2026-12-25_prompt_cores.csv)). Medians (range):

| Engine | Cores | Prompt, tok/s | Writing, tok/s |
|---|---|---|---|
| **TikauRT, as it runs by itself** | 2 fast + 4 small for the prompt, 2 fast for writing | **52.6** (52.3-52.7) | 10.7 (10.2-10.8) |
| TikauRT, no helpers | 2 fast | 35.2 (35.0-35.4) | 10.7 (10.7-10.8) |
| MNN 3.6.2, file mapped | 2 fast + 4 small | 49.7 (48.4-50.4) | 10.1 (9.0-10.5) |
| MNN 3.6.2, file mapped | 2 fast | 48.2 (47.9-48.4) | 11.5 (11.2-11.5) |
| llama.cpp | 2 fast + 4 small | 44.5 (41.3-45.2) | 11.3 (11.1-11.5) |

- **Prompts:** TikauRT is 6% ahead of MNN's best setting and 18% ahead of llama.cpp's. MNN hardly gains from the small cores (+3%).
- **Writing:** MNN on 2 cores is 7% faster than TikauRT, llama.cpp on 6 cores 5%.
- An earlier run of two rounds also had 4 cores (2 fast, 2 small): MNN 43.0 and 44.8, llama.cpp 38.5 and 38.0, both slower than with 6. The other
  numbers were the same within 3%.
- One model, one phone, one session. The 4-bit formats differ: MNN's has coarser scales.

## In the app

- Chat test with 6 kills each, Llama and Gemma: the same answers as without kills.
- **In the background**, without a foreground service, Android leaves the app only the six small cores (0-5). The governor then uses two of them
  and adds no helpers. A question of 485 tokens, Home pressed after one second, app with helpers and without in turns: prompt 15.6 and 15.5 tok/s
  with, 11.1 and 13.6 without (the difference comes at least partly from the first second on screen); writing 3.3-3.4 with both. So helpers do no
  harm there. (The test app uses two threads at most; an app with the library writes 7.5-8.2 tok/s there, see
  [this test](2026-12-25_background_answer.md).) With a foreground service, where one fast core stays, it was not measured again.

## Tried and left out

- **Unpacking Q4_K weights once per chunk** instead of once per 8 tokens. In `tikau_kbench` (128 tokens, 512 KB chunks) an A78 gets 4-7%
  faster and an A55 0-4% slower; smaller chunks are worse for wide matrices. In the whole model, prompt of 256, 3 rounds in turns:

  | | Before | Unpacked once | |
  |---|---|---|---|
  | Llama, 4 helpers | 73.5, 74.6, 74.3 | 72.6, 70.9, 72.3 | -3% |
  | Llama, no helpers | 50.0, 51.2, 51.1 | 51.7, 52.1, 51.5 | +1% |
  | Qwen 1.5B Q4_K_M, 4 helpers | 55.4, 54.8, 56.0 | 53.3, 52.4, 53.9 | -4% |
  | Qwen 1.5B Q4_K_M, no helpers | 37.8, 37.8, 37.8 | 36.0, 37.4, 38.4 | -1% |

- **Compiling the kernels for the A55:** no difference. They already reach 85-90% of what an A55 can do.

## Battery

Measured later the same day, off the cable: [16% less battery for the same text](2026-12-25_prompt_energy.md) with the screen on, because it is
over sooner. The reading itself costs about the same.

## Not measured

- **Other phones.** How much helpers bring depends on how fast the small cores are.
