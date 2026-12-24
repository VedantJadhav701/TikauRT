# Quality of long chats after many cuts (2026-12-25)

When a chat no longer fits, the engine cuts the oldest part out of its cache and goes on, instead of reading the rest again. What stays was
computed while the cut part was still there, so it is not exactly what reading again would give. Does that error grow with every cut?

**It does not.** After 20 cuts the models predict the text about as well as after the first few.

## Test

Moto G54, FP16 cache, 2 threads. WikiText-2, 4 chunks of 6,144 tokens, a window of 512 tokens: when it is full, the first 4 tokens and the
newest half stay, so a cut comes every 254 tokens, 23 in each chunk. "Cut" moves the cache (`--window 512 --keep 4`), "read again" empties
it and evaluates the kept text (`--refill`), at the same places. Scored from token 256 on (`--score-from 256`).

Perplexity of cutting, compared with reading again (lower is better; in brackets the standard error, from blocks of 254 tokens):

| | Tokens | Llama-3.2-1B | Gemma-3-1B | Qwen2.5-0.5B |
|---|---|---|---|---|
| After 1 cut | 1,016 | +1.4% (1.0) | **+10.9%** (2.0) | +3.0% (0.8) |
| After 4-6 cuts | 3,048 | +1.3% (1.0) | +3.0% (2.2) | +2.2% (1.5) |
| After 18-22 cuts | 5,080 | +1.2% (0.8) | -1.8% (1.8) | +2.2% (0.9) |
| All 23 cuts | 22,528 | +1.6% (0.4) | +1.0% (1.4) | +1.8% (0.4) |
| Change with each further cut | | -0.01 points (0.06) | -0.43 (0.15) | +0.03 (0.06) |
| Same most likely word | 22,528 | 90% | 81% | 90% |

Per model, chunk and number of cuts: [csv](2026-12-25_long_chats.csv).

- **Llama and Qwen lose 1.6 to 1.8%,** after one cut as after twenty. That fits the 1 to 2% measured [earlier](2026-12-23_kv_window.md) with up
  to 7 cuts.
- **Gemma loses more right after the first cut** and then comes level with reading again. The first cut is only 4 blocks of text, so the
  size of that loss is uncertain; we do not know its cause. This model also predicts plain articles badly (perplexity 29, the others 15), which
  makes all its numbers noisier.
- A word in ten (Gemma: in five) would be another one than after reading again. That is a different answer, not by itself a worse one.

## What this does not say

- The app has a window of 2,048 tokens and cuts at the beginning of a question, never inside one. The small window here gives
  many cuts in little text; with one of 1,024 the loss was [similar](2026-12-23_kv_window.md) (1.7% for Llama).
- Cutting and reading again both forget what was cut out. This compares only the two with each other.

The PC gives the same numbers as the phone, bit for bit (checked on the first 540 scored tokens with Qwen).
