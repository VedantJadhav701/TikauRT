# Quality: perplexity of the fast path vs the exact path and llama.cpp

Text: WikiText-2 raw test set (`wiki.test.raw`, from the file llama.cpp's own `scripts/get-wikitext-2.sh`
downloads). Method: llama.cpp's `llama-perplexity`, mirrored by `mie_run perplexity`: 512-token chunks, each
evaluated from an empty cache, only the second half of each chunk scored. First 20 chunks = 5,100 scored tokens,
identical for every engine. Lower is better.

- **exact**: our reference path (FP32 activations, FP64 accumulation) on the desktop. Phone and desktop agree
  bit for bit on our engine, so where a path ran is irrelevant to its numbers.
- **fast**: our int8 fast path on the phone (NEON dotprod, 2 threads).
- **llama.cpp**: `llama-perplexity` cc08aba, built for Android with the same flags as our llama.cpp baseline
  (dotprod, KleidiAI, repack), on the phone, 2 threads, default settings (F16 KV cache).

## Qwen2.5-1.5B-Instruct Q4_0

| Engine | PPL | vs exact |
|---|---|---|
| mie exact | 11.5757 ± 0.4407 | |
| **mie fast** | **11.5937** | **+0.16%** |
| llama.cpp | 11.7275 ± 0.4481 | +1.31% |

Token by token (`scripts/bench/ppl_compare.sh`, exact vs fast): mean NLL difference +0.0016 ± 0.0008 nats/token,
**top-1 prediction identical on 97.9%** of the 5,100 positions.

So 8-bit activations cost almost nothing here, and the fast path is closer to the exact model than llama.cpp.
The likely reason for llama.cpp's extra loss is its F16 KV cache and attention (ours are FP32).

## Qwen2.5-1.5B-Instruct Q4_K_M (bartowski; Q4_K + Q6_K)

| Engine | PPL | vs exact |
|---|---|---|
| mie exact | 11.1771 ± 0.4281 | |
| **mie fast** | **11.2617** | **+0.76%** (top-1 identical on 96.4%) |
| llama.cpp | 11.3653 ± 0.4370 | +1.68% |

The packed K-quant kernels quantize activations with one scale per 256 values (like llama.cpp's Q8_K), so the
8 sub-blocks of a super-block combine in exact integer arithmetic; that is what makes them fast, and it costs
more than the per-32 activations used for Q4_0 (+0.76% vs +0.16%). Still ahead of llama.cpp, which does the same.

## The output layer stays on per-32 activations

One measured case decided this. Running the Q4_0 model's output (vocabulary) layer, which is Q6_K, with per-256
activations changed only that one layer and moved the model from +0.16% to **+0.38%** vs exact (top-1 agreement
97.9% -> 95.3%). Logits are the most sensitive place for activation rounding, so the output layer now always uses
the per-32 activations (unless its type requires per-256). For Q4_K_M this moved the fast path from 11.3027 to
11.2617. With it, the Q4_0 fast path is again bit-identical to the earlier result (same logits md5).

Possible follow-up: per-32 for ffn_down too (its input, after SwiGLU, has the largest outliers), if a model shows
a larger loss; it would cost some prompt speed.

## Raw data

`ppl_raw/`: per-token NLL and top-1 for each run (`chunk position nll top1`), and the exact path's per-process logs
(the exact path ran as 10 processes of 2 chunks each). `q4_0_*` / `q4_k_m_*` per model; `*_ref_part*` exact path,
`*_fast_tok.txt` fast path, `q4_0_fast_output-act256_tok.txt` the output-layer experiment above. Compare with
`scripts/bench/ppl_compare.sh <base files> -- <test files>`.
