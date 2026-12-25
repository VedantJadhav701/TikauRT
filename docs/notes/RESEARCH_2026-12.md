# What recent work is worth building here (2026-12-23)

Question: which recent techniques help *this* engine: CPU, mid-range and budget Android, 1-2B models, reliability first?
On the Moto G54 the limits are memory bandwidth when writing, two big cores for prompts, and memory pressure.

How far to trust this: **[read]** = the paper or page itself was read (long ones partly through an extracted summary);
**[search]** = only a search-result summary was seen, so check the source before relying on a number. Numbers for our
phone are our own measurements. This was a targeted search, not a complete survey.

## Build

| # | Technique | Evidence | Why it fits | Status |
|---|---|---|---|---|
| 1 | **Prompt lookup** (n-gram speculative decoding, no draft model) | Original project reports ~2.4x on summarisation and context QA [search] | Our 4-token pass costs 1.6-1.8x one token; almost no extra memory; output unchanged | Built. +30-62% on three copy-heavy tasks, -0.5% on a story ([results](../../bench/results/2026-12-23_lookup.md)) |
| 2 | **Bounded cache with sinks + sliding window** (StreamingLLM, arXiv 2309.17453) | Plain windows break when the first tokens are evicted; keeping them works [search] | Long chats stop growing in memory; the limit can shrink at run time | Built ([results](../../bench/results/2026-12-23_kv_window.md)) |
| 3 | **Survive the background: save the cache to flash, evict in stages** (mzCache, arXiv 2609.01338) | Unrelieved pressure gets the app killed; with plain OS paging it was killed in all ten rounds, one mzCache setting survived the session. zRAM compresses KV by only 0.2-9.3% [read] | This is our reliability pitch. Saved system-prompt and chat caches also avoid re-reading the prompt after a kill | Save, restore and parking built ([results](../../bench/results/2026-12-23_session_file.md)). A real low-memory kill was survived ([results](../../bench/results/2026-12-23_memory_rule.md)); their GPU-overlap part does not apply to us |
| 4 | **Drop out-of-window pages in Gemma 3's local layers** | Follows from the architecture: those layers never read past 512 positions | Lossless; most layers stop growing | Small, after 3 |
| 5 | **8-bit keys, 4-bit values in the cache** (KIVI 2402.02750, KVQuant 2401.18079, TurboQuant) | Keys need more bits than values; 4-bit mostly holds, 2-bit often degrades long-context work. No tests found on 1-3B models [search] | Halves the cache again, but the window already bounds it | Later; needs our own quality test |

## Models to support (Phase 5)

- **Qwen3.5 0.8B / 2B** (Apache 2.0) [read]: 18 of 24 layers use linear attention (Gated DeltaNet) and only 6 keep a
  growing KV cache, so long chats cost far less memory. It also ships one multi-token-prediction layer, a built-in
  guesser for text that prompt lookup cannot help with. Costs us a new layer type. A recurrent state cannot be cut or
  rewound like a KV cache, so the window and lookup need snapshots there. By Qwen's own scores the 0.8B is weak
  (MMLU-Pro 29.7) and the 2B clearly better (55.3).
- **Gemma 4 E2B** (Apache 2.0) [search]: Google's drafter gives "up to 1.5x" on mobile CPUs and can slightly slow
  free-form writing. The published file is 2.58 GB: heavy for budget phones.
- **LFM2.5-1.2B** [search]: small and fast by the maker's numbers, but its licence has a revenue threshold (USD 10M).

## Do not build now

- **NPU backend.** A study of five frameworks found CPUs beat GPU and NPU at writing: Qwen2.5-1.5B on a OnePlus 15,
  CPU 55.7 tok/s, GPU 50.3, NPU 23.0; NPUs win on prompts (1463.7 vs 299.9) (arXiv 2607.05475) [read]. It tested
  Qualcomm flagships only and cooled the phones first to avoid throttling. An NPU backend is per-vendor work.
- **Big draft models / EAGLE-3 / tree drafting.** The phone paper read (Lever, arXiv 2605.16786) targets 4-14B models on
  Snapdragon 8-class phones with CPU + NPU, and gives no CPU-only numbers [read].
- **Lookup-table kernels for 1-2-bit models** (T-MAC 2407.00088, Vec-LUT 2512.06443) [search]. The gains need models
  trained at those bit widths. Revisit if a strong 1-2B ternary model appears.
- **Caches much larger than RAM on flash** (KVSwap, DynaKV) [search]: aimed at much longer contexts than our 2-4k.

## Where we can stand out

The three phone papers read here all used flagship-class Qualcomm phones only, and the CPU/NPU study excluded throttling by
design. Mid-range phones that are warm, busy and short of memory look under-served, and that is what this engine is for.
That is a gap seen in a small sample, not proof that nobody covers it. "Best" has to be shown by measurements against
llama.cpp, MNN and LiteRT-LM on the same phone; llama.cpp and LiteRT-LM both offer speculative decoding, so lookup alone is not
an advantage over them. The advantage to build is the combination: speed that adapts to busy cores, bounded memory, and
recovery after a kill.
