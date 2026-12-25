# Surviving a kill: the session on flash (2026-12-23)

Android kills background apps without warning when memory runs low. The KV cache is then gone, and the whole chat has to be
read again at prompt speed. `SessionFile` (`engine/include/mie/session_file.h`) keeps the cache in a file, and
`ResumableGenerator` (`mie/resumable.h`) uses it to go on with an interrupted answer. Command line: `--state FILE`.

## How

- Append-only log. A save writes only the positions added since the last one, straight from the cache (no extra memory):
  32 KB per token on Llama-3.2-1B with the FP16 cache. By default it saves every 128 prompt tokens and every 32 written ones.
- Every record has a checksum chained to the record before it. Killed in the middle of a save, the file still holds the
  save before it. Slides and rewinds are recorded and replayed, so the restored cache is the saved one bit for bit.
- The caller's own data (token ids, transcript) is in the same record: never newer or older than the cache.
- A file with much dead weight is rewritten beside the old one and renamed over it.
- Another model, cache format or engine version: not used, and replaced at the first save.
- Parking: in the background, save and free the cache; read it back at the next generate.

## Kill test on the phone (Moto G54, Llama-3.2-1B Q4_K_M, `scripts/phone/kill_test.sh`)

A 349-token prompt and 70 written tokens, killed with SIGKILL at several moments and restarted until done.

| Run | Kills | Text |
|---|---|---|
| plain | 2 | identical to the run never killed |
| 300-position window + prompt lookup | 4 | identical |

Four earlier runs (3, 3, 5 and 4 kills, two of them on a phone busy with another job) were identical too.

## Cost (Llama-3.2-1B, FP16 KV)

| Chat | Reading it the first time | Loading it from the file |
|---|---|---|
| 1168 prompt + 8 written tokens, 36.8 MB | 29.5 s | 41-44 ms, then 0.13 s to the next token |

A save took 0.5-2.7 ms on average. The loads came right after the saves, so the file was probably still in the page cache;
after a real low-memory kill it may have to come from flash. In the one tried, a 7 MB session was back in 16 ms.

## Tests (`mie_tests`, also on the phone)

Random restarts with and without a sliding window, for all three cache formats: every logit equals the uninterrupted
run's. File cut at about 70 lengths and 60 single-bit errors: always the last complete save, and generation goes on exactly.

## Limits

- The file holds the conversation in readable form. It is created readable by its owner only; keep it in the app's
  private, not-backed-up storage. It is not encrypted by us.
- Saves survive a killed app. Against power loss, `save(..., durable = true)` also waits for the flash (not measured).
- Flash wear: about 1.6 GB written per 50,000 tokens on Llama-3.2-1B.
- A real low-memory kill of the app was tried once with the fixed app: the answer went on and the text was identical
  ([results](2026-12-23_memory_rule.md)). All other kills here are SIGKILL from the shell.
