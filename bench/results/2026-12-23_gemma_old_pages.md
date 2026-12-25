# Gemma 3: give back cache pages it can no longer see (2026-12-23)

22 of Gemma 3 1B's 26 layers only look at the last 512 positions. The cache used to keep everything for them anyway. Now
older pages of those layers go back to the system as the text grows (`SessionOptions::old_local`, on by default).

## Result (Moto G54, Gemma 3 1B Q4_K_M, FP16 cache, 1800 positions, 2 threads on the A78s)

`mie_bench -p 0 -n 24 -d 1800 -r 2 -t 2 --cpus 6,7 --kv-f16 --background`, in this order:

| Build | Anonymous memory in use | Peak while running | Writing at 1800 | Battery at the start |
|---|---|---|---|---|
| before | 104 MB | 104 MB | 11.98 ± 0.16 tok/s | 31 C |
| after | **77 MB** | 87 MB | 10.89 ± 0.35 | 33 C |
| after | **77 MB** | 87 MB | 10.84 ± 0.26 | 34 C |
| before | 104 MB | 104 MB | 8.78 ± 1.94 | 35 C |

- **27 MB less**, as calculated, and the gap grows with the text: 22 of every 26 KB of new text no longer stay.
- **Speed: no conclusion.** The old build was both the fastest and the slowest; the phone was warming up and may have been in light
  use. Any difference is smaller than that noise.

## Same text

- 1680-token prompt + 120 tokens: token ids identical before and after the change, also with `--lookup`.
- The same run killed (SIGKILL) after 96 written tokens, with old pages already freed: 1776 positions back in 43 ms, then
  identical text to the end. `scripts/phone/kill_test.sh` passes too, but its text is too short for any page to be freed.
- `scripts/phone/phone_golden.sh`: phone = desktop.
- `test_old_local`: random evals, rewinds, drops, window changes and restarts from file, comparing keeping everything,
  freeing, and overwriting freed values with NaN so that any use of one shows.

## What it costs

- **Going back.** On such a model `Session::rewind` can go back 32 positions from the furthest one evaluated (enough for
  prompt lookup), or to 0. Further back it fails and changes nothing; the caller evaluates the text again. Editing an old
  message in a Gemma chat therefore costs a new prompt pass. Llama and Qwen2 are not affected.
- The session file has a new version; older files are not read and the prompt is evaluated again.
