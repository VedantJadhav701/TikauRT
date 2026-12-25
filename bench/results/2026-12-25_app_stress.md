# The stress test again, with the new prompt code (2026-12-25)

The same test as [the night before](2026-12-24_app_stress.md), because the way prompts are read has changed since then
([prompt speed](2026-12-25_prompt_speed.md)). `scripts/phone/stress_app.sh start 50 10`, Moto G54, plugged in, 35-37 C. The app was built from the
state of 01:22, before the change to document questions, which this test does not touch.

## 50 runs, no answer lost

| Disturbance | Runs | App died in | Same text as undisturbed |
|---|---|---|---|
| App in the background, memory filled until Android kills it | 20 | 20 | **20** |
| App on screen, memory filled by a tool that Android cannot close | 10 | 10 | **10** |
| SIGKILL at a random moment, every other run twice | 20 | 20 (30 kills) | **20** |

Android recorded 60 deaths, 30 `LOW_MEMORY` and 30 `SIGNALED`. In run 27 the script had to open the app a second time after the kill;
Android recorded no second death, and its event log no longer reached back that far, so we do not know why. The answer was finished with the
right text. Every run: [csv](2026-12-25_app_stress.csv).

Both nights together: 100 runs, 120 recorded kills, 100 answers with the right text.

As before, the memory rule for an app in use did not act in any run: Android was faster.

## Three 10-minute chats

Questions back to back in one process, 300 tokens each, every fourth with a trip to the home screen. Medians without those trips.

| Model | Answers | Same answer to the same question | Writing, first / second half | Prompt | Anonymous memory |
|---|---|---|---|---|---|
| Llama-3.2-1B | 22 | 22 | 12.3 / 12.3 tok/s | 47 tok/s | 102-135 MB |
| Gemma-3-1B | 22 | 22 | 12.0 / 12.0 | 47 | 93-121 MB |
| Qwen2.5-0.5B | 41 | 41 | 24.4 / 25.1 | 85 | 85-120 MB |

No crash, no slowdown. Ten minutes are too short to rule out a slow leak; the 30-minute chats of the night before showed none.
Every answer: [csv](2026-12-25_app_chats.csv).

## Where the extra memory comes from

The app's anonymous memory is 9 to 19 MB higher than the night before (89-120, 74-112 and 74-106 MB). The new prompt code keeps a second,
rearranged copy of its input, so we measured the engine alone, with the code from before and after that change: `mie_bench`, 2 threads,
FP16 cache, 64 written tokens, highest `RssAnon`, one run each.

| Model, prompt | Before | After | Prompt speed |
|---|---|---|---|
| Llama-3.2-1B, 128 tokens | 32 MB | 33 MB | 55.6 -> 61.5 tok/s |
| Llama-3.2-1B, 512 | 93 | 97 | 49.3 -> 57.0 |
| Gemma-3-1B, 128 | 23 | 26 | 56.5 -> 67.5 |
| Gemma-3-1B, 512 | 70 | 75 | 52.9 -> 66.9 |
| Qwen2.5-0.5B, 128 | 19 | 21 | 112.7 -> 131.8 |
| Qwen2.5-0.5B, 512 | 50 | 54 | 100.5 -> 121.8 |

So the engine needs 1 to 5 MB more, for prompts read 11 to 26% faster. The rest is not explained by this change; the app itself
also changed that day (chat memory, new screens). Found later the same day: it was the old messages on the chat screen
([app memory](2026-12-25_app_memory.md)).

## What this does not show

The same limits as before: each question starts afresh, answers stay under 512 positions, and the phone has 12 GB.
