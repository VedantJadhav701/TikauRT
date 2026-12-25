# 50 stress runs and three 30-minute chats in the app (2026-12-23/24)

Is a chat ever lost? `scripts/phone/stress_app.sh`, the test app on a Moto G54, plugged in, run overnight.

## Stress: 60 kills, no answer lost

Each run asks for a 450-token answer (Llama-3.2-1B or Gemma-3-1B, one of three questions), disturbs it at a random moment,
opens the app again with the same request if it died, and compares the finished text with that of an undisturbed run.

| Disturbance | Runs | App died in | Same text |
|---|---|---|---|
| App in the background, memory filled until Android kills it | 20 | 20 | **20** |
| App on screen, memory filled | 10 | 10 | **10** |
| SIGKILL at a random moment, every other run twice | 20 | 20 (30 kills) | **20** |

Android recorded the 30 deaths of the first two rows as `LOW_MEMORY`. Every run: [csv](2026-12-24_app_stress.csv).

## Android also kills the app on screen

In all ten "on screen" runs Android killed the app with importance 100 (in the foreground). The last reading before that showed
1437 to 2215 MB available. This corrects [our earlier assumption](2026-12-23_memory_rule.md) that an app in use is safe.

**The memory rule did not act in a single run**: its first level, Tight, starts under 968 MB available, and the app was dead long
before. As it stands, the rule does nothing against this. What saved the answers was the regular saving.

**Explained the same night:** `mie_memhog` runs from `adb shell`, where Android cannot kill it, so Android killed everything else and
finally our app. When an ordinary background app takes the memory, Android kills that one, and our app on screen lived in 7 of 7 runs
([results](2026-12-24_front_kill.md)).

## Three 30-minute chats

Questions back to back in one process, 300 tokens each, every fourth with a trip to the home screen in the middle of the answer.

| Model | Answers | Same answer to the same question | Writing, first -> last 10 min (without home trips) | Anonymous memory |
|---|---|---|---|---|
| Llama-3.2-1B | 65 | 65 | 12.1 -> 11.9 tok/s | 89-120 MB |
| Gemma-3-1B | 63 | 63 | 11.6 -> 11.5 | 74-112 MB |
| Qwen2.5-0.5B | 116 | 116 | 23.2 -> 23.4 | 74-106 MB |

No crash and no restart. Memory climbs and falls back every dozen answers to about the same low point, so no leak shows.
Battery up to 43 C. Every answer: [csv](2026-12-24_app_chats.csv).

## What this does not show

- The app has no chat history: each question starts afresh, so this is not one 30-minute conversation.
- Answers stayed under 512 positions, so that the text had to be identical. Kills in long texts were checked once each for Llama
  (1500 tokens, in the app) and Gemma (1800, command line).
- A phone with 12 GB. On 4 GB everything here is tighter.
