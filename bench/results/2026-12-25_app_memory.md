# Where the app's extra memory came from: old messages on screen (2026-12-25)

In [last night's stress test](2026-12-25_app_stress.md) the test app needed 9 to 19 MB more anonymous memory than the night before, and the
new prompt code explained only 1 to 5 MB. The app's log had the rest of the answer: the engine's own buffers were the same as before, the extra
was there right after loading, and it grew with the number of answers in the chat. The new chat screen built a view for every message, up to
40, also for those far above the visible part, and built all of them again for every question.

Now the newest 6 questions with their answers are on screen, and a button brings back 12 earlier ones at a time. What the model sees of the chat is
not changed.

Moto G54, anonymous memory + swap (`RssAnon` + `VmSwap`). The 40 answers are those of the stress test, about 1,500 characters each.

| App without a model | Before | After |
|---|---|---|
| Empty chat | 53 MB | 53-54 MB |
| 8 long answers | 57-58 | 57 |
| 40 long answers | **69** | **57** |

Three rounds before, two after, with no more than 1 MB between rounds.

| Llama-3.2-1B, after each of four short answers | Before | After |
|---|---|---|
| Empty chat, anonymous | 73-77 MB | 73-78 MB |
| 40 long answers, anonymous | **94-123** | **83-90** |
| Swap | 20-23 | 22-23 |

One run each, the same text in all four. A chat test with 6 kills each for Llama-3.2-1B and Gemma-3-1B gave the same answers as without kills.

## What this does not show

- Someone who opens all 40 earlier messages pays for them again, until the next question.
- With a long chat the app still needs about 10 MB more than with an empty one: six long answers are on screen.
- The night-long test has not been repeated with this change.
