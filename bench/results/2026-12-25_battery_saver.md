# Android's battery saver (2026-12-25)

Does battery saver slow the engine down, or break an answer that is being written? Moto G54 (Android 15), test app, 2 threads,
battery 82-85%, 37 C. `scripts/phone/battery_saver_test.sh`; Android was told that the phone is unplugged (`dumpsys battery unplug`), because
battery saver does not work while charging. The cable stayed in, so this says nothing about how much battery is saved.

## On screen: no difference

Llama-3.2-1B Q4_K_M, two minutes each, in turns; medians of 16-17 rounds of 128 prompt and 64 written tokens
([csv](2026-12-25_battery_saver.csv)).

| Pair | Saver off: writing / prompt, tok/s | Saver on: writing / prompt, tok/s |
|---|---|---|
| 1 | 12.89 / 56.3 | 12.95 / 56.2 |
| 2 | 12.92 / 55.7 | 12.97 / 56.5 |
| 3 | 12.99 / 56.0 | 12.21 / 51.3 |

The one slower run had the big cores at 1.65 GHz instead of 1.85. Android moves that limit up and down by itself: two of the runs with the
saver off began at 1.65 GHz as well.

## Switched during an answer: the same text

400 tokens each. The switch came 12 seconds after the start. In all cases the answer was finished in the same process, and the text is the
same as in the undisturbed run.

| | Llama-3.2-1B, tok/s | Gemma-3-1B, tok/s |
|---|---|---|
| Undisturbed, saver off (first run after loading) | 8.2 | 10.4 |
| Saver switched on | 11.5 | 12.0 |
| Saver switched off | 9.8 | 9.9 |

One run each: they show that nothing breaks, not a difference in speed.

## In the background: no difference either

400 tokens each, the app sent to the home screen 12 seconds after the start. In turns, saver off, on, on, off, at 100% and 34-36 C.

| | Saver off, tok/s | Saver on, tok/s |
|---|---|---|
| Llama-3.2-1B | 5.2, 5.1 | 5.2, 5.2 |
| Gemma-3-1B | 5.3, 4.5 | 5.4, 5.4 |

An answer in the background is written at less than half the speed on screen, but that fits what we measured before: Android takes one of the two big cores away
([CPU governor](2026-12-16_cpu_governor.md)), not the saver. (The first session, at 37 C, gave 4.8 and 5.1 with the saver on.) All eight answers were finished in the same process, with the same text.

## What this does not show

- How much battery the saver saves, or whether it closes the app after a longer time in the background: each answer took under 90 seconds.
- Other makers' battery savers. This is Motorola's Android 15; others may be stricter.
