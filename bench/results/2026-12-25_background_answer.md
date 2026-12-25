# An answer written in the background, with and without a service (2026-12-25)

The user asks something and leaves the app. How fast is the answer written, and is it finished? Moto G54 (Android 15), the sample app
(shrunk release build of the library, up to 4 threads), Llama 3.2 1B Q4_K_M, screen on, plugged in. `scripts/phone/background_answer_test.sh`;
Home was pressed 3 seconds after the question.

## Speed

150 tokens, about 113 of them in the background, in turns (with, without, without, with), two sessions:

| | Cores Android allows | Tokens per second |
|---|---|---|
| With `AnswerService` (a foreground service of the type `shortService`) | 0-6: one fast core | 9.3, 9.9, 9.1, 9.2 |
| Without | 0-5: small cores only | 8.2, 7.9, 7.5, 7.5 |

About 20% faster with the service. The text was the same in all runs.

## Another app opened in between

400 tokens at most; Home, then the phone's settings were opened and left again. One run each.

| | Finished in the background | |
|---|---|---|
| With the service | yes, 40 seconds after leaving | |
| Without | **no, not after 75 seconds** | Android had frozen the app (importance 900, no CPU time); opened again, it finished the answer with the same text |

This is the reason to have the service, more than the speed. With an answer of 150 tokens the freeze did not come in time: it was finished
after 17 seconds without the service and 13 with it.

## Correction: 3.4 tokens per second

[This morning's result](2026-12-25_prompt_cores.md) of 3.3-3.4 tok/s in the background without a service is from the test app, which uses two threads
at most. The library uses up to four, and on small cores only that makes 7.5-8.2. The library guide said "about a third of the speed"; that was wrong
for apps with the library.

## Not tested

- The end of the 3 minutes that Android gives such a service. No answer was that long.
- The screen off, and the phone on battery: it may go to sleep then.
- What four small cores cost in battery, compared with one fast core.
- Other phones.
