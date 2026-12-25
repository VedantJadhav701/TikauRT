# Chat memory: the next question reads only what is new (2026-12-24)

Until now every question was answered on its own. Now the model sees the chat so far. `mie/chat.h` turns the conversation into the
prompt of the next answer and finds how much of it the session still holds; `ResumableGenerator` evaluates the rest. The session file
is the same as before, so a chat that was closed or killed goes on without being read again.

Checked on the PC and on the Moto G54, there also in the app with kills.

## On the Moto G54

Same four questions as below, command line, 2 A78 threads, FP16 cache: the text is the same with and without `--reread`.

| Time to read question 2 / 3 / 4 | With chat memory | Whole chat again |
|---|---|---|
| Llama-3.2-1B | 0.38 / 0.35 / 0.44 s | 1.41 / 2.06 / 2.66 s |
| Gemma-3-1B | 0.50 / 0.47 / 0.57 s | 1.48 / 2.41 / 3.26 s |

**Kills in the app** (`scripts/phone/chat_test.sh`): four questions as one chat, with random wording (temperature 0.7 and penalty 1.1 for Llama, 0.6
and none for Gemma, fixed seeds), once undisturbed and once with SIGKILL while reading and while writing. Llama: 6 kills, same four
answers. Gemma: 6 kills, same four answers. Repeated after the engine code moved into the library, both at 0.6 without penalty: Llama 6 kills,
Qwen2.5-0.5B 8 kills, same answers.

**A chat longer than the context** (app, Llama-3.2-1B, context 2048): a text of 1468 tokens with a question, a follow-up (14 tokens read,
1508 kept), a second text of 567 tokens, which pushed the first one out, and a follow-up to that (17 read, 677 kept). All four answers fit
their text. Private memory after each: 133, 137, 112, 120 MB, so up to 137 MB with a nearly full cache; 87 MB (Llama) and 82 MB (Gemma) after
the short chat. The phone was warm from an hour of tests (battery 40 °C) and charging, so no speeds from this run.

## On the PC

Speeds are left out: they are from the PC's portable kernels under load and say nothing about a phone.

## Same text as reading everything again

`mie_run chat <model> <questions> 24 -t 3 --kv-f16`, once as it is and once with `--reread` (the whole chat from an empty cache for
every question). Four questions: "My name is Asha and I live in Pune. I have a dog called Bruno." / "What is my dog's name?" / "In which
city do I live?" / "What is my name? Answer in one word."

| Model | Answers | Tokens read for question 1, 2, 3, 4 | With `--reread` |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | identical; Bruno, Pune, Asha | 26, 16, 16, 20 | 26, 64, 88, 132 |
| Gemma-3-1B Q4_K_M | identical; Bruno, Pune, Asha | 26, 18, 17, 19 | 26, 68, 109, 140 |
| Llama-3.2-1B Q4_K_M | identical; Bruno, Pune, Asha | 28, 17, 16, 19 | 28, 69, 98, 126 |

Unit test `chat` (tiny Llama and Gemma 3 models, 14 turns, contexts of 1000 and 330): the tokens are those of a fresh read as long as
nothing is left out, and those of an undisturbed run when the process is "killed" at random points (while reading, while writing), after
parking, and after a speed test in between.

## Longer than the context

The oldest turns are left out, always whole ones, until the question and the longest answer asked for fit. They are cut out of the cache
(`Session::drop`), nothing is read again. What stays was computed with the old turns in view, so the text is close to, not the same as,
that of a fresh read.

The first version cut from position 0. Qwen has no BOS token, so this removed the first token of all, and the answers fell apart at
once ("They are are are are ..."). Models put much of their attention on the first token, whatever it is. All turns start with the same
marker, so the cut now goes from behind the first marker to behind the next one: same text, first token kept.

Qwen2.5-0.5B, 8 questions, context of 180 tokens (32 for the answer), from the first cut on:

| Question | Cut version 1 | Now | `--reread` | Tokens read now / `--reread` |
|---|---|---|---|---|
| What is 5 plus 7? | "Here are five fruits: 1. Apple 2. Apple 2. Apple ..." | 5 plus 7 equals 12. | The answer to 5 plus 7 is 12. | 17 / 127 |
| Add 10 to that. | "They are are are are ..." | 10 plus 10 equals 20. | The answer to 10 plus 10 is 20. | 16 / 125 |
| What was my last question about? | "They are are are are ..." | ... about the size of animals. | ... about the size of animals. | 16 / 134 |

(The wrong sum is the model's own: it makes the same mistake when it reads everything.) One short chat with one model: not a measure of
quality. A perplexity-like comparison over many cuts is still to do.

## Limits

- Changing the model or the cache format in the middle of a chat means reading the chat again once.
- If the memory rule had to shrink the cache in the middle of a chat, a later cut may need a full read too.
- In the test app, an answer that was interrupted and not continued is left out of the chat. The library (`docs/LIBRARY.md`) keeps it as far
  as it was saved.
- Gemma 3 can step back at most 32 tokens. Asking something else instead of continuing an interrupted answer reads the chat again.
