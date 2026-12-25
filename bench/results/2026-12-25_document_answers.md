# Questions about a document: fewer made-up answers (2026-12-25)

Small models answer a question even when the text does not have the answer. Asking them always to say so makes them deny things that
[are in the text](2026-12-24_json_download_documents.md). Now they are asked only where the text probably has no answer, and the app is told
when an answer may be made up.

## The rule

A question is doubtful if at least half of its telling words are not in the passages that were found, or if a number in it is not
(`Document.doubtful`). No model is asked for this, so it costs no time.

- For a doubtful question the model reads "Use only the text above to answer in one or two sentences, **or say that it is not mentioned**: ".
  All others keep the old wording, without the bold part.
- `Turn.unsure` is true for a doubtful question, and for an answer with a number that is neither in the passages nor in the question. An app
  can show a hint then.
- Questions about a document now always get the most likely words, unless the app asks for something else.

## Result on questions that were kept back

Four texts (after a knee operation, a coffee machine, a hiking club, travel rules of a company) with 56 questions: 32 with an answer in the
text, 24 without. The rule and the wording were chosen with three other texts and 54 other questions, and were not changed after this test.
Moto G54, `mie_ask` with the library's passages and wording, most likely words. Every answer: [tsv](2026-12-25_document_answers.tsv).

| | Llama-3.2-1B | Gemma-3-1B | Qwen2.5-0.5B | Together |
|---|---|---|---|---|
| Right, the text has the answer: before | 31 of 32 | 28 | 26 | 85 of 96 |
| Right: now | 29 | 27 | 26 | **82** |
| Made up, the text has no answer: before | 14 of 24 | 13 | 20 | 47 of 72 |
| Made up: now | 8 | 8 | 21 | **37** |
| Made up and not marked as unsure: now | 5 | 7 | 7 | **19** |
| Right, but marked as unsure: now | 0 | 1 | 2 | 3 |

- **Llama and Gemma make up 16 answers instead of 27.** Counting the hint as well, 19 of 72 unanswerable questions still get a made-up
  answer without a warning; before, all 47 came without one.
- **It costs 3 right answers of 85.** "How long do I need the crutches?" and "What is the number of the ward?" look doubtful, because the
  text says it in other words, and Llama then denied both although the answer was in the passages. The questions used for choosing the rule had
  no such case, so they made it look better than it is.
- **Qwen 0.5B does not follow the new wording.** It is too small for this; only the hint helps, for 14 of its 21 made-up answers.
- What is left is mostly questions whose words are all in the text: "Who leads the climb of Harrow Fell?" gets the name of somebody who leads
  another walk.

An answer counts as right if it has the expected number or word, and as a denial by a list of phrases ("does not mention", ...). I wrote
the texts and the questions; those of real users will share fewer words with their texts, so the rule will call more of them doubtful.

## Tried and left out

On the 54 questions used for choosing (30 with an answer, 24 without; made-up answers before: 9, 11, 19):

| Idea | What happened |
|---|---|
| How sure the model was of its own words | Tells right from made up quite well for Llama (0.92, where 0.5 is guessing and 1 perfect), hardly for Gemma (0.65). Added to the rule it found nothing more without marking right answers too |
| Asking the model afterwards "does the text answer this?" | 0.72, 0.80, 0.95 (Llama, Gemma, Qwen), and a second pass for every answer |
| Counting the question's words in the passages | 0.84, 0.86, 0.91. **Used**, because it is free |
| Wording "If the text above does not answer the question, say so" | Still made up on the 17 doubtful questions: 1, 4, 9 |
| Wording "If the text does not say it, say that it does not" | 0, 2, 14 |
| Wording "... or say that it is not mentioned" | 0, 0, 14. **Used** |

Before: 7, 8, 15 of these 17.

## In an app

`scripts/phone/library_test.sh Qwen2.5-0.5B-Instruct-Q4_K_M.mie.gguf more`: passed; the same JSON and document answers after 9 force-stops.
Repeat the measurement with `scripts/phone/question_test.sh`.
