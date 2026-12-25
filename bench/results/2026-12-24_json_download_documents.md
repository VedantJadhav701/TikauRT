# JSON answers, model download, questions about a document (2026-12-24)

Moto G54 (Android 15), 2 threads on the A78 cores unless it says PC. Phone warm (39-41 C) and plugged in: speeds are only for comparison
within a table.

## Answers in a JSON form

Two schemas (a person: name, city or null, age or null, up to 5 languages; a message: one of three moods, urgent yes/no, a reason of up to
120 characters), three questions each in one chat.

- PC, Qwen2.5-0.5B, Llama-3.2-1B, Gemma-3-1B, each plain, with prompt lookup and with temperature 0.6: 52 of 52 answers parse and have the
  asked fields and types. (Two more were not written: those runs hit the time limit. The PC only has the slow reference path.)
- With and without prompt lookup: the same text wherever both runs ended.
- G54, Llama and Gemma: 12 of 12.
- Without a schema, the same questions gave JSON inside other text, and values outside the three asked ("frustrated").
- The content is not guaranteed: Llama gave Dr. Mei Tanaka "Japanese, English", which the text does not say; Qwen gave age 0 for "not said".

| Llama-3.2-1B, person | tokens | writing |
|---|---|---|
| with schema | 100 | 11.8 tok/s |
| without | 230 | 12.2 tok/s |

Not the same texts, so this is only roughly the cost of the check. Unit tests: lists of texts that fit and do not fit for 19 schemas,
random texts read back as JSON, and on a small model the same answer written plainly, with lookup, restarted every few tokens, and
restored from the session file.

## Model download (`scripts/phone/download_test.sh`)

SmolLM2-135M Q8_0 (145 MB) from a server on the PC over USB, through the sample app: all pass.

| Case | Result |
|---|---|
| connection ends every 25 MB | complete after 6 requests |
| server busy (503) | tried again, complete |
| server cannot resume, app force-stopped | starts over, complete |
| one wrong byte | refused, file deleted |
| not there (404) | fails at once |
| 8 force-stops while downloading, checking and converting | complete, model answers; 155 MB sent for 145 MB |

Not tested: https and redirects from the phone. It could not look up any address that evening; the download then tried for a minute and
ended with "Unable to resolve host".

## Questions about a document

Finding passages (BM25, no model), unit test: for 12 questions about a lease the passage with the answer is always among those given, and the first
one alone has it for at least 10.

What to tell the model. The whole text (a lease; a letter about a class trip) with 10 questions it answers and 3 it does not, greedy,
40 tokens. "Answered": the right fact and no denial. The wordings were chosen on the lease; the letter is the check.

| Wording | Lease: Llama | Gemma | Qwen 0.5B | Letter: Llama | Gemma |
|---|---|---|---|---|---|
| A: "Answer the question with this text. If the text does not say it, say that it does not." | 5/10, 3/3 | 7/10, 3/3 | 6/10, 0/3 | 2/10, 3/3 | 5/10, 3/3 |
| B: "Answer with the text above:" | 7/10, 1/3 | 9/10, 3/3 | 7/10, 0/3 | | |
| **C: "Use only the text above to answer in one or two sentences:"** | 9/10, 1/3 | 9/10, 3/3 | 6/10, 0/3 | **9/10, 3/3** | **8/10, 2/3** |
| D: "... Only if the answer is not in it, say that the text does not tell." | 3/10, 3/3 | 2/10, 3/3 | 5/10, 0/3 | | |
| E: C with "or say that it is not mentioned" | 3/10, 3/3 | 4/10, 3/3 | | 3/10, 3/3 | 2/10, 3/3 |
| F: "What does the text say about this question?" | 1/10, 3/3 | 5/10, 2/3 | | 2/10, 3/3 | 2/10, 2/3 |

(second number: of 3 questions without an answer in the text, how often the model did not make one up. F writes long answers, so the
40-token limit counts against it.) Small models take a hint that the answer may be missing as a reason to say so. C is used.
In the app, where the library picks the passages, Llama with C on nine of the lease questions: 5 of 7 right (it denied the dog rule and the
heating cost), and it made up an answer for both questions without one.
13 questions a text is few: differences of one or two mean nothing, those between A, D, E and C do.
