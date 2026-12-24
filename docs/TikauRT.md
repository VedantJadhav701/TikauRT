# TikauRT

**The phone inference engine that does not lose your chat**

TikauRT runs AI language models on an ordinary Android phone, without internet. We wrote the engine ourselves in C++, without outside libraries. Its name comes from the Hindi word *tikau*, durable, and that is the aim: a chat that keeps going when the phone is hot, busy or short of memory.

On our test phone, a mid-range Moto G54, it **writes as fast as llama.cpp**, the best-known engine of this kind, while using **11 to 28 times less private memory**. In 50 stress runs the app was killed 60 times, and **no answer was lost**.

|   |   |   |
|---|---|---|
| **32 MB** | private memory, against 913 MB with llama.cpp | Llama 3.2 1B, 20-minute test |
| **50 of 50** | answers finished with the right text | after 60 kills of the app |
| **0.04 s** | to bring back a long chat, instead of 29.5 s | 1,176 tokens, Llama 3.2 1B |
| **1.7×** | llama.cpp's speed at reading prompts | Gemma 3 1B and Qwen 2.5 0.5B only |

*Private memory* is memory Android cannot take back without closing the app. The model file itself (about 800 MB) also sits in memory with both engines, but Android can drop it and read it again.

## What we can claim

Each claim holds for the conditions beside it. Quote both together. All of it was measured on one phone.

| Claim | What we measured | Conditions |
|---|---|---|
| **Writes as fast as llama.cpp, with 11 to 28 times less private memory** | Typical round 11.6 tok/s for both; 32 against 913 MB. With Qwen 2.5 1.5B: 95 against 1,031 MB | llama.cpp with default settings, 2 threads. [20-minute test](../bench/results/2026-12-24_compare_sustained.md), [memory](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md) |
| **Never lost an answer in our stress test** | 50 runs, 60 kills (30 by Android for lack of memory, 30 forced by us). Every answer finished with exactly the same text | Llama 3.2 1B and Gemma 3 1B, 450-token answers. [Stress test](../bench/results/2026-12-24_app_stress.md) |
| **Brings a long chat back in under 50 ms** | 41 to 44 ms from the saved file; reading the text again took 29.5 s | The file was probably still in the phone's memory; from flash it may take longer. [Saved chats](../bench/results/2026-12-23_session_file.md) |
| **Reads prompts about 1.7 times as fast as llama.cpp on some models** | Gemma 3 1B: 1.66 to 1.79 times. Qwen 2.5 0.5B: 1.69 to 1.74 times | Only model files using a format (Q5_0) that the llama.cpp version we tested does not speed up. [Gemma](../bench/results/2026-12-15_llama3.2_gemma3_1b.md), [Qwen](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md) |
| **Twice as fast in the background as without our core control** | Writing 7.35 to 15.5 tok/s, prompts 26.7 to 51.0 | TikauRT with and without its CPU governor, Qwen 2.5 0.5B. Other engines not tested. [CPU governor](../bench/results/2026-12-16_cpu_governor.md) |
| **Loses less accuracy to speed shortcuts than llama.cpp** | 0.16% against 1.31%, and 0.76% against 1.68% (perplexity above the exact calculation) | Qwen 2.5 1.5B in two formats, 5,100 tokens of one test text. [Quality](../bench/results/2026-12-15_quality_perplexity.md) |
| **Writing speed holds for 20 minutes on battery** | 12.79 tok/s at the start, 12.78 at the end. Prompt speed fell 7% when the phone lowered its clock | Llama 3.2 1B, app on screen, one run. [Battery test](../bench/results/2026-12-23_app_battery_llama1b.md) |
| **Follow-up questions are read in about half a second** | The fourth question of a chat was read in 0.4 s, against 2.7 s for reading the whole chat again (Llama 3.2 1B) | A short chat of four questions, engine from the command line. Other engines can keep a chat too; not compared. [Chat memory](../bench/results/2026-12-24_chat_memory.md) |
| **Answers as JSON always have the asked form** | All 64 answers in two forms could be read. Writing: 11.8 tok/s, against 12.2 without a form (Llama 3.2 1B, not the same texts) | Three models; answers that reach their length limit are cut off. The form is certain, the content is not. [JSON](../bench/results/2026-12-24_json_download_documents.md) |

## Where others are ahead

- **llama.cpp reads prompts faster on our main models:** by 3 to 4% in the 20-minute test, and TikauRT reached 85 to 89% of its speed with 512-token prompts on Llama 3.2 1B and Qwen 2.5 1.5B.
- **MNN, Alibaba's engine, looks faster than both.** In a separate run with Qwen 2.5 1.5B it read prompts at 46.4 tok/s and wrote at 10.7; TikauRT reached 25.9 and 10.2. With its model file mapped, MNN's private memory was 101 MB, about the same as our 95. The two never ran side by side and use different 4-bit formats, so this needs a proper test. [Engine comparison](../bench/results/2026-12-15_engine_comparison_qwen1.5b.md).
- **Others do far more.** They run many more models, and on graphics chips. TikauRT runs three model families, on the CPU only.
- **Saving a chat is not unique.** llama.cpp also has functions to save its state. We have not tested how other engines or their apps recover from a kill, so we do not say that they lose chats.

## The measurements

### Private memory

![Peak private memory by engine, Qwen 2.5 1.5B](img/tikaurt_memory.svg)

*Peak private memory with Qwen 2.5 1.5B. TikauRT and MNN (with the file mapped) are level; llama.cpp's default needs 11 times as much.*

| Engine | Format | Peak private memory |
|---|---|---|
| TikauRT | 4-bit | 95 MB |
| MNN, file mapped | 4-bit | 101 MB |
| llama.cpp, no rearranging | 4-bit | 126 MB |
| LiteRT-LM | 8-bit | 435 MB |
| MNN, default | 4-bit | 893–1,006 MB |
| llama.cpp, default | 4-bit | 1,031 MB |

### Speed against llama.cpp

![Speed compared with llama.cpp, by model: reading the prompt and writing](img/tikaurt_ratio.svg)

*Speed as a share of llama.cpp's, 512-token prompts and 128 written tokens. TikauRT is clearly ahead on two models at reading prompts, behind on the others, and about level at writing.*

| Model | Format | Reading the prompt | Writing |
|---|---|---|---|
| Gemma 3 1B | Q4_K_M | 166–179% | 104–108% |
| Qwen 2.5 0.5B | Q4_K_M | 169–174% | 106–114% |
| Qwen 2.5 1.5B | Q4_0 | 89% | 98–104% |
| Llama 3.2 1B | Q4_K_M | 86–89% | 96–101% |
| Qwen 2.5 1.5B | Q4_K_M | 85–88% | 84–124% |

### Twenty minutes of constant load

![Speed over 20 minutes of constant load: TikauRT and llama.cpp](img/tikaurt_sustained.svg)

*Llama 3.2 1B, 128-token prompts and 128 written tokens, back to back. The curves are the best-matched pair of the four runs: neither had a cooling break. Neither engine fades, and the phone kept its fast cores at 1.63 GHz of 2.2 for both.*

| Run | Engine | Writing, median | Prompt, median | Private memory |
|---|---|---|---|---|
| 1 | TikauRT | 11.62 tok/s | 43.9 tok/s | 32 MB |
| 2 | llama.cpp | 11.57 tok/s | 45.6 tok/s | 913 MB |
| 3 | llama.cpp | 11.61 tok/s | 45.5 tok/s | 913 MB |
| 4 | TikauRT | 11.63 tok/s | 44.1 tok/s | 32 MB |

### In the background

![Speed with the app in the background, with and without the CPU governor](img/tikaurt_background.svg)

*When the user leaves the app, Android takes one of the two fast cores away without telling the app. TikauRT notices and moves its work. Qwen 2.5 0.5B.*

|   | Without the CPU governor | With it |
|---|---|---|
| Writing | 7.35 tok/s | 15.5 tok/s |
| Reading the prompt | 26.7 tok/s | 51.0 tok/s |

### Accuracy

![Accuracy lost to speed shortcuts, by engine](img/tikaurt_quality.svg)

*How much worse the model predicts a test text than with exact arithmetic (perplexity; lower is better). Qwen 2.5 1.5B.*

| Model format | TikauRT | llama.cpp |
|---|---|---|
| Q4_0 | +0.16% | +1.31% |
| Q4_K_M | +0.76% | +1.68% |

### Reliability

| Test | Runs | Result |
|---|---|---|
| App in the background, memory filled until Android kills it | 20 | 20 answers finished, same text |
| App on screen, memory filled by a tool that Android cannot close | 10 | App killed each time; 10 answers finished, same text |
| App killed directly at a random moment, every other run twice | 20 | 20 answers finished, same text |
| App on screen, memory filled by an ordinary background app | 7 | App stayed alive in all 7; Android closed the other app |
| Three 30-minute chats, one per model | 244 answers | All as expected, no crash, no slow-down |

Details: [stress runs and chats](../bench/results/2026-12-24_app_stress.md), [app on screen](../bench/results/2026-12-24_front_kill.md).

## Architecture

![TikauRT architecture: app, C++ engine with a reliability layer, model file, phone and saved chat](img/tikaurt_architecture.svg)

*The parts of TikauRT. The left side makes the text; the reliability layer on the right keeps it going.*

| Part | What it does | Code |
|---|---|---|
| Tokenizer | Splits text into the model's tokens. Matches Hugging Face on 20 of 20 tricky test strings | `tokenizer.cpp` |
| Answer writer | Produces the answer, saves as it goes, continues after a kill | `resumable.cpp` |
| Prompt lookup | Guesses phrases that already occurred and checks several tokens at once. Same text, 30 to 62% faster in three tasks that repeat their input | `lookup.cpp` |
| Word choice | The most likely word, or a random one among the likely, which a kill does not change. Can be held to a JSON form | `sampler.cpp`, `json_schema.cpp` |
| Chat | Puts a question behind the chat so far, so that only the new part is read; leaves out the oldest turns when it gets too long | `chat.cpp` |
| Model layers, chat memory | The transformer itself and its KV cache, with a limit that can shrink while it runs | `model.cpp` |
| Fast and exact kernels | The arithmetic. The fast ones give the same bits on phone and PC | `kernels_neon.cpp`, `kernels_fast.cpp`, `kernels_ref.cpp` |
| Thread pool | Shares the work between cores. The number of threads never changes the text | `threadpool.cpp` |
| CPU governor | Notices when Android takes a core away or another app keeps it busy, and re-plans | `cpu_governor.cpp` |
| Clock monitor | Reads the cores' real speed, because Android reported no heat while the phone slowed down | `clock_monitor.cpp` |
| Memory governor | Frees memory in steps when the phone runs short | `memory_governor.cpp` |
| Session file | The saved chat, with checksums against half-written saves | `session_file.cpp` |
| Android library | What an app uses: chats, model download that goes on after interruptions, questions about a document. 0.5 MB | `android/mie` |

### How one token is made

![How one token is made: tokens go through the model layers, the most likely next token is added and the loop repeats](img/tikaurt_token_path.svg)

*The loop behind every answer.*

### Why it needs so little private memory

![Why private memory is low: llama.cpp's default makes a private copy of the weights, TikauRT uses the packed file directly](img/tikaurt_model_file.svg)

*llama.cpp rearranges the weights into a private copy when it loads a model. TikauRT does that once, beforehand, and stores the result.*

### How an answer survives a kill

![How an answer survives a kill: the chat is saved while it grows and read back when the app is opened again](img/tikaurt_survive.svg)

*The chat is on flash before Android kills the app, so there is something to go on with.*

## How we know it is right

- **Checked against Hugging Face**, the usual reference: same text for SmolLM2 and Qwen 2.5 0.5B. For Llama 3.2 and Gemma 3 the check used their first layers, because the full reference did not fit in our PC's memory.
- **Phone and PC give identical text**, token by token, for Llama 3.2 1B and Gemma 3 1B in the latest test.
- **69,106 automatic checks** passed on the PC with the latest engine change. A smaller set runs on GitHub's servers after every change.

## What is missing

- **One phone.** Everything was measured on a Moto G54 with 12 GB of memory. A 4 GB phone, the kind TikauRT is meant for, has not been tested.
- **The memory governor is unproven in real use.** On this phone Android always acted before it had to.
- **The library is not published yet,** and nobody outside has built an app with it.
- **Small models make mistakes.** Models of this size give wrong answers, also about a document they were given.
- **Background kills still happen.** An app cannot forbid Android to close it. TikauRT makes sure the answer goes on afterwards.

## How we measured

Moto G54 5G (Dimensity 7020: two Cortex-A78 and six Cortex-A55 cores), 12 GB of memory, Android 15. TikauRT and llama.cpp (version cc08aba) ran the same model, with 2 threads on the two fast cores. For TikauRT the file was packed beforehand, which changes only the order of the bytes. llama.cpp's 1,031 MB with Qwen comes from a run with 4 threads, which changes private memory very little. Speeds move by 5 to 10% with the phone's temperature. Every run, with its raw data, is in [bench/results](../bench/results/). Speeds are in tokens per second (tok/s); a token is a word or part of one.

As of 24 December 2026. This page is made by `tools/make_overview.py`; change the text there, not here.
