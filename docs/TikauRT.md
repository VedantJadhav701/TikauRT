# TikauRT

**The phone inference engine that does not lose your chat**

Made from scratch by **[Vedant Jadhav](https://vedantjadhav-ai.vercel.app)**.

TikauRT runs AI language models on an ordinary Android phone, without internet. We wrote the engine ourselves in C++, without outside libraries. Its name comes from the Hindi word *tikau*, durable, and that is the aim: a chat that keeps going when the phone is hot, busy or short of memory.

On our test phone, a mid-range Moto G54, it **writes as fast as llama.cpp**, the best-known engine of this kind, while using **11 to 28 times less private memory**. In 100 stress runs over two nights the app was killed 120 times, and **no answer was lost**.

|   |   |   |
|---|---|---|
| **32 MB** | private memory, against 913 MB with llama.cpp | Llama 3.2 1B, 20-minute test |
| **100 of 100** | answers finished with the right text | after 120 kills of the app |
| **0.04 s** | to bring back a long chat, instead of 29.5 s | 1,176 tokens, Llama 3.2 1B |
| **2.4×** | llama.cpp's speed at reading prompts | Gemma 3 1B and Qwen 2.5 0.5B only |

*Private memory* is memory Android cannot take back without closing the app. The model file itself (about 800 MB) also sits in memory with both engines, but Android can drop it and read it again.

## What we can claim

Each claim holds for the conditions beside it. Quote both together. All of it was measured on one phone.

| Claim | What we measured | Conditions |
|---|---|---|
| **Writes as fast as llama.cpp, with 11 to 28 times less private memory** | Typical round 11.6 tok/s for both; 32 against 913 MB. With Qwen 2.5 1.5B: 95 against 1,031 MB | llama.cpp with default settings, 2 threads. [20-minute test](../bench/results/2026-12-24_compare_sustained.md), [memory](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md) |
| **Never lost an answer in our stress test** | 100 runs, 120 kills (60 by Android for lack of memory, 60 forced by us). Every answer finished with exactly the same text | Llama 3.2 1B and Gemma 3 1B, 450-token answers. [First night](../bench/results/2026-12-24_app_stress.md), [second night](../bench/results/2026-12-25_app_stress.md) |
| **Brings a long chat back in under 50 ms** | 41 to 44 ms from the saved file; reading the text again took 29.5 s | The file was probably still in the phone's memory; from flash it may take longer. [Saved chats](../bench/results/2026-12-23_session_file.md) |
| **Reads prompts at least as fast as llama.cpp, and about 2.4 times as fast on some models** | Gemma 3 1B: 2.40 to 2.47 times. Qwen 2.5 0.5B: 2.35 to 2.68 times. Llama 3.2 1B and Qwen 2.5 1.5B: 1.02 to 1.13 times | 512-token prompts, both on the 2 fast cores. The large lead only with model files using a format (Q5_0) that the llama.cpp version we tested does not speed up. [Prompt speed](../bench/results/2026-12-25_prompt_speed.md) |
| **Reads prompts as fast as MNN, when each engine may use the small cores too** | 52.6 against 49.7 tok/s for MNN's best setting and 44.5 for llama.cpp's | Qwen 2.5 1.5B in 4 bits, 512-token prompt, 4 rounds; one model, one phone. On the 2 fast cores alone MNN is 1.4 times as fast. [Prompts on more cores](../bench/results/2026-12-25_prompt_cores.md) |
| **Twice as fast in the background as without our core control** | Writing 7.35 to 15.5 tok/s, prompts 26.7 to 51.0 | TikauRT with and without its CPU governor, Qwen 2.5 0.5B. Other engines not tested. [CPU governor](../bench/results/2026-12-16_cpu_governor.md) |
| **Loses less accuracy to speed shortcuts than llama.cpp** | 0.16% against 1.31%, and 0.76% against 1.68% (perplexity above the exact calculation) | Qwen 2.5 1.5B in two formats, 5,100 tokens of one test text. [Quality](../bench/results/2026-12-15_quality_perplexity.md) |
| **Writing speed holds for 20 minutes on battery** | 12.79 tok/s at the start, 12.78 at the end. Prompt speed fell 7% when the phone lowered its clock | Llama 3.2 1B, app on screen, one run. [Battery test](../bench/results/2026-12-23_app_battery_llama1b.md) |
| **Follow-up questions are read in about half a second** | The fourth question of a chat was read in 0.4 s, against 2.7 s for reading the whole chat again (Llama 3.2 1B) | A short chat of four questions, engine from the command line. Other engines can keep a chat too; not compared. [Chat memory](../bench/results/2026-12-24_chat_memory.md) |
| **Answers as JSON always have the asked form** | All 64 answers in two forms could be read. Writing: 11.8 tok/s, against 12.2 without a form (Llama 3.2 1B, not the same texts) | Three models; answers that reach their length limit are cut off. The form is certain, the content is not. [JSON](../bench/results/2026-12-24_json_download_documents.md) |

## Where others are ahead

- **MNN, Alibaba's engine, does more per core.** On the two fast cores it reads prompts 1.4 times as fast as TikauRT (57.2 against 40.5 tok/s, Qwen 2.5 1.5B); TikauRT is level only because it uses four small cores as well. MNN also writes faster: 15 to 20% in one session, 7% in another, level in a third. With its model file mapped it needs about as little private memory (94 against 86 MB). The two use different 4-bit formats. [Side by side](../bench/results/2026-12-25_prompt_speed.md), [more cores](../bench/results/2026-12-25_prompt_cores.md).
- **llama.cpp writes 5% faster when it gets six cores.** On the two fast cores alone the two are level. [More cores](../bench/results/2026-12-25_prompt_cores.md).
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

*Speed as a share of llama.cpp's, 512-token prompts (25 December) and 128 written tokens (15 December). TikauRT is clearly ahead on two models at reading prompts, slightly on the others, and about level at writing. Both engines on the two fast cores only.*

| Model | Format | Reading the prompt | Writing |
|---|---|---|---|
| Qwen 2.5 0.5B | Q4_K_M | 235–268% | 106–114% |
| Gemma 3 1B | Q4_K_M | 240–247% | 104–108% |
| Qwen 2.5 1.5B | Q4_0 | 106–110% | 98–104% |
| Qwen 2.5 1.5B | Q4_K_M | 104–113% | 84–124% |
| Llama 3.2 1B | Q4_K_M | 102% | 96–101% |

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

*When the user leaves the app, Android takes one of the two fast cores away without telling the app. TikauRT notices and moves its work. Qwen 2.5 0.5B, app with a foreground service (a running notification). Without one Android takes both fast cores, and freezes the app soon after another one is opened; the answer then goes on when the app is opened again. [Test](../bench/results/2026-12-25_background_answer.md).*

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
| App in the background, memory filled until Android kills it | 40 | 40 answers finished, same text |
| App on screen, memory filled by a tool that Android cannot close | 20 | App killed each time; 20 answers finished, same text |
| App killed directly at a random moment, every other run twice | 40 | 40 answers finished, same text |
| App on screen, memory filled by an ordinary background app | 7 | App stayed alive in all 7; Android closed the other app |
| Three 10-minute chats with the faster prompt code | 85 answers | All as expected, no crash, no slow-down |
| Battery saver switched on and off during answers, on screen and in the background | 14 answers | 14 answers finished, same text; the speed was the same with and without it |
| Three 30-minute chats, one per model | 244 answers | All as expected, no crash, no slow-down |

Details: [stress runs and chats](../bench/results/2026-12-24_app_stress.md), [the second night](../bench/results/2026-12-25_app_stress.md), [app on screen](../bench/results/2026-12-24_front_kill.md), [battery saver](../bench/results/2026-12-25_battery_saver.md).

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
| Android library | What an app uses: chats, model download that goes on after interruptions, questions about a document. 0.5 MB | `android/tikau` |

### How one token is made

![How one token is made: tokens go through the model layers, the most likely next token is added and the loop repeats](img/tikaurt_token_path.svg)

*The loop behind every answer.*

### Why it needs so little private memory

![Why private memory is low: llama.cpp's default makes a private copy of the weights, TikauRT uses the packed file directly](img/tikaurt_model_file.svg)

*llama.cpp rearranges the weights into a private copy when it loads a model. TikauRT does that once, beforehand, and stores the result.*

### How an answer survives a kill

![How an answer survives a kill: the chat is saved while it grows and read back when the app is opened again](img/tikaurt_survive.svg)

*The chat is on flash before Android kills the app, so there is something to go on with.*

## The techniques

The engine's code is our own, except for a few small pieces named in [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md). The ideas are not all new. *Ours* means that we worked it out for this engine; we have not searched papers or patents for the same idea, so we do not call it an invention. *Known* means that others published or used the idea before, and we built our own version. All numbers are from the Moto G54.

### Keeping the chat

| What we do | Measured | Whose idea | Details |
|---|---|---|---|
| **Session log.** The chat's cache is saved in small pieces that are only ever added, each with a checksum tied to the piece before it. The text's tokens are in the same piece, so the two can never disagree | A 1,176-token chat is back in 41 to 44 ms, instead of 29.5 s | Ours; saving a cache is known | [Log](../bench/results/2026-12-23_session_file.md) |
| **Same words after a kill.** The random number for a word depends only on a seed and the word's position, so nothing about it has to be saved | Same answers after 6 to 8 kills in a chat with random wording | Ours | [Test](../bench/results/2026-12-24_chat_memory.md) |
| **Reading only what is new.** The next question goes on from the tokens the model really wrote; the oldest turns are cut out as whole turns | Fourth question read in 0.44 s, instead of 2.66 s | Known idea | [Test](../bench/results/2026-12-24_chat_memory.md) |
| **Sliding cache.** When it is full, the first tokens and the newest half stay and move together, in place | 18 ms, against about 12 s for reading again. Costs 1 to 2% in accuracy, and no more after 20 times | Known idea | [Test](../bench/results/2026-12-23_kv_window.md), [long chats](../bench/results/2026-12-25_long_chats.md) |

### Using little memory

| What we do | Measured | Whose idea | Details |
|---|---|---|---|
| **Packed model file.** The weights are put in the order the fast code needs once, in the file, not at every start in private memory. No bit of them is lost | 95 MB private memory, against 1,031 MB with llama.cpp | Known idea (MNN's mapped file does the same); our layout | [Test](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md) |
| **Parking.** In the background the chat is saved and nearly all memory is given back | 859 to 15 MB in 90 ms; first word again after 109 ms | Ours | [Test](../bench/results/2026-12-23_memory_rule.md) |
| **Memory governor.** Three levels, cheapest step first: save more often, free buffers, and only then shorten the chat memory | Works in tests with pretended shortage; never needed so far on the 12 GB phone | Ours | [Rule](../bench/results/2026-12-23_memory_rule.md) |
| **Half-size cache.** Numbers in the cache take 16 bits instead of 32 | Half the memory, no measurable loss of accuracy | Known idea | [Test](../bench/results/2026-12-16_kv_fp16.md) |
| **Forgetting what Gemma cannot see.** Most of its layers look only at the last 512 tokens, so older pages are given back | 27 MB less at 1,800 tokens | Ours | [Test](../bench/results/2026-12-23_gemma_old_pages.md) |

### Being fast

| What we do | Measured | Whose idea | Details |
|---|---|---|---|
| **CPU governor.** One cheap check before each step notices that Android took a core away, and moves the work to the best cores left | Writing in the background 7.35 to 15.5 tok/s | Ours | [Test](../bench/results/2026-12-16_cpu_governor.md) |
| **Dealing out work in pieces.** A core that another app keeps busy takes fewer; one that holds the others back is dropped | Prompts 35% faster with a busy core | Known idea for the pieces; dropping a core is ours | [Test](../bench/results/2026-12-16_cpu_governor.md) |
| **Small cores help with prompts.** The work is dealt out by speed, so nobody waits for a small core at the end. Writing stays on the fast cores, and small cores are added only while two others stay free | Prompts 26 to 46% faster, with the same bits as result; 16% less battery for the same text with the screen on (Llama, one run) | Known idea to share by speed; when to use which cores is ours | [Test](../bench/results/2026-12-25_prompt_cores.md), [battery](../bench/results/2026-12-25_prompt_energy.md) |
| **Interleaved kernels.** The numbers of 8 tokens lie side by side, so one instruction stream serves all 8 | Prompts 4.5 to 15% faster per step, with the same bits as result | Known idea, our code | [Test](../bench/results/2026-12-25_prompt_speed.md) |
| **Attention in blocks.** Four tokens and all heads that share a piece of the cache use it while it is close to the core | Prompts from 22.2 to 25.8 tok/s | Known idea, our code | [Test](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md) |
| **Prompt lookup.** Guesses that a phrase repeats and checks several tokens at once. The text stays the same | 30 to 62% faster writing in three tasks that repeat their input; nothing elsewhere | Known idea | [Test](../bench/results/2026-12-23_lookup.md) |
| **Reading the real clock.** Android reported no heat while the phone slowed down, so the engine reads the cores' own counters | Shows the drop that Android's signal missed | Ours | [Test](../bench/results/2026-12-16_thermal_signals.md) |

### Useful answers

| What we do | Measured | Whose idea | Details |
|---|---|---|---|
| **Answers in a JSON form.** Only words that still fit the form can be chosen | All 64 answers could be read | Known idea, our code | [Test](../bench/results/2026-12-24_json_download_documents.md) |
| **Questions about a document.** Finds the passages by their telling words, without a second model | The right passage was among those given for 12 of 12 questions about a lease | Known method (BM25), our code | [Test](../bench/results/2026-12-24_json_download_documents.md) |
| **Doubting the question.** When half of a question's words, or a number in it, are missing from the passages, the model may say that the text has no answer, and the app can show a hint | Made-up answers without a hint: 19 of 72, instead of 47; costs 3 of 85 right answers | Ours | [Test](../bench/results/2026-12-25_document_answers.md) |

### Tried and left out

- **Coarser rounding in the prompt kernels:** accuracy loss would have grown from 0.16 to 0.52%, too much for a guessed 10% of speed. [Numbers](../bench/results/2026-12-25_prompt_speed.md)
- **Wide matrices in parts that fit the first cache:** no gain with 64 tokens, slower with 512. [Numbers](../bench/results/2026-12-25_prompt_speed.md)
- **Unpacking the weights once for 8 tokens at a time (Q4_K):** 4 to 7% faster on a fast core alone, 2 to 4% slower in the whole model with the small cores helping. [Numbers](../bench/results/2026-12-25_prompt_cores.md)
- **Slowing down by Android's heat signal:** on this phone the signal does not see the slowdown. [Numbers](../bench/results/2026-12-16_thermal_signals.md)
- **Using how sure the model is of its words to find made-up answers:** worked for Llama, hardly for Gemma, and added nothing to counting words. [Numbers](../bench/results/2026-12-25_document_answers.md)
- **Asking the model afterwards whether the text has the answer:** no better than counting words, and it needs a second pass. [Numbers](../bench/results/2026-12-25_document_answers.md)

## How we know it is right

- **Checked against Hugging Face**, the usual reference: same text for SmolLM2 and Qwen 2.5 0.5B. For Llama 3.2 and Gemma 3 the check used their first layers, because the full reference did not fit in our PC's memory.
- **Phone and PC give identical text**, token by token, for Llama 3.2 1B and Gemma 3 1B in the latest test.
- **88,194 automatic checks** passed on the PC with the latest engine change. GitHub runs them after every change too, also on an ARM machine with the same kernels as on the phone (88,671 checks).

## What is missing

- **One phone.** Everything was measured on a Moto G54 with 12 GB of memory. A 4 GB phone, the kind TikauRT is meant for, has not been tested.
- **The memory governor is unproven in real use.** On this phone Android always acted before it had to.
- **The library is new.** Version 0.1.0 came out on Maven Central on 25 December 2026, and we do not know of an app by others that uses it yet.
- **Small models make mistakes.** Models of this size give wrong answers, also about a document they were given.
- **Background kills still happen.** An app cannot forbid Android to close it. TikauRT makes sure the answer goes on afterwards.

## How we measured

Moto G54 5G (Dimensity 7020: two Cortex-A78 and six Cortex-A55 cores), 12 GB of memory, Android 15. TikauRT and llama.cpp (version cc08aba) ran the same model, with 2 threads on the two fast cores. For TikauRT the file was packed beforehand, which changes only the order of the bytes. llama.cpp's 1,031 MB with Qwen comes from a run with 4 threads, which changes private memory very little. The faster prompt code of 25 December came after the memory comparison and [adds 1 to 5 MB](../bench/results/2026-12-25_app_stress.md). Speeds move by 5 to 10% with the phone's temperature. Every run, with its raw data, is in [bench/results](../bench/results/). Speeds are in tokens per second (tok/s); a token is a word or part of one.

## All results

Every test has its own page, also the ones that went against us.

- 2026-12-25: [Reading prompts faster](../bench/results/2026-12-25_prompt_speed.md)
- 2026-12-25: [What the small cores cost in battery](../bench/results/2026-12-25_prompt_energy.md)
- 2026-12-25: [Reading prompts on the small cores too](../bench/results/2026-12-25_prompt_cores.md)
- 2026-12-25: [The models behind the names (2026-12-25 and 26)](../bench/results/2026-12-25_new_models.md)
- 2026-12-25: [Quality of long chats after many cuts](../bench/results/2026-12-25_long_chats.md)
- 2026-12-25: [Model download over the internet](../bench/results/2026-12-25_download_internet.md)
- 2026-12-25: [Questions about a document: fewer made-up answers](../bench/results/2026-12-25_document_answers.md)
- 2026-12-25: [Android's battery saver](../bench/results/2026-12-25_battery_saver.md)
- 2026-12-25: [An answer written in the background, with and without a service](../bench/results/2026-12-25_background_answer.md)
- 2026-12-25: [The stress test again, with the new prompt code](../bench/results/2026-12-25_app_stress.md)
- 2026-12-25: [Where the app's extra memory came from: old messages on screen](../bench/results/2026-12-25_app_memory.md)
- 2026-12-24: [TikauRT, llama.cpp and MNN in turns](../bench/results/2026-12-24_side_by_side.md)
- 2026-12-24: [JSON answers, model download, questions about a document](../bench/results/2026-12-24_json_download_documents.md)
- 2026-12-24: [Why Android killed the app on screen: the test did it](../bench/results/2026-12-24_front_kill.md)
- 2026-12-24: [TikauRT and llama.cpp, 20 minutes of load each, twice](../bench/results/2026-12-24_compare_sustained.md)
- 2026-12-24: [Chat memory: the next question reads only what is new](../bench/results/2026-12-24_chat_memory.md)
- 2026-12-24: [50 stress runs and three 30-minute chats in the app (2026-12-23/24)](../bench/results/2026-12-24_app_stress.md)
- 2026-12-23: [Surviving a kill: the session on flash](../bench/results/2026-12-23_session_file.md)
- 2026-12-23: [Memory rule: get small in the background, react in steps in use](../bench/results/2026-12-23_memory_rule.md)
- 2026-12-23: [Prompt lookup: several tokens per pass, same output](../bench/results/2026-12-23_lookup.md)
- 2026-12-23: [Bounded KV cache: keep the start, slide the rest](../bench/results/2026-12-23_kv_window.md)
- 2026-12-23: [Gemma 3: give back cache pages it can no longer see](../bench/results/2026-12-23_gemma_old_pages.md)
- 2026-12-23: [Test app on battery, on screen for the full 20 min: Llama-3.2-1B, 2 threads](../bench/results/2026-12-23_app_battery_llama1b.md)
- 2026-12-16: [Thermal: what an app can see on the Moto G54, and a clock monitor](../bench/results/2026-12-16_thermal_signals.md)
- 2026-12-16: [Memory: what an app can see, and a KV cache that costs only what is used](../bench/results/2026-12-16_memory_signals.md)
- 2026-12-16: [KV cache in FP16](../bench/results/2026-12-16_kv_fp16.md)
- 2026-12-16: [CPU governor: keeping speed when the app goes to the background](../bench/results/2026-12-16_cpu_governor.md)
- 2026-12-16: [Test app on battery: Llama-3.2-1B, 2 threads, 20 min](../bench/results/2026-12-16_app_unplugged_llama1b.md)
- 2026-12-15: [Heavy sustained test: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min](../bench/results/2026-12-15_sustained_qwen1.5b_t4_p512_20min.md)
- 2026-12-15: [Heavy sustained test: MNN 3.6.2, Qwen2.5-1.5B 4-bit, 4 threads, 512-token prompt, 20 min](../bench/results/2026-12-15_sustained_mnn_t4_p512_20min.md)
- 2026-12-15: [Heavy sustained test, UNPLUGGED: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min](../bench/results/2026-12-15_sustained_llama_t4_p512_20min_unplugged.md)
- 2026-12-15: [Heavy sustained test, repeat: llama.cpp, Qwen2.5-1.5B Q4_0, 4 threads, 512-token prompt, 20 min](../bench/results/2026-12-15_sustained_llama_t4_p512_20min_repeat.md)
- 2026-12-15: [Quality: perplexity of the fast path vs the exact path and llama.cpp](../bench/results/2026-12-15_quality_perplexity.md)
- 2026-12-15: [Phase 2: mie fast path vs llama.cpp, Qwen2.5-1.5B-Instruct Q4_0](../bench/results/2026-12-15_phase2_qwen1.5b_q4_0.md)
- 2026-12-15: [MNN 3.6.2 baseline: Qwen2.5-1.5B-Instruct, 4-bit](../bench/results/2026-12-15_mnn_qwen1.5b_4bit.md)
- 2026-12-15: [Memory test: llama.cpp, Qwen2.5-1.5B Q4_0 (937 MB file), 4 threads](../bench/results/2026-12-15_memory_qwen1.5b_q4_0.md)
- 2026-12-15: [llama.cpp baseline: Qwen2.5-1.5B-Instruct Q8_0 (8-bit), for comparison with LiteRT-LM's 8-bit model](../bench/results/2026-12-15_llamacpp_qwen1.5b_q8_0.md)
- 2026-12-15: [Llama-3.2-1B and Gemma-3-1B](../bench/results/2026-12-15_llama3.2_gemma3_1b.md)
- 2026-12-15: [Phase 0 engine comparison: llama.cpp vs MNN vs LiteRT-LM (Qwen2.5-1.5B-Instruct, CPU)](../bench/results/2026-12-15_engine_comparison_qwen1.5b.md)
- 2026-12-15: [Memory bandwidth, Moto G54 5G (Dimensity 7020, LPDDR4X)](../bench/results/2026-12-15_bandwidth.md)
- 2026-12-15: [App in the background: Android takes away a big core](../bench/results/2026-12-15_app_background.md)
- 2026-12-14: [Sustained heat test: llama.cpp, Qwen2.5-1.5B Q4_0, 2 threads, 20 min](../bench/results/2026-12-14_sustained_qwen1.5b_t2_20min.md)
- 2026-12-14: [llama.cpp thread sweep — Moto G54 5G (Dimensity 7020), 2026-12-14](../bench/results/2026-12-14_llamacpp_threads_smollm2.md)
- 2026-12-14: [llama.cpp — Qwen2.5-1.5B-Instruct Q4_0 — Moto G54 5G (Dimensity 7020), 2026-12-14](../bench/results/2026-12-14_llamacpp_qwen1.5b_q4_0.md)

TikauRT is made by [Vedant Jadhav](https://vedantjadhav-ai.vercel.app). As of 25 December 2026. This page is made by `scripts/make_overview.py`; change the text there, not here.
