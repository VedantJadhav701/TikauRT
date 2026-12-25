# The models behind the names (2026-12-25 and 26)

Moto G54 (Dimensity 7020: 2 Cortex-A78, 6 Cortex-A55; 12 GB, Android 15), plugged in.

**In short:** `Models` in the library names ten models. Four of them had been tested before. The six new ones all read text as well as in
llama.cpp, within about 2%, and write 5 to 33 tokens per second on this phone. The smallest ones make many mistakes.

## Does our engine compute them correctly?

Perplexity on WikiText-2, 4 chunks of 512 tokens, the same GGUF file in both engines on the phone. Lower is better; what counts here is that both
are close, not which one is lower: 4 chunks are a small sample.

| Model | TikauRT | llama.cpp |
|---|---|---|
| SmolLM2-360M Q8_0 | 12.72 | 12.99 |
| Qwen2.5-Coder-0.5B Q4_K_M | 28.75 | 28.73 |
| Gemma-3-270M Q8_0 | 49.63 | 48.87 |
| Qwen2.5-Coder-1.5B Q4_K_M | 12.70 | 12.87 |
| SmolLM2-1.7B Q4_K_M | 8.97 | 9.16 |
| Llama-3.2-3B Q4_K_M | 8.98 | 8.98 |

For SmolLM2-1.7B and Llama-3.2-3B TikauRT used the file as the library converts it on the phone, for the others the GGUF file itself.

## How fast are they?

`tikau_bench -p 128 -n 32 -r 2 -t 2 --adapt` with the converted files, two rounds, tok/s. Battery 38 C, 26% charged.

| Model | Size | Reading | Writing |
|---|---|---|---|
| Gemma-3-270M Q8_0 | 0.29 GB | 522, 491 | 33.1, 32.8 |
| SmolLM2-360M Q8_0 | 0.39 GB | 179, 205 | 24.6, 25.8 |
| Qwen2.5-Coder-0.5B Q4_K_M | 0.40 GB | 168, 167 | 24.0, 24.3 |
| Qwen2.5-Coder-1.5B Q4_K_M | 0.99 GB | 55.4, 55.1 | 10.1, 10.3 |
| SmolLM2-1.7B Q4_K_M | 1.06 GB | 44.6, 40.0 | 9.4, 9.3 |
| Llama-3.2-3B Q4_K_M | 2.02 GB | 27.5, 26.9 | 5.1, 5.2 |
| *Tested before:* Gemma-3-1B Q4_K_M | 0.81 GB | 102, 89 | 12.2, 12.0 |
| Llama-3.2-1B Q4_K_M | 0.81 GB | 75.6, 75.6 | 12.7, 12.7 |
| Qwen2.5-0.5B Q4_K_M | 0.40 GB | 160, 181 | 24.4, 24.1 |
| Qwen2.5-1.5B Q4_K_M | 0.99 GB | 56.5, 56.0 | 10.3, 10.3 |

Five tokens per second is about as fast as one reads aloud. While Llama-3.2-3B writes, the chat app holds 2.1 GB (PSS), nearly all of it the
model's file, which Android can take back.

## What do they answer?

`tikau_run chat`, two questions, the second one needs the first. One try each, so this shows that the chat works, not how good a model is.

| Model | Question | Answer |
|---|---|---|
| SmolLM2-360M | My name is Asha. What is the capital of India? | "Asha, the capital of India is New Delhi." |
| | What is my name? | "Asha." |
| SmolLM2-1.7B | the same | "The capital of India is New Delhi." |
| | What is my name? | "Your name is Asha." |
| Llama-3.2-3B | the same | "Nice to meet you, Asha! The capital of India is New Delhi." |
| | What is my name? | "Your name is Asha!" |
| Gemma-3-270M | the same | "The capital of India is **New Delhi**." |
| | What is my name? | "I am Gemma, an open-weights AI model …": **wrong**, it mixed up who was asked about |
| Qwen2.5-Coder-0.5B | A Python function that turns a text around | turns the order of the *words* around, not of the letters |
| | Now make it ignore spaces | changes nothing that matters |
| Qwen2.5-Coder-1.5B | the same | `text[::-1]`: right |
| | Now make it ignore spaces | takes the spaces out first: right |

In its comment the 1.5B Coder gives a wrong example output, although the code is right. The smallest models are for trying out and for simple
tasks; for code the 1.5B is the one to take.

## In the chat app

On the G54 with a test build that loads the models from a PC over USB, so nothing here says how the download behaves on a real network
([that was tested before](2026-12-25_download_internet.md)).

- Three downloads at once, up to 2 GB. Stopped and gone on with; an unfinished and a finished model deleted.
- First start with a model chosen from the library. Dark, light, and text at 1.5 times the size.
- Closed (`am force-stop`) while SmolLM2-1.7B wrote an answer: it went on at the knot and was finished. One try.
- Found and fixed on the way: a running download could be deleted from its details; "is ready to chat" stayed after the model was deleted; with
  large text the header and the sizes were cut.

## Are the files still there?

`node scripts/check_models.js` asks Hugging Face for the size and SHA-256 of all ten files and compares them with the list: all ten match. The
addresses name a commit, so the file behind a name cannot change.
