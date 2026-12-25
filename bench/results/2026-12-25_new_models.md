# The models behind the names (2026-12-25)

Moto G54 (Dimensity 7020: 2 Cortex-A78, 6 Cortex-A55; 12 GB, Android 15), plugged in.

**In short:** `Models` in the library names ten models. Four of them had been tested before. Of the six new ones, three read text as well as in
llama.cpp and four give sensible answers. **Still open:** the quality of Qwen2.5-Coder-1.5B, everything about SmolLM2-1.7B and Llama-3.2-3B, and
the speed of all six.

## Does our engine compute them correctly?

Perplexity on WikiText-2, 4 chunks of 512 tokens, the same GGUF file in both engines on the phone. Lower is better; what counts here is that both
are close, not which one is lower: 4 chunks are a small sample.

| Model | TikauRT | llama.cpp |
|---|---|---|
| SmolLM2-360M Q8_0 | 12.72 | 12.99 |
| Qwen2.5-Coder-0.5B Q4_K_M | 28.75 | 28.73 |
| Gemma-3-270M Q8_0 | 49.63 | 48.87 |
| Qwen2.5-Coder-1.5B Q4_K_M | open | open |
| SmolLM2-1.7B Q4_K_M | open | open |
| Llama-3.2-3B Q4_K_M | open | open |

## What do they answer?

`tikau_run chat`, two questions, the second one needs the first. One try each, so this shows that the chat works, not how good a model is.

| Model | Question | Answer |
|---|---|---|
| SmolLM2-360M | My name is Asha. What is the capital of India? | "Asha, the capital of India is New Delhi." |
| | What is my name? | "Asha." |
| Gemma-3-270M | the same | "The capital of India is **New Delhi**." |
| | What is my name? | "I am Gemma, an open-weights AI model …": **wrong**, it mixed up who was asked about |
| Qwen2.5-Coder-0.5B | A Python function that turns a text around | turns the order of the *words* around, not of the letters |
| | Now make it ignore spaces | changes nothing that matters |
| Qwen2.5-Coder-1.5B | the same | `text[::-1]`: right |
| | Now make it ignore spaces | takes the spaces out first: right |

In its comment the 1.5B Coder gives a wrong example output, although the code is right. The smallest models are for trying out and for simple
tasks; for code the 1.5B is the one to take.

## Are the files still there?

`node scripts/check_models.js` asks Hugging Face for the size and SHA-256 of all ten files and compares them with the list: all ten match. The
addresses name a commit, so the file behind a name cannot change.
