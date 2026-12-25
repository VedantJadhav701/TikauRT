<div align="center">

# TikauRT

**The phone inference engine that does not lose your chat**

Runs small language models inside an Android app: offline, with little memory, and still there after Android closes the app.

[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-3949ab)](LICENSE)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.vedantjadhav701/tikaurt?label=Maven%20Central&color=3949ab)](https://central.sonatype.com/artifact/io.github.vedantjadhav701/tikaurt)
[![CI](https://github.com/VedantJadhav701/TikauRT/actions/workflows/ci.yml/badge.svg)](https://github.com/VedantJadhav701/TikauRT/actions/workflows/ci.yml)
![Android 10+](https://img.shields.io/badge/Android-10%2B-3949ab)
![arm64](https://img.shields.io/badge/CPU-arm64-3949ab)
![Library: 0.5 MB](https://img.shields.io/badge/library-0.5%20MB-f9a825)
![Status: early](https://img.shields.io/badge/status-early-f9a825)

[**Try the app**](#try-it-on-your-phone) · [**Your first app**](docs/FIRST_APP.md) · [Library](docs/LIBRARY.md) · [Measurements](docs/TikauRT.md) · [Contribute](CONTRIBUTING.md)

<img src="docs/img/app.gif" width="320" alt="The TikauRT app: the word टिकाऊ on a rope that is cut and tied again. Then the app writes an answer, is killed in the middle, is opened again, and the answer goes on. A knot in the thread marks the place">

<sub>Qwen 2.5 0.5B on a Moto G54, real speed, waiting times cut out. The knot in the thread marks where the app was killed and the answer went on.</sub>

</div>

*Tikau* is Hindi for durable. Android closes apps in the background to get memory back, also in the middle of an answer. TikauRT saves the chat while
it is being written, and goes on with the same words when the app is opened again.

## What it does

| | Measured on a Moto G54, a mid-range phone |
|---|---|
| **Keeps the chat** | 100 stress runs, the app killed 120 times, no answer lost ([1](bench/results/2026-12-24_app_stress.md), [2](bench/results/2026-12-25_app_stress.md)) |
| **Needs little memory** | 32 MB of private memory, against 913 MB with llama.cpp's defaults, at the same writing speed ([20-minute test](bench/results/2026-12-24_compare_sustained.md)) |
| **Reads fast** | 52.6 tokens per second, against 49.7 with MNN and 44.5 with llama.cpp, each at its best number of cores ([one model](bench/results/2026-12-25_prompt_cores.md)) |
| **Comes back at once** | A chat of 1,176 tokens is back in 0.04 s, instead of 29.5 s for reading it again ([test](bench/results/2026-12-23_session_file.md)) |

These numbers hold for the models and settings on the linked pages. [All claims with their conditions](docs/TikauRT.md#what-we-can-claim).

## Try it on your phone

**[Download the TikauRT app](https://github.com/VedantJadhav701/TikauRT/releases/tag/app-v0.1.0)** (1.7 MB, Android 10 or newer, 64-bit ARM). It is an AI chat that works without internet, once it has its model
(398 MB, or 1.0 GB for better answers).

It does not come from the Play Store, so Android asks whether your browser may install apps, and Google Play Protect may warn. The app is built from
[this code](android/chat).

## Use it in your app

```kotlin
// app/build.gradle.kts
implementation("io.github.vedantjadhav701:tikaurt:0.1.0")
```

```kotlin
val tikau = Tikau.load(context, modelFile)
val chat = tikau.chat()

chat.send("What is the capital of France?").collect { piece -> textView.append(piece) }

// after a restart, whatever closed the app
if (chat.unfinished) chat.resume().collect { piece -> textView.append(piece) }
```

**[Your first app](docs/FIRST_APP.md)** goes from an empty Android Studio project to a working chat. The library is on
[Maven Central](https://central.sonatype.com/artifact/io.github.vedantjadhav701/tikaurt), so there is nothing to build first.

<details>
<summary><b>What else the library can do</b></summary>

- **[Get the model](docs/LIBRARY.md#get-the-model):** downloads, checks and converts it on the phone, and goes on after an interruption.
- **[Answers as JSON](docs/LIBRARY.md#answers-as-json)** that always have the form you ask for.
- **[Questions about a document](docs/LIBRARY.md#questions-about-a-document),** with the passages the answer comes from, and a sign when the text may not say it.
- **Several chats,** stopping an answer, repeatable or varied wording.
- **Memory given back** by itself while the app is in the background and idle.

</details>

<details>
<summary><b>Models that work</b></summary>

| Model | Size of the file | Writes, on a Moto G54 | Licence of the model |
|---|---|---|---|
| Gemma 3, 270M | 0.3 GB | 33 tokens per second | Gemma Terms of Use |
| SmolLM2, 360M | 0.4 GB | 25 | Apache 2.0 |
| Qwen 2.5 and Qwen 2.5 Coder, 0.5B | 0.4 GB | 24 | Apache 2.0 |
| Gemma 3, 1B | 0.8 GB | 12 | Gemma Terms of Use |
| Llama 3.2, 1B | 0.8 GB | 13 | Llama 3.2 Community License |
| Qwen 2.5 and Qwen 2.5 Coder, 1.5B | 1.0 GB | 10 | Apache 2.0 |
| SmolLM2, 1.7B | 1.1 GB | 9 | Apache 2.0 |
| Llama 3.2, 3B | 2.0 GB | 5 | Llama 3.2 Community License |

As GGUF files in `Q4_K_M`, `Q4_0` or `Q8_0`. Models of this size make mistakes; do not use their answers unchecked.

</details>

## How an answer survives

```mermaid
sequenceDiagram
    participant U as You
    participant A as App with TikauRT
    participant F as File on the phone
    U->>A: Question
    loop while writing
        A->>U: next words
        A->>F: save every 32 tokens
    end
    Note over A: Android kills the app
    U->>A: opens the app again
    F->>A: chat and engine state, in under 50 ms
    A->>U: the same answer goes on
```

<details>
<summary><b>How the engine is built</b></summary>

```mermaid
flowchart TD
    App["Your app"] -->|Kotlin| Lib["Library: chats, download, JSON, documents"]
    Lib --> Rel
    subgraph Engine ["C++ engine, no outside libraries"]
        Rel["Reliability layer: saved session, CPU governor, memory governor"]
        Rel --> Model["Llama, Qwen, Gemma"]
        Model --> Kern["NEON kernels for 4- to 8-bit weights"]
    end
    Kern -->|read directly, no private copy| File[("Model file")]
    Rel -->|while writing| Save[("Saved chat")]
```

The details, with charts: [docs/TikauRT.md](docs/TikauRT.md). Part by part, for people who work on it: [docs/STATUS.md](docs/STATUS.md).

</details>

## Where it stands

TikauRT is young. Before you build on it, know this:

- **One phone.** Everything was measured on a Moto G54 with 12 GB of memory. A phone with 4 GB, the kind it is meant for, is [still to be tested](https://github.com/VedantJadhav701/TikauRT/issues/1).
- **CPU only, three model families.** llama.cpp, MNN and others run many more models, and use graphics chips.
- **Others are ahead in places.** On the same two cores MNN reads 1.4 times as fast, and it writes faster. [Where others are ahead](docs/TikauRT.md#where-others-are-ahead).
- **The interface may still change** until version 1.0.

Do you have an Android phone, best one with little memory? [Tell us how it runs](CONTRIBUTING.md#test-it-on-your-phone). That helps the most right now.

## More

| For | Read |
|---|---|
| app developers | [Your first app](docs/FIRST_APP.md), [the library](docs/LIBRARY.md), [example project](examples/first-app) |
| people who want proof | [Claims, charts, methods](docs/TikauRT.md), [every measurement](bench/results), also the ones that went against us |
| contributors | [CONTRIBUTING.md](CONTRIBUTING.md), [building and testing](docs/BUILDING.md), [state of each part](docs/STATUS.md) |

## Licence

[Apache License 2.0](LICENSE): use it, change it, sell what you build with it. Keep the copyright lines and the [NOTICE](NOTICE) with the credit, and
say which files you changed. The name TikauRT is not part of the licence: give your own version another name. What follows the work of others is named in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Models are not part of this
repository and have licences of their own.

Made from scratch by **[Vedant Jadhav](https://vedantjadhav-ai.vercel.app)**.
