# The Android library

Runs a language model inside your app, offline. A chat is saved while it is written: when Android kills the app, the conversation is
still there, and an answer that was cut off goes on where it stopped.

New here? [FIRST_APP.md](FIRST_APP.md) goes from an empty project to a working chat, step by step.

## Add it

```kotlin
// app/build.gradle.kts
dependencies { implementation("io.github.vedantjadhav701:tikaurt:0.1.0") }   // 0.5 MB
```

For a version that is not on [Maven Central](https://central.sonatype.com/artifact/io.github.vedantjadhav701/tikaurt), build it once on your computer
(`cd android && ./gradlew :tikau:publishToMavenLocal`) and let your project look there:

```kotlin
// settings.gradle.kts, in dependencyResolutionManagement { repositories { … } }
mavenLocal { content { includeGroup("io.github.vedantjadhav701") } }
```

Needs Android 10 (API 29) or newer, a 64-bit ARM phone, Kotlin 2.1 or newer.

## Use it

```kotlin
val tikau = Tikau.load(context, File(context.filesDir, "Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf"))
val chat = tikau.chat()

chat.send("What is the capital of France?").collect { piece -> textView.append(piece) }
```

After a restart, whatever closed the app:

```kotlin
for (turn in chat.turns.value) show(turn.question, turn.answer)
if (chat.unfinished) chat.resume().collect { piece -> textView.append(piece) }   // starts with what was written already
```

| To | Do |
|---|---|
| stop an answer | cancel the coroutine that collects it; what was written stays in the chat |
| get the same answer every time | `chat.send(question, sampling = Sampling.Exact)` |
| have several chats | `tikau.chat("work")`, `tikau.chat("recipes")`; one answer is written at a time |
| delete a chat | `chat.clear()` |
| give the memory back | nothing: it happens when the app is in the background and idle |
| end | `tikau.close()` |

`android/sample` is a complete app of about 130 lines, part of them for the test script.

## Get the model

From version 0.2.0 on, a name is enough for the models TikauRT was tested with; the library downloads, checks and converts them on the phone.

```kotlin
val model = Models["qwen2.5:0.5b"].download(context)
if (!model.ready) model.start().collect { progressBar.progress = it.percent }
val tikau = Tikau.load(context, model.file)
```

| Name | Download | Licence | |
|---|---|---|---|
| `qwen2.5:0.5b` | 398 MB | Apache 2.0 | quick, good to begin with |
| `qwen2.5:1.5b` | 986 MB | Apache 2.0 | better answers |
| `qwen2.5-coder:0.5b` | 398 MB | Apache 2.0 | program code |
| `qwen2.5-coder:1.5b` | 986 MB | Apache 2.0 | program code |
| `smollm2:360m` | 386 MB | Apache 2.0 | English only |
| `smollm2:1.7b` | 1.1 GB | Apache 2.0 | English only |
| `llama3.2:1b` | 808 MB | Llama 3.2 Community License | |
| `llama3.2:3b` | 2.0 GB | Llama 3.2 Community License | slow on mid-range phones |
| `gemma3:270m` | 292 MB | Gemma Terms of Use | tiny and fast |
| `gemma3:1b` | 806 MB | Gemma Terms of Use | |

Llama and Gemma have rules of their own, for you and for the people who use your app: read the licence (`ModelInfo.licenceUrl`) before you offer them.
`Models.all` lists all of them, for a screen to choose from as in the [chat app](../android/chat); `Models.onPhone(context)` those that are downloaded.

Any other model of these families works by its address and checksum:

```kotlin
val model = ModelDownload(context, "https://huggingface.co/…/resolve/main/model-Q4_K_M.gguf", sha256 = "…")
```

- Interrupted by a lost connection, or because the app was closed or killed, it goes on where it stopped when `start()` is called again. `model.unfinished` says how many bytes are there.
- Add `<uses-permission android:name="android.permission.INTERNET" />` to your manifest. The library does not ask for it itself.
- The size on the phone is the file's; while converting, twice that. `model.delete()` removes it.
- It runs as long as your app does; the next section lets it go on in the background. On mobile data, ask the user first: these files have
  hundreds of megabytes.
- Models that work: Llama 3.2, Qwen 2.5 and Gemma 3 as `Q4_K_M`, `Q4_0` or `Q8_0`. Mind the licence of the one you ship
  ([list](../THIRD_PARTY_NOTICES.md#models)).

### While the user does something else

The library does not bring its own background service. With WorkManager (`androidx.work:work-runtime`) it takes one class,
[DownloadWorker.kt](../android/sample/src/main/kotlin/dev/tikaurt/sample/DownloadWorker.kt), about 80 lines to copy: it calls `ModelDownload` in a
`CoroutineWorker`, shows a notification with the progress and waits for Wi-Fi.

```kotlin
DownloadWorker.start(context, url, sha256)
DownloadWorker.state(context, sha256).first { it.state.isFinished }
```

The manifest needs, besides `INTERNET`:

```xml
<uses-permission android:name="android.permission.FOREGROUND_SERVICE" />
<uses-permission android:name="android.permission.FOREGROUND_SERVICE_DATA_SYNC" />
<uses-permission android:name="android.permission.POST_NOTIFICATIONS" />
<!-- in <application>, with xmlns:tools="http://schemas.android.com/tools" on <manifest> -->
<service android:name="androidx.work.impl.foreground.SystemForegroundService" android:foregroundServiceType="dataSync" tools:node="merge" />
```

- If the app's process dies, WorkManager starts the work again by itself and the download goes on where it was. Android then allows no
  notification, so it goes on without one. After a force-stop by the user, it goes on when the app is opened again.
- From Android 15 on, such a service may run 6 hours a day; a slower download goes on the next time.
- Google Play asks apps with a `dataSync` service to explain what it is for.

## Finish an answer in the background

When the user leaves your app and opens another one, Android soon freezes yours, in the middle of an answer. A short foreground service prevents
that, and keeps one fast core: writing was about 20% faster than without it ([results](../bench/results/2026-12-25_background_answer.md)). The sample has one to copy, [AnswerService.kt](../android/sample/src/main/kotlin/dev/tikaurt/sample/AnswerService.kt),
about 80 lines:

```kotlin
AnswerService.around(context, chat.send(question)).collect { piece -> textView.append(piece) }
```

```xml
<uses-permission android:name="android.permission.FOREGROUND_SERVICE" />
<!-- in <application> -->
<service android:name=".AnswerService" android:exported="false" android:foregroundServiceType="shortService" />
```

- Android allows such a service about 3 minutes, and only an app that is on the screen can start it. Collect the answer in a scope that
  outlives the screen; one that ends when the user leaves stops the answer.
- When the time is up, the service ends itself. The answer then goes on until Android freezes the app, and otherwise when the app is opened again: it is saved while it is written.
- With the screen off the phone may still go to sleep in the middle of an answer. It goes on when the phone wakes up.

## Answers as JSON

```kotlin
val schema = """{"type": "object", "properties": {
    "name": {"type": "string"}, "city": {"type": ["string", "null"]}, "age": {"type": ["integer", "null"]}
  }, "required": ["name", "city", "age"]}"""
chat.send("Extract the person as JSON with name, city and age: $text", jsonSchema = schema).collect { … }
val turn = chat.turns.value.last()
if (turn.state == Turn.State.Complete) use(JSONObject(turn.answer))
```

The model can only write what fits the schema, so a complete answer always parses. That is a promise about the form, not the content: a small
model may still fill in a wrong value, so allow `null` where something can be missing, and say in the question what you want. An answer that
reaches `maxTokens` is cut off (`Stopped`).

What a schema may contain:

| For | Keywords |
|---|---|
| anything | `type` (one or a list), `enum`, `const`, `anyOf`, `oneOf` (treated as `anyOf`), `$ref` within the schema |
| objects | `properties`, `required`. Properties come in the order of the schema, and no others |
| lists | `items`, `minItems`, `maxItems` |
| texts | `minLength`, `maxLength`, or `pattern`: `"^\\d{4}-\\d{2}-\\d{2}$"`. A pattern describes the whole text, so it starts with `^` and ends with `$` |
| whole numbers | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` |

Anything else that would restrict the answer is an error, not ignored. `format` is ignored: use a `pattern` for dates.

## Questions about a document

```kotlin
val contract = Document(text)      // any length; keep it while questions are asked
chat.send("When is the rent due?", document = contract).collect { … }
chat.turns.value.last().passages   // where the answer comes from
```

The library finds the passages that share the most telling words with the question and gives the model those. No second model is needed,
but a question in other words than the text's ("cost" for "price") can miss. Getting text out of a PDF is up to the app.
Answers can be wrong, and small models make something up when the text does not say. Two things help: if half of a question's words, or
a number in it, are not in the passages, the model is told that it may say so; and `turn.unsure` is true for such a question, and for an
answer with a number that the passages do not have. Show a hint then, and the passages next to every answer:

```kotlin
val turn = chat.turns.value.last()
if (turn.unsure) hint("The text may not say this.")
```

Measured on 56 questions about four texts: Llama 3.2 1B made something up for 8 of the 24 that the text does not answer (14 without this),
5 of them without the hint. The price: 2 of 32 answers that are in the text were denied. Qwen2.5 0.5B is too small to say that it does not
know; there only the hint helps ([results](../bench/results/2026-12-25_document_answers.md)).

For a question about a document the model always takes the most likely words, unless you give a `sampling`.

## Good to know

- **The model file** can also be your own: `Tikau.load` takes any path. `tikau_pack` converts a GGUF file on a computer the way `ModelDownload` does
  on the phone.
- **What the model sees**: the chat so far, up to `TikauOptions.contextTokens` (2048). The oldest turns drop out of its view first; they stay in
  `chat.turns`.
- **Asking something else** instead of continuing a cut-off answer keeps that answer as far as it was saved (at most about 32 tokens are
  missing).
- **Where chats are**: in the app's private storage that is not backed up. They are not encrypted beyond what Android does.
- **Calls** can come from any thread. `Tikau.load` takes about a second and does not block the caller.
- **Cores**: the engine picks them itself. Writing uses the fast cores; reading a question also uses up to four small ones, as long as
  two cores stay free for your app and the system. When your app leaves the screen, Android takes both fast cores away, or only one of them if a
  foreground service runs ([how](#finish-an-answer-in-the-background)).
- **Errors** are a `TikauException` with a message that says what is wrong, for example a question longer than the context.

## Tested

On a Moto G54 (Android 15) through the sample app, as a shrunk release build. No other phone yet.

- `scripts/phone/library_test.sh`: the same chat with and without 4 to 7 force-stops in the middle, also with JSON answers and a document; stopping an answer;
  asking something else after a force-stop; two chats in turns; in the background the app goes from 486 to 57 MB and the chat goes on afterwards.
- `scripts/phone/background_answer_test.sh`: an answer that is finished in the background, with and without the service.
- `scripts/phone/background_download_test.sh`: the background download, with the app left, its process killed, and force-stopped.
- `scripts/phone/download_test.sh`: lost connections, a busy server, a damaged file, 8 force-stops. From a server on the computer.
- Over the internet: a 398 MB model from Hugging Face over mobile data, with the app killed on the way
  ([results](../bench/results/2026-12-25_download_internet.md)).
- A separate app built with only the AAR file, Kotlin 2.1 and the code on this page. Built, not run.
- [examples/first-app](../examples/first-app): GitHub builds it with the library from Maven Central after every change. Also built with Gradle 9.9.4, Android Gradle Plugin
  9.5.3 and Kotlin 2.5.0. Run on the Moto G54: the end of the download (the last 5 MB), checking, converting, a question, a force-stop in the middle
  of the answer; it went on by itself after opening the app.

## Licence

Apache 2.0. An app that contains the library must show the notices in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and [NOTICE](../NOTICE),
for example on its page of open source licences. They are in the package too, in `META-INF/tikaurt`.
