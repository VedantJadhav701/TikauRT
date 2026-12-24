# The Android library

Runs a language model inside your app, offline. A chat is saved while it is written: when Android kills the app, the conversation is
still there, and an answer that was cut off goes on where it stopped.

Not published yet: build it from this repository. The package is called `dev.mie` until the first release.

## Add it

```bash
TASKS=:mie:assembleRelease tools/build_app.sh     # android/mie/build/outputs/aar/mie-release.aar (0.4 MB)
```

Copy the file to `app/libs/` and add:

```kotlin
dependencies {
    implementation(files("libs/mie-release.aar"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}
```

Needs Android 10 (API 29) or newer, a 64-bit ARM phone, Kotlin 2.1 or newer.

## Use it

```kotlin
val mie = Mie.load(context, File(context.filesDir, "Llama-3.2-1B-Instruct-Q4_K_M.mie.gguf"))
val chat = mie.chat()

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
| have several chats | `mie.chat("work")`, `mie.chat("recipes")`; one answer is written at a time |
| delete a chat | `chat.clear()` |
| give the memory back | nothing: it happens when the app is in the background and idle |
| end | `mie.close()` |

`android/sample` is a complete app of about 130 lines, part of them for the test script.

## Good to know

- **The model file** is not part of the library. `mie_pack` converts a GGUF file once into the layout the engine reads fastest.
- **What the model sees**: the chat so far, up to `MieOptions.contextTokens` (2048). The oldest turns drop out of its view first; they stay in
  `chat.turns`.
- **Asking something else** instead of continuing a cut-off answer keeps that answer as far as it was saved (at most about 32 tokens are
  missing).
- **Where chats are**: in the app's private storage that is not backed up. They are not encrypted beyond what Android does.
- **Calls** can come from any thread. `Mie.load` takes about a second and does not block the caller.
- **Errors** are a `MieException` with a message that says what is wrong, for example a question longer than the context.

## Tested

On a Moto G54 (Android 15) through the sample app, as a shrunk release build (`tools/library_test.sh`): the same three answers with and
without five force-stops in the middle, stopping an answer, and asking something else after a force-stop. No other phone yet.
