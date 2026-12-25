# Your first app

An Android app with an AI chat that works without internet, and that still has the chat after Android closes the app. You start with an empty
project and change four files. The finished project is in [examples/first-app](../examples/first-app).

**You need**

- Android Studio, and a phone with a 64-bit ARM processor and Android 10 or newer. The emulator on a normal PC does not work.
- About 1 GB of free space on the phone, and Wi-Fi once: the model has 398 MB.

## 1. Get the library

It is not on Maven Central yet, so build it once on your computer. In Android Studio, under *Settings > Languages & Frameworks > Android SDK > SDK Tools*
(tick *Show Package Details*), install **NDK 27.2.12479018** and **CMake 3.22.1**. Then:

```bash
git clone https://github.com/VedantJadhav701/Mobile-inference-engine.git
cd Mobile-inference-engine/android
./gradlew :tikau:publishToMavenLocal
```

This puts the package `io.github.vedantjadhav701:tikaurt:0.1.0` into the folder `.m2` in your home folder, where other projects find it.

- "SDK location not found": set `ANDROID_HOME` to your SDK folder (Android Studio shows it at the top of the page named above).
- "JAVA_HOME is not set": Android Studio brings a JDK, its folder `jbr`. Set `JAVA_HOME` to that. Any JDK from 17 to 25 works.

## 2. Make an empty project

*File > New > New Project > Empty Activity*. Name it `FirstApp`, with the package `com.example.firstapp` and **Minimum SDK: API 29**.

## 3. Add the library

In `settings.gradle.kts`, in the `repositories` of `dependencyResolutionManagement`, add the last line:

```kotlin
    repositories {
        google()
        mavenCentral()
        mavenLocal { content { includeGroup("io.github.vedantjadhav701") } }
    }
```

In `app/build.gradle.kts`, add to `dependencies`:

```kotlin
    implementation("io.github.vedantjadhav701:tikaurt:0.1.0")
```

Press *Sync Now*.

## 4. Allow the download

In `app/src/main/AndroidManifest.xml`, above `<application`:

```xml
    <uses-permission android:name="android.permission.INTERNET" />
```

It is needed once, for the model. The chat itself never uses the internet.

## 5. Write the app

Replace all of `MainActivity.kt` with
[this file](../examples/first-app/app/src/main/java/com/example/firstapp/MainActivity.kt) (about 140 lines, most of them the screen). If your package has
another name, change the first line. The part that matters:

```kotlin
val download = ModelDownload(context, MODEL, SHA256)
download.start().collect { message = "${it.step} the model: ${it.percent} %" }

val tikau = Tikau.load(context, download.file)
val chat = tikau.chat()

if (chat.unfinished) show(chat.resume())   // Android closed the app in the middle of an answer
chat.send("What is a neural network?").collect { answer += it }
```

## 6. Run it

Connect the phone and press *Run*. Tap **Get the model**; it downloads, checks and converts the file, only this once. Then ask something.

## 7. Now try to lose the chat

Ask for something long, like "Tell me about the sun, the moon and the stars". While it writes, kill the app:

```bash
adb shell am force-stop com.example.firstapp
```

Open the app again. The chat is there, and the answer goes on where it stopped.

## What to know

- **This model is small.** Qwen 2.5 0.5B is quick to download and shows how things work, but it often gets facts wrong. Llama 3.2 1B and Gemma 3 1B
  are better and have about 800 MB. Mind [their licences](../THIRD_PARTY_NOTICES.md#models).
- **The download stops when you leave the app** and goes on the next time. How to let it go on in the background:
  [LIBRARY.md](LIBRARY.md#while-the-user-does-something-else).
- **Your app's page of licences** must show [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and [NOTICE](../NOTICE).

## Next

[LIBRARY.md](LIBRARY.md) has the rest: answers as JSON, questions about a document, several chats, and what was tested.

Something in this guide did not work? Please open an issue and say at which step.
