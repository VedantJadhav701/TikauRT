# Changes

What app developers notice. Details are in the [results](bench/results).

## 0.2.0 (26 December 2026)

- Models by name: `Models["qwen2.5:0.5b"].download(context)` instead of an address and a checksum. Ten models, each with its licence.
- `Models.onPhone(context)`: which of them are on the phone. `ModelDownload.unfinished`: how much of a stopped download is there.
- Chat app: a library of these ten models. Download, stop, go on, delete, and change the model with a tap on its name.
- Chat app: the knot is always tied on the screen, not there at once now and then.

## 0.1.0 (25 December 2026)

The first version on [Maven Central](https://central.sonatype.com/artifact/io.github.vedantjadhav701/tikaurt/0.1.0).

- Chats that go on after the app was closed or killed; several chats; stopping an answer.
- Model download that goes on after an interruption, with checksum and conversion on the phone.
- Answers as JSON by a schema. Questions about a document.
- Llama 3.2, Qwen 2.5 and Gemma 3 as GGUF files.
- A service to copy from the sample that lets an answer be finished while the user does something else.
- Built for phones with 16 KB memory pages too, as Google Play asks (not tried on such a phone yet).
- Small cores help with reading: 26 to 46% faster on the Moto G54.
