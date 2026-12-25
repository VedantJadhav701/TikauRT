# Contributing

Thank you for helping. Reports from other phones are as welcome as code.

## Test it on your phone

Everything so far was measured on one phone. Build [the first app](docs/FIRST_APP.md), use it for a few minutes, and open an issue of the kind
**"It runs / does not run on my phone"**. The most useful: phones with 4 to 6 GB of memory, and other processors than MediaTek's.

## Report a problem

Open an issue and say what you did, what you expected and what happened, with the phone, the Android version and the model. A log helps:
`adb logcat -d -t 500`. Look through it first and remove what is private. For a security problem see [SECURITY.md](SECURITY.md).

## Change the code

1. For anything bigger than a small fix, open an issue first, so that no work is lost.
2. Build and test as in [docs/BUILDING.md](docs/BUILDING.md). On Linux this is enough for the engine:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && (cd build && ./tikau_tests .)
   ```
   An x86 computer runs the plain kernels only. The NEON kernels, the ones for phones, need an arm64 machine or `scripts/phone/test_on_phone.sh`.
3. Open a pull request with one topic. CI builds everything and runs the tests, also with the NEON kernels on an arm64 machine.

What we look at:

- **Same results.** The fast kernels give bit for bit what the plain ones give. A change that alters results on purpose needs a measurement of the
  accuracy (`tikau_run perplexity`).
- **Speed with numbers.** Old and new build in turns, in one session, on the same phone: a phone's speed drifts by up to 20% between sessions.
  Write down also what did not work.
- **No new libraries in the engine.** It is C++17 and the standard library.
- **No copied code** from other projects without its licence and an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **A test** for what you add, in `tests/test_main.cpp` or `android/tikau/src/test`.

New code files start with two lines, your copyright and the licence, as in the other files. CI looks for them.

By contributing you agree that your work is under the [Apache License 2.0](LICENSE).

## Be kind

Criticise the work, not the person. No insults, no harassment. Whoever does not keep to that is asked to stop, and then blocked.
