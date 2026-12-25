# Model download over the internet (2026-12-25)

Moto G54 (Android 15), mobile data, the sample app with `DownloadWorker`, files from Hugging Face. One run each.

| File | What happened | Result |
|---|---|---|
| stories260K, 1.2 MB | app on screen | downloaded, checked and converted in about 2 s |
| the same | background worker, app on the home screen | done |
| Qwen2.5-0.5B-Instruct-Q4_K_M, 398 MB | app left after 2 s, **its process killed at 44%** | went on by itself 25 s later, ready 55 s after the start |

After the last one the app answered "What is the capital of France?" with the new model: "The capital of France is Paris."

The phone received 432 MB for the 398 MB file; the counter includes everything else on the phone and what was on its way when the app was
killed. The process was killed with `am crash` in the background. The 25 s are WorkManager's and Android's, not ours.

Not tested: slow or metered Wi-Fi, a change of network in the middle, other phones. Lost connections, a busy server and a damaged file were
tested from a server on a computer: `scripts/phone/download_test.sh`, `scripts/phone/background_download_test.sh`.
