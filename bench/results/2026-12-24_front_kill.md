# Why Android killed the app on screen: the test did it (2026-12-24)

In the [stress runs](2026-12-24_app_stress.md) Android killed the app on screen in 10 of 10 runs. `scripts/phone/front_kill.sh` repeats that with the
memory taken in two ways, while the app writes a 450-token answer on screen (Moto G54, Llama-3.2-1B, plugged in):

| Who takes the memory (256 MB at a time) | Runs | Our app | Same text |
|---|---|---|---|
| `mie_memhog`, started from `adb shell` | 3 | **died in all 3** (as in the 10 before) | 2 of 2 checked |
| `HogService`, an ordinary background process of an app (oom_adj 500) | 7 | **lived in all 7**: Android killed the memory hog | 7 of 7 |

The hog app was killed at 5.1 to 5.9 GB, with 2.8 to 3.5 GB available at its last reading. The shell hog got to 7.9 GB in the two runs with a
full log; by then Android had killed 62 and 52 processes, our app last.

## Why

Android's low-memory killer (lmkd) goes down its list from the least important process to the app on screen, and stops when the
pressure stops. The list holds only processes that Android started as apps. A process from `adb shell` is not on it, so lmkd can never
remove the cause and works its way down to our app (oom_adj 0). The reason it logged for our app, both times we recorded it: "kswapd is busy
and watermark low", that is, memory is taken faster than the kernel can free it. (The order is from the source of
[Android 15's lmkd](https://android.googlesource.com/platform/system/memory/lmkd/+/refs/heads/android15-release/lmkd.cpp);
this phone runs Motorola's version, whose reasons differ. The runs above fit it.)

So the earlier guess, that "available" memory counts our own weights, is not needed to explain the kills.

## What follows

- **On screen, the app is much safer than the stress runs suggested.** The 10 kills stay useful as a test of saving: every answer survived.
- **In the background it is still killed**, and there the saved session is the protection.
- **The memory rule stays as it is.** It did not act in any of these runs either: MemAvailable never came near its first line (968 MB) before
  Android had acted. On this 12 GB phone it is unproven; a 4 GB phone is where it could matter.

## Not shown

One phone with 12 GB. A hog in the background only; memory taken by the system itself or by a camera is different. The hog runs under our own
app's user id, in a separate process.
