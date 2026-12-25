# What the small cores cost in battery (2026-12-25)

Moto G54 (Dimensity 7020, 12 GB, Android 15), off the cable, screen on, nothing else in use, battery 96 -> 89% and 40-41 C. Llama-3.2-1B Q4_K_M,
2 threads on the fast cores, with and without four small cores helping.

**In short:** while the screen is on, reading a prompt with the small cores takes 16% less battery, because it is over sooner. The reading
itself, without what the phone uses anyway, costs about the same either way.

| | With 4 helpers | Without |
|---|---|---|
| Prompt speed | 62.3-62.9 tok/s (first block 58.1) | 42.5-42.9 tok/s |
| Power of the whole phone | 3.3 W (first block 3.8) | 2.7-2.9 W |
| **Whole phone, per 1,000 tokens** | **56 J** | **67 J** |
| Above rest, per 1,000 tokens | 29 J | 27 J |

The phone at rest with the screen on: 1.69 W. A thousand tokens are about 0.07% of this battery with helpers and 0.09% without.

## How

`scripts/bench/prompt_energy.sh` runs on the phone by itself. Every block reads the same text amount: 8 prompts of 1,024 tokens. Order: 4 0 0 4 0 4 4 0 helpers, with
two minutes of rest before and after. Current and voltage are read from the battery about once per second
([data](2026-12-25_prompt_energy.csv), [blocks](2026-12-25_prompt_energy_blocks.txt)); `scripts/bench/prompt_energy.js` evaluates them.

| Block | Helpers | Time | Power | Energy | Above rest |
|---|---|---|---|---|---|
| 1 | 4 | 142 s | 3.78 W | 536 J | 297 J |
| 2 | 0 | 194 s | 2.87 W | 557 J | 230 J |
| 3 | 0 | 194 s | 2.91 W | 565 J | 237 J |
| 4 | 4 | 132 s | 3.33 W | 439 J | 216 J |
| 5 | 0 | 192 s | 2.72 W | 523 J | 198 J |
| 6 | 4 | 132 s | 3.29 W | 434 J | 211 J |
| 7 | 4 | 132 s | 3.31 W | 436 J | 214 J |
| 8 | 0 | 192 s | 2.87 W | 550 J | 226 J |

- **The first block is an outlier:** slower and with more power than the other three with helpers. We do not know why; something else may have
  been running soon after the cable was pulled. It is included. Without it the saving is 20%.
- **Above rest** the two are within the scatter of the blocks: 29 against 27 J with the first block, 26 against 27 J without it.

## How far to trust it

- One run, one model, one phone. The comparison is sounder than the absolute numbers.
- Android's charge counter only follows the battery percentage, in steps of 1% of a new battery's capacity. Between regular steps the measured current
  adds up to 83-85% of that, at any load. An aged battery (987 charge cycles) would explain it; a sensor that reads too low would as well, and then
  all energies are higher by the same factor.
- With the screen off the phone uses less at rest, so the advantage of being done sooner would be smaller. In the background the engine uses
  no helpers on this phone anyway when Android leaves it only small cores.
- Writing uses the same cores as before; its cost was not measured.
