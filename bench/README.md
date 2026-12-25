# Measurements

- `results/`: one page per measurement, named by date and topic. Files with the same name beside it are the raw data. Pages also say what did not work
  and what was not measured. [List of all pages](../docs/TikauRT.md#all-results).
- `devices/`: what `scripts/bench/phone_info.sh` reads from a phone.

The scripts are in [scripts/bench](../scripts/bench) and [scripts/phone](../scripts/phone). Compare speeds only within one session, old and new in turns: a phone's
speed drifts by up to 20% between sessions.
