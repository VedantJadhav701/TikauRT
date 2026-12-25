# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Runs on the phone, off the cable: how much charge does reading prompts cost with and without the small cores helping?
# The same number of tokens in every block (warm-up + 7 prompts of 1,024), blocks in the order 4 0 0 4 0 4 4 0 helpers, two minutes of rest before and after.
#   adb push scripts/bench/prompt_energy.sh /data/local/tmp/tikau/
#   adb shell "cd /data/local/tmp/tikau; setsid nohup sh prompt_energy.sh <model> >/dev/null 2>&1 &"
# Then unplug: it waits for that. Keep the screen on and leave the phone alone (about 27 min). Results: energy.csv (one line per second:
# time, current, voltage, charge counter, temperature) and energy.txt (blocks). Stops when plugged in again.
cd /data/local/tmp/tikau || exit 1
M=$1; REPS=${2:-7}; REST=${3:-120}; NEED=${4:-unplugged}; B=/sys/class/power_supply/battery
powered() { dumpsys battery | grep -q 'powered: true'; }
note() { echo "$(date +%s) $*" >> energy.txt; }
state() { echo "$(dumpsys power 2>/dev/null | grep -m1 -o 'mWakefulness=[A-Za-z]*') $(dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity | grep -o 'u0 [^ ]*')"; }
rm -f energy.csv energy.txt; note "waiting"
if [ $NEED = unplugged ]; then while powered; do sleep 3; done; fi
note "start $M $(state)"; sleep 20
( while :; do echo "$(date +%s),$(cat $B/current_now),$(cat $B/voltage_now),$(cat $B/charge_counter),$(cat $B/temp)"; sleep 1; done >> energy.csv ) & S=$!
rest() { note "begin rest"; sleep $REST; note "end rest"; }
rest
for h in 4 0 0 4 0 4 4 0; do
  if [ $NEED = unplugged ] && powered; then note "plugged in, stopped"; break; fi
  input keyevent KEYCODE_WAKEUP  # keeps the screen from timing out
  sleep 10; note "begin $h $(state)"
  V=$(./tikau_bench $M -p 1024 -n 1 -r $REPS -t 2 --adapt --helpers $h --kv-f16 --csv 2>&1 | grep -oE 'pp[0-9]+,[0-9.]+')
  note "end $h $V"
done
sleep 10; rest; kill $S; note "done $(state)"
