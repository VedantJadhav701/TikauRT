#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# What Android's battery saver does to the engine: speed in the test app with it off and on, in turns, and answers during which it
# is switched on. The phone is told that it is unplugged (battery saver does not work while charging); that and the battery saver are
# put back at the end, also when the script is stopped or the cable is pulled.
#   scripts/phone/battery_saver_test.sh start [pairs = 3; 0 = only the answers in the background] | status | pull | stop
# Needs the debug app with Llama-3.2-1B and Gemma-3-1B, the phone unlocked and left alone. About 20 minutes for 3 pairs.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
D=$PHONE_DIR
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

case "${1:-}" in
start)
  "$ADB" shell "[ -s $D/saver.pid ] && kill -0 \$(cat $D/saver.pid) 2>/dev/null" && { echo "already running"; exit 1; }
  TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
  cat > "$TMP" <<'PHONE'
# <pairs>
cd "$(dirname "$0")" || exit 1
A=dev.tikaurt.testapp; F=/sdcard/Android/data/$A/files; L=$F/app_log.txt
LLAMA=Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf; GEMMA=google_gemma-3-1b-it-Q4_K_M.tikau.gguf
echo $$ > saver.pid; WAKE=
say() { echo "$(date +%H:%M:%S) $*" >> saver.log; }
back() { trap '' INT TERM HUP; [ -n "$WAKE" ] && kill $WAKE 2>/dev/null; cmd power set-mode 0; dumpsys battery reset; settings put global low_power 0; rm -f saver.pid; say "battery saver $(settings get global low_power), $(dumpsys battery | grep -c 'powered: true') power source"; }
trap 'say stopped; back; exit 1' INT TERM HUP
saver() { cmd power set-mode $1; sleep 3; [ "$(settings get global low_power)" = $1 ] || { say "cannot set battery saver to $1"; back; exit 1; }; }
mark() { N=$(wc -l < $L); }
fresh() { tail -n +$((N + 1)) $L; }
# <text to wait for> <s>
await() { i=0; while [ $i -lt $2 ]; do fresh > saver.new; grep -q "$1" saver.new && return 0; sleep 1; i=$((i + 1)); done; say "no '$1' after $2 s"; return 1; }
speed() {  # <saver> <pair>
  saver $1; am force-stop $A; mark
  am start -n $A/.MainActivity --es model $LLAMA --es action sustained --ei threads 2 --ei minutes 2 --ei delay 5 --ei pp 128 --ei tg 64 >/dev/null 2>&1
  await "sustained end" 200 || return
  C=$(ls -t $F/sustained_*.csv | head -1)
  # median of the rounds
  T=$(tail -n +2 $C | cut -d, -f2 | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }')
  K=$(tail -n +2 $C | cut -d, -f7 | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }')
  P=$(tail -n +2 $C | cut -d, -f3 | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }')
  echo "$2,$1,$T,$P,$(($(wc -l < $C) - 1)),$K,$(($(dumpsys battery | grep -m1 temperature | grep -oE '[0-9]+') / 10)),$(basename $C)" >> saver.csv
}
text() { grep "  output: " saver.new | tail -1 | sed 's/^.*  output: //' | md5sum | cut -c1-12; }
tps() { grep "  generate: " saver.new | tail -1 | sed 's/.*wrote \([0-9]*\) tok, \([0-9.]*\) tok.*/\1 tokens at \2 tok\/s/'; }
answer() {  # <model> <what happens in the middle: none, on, off, away>
  am force-stop $A; mark; Q="Explain step by step how a car engine works, in great detail, with a section for every part."
  am start -n $A/.MainActivity --es model $1 --es action generate --ei threads 2 --es prompt "$Q" --ei n 400 >/dev/null 2>&1
  sleep 12
  P=$(pidof $A)
  case $2 in on) saver 1;; off) saver 0;; away) input keyevent 3;; esac
  await "memory after generate" 240; R=$?
  [ $2 = away ] && am start -n $A/.MainActivity >/dev/null 2>&1
  [ "$P" = "$(pidof $A)" ] && S="same process" || S="process gone"
  say "$1, $2: $([ $R = 0 ] && echo "text $(text), $(tps)" || echo LOST), $S"
}

say "start: battery saver $(settings get global low_power), battery $(dumpsys battery | grep -m1 level | grep -oE '[0-9]+')%"
dumpsys battery unplug
# A phone on battery turns its screen off: the shift key now and then says that somebody is there.
(for i in $(seq 1 200); do sleep 10; [ -f saver.pid ] || exit; input keyevent 59; done) & WAKE=$!
echo "pair,saver,write_tps,prompt_tps,rounds,cpu7_khz,battery_c,file" > saver.csv
for p in $(seq 1 $1); do
  if [ $((p % 2)) = 1 ]; then speed 0 $p; speed 1 $p; else speed 1 $p; speed 0 $p; fi
done
for M in $LLAMA $GEMMA; do
  if [ $1 != 0 ]; then saver 0; answer $M none; answer $M on; answer $M off; fi
  for s in 0 1 1 0; do saver $s; say "battery saver $s:"; answer $M away; done
done
input keyevent 3; back; say done
PHONE
  "$ADB" push "$(win "$TMP")" "$D/saver_phone.sh" >/dev/null
  "$ADB" shell "cd $D && rm -f saver.log saver.csv"
  timeout 15 "$ADB" shell "cd $D && setsid nohup sh saver_phone.sh ${2:-3} </dev/null >/dev/null 2>&1 &" || true
  echo "started; check with: scripts/phone/battery_saver_test.sh status"
  ;;
status) "$ADB" shell "cd $D && cat saver.log saver.csv 2>/dev/null; [ -f saver.pid ] && echo running || echo not running" ;;
stop) "$ADB" shell "cd $D && [ -s saver.pid ] && kill \$(cat saver.pid)" ;;
pull) "$ADB" pull "$D/saver.csv" "$(win "$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_battery_saver.csv")" >/dev/null; "$ADB" shell "cat $D/saver.log" ;;
*) sed -n '4,/^[^#]/{/^#/p}' "$0"; exit 1 ;;
esac
