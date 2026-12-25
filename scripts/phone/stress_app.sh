#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Is a chat ever lost? The test app under real trouble, then long chats. ANDROID WILL CLOSE BACKGROUND APPS.
#   scripts/phone/stress_app.sh start [runs = 50] [chat minutes = 30] [hard limit, h = 6.5]    waits for compare_sustained.sh if that is running
#   scripts/phone/stress_app.sh status | pull | stop
# Each run asks for a 450-token answer and disturbs it at a random moment:
#   lmk    the app goes to the background and memory is filled (tikau_memhog) until Android's low-memory killer takes the app
#   front  memory is filled down to 400 MB while the app stays on screen (the engine's Tight and Critical levels)
#   kill   SIGKILL at any moment, loading, prompt and saving included; every other one is killed a second time
# If the app died it is opened again with the same request. The finished text must be that of an undisturbed run.
# Prompt + answer stay under 512 positions, so not even the Critical level may change the text.
# Then one chat per model: questions back to back in one process, every 4th answer with a trip to the home screen; the
# same question must get the same answer each time. (The app has no chat history: each question starts afresh.)
# Runs detached on the phone: unlocked, plugged in, left alone. Needs the debug app, its three models, and the Android build.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
D=$PHONE_DIR
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

case "${1:-}" in
start)
  "$ADB" shell "[ -s $D/stress.pid ] && kill -0 \$(cat $D/stress.pid) 2>/dev/null" && { echo "already running"; exit 1; }
  TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
  cat > "$TMP" <<'PHONE'
# <runs> <chat minutes> <hard limit, s>
cd "$(dirname "$0")" || exit 1
RUNS=$1; CHAT=$(($2 * 60)); END=$(($(date +%s) + $3))
A=dev.tikaurt.testapp; F=/sdcard/Android/data/$A/files; L=$F/app_log.txt; X=$F/exit_log.csv
LLAMA=Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf; GEMMA=google_gemma-3-1b-it-Q4_K_M.tikau.gguf; QWEN=Qwen2.5-0.5B-Instruct-Q4_K_M.tikau.gguf
echo $$ > stress.pid; G=; OLD=
say() { echo "$(date +%H:%M:%S) $*" >> stress.log; }
cleanup() { [ -n "$G" ] && kill -9 $G 2>/dev/null; [ -n "$OLD" ] && settings put global stay_on_while_plugged_in "$OLD"; rm -f stress.pid hog.txt new.txt; }
trap 'say stopped; cleanup; exit 1' INT TERM HUP
while [ -s cmp.pid ] && kill -0 $(cat cmp.pid) 2>/dev/null; do sleep 5; done
OLD=$(settings get global stay_on_while_plugged_in)
svc power stayon true
bat() { echo $(($(dumpsys battery | grep -m1 temperature | grep -oE "[0-9]+") / 10)); }
avail() { echo $(($(grep MemAvailable /proc/meminfo | grep -oE "[0-9]+") / 1024)); }
late() { [ $(date +%s) -ge $END ]; }
cool() { [ $(bat) -lt 43 ] && return; say "cooling from $(bat) C"; while [ $(bat) -gt 39 ] && ! late; do sleep 20; done; }
ask() { am start -n $A/.MainActivity --es model $1 --es action generate --ei threads 2 --es prompt "$2" --ei n $3 --ez keep $4 >/dev/null 2>&1; }
mark() { N=$(wc -l < $L); }
fresh() { tail -n +$((N + 1)) $L; }
# Wait for the answer that began after mark: 0 done, 1 the app is gone, 2 failed or too slow.
finish() {
  i=0
  while [ $i -lt $1 ]; do
    fresh > new.txt
    grep -q "memory after generate" new.txt && return 0
    grep -q " failed: " new.txt && return 2
    [ $i -gt 5 ] && [ -z "$(pidof $A)" ] && return 1
    sleep 1; i=$((i + 1))
  done; return 2
}
text() { grep "  output: " new.txt | tail -1 | sed 's/^.*  output: //' | md5sum | cut -c1-12; }
wrote() { grep "  generate: " new.txt | tail -1 | sed 's/.*wrote \([0-9]*\) tok.*/\1/'; }
q() { case $1 in
  0) echo "Write a very long and detailed story about a ship captain who discovers an unknown island. Describe every day.";;
  1) echo "Explain step by step how a car engine works, in great detail, with a section for every part.";;
  2) echo "Write a long travel guide for Kerala with a section for every day of two weeks.";;
  3) echo "What is the difference between weather and climate? Give examples.";;
  4) echo "Give me ten tips for a better night of sleep and explain each one.";;
  5) echo "Write a dialogue between a teacher and a student about black holes.";;
esac; }
m() { [ $1 = 0 ] && echo $LLAMA || echo $GEMMA; }

say "start: battery $(bat) C, available $(avail) MB"
mark
# The answers nobody disturbs.
for k in 0 1; do for j in 0 1 2; do
  mark; ask $(m $k) "$(q $j)" 450 false
  finish 180 || { say "reference $k$j did not finish"; tail -5 new.txt >> stress.log; cleanup; exit 1; }
  eval "REF$k$j=$(text); LEN$k$j=$(wrote)"; eval "say \"reference $k$j: \$REF$k$j, \$LEN$k$j tokens\""
  cool
done; done

[ -s stress.csv ] || echo "run,kind,model,question,after_s,deaths,reasons,avail_mb,back_written,wrote,levels,verdict,battery_c,took_s" > stress.csv
R=0; BAD=0
while [ $R -lt $RUNS ] && ! late; do
  R=$((R + 1)); T0=$(date +%s); k=$((RANDOM % 2)); j=$((RANDOM % 3)); DEAD=0; AV=; LV=
  case $((R % 5)) in 1|3) K=lmk;; 2) K=front;; *) K=kill;; esac
  am force-stop $A; mark; N0=$N; X0=$(wc -l < $X)
  ask $(m $k) "$(q $j)" 450 false
  if [ $K = kill ]; then W=$((RANDOM % 30 + 1)); else W=$((RANDOM % 10 + 4)); fi
  sleep $W; P=$(pidof $A)
  if fresh | grep -q "memory after generate"; then K=$K-late; fi
  case $K in
  lmk) input keyevent 3; sleep 1; ./tikau_memhog $P 12000 300 8 256 > hog.txt 2>&1 & G=$!; wait $G; G=;;
  front) ./tikau_memhog $P 12000 400 12 256 > hog.txt 2>&1 & G=$!; wait $G; G=;;
  kill) run-as $A kill -9 $P; sleep 1;;
  esac
  case $K in lmk|front) AV=$(grep available hog.txt | tail -1 | sed 's/.*available *\([0-9]*\).*/\1/');; esac
  BACK=
  if [ "$(pidof $A)" != "$P" ]; then
    DEAD=1; ask $(m $k) "$(q $j)" 450 false
    if [ $K = kill ] && [ $((R % 2)) = 0 ]; then
      sleep $((RANDOM % 15 + 2)); P=$(pidof $A)
      if ! fresh | grep -q "memory after generate"; then run-as $A kill -9 $P; DEAD=2; sleep 1; ask $(m $k) "$(q $j)" 450 false; fi
    fi
  else am start -n $A/.MainActivity >/dev/null 2>&1; fi
  finish 240; S=$?
  if [ $S = 1 ]; then DEAD=$((DEAD + 1)); ask $(m $k) "$(q $j)" 450 false; finish 240; S=$?; fi
  BACK=$(grep "went on after" new.txt | tail -1 | sed 's/.*prompt + \([0-9]*\) written.*/\1/')
  grep -qi "memory tight" new.txt && LV=tight; grep -qi "memory critical" new.txt && LV=${LV}critical
  RE=$(tail -n +$((X0 + 1)) $X | cut -d, -f2 | grep -v USER_REQUESTED | tr '\n' ' ')
  eval "WANT=\$REF$k$j"
  if [ $S != 0 ]; then V=LOST; elif [ "$(text)" = "$WANT" ]; then V=ok; else V=DIFFERENT; fi
  [ $V = ok ] || { BAD=$((BAD + 1)); cp new.txt stress_bad_$R.txt; cp hog.txt stress_bad_$R.hog 2>/dev/null; }
  echo "$R,$K,$k,$j,$W,$DEAD,$RE,$AV,$BACK,$(wrote),$LV,$V,$(bat),$(($(date +%s) - T0))" >> stress.csv
  cool; sleep 3
done
say "stress: $R runs, $BAD bad"

echo "model,t_s,question,wrote,prompt_tps,write_tps,anon_mb,home_trip,verdict,battery_c" > chats.csv
for M in $LLAMA $GEMMA $QWEN; do
  [ $CHAT -gt 0 ] || break
  am force-stop $A; T0=$(date +%s); n=0; KEEP=false; P=
  while T=$(($(date +%s) - T0)); [ $T -lt $CHAT ] && ! late; do
    j=$((n % 6)); H=0; mark; ask $M "$(q $j)" 300 $KEEP; KEEP=true
    [ $((n % 4)) = 3 ] && { H=1; sleep 5; input keyevent 3; sleep 8; am start -n $A/.MainActivity >/dev/null 2>&1; }
    finish 180; S=$?; [ -z "$P" ] && P=$(pidof $A)
    if [ $n -lt 6 ]; then eval "C$j=$(text)"; fi
    eval "WANT=\$C$j"
    if [ $S != 0 ]; then V=LOST; elif [ "$(pidof $A)" != "$P" ]; then V=DIED; P=$(pidof $A); elif [ "$(text)" = "$WANT" ]; then V=ok; else V=DIFFERENT; fi
    [ $V = ok ] || cp new.txt chat_bad_$M.$n.txt
    SP=$(grep "  generate: " new.txt | tail -1 | sed 's/.* tok, \([0-9.]*\) tok.s | wrote [0-9]* tok, \([0-9.]*\) tok.*/\1,\2/')
    echo "$M,$T,$j,$(wrote),$SP,$(grep "memory after generate" new.txt | tail -1 | sed 's/.*anon \([0-9]*\) MB.*/\1/'),$H,$V,$(bat)" >> chats.csv
    n=$((n + 1)); [ $V = LOST ] && KEEP=false
  done
  say "chat $M: $n answers in $(($(date +%s) - T0)) s, not ok: $(grep "^$M" chats.csv | grep -vc ",ok,")"
done
input keyevent 3
say "done, battery $(bat) C"
cleanup
PHONE
  "$ADB" push "$(win "$TMP")" "$D/stress_phone.sh" >/dev/null
  "$ADB" push "$(win "$REPO_ROOT/build/android-arm64/tikau_memhog")" "$D/" >/dev/null
  "$ADB" shell "cd $D && chmod 755 tikau_memhog && rm -f stress.log stress.csv chats.csv stress_bad_* chat_bad_*"
  timeout 15 "$ADB" shell "cd $D && setsid nohup sh stress_phone.sh ${2:-50} ${3:-30} $(awk "BEGIN { print int(${4:-6.5} * 3600) }") </dev/null >/dev/null 2>&1 &" || true
  echo "started; check with: scripts/phone/stress_app.sh status"
  ;;
status) "$ADB" shell "cd $D && cat stress.log 2>/dev/null; tail -n 3 stress.csv chats.csv 2>/dev/null; [ -f stress.pid ] && echo running || echo not running" ;;
stop) "$ADB" shell "cd $D && [ -s stress.pid ] && kill \$(cat stress.pid)" ;;
pull)
  for f in stress chats; do "$ADB" pull "$D/$f.csv" "$(win "$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_app_$f.csv")" >/dev/null; done
  "$ADB" shell "cd $D && cat stress.log; ls stress_bad_* chat_bad_* 2>/dev/null"
  awk -F, 'NR > 1 { n[$2]++; d[$2] += $6 > 0; k[$2] += $6; o[$2] += $12 == "ok" } END { for (x in n) printf "%-10s %2d runs, app died in %2d (%d times), text right in %2d\n", x, n[x], d[x], k[x], o[x] }' \
    "$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_app_stress.csv"
  ;;
*) sed -n '4,/^[^#]/{/^#/p}' "$0"; exit 1 ;;
esac
