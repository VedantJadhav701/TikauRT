#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# TikauRT against llama.cpp under sustained load, side by side: the same GGUF model, 2 threads on the two big cores, FP16
# KV cache, rounds of <prompt> + 128 written tokens back to back. Order A B B A, so that neither engine always runs on
# the warmer phone, and before each run the phone cools to the same battery temperature (or 20 min at most).
#   scripts/bench/compare_sustained.sh start [minutes per run = 20] [prompt tokens = 128] [longest cooling break, s = 1200]   about 2 h with the default
#   scripts/bench/compare_sustained.sh status | pull | stop
# Runs detached on the phone, plugged in, screen kept on (the setting is put back at the end). Leave the phone alone:
# other apps change the result. Waits for stress_app.sh if that is running. Stops by itself when the battery reaches 45 C. MODEL=<name without .gguf> picks another model.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
MODEL="${MODEL:-Llama-3.2-1B-Instruct-Q4_K_M}"
D=$PHONE_DIR
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

case "${1:-}" in
start)
  "$ADB" shell "[ -s $D/cmp.pid ] && kill -0 \$(cat $D/cmp.pid) 2>/dev/null" && { echo "already running"; exit 1; }
  TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
  cat > "$TMP" <<'PHONE'
# <model> <minutes> <prompt tokens> <longest cooling break, s>
cd "$(dirname "$0")" || exit 1
M=$1; SECS=$(($2 * 60)); PP=$3; MAXW=$4; OUT=cmp.csv; COOL=34; HOT=45
echo $$ > cmp.pid
while [ -s stress.pid ] && kill -0 $(cat stress.pid) 2>/dev/null; do sleep 10; done
OLD=$(settings get global stay_on_while_plugged_in)
cleanup() { [ -n "$G" ] && kill -9 $G 2>/dev/null; settings put global stay_on_while_plugged_in "$OLD"; rm -f cmp.pid cmp.raw; }
trap 'cleanup; exit 1' INT TERM HUP
svc power stayon true
# A still picture on screen: a live wallpaper on the home screen can take half a core.
am start -n dev.tikaurt.testapp/.MainActivity >/dev/null 2>&1
bat() { echo $(($(dumpsys battery | grep -m1 temperature | grep -oE "[0-9]+") / 10)); }
echo "run,engine,t_sec,tg_tps,pp_tps,battery_c,cpu7_khz_avg,round_s,peak_anon_mb" > $OUT
R=0; T00=$(date +%s)
for E in ours llama llama ours; do
  R=$((R + 1)); W=0
  while [ "$(bat)" -gt $COOL ] && [ $W -lt $MAXW ]; do sleep 20; W=$((W + 20)); done
  echo "run $R $E: starts at $(($(date +%s) - T00)) s, waited $W s, battery $(bat) C" >> cmp.log
  T0=$(date +%s)
  while :; do
    T=$(($(date +%s) - T0)); [ $T -ge $SECS ] && break
    B=$(bat); if [ "$B" -ge $HOT ]; then echo "too hot ($B C), stopped" >> cmp.log; cleanup; exit 1; fi
    if [ $E = ours ]; then ./tikau_bench $M.tikau.gguf -p $PP -n 128 -r 1 -t 2 --cpus 6,7 --kv-f16 --csv > cmp.raw 2>/dev/null &
    else taskset c0 ../llama/llama-bench -m $PWD/$M.gguf -p $PP -n 128 -r 1 -t 2 -o csv > cmp.raw 2>/dev/null & fi
    G=$!; F=0; N=0; A=0
    while kill -0 $G 2>/dev/null; do
      sleep 1
      F=$((F + $(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq))); N=$((N + 1))
      a=$(grep RssAnon /proc/$G/status 2>/dev/null | grep -oE "[0-9]+"); [ "${a:-0}" -gt $A ] && A=$a
    done
    wait $G; G=
    if [ $E = ours ]; then S=$(awk -F, '$4 ~ /^tg/ { t = $5 } $4 ~ /^pp/ { p = $5 } END { print t "," p }' cmp.raw)
    else S=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) { h = $i; gsub(/"/, "", h); c[h] = i } next }
      { gsub(/"/, ""); if ($c["n_gen"] > 0) t = $c["avg_ts"]; else p = $c["avg_ts"] } END { print t "," p }' cmp.raw); fi
    echo "$R,$E,$T,$S,$(bat),$((F / N)),$(($(date +%s) - T0 - T)),$((A / 1024))" >> $OUT
    [ "$S" = "," ] && { echo "no result from $E" >> cmp.log; cleanup; exit 1; }
  done
done
echo "done after $(($(date +%s) - T00)) s" >> cmp.log
cleanup
PHONE
  "$ADB" push "$(win "$TMP")" "$D/cmp_phone.sh" >/dev/null
  "$ADB" push "$(win "$REPO_ROOT/build/android-arm64/tikau_bench")" "$D/" >/dev/null
  "$ADB" shell "cd $D && chmod 755 tikau_bench && ls $MODEL.gguf $MODEL.tikau.gguf ../llama/llama-bench >/dev/null && rm -f cmp.log cmp.csv"
  # setsid: its own session, so that adbd restarting (plug, unplug) does not end it.
  timeout 15 "$ADB" shell "cd $D && setsid nohup sh cmp_phone.sh $MODEL ${2:-20} ${3:-128} ${4:-1200} </dev/null >/dev/null 2>&1 &" || true
  echo "started; check with: scripts/bench/compare_sustained.sh status"
  ;;
status) "$ADB" shell "cd $D && cat cmp.log; tail -n 2 cmp.csv; [ -f cmp.pid ] && echo running || echo not running" ;;
stop) "$ADB" shell "cd $D && [ -s cmp.pid ] && kill \$(cat cmp.pid)" ;;
pull)
  out="$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_compare_sustained.csv"
  "$ADB" pull "$D/cmp.csv" "$(win "$out")" >/dev/null
  "$ADB" shell "cat $D/cmp.log"
  # Per run: the first 5 and the last 5 minutes, without the first round (clock still rising).
  awk -F, 'NR > 1 { r = $1; name[r] = $2; if ($3 > end[r]) end[r] = $3; n = ++cnt[r]; t[r, n] = $3; g[r, n] = $4; p[r, n] = $5; if ($9 > mem[r]) mem[r] = $9 }
    END { for (r = 1; r in name; ++r) { a = b = c = d = x = y = 0
      for (i = 2; i <= cnt[r]; ++i) { if (t[r, i] < 300) { a += g[r, i]; b += p[r, i]; ++x } if (t[r, i] > end[r] - 300) { c += g[r, i]; d += p[r, i]; ++y } }
      printf "run %d %-5s %3d rounds  write %.2f -> %.2f  prompt %.2f -> %.2f tok/s  peak private %d MB\n", r, name[r], cnt[r], x ? a / x : 0, y ? c / y : 0, x ? b / x : 0, y ? d / y : 0, mem[r] } }' "$out"
  ;;
*) sed -n '4,/^[^#]/{/^#/p}' "$0"; exit 1 ;;
esac
