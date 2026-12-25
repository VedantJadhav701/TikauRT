#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Sustained-load (thermal) test: generate tokens back to back for N minutes and
# log speed, temperatures, throttling and CPU clock for every run.
#
# The loop runs on the phone itself (setsid), so it survives the PC-side adb connection dropping.
# It does NOT survive unplugging or replugging USB: Android restarts adbd on every USB power change
# and kills adbd's whole process group, which includes anything started from adb shell (seen in
# logcat: "UsbFfs: connection terminated" then "adbd started"). For an unplugged run, connect with
# Wi-Fi debugging (adb pair / adb connect) with the cable already out, start the test, and leave the cable out.
#
# Usage:
#   scripts/bench/sustained_test.sh start <model.gguf on phone> <minutes> <threads> <label> [prompt_tokens]
#     prompt_tokens > 0 adds prompt processing (prefill) to every run: heavier, hotter load.
#   COOL_BATTERY_C=34 scripts/bench/sustained_test.sh start ...   waits (up to 60 min) on the phone until the
#     battery is at or below that temperature before starting, so runs start from the same conditions.
#   ENGINE=mnn scripts/bench/sustained_test.sh start <model dir in /data/local/tmp/mnn> ...   runs MNN llm_bench instead
#   scripts/bench/sustained_test.sh status
#   scripts/bench/sustained_test.sh pull <label>      # copies CSV to bench/results and prints a summary
#
# Example:
#   scripts/bench/sustained_test.sh start Qwen2.5-1.5B-Instruct-Q4_0.gguf 20 2 qwen1.5b_t2
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1

LLAMA_DIR=/data/local/tmp/llama
cmd="${1:-}"

phone_script() {
  cat <<'EOF'
#!/system/bin/sh
# args: model minutes threads out_csv [prompt_tokens] [cool_battery_c] [engine: llama|mnn]
MODEL=$1; DUR=$(( $2 * 60 )); THREADS=$3; OUT=$4; PROMPT=${5:-0}; COOL=${6:-0}; ENGINE=${7:-llama}
MNN=/data/local/tmp/mnn
cd /data/local/tmp/llama || exit 1

temp_of() {  # $1 = sensor name (CPU, SKIN, BATTERY)
  dumpsys thermalservice | sed -n '/Current temperatures from HAL/,/Current cooling/p' \
    | grep "mName=$1," | head -1 | sed 's/.*mValue=\([0-9.]*\).*/\1/'
}
cooling_of() {  # $1 = cooling device name
  dumpsys thermalservice | sed -n '/Current cooling devices from HAL/,/thresholds/p' \
    | grep "mName=$1}" | head -1 | sed 's/.*mValue=\([0-9]*\).*/\1/'
}

waited=0
if [ "$COOL" -gt 0 ]; then
  while [ "$waited" -lt 3600 ]; do
    b=$(temp_of BATTERY); b=${b%%.*}
    [ -n "$b" ] && [ "$b" -le "$COOL" ] && break
    sleep 30; waited=$((waited + 30))
  done
fi
echo "$waited" > "$OUT.waited"
echo "t_sec,tg_tps,thermal_status,cpu_c,skin_c,battery_c,cpu7_khz,cpufreq_cool_1,usb_powered,pp_tps" > "$OUT"
start=$(date +%s)
while :; do
  now=$(date +%s); el=$((now - start))
  [ "$el" -ge "$DUR" ] && break
  if [ "$ENGINE" = mnn ]; then
    LD_LIBRARY_PATH=$MNN $MNN/llm_bench -m "$MNN/$MODEL/config.json" -a cpu -t "$THREADS" -p "$PROMPT" -n 128 -rep 1 > run.md 2>/dev/null &
  else
    ./llama-bench -m "$MODEL" -t "$THREADS" -p "$PROMPT" -n 128 -r 1 -o csv > run.csv 2>/dev/null &
  fi
  pid=$!
  sleep 5  # sample the clock while the run is generating, not between runs
  freq=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq 2>/dev/null)
  wait $pid
  # llama-bench writes one row per test: prompt (n_gen=0) and/or generation (n_prompt=0)
  if [ "$ENGINE" = mnn ]; then
    # markdown table rows: | model | size | backend | threads | precision | test | t/s |
    speeds=$(awk -F'|' '/\| *(pp|tg)[0-9]+ *\|/ {
        t = $(NF-2); gsub(/ /, "", t); split($(NF-1), v, " "); if (t ~ /^tg/) tg = v[1]; else pp = v[1] }
      END { print tg "," pp }' run.md)
  else
  speeds=$(awk -F, '
    NR==1 { for (i = 1; i <= NF; i++) { h = $i; gsub(/"/, "", h); col[h] = i } next }
    { gsub(/"/, ""); if ($col["n_gen"] > 0) tg = $col["avg_ts"]; else pp = $col["avg_ts"] }
    END { print tg "," pp }' run.csv)
  fi
  tps=${speeds%%,*}; pps=${speeds#*,}
  st=$(dumpsys thermalservice | grep -m1 "^Thermal Status" | sed 's/[^0-9]//g')
  usb=$(dumpsys battery | grep -m1 "USB powered" | sed 's/.*: //')
  echo "$el,$tps,$st,$(temp_of CPU),$(temp_of SKIN),$(temp_of BATTERY),$freq,$(cooling_of thermal-cpufreq-1),$usb,$pps" >> "$OUT"
done
echo done > "$OUT.done"
EOF
}

case "$cmd" in
  start)
    model="$2"; minutes="$3"; threads="$4"; label="$5"; prompt="${6:-0}"
    tmp="$(mktemp)"
    phone_script > "$tmp"
    local_tmp="$tmp"; command -v cygpath >/dev/null && local_tmp="$(cygpath -m "$tmp")"
    "$ADB" push "$local_tmp" "$LLAMA_DIR/sustained.sh" >/dev/null
    rm -f "$tmp"
    "$ADB" shell "chmod 755 $LLAMA_DIR/sustained.sh; rm -f $LLAMA_DIR/$label.csv*"
    # setsid: own session, so adbd cannot kill it when USB disconnects (nohup alone is not enough).
    timeout 20 "$ADB" shell "cd $LLAMA_DIR && setsid nohup ./sustained.sh $model $minutes $threads $LLAMA_DIR/$label.csv $prompt ${COOL_BATTERY_C:-0} ${ENGINE:-llama} < /dev/null > /dev/null 2>&1 & echo \$! > $LLAMA_DIR/$label.csv.pid" || true
    echo "Started '$label': $model, $minutes min, $threads threads, prompt $prompt tokens. Do not plug or unplug USB until it finishes."
    echo "Check with: scripts/bench/sustained_test.sh status   |   collect with: scripts/bench/sustained_test.sh pull $label"
    ;;
  status)
    "$ADB" shell "cd $LLAMA_DIR && for f in *.csv; do [ -f \"\$f\" ] || continue; n=\$(( \$(wc -l < \"\$f\") - 1 )); d=running; if [ -f \"\$f.done\" ]; then d=finished; elif [ -f \"\$f.pid\" ] && ! kill -0 \$(cat \"\$f.pid\") 2>/dev/null; then d=DIED; fi; echo \"\$f: \$n runs, \$d\"; tail -1 \"\$f\"; done" | tr -d '\r'
    ;;
  pull)
    label="$2"
    mkdir -p "$REPO_ROOT/bench/results"
    dest="$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_sustained_${label}.csv"
    local_dest="$dest"; command -v cygpath >/dev/null && local_dest="$(cygpath -m "$dest")"
    "$ADB" pull "$LLAMA_DIR/$label.csv" "$local_dest" >/dev/null
    echo "Saved $dest"
    awk -F, 'NR > 1 && $2 != "" {
        m = int($1 / 60); s[m] += $2; n[m]++; if (m > maxm) maxm = m; if ($4 > maxc) maxc = $4
        if (first == "") first = $2; last = $2; if ($3 > maxst) maxst = $3
      }
      END {
        printf "minute  avg tok/s\n"
        for (i = 0; i <= maxm; i++) if (i in n) printf "%6d  %8.2f\n", i, s[i] / n[i]
        printf "\nfirst run %.2f tok/s, last run %.2f tok/s (%.0f%% change)\n", first, last, (last - first) / first * 100
        printf "max CPU temp %.1f C, max thermal status %d\n", maxc, maxst
      }' "$dest"
    ;;
  *)
    sed -n '4,/^[^#]/{/^#/p}' "$0"
    exit 2
    ;;
esac
