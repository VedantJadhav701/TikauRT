# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Runs on the phone: TikauRT, llama.cpp and MNN in turns, Qwen2.5-1.5B in 4 bits, 2 threads on the two fast cores, prompt of 512 tokens and
# 64 written tokens. Every round starts with another engine. Needs the tools and models of the bench/results pages in the usual places.
#   adb push scripts/bench/side_by_side_phone.sh /data/local/tmp/tikau/ && adb shell sh /data/local/tmp/tikau/side_by_side_phone.sh [rounds]
# One line per run: round, engine, battery temperature x10, peak private memory in MB, prompt tok/s, writing tok/s
D=/data/local/tmp; O=$D/tikau/sbs.out
run() {
  T=$(dumpsys battery | grep temperature | tr -dc 0-9)
  case $1 in
    tikaurt) cd $D/tikau; ./tikau_bench Qwen2.5-1.5B-Instruct-Q4_0.tikau.gguf -p 512 -n 64 -r 1 -t 2 --cpus 6,7 --kv-f16 > $O 2>&1 & ;;
    llama) cd $D/llama; LD_LIBRARY_PATH=lib:. taskset c0 ./llama-bench -m Qwen2.5-1.5B-Instruct-Q4_0.gguf -p 512 -n 64 -r 1 -t 2 > $O 2>&1 & ;;
    mnn|mnn-mmap) cd $D/mnn; M=0; [ $1 = mnn ] || M=1; LD_LIBRARY_PATH=. taskset c0 ./llm_bench -m Qwen2.5-1.5B-Instruct-MNN/config.json -p 512 -n 64 -t 2 -rep 1 -mmp $M -load false > $O 2>&1 & ;;
  esac
  P=$!; MAX=0
  while kill -0 $P 2>/dev/null; do
    A=$(grep RssAnon /proc/$P/status 2>/dev/null | tr -dc 0-9); [ "${A:-0}" -gt $MAX ] && MAX=$A; sleep 0.5
  done
  V=$(grep -E 'pp ?512|tg ?64' $O | tr -d '*' | awk -F'|' '{ for (i = NF; i > 0; --i) if ($i ~ /[0-9]\.[0-9]/) { split($i, a, " "); printf ",%s", a[1]; break } }')
  echo "$R,$1,$T,$((MAX / 1024))$V"
  [ -n "$V" ] || tail -4 $O
  sleep 15
}
R=1
while [ $R -le ${1:-4} ]; do
  case $((R % 4)) in 1) L="tikaurt llama mnn mnn-mmap";; 2) L="mnn-mmap mnn llama tikaurt";; 3) L="llama tikaurt mnn-mmap mnn";; 0) L="mnn mnn-mmap tikaurt llama";; esac
  for E in $L; do run $E; done
  R=$((R + 1))
done
rm -f $O
