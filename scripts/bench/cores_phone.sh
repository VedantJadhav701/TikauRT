# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Runs on the phone: TikauRT, llama.cpp and MNN in turns with 2, 4 and 6 cores (the two fast ones first), Qwen2.5-1.5B in 4 bits, prompt of
# 512 tokens and 32 written tokens. "tikaurt-6" is what TikauRT does by itself: 4 small cores help with the prompt, writing stays on the 2
# fast ones; "tikaurt-2" is without them. Needs the tools and models of the bench/results pages in the usual places.
#   adb push scripts/bench/cores_phone.sh /data/local/tmp/tikau/ && adb shell sh /data/local/tmp/tikau/cores_phone.sh "<engine-cores> ..." [rounds]
# One line per run: round, engine, cores, battery temperature x10, prompt tok/s, writing tok/s. Every second round runs backwards.
D=/data/local/tmp; O=$D/tikau/cores.raw; M=${TIKAU_MODEL:-Qwen2.5-1.5B-Instruct-Q4_0.tikau.gguf}
run() {
  T=$(dumpsys battery | grep temperature | tr -dc 0-9); N=${1#*-}
  case $N in 2) C=c0;; 4) C=f0;; 6) C=fc;; esac
  case $1 in
    tikaurt-*) cd $D/tikau; ./tikau_bench $M -p 512 -n 32 -r 1 -t 2 --adapt --helpers $((N - 2)) --kv-f16 > $O 2>&1 ;;
    llama-*) cd $D/llama; LD_LIBRARY_PATH=lib:. taskset $C ./llama-bench -m Qwen2.5-1.5B-Instruct-Q4_0.gguf -p 512 -n 32 -r 1 -t $N > $O 2>&1 ;;
    mnn-*) cd $D/mnn; LD_LIBRARY_PATH=. taskset $C ./llm_bench -m Qwen2.5-1.5B-Instruct-MNN/config.json -p 512 -n 32 -t $N -rep 1 -mmp 1 -load false > $O 2>&1 ;;
  esac
  V=$(grep -E 'pp ?512|tg ?32' $O | tr -d '*' | awk -F'|' '{ for (i = NF; i > 0; --i) if ($i ~ /[0-9]\.[0-9]/) { split($i, a, " "); printf ",%s", a[1]; break } }')
  echo "$R,${1%-*},$N,$T$V"
  [ -n "$V" ] || tail -4 $O
  sleep 5
}
R=1
while [ $R -le ${2:-2} ]; do
  L=$1; [ $((R % 2)) = 1 ] || { L=; for E in $1; do L="$E $L"; done; }
  for E in $L; do run $E; done
  R=$((R + 1))
done
rm -f $O
