#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Memory test: run a benchmark command on the phone and sample its memory twice a second.
# Splits resident memory into file-backed (model mmap; Android can drop and reload it)
# and anonymous (heap, KV cache; what the low-memory killer counts), plus swap and system MemAvailable.
#
# Usage:
#   scripts/bench/memory_test.sh start <model.gguf on phone> <label> <llama-bench args...>     (llama.cpp)
#   scripts/bench/memory_test.sh run <label> <phone dir> <command...>                        (any engine; LD_LIBRARY_PATH=dir)
#   scripts/bench/memory_test.sh status <label>
#   scripts/bench/memory_test.sh pull <label>      # copies CSV to bench/results and prints peaks
#
# Examples:
#   scripts/bench/memory_test.sh start Qwen2.5-1.5B-Instruct-Q4_0.gguf mmap_p512 -t 4 -p 512 -n 128
#   scripts/bench/memory_test.sh run mnn_t4 /data/local/tmp/mnn ./llm_bench -m Qwen2.5-1.5B-Instruct-MNN/config.json -t 4 -rep 1
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1

LLAMA_DIR=/data/local/tmp/llama
cmd="${1:-}"

phone_script() {
  cat <<'EOF'
#!/system/bin/sh
# args: out_csv workdir command...
OUT=$1; cd "$2" || exit 1; shift 2
export LD_LIBRARY_PATH=$PWD
kb() { grep -m1 "^$1:" "$2" 2>/dev/null | awk '{print $2}'; }
echo "t_ms,rss_kb,rss_anon_kb,rss_file_kb,swap_kb,sys_avail_kb,sys_swapfree_kb,oom_score_adj" > "$OUT"
"$@" > "$OUT.bench" 2>"$OUT.err" &
pid=$!
t0=$(date +%s%3N)
while kill -0 $pid 2>/dev/null; do
  s=/proc/$pid/status
  t=$(( $(date +%s%3N) - t0 ))
  echo "$t,$(kb VmRSS $s),$(kb RssAnon $s),$(kb RssFile $s),$(kb VmSwap $s),$(kb MemAvailable /proc/meminfo),$(kb SwapFree /proc/meminfo),$(cat /proc/$pid/oom_score_adj 2>/dev/null)" >> "$OUT"
  sleep 0.5
done
wait $pid; echo "exit=$?" > "$OUT.done"
EOF
}

case "$cmd" in
  start)
    model="$2"; label="$3"; shift 3
    exec "$0" run "$label" "$LLAMA_DIR" ./llama-bench -m "$model" "$@" -r 1 -o csv
    ;;
  run)
    label="$2"; dir="$3"; shift 3
    tmp="$(mktemp)"; phone_script > "$tmp"
    local_tmp="$tmp"; command -v cygpath >/dev/null && local_tmp="$(cygpath -m "$tmp")"
    "$ADB" push "$local_tmp" "$LLAMA_DIR/memtest.sh" >/dev/null; rm -f "$tmp"
    "$ADB" shell "chmod 755 $LLAMA_DIR/memtest.sh; rm -f $LLAMA_DIR/mem_$label.csv*"
    # setsid: survives USB resets under multi-thread load
    timeout 20 "$ADB" shell "cd $LLAMA_DIR && setsid nohup ./memtest.sh $LLAMA_DIR/mem_$label.csv $dir $* < /dev/null > /dev/null 2>&1 &" || true
    echo "Started memory test '$label'."
    ;;
  status)
    timeout 20 "$ADB" shell "cd $LLAMA_DIR; f=mem_$2.csv; echo \$(( \$(wc -l < \$f) - 1 )) samples; cat \$f.done 2>/dev/null || echo running" | tr -d '\r'
    ;;
  pull)
    label="$2"
    mkdir -p "$REPO_ROOT/bench/results"
    dest="$REPO_ROOT/bench/results/$(date +%Y-%m-%d)_memory_${label}.csv"
    local_dest="$dest"; command -v cygpath >/dev/null && local_dest="$(cygpath -m "$dest")"
    "$ADB" pull "$LLAMA_DIR/mem_$label.csv" "$local_dest" >/dev/null
    echo "Saved $dest"
    "$ADB" shell "cat $LLAMA_DIR/mem_$label.csv.done"
    "$ADB" shell "cat $LLAMA_DIR/mem_$label.csv.bench" | tr -d '\r"' | awk -F, '
      NR==1 && !/avg_ts/ { raw = 1 }
      raw { print; next }
      NR==1 { for (i = 1; i <= NF; i++) c[$i] = i; next }
      { printf "bench: n_prompt=%s n_gen=%s n_ctx_tokens=%s -> %.2f tok/s\n", $c["n_prompt"], $c["n_gen"], $c["n_prompt"]+$c["n_gen"], $c["avg_ts"] }'
    awk -F, 'NR>1 { if ($2>r) r=$2; if ($3>a) a=$3; if ($4>f) f=$4; if ($5>s) s=$5;
                    if (m=="" || $6<m) m=$6; if (n==0) first=$6; n++; adj=$8 }
             END { printf "samples %d\npeak RSS %.0f MB (anon %.0f MB, file %.0f MB), peak swap %.0f MB\n", n, r/1024, a/1024, f/1024, s/1024;
                   printf "system MemAvailable: %.0f MB at start, %.0f MB lowest\noom_score_adj %s\n", first/1024, m/1024, adj }' "$dest"
    ;;
  *)
    sed -n '4,/^[^#]/{/^#/p}' "$0"; exit 1 ;;
esac
