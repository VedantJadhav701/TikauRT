#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Phase 1 gate on the phone: run the unit tests and greedy generation (reference and fast paths) on
# the device, and require the generated token ids to be identical to the desktop build's.
#   scripts/phone/phone_golden.sh <model.gguf in models/> [n_new=32]
# Needs: desktop build (scripts/build_desktop.sh) and Android build (scripts/build_android.sh).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1

MODEL="$1"
N_NEW="${2:-32}"
# Chat format from the model file name (Qwen-style ChatML unless it says Llama 3 or Gemma).
case "$(echo "$MODEL" | tr A-Z a-z)" in
  *llama-3*) U='<|start_header_id|>user<|end_header_id|>\n\n'; A='<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n' ;;
  *gemma*)   U='<start_of_turn>user\n'; A='<end_of_turn>\n<start_of_turn>model\n' ;;
  *)         U='<|im_start|>user\n'; A='<|im_end|>\n<|im_start|>assistant\n' ;;
esac
PROMPTS=(
  "${U}What is the capital of France?${A}"
  "${U}Write a haiku about mobile phones.${A}"
  'Once upon a time, in a small village,'
)

win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
desktop_run() {
  if command -v wsl.exe >/dev/null; then
    wsl.exe -d "$WSL_DISTRO" -- "$(wsl.exe -d "$WSL_DISTRO" -- wslpath -a "$(win "$REPO_ROOT")" | tr -d '\r')/build/desktop/tikau_run" "$@"
  else
    "$REPO_ROOT/build/desktop/tikau_run" "$@"
  fi
}

"$ADB" shell "mkdir -p $PHONE_DIR"
for f in tikau_run tikau_tests; do "$ADB" push "$(win "$REPO_ROOT/build/android-arm64/$f")" "$PHONE_DIR/" >/dev/null; done
if ! "$ADB" shell "[ -f $PHONE_DIR/$MODEL ]"; then
  "$ADB" push "$(win "$REPO_ROOT/models/$MODEL")" "$PHONE_DIR/" >/dev/null
fi
"$ADB" shell "chmod 755 $PHONE_DIR/tikau_run $PHONE_DIR/tikau_tests"

echo "== unit tests on the phone"
"$ADB" shell "cd $PHONE_DIR && ./tikau_tests ." | tr -d '\r' | tail -1

fail=0
# Four runs: the reference path, the fast path (scalar on the desktop, NEON dotprod with 2 pinned threads on the
# phone), the fast path with the FP16 KV cache, and that with a 24-position window, so the cache slides during the run.
# The fast kernels are bit-identical across the two machines, so the generated ids must match exactly.
MODES=(ref fast fast-kv16 fast-window)
mode_flags() {
  case $1 in
    ref)         echo "--ref" ;;
    fast)        echo "" ;;
    fast-kv16)   echo "--kv-f16" ;;
    fast-window) echo "--kv-f16 --window 24 --keep 2" ;;
  esac
}

# The desktop runs do not depend on the phone's: do them in the background, a few at a time (each maps the model; WSL's
# memory is limited), while the phone works through its own.
OUT="$(mktemp -d)"
DESK_MODEL="$REPO_ROOT/models/$MODEL"
if command -v wsl.exe >/dev/null; then
  DESK_MODEL="$(wsl.exe -d "$WSL_DISTRO" -- wslpath -a "$(win "$DESK_MODEL")" | tr -d '\r')"
fi
(
  for mode in "${MODES[@]}"; do
    for i in "${!PROMPTS[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge "${DESKTOP_JOBS:-4}" ]; do sleep 0.5; done
      # shellcheck disable=SC2046
      { desktop_run generate $(mode_flags $mode) "$DESK_MODEL" "${PROMPTS[$i]}" "$N_NEW" </dev/null 2>&1 | tr -d '\r' > "$OUT/$mode.$i.tmp"
        mv "$OUT/$mode.$i.tmp" "$OUT/$mode.$i"; } &
    done
  done
  wait
) &
DESK_PID=$!

for mode in "${MODES[@]}"; do
  pflags="$(mode_flags $mode)"
  [ "$mode" = ref ] || pflags="-t 2 --cpus 6,7 $pflags"
  [ "$mode" = fast-window ] && pflags="$pflags --lookup"  # must not change the output: the desktop runs without it
  echo "== $mode path"
  for i in "${!PROMPTS[@]}"; do
    p="${PROMPTS[$i]}"
    phone=$("$ADB" shell "cd $PHONE_DIR && ./tikau_run generate $pflags $MODEL '$p' $N_NEW" </dev/null | tr -d '\r')
    until [ -f "$OUT/$mode.$i" ] || ! kill -0 $DESK_PID 2>/dev/null; do sleep 0.5; done
    want=$(grep '^out_ids:' "$OUT/$mode.$i" || true)
    got=$(echo "$phone" | grep '^out_ids:' || true)
    # An empty result on both sides is a failure, not a match.
    if [ -n "$got" ] && [ "$want" = "$got" ]; then echo "OK   ${p:0:45}"; else echo "FAIL ${p:0:45}"; echo "  desktop $want"; echo "  phone   $got"; fail=1; fi
    echo "     $(echo "$phone" | grep '^text:' | cut -c1-110)"
    echo "     phone $(echo "$phone" | grep 'prefill:')"
  done
done
wait $DESK_PID || true
rm -rf "$OUT"
[ $fail -eq 0 ] && echo "== RESULT: PASS (phone output identical to desktop)" || echo "== RESULT: FAIL"
exit $fail
