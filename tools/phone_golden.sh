#!/usr/bin/env bash
# Phase 1 gate on the phone: run the unit tests and greedy generation (reference and fast paths) on
# the device, and require the generated token ids to be identical to the desktop build's.
#   tools/phone_golden.sh <model.gguf in models/> [n_new=32]
# Needs: desktop build (tools/build_desktop.sh) and Android build (tools/build_android.sh).
set -euo pipefail
source "$(dirname "$0")/env.sh"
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
    wsl.exe -d "$WSL_DISTRO" -- "$(wsl.exe -d "$WSL_DISTRO" -- wslpath -a "$(win "$REPO_ROOT")" | tr -d '\r')/build/desktop/mie_run" "$@"
  else
    "$REPO_ROOT/build/desktop/mie_run" "$@"
  fi
}

"$ADB" shell "mkdir -p $PHONE_DIR"
for f in mie_run mie_tests; do "$ADB" push "$(win "$REPO_ROOT/build/android-arm64/$f")" "$PHONE_DIR/" >/dev/null; done
if ! "$ADB" shell "[ -f $PHONE_DIR/$MODEL ]"; then
  "$ADB" push "$(win "$REPO_ROOT/models/$MODEL")" "$PHONE_DIR/" >/dev/null
fi
"$ADB" shell "chmod 755 $PHONE_DIR/mie_run $PHONE_DIR/mie_tests"

echo "== unit tests on the phone"
"$ADB" shell "cd $PHONE_DIR && ./mie_tests ." | tr -d '\r' | tail -1

fail=0
# Three runs: the reference path, the fast path (scalar on the desktop, NEON dotprod with 2 pinned threads on the
# phone) and the fast path with the FP16 KV cache. The fast kernels are bit-identical across the two machines, so the
# generated ids must match exactly.
for mode in ref fast fast-kv16; do
  case $mode in
    ref)      dflags="--ref"; pflags="--ref" ;;
    fast)     dflags=""; pflags="-t 2 --cpus 6,7" ;;
    fast-kv16) dflags="--kv-f16"; pflags="-t 2 --cpus 6,7 --kv-f16" ;;
  esac
  echo "== $mode path"
for p in "${PROMPTS[@]}"; do
  want=$(desktop_run generate $dflags "$(wsl.exe -d "$WSL_DISTRO" -- wslpath -a "$(win "$REPO_ROOT/models/$MODEL")" | tr -d '\r')" "$p" "$N_NEW" | tr -d '\r' | grep '^out_ids:')
  phone=$("$ADB" shell "cd $PHONE_DIR && ./mie_run generate $pflags $MODEL '$p' $N_NEW" | tr -d '\r')
  got=$(echo "$phone" | grep '^out_ids:')
  speed=$(echo "$phone" | grep 'prefill:')
  if [ "$want" = "$got" ]; then echo "OK   ${p:0:45}"; else echo "FAIL ${p:0:45}"; echo "  desktop $want"; echo "  phone   $got"; fail=1; fi
  echo "     $(echo "$phone" | grep '^text:' | cut -c1-110)"
  echo "     phone $speed"
done
done
[ $fail -eq 0 ] && echo "== RESULT: PASS (phone output identical to desktop)" || echo "== RESULT: FAIL"
exit $fail
