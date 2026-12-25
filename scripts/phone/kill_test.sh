#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Does a generation survive being killed? On the phone: run once undisturbed, then the same with --state, killed with
# SIGKILL (what Android's low-memory killer sends) at several moments and started again until it finishes. The text must
# be identical. Shell only: does not open the app. Needs the Android build and the model in $PHONE_DIR.
#   scripts/phone/kill_test.sh <model.gguf> [text file in $PHONE_DIR = wiki.test.raw]
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
MODEL="$1"; TEXT="${2:-wiki.test.raw}"
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
"$ADB" push "$(win "$REPO_ROOT/build/android-arm64/tikau_run")" "$PHONE_DIR/" >/dev/null
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<'PHONE'
# <model> <text> <tag> <kill times (s)> <flags>
cd "$(dirname "$0")" || exit 1
M=$1; Q=$(head -c 1500 "$2"); T=$3; SL=$4; shift 4
G=; trap '[ -n "$G" ] && kill -9 $G 2>/dev/null; rm -f kt.kv kt.kv.tmp kt.1 kt.2; exit' INT TERM HUP
run() { ./tikau_run generate "$M" "$Q" 70 -t 2 --cpus 6,7 --kv-f16 "$@"; }
run "$@" > kt.1 2>&1
rm -f kt.kv; K=0
for D in $SL 120; do
  ./tikau_run generate "$M" "$Q" 70 -t 2 --cpus 6,7 --kv-f16 --state kt.kv --save-every 8 "$@" > kt.2 2>&1 &
  G=$!; N=0
  while [ $N -lt $((D * 10)) ] && kill -0 $G 2>/dev/null; do sleep 0.1; N=$((N + 1)); done
  if kill -9 $G 2>/dev/null; then K=$((K + 1)); wait $G 2>/dev/null; echo "  killed after $D s: $(head -1 kt.2 | cut -c1-90)"; else break; fi
done
G=
echo "  never killed: $(grep prefill kt.1)"; echo "  last restart: $(grep prefill kt.2)"
grep out_ids kt.1 > kt.a; grep out_ids kt.2 > kt.b
if [ $K -gt 0 ] && [ -s kt.a ] && cmp -s kt.a kt.b; then echo "OK   $T: $K kills, identical text"; else echo "FAIL $T: $K kills"; fi
rm -f kt.kv kt.kv.tmp kt.1 kt.2 kt.a kt.b
PHONE
"$ADB" push "$(win "$TMP")" "$PHONE_DIR/kill_test_phone.sh" >/dev/null
fail=0
"$ADB" shell "chmod 755 $PHONE_DIR/tikau_run"
for c in "plain|3 5 4 2 3|" "window+lookup|2 4 5 3|--window 300 --keep 8 --lookup"; do
  IFS='|' read -r tag times flags <<<"$c"
  out=$("$ADB" shell "sh $PHONE_DIR/kill_test_phone.sh $MODEL $TEXT '$tag' '$times' $flags" </dev/null | tr -d '\r')
  echo "$out"
  grep -q "^OK" <<<"$out" || fail=1
done
[ $fail -eq 0 ] && echo "== RESULT: PASS" || echo "== RESULT: FAIL"
exit $fail
