#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# How fast an answer is written after the user has left the app, with the sample's AnswerService and without it, in turns (with, without,
# without, with). Then the same with another app opened in between (the phone's settings, only looked at): Android may freeze an app that
# was left longer ago. Checks that the text is the same, that the service runs in the background and that it is gone after the answer.
# About four minutes; `short` leaves the second part out, `other` the first. Uses a model already in the test app's directory and removes its copy and the sample at the end.
#   TASKS=:sample:assembleRelease scripts/build_app.sh && scripts/phone/background_answer_test.sh Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
TMP="$(mktemp)"; trap 'rm -f "$TMP"; "$ADB" uninstall dev.tikaurt.sample >/dev/null' EXIT
timeout 60 "$ADB" install -r "$(win "$REPO_ROOT/android/sample/build/outputs/apk/release/sample-release.apk")" | tail -1
cat > "$TMP" <<'PHONE'
M=$1; A=dev.tikaurt.sample; F=/sdcard/Android/data/$A/files; FAIL=0; TEXT=
front() { dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity; }
free_() {  # nothing is in front for a moment while an app closes
  for TRY in 1 2 3 4 5 6; do W=$(front); case "$W" in *launcher*|*$A*|*com.android.settings*) return;; esac; sleep 0.3; done
  echo "phone in use: $W"; am force-stop $A; rm -f $F/$M; exit 2; }
go() { free_; am start -n $A/.SampleActivity "$@" >/dev/null 2>&1; }
log() { logcat -d -v raw -s sample:I 2>/dev/null; }
stamp() { logcat -d -v epoch -s sample:I 2>/dev/null | grep -m1 ": $1" | awk '{print $1}'; }
until_() { N=0; while ! log | grep -q "^$1" && [ $N -lt "$2" ]; do sleep 0.2; N=$((N + 1)); done; log | grep -q "^$1" || { echo "FAIL no '$1'"; log | tail -4; FAIL=1; }; }
ok() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; FAIL=1; fi; }
service() { dumpsys activity services $A 2>/dev/null | grep -c "isForeground=true"; }
# The first start makes the app's directory; the address does not answer, so that the sample does not fetch a model.
go --es url http://127.0.0.1:9/none --es sha256 0; sleep 1; am force-stop $A; cp /sdcard/Android/data/dev.tikaurt.testapp/files/$M $F/ || exit 1
text() { T=$(log | grep -m1 ^answer); [ -z "$TEXT" ] && TEXT=$T; [ "$T" = "$TEXT" ]; ok $? "the same text"; }
start() {  # $1: true with the service, false without; $2: longest answer
  am force-stop $A; logcat -c; go; sleep 0.3; go --es do clear; until_ cleared 100
  go --es ask "Explain in detail how a bicycle works." --ei n $2 --ez service "$1"
  sleep 3; case "$(front)" in *$A*) input keyevent HOME;; esac; until_ left 25; }
one() {
  start "$1" 150; sleep 1.5
  CORES=$(grep Cpus_allowed_list /proc/$(pidof $A)/status | awk '{print $2}'); S=$(service)
  [ "$1" = true ] && WANT=1 || WANT=0
  [ "$S" = $WANT ]; ok $? "service in the background: $S"
  until_ answer 450
  L=$(log | grep -m1 ^left | awk '{print $2}'); P=$(log | grep -m1 ^pieces | awk '{print $2}')
  echo "     service $1: cores $CORES, $((P - L)) pieces in the background, $(echo "$(stamp left) $(stamp pieces) $((P - L))" | awk '{printf "%.1f per second", $3 / ($2 - $1)}')"
  text; sleep 1; [ "$(service)" = 0 ]; ok $? "no service after the answer"; }
other() {  # the user opens another app and leaves it again
  start "$1" 400; am start -a android.settings.SETTINGS >/dev/null 2>&1; sleep 1.5; case "$(front)" in *settings*) input keyevent HOME;; esac
  N=0; while ! log | grep -q ^answer && [ $N -lt 75 ]; do sleep 1; N=$((N + 1)); done; X=$(pidof $A)  # 400 tokens take about 50 s
  if log | grep -q ^answer; then
    ok 0 "service $1, another app opened: the answer was finished in the background, $(echo "$(stamp left) $(stamp pieces)" | awk '{printf "%.0f", $2 - $1}') s after leaving"
  else
    C1=$(awk '{print $14 + $15}' /proc/$X/stat); sleep 2; C2=$(awk '{print $14 + $15}' /proc/$X/stat)
    echo "     service $1, another app opened: not finished after 75 s, importance $(cat /proc/$X/oom_score_adj), CPU time in 2 s: $((C2 - C1)) ticks"
    [ "$1" = false ]; ok $? "only without the service"
    go; until_ answer 200; echo "     opened again: finished"
  fi
  text; }
[ "$2" = other ] || for W in true false false true; do one $W; done
TEXT=; [ "$2" = short ] || for W in false true; do other $W; done
am force-stop $A; rm -f $F/$M
[ $FAIL = 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
PHONE
"$ADB" push "$(win "$TMP")" "$PHONE_DIR/background_answer_phone.sh" >/dev/null
"$ADB" shell "timeout 290 sh $PHONE_DIR/background_answer_phone.sh '$1' '${2:-all}'" </dev/null
