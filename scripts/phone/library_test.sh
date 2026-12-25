#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# The Android library (android/tikau) as an app developer uses it, tested through the sample app (android/sample, shrunk release
# build): a chat with and without the app being force-stopped in the middle, stopping an answer, and asking something else
# instead of continuing; two chats in turns, and the memory given back in the background. With `more`: answers in a JSON form and about a document, with and without force-stops. Opens the sample on the phone; stops if another app comes to the front. Uses a model already in the
# test app's directory and removes its copy and the sample at the end.
#   TASKS=:sample:assembleRelease scripts/build_app.sh && scripts/phone/library_test.sh Qwen2.5-0.5B-Instruct-Q4_K_M.tikau.gguf [more]
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
"$ADB" install -r "$(win "$REPO_ROOT/android/sample/build/outputs/apk/release/sample-release.apk")" | tail -1
TMP="$(mktemp)"; trap 'rm -f "$TMP"; "$ADB" uninstall dev.tikaurt.sample >/dev/null' EXIT
cat > "$TMP" <<'PHONE'
M=$1; A=dev.tikaurt.sample; F=/sdcard/Android/data/$A/files; FAIL=0
front() { dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity; }
free_() {  # nothing is in front for a moment while an app closes
  for TRY in 1 2 3 4 5 6; do W=$(front); case "$W" in *launcher*|*$A*) return;; esac; sleep 0.3; done
  echo "phone in use: $W"; am force-stop $A; rm -f $F/$M; exit 2; }
go() { free_; am start -n $A/.SampleActivity "$@" >/dev/null 2>&1; }
log() { logcat -d -v raw -s sample:I 2>/dev/null; }
wait_for() { N=0; while [ "$(log | grep -c "^$1")" -lt "$2" ] && [ $N -lt 400 ]; do sleep 0.1; N=$((N + 1)); done; [ $N -lt 400 ] || { echo "no '$1' in 40 s"; log | tail -5; FAIL=1; }; }
check() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3"; echo "  1: $1"; echo "  2: $2"; FAIL=1; fi; }
# One start to make the app's directory. Without a model the sample would fetch its own and ask for the notification permission, and that
# dialog would be in front of the next step: so an address where nothing answers.
free_; go --es url http://127.0.0.1:9/none --es sha256 0; sleep 1; am force-stop $A; cp /sdcard/Android/data/dev.tikaurt.testapp/files/$M $F/ || exit 1
fresh() { am force-stop $A; logcat -c; go; sleep 0.3; go --es do clear; wait_for cleared 1; }
# What the chat holds, once it has $1 turns and none is being written. Not the log line of an answer: a force-stop can come between the
# end of an answer and its line.
turns() {
  N=0
  while [ $N -lt 60 ]; do
    go --ez leave true --es do turns; sleep 0.4
    T=$(log | grep ^turns | tail -1)
    [ "$(echo "$T" | grep -o ' -> ' | wc -l)" = "$1" ] && case "$T" in *Unfinished*) false;; esac && return
    N=$((N + 1))
  done
  echo "the chat does not get done: $T"; log | grep ^failed; FAIL=1; }
ask() { case $1 in
  1) go --es ask "My name is Asha and I have a dog called Bruno.";;
  2) go --es ask "What is my dog's name?";;
  3) go --es ask "Explain how a solar panel works.";;
  4) go --es ask "Extract the person as JSON with name, city, age and languages: Asha Kulkarni, 34, lives in Pune and speaks Marathi, Hindi and English." --es schema "$SCHEMA" --ei n 100;;
  5) go --es ask "When is the rent due?" --es doc lease.txt;;
  6) go --es ask "Which company services the boiler?" --es doc lease.txt;;
  esac; }
SCHEMA='{"type":"object","properties":{"name":{"type":"string"},"city":{"type":["string","null"]},"age":{"type":["integer","null"]},"languages":{"type":"array","items":{"type":"string"},"maxItems":5}},"required":["name","city","age","languages"]}'
round() {  # $1: questions, $2: seconds until each force-stop, "" for never
  fresh; K=0; I=0
  for Q in $1; do
    ask $Q; I=$((I + 1))
    for S in $2; do sleep $S; [ "$(log | grep -c ^answer)" -ge "$I" ] && break; am force-stop $A; K=$((K + 1)); go; done
    turns $I
  done; }
same() {  # $1: questions, $2: when to force-stop
  round "$1" ""; CALM=$T; echo "$CALM" | sed 's/^turns: //; s/ | /\n/g' | cut -c1-200
  round "$1" "$2"; check "$T" "$CALM" "the same chat after $K force-stops"; }
if [ "$2" != more ]; then
  same "1 2 3" "0.5 1.6 1.9"
  # Stopped by the app: what was written stays, and the chat goes on.
  logcat -c; go --es ask "Explain in detail how a bicycle works." --ei n 400; sleep 2.5; go --es do stop; sleep 0.7; turns 4
  S=${T##*\| }; case "$S" in "Stopped Explain"*"-> "?????*) echo "ok   stopped: $(echo "$S" | cut -c1-110)";; *) echo "FAIL stopped: $S"; FAIL=1;; esac
  # Killed, and then something else is asked: the unfinished answer is kept as far as it was saved.
  logcat -c; go --es ask "Explain in detail how rain forms." --ei n 400; sleep 4; am force-stop $A
  go --ez leave true --es ask "What is my dog's name?"; turns 6
  S=${T##*Stopped Explain in detail how rain forms}; case "$S" in ". -> "?????*" | "*) echo "ok   kept: $(echo "$S" | cut -c1-110)";; *) echo "FAIL kept: $S"; FAIL=1;; esac
  # Two chats, one after the other and then in turns with force-stops in between: the same answers, so each sees only its own.
  clear2() { for C in a b; do logcat -c; go --es chat $C --es do clear; wait_for cleared 1; done; logcat -c; }
  say() { C=$(log | grep -c ^answer); go --es chat "$1" --es ask "$2"; wait_for answer $((C + 1)); }
  P1="I have a dog called Bruno."; P2="I have a cat called Minka."; P3="What is my pet called?"
  clear2; say a "$P1"; say a "$P3"; say b "$P2"; say b "$P3"; ONE=$(log | grep ^answer | sort)
  clear2; say a "$P1"; say b "$P2"; am force-stop $A; say b "$P3"; am force-stop $A; say a "$P3"
  check "$(log | grep ^answer | sort)" "$ONE" "two chats in turns: $(echo "$ONE" | grep -o 'Your pet[^.]*')"
  # In the background the memory is given back, and the chat goes on afterwards.
  pss() { dumpsys meminfo $A | grep -m1 "TOTAL PSS" | grep -oE "[0-9]+" | head -1; }
  B=$(pss); input keyevent HOME; sleep 2; E=$(pss)
  [ "$E" -lt $((B / 3)) ] && echo "ok   in the background $((B / 1024)) -> $((E / 1024)) MB" || { echo "FAIL in the background $B -> $E kB"; FAIL=1; }
  go --es ask "And what kind of animal is it?"; wait_for answer 5; echo "     then: $(log | grep ^answer | tail -1)"
else
  cp /data/local/tmp/tikau/lease.txt $F/
  fresh; go --es ask "x" --es schema '{"type":"integer","multipleOf":3}'; wait_for refused 1; turns 0; check "$(log | grep ^refused)" 'refused: schema: "multipleOf" is not supported' "a schema it cannot use is refused"
  same "4 5 6" "0.9 1.7 1.9"
  rm -f $F/lease.txt
fi
am force-stop $A; rm -f $F/$M
[ $FAIL = 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
PHONE
"$ADB" push "$(win "$TMP")" "$PHONE_DIR/library_test_phone.sh" >/dev/null
"$ADB" push "$(win "$REPO_ROOT/tests/data/lease.txt")" "$PHONE_DIR/lease.txt" >/dev/null
"$ADB" shell "timeout 150 sh $PHONE_DIR/library_test_phone.sh '$1' '${2:-chat}'" </dev/null
