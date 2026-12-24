#!/usr/bin/env bash
# The Android library (android/mie) as an app developer uses it, tested through the sample app (android/sample, shrunk release
# build): a chat with and without the app being force-stopped in the middle, stopping an answer, and asking something else
# instead of continuing. Opens the sample on the phone; stops if another app comes to the front. Uses a model already in the
# test app's directory and removes its copy and the sample at the end.
#   TASKS=:sample:assembleRelease tools/build_app.sh && tools/library_test.sh Qwen2.5-0.5B-Instruct-Q4_K_M.mie.gguf
set -euo pipefail
source "$(dirname "$0")/env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
"$ADB" install -r "$(win "$REPO_ROOT/android/sample/build/outputs/apk/release/sample-release.apk")" | tail -1
TMP="$(mktemp)"; trap 'rm -f "$TMP"; "$ADB" uninstall dev.mie.sample >/dev/null' EXIT
cat > "$TMP" <<'PHONE'
M=$1; A=dev.mie.sample; F=/sdcard/Android/data/$A/files; FAIL=0
front() { dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity; }
free_() {  # nothing is in front for a moment while an app closes
  for I in 1 2 3 4 5 6; do W=$(front); case "$W" in *launcher*|*$A*) return;; esac; sleep 0.3; done
  echo "phone in use: $W"; am force-stop $A; rm -f $F/$M; exit 2; }
go() { free_; am start -n $A/.SampleActivity "$@" >/dev/null 2>&1; }
log() { logcat -d -v raw -s sample:I 2>/dev/null; }
wait_for() { N=0; while [ "$(log | grep -c "^$1")" -lt "$2" ] && [ $N -lt 400 ]; do sleep 0.1; N=$((N + 1)); done; [ $N -lt 400 ] || { echo "no '$1' in 40 s"; log | tail -5; FAIL=1; }; }
check() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3"; echo "  1: $1"; echo "  2: $2"; FAIL=1; fi; }
free_; go; sleep 1; am force-stop $A; cp /sdcard/Android/data/dev.mie.testapp/files/$M $F/ || exit 1
Q1="My name is Asha and I have a dog called Bruno."; Q2="What is my dog's name?"; Q3="Explain how a solar panel works."
fresh() { am force-stop $A; logcat -c; go; sleep 1.5; go --es do clear; wait_for cleared 1; }
fresh; go --es ask "$Q1"; wait_for answer 1; go --es ask "$Q2"; wait_for answer 2; go --es ask "$Q3"; wait_for answer 3
CALM=$(log | grep ^answer); echo "$CALM" | cut -c1-200
fresh; K=0
for Q in "$Q1" "$Q2" "$Q3"; do
  C=$(log | grep -c ^answer); go --es ask "$Q"
  for S in 0.5 1.6 1.9; do sleep $S; [ "$(log | grep -c ^answer)" = "$C" ] || break; am force-stop $A; K=$((K + 1)); go; done
  wait_for answer $((C + 1))
done
check "$(log | grep ^answer)" "$CALM" "same answers after $K force-stops"
go --es do turns; wait_for turns 1; check "$(log | grep ^turns | tail -1 | grep -o Complete | wc -l)" "$(echo "$CALM" | grep -c Complete)" "the chat lists them"
# Stopped by the app: what was written stays, and the chat goes on.
logcat -c; go --es ask "Explain in detail how a bicycle works." --ei n 400; sleep 2.5; go --es do stop; sleep 0.7; go --es do turns; wait_for turns 1
S=$(log | grep ^turns | sed 's/.*| //'); case "$S" in "Stopped Explain"*"-> "?????*) echo "ok   stopped: $(echo "$S" | cut -c1-110)";; *) echo "FAIL stopped: $S"; FAIL=1;; esac
# Killed, and then something else is asked: the unfinished answer is kept as far as it was saved.
logcat -c; go --es ask "Explain in detail how rain forms." --ei n 400; sleep 4; am force-stop $A
go --ez leave true --es ask "What is my dog's name?"; wait_for answer 1; go --es do turns; wait_for turns 1
S=$(log | grep ^turns | sed 's/ | What is my dog.s name? -> [^|]*$//; s/.*Stopped Explain in detail how rain forms/rain/'); case "$S" in "rain. -> "?????*) echo "ok   kept: $(echo "$S" | cut -c1-110)";; *) echo "FAIL kept: $S"; FAIL=1;; esac
log | grep ^answer | cut -c1-120
am force-stop $A; rm -f $F/$M
[ $FAIL = 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
PHONE
"$ADB" push "$(win "$TMP")" "$PHONE_DIR/library_test_phone.sh" >/dev/null
"$ADB" shell "timeout 240 sh $PHONE_DIR/library_test_phone.sh '$1'" </dev/null
