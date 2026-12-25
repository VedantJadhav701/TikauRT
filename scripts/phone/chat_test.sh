#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Does a chat in the test app survive kills? The same questions twice, as one chat: once undisturbed, once with the app killed
# (SIGKILL) while it reads or writes and started again. The answers must be the same. Opens the app on the phone; stops if
# another app comes to the front. The chat that was in the app is put back at the end. Needs the app and the model in place.
#   scripts/phone/chat_test.sh <model file> [temperature = 0.6] [kill times = "3,2.5 1.2 3,2 0.6"]  (s, for each question)
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<'PHONE'
M=$1; T=$2; A=dev.tikaurt.testapp; F=/sdcard/Android/data/$A/files; L=$F/app_log.txt; D=/data/local/tmp/tikau/ct; mkdir -p $D
own() { run-as $A sh -c "$1"; }
front() { dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity; }
clean() { am force-stop $A; own 'cd no_backup; rm -f session.kv; [ -f transcript.keep ] && mv transcript.keep transcript.json; rm -f ../shared_prefs/chat.xml'; rm -rf $D; }
trap 'clean; exit 1' INT TERM HUP
case "$(front)" in *launcher*|*$A*) ;; *) echo "phone in use: $(front)"; exit 2;; esac
am force-stop $A; own 'cd no_backup; [ -f transcript.json ] && cp transcript.json transcript.keep'
ask() { case "$(front)" in *launcher*|*$A*) ;; *) echo "stopped, phone in use"; clean; exit 2;; esac
  am start -n $A/.MainActivity --es model "$M" --es action generate --es prompt "$1" --ei n 60 --ez keep true --ez chat true \
    --ef temp $T --el seed $2 >/dev/null 2>&1; }
count() { grep -c '  generate: ' $L; }
run() {  # <tag> <seconds until a kill, per question, several with ,>
  am force-stop $A; own 'cd no_backup; rm -f session.kv transcript.json; rm -f ../shared_prefs/chat.xml'
  FROM=$(wc -l < $L); K=0; I=0; TAG=$1; shift
  while read -r Q; do
    I=$((I + 1)); C=$(count)
    for S in $(echo "$1" | tr , ' '); do
      [ "$S" = - ] && break
      ask "$Q" $I; sleep $S; P=$(pidof $A)
      if [ "$(count)" = "$C" ] && [ -n "$P" ]; then own "kill -9 $P"; K=$((K + 1)); sleep 0.5; fi
      [ "$(count)" = "$C" ] || break  # a fast model was done before
    done
    shift
    [ "$(count)" = "$C" ] && ask "$Q" $I
    N=0
    while [ "$(count)" = "$C" ] && [ $N -lt 300 ]; do sleep 0.1; N=$((N + 1)); done
  done < $D/q
  tail -n +$((FROM + 1)) $L > $D/$TAG.log
  grep '  output: ' $D/$TAG.log | sed 's/.*output: //' > $D/$TAG.txt
  echo "$K kills" >> $D/$TAG.log
}
cat > $D/q <<Q
My name is Asha and I live in Pune. I have a dog called Bruno.
What is my dog's name?
Write a short poem about my dog.
What is my name, and where do I live?
Q
run calm - - - -; run killed $3
cat $D/calm.txt; echo "--- undisturbed"; grep '  generate: ' $D/calm.log | cut -c22-240; grep 'memory after gen' $D/calm.log | tail -1 | cut -c22-200
echo "--- killed: $(tail -1 $D/killed.log)"; grep '  generate: ' $D/killed.log | cut -c22-260
if [ "$(wc -l < $D/calm.txt)" = 4 ] && cmp -s $D/calm.txt $D/killed.txt; then echo "RESULT: PASS, same answers"; else echo "RESULT: FAIL"; cat $D/killed.txt; fi
clean
PHONE
"$ADB" push "$(win "$TMP")" "$PHONE_DIR/chat_test_phone.sh" >/dev/null
"$ADB" shell "timeout 200 sh $PHONE_DIR/chat_test_phone.sh '$1' '${2:-0.6}' '${3:-3,2.5 1.2 3,2 0.6}'" </dev/null
