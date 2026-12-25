#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# The sample's DownloadWorker: a model download that goes on while the user does something else. From a slow server on this computer (over
# the USB cable, nothing goes to the internet): the app is left, its process dies, it is force-stopped. Removes the sample at the
# end. Needs node.
#   TASKS=:sample:assembleRelease scripts/build_app.sh && scripts/phone/background_download_test.sh models/SmolLM2-135M-Instruct-Q8_0.gguf
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
SHA=$(sha256sum "$1" | cut -c1-64); PORT=8099
TMP="$(mktemp -d)"
node "$(win "$(dirname "$0")/download_server.js")" "$(win "$1")" $PORT > "$TMP/server.log" & SERVER=$!
trap 'kill $SERVER 2>/dev/null; "$ADB" reverse --remove tcp:$PORT 2>/dev/null; "$ADB" uninstall dev.tikaurt.sample >/dev/null; rm -rf "$TMP"' EXIT
"$ADB" install -r "$(win "$REPO_ROOT/android/sample/build/outputs/apk/release/sample-release.apk")" | tail -1
"$ADB" reverse tcp:$PORT tcp:$PORT >/dev/null
cat > "$TMP/phone.sh" <<'PHONE'
SHA=$1; PORT=$2; A=dev.tikaurt.sample; FAIL=0
front() { dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity; }
free_() { for TRY in 1 2 3 4 5 6; do W=$(front); case "$W" in *launcher*|*$A*) return;; esac; sleep 0.3; done
  echo "phone in use: $W"; am force-stop $A; exit 2; }
log() { logcat -d -v raw -s sample:I 2>/dev/null; }
go() { free_; am start -n $A/.SampleActivity --es url "http://127.0.0.1:$PORT/slow/x.gguf" --es sha256 $SHA --ez worker true "$@" >/dev/null 2>&1; }
fresh() { am force-stop $A; pm clear $A >/dev/null; logcat -c; }
until_() { N=0; while ! log | grep -qE "$1" && [ $N -lt ${2:-150} ]; do sleep 0.2; N=$((N + 1)); done; log | grep -qE "$1"; }
ok() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; log | tail -4; FAIL=1; fi; }
leave() { case "$(front)" in *$A*) input keyevent HOME;; esac; sleep 1; case "$(front)" in *$A*) return 1;; esac; }
model() { until_ "^model: x-" 300; ok $? "the app has the model: $(log | grep '^model' | tail -1)"; }

echo "1. the user leaves the app"
fresh; go; until_ "^worker: RUNNING Downloading the model: [1-9]"; ok $? "it downloads"
leave; ok $? "the app is in the background"
dumpsys activity services $A 2>/dev/null | grep -q "isForeground=true"; ok $? "it runs as a foreground service"
until_ "^background: done"; ok $? "the download ended in the background"
model

echo "2. the app's process dies while the app is in the background"
fresh; go; until_ "^worker: RUNNING Downloading the model: [2-9]."; leave; P=$(pidof $A)
am crash $A >/dev/null 2>&1; logcat -c; sleep 1; [ "$(pidof $A)" != "$P" ]; ok $? "the process is gone"
until_ "^background: start" 450; ok $? "the work started again by itself: $(log | grep '^background: start' | tail -1)"
until_ "^background: done"; ok $? "and ended"
case "$(front)" in *$A*) false;; esac; ok $? "without the app on the screen"

echo "3. force-stop, then the app is opened again"
fresh; go; until_ "^worker: RUNNING Downloading the model: [2-9]."; am force-stop $A; logcat -c; go; model
go --es ask "What is the capital of France?" --ei n 30; until_ "^answer:"; log | grep ^answer
log | grep -q "^answer: .*Paris"; ok $? "the model answers"
[ $FAIL = 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
PHONE
"$ADB" push "$(win "$TMP/phone.sh")" "$PHONE_DIR/background_download_phone.sh" >/dev/null
"$ADB" shell "timeout 280 sh $PHONE_DIR/background_download_phone.sh $SHA $PORT" </dev/null || true
echo "server (how, from byte, bytes sent):"; cat "$TMP/server.log"
