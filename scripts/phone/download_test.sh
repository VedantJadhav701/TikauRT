#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# The library's model download (ModelDownload), through the sample app and a server on this computer (over the USB cable, nothing
# goes to the internet): lost connections, a busy server, one that cannot resume, a damaged file, a missing one, and the app being
# force-stopped while it downloads, checks and converts. Removes the sample at the end. Needs node.
#   TASKS=:sample:assembleRelease scripts/build_app.sh && scripts/phone/download_test.sh models/SmolLM2-135M-Instruct-Q8_0.gguf
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
SHA=$(sha256sum "$1" | cut -c1-64); SIZE=$(wc -c < "$1" | tr -d ' '); PORT=8099
TMP="$(mktemp -d)"
node "$(win "$(dirname "$0")/download_server.js")" "$(win "$1")" $PORT > "$TMP/server.log" & SERVER=$!
trap 'kill $SERVER 2>/dev/null; "$ADB" reverse --remove tcp:$PORT 2>/dev/null; "$ADB" uninstall dev.tikaurt.sample >/dev/null; rm -rf "$TMP"' EXIT
"$ADB" install -r "$(win "$REPO_ROOT/android/sample/build/outputs/apk/release/sample-release.apk")" | tail -1
"$ADB" reverse tcp:$PORT tcp:$PORT >/dev/null
cat > "$TMP/phone.sh" <<'PHONE'
SHA=$1; SIZE=$2; PORT=$3; A=dev.tikaurt.sample; FAIL=0
free_() { for TRY in 1 2 3 4 5 6; do W=$(dumpsys activity activities 2>/dev/null | grep -m1 topResumedActivity); case "$W" in *launcher*|*$A*) return;; esac; sleep 0.3; done
  echo "phone in use: $W"; am force-stop $A; exit 2; }
log() { logcat -d -v raw -s sample:I 2>/dev/null; }
go() { free_; am start -n $A/.SampleActivity --es url "http://127.0.0.1:$PORT/$1/x.gguf" --es sha256 "${2:-$SHA}" >/dev/null 2>&1; }
fresh() { am force-stop $A; pm clear $A >/dev/null; logcat -c; }
until_() { N=0; while ! log | grep -qE "$1" && [ $N -lt 300 ]; do sleep 0.1; N=$((N + 1)); done; }
check() { until_ "^(model|failed):"; R=$(log | grep -E "^(model|failed):" | tail -1); case "$R" in $1) echo "ok   $2: $R";; *) echo "FAIL $2: $R"; log | tail -3; FAIL=1;; esac; }
fresh; go drop; check "model: x-*.tikau.gguf *" "a connection that ends every 25 MB"
am force-stop $A; logcat -c; go nothing; check "model: x-*" "there already, nothing asked"
fresh; go busy; check "model: x-*" "a busy server"
fresh; go bad; check "failed:*checksum*" "a damaged file"
fresh; go nothing; check "failed:*404*" "a missing file"
fresh; go whole; until_ "^Downloading [3-9]......."; am force-stop $A; go whole; check "model: x-*" "a server that cannot resume"
# Force-stopped again and again; in the end the model works.
fresh; K=0
for S in "Downloading [2-9].......  " "Downloading [6-9]......." "Downloading 1........" "Checking [2-9]......." "Checking 1........" "Converting [2-9]......." "Converting 1........" "Converting 2........"; do
  logcat -c; go ok; until_ "^${S%  }"; am force-stop $A; log | tail -1 | grep -q ^model || K=$((K + 1))
done
logcat -c; go ok; check "model: x-*" "$K force-stops"
sleep 1; am start -n $A/.SampleActivity --es ask "What is the capital of France?" --ei n 30 >/dev/null 2>&1; until_ "^answer:"; log | grep ^answer
log | grep -q "^answer: .*Paris" || { echo "FAIL the model does not answer"; FAIL=1; }
[ $FAIL = 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL"; exit 1; }
PHONE
"$ADB" push "$(win "$TMP/phone.sh")" "$PHONE_DIR/download_test_phone.sh" >/dev/null
"$ADB" shell "timeout 170 sh $PHONE_DIR/download_test_phone.sh $SHA $SIZE $PORT" </dev/null || true
echo "server (how, from byte, bytes sent):"; sort "$TMP/server.log" | uniq -c
grep '^ok ' "$TMP/server.log" | awk -v s="$SIZE" '{ n += $3 } END { printf "force-stops: %.0f MB sent for a file of %.0f MB\n", n / 1e6, s / 1e6 }'
