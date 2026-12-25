#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Build (and optionally install) the Android test app in android/.
#   scripts/build_app.sh            # -> android/app/build/outputs/apk/debug/app-debug.apk
#   scripts/build_app.sh install    # also installs it on the connected phone
# Needs: Android SDK + NDK (scripts/env.sh), a JDK 17-25 (JAVA_HOME, else ~/.jdks/jbr-21*, else Android Studio's).
set -euo pipefail
source "$(dirname "$0")/env.sh"

if [ -z "${JAVA_HOME:-}" ]; then
  for j in "$HOME"/.jdks/jbr-21* "$HOME"/.jdks/*21* "/c/Program Files/Android/Android Studio/jbr"; do
    [ -x "$j/bin/java" ] || [ -x "$j/bin/java.exe" ] && { JAVA_HOME="$j"; break; }
  done
fi
[ -n "${JAVA_HOME:-}" ] || { echo "no JDK found: set JAVA_HOME" >&2; exit 1; }
export JAVA_HOME
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

cd "$REPO_ROOT/android"
echo "sdk.dir=$(win "$ANDROID_SDK")" > local.properties
./gradlew --no-daemon -q ${TASKS:-:app:assembleDebug}
apk="$REPO_ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
echo "Built: $apk ($(du -h "$apk" | cut -f1))"
if [ "${1:-}" = install ]; then
  MSYS_NO_PATHCONV=1 "$ADB" install -r "$(win "$apk")"
  echo "Models go in: /sdcard/Android/data/dev.tikaurt.testapp/files/"
fi
