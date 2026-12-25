#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Build for Android, push the unit tests to the connected phone and run them.
# Usage: scripts/phone/test_on_phone.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"

"$(dirname "$0")/../build_android.sh"

if ! "$ADB" get-state >/dev/null 2>&1; then
  echo "No phone found. Connect it by USB with USB debugging enabled, then run: \"$ADB\" devices" >&2
  exit 1
fi

local_bin="$REPO_ROOT/build/android-arm64/tikau_tests"
command -v cygpath >/dev/null && local_bin="$(cygpath -m "$local_bin")"  # adb.exe needs a Windows path

export MSYS_NO_PATHCONV=1  # keep phone paths like /data/local/tmp untouched
"$ADB" shell mkdir -p "$PHONE_DIR"
"$ADB" push "$local_bin" "$PHONE_DIR/" >/dev/null
"$ADB" shell chmod 755 "$PHONE_DIR/tikau_tests"
"$ADB" shell "$PHONE_DIR/tikau_tests" "$PHONE_DIR"
