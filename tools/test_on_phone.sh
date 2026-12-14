#!/usr/bin/env bash
# Build for Android, push the unit tests to the connected phone and run them.
# Usage: tools/test_on_phone.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

"$(dirname "$0")/build_android.sh"

if ! "$ADB" get-state >/dev/null 2>&1; then
  echo "No phone found. Connect it by USB with USB debugging enabled, then run: \"$ADB\" devices" >&2
  exit 1
fi

export MSYS_NO_PATHCONV=1
"$ADB" shell mkdir -p "$PHONE_DIR"
"$ADB" push "$REPO_ROOT/build/android-arm64/mie_tests" "$PHONE_DIR/" >/dev/null
"$ADB" shell chmod 755 "$PHONE_DIR/mie_tests"
"$ADB" shell "$PHONE_DIR/mie_tests" "$PHONE_DIR"
