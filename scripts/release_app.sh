#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Builds the chat app (android/chat) for users and signs it. Uploads nothing.
#   scripts/release_app.sh              # -> build/release/TikauRT-<version>.apk
# The key: a keystore file outside the repository, APP_KEYSTORE or ~/tikaurt-app.jks (docs/RELEASING.md says how to make it). Android
# only installs an update that is signed with the same key, so without it there can never be an update of the app.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT"
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
[ -z "$(git status --porcelain)" ] || { echo "there are changes that are not committed: a release is built from a commit"; exit 1; }
KEYSTORE="${APP_KEYSTORE:-$HOME/tikaurt-app.jks}"
[ -f "$KEYSTORE" ] || { echo "no app key at $KEYSTORE: see docs/RELEASING.md"; exit 1; }
if [ -z "${APP_KEY_PASSWORD:-}" ]; then read -rsp "Password of the app key: " APP_KEY_PASSWORD; echo; fi
export APP_KEY_PASSWORD
VERSION=$(sed -n 's/^ *versionName = "\(.*\)"/\1/p' android/chat/build.gradle.kts)
OUT="build/release/TikauRT-$VERSION.apk"
mkdir -p build/release
rm -f "$OUT" "$OUT.idsig"
TASKS=":chat:assembleRelease" scripts/build_app.sh >/dev/null
TOOLS=$(ls -d "$ANDROID_SDK"/build-tools/* | sort -V | tail -1)
JAR=$(win "$TOOLS/lib/apksigner.jar")
if [ -z "${JAVA_HOME:-}" ]; then
  for j in "$HOME"/.jdks/jbr-21* "$HOME"/.jdks/*21* "/c/Program Files/Android/Android Studio/jbr"; do [ -d "$j/bin" ] && { JAVA_HOME="$j"; break; }; done
fi
"$JAVA_HOME/bin/java" -jar "$JAR" sign --ks "$(win "$KEYSTORE")" --ks-pass env:APP_KEY_PASSWORD --v4-signing-enabled false \
  --out "$(win "$REPO_ROOT/$OUT")" "$(win "$REPO_ROOT/android/chat/build/outputs/apk/release/chat-release-unsigned.apk")"
"$JAVA_HOME/bin/java" -jar "$JAR" verify --print-certs "$(win "$REPO_ROOT/$OUT")" | grep -E "certificate (DN|SHA-256)"
unzip -p "$OUT" lib/arm64-v8a/libtikau_jni.so > build/release/lib.so
node scripts/check_page_size.js build/release/lib.so
rm -f build/release/lib.so
echo "commit $(git rev-parse --short HEAD), sha256 $(sha256sum "$OUT" | cut -d' ' -f1)"
echo "Built: $OUT ($(du -h "$OUT" | cut -f1))"
