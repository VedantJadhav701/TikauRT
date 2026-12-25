#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Cross-compile for Android arm64 with the NDK.
# Usage: scripts/build_android.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

EXE=""
[[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]] && EXE=".exe"

cd "$REPO_ROOT"
"$SDK_CMAKE_BIN/cmake$EXE" -S . -B build/android-arm64 -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$SDK_CMAKE_BIN/ninja$EXE" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-Werror >/dev/null  # warnings are errors, as in CI
"$SDK_CMAKE_BIN/cmake$EXE" --build build/android-arm64
echo "Built: build/android-arm64/tikau_tests"
