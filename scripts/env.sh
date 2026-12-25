# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Shared paths for the build scripts (Git Bash on Windows).
# Override any of these by exporting them before running a script.
: "${ANDROID_SDK:=${LOCALAPPDATA:-$HOME}/Android/Sdk}"
ANDROID_SDK="${ANDROID_SDK//\\//}"
: "${ANDROID_NDK:=$ANDROID_SDK/ndk/27.2.12479018}"
: "${SDK_CMAKE_BIN:=$ANDROID_SDK/cmake/3.22.1/bin}"
: "${ADB:=$ANDROID_SDK/platform-tools/adb.exe}"
: "${WSL_DISTRO:=Ubuntu-24.04}"
: "${PHONE_DIR:=/data/local/tmp/tikau}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ANDROID_SDK ANDROID_NDK SDK_CMAKE_BIN ADB WSL_DISTRO PHONE_DIR REPO_ROOT
