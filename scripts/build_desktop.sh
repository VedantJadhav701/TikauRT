#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Build and test on the desktop (Linux, or WSL when run from Git Bash on Windows).
# Usage: scripts/build_desktop.sh [--no-test]
set -euo pipefail
source "$(dirname "$0")/env.sh"

if [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]]; then
  # Re-run this script inside WSL, where g++ and cmake live.
  wsl_path="$(MSYS_NO_PATHCONV=1 wsl -d "$WSL_DISTRO" -- wslpath -a "$(cygpath -m "$REPO_ROOT")" | tr -d '\r')"
  MSYS_NO_PATHCONV=1 exec wsl -d "$WSL_DISTRO" -- bash "$wsl_path/scripts/build_desktop.sh" "$@"
fi

cd "$REPO_ROOT"
cmake -S . -B build/desktop -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build/desktop -j "$(nproc)"
if [[ "${1:-}" != "--no-test" ]]; then
  ./build/desktop/tikau_tests "$(mktemp -d)"
fi
