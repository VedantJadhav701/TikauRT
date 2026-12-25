#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Phase 0: record the facts about the connected phone that the engine depends on.
# Usage: scripts/bench/phone_info.sh  (writes bench/devices/<model>.txt and prints it)
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1

if ! "$ADB" get-state >/dev/null 2>&1; then
  echo "No phone found. Connect it by USB with USB debugging enabled." >&2
  exit 1
fi

sh() { "$ADB" shell "$@" | tr -d '\r'; }

model="$(sh getprop ro.product.model | tr ' /' '__')"
mkdir -p "$REPO_ROOT/bench/devices"
out="$REPO_ROOT/bench/devices/${model}.txt"

{
  echo "# Device report $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "model:            $(sh getprop ro.product.model)"
  echo "manufacturer:     $(sh getprop ro.product.manufacturer)"
  echo "soc:              $(sh getprop ro.soc.manufacturer) $(sh getprop ro.soc.model)"
  echo "board/platform:   $(sh getprop ro.board.platform)"
  echo "android:          $(sh getprop ro.build.version.release) (API $(sh getprop ro.build.version.sdk))"
  echo "abi:              $(sh getprop ro.product.cpu.abi)"
  echo "page size:        $(sh getconf PAGE_SIZE)"
  echo
  echo "## CPU cores (max/min kHz, capacity)"
  sh 'for c in /sys/devices/system/cpu/cpu[0-9]*; do n=${c##*cpu}; printf "cpu%-2s max=%-8s min=%-8s cap=%s\n" "$n" "$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null)" "$(cat $c/cpufreq/cpuinfo_min_freq 2>/dev/null)" "$(cat $c/cpu_capacity 2>/dev/null)"; done'
  echo
  echo "## CPU part numbers (0xd41=A78, 0xd05=A55, 0xd47=A710, 0xd46=A510)"
  sh 'grep -E "^CPU part" /proc/cpuinfo | sort | uniq -c'
  echo
  echo "## ISA features (look for asimddp=dotprod, i8mm, sve, sme)"
  sh 'grep -m1 -E "^Features" /proc/cpuinfo'
  echo
  echo "## Memory"
  sh 'grep -E "^(MemTotal|MemAvailable|SwapTotal|SwapFree)" /proc/meminfo'
  echo
  echo "## GPU / Vulkan"
  echo "gles:             $(sh dumpsys SurfaceFlinger 2>/dev/null | grep -m1 -i 'GLES:' || true)"
  echo "vulkan hw:        $(sh getprop ro.hardware.vulkan)"
  echo
  echo "## Thermal"
  sh 'dumpsys thermalservice 2>/dev/null | grep -E "Thermal Status|IsStatusOverride" | head -3' || true
} | tee "$out"

echo
echo "Saved to $out"
