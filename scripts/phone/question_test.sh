#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# How well the models answer questions about a text, and what they do when the text has no answer: the passages come from
# Document.find, the wording is TikauChat's. Prints a line per model; -v prints every answer that is not right.
#   scripts/phone/question_test.sh [tune|check] [-v]
# "tune": 54 questions that the rule in Document.doubtful was chosen with; "check": 56 that were kept back (tests/data/questions).
# Needs the phone, node, the Android SDK and the packed models in $PHONE_DIR. About 4 minutes per model.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
SET=check; V=
for a in "$@"; do case "$a" in tune|check) SET=$a;; -v) V=-v;; *) sed -n '4,/^[^#]/{/^#/p}' "$0"; exit 1;; esac; done
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

TIKAU_QUESTIONS="$(win "$TMP")/all.txt" TASKS=":tikau:testReleaseUnitTest --rerun --tests *DocumentTest*" bash "$REPO_ROOT/scripts/build_app.sh" >/dev/null
awk -v set="$SET" -F'\t' 'BEGIN { first = 1 } first { on = index($1, set) == 1 } { if (on) print; first = ($0 == "%%") }' "$TMP/all.txt" > "$TMP/q.txt"

export MSYS_NO_PATHCONV=1
"$ADB" push "$(win "$REPO_ROOT/build/android-arm64/tikau_ask")" "$PHONE_DIR/tikau_ask" >/dev/null
"$ADB" push "$(win "$TMP/q.txt")" "$PHONE_DIR/questions.txt" >/dev/null
for m in Llama-3.2-1B-Instruct-Q4_K_M google_gemma-3-1b-it-Q4_K_M Qwen2.5-0.5B-Instruct-Q4_K_M; do
  "$ADB" shell "cd $PHONE_DIR && chmod +x tikau_ask && ./tikau_ask $m.tikau.gguf questions.txt -t 2 --cpus 6,7 --answers" </dev/null > "$TMP/$m.tsv"
  node "$(win "$REPO_ROOT/scripts/phone/question_score.js")" "$(win "$TMP/q.txt")" $V "$(win "$TMP/$m.tsv")"
done
