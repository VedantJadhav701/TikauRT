#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Why does Android kill the app on screen, and does it when the memory is taken by another app? ANDROID WILL CLOSE BACKGROUND APPS.
#   scripts/phone/front_kill.sh [who takes the memory, one run each = "shell app app app app app"]      about 1 min per run
#   shell: tikau_memhog, unknown to the low-memory killer      app: HogService, an ordinary background process
# The app writes a 450-token answer on screen meanwhile. Prints who was killed, the killer's own reason, and whether the text is
# that of an undisturbed run. Phone unlocked, plugged in. Runs detached on the phone; this prints as it goes.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MSYS_NO_PATHCONV=1
D=$PHONE_DIR
win() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<'PHONE'
cd "$(dirname "$0")" || exit 1
A=dev.tikaurt.testapp; L=/sdcard/Android/data/$A/files/app_log.txt; M=Llama-3.2-1B-Instruct-Q4_K_M.tikau.gguf
Q="Write a very long and detailed story about a ship captain who discovers an unknown island. Describe every day."
G=; S=; C=; trap 'kill -9 $G $S $C 2>/dev/null; am force-stop $A; rm -f fk.*; echo "ended by a signal"; echo FKEND; exit 1' INT TERM HUP
ask() { am start -n $A/.MainActivity --es model $M --es action generate --ei threads 2 --es prompt "$Q" --ei n 450 >/dev/null 2>&1; }
fresh() { tail -n +$((N + 1)) $L; }
finish() { i=0; while [ $i -lt 120 ]; do fresh | grep -q "memory after generate" && return 0; [ $i -gt 4 ] && [ -z "$(pidof $A)" ] && return 1; sleep 1; i=$((i + 1)); done; return 1; }
text() { fresh | grep "  output: " | tail -1 | sed 's/^.*  output: //' | md5sum | cut -c1-12; }
N=$(wc -l < $L); am force-stop $A; ask; finish || { echo "the undisturbed run did not finish"; echo FKEND; exit 1; }
REF=$(text); echo "undisturbed text: $REF"
for K in $*; do
  am force-stop $A; sleep 4; N=$(wc -l < $L); 
  # Live: the log is overwritten within seconds while apps are being killed.
  logcat -b all -T 1 -v raw -s lowmemorykiller:I tikauhog:I > fk.log 2>/dev/null & C=$!
  ask; sleep 6; P=$(pidof $A)
  touch fk.run  # stopped by removing this: on Android's shell a TERM to this subshell reaches the script itself too
  ( while [ -d /proc/$P ] && [ -f fk.run ]; do echo "$(date +%S) adj $(cat /proc/$P/oom_score_adj) $(grep -E 'MemFree|MemAvail|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"; sleep 0.5; done > fk.mem 2>/dev/null ) & S=$!
  if [ $K = shell ]; then ./tikau_memhog $P 12000 400 10 256 > fk.hog & G=$!; wait $G; G=
  else
    am start -n $A/.MainActivity --ei hog 12000 >/dev/null 2>&1; sleep 2; H=$(pidof $A:hog); HA=$(cat /proc/$H/oom_score_adj 2>/dev/null)
    i=0; while [ $i -lt 100 ] && [ -d /proc/$P ] && [ -n "$H" ] && [ -d /proc/$H ]; do sleep 0.5; i=$((i + 1)); done; sleep 1
  fi
  if [ -d /proc/$P ]; then W="the app lived"; else W="THE APP DIED"; ask; fi
  finish; V="text $(text)"; [ "$(text)" = $REF ] && V="same text"
  rm -f fk.run; wait $S; S=; kill -9 $C 2>/dev/null; wait $C 2>/dev/null; C=
  echo "== $K: $W, $V"
  [ $K = shell ] && tail -2 fk.hog || grep -E '^(hog|stop)' fk.log | tail -2 | sed "s/^/  (adj $HA) /"
  grep "Kill '" fk.log > fk.kills
  echo "  killed by the low-memory killer: $(wc -l < fk.kills)"
  grep -E "$A" fk.kills | cut -c1-240 | sed 's/^/  /'
  sed 's/.*reason: //; s/[0-9][0-9]*/N/g' fk.kills | sort | uniq -c | sort -rn | head -4
  echo "  last readings:"; tail -4 fk.mem | sed 's/^/  /'
  sleep 6
done
input keyevent 3; am force-stop $A; rm -f fk.*; echo FKEND
PHONE
"$ADB" push "$(win "$TMP")" "$D/front_kill_phone.sh" >/dev/null
"$ADB" push "$(win "$REPO_ROOT/build/android-arm64/tikau_memhog")" "$D/" >/dev/null
"$ADB" shell "chmod 755 $D/tikau_memhog; sh -n $D/front_kill_phone.sh"
[ "${1:-}" = check ] && exit
timeout 15 "$ADB" shell "cd $D && rm -f front_kill.out && setsid nohup sh front_kill_phone.sh ${*:-shell app app app app app} </dev/null >front_kill.out 2>&1 &" || true
N=1
while :; do
  sleep 5
  OUT="$("$ADB" shell "tail -n +$N $D/front_kill.out" 2>/dev/null)" || continue
  [ -n "$OUT" ] || continue
  printf '%s\n' "$OUT" | grep -v FKEND || true
  N=$((N + $(printf '%s\n' "$OUT" | wc -l)))
  case "$OUT" in *FKEND*) break;; esac
done
