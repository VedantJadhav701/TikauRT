#!/usr/bin/env bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Builds and signs the package for Maven Central. Uploads nothing: the file it makes is given to https://central.sonatype.com by hand
# (Publish Component), where it is checked and only goes out after one more click. What is published can never be changed.
#   scripts/release_bundle.sh           # -> build/central/tikaurt-<version>-bundle.tar.gz
# Needs what scripts/build_app.sh needs, and a signing key in gpg (docs/RELEASING.md). gpg asks for its password.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT"
[ -z "$(git status --porcelain)" ] || { echo "there are changes that are not committed: a release is built from a commit"; exit 1; }
KEY="${SIGNING_KEY:-$(gpg --list-secret-keys --with-colons 2>/dev/null | awk -F: '$1 == "fpr" {print $10; exit}')}"
[ -n "$KEY" ] || { echo "no signing key in gpg: see docs/RELEASING.md"; exit 1; }
rm -rf build/central
TASKS=":tikau:testReleaseUnitTest :tikau:publishReleasePublicationToBundleRepository" scripts/build_app.sh >/dev/null
cd build/central
find . -name "maven-metadata.xml*" -delete
DIR=$(dirname "$(find . -name "*.pom")"); VERSION=$(basename "$DIR")
for F in "$DIR"/*; do
  case "$F" in *.md5|*.sha1|*.sha256|*.sha512) continue;; esac
  gpg --batch --yes --local-user "$KEY" --armor --detach-sign "$F"
  gpg --batch --verify "$F.asc" "$F" 2>/dev/null || { echo "bad signature: $F"; exit 1; }
  [ "$(md5sum < "$F" | cut -d' ' -f1)" = "$(cat "$F.md5")" ] && [ "$(sha1sum < "$F" | cut -d' ' -f1)" = "$(cat "$F.sha1")" ] || { echo "bad checksum: $F"; exit 1; }
done
for F in .aar .pom .module -sources.jar -javadoc.jar; do
  [ -f "$DIR/tikaurt-$VERSION$F.asc" ] || { echo "missing: tikaurt-$VERSION$F"; exit 1; }
done
# Not "unzip -l | grep -q": grep stops at the first match, and unzip then sometimes ends with an error (a closed pipe).
for F in "$DIR/tikaurt-$VERSION-sources.jar" "$DIR/tikaurt-$VERSION-javadoc.jar"; do
  unzip -tqq "$F" NOTICE >/dev/null 2>&1 || { echo "no NOTICE in $F"; exit 1; }
done
unzip -p "$DIR/tikaurt-$VERSION.aar" classes.jar > classes.jar; unzip -tqq classes.jar META-INF/tikaurt/NOTICE >/dev/null 2>&1 || { echo "no NOTICE in the library"; exit 1; }
rm -f classes.jar
unzip -p "$DIR/tikaurt-$VERSION.aar" jni/arm64-v8a/libtikau_jni.so > lib.so; node ../../scripts/check_page_size.js lib.so || exit 1
rm -f lib.so
tar -czf "tikaurt-$VERSION-bundle.tar.gz" "${DIR#./}"
echo "commit $(git rev-parse --short HEAD), key ${KEY: -16}"
tar -tzf "tikaurt-$VERSION-bundle.tar.gz" | grep -vE "/$|\.(sha256|sha512)$"
echo "Built: build/central/tikaurt-$VERSION-bundle.tar.gz ($(du -h "tikaurt-$VERSION-bundle.tar.gz" | cut -f1))"
