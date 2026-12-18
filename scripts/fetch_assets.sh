#!/usr/bin/env bash
#Fetch the Franka Panda model from MuJoCo Menagerie (Apache-2.0) at a pinned commit.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=c78175e250ba36b0c131b8886bdce64eb77bb22a
DEST=assets/menagerie
if [ -f "$DEST/franka_emika_panda/panda.xml" ]; then echo "already there: $DEST/franka_emika_panda"; exit 0; fi
TMP=$(mktemp -d)
git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie "$TMP/m"
git -C "$TMP/m" sparse-checkout set franka_emika_panda
git -C "$TMP/m" checkout -q "$REV"
mkdir -p "$DEST"
cp -r "$TMP/m/franka_emika_panda" "$DEST/"
rm -rf "$TMP"
echo "ok: $DEST/franka_emika_panda (menagerie $REV)"
