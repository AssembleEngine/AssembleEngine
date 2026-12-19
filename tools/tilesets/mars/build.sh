#!/bin/sh
# build.sh WORK_DIR [OUT_DIR]: rebuild the Mars tileset from its sources.
#
# Fetches the scans sources.txt lists into WORK_DIR (a file already there is
# kept; every one is checked against its sha256), generates the two sand
# layers (sand.py), the meadow over them and two thinner ones (meadow.py) and the causeway's slabs and
# pebbles (stones.py; all: Python 3
# with NumPy and Pillow) and bakes mars.json with
# `ae-tool tileset bake` (AE_TOOL names another binary) into OUT_DIR, by
# default the game's content.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
tool=${AE_TOOL:-$root/target/release/ae-tool}
out=${2:-$root/games/skirmish/content/tilesets/mars}
mkdir -p "$1"
work=$(cd "$1" && pwd)

grep -v '^#' "$here/sources.txt" | while read -r sha file url; do
  mkdir -p "$work/$(dirname "$file")"
  [ -f "$work/$file" ] || curl -sfL -A texture-fetch "$url" -o "$work/$file"
  echo "$sha  $work/$file" | sha256sum -c --quiet -
done
# -I: the downloads are data, nothing beside them is imported.
python3 -I "$here/sand.py" "$work/park_sand" "$work/sand" "$work/ripples"
python3 -I "$here/meadow.py" "$work/sand" "$work/sparse_grass" "$work/meadow" 0.86
python3 -I "$here/meadow.py" "$work/sand" "$work/sparse_grass" "$work/thin_meadow" 0.5
python3 -I "$here/meadow.py" "$work/sand" "$work/sparse_grass" "$work/tufts" 0.2
python3 -I "$here/stones.py" "$work/slabs" "$work/pebbles"
cp "$here/mars.json" "$work/mars.json"
"$tool" tileset bake "$work/mars.json" "$out"
