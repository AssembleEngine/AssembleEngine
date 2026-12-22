#!/bin/sh
# build.sh WORK_DIR [CONTENT_DIR]: rebuild the props' and the decor's models from
# their scans. AE_PROPS="NAME ..." rebuilds those alone.
#
# Fetches the scans sources.txt lists into WORK_DIR (a file already there is
# kept; every one is checked against its sha256), recolours each for the
# `mars` tileset (prepare.py: Python 3 with NumPy and Pillow) or grows a plant
# with its leaves and bark (plants.py), and converts it with `ae-tool model convert` (AE_TOOL names another binary) into CONTENT_DIR,
# by default the game's content. props.json lists the models.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
tool=${AE_TOOL:-$root/target/release/ae-tool}
out=${2:-$root/games/skirmish/content}
mkdir -p "$1" "$out/models/props" "$out/client/decor"
work=$(cd "$1" && pwd)

grep -v '^#' "$here/sources.txt" | while read -r sha file url; do
  mkdir -p "$work/$(dirname "$file")"
  [ -f "$work/$file" ] || curl -sfL -A model-fetch "$url" -o "$work/$file"
  echo "$sha  $work/$file" | sha256sum -c --quiet -
done
# -I: the downloads are data, nothing beside them is imported.
python3 -I -c 'import json, sys
for name, prop in json.load(open(sys.argv[1]))["models"].items():
    print(name, "client/decor" if prop.get("decor") else "models/props", prop.get("triangles", "plant"))' "$here/props.json" |
while read -r name folder triangles; do
  case " ${AE_PROPS:-$name} " in *" $name "*) ;; *) continue ;; esac
  if [ "$triangles" = plant ]; then
    python3 -I "$here/plants.py" "$here/props.json" "$name" "$work" "$work/prepared"
    "$tool" model convert --levels "$work/prepared/$name.gltf" "$out/$folder/$name.aemodel"
  else
    python3 -I "$here/prepare.py" "$here/props.json" "$name" "$work" "$work/prepared"
    "$tool" model convert --scan "$triangles" "$work/prepared/$name.gltf" "$out/$folder/$name.aemodel"
  fi
done
