#!/bin/bash
# Capture map edge look N (`--set edges=N`, docs/map-edges.md) at five
# cameras with this checkout's release ae-client (build it first), into
# target/map-edges/NAME_{in,out,low,far,cut}.jpg, and with no arguments
# put all six looks' captures on one sheet, target/map-edges/all_looks.jpg.
# Usage: tools/map_edges/capture.sh N NAME | tools/map_edges/capture.sh
set -e
W=$(cd "$(dirname "$0")/../.." && pwd)
cd "$W"
OUT=target/map-edges; mkdir -p $OUT
LOOKS="0_none 1_mirror 2_sea 3_slab 4_dark 5_clouds"
CAMS=${CAMS:-in out low far cut}
if [ $# -eq 0 ]; then
  for l in $LOOKS; do "$0" "${l%%_*}" "$l"; done
  files=()
  for l in $LOOKS; do for c in $CAMS; do files+=(-label "edges=${l%%_*} ${l#*_} / $c" "$OUT/${l}_$c.jpg"); done; done
  magick montage "${files[@]}" -tile 5x -geometry 640x360+4+4 -pointsize 18 -background '#202020' -fill white $OUT/all_looks.jpg
  exit
fi
declare -A CAM=([in]=400,7700,1500,1.571,0.3 [out]=400,7700,1500,0,0.3 [low]=300,300,600,0.785,0.08 [far]=4096,4096,16384,0.785,0.6 [cut]=150,150,700,3.93,0.12)
TMP=$(mktemp -d)
for c in $CAMS; do
  timeout 300 systemd-run --user --scope -q -p MemoryMax=8G target/release/ae-client --units 0 \
    --set edges=$1 --camera ${CAM[$c]} --capture $TMP/$c.ppm --capture-size 1600x900 2>&1 | grep -oE "validation: .*|error.*|panic.*" | head -3
  magick $TMP/$c.ppm -quality 88 "$OUT/$2_$c.jpg"
done
rm -r $TMP
