#!/usr/bin/env bash
# Run from the repository root. One capture per invocation. Profiling is
# opt-in for the master session on an idle machine with explicit consent.
set -euo pipefail
variant=${1:?provide a variant from docs/TERRAIN_RATE.md}
out=${2:?provide a new path prefix for the capture}
rate=1 fill=0 replay=0 predict=0 pattern=0
case "$variant" in
    off) rate=0 ;;
    tiled) ;;
    direct) fill=1 ;;
    no-glow) fill=2 ;;
    fused) fill=3 ;;
    minimal) fill=4 ;;
    minimal-color) fill=5 ;;
    tracked) fill=6 ;;
    split) fill=1 replay=1 ;;
    plain) fill=1 replay=2 ;;
    stationary) fill=1 predict=1 ;;
    history) fill=1 predict=2 ;;
    random) fill=1 pattern=1 ;;
    bands) fill=1 pattern=2 ;;
    *) echo "unknown terrain rate variant: $variant" >&2; exit 2 ;;
esac
export CARGO_TARGET_DIR="$PWD/target"
mkdir -p "$(dirname "$out")"
for suffix in ppm log csv; do
    if [[ -e $out.$suffix ]]; then echo "already exists: $out.$suffix" >&2; exit 2; fi
done
profile=()
if [[ ${PROFILE:-0} == 1 ]]; then
    export AE_GPU_FRAMES=$out.csv
    profile=(--gpu-profile)
fi
shift 2
../bin/slot big env AE_VK_VALIDATION=1 ./target/release/ae-client \
    --package target/try/rocky --units 120 --observer all \
    --camera "5158,4040,${DIST:-60},0.5,0.6" --msaa 4 --hdr off \
    --set terrain.rate="$rate" --set terrain.rate.contrast="${CONTRAST:-0.4}" \
    --set terrain.rate.fill="$fill" --set terrain.rate.replay="$replay" \
    --set terrain.rate.predict="$predict" --set terrain.rate.pattern="$pattern" \
    --set terrain.rate.fraction="${FRACTION:-0.10}" \
    --capture "$out.ppm" --capture-size 3840x1600 --capture-frames 240 \
    "${profile[@]}" "$@" >"$out.log" 2>&1 || { tail -20 "$out.log" >&2; exit 1; }
grep -o 'validation: .*' "$out.log"
