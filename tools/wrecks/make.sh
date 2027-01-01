#!/usr/bin/env bash
# The game's wreck models, made from its models (docs/wrecks.md):
#
#   tools/wrecks/make.sh [OUT [NAME...]]
#
# OUT is the content's `models` folder by default; NAME picks some (`mike`,
# `boulder_a`). Builds ae-tool unless AE_TOOL names one. The same models
# give the same files.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
content=$root/games/skirmish/content
out=${1:-$content/models}
[ $# -gt 0 ] && shift
only=" $* "
if [ -z "${AE_TOOL:-}" ]; then
    cargo build --release --bin ae-tool --manifest-path "$root/Cargo.toml"
    AE_TOOL=$root/target/release/ae-tool
fi
mkdir -p "$out/wrecks" "$out/props/wrecks"

# wreck NAME SUBJECT DEGREE FROM TO [FLAG...]: FROM is a model of the content
# (`stan`) or, with --living, a wreck made here (`wrecks/mike`).
wreck() {
    local name=$1 subject=$2 degree=$3 from=$4 to=$5
    shift 5
    [[ $only = "  " || $only = *" $name "* ]] || return 0
    local in=$content/models/$from.aemodel
    [[ " $* " = *" --living "* ]] && in=$out/$from.aemodel
    mkdir -p "$out/log"
    "$AE_TOOL" model wreck "$subject" --degree "$degree" --content "$content" "$@" \
        --preview "$out/log/${to//\//_}.ppm" "$in" "$out/$to.aemodel" > "$out/log/${to//\//_}.log"
    echo "$to"
}
living() { echo "--living $content/models/$1.aemodel"; }
# The wrecks of units and buildings give each piece a bone, at rest where the
# piece lies: the client lays each on the ground under it.
pieces="--set bones=pieces"
# A machine's or building's first wreck holds its body's pose a while, burning,
# then flies apart into where its pieces lie (the `Break` clip); a heap does
# not.
breaks="--set break_seconds=1.8"

# The units, as their deaths end, centred: where each lies is the `at` of
# data/wrecks.json. The big ones leave a heap when their wreck
# is shot to pieces or run over.
for m in leela stan george crawler; do wreck $m robot 0.5 $m wrecks/$m --centre $pieces $breaks; done
wreck mike robot 0.5 mike wrecks/mike --centre $pieces $breaks
wreck mike robot 1 wrecks/mike wrecks/mike_heap $(living mike) $pieces
# A creature's corpse does not burst (data/wrecks.json: its script is "still").
# Its team-coloured part is skin like the rest, which blood can stain.
skin="--set team_colour=false"
for m in alien frog demon orc crab shark; do wreck $m creature 0.5 $m wrecks/$m --centre $pieces $skin; done
wreck orc creature 1 orc wrecks/orc_heap --centre $pieces $skin

# The aircraft: what hits the ground is scrap already, and lies as it came down.
for m in jet gunship drone; do wreck $m robot 0.8 $m wrecks/$m --centre $pieces; done
for m in dragon drake imp; do wreck $m creature 0.6 $m wrecks/$m --centre $pieces $skin; done

# The hulls, listing and still afloat as their deaths end: they come apart
# slowly, in the water, and less of them is crushed than of what fell on land.
hull="$pieces --set break_seconds=1.5 --set break_throw=0.2 --set afloat=true --set deform=0.3 --set mangle=0.45
    --set crumple=0.015 --set char=0.6 --set sag=0.04"
wreck battleship robot 0.5 battleship wrecks/battleship --centre $hull
wreck galleon robot 0.5 galleon wrecks/galleon --centre $hull
wreck submarine robot 0.5 submarine wrecks/submarine --centre $hull --seed 2

# The factories: burnt out, then a heap.
wreck station metal_building 0.5 station wrecks/station $pieces $breaks
wreck station metal_building 1 wrecks/station wrecks/station_heap $(living station) $pieces
wreck altar stone_building 0.5 altar wrecks/altar $pieces $breaks
wreck altar stone_building 1 wrecks/altar wrecks/altar_heap $(living altar) $pieces

# The yards, which go down where they float.
for m in shipyard wharf; do
    wreck $m metal_building 0.5 $m wrecks/$m $pieces --set break_seconds=1.5 --set break_throw=0.2 --set afloat=true
    wreck $m metal_building 1 wrecks/$m wrecks/${m}_heap $(living $m) $pieces
done

# The map's props. A large rock breaks before it is rubble; a tree lies along
# +x, the way the client turns it.
# `--error`: a rock's flat breaks are in many triangles.
# The fresh faces of the red rocks (linear).
red="interior_colour=[0.3,0.145,0.095]"
for m in boulder_a boulder_b boulder_c outcrop cliff; do
    wreck $m rock 0.5 props/$m props/wrecks/${m}_broken --set "$red"
    wreck $m rock 1 props/wrecks/${m}_broken props/wrecks/$m $(living props/$m) --error 0.005 --set "$red"
done
wreck slab rock 1 props/slab props/wrecks/slab --error 0.005 --set "$red"
for m in tree_a tree_b dead_tree_a dead_tree_b; do
    wreck $m tree 0.5 props/$m props/wrecks/$m --set heading=0
done
wreck log rock 1 props/log props/wrecks/log --set interior=wood --error 0.005
