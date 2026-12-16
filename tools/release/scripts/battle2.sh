#!/bin/sh
# Skirmish: two bots fight over a causeway on the water map. UNITS is the
# units a side; fewer is easier on the GPU. Options given to this script go
# to ae-client.
UNITS=2000
cd "$(dirname "$0")" || exit 1
./ae-client --package skirmish.aegame --battle2 --units "$UNITS" "$@" && exit
echo
echo "ae-client failed; its messages are above. Press Enter to close."
read -r _
exit 1
