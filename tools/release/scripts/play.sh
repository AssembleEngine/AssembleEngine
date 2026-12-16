#!/bin/sh
# Skirmish: you against the bot, a small start on a 2 km map.
# The camera starts over your base.
# Options given to this script go to ae-client.
cd "$(dirname "$0")" || exit 1
./ae-client --package skirmish.aegame --package crossing.aemap --camera 330,330,260,3.927,0.8 "$@" && exit
echo
echo "ae-client failed; its messages are above. Press Enter to close."
read -r _
exit 1
