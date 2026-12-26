#!/bin/sh
# build.sh WORK_DIR [OUT_DIR]: rebuild Skirmish's music from its sources.
#
# Fetches the recordings sources.txt lists into WORK_DIR (a file already
# there is kept; every one is checked against its sha256) and encodes each to
# Ogg Vorbis, 48 kHz stereo, with ffmpeg's libvorbis, into OUT_DIR, by default
# the game's content. A track is cut to the part sources.txt gives (without its
# silent ends, or the quiet opening of a battle track), brought to -16 LUFS by
# one gain over all of it (less where its true peak would pass -1 dBTP: no
# compression), and has no tags but its title and author, which the game shows.
# How loud each plays is its mood's `level` in audio/music.json; one that sounds
# too quiet beside the others of its mood is made louder here, past that peak
# (Vorbis has no ceiling, and the level brings it under 0 dBFS again).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${2:-$root/games/skirmish/content/audio/music}
mkdir -p "$1" "$out"
work=$(cd "$1" && pwd)

encode() { # source, output, start, end, dB louder, title | author
  # The loudness and the true peak of the part kept.
  measured=$(ffmpeg -hide_banner -nostdin -ss "$3" -to "$4" -i "$1" -map 0:a:0 -af ebur128=peak=true -f null - 2>&1 |
    sed -n '/Summary:/,$p' | awk '/ I:/ {i = $2} /Peak:/ {p = $2} END {print i, p}')
  gain=$(echo "$measured" | awk -v louder="$5" '{g = -16 - $1; if ($2 + g > -1) g = -1 - $2; printf "%.2f", g + louder}')
  ffmpeg -hide_banner -nostdin -loglevel error -y -ss "$3" -to "$4" -i "$1" -map 0:a:0 -map_metadata -1 \
    -metadata "title=${6% | *}" -metadata "artist=${6##* | }" \
    -af "volume=${gain}dB,aresample=48000" -ac 2 -c:a libvorbis -q:a 4 -fflags +bitexact -flags:a +bitexact "$2"
  echo "${2#"$out"/}: $measured (LUFS, dBTP), gain $gain dB"
}

# Waits for the encodes begun; one that failed fails the build.
finish() {
  for pid in $pids; do wait "$pid"; done
  pids=
}

pids=
while read -r sha file start end louder url names; do
  case $sha in '#'* | '') continue ;; esac
  # GENRE/ARTIST/MOOD/NAME.ogg comes from WORK_DIR/GENRE_ARTIST_MOOD_NAME.mp3.
  source=$work/$(echo "${file%.ogg}" | tr / _).${url##*.}
  mkdir -p "$out/$(dirname "$file")"
  [ -f "$source" ] || curl -sfL -A music-fetch "$url" -o "$source"
  echo "$sha  $source" | sha256sum -c --quiet -
  encode "$source" "$out/$file" "$start" "$end" "$louder" "$names" &
  pids="$pids $!"
  [ "$(echo $pids | wc -w)" -lt 6 ] || finish
done < "$here/sources.txt"
finish
