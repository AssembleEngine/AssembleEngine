#!/bin/sh
# Writes the decoder's fixtures and their references (run by hand; the
# outputs are committed). Each fixture is 50 ms of two tones: mono
# 0.4·sin(440 Hz) + 0.2·sin(1000 Hz); stereo has 0.4·sin(440 Hz) on the
# left and 0.3·sin(1000 Hz) on the right. A reference (`<name>.f32`) is
# what ffmpeg decodes the fixture to, as little-endian f32 at the
# fixture's own rate: an independent decoder, not symphonia.
set -eu
cd "$(dirname "$0")"
mono='0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1000*t)'
stereo='0.4*sin(2*PI*440*t)|0.3*sin(2*PI*1000*t)'
make() { # name rate signal codec [options...]
  name=$1 rate=$2 signal=$3 codec=$4
  shift 4
  ffmpeg -nostdin -loglevel error -y -f lavfi -i "aevalsrc=$signal:s=$rate:d=0.05" \
    -c:a "$codec" "$@" -bitexact -map_metadata -1 "$name"
  ffmpeg -nostdin -loglevel error -y -i "$name" -f f32le -c:a pcm_f32le "$name.f32"
}
make u8_48k_mono.wav 48000 "$mono" pcm_u8
make s16_48k_mono.wav 48000 "$mono" pcm_s16le
make s24_48k_stereo.wav 48000 "$stereo" pcm_s24le
make f32_48k_mono.wav 48000 "$mono" pcm_f32le
make alaw_48k_mono.wav 48000 "$mono" pcm_alaw
make mulaw_48k_mono.wav 48000 "$mono" pcm_mulaw
make ima_adpcm_48k_mono.wav 48000 "$mono" adpcm_ima_wav
make ms_adpcm_48k_mono.wav 48000 "$mono" adpcm_ms
make s16_44k_stereo.wav 44100 "$stereo" pcm_s16le
make vorbis_48k_stereo.ogg 48000 "$stereo" libvorbis -q:a 6
make vorbis_44k_mono.ogg 44100 "$mono" libvorbis -q:a 6
