# Sound for designers

How loud a sound is heard is set in one file, `games/skirmish/content/audio/sounds.json`. This page
says what its numbers mean. No code change is needed to tune them: edit the file and restart the
client.

A mistake in the file (a misspelt name, a `far` under its `near`) turns off every sound in the game.
The command below names the mistake, so run it after each edit.

## Three numbers for every sound

| Number | Unit | Meaning |
|---|---|---|
| `level` | dB | How loud the sound is up close. 0 is the sound file as it is; −6 halves it. |
| `near` | metres | Full level from 0 to here. |
| `far` | metres | Silent from here on. |

Between `near` and `far` every sound fades along the same curve: the way sound falls off in open air,
bent so that it reaches silence exactly at `far`. No sound is cut off while you can still hear it.

As a guide, with `far` well beyond `near`: at twice `near` a sound is about 6 dB down, at four times
about 13, and halfway to `far` it is another 6 dB below what distance alone would do.

## What the distance is measured from

The distance is from the **listener**, a point 70% of the way from the camera to the spot it looks at.
So at a camera distance of 1,000 m, the listener is 300 m from that spot. It is a plain distance in
metres: up, down and sideways count the same, and the camera's height has no rule of its own. Zooming
out is moving away.

That makes `far` a design choice about zoom. A sound at the centre of the screen falls silent when the
camera is `far / 0.3` away: 800 m of `far` is a camera distance of about 2,700 m.

## The four kinds of sound

| Section | What it is | Starting values: level, near, far |
|---|---|---|
| `effects` | One sound per event: a shot, an impact, an explosion | per effect, below |
| `beams` | A beam that stays on, heard from its nearest point | −13 dB, 60 m, 1 km |
| `movement` | The hum of each moving unit | −10 dB, 50 m, 800 m |
| `din` | The sound of a whole battle | −12 dB, 3 km, 50 km |

| Effect | Level | Near | Far |
|---|---|---|---|
| `wreck_smoke` | −12 dB | 50 m | 400 m |
| `muzzle_flash` (a shot) | −8 dB | 90 m | 1.5 km |
| `laser_flash` (the Scout's laser) | −9 dB | 90 m | 1.5 km |
| `laser_bolts` (a burst of three from the blaster) | −11 dB | 80 m | 1.3 km |
| `laser_hit` | −14 dB | 60 m | 500 m |
| `rocket_launch` | −5 dB | 120 m | 2.5 km |
| `rocket_hit` | −4 dB | 150 m | 3.5 km |
| `water_hit` | −3 dB | 100 m | 2 km |
| `impact` (the ring of a hit) | −7 dB | 150 m | 3 km |
| `explosion` | 0 dB | 200 m | 5 km |

The weapons' newer effects have no rows of their own: in `effects.json` each says whose it has. `scout_laser` sounds as
`laser_flash`, `heavy_bolts` as `laser_bolts`, `heavy_hit` as `impact` and
`amphibian_hit` as `rocket_hit`; `heavy_splash` and `amphibian_splash` as `water_hit`.

Together they decide what each zoom sounds like: units up close, then the fight, then its explosions,
then only the din.

**The din** is the one sound not tied to a single event. Every shot, impact and explosion feeds it, so
it is as loud as the battle is busy, wherever the camera is. Its settings:

- `zone`: the ground is divided into squares this many metres wide, and each makes its own din.
- `busy`: how many explosions a second in one square bring its din to 6 dB under its `level`. Quieter
  effects count for less: one at −6 dB counts half. So 60 is 60 explosions a second, or about 150 shots.
- `fade`: how long the din lingers after the fighting stops, in seconds.

So an effect's `level` also sets its share of the din: make shots quieter, and a battle's din grows a
little quieter with them. A small skirmish barely makes a din. Up close, a battle's own shots and explosions cover it.

## Seeing the effect of a change

```sh
cargo run --bin ae-tool -- sounds                   # each sound's level at a range of camera distances
cargo run --bin ae-tool -- sounds --at 1472,1673,3600 # at the distances you choose
```

With the starting values it prints (levels in dB, `-` is silent):

```text
camera, m         50    100    200    500   1000   1500   2500   5000  10000  20000
listener, m       15     30     60    150    300    450    750   1500   3000   6000
wreck_smoke      -12    -12    -14    -24    -38      -      -      -      -      -
laser_hit        -14    -14    -14    -24    -35    -50      -      -      -      -
movement         -10    -10    -12    -21    -29    -36    -57      -      -      -
beams            -13    -13    -13    -22    -30    -35    -46      -      -      -
laser_bolts      -11    -11    -11    -17    -24    -29    -37      -      -      -
laser_flash       -9     -9     -9    -14    -21    -26    -33      -      -      -
muzzle_flash      -8     -8     -8    -13    -20    -25    -32      -      -      -
water_hit         -3     -3     -3     -7    -14    -18    -24    -38      -      -
rocket_launch     -5     -5     -5     -7    -14    -18    -24    -34      -      -
impact            -7     -7     -7     -7    -13    -18    -23    -33      -      -
rocket_hit        -4     -4     -4     -4    -10    -14    -20    -28    -47      -
explosion          0      0      0      0     -4     -8    -13    -20    -31      -
din              -12    -12    -12    -12    -12    -12    -12    -12    -12    -19
```

The row for the din is the busiest battle's; a smaller one's is lower. The table is for one sound at the
centre of the screen: many at once add up (twice as many is about 3 dB louder). Sounds also grow duller
with distance, by one rule for all of them, which the table does not show.

To hear it, run the client with `--audio-debug`: every 2 s it prints how many units hum, how many zones
make a din, and which effects' sounds were started or left out, and why.

## The other settings

These do not change how far a sound carries:

- `movement.speed`: a unit hums from this speed, in metres a second.
- `silent`: effects with no sound of their own (a beam's burning ground: the beam is what is heard). Every
  effect of the game is either here or under `effects`.
- `files`: the recordings; one is picked per event.
- `on`: the surfaces an effect sounds on (`ground`, `water`, `underwater`, `air`).
- `delay`: seconds after the event that the sound starts.
- `underwater`: what the water does to a sound under it: `level` is added to its own (dB), and `cutoff` (Hz)
  dulls it, more the lower it is.
- `hud`: the interface's sounds. They are not in the world, so they have only a `level`.

And these keep a big battle clear and cheap to mix. Change them if it sounds cluttered or thin:

- `budget`: the most sounds of one effect started a second. The loudest go first, so a far fight does not
  take a near one's. Those left out still feed the din.
- `voices`: the most units humming, beams, or zones with a din, at once. The loudest are kept.
- `limits.cell` and `limits.raise`: several of one effect within `cell` metres at the same moment play as
  one louder sound, at most `raise` times louder.
- `limits.threshold`: sounds that would be heard fainter than this (dB) are not started.
- `priority`: which sounds give way first if the mixer runs out of voices.

## Music

The music is in `games/skirmish/content/audio/music`: a directory for each style, in it one for each artist, and in
that one for each mood:

```
audio/music.json                                   what all sets share: levels, fades, when it is a battle
audio/music/LICENSE.md                             each track's author and licence
audio/music/metal/alexander_nakarada/calm/*.ogg    Alexander Nakarada's calm metal
audio/music/metal/alexander_nakarada/battle/*.ogg  ... and so on: victory/, defeat/
```

A set is what the player chooses in the HUD's Music dropdown, by its path: an artist (`metal/alexander_nakarada`) or a whole
style (`metal`, all its artists). The mood is not chosen: it follows the match. The game finds the sets and the
tracks by looking in the directories. This lists what it finds, and names a
mistake in `audio/music.json` (the game then plays no music), a track that never plays and one without a name:

```sh
cargo run --bin ae-tool -- music
```

**To add a track,** put an Ogg Vorbis file, 48 kHz stereo, in an artist's `calm/`, `battle/`, `victory/` or `defeat/`.
A mood's tracks play shuffled, over and over. The HUD shows the title and the artist in the file's tags, or else
the file's name; `ffmpeg -i in.ogg -c copy -metadata title="..." -metadata artist="..." out.ogg` writes them. Add
its author and licence to `audio/music/LICENSE.md`: a test fails without the entry or the tags.
`tools/music/build.sh` made the ones there, all brought to the same loudness.

**To add a set,** make its directories in `audio/music`: the dropdown looks for them each time it opens. A set
plays only its own tracks: for a mood it has none for, all of them (`industrial/teknoaxe` has calm tracks only, and
they play in battle too). A style with one artist is listed as that
artist alone. `default` in `audio/music.json` is the set a new player hears. `--music` starts with another, by the
path the dropdown shows, or by its path in the content (`audio/...`) if it is elsewhere:

```sh
cargo run --release --bin ae-client -- --music metal/alexander_nakarada
```

**To listen to the tracks** in the game, choose a set in the dropdown. Next track goes on in the mood that plays,
and the HUD names the track and its artist.

**When it is a battle** (`battle` in `audio/music.json`). The game counts the shots, hits and explosions the player sees or has on
radar, anywhere on the map: the camera does not matter. Louder effects count for more, by their `level` in
`sounds.json`: an explosion at 0 dB is 1, a shot at −8 dB is 0.4.

| Number | Meaning |
|---|---|
| `enter` | The battle music begins at this many a second. |
| `leave`, `hold` | It ends after `hold` seconds with fewer than `leave` a second. |
| `over` | The count is an average over about this many seconds: higher reacts more slowly. |

**How each mood plays** (`moods`, there too); the fades are in seconds, at most 15:

- `level`: its tracks' level in dB (0 is the files as they are);
- `fade_out`: how long the music before takes to go when this mood begins;
- `fade_in`: how long this mood's first track takes to come in, at the same time;
- `crossfade`: how long the end of one track and the start of the next overlap.

To hear why the music changes, run the client with `--audio-debug`: each change is a line with the set, the
mood and the count at that moment. Loud effects never lower the music: when the mix is full, the effects are
turned down to fit beside it.

**The player's volumes** are the levers under the music in the HUD: General (all of it), Battle (every sound of the
world) and Music. The HUD's own clicks follow General alone. A lever at 50% is 12 dB down however loud the battle is,
which a lower `level` in `sounds.json` is not: a big battle close by is over the mix's limit, and quieter sounds are
then only cut less. `--volume`, `--volume-world` and `--volume-music` set where they begin, as gains from 0 to 1
(0.5 is 6 dB down, and the lever at 71%); they are not kept from one run to the next.
