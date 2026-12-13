//! `ae-tool sounds`: how loud each sound of Skirmish's sound table is
//! heard, at a range of camera distances, from the table alone.
//!
//! The table is read by the client module's own parser
//! (`client/skirmish/src/sound_table.rs`), so what the client would refuse
//! (and then play no sound at all) is an error here, and the levels are
//! the engine's own law's
//! ([`ae_render_abi::module::audio::distance_gain`]), for a sound at the
//! camera's focus. The air's muffling with distance is not in them.

// Its parser and levels only.
#[allow(dead_code)]
#[path = "../../../client/skirmish/src/sound_table.rs"]
mod sound_table;

use ae_render_abi::module::audio::distance_gain;
use anyhow::{Context, Result, anyhow, bail, ensure};
use sound_table::Table;

/// The table shown without a FILE (run from the workspace's root).
const SOUNDS: &str = "games/skirmish/content/audio/sounds.json";
/// The camera distances shown without `--at` (metres).
const AT: [f32; 10] = [
    50.0, 100.0, 200.0, 500.0, 1000.0, 1500.0, 2500.0, 5000.0, 10_000.0, 20_000.0,
];
/// The listener's place from the camera's eye (0) to its focus (1):
/// ae-client's `--listener`'s default.
const LISTENER: f32 = 0.7;

/// The table's lines: a row a sound, the farthest-carrying last, a column
/// a camera distance.
fn lines(table: &Table, listener: f32, at: &[f32]) -> Vec<String> {
    // Each sound's name, level, near and far.
    let mut sounds: Vec<(&str, f32, f32, f32)> = (table.effects.iter())
        .map(|(name, e)| (name.as_str(), e.level, e.near, e.far))
        .chain(table.beams.iter().map(|b| ("beams", b.level, b.near, b.far)))
        .chain(table.movement.iter().map(|m| ("movement", m.level, m.near, m.far)))
        .chain(table.din.iter().map(|d| ("din", d.level, d.near, d.far)))
        .collect();
    sounds.sort_by(|a, b| a.3.total_cmp(&b.3).then(a.0.cmp(b.0)));
    let wide = sounds.iter().map(|s| s.0.len()).max().unwrap_or(0).max(12);
    let heard = |d: &f32| d * (1.0 - listener);
    let row = |name: &str, cells: Vec<String>| {
        let cells: String = cells.iter().map(|c| format!("{c:>7}")).collect();
        format!("{name:<wide$}{cells}")
    };
    let mut out = vec![
        row("camera, m", at.iter().map(|d| format!("{d:.0}")).collect()),
        row("listener, m", at.iter().map(|d| format!("{:.0}", heard(d))).collect()),
    ];
    for (name, level, near, far) in sounds {
        let cells = at.iter().map(|d| {
            let l = level + 20.0 * distance_gain(heard(d), near, far).log10();
            match l < table.limits.threshold {
                true => "-".into(),
                false => format!("{l:.0}"),
            }
        });
        out.push(row(name, cells.collect()));
    }
    out
}

pub fn sounds(args: &[String]) -> Result<()> {
    let (mut file, mut listener, mut at) = (None, LISTENER, AT.to_vec());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} takes a value"));
        match arg.as_str() {
            "--listener" => {
                listener = value()?.parse().context("--listener takes a number")?;
                ensure!((0.0..=1.0).contains(&listener), "--listener is from 0 to 1");
            }
            "--at" => {
                at = (value()?.split(','))
                    .map(|d| {
                        d.trim()
                            .parse::<f32>()
                            .with_context(|| format!("--at: {d:?} is not a number"))
                    })
                    .collect::<Result<_>>()?;
                ensure!(
                    at.iter().all(|d| d.is_finite() && *d >= 0.0),
                    "--at takes distances in metres"
                );
            }
            a if a.starts_with('-') || file.is_some() => bail!("unknown argument {a}"),
            a => file = Some(a),
        }
    }
    let file = file.unwrap_or(SOUNDS);
    let bytes = std::fs::read(file).with_context(|| format!("reading {file}"))?;
    let table = Table::parse(&bytes).map_err(|e| anyhow!("{e}\nThe client would play no sound at all with {file}."))?;
    println!("Levels in dB of a sound at the camera's focus (- silent), {file}:");
    for line in lines(&table, listener, &at) {
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_sound_is_listed_with_its_level_at_each_camera_distance() {
        let table = Table::parse(
            br#"{"effects": {"shot": {"files": ["audio/a.wav"], "level": -6, "near": 100, "far": 1100}},
                "din": {"files": ["audio/b.wav"], "near": 1000, "far": 9000},
                "hud": {"click": {"files": ["audio/c.wav"]}}, "limits": {"threshold": -25}}"#,
        )
        .unwrap();
        let got = lines(&table, 0.5, &[200.0, 800.0, 1200.0, 2200.0, 40_000.0]);
        let cells: Vec<Vec<&str>> = got.iter().map(|l| l.split_whitespace().collect()).collect();
        assert_eq!(cells[0][2..], ["200", "800", "1200", "2200", "40000"]);
        assert_eq!(cells[1][2..], ["100", "400", "600", "1100", "20000"]);
        // At 400 m: 100 / 400 and 0.7 of the way left, -15.1 dB on its -6;
        // at 600 m -27.6 dB, under the table's threshold.
        assert_eq!(cells[2], ["shot", "-6", "-21", "-", "-", "-"]);
        assert_eq!(cells[3], ["din", "0", "0", "0", "-1", "-"]);
        assert_eq!(got.len(), 4, "the HUD's are not in the world");
    }

    #[test]
    fn skirmishs_table_is_listed() {
        let path = format!("{}/../../{SOUNDS}", env!("CARGO_MANIFEST_DIR"));
        let table = Table::parse(&std::fs::read(path).unwrap()).unwrap();
        let got = lines(&table, LISTENER, &AT);
        for name in ["muzzle_flash", "explosion", "movement", "din"] {
            assert!(got.iter().any(|l| l.starts_with(name)), "{name}");
        }
    }
}
