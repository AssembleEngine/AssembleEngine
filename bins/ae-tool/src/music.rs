//! `ae-tool music`: check Skirmish's music (`audio/music.json` and the sets,
//! the directories in `audio/music`) and list each set's pools
//! (all of a set's tracks for a mood it has none for).
//!
//! They are read by the client module's own parser
//! (`client/skirmish/src/music_table.rs`), so what the client would refuse
//! (and then play no music) is an error here. So are a track in no mood's
//! directory, which never plays, and one without a title or an author in its
//! tags, which the HUD could not name.

// Its parser only.
#[allow(dead_code)]
#[path = "../../../client/skirmish/src/music_table.rs"]
mod music_table;

use ae_vfs::Vfs;
use anyhow::{Result, anyhow, bail, ensure};
use music_table::{MOODS, SETS, Table, plays};
use std::collections::BTreeMap;

/// The content read without a DIR (run from the workspace's root).
const CONTENT: &str = "games/skirmish/content";

/// The comments of an Ogg Vorbis file (`TITLE=...`): the stream's second
/// packet, near its start.
fn comments(bytes: &[u8]) -> Option<Vec<String>> {
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (head, tail) = rest.split_at_checked(n)?;
        *rest = tail;
        Some(head)
    }
    fn text(rest: &mut &[u8]) -> Option<String> {
        let len = u32::from_le_bytes(take(rest, 4)?.try_into().ok()?);
        Some(String::from_utf8_lossy(take(rest, len as usize)?).into_owned())
    }
    let at = bytes.windows(7).take(1 << 16).position(|w| w == b"\x03vorbis")?;
    let mut rest = &bytes[at + 7..];
    let _encoder = text(&mut rest)?;
    let count = u32::from_le_bytes(take(&mut rest, 4)?.try_into().ok()?);
    (0..count).map(|_| text(&mut rest)).collect()
}

/// The pools' lines, and what is wrong with the tracks.
fn lines(table: &Table, vfs: &Vfs) -> Result<(Vec<String>, Vec<String>)> {
    let (mut out, mut wrong) = (Vec::new(), Vec::new());
    // Each track's names and size: several sets have it.
    let mut played = BTreeMap::<&String, (String, f64)>::new();
    for set in &table.sets {
        let mark = if set.dir == table.default { " (the default)" } else { "" };
        out.push(format!("{}{mark}", set.dir));
        for mood in MOODS {
            let level = table.moods.of(mood).level;
            for (k, file) in set.pools.of(mood).iter().enumerate() {
                let head = if k == 0 { mood.name() } else { "" };
                if !played.contains_key(file) {
                    let bytes = vfs.read(file)?;
                    let comments = comments(&bytes).unwrap_or_default();
                    let tag = |name: &str| {
                        let mut all = comments.iter().filter_map(|c| c.split_once('='));
                        all.find(|(n, v)| n.eq_ignore_ascii_case(name) && !v.is_empty())
                            .map(|(_, v)| v)
                    };
                    let names = match (tag("title"), tag("artist")) {
                        (Some(title), Some(by)) => format!("{title} · {by}"),
                        _ => {
                            wrong.push(format!("{file}: its tags lack a title or an artist"));
                            "?".into()
                        }
                    };
                    played.insert(file, (names, bytes.len() as f64 / 1e6));
                }
                let (names, size) = &played[file];
                out.push(format!(
                    "  {head:<8} {level:>5.1} dB  {size:>4.1} MB  {file}  ({names})"
                ));
            }
        }
    }
    for file in vfs.under(SETS)? {
        if plays(&file) && !played.contains_key(&file) {
            wrong.push(format!("{file}: in no mood's directory, so it never plays"));
        }
    }
    Ok((out, wrong))
}

fn load(content: &str) -> Result<(Table, Vfs)> {
    let mut vfs = Vfs::new();
    vfs.mount(content)?;
    let table = Table::load(
        |path| vfs.read(path).ok().map(Into::into),
        |dir| vfs.under(dir).unwrap_or_default(),
    )
    .map_err(|e| anyhow!("{e}\nThe client would play no music with {content}."))?;
    Ok((table, vfs))
}

pub fn music(args: &[String]) -> Result<()> {
    let content = match args {
        [] => CONTENT,
        [dir] if !dir.starts_with('-') => dir,
        _ => bail!("ae-tool music [CONTENT_DIR]"),
    };
    let (table, vfs) = load(content)?;
    let (out, wrong) = lines(&table, &vfs)?;
    for line in out {
        println!("{line}");
    }
    ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skirmishs_music_is_listed_and_a_track_that_never_plays_is_named() {
        let content = format!("{}/../../{CONTENT}", env!("CARGO_MANIFEST_DIR"));
        let (table, mut vfs) = load(&content).unwrap();
        let (out, wrong) = lines(&table, &vfs).unwrap();
        assert_eq!(wrong, [""; 0]);
        assert!(out.iter().any(|l| l.contains("(the default)")));
        assert!(out.iter().any(|l| l.trim_start().starts_with("victory")));
        assert!(out.iter().any(|l| l.contains("(Armageddon · Alexander Nakarada)")));

        // A mod's: one beside the moods, and one with no tags.
        let dir = std::env::temp_dir().join(format!("ae-tool-music-{}", std::process::id()));
        let metal = dir.join("audio/music/metal");
        std::fs::create_dir_all(metal.join("clam")).unwrap();
        std::fs::create_dir_all(metal.join("calm")).unwrap();
        std::fs::write(metal.join("clam/a.ogg"), b"OggS").unwrap();
        std::fs::write(metal.join("calm/b.ogg"), b"OggS").unwrap();
        vfs.mount(&dir).unwrap();
        let table = Table::load(|p| vfs.read(p).ok().map(Into::into), |d| vfs.under(d).unwrap()).unwrap();
        let (_, wrong) = lines(&table, &vfs).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(wrong.len(), 2, "{wrong:?}");
        assert!(wrong[0].contains("calm/b.ogg: its tags"), "{wrong:?}");
        assert!(wrong[1].contains("clam/a.ogg: in no mood's"), "{wrong:?}");
    }
}
