//! `ae-tool pictures [PNG_DIR] [CONTENT_DIR]`: the particles' pictures as the
//! game has them.
//!
//! Each PNG of the directory (Skirmish's `games/skirmish/pictures`; drawn by
//! `tools/pictures/draw.py` or by hand) is a square of [`SIDE`]. Its alpha is how
//! much of the particle is there and its grey how hot that is (what a layer with
//! `heat` goes by); one with no alpha says both by its grey. It becomes `particles/NAME.ktx2` of the content, BC5 (a byte
//! a texel: the two of them) with every mip, and a small `ui/pictures/NAME.png` that
//! the effect editor shows. The game's order of them is by name.
//!
//! `NAME.0.png`, `NAME.1.png` and on are versions of one picture: each particle is
//! one of them. The editor shows the first.
//!
//! What is in the directory's `shader` the game's shader draws itself: of those
//! only the small one is made, and no other picture may have their names.

use ae_model::ktx;
use anyhow::{Context as _, Result, bail, ensure};
use std::path::Path;

/// The pictures' width and height (`PICTURE_SIDE` of `particles_common.glsl`).
const SIDE: u32 = 256;
/// The small ones'.
const SMALL: u32 = 64;
const FROM: &str = "games/skirmish/pictures";
const CONTENT: &str = "games/skirmish/content";

pub fn pictures(args: &[String]) -> Result<()> {
    let (from, content) = match args {
        [] => (FROM, CONTENT),
        [from] => (from.as_str(), CONTENT),
        [from, content] => (from.as_str(), content.as_str()),
        _ => bail!("usage: ae-tool pictures [PNG_DIR] [CONTENT_DIR]"),
    };
    let content = Path::new(content);
    ensure!(content.is_dir(), "no directory {}", content.display());
    let (big, small) = (content.join("particles"), content.join("ui/pictures"));
    let files = pngs(Path::new(from))?;
    ensure!(!files.is_empty(), "no PNG in {from}");
    let drawn = Path::new(from).join("shader");
    let drawn = if drawn.is_dir() { pngs(&drawn)? } else { Vec::new() };
    std::fs::create_dir_all(&big)?;
    std::fs::create_dir_all(&small)?;
    let mut shown = String::new();
    for (k, file) in files.iter().chain(&drawn).enumerate() {
        let stem = (file.file_stem().and_then(|n| n.to_str())).context("a name that is no text")?;
        let name = name_of(stem);
        // (The versions of one follow one another.)
        let first = k == files.len() || shown != name;
        if first && k < files.len() {
            forget(&big, name)?;
        }
        name.clone_into(&mut shown);
        let made = picture(&std::fs::read(file)?).with_context(|| file.display().to_string())?;
        if k < files.len() {
            let taken = (drawn.iter()).any(|d| d.file_stem().and_then(|n| n.to_str()) == Some(name));
            ensure!(
                !taken,
                "the shader draws a `{name}` itself: give {} another name",
                file.display()
            );
            std::fs::write(big.join(format!("{stem}.ktx2")), ktx::write(&made.texture, true)?)?;
        }
        if first {
            std::fs::write(small.join(format!("{name}.png")), made.small)?;
        }
        println!("{stem}");
    }
    Ok(())
}

/// The picture that a file is, or is a version of.
fn name_of(stem: &str) -> &str {
    stem.split('.').next().unwrap_or(stem)
}

/// Removes what `dir` has of picture `name`: it may have had more versions.
fn forget(dir: &Path, name: &str) -> Result<()> {
    for file in std::fs::read_dir(dir)? {
        let file = file?.path();
        let of = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if of.ends_with(".ktx2") && name_of(of) == name {
            std::fs::remove_file(&file)?;
        }
    }
    Ok(())
}

/// The PNGs of `dir`, by name.
fn pngs(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| dir.display().to_string())?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    files.retain(|f| f.extension().is_some_and(|e| e == "png"));
    files.sort();
    Ok(files)
}

struct Picture {
    texture: ktx::Image,
    small: Vec<u8>,
}

fn picture(png: &[u8]) -> Result<Picture> {
    let image = image::load_from_memory(png).context("decode")?;
    let own = image.color().has_alpha();
    let grey = image.to_luma_alpha8();
    ensure!(
        grey.dimensions() == (SIDE, SIDE),
        "it is {} x {}, not {SIDE} x {SIDE}",
        grey.width(),
        grey.height()
    );
    let mut side = SIDE as usize;
    // How much is there, and how hot.
    let mut hot: Vec<u8> = grey.pixels().map(|p| p.0[0]).collect();
    let mut level: Vec<u8> = (grey.pixels()).map(|p| p.0[usize::from(own)]).collect();
    // A particle is a disc: what is outside is never drawn, and would show as a
    // cut edge.
    let half = side as f32 / 2.0;
    let outside = (0..side * side).filter(|i| {
        let at = |v: usize| (v as f32 + 0.5 - half) / half;
        at(i % side).hypot(at(i / side)) >= 1.0
    });
    let most = outside.map(|i| level[i]).max().unwrap_or(0);
    ensure!(
        most <= 8,
        "it is not dark outside the circle that fits in it ({most} of 255)"
    );
    let mut levels = Vec::new();
    let mut small = Vec::new();
    loop {
        if side == SMALL as usize {
            let shown = |(&v, &h): (&u8, &u8)| match own {
                // (What is there and not hot shows too.)
                true => (u32::from(v) * (64 + u32::from(h) * 3 / 4) / 255) as u8,
                false => v,
            };
            small = png_of(&level.iter().zip(&hot).map(shown).collect::<Vec<_>>(), SMALL)?;
        }
        let (there, heat) = (bc4(&level, side), bc4(&hot, side));
        let blocks = there.as_chunks::<8>().0.iter().zip(heat.as_chunks::<8>().0);
        levels.push(blocks.flat_map(|(a, b)| [*a, *b].concat()).collect());
        if side == 1 {
            break;
        }
        (level, hot) = halved(&level, &hot, side);
        if !own {
            hot.clone_from(&level);
        }
        side /= 2;
    }
    let texture = ktx::Image {
        format: ktx::Format::BC5_UNORM,
        width: SIDE,
        height: SIDE,
        levels,
    };
    Ok(Picture { texture, small })
}

fn png_of(level: &[u8], side: u32) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::GrayImage::from_raw(side, side, level.to_vec())
        .context("a level's size")?
        .write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// The next mip: how much is there, and how hot that is (what is not there has no
/// say in that).
fn halved(level: &[u8], hot: &[u8], side: usize) -> (Vec<u8>, Vec<u8>) {
    let half = side / 2;
    (0..half * half)
        .map(|i| {
            let first = 2 * (i / half) * side + 2 * (i % half);
            let four = [first, first + 1, first + side, first + side + 1];
            let sum: u32 = four.iter().map(|&k| u32::from(level[k])).sum();
            let heat: u32 = (four.iter()).map(|&k| u32::from(level[k]) * u32::from(hot[k])).sum();
            let heat = (heat + sum / 2).checked_div(sum).unwrap_or(0);
            (((sum + 2) / 4) as u8, heat as u8)
        })
        .unzip()
}

/// A square of grey texels as BC4: per 4 x 4 of them the most and the least,
/// and for each texel which of the eight even steps between those is nearest.
fn bc4(texels: &[u8], side: usize) -> Vec<u8> {
    let blocks = side.div_ceil(4);
    let mut out = Vec::with_capacity(blocks * blocks * 8);
    for block in 0..blocks * blocks {
        let (bx, by) = (block % blocks * 4, block / blocks * 4);
        let block: [u8; 16] = std::array::from_fn(|i| {
            let (x, y) = ((bx + i % 4).min(side - 1), (by + i / 4).min(side - 1));
            texels[y * side + x]
        });
        let (most, least) = (block.iter().max().copied(), block.iter().min().copied());
        let (most, least) = (most.unwrap_or(0), least.unwrap_or(0));
        let mut word = 0u64;
        if most > least {
            let range = u32::from(most - least);
            for (i, v) in block.iter().enumerate() {
                // Steps down from the most: 0 is code 0, 7 is code 1, the ones
                // between are 2 to 7.
                let steps = (u32::from(most - v) * 7 + range / 2) / range;
                let code = match steps {
                    0 => 0,
                    7 => 1,
                    k => u64::from(k) + 1,
                };
                word |= code << (3 * i);
            }
        }
        out.extend([most, least]);
        out.extend(&word.to_le_bytes()[..6]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the GPU makes of a BC4 block.
    fn decoded(block: &[u8]) -> [f32; 16] {
        let (a, b) = (f32::from(block[0]), f32::from(block[1]));
        let mut word = [0; 8];
        word[..6].copy_from_slice(&block[2..8]);
        let word = u64::from_le_bytes(word);
        std::array::from_fn(|i| match word >> (3 * i) & 7 {
            0 => a,
            1 => b,
            k if a > b => ((8 - k) as f32 * a + (k - 1) as f32 * b) / 7.0,
            _ => panic!("a flat block is its first end"),
        })
    }

    #[test]
    fn a_block_keeps_its_ends_and_is_near_between() {
        let texels: Vec<u8> = (0..16).map(|i| (i * i) as u8).collect();
        let block = bc4(&texels, 4);
        let out = decoded(&block);
        assert_eq!((block.len(), out[0], out[15]), (8, 0.0, 225.0));
        for (v, out) in texels.iter().zip(out) {
            assert!((f32::from(*v) - out).abs() <= 225.0 / 14.0 + 0.5, "{v} is {out}");
        }
        assert_eq!(decoded(&bc4(&[9; 16], 4)), [9.0; 16]);
        assert_eq!(bc4(&[200], 1).len(), 8, "the smallest mip");
    }

    #[test]
    fn alpha_is_how_much_is_there_and_grey_how_hot() -> Result<()> {
        // All there within the circle, its left half hot.
        let there = |x: u32, y: u32| (x as f32 - 127.5).hypot(y as f32 - 127.5) < 110.0;
        let image = image::GrayAlphaImage::from_fn(256, 256, |x, y| {
            image::LumaA([if x < 128 { 200 } else { 20 }, if there(x, y) { 255 } else { 0 }])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        image.write_to(&mut png, image::ImageFormat::Png)?;
        let made = picture(png.get_ref())?;
        // The mip of 4 x 4: one block of each.
        let four = &made.texture.levels[6];
        let (there, hot) = (decoded(&four[..8]), decoded(&four[8..]));
        assert!(there[5] > 250.0 && there[0] < 130.0, "{there:?}");
        assert!(hot[0] > 190.0, "cold air about it does not cool it: {hot:?}");
        assert!(hot[3] < 30.0, "{hot:?}");
        Ok(())
    }

    #[test]
    fn versions_of_a_picture_are_files_of_one_name() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ae-pictures-{}", std::process::id()));
        let (from, content) = (dir.join("from"), dir.join("content"));
        std::fs::create_dir_all(&from)?;
        std::fs::create_dir_all(&content)?;
        let args = [&from, &content].map(|p| p.display().to_string());
        let dark = png_of(&[0; 256 * 256], 256)?;
        let made = |files: &[&str]| -> Result<Vec<String>> {
            for file in files {
                std::fs::write(from.join(file), &dark)?;
            }
            pictures(&args)?;
            let all = std::fs::read_dir(content.join("particles"))?;
            let mut all: Vec<_> = all
                .map(|f| Ok(f?.file_name().to_string_lossy().into_owned()))
                .collect::<Result<_>>()?;
            all.sort();
            Ok(all)
        };
        let three = made(&["a.0.png", "a.1.png", "ab.png"])?;
        assert_eq!(three, ["a.0.ktx2", "a.1.ktx2", "ab.ktx2"]);
        assert!(content.join("ui/pictures/a.png").is_file());
        std::fs::remove_file(from.join("a.1.png"))?;
        assert_eq!(made(&[])?, ["a.0.ktx2", "ab.ktx2"], "one version less");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_picture_has_every_mip_and_is_dark_at_its_corners() -> Result<()> {
        let at = |v: usize| (v as f32 + 0.5) / 128.0 - 1.0;
        let ball = |i: usize| ((1.0 - at(i % 256).hypot(at(i / 256))).max(0.0) * 255.0) as u8;
        let texels: Vec<u8> = (0..256 * 256).map(ball).collect();
        let made = picture(&png_of(&texels, 256)?)?;
        assert_eq!(made.texture.levels.len(), 9);
        let file = ktx::read(&ktx::write(&made.texture, true)?)?;
        assert_eq!(file, made.texture);
        let bytes: usize = made.texture.levels.iter().map(Vec::len).sum();
        assert_eq!(bytes, 2 * 43704);
        let first = &made.texture.levels[2][..];
        assert!(
            first.as_chunks::<16>().0.iter().all(|b| b[..8] == b[8..]),
            "with no alpha both are the grey"
        );
        assert!(
            picture(&png_of(&[255; 256 * 256], 256)?).is_err(),
            "cut off at the edge"
        );
        assert!(picture(&png_of(&[0; 64 * 64], 64)?).is_err(), "too small");
        Ok(())
    }
}
