//! Recoil's model format (`.s3o`): a tree of pieces of triangles, and the
//! names of two textures.

use anyhow::{Context, Result, bail, ensure};

const MAGIC: &[u8; 12] = b"Spring unit\0";
/// The most of a model's pieces and of its corners.
const MOST_PIECES: usize = 1 << 12;
const MOST_CORNERS: usize = 1 << 21;
/// A break between two strips.
const BREAK: u32 = u32::MAX;

/// A model as it stands at rest: x east, y up, z south, in Recoil's units,
/// which are metres here. Counterclockwise from outside.
#[derive(Clone, Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// In lower case, as their files in `unittextures/`.
    pub textures: [String; 2],
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    let end = at.checked_add(4).context("cut short")?;
    Ok(u32::from_le_bytes(
        b.get(at..end).context("cut short")?.try_into().unwrap(),
    ))
}

fn floats<const N: usize>(b: &[u8], at: usize) -> Result<[f32; N]> {
    let mut out = [0.0; N];
    for (i, v) in out.iter_mut().enumerate() {
        *v = f32::from_bits(u32_at(b, at + 4 * i)?);
        ensure!(v.is_finite(), "a number that is none");
    }
    Ok(out)
}

fn text(b: &[u8], at: usize) -> Result<String> {
    if at == 0 {
        return Ok(String::new());
    }
    let from = b.get(at..).context("cut short")?;
    let end = from.iter().position(|&c| c == 0).context("cut short")?;
    Ok(String::from_utf8_lossy(&from[..end]).to_lowercase())
}

pub fn read(b: &[u8]) -> Result<Mesh> {
    ensure!(b.starts_with(MAGIC), "not an s3o");
    ensure!(u32_at(b, 12)? == 0, "version {}", u32_at(b, 12)?);
    let mut mesh = Mesh {
        textures: [text(b, u32_at(b, 44)? as usize)?, text(b, u32_at(b, 48)? as usize)?],
        ..Mesh::default()
    };
    // Pieces yet to read, and where each one's parent stands.
    let mut left = vec![(u32_at(b, 36)? as usize, [0.0f32; 3])];
    let mut pieces = 0;
    while let Some((at, parent)) = left.pop() {
        pieces += 1;
        ensure!(pieces <= MOST_PIECES, "more than {MOST_PIECES} pieces");
        let word = |i: usize| u32_at(b, at.saturating_add(4 * i)).map(|v| v as usize);
        let own: [f32; 3] = floats(b, at.saturating_add(40))?;
        let here: [f32; 3] = std::array::from_fn(|i| parent[i] + own[i]);
        let (children, table) = (word(1)?, word(2)?);
        ensure!(children <= MOST_PIECES, "a piece of {children} pieces");
        for i in 0..children {
            left.push((u32_at(b, table.saturating_add(4 * i))? as usize, here));
        }
        let (corners, vertices, kind) = (word(3)?, word(4)?, word(6)?);
        let (count, indices) = (word(7)?, word(8)?);
        let first = mesh.positions.len();
        ensure!(
            first
                .saturating_add(corners)
                .max(mesh.indices.len().saturating_add(count))
                <= MOST_CORNERS,
            "more than {MOST_CORNERS} corners"
        );
        for i in 0..corners {
            let [x, y, z, nx, ny, nz, u, v] = floats(b, vertices.saturating_add(32 * i))?;
            mesh.positions.push([here[0] + x, here[1] + y, here[2] + z]);
            mesh.normals.push([nx, ny, nz]);
            mesh.uvs.push([u, v]);
        }
        let of = (0..count)
            .map(|i| u32_at(b, indices.saturating_add(4 * i)))
            .collect::<Result<Vec<u32>>>()?;
        let mut add = |t: [u32; 3]| -> Result<()> {
            ensure!(t.iter().all(|&i| (i as usize) < corners), "a corner it does not have");
            let t = t.map(|i| i + first as u32);
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                mesh.indices.extend(outward(&mesh.positions, &mesh.normals, t));
            }
            Ok(())
        };
        match kind {
            _ if of.is_empty() => {}
            0 => of.as_chunks::<3>().0.iter().try_for_each(|t| add(*t))?,
            1 => {
                for strip in of.split(|&i| i == BREAK) {
                    strip.windows(3).try_for_each(|t| add([t[0], t[1], t[2]]))?;
                }
            }
            2 => (of.as_chunks::<4>().0.iter())
                .try_for_each(|q| add([q[0], q[1], q[2]]).and_then(|()| add([q[0], q[2], q[3]])))?,
            k => bail!("a piece of primitives of kind {k}"),
        }
    }
    ensure!(!mesh.indices.is_empty(), "no triangles");
    Ok(mesh)
}

/// The triangle with its corners counterclockwise from where its normals point.
pub fn outward(at: &[[f32; 3]], normals: &[[f32; 3]], t: [u32; 3]) -> [u32; 3] {
    let [a, b, c] = t.map(|i| at[i as usize]);
    let [p, q] = [b, c].map(|v| [0, 1, 2].map(|i| v[i] - a[i]));
    let face = [0, 1, 2].map(|i| p[(i + 1) % 3] * q[(i + 2) % 3] - p[(i + 2) % 3] * q[(i + 1) % 3]);
    let along: f32 = t
        .iter()
        .flat_map(|&v| (0..3).map(move |i| face[i] * normals[v as usize][i]))
        .sum();
    match along < 0.0 {
        true => [t[0], t[2], t[1]],
        false => t,
    }
}
