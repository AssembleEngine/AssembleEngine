//! A tile of ground woven from patches of a map's own normals (image quilting,
//! Efros and Freeman 2001): each patch is laid over the ones before it where
//! they agree best, and cut along the path where they differ least. The
//! tile's own edges meet the same way, so it repeats.

/// Texels (metres) along a patch, and how far it lies over its neighbours.
pub const PATCH: usize = 24;
const OVER: usize = 8;
pub const STEP: usize = PATCH - OVER;
/// Patches tried for each place.
const TRIES: usize = 60;

/// A normal's way across and down.
pub type Texel = [f32; 2];

fn apart(a: &Texel, b: &Texel) -> f32 {
    (0..2).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum()
}

/// For each of `PATCH` lines along an edge, how far in from it the new patch
/// starts: the cheapest path through the overlap's `cost(line, depth)`.
fn seam(cost: impl Fn(usize, usize) -> f32) -> [usize; PATCH] {
    let mut sums = [[0.0f32; OVER]; PATCH];
    let steps = |d: usize| d.saturating_sub(1)..(d + 2).min(OVER);
    for line in 0..PATCH {
        for d in 0..OVER {
            let before = match line {
                0 => 0.0,
                _ => steps(d).map(|e| sums[line - 1][e]).fold(f32::MAX, f32::min),
            };
            sums[line][d] = before + cost(line, d);
        }
    }
    let least = |line: usize, of: std::ops::Range<usize>| of.min_by(|&a, &b| sums[line][a].total_cmp(&sums[line][b]));
    let mut path = [0; PATCH];
    path[PATCH - 1] = least(PATCH - 1, 0..OVER).unwrap_or(0);
    for line in (0..PATCH - 1).rev() {
        path[line] = least(line, steps(path[line + 1])).unwrap_or(0);
    }
    path
}

/// A tile `side` texels square, a multiple of [`STEP`], of `patches` (each
/// [`PATCH`] square). `pick(n)`: a number below `n`.
pub fn weave(side: usize, patches: &[Vec<Texel>], mut pick: impl FnMut(usize) -> usize) -> Vec<Texel> {
    let mut tile = vec![[0.0; 2]; side * side];
    if patches.is_empty() {
        return tile;
    }
    let mut laid = vec![false; side * side];
    let n = side / STEP;
    for place in 0..n * n {
        let at = |x: usize, y: usize| (place / n * STEP + y) % side * side + (place % n * STEP + x) % side;
        let differ = |p: &[Texel], x: usize, y: usize| match laid[at(x, y)] {
            true => apart(&p[y * PATCH + x], &tile[at(x, y)]),
            false => 0.0,
        };
        let total = |p: &[Texel]| {
            (0..PATCH * PATCH)
                .step_by(2)
                .map(|i| differ(p, i % PATCH, i / PATCH))
                .sum::<f32>()
        };
        let best = (0..TRIES)
            .map(|_| &patches[pick(patches.len())])
            .map(|p| (total(p), p))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
            .1;
        // An edge with nothing under it is not cut.
        let last = PATCH - 1;
        let under = |x: usize, y: usize| laid[at(x, y)];
        let edge = |covered: bool, cost: &dyn Fn(usize, usize) -> f32| covered.then(|| seam(cost));
        let west = edge(under(0, PATCH / 2), &|y, d| differ(best, d, y));
        let east = edge(under(last, PATCH / 2), &|y, d| differ(best, last - d, y));
        let north = edge(under(PATCH / 2, 0), &|x, d| differ(best, x, d));
        let south = edge(under(PATCH / 2, last), &|x, d| differ(best, x, last - d));
        let inside = |cut: &Option<[usize; PATCH]>, line: usize, d: usize| cut.as_ref().is_none_or(|c| d >= c[line]);
        for y in 0..PATCH {
            for x in 0..PATCH {
                let mine = inside(&west, y, x)
                    && inside(&east, y, last - x)
                    && inside(&north, x, y)
                    && inside(&south, x, last - y);
                if mine || !laid[at(x, y)] {
                    tile[at(x, y)] = best[y * PATCH + x];
                }
            }
        }
        for i in 0..PATCH * PATCH {
            laid[at(i % PATCH, i / PATCH)] = true;
        }
    }
    tile
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tile is made of its patches' texels, and of the same ones each time.
    #[test]
    fn a_tile_is_its_patches_and_the_same_each_time() {
        let patches: Vec<Vec<Texel>> = (0..5)
            .map(|p| (0..PATCH * PATCH).map(|i| [p as f32, (i % 7) as f32]).collect())
            .collect();
        let make = || {
            let mut n = 0;
            weave(48, &patches, |of| {
                n += 7;
                n % of
            })
        };
        let tile = make();
        assert_eq!(tile.len(), 48 * 48);
        assert!(
            tile.iter().all(|t| t[0] < 5.0 && t[1] < 7.0 && t[0].fract() == 0.0),
            "no texel is left bare or mixed"
        );
        assert_eq!(tile, make());
        assert!(weave(48, &[], |_| 0).iter().all(|t| *t == [0.0; 2]));
    }

    /// Across its edges a tile of a smooth ground is as smooth as inside.
    #[test]
    fn a_tile_meets_itself() {
        // Waves that fit the tile: some patch agrees with any place's neighbours.
        let wave = |x: usize| ((x % 16) as f32 / 16.0 * std::f32::consts::TAU).sin() * 50.0;
        let patches: Vec<Vec<Texel>> = (0..16)
            .map(|from| (0..PATCH * PATCH).map(|i| [wave(from + i % PATCH), 0.0]).collect())
            .collect();
        let mut n = 0;
        let tile = weave(64, &patches, |of| {
            n += 1;
            n % of
        });
        let step = (0..64 * 64)
            .map(|i| (tile[i][0] - tile[i / 64 * 64 + (i + 1) % 64][0]).abs())
            .fold(0.0, f32::max);
        assert!(step < 21.0, "a step of {step} between neighbours");
    }
}
