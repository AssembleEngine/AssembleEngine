//! What a damaged machine shows while it lives: sparks, smoke and fire that
//! break out on it as it is hit, though not each time, and now and then after,
//! the worse the more it is hurt. Its script
//! starts them ([`damaged`], next to the one it fights by).

use crate::{Health, Names, between, data, effect};
use ae_sdk::fx;
use ae_sdk::nav::Body;
use ae_sdk::script::{Either, Unit, callin, race};

/// The callin of a unit hit that has [`SPARKS`] of its health or less left.
pub const HURT: u32 = callin::GAME << 3;
/// The shares of its full health at which a machine sparks, smokes and burns.
pub const SPARKS: f32 = 0.7;
const SMOKES: f32 = 0.5;
const BURNS: f32 = 0.3;
/// How long it is between two times something may break out, at least and at
/// most.
const EVERY_MS: [u32; 2] = [1500, 6000];

/// The share of its full health that is left.
pub fn left(h: &Health) -> f32 {
    h.hp as f32 / h.max.max(1) as f32
}

/// One hit in this many shows.
const HITS: u32 = 3;

/// Breaks out for as long as it lives; until it is hurt it only waits for that.
pub async fn damaged(u: Unit, n: Names) {
    while left(&u.get::<Health>()) > SPARKS {
        u.callin(HURT).await;
    }
    loop {
        let hit = race(u.sleep(between(u, EVERY_MS, 3)), u.callin(HURT)).await;
        if matches!(hit, Either::Right(_)) && between(u, [0, HITS], 6) != 0 {
            continue;
        }
        let left = left(&u.get::<Health>());
        // Of what it is hurt enough for, or nothing this time.
        let shows = match between(u, [0, 6], 4) {
            0 | 1 => "damage_sparks",
            2 | 3 if left <= SMOKES => "damage_smoke",
            4 if left <= BURNS => "damage_fire",
            _ => continue,
        };
        let arm = n.arm.map_or(n.neck, |a| a.upper);
        let bone = [n.spine2, n.spine, n.head, arm][between(u, [0, 4], 5) as usize];
        let at = u.at_bone(bone, [0.0; 3]);
        let effect = data::effect_id(shows);
        let seed = fx::seed(u.entity(), u.tick(), effect as u64, bone);
        let scale = (0.35 * u.get::<Body>().radius).clamp(0.8, 2.0);
        effect::spawn(
            u.tick(),
            effect,
            effect::At::new(at.pos, scale, seed).on(u.entity(), at.local),
        );
    }
}
