//! Lanes side by side, each with a shot that flies along +x and a ball that
//! crosses its path along +y at 26 m/s: whether and where they meet depends
//! on when each is there. A last few shots are special ([`special`]).
//!
//! Systems: `drive` (moves the balls), `host(spatial)`, `host(shots)`,
//! `impacts` (despawns each shot that ended and keeps what ended it in a
//! [`Landed`] row), `start` (tick 0).
//!
//! The map has no `host(ground)`, so the shots collide with units alone.

use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Ground, Position, Team};
use ae_sdk::shots::{Shot, ShotImpact, ShotMotion};
use ae_sdk::spatial::{VOLUME_BOX, VOLUME_SPHERE, VOLUME_WHILE_DYING, Volume, collide};
use ae_sdk::{Component, Entity, Run, Spawn, despawn, schedule, system};

pub const LANES: u32 = 400;
/// Metres between lanes, and the balls' radius and speed.
pub const LANE: f32 = 40.0;
pub const RADIUS: f32 = 1.0;
pub const SPEED: f32 = 26.0;
pub const DT: f32 = 1.0 / 30.0;

/// The lane a row belongs to.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Lane {
    pub n: u32,
    /// How its ball moves: 0 by its `Body`, else [`JUMPS`] or [`SINKS`].
    pub moves: u32,
}

/// In tick [`AT`] the ball is put 20 m on, across the shot's path.
pub const JUMPS: u32 = 1;
/// In tick [`AT`] the ground under the ball sinks by 3.8 m, and it passes
/// the shot's height half way.
pub const SINKS: u32 = 2;
/// The tick in which a shot of [`SLOW`] m/s passes 19 m.
pub const AT: u64 = 10;
pub const SLOW: f32 = 60.0;

/// A shot's end, as its event told it.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Landed {
    pub hit: Entity,
    pub tick: u64,
    pub point: [f32; 3],
    pub kind: u32,
    /// Its weapon (the lane).
    pub lane: u32,
    /// How many ends it had this tick.
    pub ends: u32,
}

/// A fraction that differs by lane.
pub fn part(n: u32, k: u32) -> f32 {
    ((n.wrapping_mul(2_654_435_761).wrapping_add(k.wrapping_mul(0x9E37_79B9)) >> 8) & 0xFFFF) as f32 / 65536.0
}

/// Lane `n`: the shot's speed, and where on its way and when (seconds) the
/// ball crosses.
pub fn lane(n: u32) -> (f32, f32, f32) {
    let speed = 80.0 + 320.0 * part(n, 1);
    let at = 20.0 + 60.0 * part(n, 2);
    // The ball crosses the line up to 0.1 s before or after the shot.
    (speed, at, at / speed + (part(n, 3) - 0.5) * 0.2)
}

// After the flight, as a game's weapons fire: the first step is tick 1's.
#[system(after(impacts))]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    for n in 0..LANES {
        let (speed, at, when) = lane(n);
        let y = 50.0 + n as f32 * LANE;
        Spawn::new()
            .with(&Position {
                x: 100.0 + at,
                y: y - SPEED * when,
            })
            .with(&Body {
                vx: 0.0,
                vy: SPEED,
                radius: RADIUS,
            })
            .with(&Ground::default())
            .with(&Volume {
                shape: VOLUME_SPHERE,
                centre: [0.0, 10.0, 0.0],
                half: [RADIUS; 3],
            })
            .with(&Team { ally: 1 })
            .with(&Lane { n, moves: 0 })
            .submit();
        shot(n, [100.0, 10.0, y], [speed, 0.0, 0.0], 0.0, 60);
    }
    special();
    fused();
    dying();
}

/// `LANES`: a velocity that is not a number; `+ 1`: one past the limits;
/// `+ 2`: one that meets nothing and ends after 10 ticks; `+ 3`: one that
/// falls; `+ 4`: one with an ally in its way; `+ 5` and `+ 6`: ones whose
/// ball [`JUMPS`] or [`SINKS`] past them; `+ 7`: one whose fuse tells it of
/// a ball it passes; `+ 8`: one the water slows; `+ 9`: one that another,
/// `+ 10`, is sent to meet ([`intercept`]); `+ 11`: one that passes the
/// corner of a long box aslant, and is past it before it is abreast of its
/// middle; `+ 12` and `+ 13`: ones with a dying ball in their way, which only
/// the first's volume keeps there ([`dying`]).
fn special() {
    let from = [100.0, 10.0, 10.0];
    shot(LANES, from, [f32::from_bits(0x7FC0_0000), 0.0, 0.0], 0.0, 60);
    shot(LANES + 1, from, [0.0, 3e8, 0.0], 0.0, 60);
    shot(LANES + 2, from, [0.0, 50.0, 0.0], 0.0, 10);
    shot(LANES + 3, from, [0.0, 0.0, 0.0], 20.0, 30);
    for (k, ally, moves, off, up) in [(4, 0, 0, 0.0, 0.0), (5, 1, JUMPS, -10.0, 0.0), (6, 1, SINKS, 0.0, 1.9)] {
        let n = LANES + k;
        let y = 50.0 + LANES as f32 * LANE + (k - 4) as f32 * 40.0;
        Spawn::new()
            .with(&Position { x: 119.0, y: y + off })
            .with(&Body {
                vx: 0.0,
                vy: 0.0,
                radius: RADIUS,
            })
            .with(&Ground {
                y: up,
                ..Ground::default()
            })
            .with(&Volume {
                shape: VOLUME_SPHERE,
                centre: [0.0, 10.0, 0.0],
                half: [RADIUS; 3],
            })
            .with(&Team { ally })
            .with(&Lane { n, moves })
            .submit();
        shot(n, [100.0, 10.0, y], [SLOW, 0.0, 0.0], 0.0, 30);
    }
}

/// Metres: how far `LANES + 7` passes its ball's surface, and its fuse.
pub const PASSES: f32 = 4.0;
pub const FUSE: f32 = 5.0;

/// Where the lane of shot `LANES + k` is.
fn side(k: u32) -> f32 {
    50.0 + (LANES + k) as f32 * LANE
}

fn fused() {
    Spawn::new()
        .with(&Position { x: 200.0, y: side(13) })
        .with(&Body {
            vx: 0.0,
            vy: 0.0,
            radius: RADIUS,
        })
        .with(&Ground::default())
        .with(&Volume {
            shape: VOLUME_BOX,
            centre: [0.0, 10.0, 0.0],
            half: [10.0, 2.0, 2.0],
        })
        .with(&Team { ally: 1 })
        .with(&Lane {
            n: LANES + 11,
            moves: 0,
        })
        .submit();
    Spawn::new()
        .with(&Position {
            x: 130.0,
            y: side(7) + RADIUS + PASSES,
        })
        .with(&Body {
            vx: 0.0,
            vy: 0.0,
            radius: RADIUS,
        })
        .with(&Ground::default())
        .with(&Volume {
            shape: VOLUME_SPHERE,
            centre: [0.0, 10.0, 0.0],
            half: [RADIUS; 3],
        })
        .with(&Team { ally: 1 })
        .with(&Lane { n: LANES + 7, moves: 0 })
        .submit();
    let base = |n: u32| Shot {
        weapon: n as u64,
        ends: 30,
        flags: collide::ENEMY,
        ..Shot::default()
    };
    for (shot, pos, vel) in [
        (
            Shot {
                fuse: FUSE,
                ..base(LANES + 7)
            },
            [100.0, 10.0, side(7)],
            [SLOW, 0.0, 0.0],
        ),
        (
            Shot {
                drag: 3.0,
                gravity: 6.0,
                ..base(LANES + 8)
            },
            [100.0, 10.0, side(8)],
            [SLOW, 0.0, 0.0],
        ),
        (base(LANES + 9), [100.0, 10.0, side(9)], [SLOW, 0.0, 0.0]),
        (
            Shot {
                fuse: 3.0,
                ..base(LANES + 11)
            },
            [223.3, 10.0, side(13) - 9.3],
            [-SLOW * 0.5, 0.0, SLOW * 0.5],
        ),
    ] {
        Spawn::new().with(&shot).with(&ShotMotion { pos, vel }).submit();
    }
}

fn dying() {
    for (k, stays) in [(12, VOLUME_WHILE_DYING), (13, 0)] {
        let y = side(k + 4);
        Spawn::new()
            .with(&Position { x: 119.0, y })
            .with(&Body {
                vx: 0.0,
                vy: 0.0,
                radius: RADIUS,
            })
            .with(&Ground::default())
            .with(&Volume {
                shape: VOLUME_SPHERE | stays,
                centre: [0.0, 10.0, 0.0],
                half: [RADIUS; 3],
            })
            .with(&Team { ally: 1 })
            .with(&Dying {
                killed_at: 0,
                cause: 0,
                flags: 0,
            })
            .submit();
        shot(LANES + k, [100.0, 10.0, y], [SLOW, 0.0, 0.0], 0.0, 30);
    }
}

/// In tick 1 the shot that meets `LANES + 9` sets out towards it, 1 m to
/// its side.
#[system(serial, read(Shot), after(start))]
fn intercept(run: &Run) {
    if run.tick() != 1 {
        return;
    }
    for i in run.rows() {
        if run.read::<Shot>()[i].weapon == (LANES + 9) as u64 {
            Spawn::new()
                .with(&Shot {
                    target: run.entities()[i],
                    weapon: (LANES + 10) as u64,
                    ends: 60,
                    flags: collide::PROJECTILE,
                    fuse: 2.0,
                    ..Shot::default()
                })
                .with(&ShotMotion {
                    pos: [160.0, 10.0, side(9) + 1.0],
                    vel: [-SLOW, 0.0, 0.0],
                })
                .submit();
        }
    }
}

fn shot(n: u32, pos: [f32; 3], vel: [f32; 3], gravity: f32, ends: u64) {
    Spawn::new()
        .with(&Shot {
            owner: Entity(0),
            weapon: n as u64,
            ends,
            flags: collide::ENEMY,
            gravity,
            ..Shot::default()
        })
        .with(&ShotMotion { pos, vel })
        .submit();
}

#[system(read(Body, Lane), write(Position, Ground))]
fn drive(run: &Run) {
    let (bodies, lanes) = (run.read::<Body>(), run.read::<Lane>());
    let (positions, grounds) = (run.write::<Position>(), run.write::<Ground>());
    for i in run.rows() {
        positions[i].y += bodies[i].vy * DT;
        match lanes[i].moves {
            JUMPS if run.tick() == AT => positions[i].y += 20.0,
            SINKS if run.tick() == AT => grounds[i].y -= 3.8,
            _ => {}
        }
    }
}

#[system(get(Shot), reads_events(ShotImpact))]
fn impacts(run: &Run) {
    let all = run.events::<ShotImpact>();
    for x in all {
        Spawn::new()
            .with(&Landed {
                hit: x.hit,
                tick: run.tick(),
                point: x.point,
                kind: x.kind,
                lane: run.get_of::<Shot>(x.shot).map_or(u32::MAX, |s| s.weapon as u32),
                ends: all.iter().filter(|o| o.shot == x.shot).count() as u32,
            })
            .submit();
        despawn(x.shot);
    }
}

// No system names these, but rows here have them: their records go in this crate
// so they are in the module's schema.
ae_sdk::declare!(Team);
ae_sdk::declare!(Dying);

schedule!(drive, host(spatial), host(shots), impacts, start, intercept);
