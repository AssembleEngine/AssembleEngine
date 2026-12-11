//! The effects-at-joints test module (M14 step 6, B): units in a grid, each
//! turned its own way (every third tilted), emitting two effects at bones
//! every tick. No clip plays and no bone is custom: the bones are where the
//! model's rest pose puts them (`ae_sdk::aim::bone_world`), which the
//! engine's model service gives.
//!
//! Game parameter: bits 0..16 the unit count (a grid of 4 m steps); 16..24
//! the grid's corner x in 16 m; 24..32 the corner y.
//!
//! Systems, in schedule order:
//! * `start` (tick 0): the units with a `Position`, a `Body`, `Layers` on the Fox and a
//!   mixed `Orientation`.
//! * `emit`: a `"flash"` 0.3 m along `FORWARD` from the head, then a
//!   `"smoke"` 0.2 m up from the spine, both [`Mark`]s sent on the `fx`
//!   channel (`ae_sdk::channel`).

use ae_sdk::abi::name_id;
use ae_sdk::aim::{Orientation, rotation};
use ae_sdk::anim::{self, Axis, BoneAnim, BoneId, Layers, deg, model_id};
use ae_sdk::fx::{at_bone, seed};
use ae_sdk::nav::{Body, Position};
use ae_sdk::{Run, Spawn, schedule, system};

/// The units' model.
pub const MODEL: &str = "fox";
/// The effects' names (the client maps them to the catalogue's indices).
pub const FLASH: &str = "flash";
pub const SMOKE: &str = "smoke";
/// The channel the marks go on.
pub const CHANNEL: &str = "fx";

/// An effect at a bone, as this module sends it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub entity: u64,
    pub tick: u64,
    pub effect: u64,
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub seed: u32,
    pub bone: u32,
}

/// The bones they start at, by name (the model service resolves them).
pub const HEAD: &str = "b_Head_05";
pub const SPINE: &str = "b_Spine01_02";

#[system()]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    let p = run.param();
    let n = (p & 0xffff) as u32;
    let (x0, y0) = (((p >> 16) & 0xff) as f32 * 16.0, ((p >> 24) & 0xff) as f32 * 16.0);
    let (step, radius) = (4.0f32, 1.0f32);
    for i in 0..n {
        let (x, y) = (x0 + (i % 16) as f32 * step, y0 + (i / 16) as f32 * step);
        let way = deg((i * 37 % 360) as f32);
        let facing = Orientation::along(ae_sdk::math::cos(way), ae_sdk::math::sin(way));
        let facing = match i % 3 {
            0 => facing.then(rotation(Axis::RIGHT.v, deg(12.0))),
            1 => facing.then(rotation(Axis::FORWARD.v, deg(-9.0))),
            _ => facing,
        };
        Spawn::new()
            .with(&Position { x, y })
            .with(&Body {
                vx: 0.0,
                vy: 0.0,
                radius,
            })
            .with(&Layers::new(model_id(MODEL)))
            .with(&facing)
            .submit();
    }
}

#[system(read(Position, Body, Layers, Orientation), get(BoneId, BoneAnim), after(start))]
fn emit(run: &Run) {
    let (positions, bodies, layers, orientations, ids) = (
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.entities(),
    );
    let model = model_id(MODEL);
    let (head, spine) = (anim::bone(model, HEAD), anim::bone(model, SPINE));
    let (Some(head), Some(spine)) = (head, spine) else {
        return;
    };
    let (flash, smoke) = (name_id(FLASH), name_id(SMOKE));
    let forward = Axis::FORWARD.v.map(|v| 0.3 * v);
    let (tick, channel) = (run.tick(), name_id(CHANNEL));
    for i in run.rows() {
        let (m, p, b, o) = (layers[i].model, &positions[i], &bodies[i], &orientations[i]);
        for (bone, offset, effect) in [(head, forward, flash), (spine, [0.0, 0.2, 0.0], smoke)] {
            let at = at_bone(ids[i], m, tick, bone, offset, p, b, o);
            ae_sdk::channel::send_value(
                channel,
                &Mark {
                    entity: ids[i].0,
                    tick,
                    effect,
                    pos: at.pos,
                    dir: at.dir,
                    seed: seed(ids[i], tick, effect, bone),
                    bone: bone as u32,
                },
            );
        }
    }
}

schedule!(start, emit);
