//! The singleton test module (`tests/singles.rs`).
//!
//! Game parameter: the unit count.
//!
//! Systems, in schedule order:
//! * `start` (tick 0): the units.
//! * `open` (tick [`OPEN`]): every range sets `State`, with its own number:
//!   the last range's stays. `Secret` too.
//! * `count`: adds its rows to `State.units` in place, range by range.
//! * `note`: each unit's `Note` takes `State.units`, or [`NONE`] without one.
//!
//! Stream systems: `view` sends the `always` singletons, `view_secret` what
//! the observer may know of `Secret`, which is `never`.

use ae_sdk::{Component, Run, Spawn, schedule, set_single, system};

pub const OPEN: u64 = 2;
pub const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Note {
    pub units: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(singleton, view = "always")]
pub struct State {
    pub units: u32,
    pub range: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(singleton)]
pub struct Secret {
    pub word: u32,
}

#[system(once)]
fn start(run: &Run) {
    for _ in 0..run.param() {
        Spawn::new().with(&Note::default()).submit();
    }
}

#[system(read(Note))]
fn open(run: &Run) {
    if run.tick() == OPEN {
        set_single(&State {
            units: 0,
            range: run.range(),
        });
        set_single(&Secret { word: 7 });
    }
}

#[system(serial, read(Note), single_mut(State))]
fn count(run: &Run) {
    if let Some(state) = run.single_mut::<State>() {
        state.units += run.len() as u32;
    }
}

#[system(write(Note), single(State))]
fn note(run: &Run) {
    let units = run.single::<State>().map_or(NONE, |s| s.units);
    run.write::<Note>().fill(Note { units });
}

#[system(stream)]
fn view(run: &Run) {
    run.stream_singles();
}

/// Observer 0 knows the word; the others that there is one.
#[system(stream, single(Secret))]
fn view_secret(run: &Run) {
    if let Some(secret) = run.single::<Secret>() {
        let word = if run.observer() == 0 { secret.word } else { 0 };
        run.stream_single(&Secret { word });
    }
}

schedule!(start, open, count, note, view, view_secret);
