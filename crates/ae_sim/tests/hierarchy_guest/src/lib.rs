//! The hierarchy test module: parents with children spawned as children,
//! read back through `parent` and `children`, and despawned with their
//! parents.
//!
//! Game parameter: the parent count.
//!
//! Systems, in schedule order:
//! * `start` (tick 0): the parents, each a `Parent { seq }`.
//! * `grow` (ticks 1..=3): each parent spawns a `Child { seq, tick }` as
//!   its child, twice on tick 2 (so siblings keep link order).
//! * `cull` (tick 4): parents whose `seq` is a multiple of 3 are despawned;
//!   their children go with them.
//! * `census`: each parent's `Count` is its children as `children` lists
//!   them, checked against `parent`, with the sum of their ticks in link
//!   order weighted by position (so a changed order changes it).
//! * `adopt` (tick 6): the first child of parent `seq` 1 moves to parent
//!   `seq` 2, and a link that would close a cycle is refused.

use ae_sdk::{Component, Entity, Run, Spawn, children, despawn, parent, schedule, set_parent, system};

#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Parent {
    pub seq: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Child {
    pub seq: u32,
    pub tick: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Count {
    pub children: u32,
    /// Sum of (position + 1) × tick over the children in link order.
    pub order: u32,
    /// Children whose `parent` is not this entity.
    pub wrong: u32,
}

#[system()]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    for seq in 0..run.param() as u32 {
        Spawn::new().with(&Parent { seq }).with(&Count::default()).submit();
    }
}

#[system(read(Parent))]
fn grow(run: &Run) {
    let t = run.tick();
    if !(1..=3).contains(&t) {
        return;
    }
    let (parents, ids) = (run.read::<Parent>(), run.entities());
    for i in run.rows() {
        let n = if t == 2 { 2 } else { 1 };
        for _ in 0..n {
            Spawn::new()
                .with(&Child {
                    seq: parents[i].seq,
                    tick: t as u32,
                })
                .submit_child(ids[i]);
        }
    }
}

#[system(read(Parent), after(grow))]
fn cull(run: &Run) {
    if run.tick() != 4 {
        return;
    }
    let (parents, ids) = (run.read::<Parent>(), run.entities());
    for i in run.rows() {
        if parents[i].seq % 3 == 0 {
            despawn(ids[i]);
        }
    }
}

#[system(serial, read(Parent), after(cull))]
fn adopt(run: &Run) {
    if run.tick() != 6 {
        return;
    }
    let (parents, ids) = (run.read::<Parent>(), run.entities());
    let (Some(a), Some(b)) = (
        (0..ids.len()).find(|&i| parents[i].seq == 1),
        (0..ids.len()).find(|&i| parents[i].seq == 2),
    ) else {
        return;
    };
    let mut kids = [Entity(0); 8];
    if children(ids[a], &mut kids) > 0 {
        set_parent(kids[0], ids[b]);
        // A parent under its own child: refused.
        set_parent(ids[b], kids[0]);
    }
}

#[system(read(Parent), get(Child), write(Count), after(grow, cull, adopt))]
fn census(run: &Run) {
    let (counts, ids) = (run.write::<Count>(), run.entities());
    for i in run.rows() {
        let mut kids = [Entity(0); 16];
        let n = children(ids[i], &mut kids);
        let mut c = Count {
            children: n as u32,
            ..Count::default()
        };
        for (k, &kid) in kids[..n.min(16)].iter().enumerate() {
            if parent(kid) != Some(ids[i]) {
                c.wrong += 1;
            }
            c.order += (k as u32 + 1) * run.get_of::<Child>(kid).map_or(1000, |ch| ch.tick);
        }
        counts[i] = c;
    }
}

schedule!(start, grow, cull, adopt, census);
