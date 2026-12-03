//! The `ae_ecs` backend over a page pool: component columns take the pool's
//! pages and entity ids do not, worlds share the pool and give their pages
//! back, and a pool out of pages is an error that leaves the world as it
//! was.

use ae_store::backend::World;
use ae_store::pages::{Grow, PagePool};
use ae_store::{Access, ComponentId, EntityId, Term};
use std::sync::{Arc, Mutex};

const BYTES: usize = 8 << 20;

fn pool(bytes: usize) -> Arc<PagePool> {
    Arc::new(PagePool::reserved(bytes))
}

fn world(pool: &Arc<PagePool>) -> (World, ComponentId, ComponentId) {
    let mut w = World::new(Box::new(pool.clone()));
    let pos = w.register_component("Pos", 1, 8, 4).unwrap();
    let hp = w.register_component("Hp", 2, 4, 4).unwrap();
    (w, pos, hp)
}

/// Spawn, despawn every third, add `Hp` to every fifth; each live row's
/// entity, in query order.
fn run(pool: &Arc<PagePool>) -> Vec<u64> {
    let (mut w, pos, hp) = world(pool);
    let ids: Vec<EntityId> = (0..5000u32)
        .map(|i| w.spawn(&[(pos, &[i.to_le_bytes(), i.to_le_bytes()].concat())]).unwrap())
        .collect();
    for (i, &e) in ids.iter().enumerate() {
        if i % 3 == 0 {
            assert!(w.delete_entity(e));
        } else if i % 5 == 0 {
            w.set_component(e, hp, &7u32.to_le_bytes()).unwrap();
        }
    }
    let terms = [Term {
        component: pos,
        access: Access::Read,
    }];
    let q = w.create_query(&terms).unwrap();
    let mut rows = Vec::new();
    w.for_each_chunk(q, &terms, |chunk| {
        assert!(pool.contains(chunk.fields[0]), "component columns are in the pool");
        assert!(!pool.contains(chunk.entities.cast()), "entity ids are not");
        assert!(chunk.count <= ae_store::backend::PAGE_ROWS, "a chunk is a page");
        let ids = unsafe { std::slice::from_raw_parts(chunk.entities, chunk.count) };
        for (r, &e) in ids.iter().enumerate() {
            let at = unsafe { chunk.fields[0].add(r * 8) };
            // Values survived the moves between archetypes and the growth.
            let x = unsafe { at.cast::<u32>().read() };
            assert_eq!(x + 1, e as u32, "entity {e:#x}");
            rows.push(e);
        }
        Ok(())
    })
    .unwrap();
    rows
}

#[test]
fn columns_take_the_pools_pages_and_give_them_back() {
    let pool = pool(BYTES);
    let first = run(&pool);
    assert_eq!(first.len(), 5000 - 5000usize.div_ceil(3));
    assert_eq!(pool.stats().used, 0, "the dropped world gave its pages back");
    // The same commands give the same world.
    assert_eq!(run(&pool), first);
}

#[test]
fn worlds_share_one_pool() {
    let pool = pool(BYTES);
    let (mut a, pos_a, _) = world(&pool);
    let (mut b, pos_b, _) = world(&pool);
    let x = a.spawn(&[(pos_a, &[1u8; 8])]).unwrap();
    let y = b.spawn(&[(pos_b, &[2u8; 8])]).unwrap();
    assert_eq!(unsafe { *a.get_component(x, pos_a).unwrap() }, 1);
    assert_eq!(unsafe { *b.get_component(y, pos_b).unwrap() }, 2);
    assert_ne!(a.get_component(x, pos_a), b.get_component(y, pos_b));
}

#[test]
fn a_full_pool_is_an_error_that_changes_nothing() {
    let pool = pool(1 << 20);
    let (mut w, pos, _) = world(&pool);
    let value = |i: u32| [i.to_le_bytes(), i.to_le_bytes()].concat();
    let mut spawned = Vec::new();
    let full = loop {
        let i = spawned.len() as u32;
        match w.spawn(&[(pos, &value(i))]) {
            Ok(e) => spawned.push(e),
            Err(error) => break error,
        }
        assert!(spawned.len() < 1 << 20, "a million rows of 8 bytes do not fit in 1 MiB");
    };
    assert!(format!("{full:#}").contains("column memory exhausted"), "{full:#}");

    // Adding `Big` moves a row into a new archetype whose first page (1024
    // rows of 128 KiB) is more than all the free memory: refused, and the
    // entity keeps its `Pos` and gains nothing.
    let big = w.register_component("Big", 3, 128 << 10, 8).unwrap();
    let e = spawned[5];
    assert!(w.set_component(e, big, &vec![0u8; 128 << 10]).is_err());
    assert!(!w.has_component(e, big));
    assert_eq!(unsafe { *w.get_component(e, pos).unwrap().cast::<u32>() }, 5);

    // What fits still works: overwriting in place, and spawning into a row
    // a despawn freed.
    w.set_component(e, pos, &value(50)).unwrap();
    assert_eq!(unsafe { *w.get_component(e, pos).unwrap().cast::<u32>() }, 50);
    assert!(w.delete_entity(spawned[0]));
    let again = w.spawn(&[(pos, &value(1))]).unwrap();
    assert!(w.entity_alive(again));
}

#[test]
fn guest_misuse_is_an_error() {
    let pool = pool(BYTES);
    let (mut w, pos, hp) = world(&pool);
    assert!(w.spawn(&[(pos, &[0u8; 4])]).is_err(), "wrong size");
    assert!(w.spawn(&[(ComponentId(99), &[0u8; 4])]).is_err(), "unknown component");
    let e = w.spawn(&[(pos, &[0u8; 8]), (pos, &[1u8; 8])]).unwrap();
    assert_eq!(
        unsafe { *w.get_component(e, pos).unwrap() },
        1,
        "the last value of a repeated component"
    );
    assert!(
        w.set_component(EntityId(e.0 + (1 << 32)), hp, &[0u8; 4]).is_err(),
        "dead entity"
    );
    assert!(w.get_component(EntityId(0), pos).is_none());
    assert!(w.register_component("Pos", 3, 8, 4).is_err(), "a name twice");
    assert!(
        w.register_component("Big", 4, 8192, 8192).is_err(),
        "alignment above 4 KiB"
    );
}

#[test]
fn a_growing_pool_asks_before_using_more_and_stops_when_refused() {
    let buffer = PagePool::reserved(BYTES);
    let base = buffer.base();
    // The hook allows up to 1 MiB and records what it was asked for.
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = asked.clone();
    let grow: Grow = Box::new(move |len| {
        log.lock().unwrap().push(len);
        len <= 1 << 20
    });
    let pool = Arc::new(unsafe { PagePool::new(base, BYTES, 4096, 0, Some(grow), Box::new(buffer)) });
    let (mut w, pos, _) = world(&pool);
    let value = |i: u32| [i.to_le_bytes(), i.to_le_bytes()].concat();
    let mut spawned = 0u32;
    let full = loop {
        match w.spawn(&[(pos, &value(spawned))]) {
            Ok(_) => spawned += 1,
            Err(error) => break error,
        }
        assert!(spawned < 1 << 20, "the hook's refusal never stopped the world");
    };
    assert!(format!("{full:#}").contains("column memory exhausted"), "{full:#}");
    // The pool asks only as its top passes what it has: each request is
    // larger than the last, and only the last was refused.
    let asked = asked.lock().unwrap();
    assert!(asked.windows(2).all(|p| p[0] < p[1]), "{asked:?}");
    assert!(
        *asked.last().unwrap() > 1 << 20,
        "the refused request was past the hook's limit"
    );
    assert!(asked[..asked.len() - 1].iter().all(|&len| len <= 1 << 20));
    assert!(spawned > 0);
}
