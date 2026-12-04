//! Parent links in the sim (`ae_spawn_child`, `ae_set_parent`,
//! `ae_parent`, `ae_children`) on the `hierarchy_guest` module.
//!
//! Checked at the machine's workers (up to 8), then 1, 2 and 4:
//! * after the spawns, each parent lists its 4 children in link order
//!   (ticks 1, 2, 2, 3), each of which names it as its parent;
//! * a despawned parent takes its children with it;
//! * a child moved to another parent is listed there last, and a link
//!   that would close a cycle changes nothing;
//! * the digests are equal, and parent links are part of them.
//!
//! One runtime at a time: the column arena is process-wide.

use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
use std::path::Path;

const PARENTS: u64 = 40;

fn decode<T: Copy>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

#[derive(Clone, Copy, Debug)]
struct Parent {
    seq: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Count {
    children: u32,
    order: u32,
    wrong: u32,
}

#[test]
fn parents_and_children_follow_commands_the_same_at_any_worker_count() -> Result<()> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/hierarchy_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_sim_tests_hierarchy_guest")?;
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let max = cores.clamp(1, 8);
    let cfg = RuntimeConfig {
        max_workers: max,
        range_rows: 8,
        parallel_min_rows: 1,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;
    let mut order = vec![max];
    order.extend([1, 2, 4, 8].into_iter().filter(|&w| w < max));
    let mut base: Option<(usize, u128)> = None;
    for &w in &order {
        let mut world = rt.world_for(PARENTS, w)?;
        let counts = |rt: &Runtime, world: &_| -> Result<BTreeMap<u32, Count>> {
            let seqs: BTreeMap<u64, Parent> = rt
                .rows(world, "Parent")?
                .into_iter()
                .map(|(e, b)| (e, decode(&b)))
                .collect();
            Ok(rt
                .rows(world, "Count")?
                .into_iter()
                .map(|(e, b)| (seqs[&e].seq, decode::<Count>(&b)))
                .collect())
        };
        for _ in 0..4 {
            rt.tick(&mut world, w)?;
        }
        // Ticks 1, 2, 2, 3 in link order: 1·1 + 2·2 + 3·2 + 4·3.
        let full = Count {
            children: 4,
            order: 1 + 4 + 6 + 12,
            wrong: 0,
        };
        let c = counts(&rt, &world)?;
        ensure!(
            c.len() == PARENTS as usize && c.values().all(|&v| v == full),
            "{w} workers, tick 3: {c:?}"
        );
        ensure!(rt.count(&world, "Child")? == 4 * PARENTS as usize);
        rt.tick(&mut world, w)?;
        let culled = (0..PARENTS as u32).filter(|s| s % 3 == 0).count();
        let left = PARENTS as usize - culled;
        ensure!(
            rt.count(&world, "Parent")? == left,
            "{w} workers: parents after the cull"
        );
        ensure!(
            rt.count(&world, "Child")? == 4 * left,
            "{w} workers: {} children after the cull, want {}",
            rt.count(&world, "Child")?,
            4 * left
        );
        for _ in 0..3 {
            rt.tick(&mut world, w)?;
        }
        let c = counts(&rt, &world)?;
        // Parent 1's first child (tick 1) moved to the end of parent 2's.
        ensure!(
            c[&1]
                == Count {
                    children: 3,
                    order: 2 + 4 + 9,
                    wrong: 0
                },
            "{w} workers: parent 1 {:?}",
            c[&1]
        );
        ensure!(
            c[&2]
                == Count {
                    children: 5,
                    order: full.order + 5,
                    wrong: 0
                },
            "{w} workers: parent 2 {:?}",
            c[&2]
        );
        let digest = rt.digest(&world)?;
        ensure!(
            digest
                .parts
                .iter()
                .any(|(name, _, rows)| name == "(hierarchy)" && *rows == 4 * left as u64),
            "{w} workers: the digest has no hierarchy part of {} links: {:?}",
            4 * left,
            digest.parts
        );
        match &base {
            None => base = Some((w, digest.total)),
            Some((w0, d0)) => ensure!(
                digest.total == *d0,
                "{w} workers: digest {:032x}, {w0} workers {d0:032x}",
                digest.total
            ),
        }
        eprintln!("{w} worker(s): digest {:032x}", digest.total);
    }
    Ok(())
}
