//! Deferred structural commands.

use crate::events::EventLog;
use ae_store::backend::World;
use ae_store::{ComponentId, EntityId};
use anyhow::{Result, ensure};

/// Where a command came from. Commands are applied in key order, which is
/// independent of which worker ran which range and when.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CommandKey {
    /// Position of the system in the schedule.
    pub system: u32,
    /// Index of the work range within the system's ranges (table order, then
    /// row order within the table).
    pub range: u32,
    /// Order of the command within that range's call.
    pub seq: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// New entity with these components (sorted by id, no duplicates).
    Spawn(Vec<(ComponentId, Vec<u8>)>),
    Despawn(EntityId),
    /// Add the component, or overwrite it if present.
    Add(EntityId, ComponentId, Vec<u8>),
    Remove(EntityId, ComponentId),
    /// New entity with these components, the last child of the entity (no
    /// entity when it is gone).
    SpawnChild(EntityId, Vec<(ComponentId, Vec<u8>)>),
    /// Make the first entity the last child of the second, or a root when
    /// the second is null (a no-op when an entity is gone, or when the
    /// first is the second or one of its ancestors).
    SetParent(EntityId, EntityId),
    /// Set the world's singleton, the first or over the one there.
    SetSingle(ComponentId, Vec<u8>),
}

/// A channel send by a system: channel name id and the record's bytes.
pub type Sent = (CommandKey, u64, Vec<u8>);

/// One worker's commands (and emitted events) for the current layer.
#[derive(Default)]
pub struct CommandBuffer {
    current: Option<(u32, u32)>,
    seq: u32,
    event_seq: u32,
    send_seq: u32,
    entries: Vec<(CommandKey, Command)>,
    events: EventLog,
    sends: Vec<Sent>,
}

impl CommandBuffer {
    /// Start recording for a work range. Must precede every guest call.
    pub fn begin(&mut self, system: u32, range: u32) {
        self.current = Some((system, range));
        self.seq = 0;
        self.event_seq = 0;
        self.send_seq = 0;
    }

    /// Record `count` events of one stream, packed in `bytes`, under the
    /// current range's next keys. Events have their own sequence, so
    /// emitting one never shifts command keys.
    pub fn push_events(&mut self, stream: u64, count: u32, bytes: &[u8]) -> Result<()> {
        let (system, range) = self
            .current
            .ok_or_else(|| anyhow::anyhow!("event emitted outside a system call"))?;
        let key = CommandKey {
            system,
            range,
            seq: self.event_seq,
        };
        self.events.push(key, stream, count, bytes);
        self.event_seq += count;
        Ok(())
    }

    pub fn take_events(&mut self) -> EventLog {
        std::mem::take(&mut self.events)
    }

    /// Record a channel send under the current range's key (its own
    /// sequence, like events').
    pub fn push_send(&mut self, channel: u64, bytes: Vec<u8>) -> Result<()> {
        let (system, range) = self
            .current
            .ok_or_else(|| anyhow::anyhow!("channel send outside a system call"))?;
        self.sends.push((
            CommandKey {
                system,
                range,
                seq: self.send_seq,
            },
            channel,
            bytes,
        ));
        self.send_seq += 1;
        Ok(())
    }

    pub fn take_sends(&mut self) -> Vec<Sent> {
        std::mem::take(&mut self.sends)
    }

    pub fn push(&mut self, command: Command) -> Result<()> {
        let (system, range) = self
            .current
            .ok_or_else(|| anyhow::anyhow!("command emitted outside a system call"))?;
        self.entries.push((
            CommandKey {
                system,
                range,
                seq: self.seq,
            },
            command,
        ));
        self.seq += 1;
        Ok(())
    }

    /// Schedule position of the system being recorded.
    pub fn current_system(&self) -> Option<u32> {
        self.current.map(|(system, _)| system)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn take(&mut self) -> Vec<(CommandKey, Command)> {
        self.current = None;
        std::mem::take(&mut self.entries)
    }
}

/// Concatenate per-worker buffers and sort by key. Keys are unique by
/// construction; a duplicate means two workers claimed the same range.
pub fn merge(buffers: impl IntoIterator<Item = Vec<(CommandKey, Command)>>) -> Result<Vec<(CommandKey, Command)>> {
    let mut all: Vec<(CommandKey, Command)> = buffers.into_iter().flatten().collect();
    all.sort_unstable_by_key(|(key, _)| *key);
    ensure!(
        all.windows(2).all(|w| w[0].0 != w[1].0),
        "duplicate command key: a work range ran twice"
    );
    Ok(all)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApplyStats {
    pub spawned: u64,
    pub despawned: u64,
    pub added: u64,
    pub overwritten: u64,
    pub removed: u64,
    pub parented: u64,
    /// Commands on entities that were already gone, or removes of absent
    /// components: deterministic no-ops.
    pub ignored: u64,
}

/// Applies merged commands to a world.
#[derive(Default)]
pub struct Applier;

impl Applier {
    /// Apply in order. Every structural change happens here, on one thread,
    /// while no column pointer from the world is in use (`&mut World`).
    pub fn apply(&mut self, world: &mut World, commands: &[(CommandKey, Command)]) -> Result<ApplyStats> {
        let mut stats = ApplyStats::default();
        for (_, command) in commands {
            match command {
                Command::Spawn(components) => {
                    let parts: Vec<(ComponentId, &[u8])> =
                        components.iter().map(|(c, bytes)| (*c, bytes.as_slice())).collect();
                    world.spawn(&parts)?;
                    stats.spawned += 1;
                }
                Command::Despawn(entity) => {
                    if world.delete_entity(*entity) {
                        stats.despawned += 1;
                    } else {
                        stats.ignored += 1;
                    }
                }
                Command::Add(entity, component, bytes) => {
                    if !world.entity_alive(*entity) {
                        stats.ignored += 1;
                        continue;
                    }
                    if world.has_component(*entity, *component) {
                        stats.overwritten += 1;
                    } else {
                        stats.added += 1;
                    }
                    world.set_component(*entity, *component, bytes)?;
                }
                Command::Remove(entity, component) => {
                    if world.has_component(*entity, *component) {
                        world.remove_component(*entity, *component)?;
                        stats.removed += 1;
                    } else {
                        stats.ignored += 1;
                    }
                }
                Command::SpawnChild(parent, components) => {
                    let parts: Vec<(ComponentId, &[u8])> =
                        components.iter().map(|(c, bytes)| (*c, bytes.as_slice())).collect();
                    if world.spawn_child(*parent, &parts)?.is_some() {
                        stats.spawned += 1;
                        stats.parented += 1;
                    } else {
                        stats.ignored += 1;
                    }
                }
                Command::SetSingle(component, bytes) => {
                    match world.single(*component) {
                        Some(_) => stats.overwritten += 1,
                        None => stats.added += 1,
                    }
                    world.set_single(*component, bytes)?;
                }
                Command::SetParent(child, parent) => {
                    if world.set_parent(*child, *parent) {
                        stats.parented += 1;
                    } else {
                        stats.ignored += 1;
                    }
                }
            }
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_orders_by_key_regardless_of_buffer_order() {
        let mut a = CommandBuffer::default();
        let mut b = CommandBuffer::default();
        a.begin(0, 3);
        a.push(Command::Despawn(EntityId(30))).unwrap();
        a.push(Command::Despawn(EntityId(31))).unwrap();
        b.begin(0, 1);
        b.push(Command::Despawn(EntityId(10))).unwrap();
        a.begin(1, 0);
        a.push(Command::Despawn(EntityId(100))).unwrap();
        let order = |buffers: Vec<Vec<(CommandKey, Command)>>| -> Vec<Command> {
            merge(buffers).unwrap().into_iter().map(|(_, c)| c).collect()
        };
        let (ta, tb) = (a.take(), b.take());
        let expected: Vec<Command> = [10, 30, 31, 100]
            .iter()
            .map(|&e| Command::Despawn(EntityId(e)))
            .collect();
        assert_eq!(order(vec![ta.clone(), tb.clone()]), expected);
        assert_eq!(order(vec![tb, ta]), expected);
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        let mut a = CommandBuffer::default();
        let mut b = CommandBuffer::default();
        a.begin(0, 0);
        b.begin(0, 0);
        a.push(Command::Despawn(EntityId(1))).unwrap();
        b.push(Command::Despawn(EntityId(2))).unwrap();
        assert!(merge(vec![a.take(), b.take()]).is_err());
    }

    /// Commands naming entities that do not exist (made up, despawned, or
    /// an old generation of a recycled slot) must be no-ops, never create
    /// an entity.
    #[test]
    fn commands_on_missing_entities_are_ignored() {
        use ae_store::backend::PagePool;
        let mut world = World::new(Box::new(PagePool::reserved(1 << 20)));
        let c = world.register_component("C", 1, 4, 4).unwrap();
        let terms = [ae_store::Term {
            component: c,
            access: ae_store::Access::Read,
        }];
        let query = world.create_query(&terms).unwrap();
        let entities = |world: &World| {
            let mut ids = Vec::new();
            world
                .for_each_chunk(query, &terms, |chunk| {
                    ids.extend_from_slice(unsafe { std::slice::from_raw_parts(chunk.entities, chunk.count) });
                    Ok(())
                })
                .unwrap();
            ids
        };
        let mut applier = Applier;
        let key = |seq| CommandKey {
            system: 0,
            range: 0,
            seq,
        };
        let spawned = applier
            .apply(&mut world, &[(key(0), Command::Spawn(vec![(c, vec![1, 0, 0, 0])]))])
            .unwrap();
        assert_eq!(spawned.spawned, 1);
        let live = EntityId(entities(&world)[0]);
        // Despawn it, then spawn again so the slot is recycled under a new generation.
        applier.apply(&mut world, &[(key(0), Command::Despawn(live))]).unwrap();
        applier
            .apply(&mut world, &[(key(0), Command::Spawn(vec![(c, vec![2, 0, 0, 0])]))])
            .unwrap();
        assert_eq!(entities(&world).len(), 1);

        let missing = [
            EntityId(live.0),
            EntityId(123_456_789),
            EntityId(0xFFFF_FFFF),
            EntityId(live.0 | 1 << 40),
        ];
        for entity in missing {
            let commands = [
                (key(0), Command::Add(entity, c, vec![9, 0, 0, 0])),
                (key(1), Command::Remove(entity, c)),
                (key(2), Command::Despawn(entity)),
            ];
            let stats = applier.apply(&mut world, &commands).unwrap();
            assert_eq!(
                stats,
                ApplyStats {
                    ignored: 3,
                    ..ApplyStats::default()
                },
                "entity {:#x}",
                entity.0
            );
            assert!(
                !world.entity_alive(entity),
                "entity {:#x} came into existence",
                entity.0
            );
        }
        assert_eq!(
            entities(&world).len(),
            1,
            "no entity may be created or deleted by commands on missing ids"
        );
    }

    #[test]
    fn push_outside_a_call_is_an_error() {
        assert!(CommandBuffer::default().push(Command::Despawn(EntityId(1))).is_err());
    }
}
