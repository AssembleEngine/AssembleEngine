//! The engine's ECS: one `ae_ecs` world with one store per engine world.
//!
//! Component columns take pages from a [`PageSource`] the caller provides
//! (the sim's pool is in the guest's linear memory); entity columns, the
//! entity index, archetypes and queries stay on the host heap, so a guest can
//! write only component data.
//!
//! A pool out of pages is an error, not a panic: [`World::spawn`],
//! [`World::set_component`] and [`World::remove_component`] return it and
//! leave the world as it was (no entity taken, no row moved). Columns that
//! grew before the failing one keep their pages.
//!
//! Safety model: structural changes ([`World::spawn`], [`World::set_component`]
//! when it adds, [`World::remove_component`], [`World::delete_entity`]) take
//! `&mut World`. Reads take `&World` and may run on several threads at once.
//! Column pointers handed out by [`World::for_each_chunk`] and
//! [`World::get_component`] stay valid until the next structural change; the
//! caller may write component bytes through them while no structural change
//! happens.

use crate::{Access, ComponentId, EntityId, MAX_QUERY_TERMS, Term};
use ae_ecs::{EntityColumns, QueryDesc, QueryId, ReadGuard};
pub use ae_ecs::{PagePool, PageSource};
use anyhow::{Context, Result, bail, ensure};
use std::alloc::Layout;
use std::collections::HashMap;
use std::ptr;

/// The largest component alignment the column allocator supports.
pub const MAX_ALIGN: u32 = 4096;

/// A cached query of a [`World`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query(QueryId);

/// One archetype span matched by a query.
pub struct ChunkView {
    pub entities: *const u64,
    pub count: usize,
    /// Data column pointer per declared term (null for a `Without` term).
    pub fields: [*mut u8; MAX_QUERY_TERMS],
}

/// One archetype span matched by a query, with every column of the
/// archetype ([`World::for_each_full_chunk`]).
pub struct FullChunk {
    /// The archetype's index: stable for the world's life.
    pub archetype: u32,
    pub entities: *const u64,
    pub count: usize,
    /// Every component of the archetype (shadows too) and its column, in
    /// the archetype's order.
    pub columns: Vec<(ComponentId, *const u8)>,
}

pub struct World {
    ecs: ae_ecs::World,
    /// Byte size of each registered component.
    sizes: HashMap<ComponentId, usize>,
}

/// A [`World`] held for reading ([`World::reading`]).
pub struct Reading<'w> {
    world: &'w World,
    store: ReadGuard<'w>,
}

impl Reading<'_> {
    /// [`World::component_size`].
    pub fn component_size(&self, component: ComponentId) -> Result<usize> {
        self.world.component_size(component)
    }

    /// [`World::get_component`].
    pub fn get_component(&self, entity: EntityId, component: ComponentId) -> Option<*const u8> {
        if entity.0 == 0 {
            return None;
        }
        self.store.get_ptr_by_id(ecs_entity(entity), ecs_id(component))
    }

    fn alive(&self, entity: EntityId) -> bool {
        entity.0 != 0 && self.store.is_alive(ecs_entity(entity))
    }

    /// [`World::parent`].
    pub fn parent(&self, entity: EntityId) -> Option<EntityId> {
        if !self.alive(entity) {
            return None;
        }
        self.store.parent(ecs_entity(entity)).map(|p| EntityId(p.id()))
    }

    /// The children of `entity` appended to `out`, in the order they were
    /// linked.
    pub fn children(&self, entity: EntityId, out: &mut Vec<EntityId>) {
        if self.alive(entity) {
            out.extend(self.store.children(ecs_entity(entity)).map(|c| EntityId(c.id())));
        }
    }

    /// Whether any entity has a parent or children.
    pub fn has_links(&self) -> bool {
        self.store.store().hierarchy_len() > 0
    }

    /// `(child, parent)` appended to `out` for each of `ids` that is alive
    /// and has a parent (a streamer's batch).
    pub fn parents_of(&self, ids: &[u64], out: &mut Vec<(u64, u64)>) {
        if self.has_links() {
            out.extend(ids.iter().filter_map(|&id| Some((id, self.parent(EntityId(id))?.0))));
        }
    }
}

fn ecs_id(c: ComponentId) -> ae_ecs::ComponentId {
    ae_ecs::ComponentId::from_raw(c.0)
}

fn ecs_entity(e: EntityId) -> ae_ecs::Entity {
    ae_ecs::Entity::from_raw(e.0)
}

/// Rows per page in every column of a sim world. A world that receives sim
/// columns by page (the render world) uses the same, so both sides' pages
/// start at the same rows.
pub const PAGE_ROWS: usize = ae_ecs::DEFAULT_PAGE_ROWS;

impl World {
    /// An empty world whose component columns take pages from `pages`, with
    /// [`PAGE_ROWS`] rows per page.
    pub fn new(pages: Box<dyn PageSource>) -> Self {
        Self {
            ecs: ae_ecs::World::with_page_source(PAGE_ROWS, 1, pages, EntityColumns::Heap),
            sizes: HashMap::new(),
        }
    }

    /// Register a component under its stable `id` with layout `{size, align}`.
    pub fn register_component(&mut self, name: &str, id: u64, size: u32, align: u32) -> Result<ComponentId> {
        ensure!(size > 0, "component {name} has no bytes");
        ensure!(
            align <= MAX_ALIGN,
            "component {name}: alignment {align} is above the supported {MAX_ALIGN}"
        );
        let layout = Layout::from_size_align(size as usize, align as usize)
            .with_context(|| format!("component {name}: bad layout {size} / {align}"))?;
        let component = ComponentId(id);
        ensure!(
            !self.sizes.contains_key(&component) && self.ecs.component_by_name(name).is_none(),
            "component {name} ({id:#x}) is registered twice"
        );
        let got = self
            .ecs
            .register_dynamic(ae_ecs::ComponentDesc::new(name, layout).id(ecs_id(component)));
        ensure!(got.raw() == id, "component {name} registered as {:#x}", got.raw());
        self.sizes.insert(component, size as usize);
        Ok(component)
    }

    /// Give `component` a shadow: a second column, `<name>.prev`, that holds
    /// its value at the last [`World::snapshot_shadows`] (see
    /// `ae_ecs::ComponentRegistry::register_shadow`). Spawning or adding the
    /// component starts the shadow at its value; removing it removes both.
    /// The shadow can be queried like any component; guests never name it
    /// (it is in no schema). Pair a component before any entity holds it.
    pub fn register_shadow(&mut self, component: ComponentId) -> Result<ComponentId> {
        let size = self.component_size(component)?;
        let info = self.ecs.component_info(ecs_id(component)).expect("registered");
        let (name, layout) = (format!("{}.prev", info.name), info.layout);
        ensure!(
            self.ecs
                .view(0)
                .store()
                .archetypes()
                .iter()
                .all(|a| a.position_of_id(ecs_id(component)).is_none()),
            "component {name}: a shadow is paired before any entity holds the component"
        );
        ensure!(
            self.ecs.component_by_name(&name).is_none(),
            "{name} is registered twice"
        );
        let shadow = self.ecs.register_dynamic(ae_ecs::ComponentDesc::new(&*name, layout));
        ensure!(
            !self.sizes.contains_key(&ComponentId(shadow.raw())),
            "{name}'s id {:#x} is a component's",
            shadow.raw()
        );
        self.ecs.register_shadow(ecs_id(component), shadow);
        self.sizes.insert(ComponentId(shadow.raw()), size);
        Ok(ComponentId(shadow.raw()))
    }

    /// The shadow of `component`, if it has one.
    pub fn shadow_of(&self, component: ComponentId) -> Option<ComponentId> {
        self.ecs
            .registry()
            .shadow_of(ecs_id(component))
            .map(|s| ComponentId(s.raw()))
    }

    /// Copy every component that has a shadow into its shadow (one copy per
    /// page): from here the shadows hold the values as they are now.
    pub fn snapshot_shadows(&mut self) {
        self.ecs.view(0).snapshot_shadows();
    }

    /// Byte size of a component's values.
    pub fn component_size(&self, component: ComponentId) -> Result<usize> {
        self.sizes
            .get(&component)
            .copied()
            .with_context(|| format!("component {:#x} is not registered", component.0))
    }

    fn check(&self, component: ComponentId, bytes: &[u8]) -> Result<()> {
        let size = self.component_size(component)?;
        ensure!(
            bytes.len() == size,
            "component {:#x}: {} bytes for a {size}-byte value",
            component.0,
            bytes.len()
        );
        Ok(())
    }

    /// Spawn an entity holding exactly `components` (a component listed twice
    /// takes its last value).
    pub fn spawn(&mut self, components: &[(ComponentId, &[u8])]) -> Result<EntityId> {
        let mut parts: Vec<(ae_ecs::ComponentId, &[u8])> = Vec::with_capacity(components.len());
        for &(component, bytes) in components {
            self.check(component, bytes)?;
            match parts.iter_mut().find(|(id, _)| id.raw() == component.0) {
                Some(part) => part.1 = bytes,
                None => parts.push((ecs_id(component), bytes)),
            }
        }
        let entity = self.ecs.view(0).try_spawn_bytes(&parts)?;
        Ok(EntityId(entity.id()))
    }

    /// Set the world's singleton of `component`, the first or over the one
    /// there (in place: its address stays).
    pub fn set_single(&mut self, component: ComponentId, bytes: &[u8]) -> Result<()> {
        self.check(component, bytes)?;
        self.ecs.view(0).try_set_singleton_bytes(ecs_id(component), bytes)?;
        Ok(())
    }

    /// The world's singleton of `component`, if it has one; written through
    /// only while nothing else reads it.
    pub fn single(&self, component: ComponentId) -> Option<*const u8> {
        self.ecs.read(0).singleton_ptr(ecs_id(component))
    }

    pub fn entity_alive(&self, entity: EntityId) -> bool {
        entity.0 != 0 && self.ecs.read(0).is_alive(ecs_entity(entity))
    }

    pub fn has_component(&self, entity: EntityId, component: ComponentId) -> bool {
        self.entity_alive(entity) && self.ecs.read(0).has_by_id(ecs_entity(entity), ecs_id(component))
    }

    /// Assign a component value (a structural add when absent).
    pub fn set_component(&mut self, entity: EntityId, component: ComponentId, bytes: &[u8]) -> Result<()> {
        ensure!(self.entity_alive(entity), "invalid entity {}", entity.0);
        self.check(component, bytes)?;
        self.ecs
            .view(0)
            .try_set_bytes(ecs_entity(entity), ecs_id(component), bytes)?;
        Ok(())
    }

    /// Remove a component (structural); nothing when absent or dead. Moving
    /// the row can need column memory, so a full block is an error.
    pub fn remove_component(&mut self, entity: EntityId, component: ComponentId) -> Result<()> {
        if self.has_component(entity, component) {
            self.ecs
                .view(0)
                .try_remove_by_id(ecs_entity(entity), ecs_id(component))?;
        }
        Ok(())
    }

    /// Delete an entity and every descendant it has in the hierarchy;
    /// `false` when it was not alive.
    pub fn delete_entity(&mut self, entity: EntityId) -> bool {
        entity.0 != 0 && self.ecs.view(0).despawn(ecs_entity(entity))
    }

    /// Spawn an entity holding `components` as the last child of `parent`
    /// ([`Self::spawn`], then [`Self::set_parent`]). `Ok(None)`, with
    /// nothing spawned, when `parent` is not alive.
    pub fn spawn_child(&mut self, parent: EntityId, components: &[(ComponentId, &[u8])]) -> Result<Option<EntityId>> {
        if !self.entity_alive(parent) {
            return Ok(None);
        }
        let child = self.spawn(components)?;
        self.ecs.view(0).set_parent(ecs_entity(child), ecs_entity(parent));
        Ok(Some(child))
    }

    /// Make `child` the last child of `parent`, or a root when `parent` is
    /// null. `false`, with nothing changed, when an entity is not alive or
    /// `child` is `parent` or one of its ancestors.
    pub fn set_parent(&mut self, child: EntityId, parent: EntityId) -> bool {
        if !self.entity_alive(child) {
            return false;
        }
        if parent.0 == 0 {
            self.ecs.view(0).remove_parent(ecs_entity(child));
            return true;
        }
        if !self.entity_alive(parent) {
            return false;
        }
        let mut at = Some(parent);
        while let Some(a) = at {
            if a == child {
                return false;
            }
            at = self.parent(a);
        }
        self.ecs.view(0).set_parent(ecs_entity(child), ecs_entity(parent));
        true
    }

    /// The parent of `entity`, if it is alive and has one.
    pub fn parent(&self, entity: EntityId) -> Option<EntityId> {
        self.reading().parent(entity)
    }

    /// One past the highest index of a live entity (1 when none is): an
    /// id whose index is this or more names no live entity (a stream's
    /// made-up rows, `ae_abi::query::STREAM_SPARE`).
    pub fn spare_index(&self) -> u32 {
        let view = self.ecs.read(0);
        let mut top = 0;
        for a in view.store().archetypes() {
            for row in 0..a.len() {
                top = top.max(a.entity(row).index());
            }
        }
        top + 1
    }

    /// `f(child, parent)` for every entity that has a parent, in table
    /// order (archetypes, then rows).
    pub fn each_parent_link(&self, mut f: impl FnMut(EntityId, EntityId)) {
        let view = self.ecs.read(0);
        let store = view.store();
        if store.hierarchy_len() == 0 {
            return;
        }
        for archetype in store.archetypes() {
            for row in 0..archetype.len() {
                let child = archetype.entity(row);
                if let Some(parent) = store.parent(child) {
                    f(EntityId(child.id()), EntityId(parent.id()));
                }
            }
        }
    }

    /// `component` of `entity` in place, or `None` when the entity is not
    /// alive or lacks it. Valid until the next structural change.
    pub fn get_component(&self, entity: EntityId, component: ComponentId) -> Option<*const u8> {
        self.reading().get_component(entity, component)
    }

    /// The world held for reading until the result is dropped, for many
    /// lookups: holding it counts one reader on memory that every reading
    /// thread shares, which costs far more than a lookup when several
    /// threads do it at once. The lookups themselves write nothing.
    pub fn reading(&self) -> Reading<'_> {
        Reading {
            world: self,
            store: self.ecs.read(0),
        }
    }

    /// A cached query from AND terms (`Without` terms exclude).
    pub fn create_query(&self, terms: &[Term]) -> Result<Query> {
        ensure!(!terms.is_empty() && terms.len() <= MAX_QUERY_TERMS, "bad term count");
        let mut all = Vec::new();
        let mut none = Vec::new();
        for t in terms {
            self.component_size(t.component)?;
            match t.access {
                Access::Read | Access::Write => all.push(ecs_id(t.component)),
                Access::Without => none.push(ecs_id(t.component)),
            }
        }
        ensure!(!all.is_empty(), "a query needs a term with a column");
        Ok(Query(self.ecs.create_query_desc(QueryDesc::all(&all).without(&none))))
    }

    pub fn delete_query(&self, query: Query) {
        self.ecs.delete_query(query.0);
    }

    /// As [`Self::for_each_chunk`] (the same chunks, in the same order), but
    /// with each chunk's archetype and all of its columns, not only the
    /// query's.
    pub fn for_each_full_chunk(&self, query: Query, mut f: impl FnMut(FullChunk) -> Result<()>) -> Result<()> {
        let view = self.ecs.read(0);
        for m in view.matches(query.0) {
            if m.rows == 0 {
                continue;
            }
            let ids = view.archetype(m.archetype).component_ids().to_vec();
            for segment in view.segments(m.archetype, &ids) {
                let mut columns = Vec::with_capacity(ids.len());
                for &id in &ids {
                    let column = segment
                        .column(id)
                        .with_context(|| format!("component {:#x} has no column", id.raw()))?;
                    columns.push((ComponentId(id.raw()), column.as_ptr().cast_const()));
                }
                f(FullChunk {
                    archetype: m.archetype.index(),
                    entities: segment.entities.as_ptr().cast::<u64>(),
                    count: segment.rows,
                    columns,
                })?;
            }
        }
        Ok(())
    }

    /// Every non-empty archetype `query` matches, in archetype creation order,
    /// one chunk per page ([`PAGE_ROWS`] rows, the last one fewer). `terms` must be the query's own terms in order.
    pub fn for_each_chunk(
        &self,
        query: Query,
        terms: &[Term],
        mut f: impl FnMut(ChunkView) -> Result<()>,
    ) -> Result<()> {
        ensure!(terms.len() <= MAX_QUERY_TERMS, "too many terms");
        let ids: Vec<ae_ecs::ComponentId> = terms
            .iter()
            .filter(|t| t.access != Access::Without)
            .map(|t| ecs_id(t.component))
            .collect();
        let view = self.ecs.read(0);
        for m in view.matches(query.0) {
            if m.rows == 0 {
                continue;
            }
            for segment in view.segments(m.archetype, &ids) {
                let mut chunk = ChunkView {
                    entities: segment.entities.as_ptr().cast::<u64>(),
                    count: segment.rows,
                    fields: [ptr::null_mut(); MAX_QUERY_TERMS],
                };
                for (index, term) in terms.iter().enumerate() {
                    if term.access == Access::Without {
                        continue;
                    }
                    let Some(column) = segment.column(ecs_id(term.component)) else {
                        bail!("query component {:#x} has no column", term.component.0);
                    };
                    chunk.fields[index] = column.as_ptr();
                }
                f(chunk)?;
            }
        }
        Ok(())
    }
}

pub use ae_ecs::StoreImage;
mod snapshot {
    use super::*;

    impl World {
        pub fn store_image(&self, pool: &PagePool) -> Result<StoreImage> {
            self.ecs.store_image(pool)
        }
        pub fn validate_store_image(
            &self,
            pool: &PagePool,
            image: &StoreImage,
            external: &[(usize, usize)],
            accessible: usize,
        ) -> Result<Vec<(usize, usize)>> {
            self.ecs.validate_store_image(pool, image, external, accessible)
        }

        /// # Safety
        /// Same requirements as [`ae_ecs::World::restore_store_image`].
        pub unsafe fn restore_store_image(&mut self, pool: &PagePool, image: &StoreImage) {
            unsafe { self.ecs.restore_store_image(pool, image) };
        }
    }
}
