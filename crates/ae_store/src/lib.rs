//! Engine storage and query layer.
//!
//! The rest of the engine talks to this crate in engine terms (`EntityId`,
//! `ComponentId`, chunks of column pointers). `ae_ecs` types stay inside
//! [`backend`], except the page pool ([`pages`]) a world's columns come from.

pub mod backend;
pub mod channel;
pub mod render;

/// Where a world's component columns live: pages from a [`pages::PagePool`]
/// (the sim's is over the guest's shared linear memory, which it grows as the
/// pool's top passes its end). The pool hands pages to every world of a
/// runtime and to the runtime's own ranges; freed pages go back to it, so
/// column addresses depend on what else took pages first. No result may
/// depend on an address.
pub mod pages {
    pub use ae_ecs::{Grow, PagePool, PageSource, PoolStats};
}

/// Engine entity id. Opaque to guests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct EntityId(pub u64);

/// Engine component id. Opaque to guests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ComponentId(pub u64);

/// How a query term accesses its component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    /// The rows must not have the component. A NOT term: it has no column,
    /// and it is neither a read nor a write (table membership changes only
    /// at structural sync points).
    Without,
}

/// One AND term of a query: a component and how it is accessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term {
    pub component: ComponentId,
    pub access: Access,
}

/// Most terms a single query may declare.
pub const MAX_QUERY_TERMS: usize = 16;
