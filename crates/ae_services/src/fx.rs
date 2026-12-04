//! Effects at joints (M14, feature `fx`): the host system `fx` drains the
//! [`EFFECT`](ae_abi::engine::EFFECT) stream, in key order, and keeps the
//! last [`FX_KEEP_TICKS`] ticks' effects; the stream host system `fx_view`
//! answers the module's stream systems from them (op `fx:recent`,
//! `ae_sdk::fx::recent`), which decide what reaches each player's render
//! world (`ae_sdk::fx::show`). The engine applies no visibility rule. Both
//! are one-way sinks, like the ground feed: nothing reaches the sim
//! through them.
//!
//! `fx`'s reader cursor is part of the world digest, and it advances the
//! same way whether anything streams or not, so a game that schedules
//! `host(fx)` digests alike in the client and in `ae-headless`. Schedule
//! it last in the tick, and `host(fx_view)` before the stream systems.
//!
//! Trusted engine code and tests may also tap each tick's effects through
//! an [`FxFeed`].

use ae_abi::query::{EFFECT_BYTES, FX_KEEP_TICKS, FX_RECENT};
use ae_sdk::fx::Effect;
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, StreamAnswers, expect_component};
use ae_sim::schema::Schema;
use anyhow::{Result, bail, ensure};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

const _: () = assert!(size_of::<Effect>() == EFFECT_BYTES);

/// The effects each tick emitted, for trusted engine code and tests.
#[derive(Debug, Default)]
pub struct FxFeed {
    pending: Mutex<Vec<Effect>>,
}

impl FxFeed {
    /// Append a tick's effects (in the order the sim emitted them).
    pub fn publish(&self, effects: impl IntoIterator<Item = Effect>) {
        self.pending.lock().unwrap_or_else(|p| p.into_inner()).extend(effects);
    }

    /// Every effect published since the last call, oldest first.
    pub fn take(&self) -> Vec<Effect> {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

/// Provides the host systems `fx` (the tick's sink) and `fx_view` (the
/// stream host system that answers `fx:recent`). `feed`, if any, gets a
/// copy of each tick's effects.
#[derive(Debug, Default)]
pub struct FxPlugin {
    feed: Option<Arc<FxFeed>>,
}

impl FxPlugin {
    pub fn new(feed: Option<Arc<FxFeed>>) -> Self {
        Self { feed }
    }
}

/// The last ticks' effects, oldest first: `fx` appends and prunes in the
/// tick, `fx_view`'s answers read between ticks.
#[derive(Debug, Default)]
struct Recent {
    effects: VecDeque<Effect>,
}

impl HostPlugin for FxPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        let mut fx = HostDecl::new("fx");
        fx.reads_events = vec![ae_abi::engine::EFFECT];
        let mut view = HostDecl::new("fx_view");
        view.stream = true;
        vec![fx, view]
    }

    fn check(&self, name: &str, schema: &Schema) -> Result<()> {
        ensure!(name == "fx" || name == "fx_view", "no host system `{name}`");
        expect_component(schema, <Effect as ae_sdk::Event>::SCHEMA)?;
        Ok(())
    }

    fn instantiate(&self, _init: &HostInit, _schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        let recent: Arc<Mutex<Recent>> = Arc::default();
        names
            .iter()
            .map(|&name| -> Result<Box<dyn HostSystem>> {
                Ok(match name {
                    "fx" => Box::new(FxSystem {
                        feed: self.feed.clone(),
                        recent: recent.clone(),
                    }),
                    "fx_view" => Box::new(FxView(recent.clone())),
                    _ => bail!("no host system `{name}` in the fx plugin"),
                })
            })
            .collect()
    }
}

struct FxSystem {
    feed: Option<Arc<FxFeed>>,
    recent: Arc<Mutex<Recent>>,
}

impl HostSystem for FxSystem {
    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        // Seen either way: the cursor must not depend on a reader.
        let effects = ctx.events::<Effect>(ae_abi::engine::EFFECT)?;
        let mut recent = self.recent.lock().unwrap_or_else(|p| p.into_inner());
        let first = ctx.tick.saturating_sub(FX_KEEP_TICKS - 1);
        while recent.effects.front().is_some_and(|e| e.tick < first) {
            recent.effects.pop_front();
        }
        recent.effects.extend(effects.iter().copied());
        drop(recent);
        if let Some(feed) = &self.feed {
            feed.publish(effects);
        }
        Ok(())
    }
}

/// `fx_view`: hands its answers the kept effects, as the tick left them.
struct FxView(Arc<Mutex<Recent>>);

impl HostSystem for FxView {
    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        ctx.answer_streams(Arc::new(Answers {
            recent: self.0.clone(),
            tick: ctx.tick,
        }))
    }
}

struct Answers {
    recent: Arc<Mutex<Recent>>,
    /// The tick these answers are for: a later tick's effects are left out.
    tick: u64,
}

impl StreamAnswers for Answers {
    fn ops(&self) -> Vec<u64> {
        vec![ae_abi::name_id(FX_RECENT)]
    }

    fn answer(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        ensure!(op == ae_abi::name_id(FX_RECENT), "op {op:#x}");
        ensure!(input.len() == 16, "{FX_RECENT}: {} bytes in", input.len());
        let since = u64::from_le_bytes(input[..8].try_into().unwrap());
        let skip = u32::from_le_bytes(input[8..12].try_into().unwrap()) as usize;
        let recent = self.recent.lock().unwrap_or_else(|p| p.into_inner());
        let effects = &recent.effects;
        let first = effects.partition_point(|e| e.tick < since);
        let end = effects.partition_point(|e| e.tick <= self.tick);
        let mut n = 0;
        for e in effects.range((first + skip).min(end)..end) {
            if n + EFFECT_BYTES > out.len() {
                break;
            }
            // SAFETY: `Effect` is a plain `repr(C)` record of EFFECT_BYTES.
            let bytes = unsafe { std::slice::from_raw_parts((e as *const Effect).cast::<u8>(), EFFECT_BYTES) };
            out[n..n + EFFECT_BYTES].copy_from_slice(bytes);
            n += EFFECT_BYTES;
        }
        Ok(n)
    }
}
