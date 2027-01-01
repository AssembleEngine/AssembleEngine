//! The catalogue service: `catalog_spawn` (every tick) spawns one entity
//! per `SpawnRequest` event (`ae_sdk::catalog`), in event order: the def's
//! components (`ae_catalog`), with a `Position` at the request's position
//! (and a zero `Body` when the def has none),
//! a `Team` of the request's allyteam, a `Def` naming the def and, for a
//! def with a `NavAgent`, a `NavMode` (the nav service writes it).
//! A request for a def the catalogue does not have is skipped (the same on
//! every peer: the catalogue is part of the content hash) and counted in
//! the service's digest part.

use ae_abi::engine::{BODY, DEF, NAV_AGENT, NAV_MODE, POSITION, SPAWN_REQUEST, TEAM};
use ae_catalog::Catalog;
use ae_sdk::Component;
use ae_sdk::catalog::{Def, SpawnRequest};
use ae_sdk::nav::{Body, NavMode, Position, Team};
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, bytes_of, expect_component};
use ae_sim::schema::Schema;
use anyhow::{Result, bail, ensure};
use std::collections::BTreeSet;
use std::sync::Arc;

#[derive(Clone)]
pub struct CatalogPlugin {
    pub catalog: Arc<Catalog>,
}

impl CatalogPlugin {
    pub fn new(catalog: Arc<Catalog>) -> Self {
        Self { catalog }
    }

    /// Every component any def has, plus `Position`, `Body`, `Team` and `Def`, and
    /// `NavMode` when a def has a `NavAgent`.
    fn creates(&self) -> Vec<u64> {
        let mut ids: BTreeSet<u64> = self
            .catalog
            .defs
            .values()
            .flat_map(|d| d.components.iter().map(|c| c.component))
            .collect();
        if ids.contains(&NAV_AGENT) {
            ids.insert(NAV_MODE);
        }
        ids.extend([POSITION, BODY, TEAM, DEF]);
        ids.into_iter().collect()
    }
}

impl HostPlugin for CatalogPlugin {
    fn queries(&self) -> Vec<u64> {
        vec![
            ae_abi::name_id(ae_abi::query::CONTENT_READ),
            ae_abi::name_id(ae_abi::query::CONTENT_HAS),
        ]
    }

    /// `content:read`: a data file's bytes from an offset
    /// (`ae_abi::query::CONTENT_READ`); `content:has`: whether there is one.
    fn query(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        if op == ae_abi::name_id(ae_abi::query::CONTENT_HAS) {
            let has = self.catalog.data.contains_key(std::str::from_utf8(input)?);
            ensure!(out.len() >= 4, "content:has: {} output bytes", out.len());
            out[..4].copy_from_slice(&(has as u32).to_le_bytes());
            return Ok(4);
        }
        ensure!(op == ae_abi::name_id(ae_abi::query::CONTENT_READ), "query {op:#x}");
        ensure!(input.len() >= 8, "content:read: {} input bytes", input.len());
        let offset = u64::from_le_bytes(input[..8].try_into().unwrap()) as usize;
        let path = std::str::from_utf8(&input[8..])?;
        let Some(bytes) = self.catalog.data.get(path) else {
            bail!("content:read: the content has no `{path}`");
        };
        let rest = bytes.get(offset..).unwrap_or_default();
        let n = rest.len().min(out.len());
        out[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }

    fn systems(&self) -> Vec<HostDecl> {
        let mut spawn = HostDecl::new("catalog_spawn");
        spawn.reads_events = vec![SPAWN_REQUEST];
        spawn.creates = self.creates();
        vec![spawn]
    }

    fn check(&self, _name: &str, schema: &Schema) -> Result<()> {
        expect_component(schema, <SpawnRequest as ae_sdk::Event>::SCHEMA)?;
        expect_component(schema, Def::SCHEMA)?;
        expect_component(schema, Team::SCHEMA)?;
        expect_component(schema, Position::SCHEMA)?;
        expect_component(schema, Body::SCHEMA)?;
        if self
            .catalog
            .defs
            .values()
            .any(|d| d.components.iter().any(|c| c.component == NAV_AGENT))
        {
            expect_component(schema, NavMode::SCHEMA)?;
        }
        for def in self.catalog.defs.values() {
            for c in &def.components {
                let decl = schema.component(c.component);
                ensure!(
                    decl.is_some_and(|d| d.size as usize == c.bytes.len()),
                    "def `{}`: component `{}` does not match the module's schema (resolve the catalogue against this module)",
                    def.name,
                    c.name
                );
            }
        }
        Ok(())
    }

    fn instantiate(&self, _init: &HostInit, _schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        names
            .iter()
            .map(|&name| -> Result<Box<dyn HostSystem>> {
                match name {
                    "catalog_spawn" => Ok(Box::new(Spawner {
                        catalog: self.catalog.clone(),
                        spawned: 0,
                        unknown: 0,
                    })),
                    other => bail!("no host system `{other}` in the catalogue plugin"),
                }
            })
            .collect()
    }
}

struct Spawner {
    catalog: Arc<Catalog>,
    spawned: u64,
    unknown: u64,
}

impl HostSystem for Spawner {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(postcard::to_allocvec(&(self.spawned, self.unknown))?)
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        (self.spawned, self.unknown) = postcard::from_bytes(bytes)?;
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let requests: Vec<SpawnRequest> = ctx.events(SPAWN_REQUEST)?;
        for r in requests {
            let Some(def) = self.catalog.defs.get(&r.def) else {
                self.unknown += 1;
                continue;
            };
            let team = Team { ally: r.ally };
            let tag = Def { id: def.id };
            let mut parts: Vec<(u64, Vec<u8>)> =
                def.components.iter().map(|c| (c.component, c.bytes.clone())).collect();
            let nav = parts.iter().any(|(id, _)| *id == NAV_AGENT);
            parts.retain(|(id, _)| ![POSITION, TEAM, DEF, NAV_MODE].contains(id));
            parts.push((POSITION, bytes_of(&Position { x: r.x, y: r.y }).to_vec()));
            parts.push((TEAM, bytes_of(&team).to_vec()));
            parts.push((DEF, bytes_of(&tag).to_vec()));
            if !parts.iter().any(|(id, _)| *id == BODY) {
                parts.push((BODY, bytes_of(&Body::default()).to_vec()));
            }
            if nav {
                parts.push((NAV_MODE, bytes_of(&NavMode::default()).to_vec()));
            }
            let refs: Vec<(u64, &[u8])> = parts.iter().map(|(id, b)| (*id, b.as_slice())).collect();
            ctx.spawn(&refs)?;
            self.spawned += 1;
        }
        Ok(())
    }

    fn digest(&self) -> Option<u128> {
        Some((self.spawned as u128) << 64 | self.unknown as u128)
    }
}
