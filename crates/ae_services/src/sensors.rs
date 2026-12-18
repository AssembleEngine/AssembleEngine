//! Sensor coverage as a stream host system: `sensors` stamps every
//! allyteam's line of sight, radar and sonar (`ae_sensors::Coverage`) from
//! each entity's `Position`, `Team` and `Sensor` (and `Sonar`, when the
//! module declares it, through `ae_sdk::water`), once a tick when the
//! frame is first streamed. The module's stream systems ask it point by
//! point (`ae_sdk::nav::cover`, op `sensors:cover`); no system of the
//! tick can (the coverage is the observers', not the sim's, and the tick
//! runs whether anyone streams or not).
//!
//! Trusted engine code reads the latest coverage through
//! [`SensorsPlugin::latest`] (the client's fog of war on the terrain).

use ae_abi::engine::POSITION;
use ae_abi::query::{COVER_LOS, COVER_RADAR, COVER_SONAR, SENSORS_COVER};
use ae_nav::par::Par;
use ae_sdk::Component;
use ae_sdk::nav::{Position, Sensor, Team};
use ae_sensors::{Coverage, SensorGrid, Sensors};
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, StreamAnswers, expect_component};
use ae_sim::schema::Schema;
use ae_store::Access;
use anyhow::{Result, bail, ensure};
use std::sync::{Arc, Mutex};

/// Sensor cell side, world units.
pub const SENSOR_CELL: f32 = 32.0;

/// The latest coverage, for trusted engine code.
pub type CoverageFeed = Arc<Mutex<Option<Arc<Coverage>>>>;

/// Most allyteams stamped (rows of a higher `Team.ally` see nothing).
pub const MAX_ALLIES: u32 = 64;

#[derive(Clone)]
pub struct SensorsPlugin {
    /// Square map side, world units.
    pub extent: f32,
    latest: CoverageFeed,
}

impl SensorsPlugin {
    /// A square map of `extent` world units, in [`SENSOR_CELL`] cells. Every
    /// allyteam up to the highest `Team.ally` stamped is covered.
    pub fn new(extent: f32) -> Self {
        Self {
            extent,
            latest: Arc::default(),
        }
    }

    /// The coverage the last stream stamped (`None` before the first).
    pub fn latest(&self) -> CoverageFeed {
        self.latest.clone()
    }
}

fn sonar_id(schema: &Schema) -> Option<u64> {
    schema.components.iter().find(|c| c.name == "Sonar").map(|c| c.id)
}

impl HostPlugin for SensorsPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        let mut d = HostDecl::new("sensors");
        d.query = vec![
            (POSITION, Access::Read),
            (Team::ID, Access::Read),
            (Sensor::ID, Access::Read),
        ];
        d.stream = true;
        vec![d]
    }

    fn check(&self, _: &str, schema: &Schema) -> Result<()> {
        expect_component(schema, Position::SCHEMA)?;
        expect_component(schema, Team::SCHEMA)?;
        expect_component(schema, Sensor::SCHEMA).map(drop)
    }

    fn instantiate(&self, init: &HostInit, schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        ensure!(
            sonar_id(schema).is_none(),
            "`Sonar` coverage is not stamped by `host(sensors)` yet"
        );
        names
            .iter()
            .map(|&n| -> Result<Box<dyn HostSystem>> {
                if n != "sensors" {
                    bail!("no host system `{n}` in the sensors plugin");
                }
                Ok(Box::new(Stamp {
                    par: Par::shared(init.workers),
                    grid: SensorGrid::new(self.extent, self.extent, SENSOR_CELL),
                    latest: self.latest.clone(),
                    columns: Columns::default(),
                }))
            })
            .collect()
    }
}

#[derive(Default)]
struct Columns {
    x: Vec<f32>,
    y: Vec<f32>,
    ally: Vec<u32>,
    los: Vec<f32>,
    radar: Vec<f32>,
}

struct Stamp {
    /// The sim's pool (`Par::shared`).
    par: Par,
    grid: SensorGrid,
    latest: CoverageFeed,
    columns: Columns,
}

impl HostSystem for Stamp {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let c = &mut self.columns;
        for v in [&mut c.x, &mut c.y, &mut c.los, &mut c.radar] {
            v.clear();
        }
        c.ally.clear();
        for chunk in ctx.chunks() {
            let (p, t, s) = unsafe {
                (
                    chunk.column::<Position>(0),
                    chunk.column::<Team>(1),
                    chunk.column::<Sensor>(2),
                )
            };
            for k in 0..chunk.len() {
                c.x.push(p[k].x);
                c.y.push(p[k].y);
                c.ally.push(t[k].ally);
                c.los.push(s[k].los);
                c.radar.push(s[k].radar);
            }
        }
        let allies = c
            .ally
            .iter()
            .copied()
            .filter(|&a| a < MAX_ALLIES)
            .max()
            .map_or(0, |a| a as usize + 1);
        // Reuse the last coverage's bits when no reader still holds it.
        let last = self.latest.lock().unwrap_or_else(|p| p.into_inner()).take();
        let mut coverage = match last.map(Arc::try_unwrap) {
            Some(Ok(c)) if c.grid == self.grid && c.allies() == allies => c,
            _ => Coverage::new(self.grid, allies),
        };
        let units = Sensors {
            x: &c.x,
            y: &c.y,
            ally: &c.ally,
            los: &c.los,
            radar: &c.radar,
            sonar: None,
        };
        self.par.install(|| coverage.stamp(&units, true));
        let coverage = Arc::new(coverage);
        *self.latest.lock().unwrap_or_else(|p| p.into_inner()) = Some(coverage.clone());
        ctx.answer_streams(Arc::new(Answers(coverage)))
    }
}

struct Answers(Arc<Coverage>);

impl StreamAnswers for Answers {
    fn ops(&self) -> Vec<u64> {
        vec![ae_abi::name_id(SENSORS_COVER)]
    }

    fn answer(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        ensure!(op == ae_abi::name_id(SENSORS_COVER), "op {op:#x}");
        ensure!(
            input.len() >= 4 && (input.len() - 4).is_multiple_of(8),
            "cover input of {} bytes",
            input.len()
        );
        let n = (input.len() - 4) / 8;
        ensure!(out.len() >= n, "cover output of {} bytes for {n} points", out.len());
        let cov = &*self.0;
        let ally = u32::from_le_bytes(input[..4].try_into().unwrap()) as usize;
        let word = |at: usize| f32::from_le_bytes(input[at..at + 4].try_into().unwrap());
        for (k, o) in out.iter_mut().take(n).enumerate() {
            let (x, y) = (word(4 + 8 * k), word(8 + 8 * k));
            *o = 0;
            if ally >= cov.allies() {
                continue;
            }
            let (cx, cy) = cov.grid.cell(x, y);
            for (bits, flag) in [
                (&cov.los, COVER_LOS),
                (&cov.radar, COVER_RADAR),
                (&cov.sonar, COVER_SONAR),
            ] {
                if bits[ally].get(cx, cy) {
                    *o |= flag;
                }
            }
        }
        Ok(n)
    }
}
