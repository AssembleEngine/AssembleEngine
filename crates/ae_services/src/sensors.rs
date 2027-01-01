//! What each side sees, as a host system of the tick: `sensors` stamps every
//! allyteam's line of sight and radar (`ae_sensors::Coverage`) from each
//! entity's `Position`, `Team` and `Sensor`, and writes them into the
//! module's `Visibility` singleton (`ae_sdk::vision`): the cells seen now,
//! and those ever seen. It runs after every system listed before it, so the
//! bitmaps are of the world as the tick leaves it.
//!
//! The value is the sim's state, in the digest like any other: the module's
//! systems read it, and so do its stream systems and trusted engine code
//! (the client's fog of war, through [`Visibility`]).

use ae_abi::engine::{POSITION, VISIBILITY};
use ae_nav::par::Par;
use ae_sdk::Component;
use ae_sdk::nav::{Position, Sensor, Team};
use ae_sdk::vision::{Grid, MAX_CELLS, PLANE_WORDS, PLANES, Side};
use ae_sensors::{Bits, Coverage, SensorGrid, Sensors};
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, bytes_of, expect_component};
use ae_sim::runtime::{Runtime, World};
use ae_sim::schema::Schema;
use ae_store::Access;
use anyhow::{Context, Result, bail, ensure};

/// Sensor cell side, world units.
pub const SENSOR_CELL: f32 = 32.0;

/// The module's singleton, by name.
const NAME: &str = "Visibility";

#[derive(Clone, Copy, Debug)]
pub struct SensorsPlugin {
    /// The map's sides, world units.
    pub extent: [f32; 2],
}

impl SensorsPlugin {
    /// A map with sides of `extent` world units, in [`SENSOR_CELL`] cells.
    pub fn new(extent: [f32; 2]) -> Self {
        Self { extent }
    }
}

fn sonar_id(schema: &Schema) -> Option<u64> {
    schema.components.iter().find(|c| c.name == "Sonar").map(|c| c.id)
}

/// The sides the module's `Visibility` has room for, if it is laid out as
/// `ae_sdk::vision` says.
fn sides(schema: &Schema) -> Result<usize> {
    let c = schema
        .component(VISIBILITY)
        .context("the module declares no singleton `Visibility` (`ae_sdk::vision`)")?;
    let field = |name: &str| c.fields.iter().find(|f| f.name == name).map(|f| (f.offset, f.size));
    let (grid, side) = (size_of::<Grid>() as u32, size_of::<Side>() as u32);
    let sides = match (field("grid"), field("sides")) {
        (Some((0, g)), Some((at, n))) if g == grid && at == grid && n % side == 0 => n / side,
        _ => 0,
    };
    ensure!(
        c.singleton && sides > 0 && c.size == grid + sides * side,
        "the module's `Visibility` is not a singleton of a `grid` and its `sides` (`ae_sdk::vision`)"
    );
    Ok(sides as usize)
}

impl HostPlugin for SensorsPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        let mut d = HostDecl::new("sensors");
        d.query = vec![
            (POSITION, Access::Read),
            (Team::ID, Access::Read),
            (Sensor::ID, Access::Read),
        ];
        d.singles = vec![VISIBILITY];
        d.after_listed = true;
        vec![d]
    }

    fn check(&self, _: &str, schema: &Schema) -> Result<()> {
        expect_component(schema, Position::SCHEMA)?;
        expect_component(schema, Team::SCHEMA)?;
        expect_component(schema, Sensor::SCHEMA)?;
        sides(schema).map(drop)
    }

    fn instantiate(&self, init: &HostInit, schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        ensure!(
            sonar_id(schema).is_none(),
            "`Sonar` coverage is not stamped by `host(sensors)` yet"
        );
        let grid = SensorGrid::new(self.extent[0], self.extent[1], SENSOR_CELL);
        ensure!(
            grid.width.max(grid.height) as usize <= MAX_CELLS,
            "a map of {} x {} sensor cells; `{NAME}` holds {MAX_CELLS} a side",
            grid.width,
            grid.height
        );
        let sides = sides(schema)?;
        names
            .iter()
            .map(|&n| -> Result<Box<dyn HostSystem>> {
                if n != "sensors" {
                    bail!("no host system `{n}` in the sensors plugin");
                }
                Ok(Box::new(Stamp {
                    par: Par::shared(init.workers),
                    now: Coverage::new(grid, sides),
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

/// Nothing here outlives a run but its allocations: the state is the
/// module's singleton.
struct Stamp {
    /// The sim's pool (`Par::shared`).
    par: Par,
    now: Coverage,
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
        let units = Sensors {
            x: &c.x,
            y: &c.y,
            ally: &c.ally,
            los: &c.los,
            radar: &c.radar,
            sonar: None,
        };
        self.par.install(|| self.now.stamp(&units, true));
        if let Some(value) = ctx.single_mut(VISIBILITY)? {
            write(value, &self.now);
            return Ok(());
        }
        // The world's first.
        let mut value = vec![0; size_of::<Grid>() + self.now.allies() * size_of::<Side>()];
        let grid = self.now.grid;
        value[..size_of::<Grid>()].copy_from_slice(bytes_of(&Grid {
            width: grid.width,
            height: grid.height,
            stride: grid.width.div_ceil(64),
            cell: grid.cell_size,
        }));
        write(&mut value, &self.now);
        ctx.set_single(VISIBILITY, value)
    }
}

/// The bitmaps of now over the last ones, and into those of ever.
fn write(value: &mut [u8], now: &Coverage) {
    let sides = &mut value[size_of::<Grid>()..];
    for (a, side) in sides.as_chunks_mut::<{ size_of::<Side>() }>().0.iter_mut().enumerate() {
        let (current, ever) = side.split_at_mut(size_of::<Side>() / 2);
        let planes = |half: &mut [u8], f: &dyn Fn(&mut [u8; 8], u64)| {
            let of: [&Bits; PLANES / 2] = [&now.los[a], &now.radar[a], &now.sonar[a]];
            for (plane, bits) in half.as_chunks_mut::<{ 8 * PLANE_WORDS }>().0.iter_mut().zip(of) {
                for (to, &word) in plane.as_chunks_mut::<8>().0.iter_mut().zip(&bits.words) {
                    f(to, word);
                }
            }
        };
        planes(current, &|to, word| *to = word.to_le_bytes());
        planes(ever, &|to, word| {
            *to = (u64::from_le_bytes(*to) | word).to_le_bytes();
        });
    }
}

/// The world's `Visibility`, read in place: for trusted engine code and
/// tests (the module's systems have their own, through `Run::single`).
pub struct Visibility<'w> {
    pub grid: Grid,
    pub sides: &'w [Side],
}

impl<'w> Visibility<'w> {
    /// `None` before the first tick, or in a module without one.
    pub fn of(rt: &Runtime, world: &'w World) -> Option<Self> {
        let (_, bytes) = *rt.chunks(world, NAME).ok()?.first()?;
        let (grid, sides) = bytes.split_at(size_of::<Grid>());
        // SAFETY: plain integers and a float, laid out as `sides` checked;
        // the singleton is aligned as its type is.
        let (grid, (before, sides, after)) =
            unsafe { (grid.as_ptr().cast::<Grid>().read_unaligned(), sides.align_to()) };
        assert!(before.is_empty() && after.is_empty(), "a misaligned `{NAME}`");
        Some(Self { grid, sides })
    }
}
