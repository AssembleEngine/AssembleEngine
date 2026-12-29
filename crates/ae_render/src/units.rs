//! Units as the engine hands them to the scene module: the render world
//! the sim streams into (in the module's memory, which the module reads
//! as chunks of rows: `ae-render-sdk`'s `world`) and the models the
//! classes are drawn with. The module turns the rows into its instance
//! rows (one per unit, the attributes in [`ATTRIBUTES`]), poses, culls and
//! draws them (`client/skirmish/src/units.rs`).
//!
//! * [`RenderLink`] joins the sim's side to the module's: the render
//!   world's components (the sim's, from its schema) and the writer of the
//!   world the module reads. Each module load makes a new world and puts
//!   its writer here; the sim thread streams into whichever writer the link
//!   holds after each tick ([`RenderLink::write`]).
//! * The attribute layout and the animation records are the module's
//!   instance rows; they are here because the shaders' defines are checked
//!   against them, and the model set sizes the records' table.

use ae_store::render::{RenderComponent, Writer};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The attributes of an instance stream, in column order. Positions are on
/// the ground plane in world units (the nav world's x and y; render world
/// x and z); `rot` is the unit's rotation from its frame (forward +x, up
/// +y, right +z) to the world's, a quaternion (x, y, z, w; need not be
/// normalised, zero: the identity), and `prev_rot` the previous tick's,
/// which the shaders slerp to `rot` by the frame's interpolation alpha;
/// `class` is a `u32` indexing [`UnitsSetup::classes`]. `pose` (a `u32`)
/// is the module's: where a posed unit's animation data is in its
/// animation table, or [`NO_POSE`] for the rest pose. `water` is depth in
/// metres below the surface (zero on land or at the surface). `view` is
/// the `u32` observer state: Own=0, Seen=1, Blip=2, Ghost=3. Unfiltered
/// streams use Own. All attributes other than `class`, `pose` and `view`
/// are `f32`.
pub const ATTRIBUTES: [&str; 17] = [
    "x",
    "y",
    "prev_x",
    "prev_y",
    "rot_x",
    "rot_y",
    "rot_z",
    "rot_w",
    "prev_rot_x",
    "prev_rot_y",
    "prev_rot_z",
    "prev_rot_w",
    "radius",
    "class",
    "pose",
    "water",
    "view",
];
pub const ATTRIBUTE_COUNT: usize = ATTRIBUTES.len();
/// The position's columns (`x`, `y`), the previous tick's (`prev_x`,
/// `prev_y`), the rotation's (`rot_x` .. `rot_w`), the previous tick's
/// (`prev_rot_x` .. `prev_rot_w`), and the `radius` column.
pub const ATTR_X: usize = 0;
pub const ATTR_Y: usize = 1;
pub const ATTR_PREV_X: usize = 2;
pub const ATTR_PREV_Y: usize = 3;
pub const ATTR_ROT_X: usize = 4;
pub const ATTR_PREV_ROT_X: usize = 8;
pub const ATTR_RADIUS: usize = 12;
/// The `class` attribute's column.
pub const ATTR_CLASS: usize = 13;
/// The `pose` attribute's column.
pub const ATTR_POSE: usize = 14;
/// The `water` attribute's column.
pub const ATTR_WATER: usize = 15;
/// The `view` attribute's column.
pub const ATTR_VIEW: usize = 16;
/// The highest `view` state whose position is current (Own=0, Seen=1).
/// `units_common.glsl`'s `eligible` accepts the states up to it.
pub const VIEW_SEEN: u32 = 1;
/// The `pose` of a unit drawn at its model's rest pose.
pub const NO_POSE: u32 = u32::MAX;
/// Set in a `pose` other than [`NO_POSE`] when the module's cull poses the
/// unit whatever draws it (its model lights ride its joints).
pub const POSE_ALWAYS: u32 = 1 << 31;

/// Classes with their own colour; higher class ids use the last one.
pub const MAX_CLASSES: usize = 128;

/// What a static scene writes into each new world ([`RenderLink::with_frame`]).
type WriteFrame = Box<dyn Fn(&mut Writer) + Send + Sync>;

/// The render world between the sim thread and the module: its
/// components, the writer of the world the module now reads, and the
/// models the module may ask about (the `ae_model` imports).
pub struct RenderLink {
    components: Vec<RenderComponent>,
    /// By model id (`ae_sdk::anim::model_id` of the name).
    models: Arc<BTreeMap<u64, Arc<ae_model::Model>>>,
    writer: Mutex<Option<Writer>>,
    /// Written into each new world as it attaches (a static scene's
    /// frame).
    on_attach: Option<WriteFrame>,
    /// See [`RenderLink::restart`].
    restart: AtomicBool,
}

impl RenderLink {
    pub fn new(components: Vec<RenderComponent>) -> Self {
        Self {
            components,
            models: Arc::default(),
            writer: Mutex::new(None),
            on_attach: None,
            restart: AtomicBool::new(false),
        }
    }

    /// The models the module may ask about, by id.
    pub fn with_models(mut self, models: BTreeMap<u64, Arc<ae_model::Model>>) -> Self {
        self.models = Arc::new(models);
        self
    }

    pub fn models(&self) -> &Arc<BTreeMap<u64, Arc<ae_model::Model>>> {
        &self.models
    }

    /// A link that writes a frame into each new world as it attaches: a
    /// static scene (no sim thread streams into it).
    pub fn with_frame(mut self, write: impl Fn(&mut Writer) + Send + Sync + 'static) -> Self {
        self.on_attach = Some(Box::new(write));
        self
    }

    /// The render world's components (the sim's, with their shadows).
    pub fn components(&self) -> &[RenderComponent] {
        &self.components
    }

    /// A new world's writer (a module load): the next frame goes there.
    pub fn attach(&self, mut writer: Writer) {
        if let Some(write) = &self.on_attach {
            write(&mut writer);
        }
        *self.writer.lock().unwrap_or_else(|p| p.into_inner()) = Some(writer);
    }

    /// A new match begins, whose entities and ticks have nothing to do with
    /// the last one's: the module is loaded again, with nothing of what it
    /// kept (the sim thread, before the new world's first tick). Until it is,
    /// there is no world to write.
    pub fn restart(&self) {
        *self.writer.lock().unwrap_or_else(|p| p.into_inner()) = None;
        self.restart.store(true, Ordering::Release);
    }

    /// Whether [`Self::restart`] was called since the last time.
    pub fn take_restart(&self) -> bool {
        self.restart.swap(false, Ordering::AcqRel)
    }

    /// Run `f` on the current writer, if a module has attached one (the
    /// sim thread, after a tick). A reload waits for it.
    pub fn write<R>(&self, f: impl FnOnce(&mut Writer) -> R) -> Option<R> {
        self.writer.lock().unwrap_or_else(|p| p.into_inner()).as_mut().map(f)
    }
}

/// How one class of units looks.
#[derive(Clone, Copy, Debug)]
pub struct UnitClass {
    /// Linear RGB, authored in [`Self::gamut`].
    pub color: [f32; 3],
    /// The gamut the colour is authored in (M13 stage 4): `srgb` (BT.709)
    /// unless a look says otherwise. The renderer converts it into the
    /// scene's working space at upload.
    pub gamut: crate::colorspace::Gamut,
    /// Sits on the water surface where the ground is below it (ships,
    /// hovercraft); otherwise on the ground, under water or not.
    pub floats: bool,
}

/// A class of things that stand still.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Still {
    /// How many of it there are at most.
    pub rows: u32,
    /// What the module finds it by, where its place among the classes does not
    /// say (0: none): the setting `units.still.named`.
    pub name: u64,
    /// What kind of thing a named one is, for the module alone (may be
    /// empty): the setting's last field.
    pub group: &'static str,
}

impl From<u32> for Still {
    fn from(rows: u32) -> Self {
        Self {
            rows,
            ..Self::default()
        }
    }
}

/// Units for a [`crate::terrain::app::TerrainApp`].
#[derive(Clone)]
pub struct UnitsSetup {
    /// The render world the sim streams into and the module reads.
    pub world: Arc<RenderLink>,
    /// Looks (`Look.class`) there are: the classes list holds them, then
    /// with an observer the same looks seen, then the blip (the module
    /// picks a row's class from its look and what the observer sees).
    pub looks: u32,
    /// Per class: the model id (`ae_sdk::anim::model_id`) whose `Layers` the
    /// module poses the class's units by (none: drawn at rest).
    pub posed: Vec<Option<u64>>,
    /// Instances per frame; rows beyond it are not drawn.
    pub capacity: u32,
    pub classes: Vec<UnitClass>,
    /// The last of `classes` that are no unit's: things that stand still.
    /// The module places them itself (no instance stream, no palette range),
    /// after the units' `capacity` rows.
    pub still: Vec<Still>,
    /// Units smaller than this on screen are drawn this large (pixels,
    /// across), so they stay visible from far away.
    pub min_pixels: f32,
    /// The sim's frames a second: the animation records' anchors are sim
    /// frames, so the module times them by it (`units.tick_hz`).
    pub tick_hz: u32,
    /// A model per class (`models[class]`, [`crate::models`]); a class
    /// without one (or beyond the list) is drawn with the placeholder
    /// ([`crate::models::placeholder`]). A model's class colour shows only
    /// on its [`crate::models::CLASS_COLOUR`] materials (all of the
    /// placeholder).
    pub models: Vec<Option<Arc<ae_model::Model>>>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_attribute_columns_are_named_where_the_layout_has_them() {
        for (column, name) in [
            (ATTR_X, "x"),
            (ATTR_Y, "y"),
            (ATTR_PREV_X, "prev_x"),
            (ATTR_PREV_Y, "prev_y"),
            (ATTR_ROT_X, "rot_x"),
            (ATTR_PREV_ROT_X, "prev_rot_x"),
            (ATTR_RADIUS, "radius"),
            (ATTR_CLASS, "class"),
            (ATTR_POSE, "pose"),
            (ATTR_WATER, "water"),
            (ATTR_VIEW, "view"),
        ] {
            assert_eq!(ATTRIBUTES[column], name);
        }
    }

    use super::*;

    /// The shaders copy the column numbers and the view states by hand:
    /// each `ATTR_*` define and `VIEW_SEEN` must match its Rust constant.
    #[test]
    fn shader_defines_match_the_attribute_columns() {
        let glsl = include_str!("../../../client/skirmish/shaders/units_common.glsl");
        let define = |name: &str| -> u32 {
            let line = glsl
                .lines()
                .find(|l| l.split_whitespace().take(2).eq(["#define", name]))
                .unwrap_or_else(|| panic!("units_common.glsl defines no `{name}`"));
            let value = line.split_whitespace().nth(2).unwrap();
            let value = value.strip_suffix('u').unwrap_or(value);
            match value.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
                None => value.parse().unwrap(),
            }
        };
        for (column, name) in ATTRIBUTES.iter().enumerate() {
            assert_eq!(
                define(&format!("ATTR_{}", name.to_uppercase())),
                column as u32,
                "{name}"
            );
        }
        for (column, name) in [
            (ATTR_CLASS, "class"),
            (ATTR_POSE, "pose"),
            (ATTR_WATER, "water"),
            (ATTR_VIEW, "view"),
        ] {
            assert_eq!(ATTRIBUTES[column], name);
        }
        assert_eq!(define("VIEW_SEEN"), VIEW_SEEN);
        assert_eq!(define("NO_POSE"), NO_POSE);
        assert_eq!(define("POSE_ALWAYS"), POSE_ALWAYS);
    }
}
