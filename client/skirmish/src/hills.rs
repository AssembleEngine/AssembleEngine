//! The hills' shadows: `hill shadows` bakes, per heightmap corner, the
//! shadow heights for the sun's disc (`hill_shadows.comp`: the lit height,
//! above which the whole disc shows, and the umbra's) into an RG32F image
//! the terrain, the water, the units and the particles shade by (`sunAt`).
//!
//! The bake runs on demand: the whole map on the first frame, when the
//! module's state is fresh and when the sun moves or changes size, then
//! after each terrain edit only the corners
//! whose shadow can differ, the edited ones and the ground as far away
//! from the sun as the tallest shadow can fall. How far a corner's march
//! goes follows the map's highest point, so an edit that moves it bakes
//! the whole map again. The engine sends the edited corners and the map's
//! height range in the frame block (`FrameData::ground_edits`,
//! `ground_range`).

use crate::frame::sun_direction;
use crate::settings::Config;
use crate::terrain::Samplers;
use ae_render_sdk::abi::module::{FRAME_GROUND_CHANGED, FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::Vec3;

pub const FORMAT: u32 = vk::FORMAT_R32G32_SFLOAT;
const GROUP: u32 = 8;

/// The largest angular diameter, in degrees (`sun.angle`): the disc's
/// lower edge keeps at least a degree above the horizon.
pub const MAX_ANGLE: f32 = 30.0;

/// The sun as the march sees it: a step of one cell toward it, in cells
/// on the map, and the height the disc's lower and upper edge gain over it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct March {
    pub dx: f32,
    pub dy: f32,
    pub rise: [f32; 2],
    /// A point sun: the umbra's height is the lit one.
    pub point: bool,
}

impl March {
    /// For corners `cell` apart, the sun toward `sun`, `angle` degrees
    /// across; none for a sun overhead or below the horizon.
    pub fn new(cell: f32, sun: Vec3, angle: f32) -> Option<Self> {
        let flat = (sun.x * sun.x + sun.z * sun.z).sqrt();
        (flat > 1e-6 && sun.y > 0.0).then(|| {
            let centre = cell * sun.y / flat;
            let half = 0.5 * angle.clamp(0.0, MAX_ANGLE).to_radians();
            let e = sun.y.atan2(flat);
            let rise = if half == 0.0 {
                [centre; 2]
            } else {
                let lower = (e - half).max(1f32.to_radians());
                let upper = (e + half).min(89f32.to_radians());
                [cell * lower.tan(), cell * upper.tan()]
            };
            Self {
                dx: sun.x / flat,
                dy: sun.z / flat,
                rise,
                point: half == 0.0,
            }
        })
    }

    /// The corners whose shadow an edit of `rect` (inclusive corners) can
    /// change, on a map of `size` corners whose heights span `range`: the
    /// rectangle and its copy moved away from the sun as far as the
    /// longest shadow falls (the disc's lower edge casts it).
    pub fn reach(&self, rect: [u32; 4], size: (u32, u32), range: [f32; 2]) -> [u32; 4] {
        let cells = ((range[1] - range[0]) / self.rise[0]).ceil() + 1.0;
        let (ex, ey) = (-self.dx * cells, -self.dy * cells);
        let clip = |v: f32, n: u32| v.clamp(0.0, (n - 1) as f32) as u32;
        [
            clip((rect[0] as f32 + ex.min(0.0)).floor(), size.0),
            clip((rect[1] as f32 + ey.min(0.0)).floor(), size.1),
            clip((rect[2] as f32 + ex.max(0.0)).ceil(), size.0),
            clip((rect[3] as f32 + ey.max(0.0)).ceil(), size.1),
        ]
    }
}

/// What the image was last baked with: the sun, and the map's height
/// range.
pub type Baked = (Option<March>, [f32; 2]);

/// What to bake this frame: the corner rectangles (inclusive), given the
/// sun, what the image was last baked with (`None`: never), the frame's
/// flags, edits and range.
pub fn jobs(
    march: Option<March>,
    baked: Option<Baked>,
    size: (u32, u32),
    flags: u32,
    edits: &[[u32; 4]],
    range: [f32; 2],
) -> Vec<[u32; 4]> {
    let all = [0, 0, size.0 - 1, size.1 - 1];
    let Some((sun, old)) = baked else {
        return vec![all];
    };
    if flags & FRAME_STATE_FRESH != 0 || sun != march {
        // Every corner's march follows the sun.
        return vec![all];
    }
    if flags & FRAME_GROUND_CHANGED == 0 {
        return Vec::new();
    }
    let Some(m) = march else {
        // No sun: each corner is its own ground.
        return edits.to_vec();
    };
    if edits.is_empty() || (!m.point && old[1] != range[1]) {
        // How far each march goes follows the highest point.
        return vec![all];
    }
    // The longest shadow, old or new.
    let span = [old[0].min(range[0]), old[1].max(range[1])];
    edits.iter().map(|&r| m.reach(r, size, span)).collect()
}

pub struct Hills {
    /// The shadow heights (1×1, never written, without the hills'
    /// shadows).
    pub image: ImageId,
    heights: ImageId,
    params: BufferId,
    pipeline: PipelineId,
    samplers: Samplers,
    /// Corners across and down.
    size: (u32, u32),
    /// The sun this frame (none below the horizon or overhead), from its
    /// direction, the corners' spacing and the disc's diameter (degrees).
    march: Option<March>,
    cell: f32,
    angle: f32,
    height_scale: f32,
    height_offset: f32,
    /// What the image was last baked with.
    pub baked: Option<Baked>,
    /// The map's highest point this frame, and the rectangles to bake.
    top: f32,
    jobs: Vec<[u32; 4]>,
}

impl Hills {
    /// The image and, when the hills cast shadows, the `hill shadows` pass
    /// (before anything samples the image).
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        heights: ImageId,
        samplers: Samplers,
        get: fn(&mut M) -> &mut Hills,
    ) -> Self {
        let on = c.ground.shadows;
        let size = if on {
            (c.ground.cells.0 + 1, c.ground.cells.1 + 1)
        } else {
            (1, 1)
        };
        let image = g.image(
            "hill shadows",
            ImageSpec::color_2d(FORMAT, size.0, size.1, vk::USAGE_STORAGE | vk::USAGE_SAMPLED),
            Class::State,
        );
        let params = g.buffer("hill shadows.params", 32, vk::BUFFER_STORAGE, Class::Upload);
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "hill shadows",
            code: spirv!("hill_shadows.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        if on {
            let cs = ShaderStage::Compute;
            g.add_pass(
                Pass::compute("hill shadows")
                    .image_write(image, cs)
                    .sampled(heights, cs)
                    .read(params, cs)
                    .executes(move |m: &mut M, r| get(m).record(r)),
            );
        }
        Self {
            image,
            heights,
            params,
            pipeline,
            samplers,
            size,
            march: None,
            cell: c.ground.cell_size,
            angle: c.sun_angle,
            height_scale: c.ground.height_scale,
            height_offset: c.ground.height_offset,
            baked: None,
            top: 0.0,
            jobs: Vec::new(),
        }
    }

    /// This frame's bakes, and the parameters they read.
    pub fn update(&mut self, f: &FrameData, up: &mut Uploads) {
        if self.size == (1, 1) {
            return;
        }
        self.march = March::new(self.cell, sun_direction(), self.angle);
        let count = (f.ground_edit_count as usize).min(f.ground_edits.len());
        self.jobs = jobs(
            self.march,
            self.baked,
            self.size,
            f.flags,
            &f.ground_edits[..count],
            f.ground_range,
        );
        self.baked = Some((self.march, f.ground_range));
        self.top = f.ground_range[1];
        let (march, kind) = match self.march {
            Some(m) => ([m.dx, m.dy, m.rise[0], m.rise[1]], if m.point { 1.0 } else { 2.0 }),
            None => ([0.0; 4], 0.0),
        };
        let ground = [self.top, self.height_scale, self.height_offset, kind];
        up.write_pod(self.params, 0, &[march, ground]);
    }

    fn record(&self, r: &mut Recorder<'_>) {
        if self.jobs.is_empty() {
            return;
        }
        let mut push = Push::default();
        push.image(0, r.sampled(self.heights))
            .sampler(0, self.samplers.index(&r.indices(), 0));
        push.words2 = [r.storage_image(self.image), r.storage_buffer(self.params), 0, 0];
        r.bind(self.pipeline);
        for &[x0, y0, x1, y1] in &self.jobs {
            push.words = [x0, y0, x1, y1];
            r.push(&push);
            r.dispatch((x1 - x0 + 1).div_ceil(GROUP), (y1 - y0 + 1).div_ceil(GROUP), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc() -> March {
        March::new(8.0, sun_direction(), 10.0).unwrap()
    }

    /// A point sun keeps one rise for both edges; a disc's lower edge
    /// rises less than its upper.
    #[test]
    fn a_disc_spans_two_rises() {
        let point = March::new(8.0, sun_direction(), 0.0).unwrap();
        assert!(point.point && point.rise[0] == point.rise[1]);
        let m = disc();
        assert!(!m.point && m.rise[0] < point.rise[0] && point.rise[0] < m.rise[1]);
        assert!(March::new(8.0, Vec3::Y, 10.0).is_none(), "the sun overhead");
    }

    /// An edit's reach runs away from the sun, as far as the map's
    /// relief over the lower edge's rise, clipped to the map.
    #[test]
    fn an_edit_reaches_away_from_the_sun() {
        let m = disc();
        let r = m.reach([50, 50, 52, 53], (200, 200), [0.0, 100.0]);
        let cells = (100.0 / m.rise[0]).ceil() + 1.0;
        // The sun lies toward -x and +y on the map (`sun_direction`).
        assert!(m.dx < 0.0 && m.dy > 0.0);
        assert_eq!(r[0], 50, "nothing toward the sun");
        assert_eq!(r[3], 53);
        assert_eq!(r[2], (52.0 + (-m.dx * cells)).ceil() as u32);
        assert_eq!(r[1], (50.0 - m.dy * cells).floor() as u32);
        let edge = m.reach([195, 0, 199, 2], (200, 200), [0.0, 100.0]);
        assert_eq!((edge[1], edge[2]), (0, 199), "clipped to the map");
    }

    /// The first frame, a fresh state and a moved or resized sun bake
    /// everything; a frame with no change nothing; an edit under the
    /// highest point its reach; one that moves the highest point
    /// everything.
    #[test]
    fn edits_bake_where_shadows_can_differ() {
        let (m, size) = (Some(disc()), (100, 80));
        let all = vec![[0, 0, 99, 79]];
        let range = [0.0, 50.0];
        let was = Some((m, range));
        let edit = [[10, 10, 12, 12]];
        assert_eq!(jobs(m, None, size, 0, &[], range), all);
        assert_eq!(jobs(m, was, size, FRAME_STATE_FRESH, &[], range), all);
        assert!(jobs(m, was, size, 0, &[], range).is_empty());
        let under = jobs(m, was, size, FRAME_GROUND_CHANGED, &edit, [-5.0, 50.0]);
        assert_eq!(under, vec![m.unwrap().reach(edit[0], size, [-5.0, 50.0])]);
        assert_eq!(jobs(m, was, size, FRAME_GROUND_CHANGED, &edit, [0.0, 60.0]), all);
        assert_eq!(jobs(m, was, size, FRAME_GROUND_CHANGED, &edit, [0.0, 40.0]), all);
        // A point sun's march does not depend on the highest point.
        let point = March::new(8.0, sun_direction(), 0.0);
        let pwas = Some((point, range));
        let moved = jobs(point, pwas, size, FRAME_GROUND_CHANGED, &edit, [0.0, 60.0]);
        assert_eq!(moved, vec![point.unwrap().reach(edit[0], size, [0.0, 60.0])]);
        // The sun moves, changes size or sets.
        let east = March::new(8.0, Vec3::new(1.0, 0.5, 0.0).normalize(), 10.0);
        assert_eq!(jobs(east, was, size, 0, &[], range), all);
        assert_eq!(jobs(point, was, size, 0, &[], range), all);
        assert_eq!(jobs(None, was, size, 0, &[], range), all);
    }
}
