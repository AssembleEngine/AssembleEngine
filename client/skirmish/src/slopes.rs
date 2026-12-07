//! The ground's slopes: `ground slopes` bakes, per heightmap corner, the
//! ground's slope along world x and z (metres a metre) with a 3x3 Sobel
//! over the corners' heights (`ground_slopes.comp`), into an RG16F image.
//! Filtered between corners it gives the ground's normal everywhere the
//! module needs it (`terrain_common.glsl`'s `groundNormalAt`): the
//! terrain's shading, the depth prepass's visibility buffer, the sun mask.
//!
//! The bake runs on demand: the whole map on the first frame and when the
//! module's state is fresh, then after each terrain edit the edited
//! corners and one more around them (the kernel's reach). The engine sends
//! the edited corners in the frame block (`FrameData::ground_edits`), as
//! for the hills' shadows (`hills.rs`).

use crate::settings::Config;
use crate::terrain::Samplers;
use ae_render_sdk::abi::module::{FRAME_GROUND_CHANGED, FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

pub const FORMAT: u32 = vk::FORMAT_R16G16_SFLOAT;
const GROUP: u32 = 8;

/// What to bake this frame: the corner rectangles (inclusive), given
/// whether the image was baked before, the frame's flags and edits.
pub fn jobs(baked: bool, size: (u32, u32), flags: u32, edits: &[[u32; 4]]) -> Vec<[u32; 4]> {
    let all = [0, 0, size.0 - 1, size.1 - 1];
    if !baked || flags & FRAME_STATE_FRESH != 0 {
        return vec![all];
    }
    if flags & FRAME_GROUND_CHANGED == 0 {
        return Vec::new();
    }
    if edits.is_empty() {
        return vec![all];
    }
    // A corner's slope reads its neighbours: one corner more each way.
    edits
        .iter()
        .map(|&[x0, y0, x1, y1]| {
            [
                x0.saturating_sub(1),
                y0.saturating_sub(1),
                (x1 + 1).min(size.0 - 1),
                (y1 + 1).min(size.1 - 1),
            ]
        })
        .collect()
}

pub struct Slopes {
    pub image: ImageId,
    heights: ImageId,
    pipeline: PipelineId,
    samplers: Samplers,
    /// Corners across and down.
    size: (u32, u32),
    /// World height a normalised one, over the kernel's 8 cells' metres.
    scale: f32,
    /// The image holds the map's slopes.
    pub baked: bool,
    jobs: Vec<[u32; 4]>,
}

impl Slopes {
    /// The image and the `ground slopes` pass (before anything samples
    /// the image).
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        heights: ImageId,
        samplers: Samplers,
        get: fn(&mut M) -> &mut Slopes,
    ) -> Self {
        let size = (c.ground.cells.0 + 1, c.ground.cells.1 + 1);
        let image = g.image(
            "ground slopes",
            ImageSpec::color_2d(FORMAT, size.0, size.1, vk::USAGE_STORAGE | vk::USAGE_SAMPLED),
            Class::State,
        );
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "ground slopes",
            code: spirv!("ground_slopes.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        g.add_pass(
            Pass::compute("ground slopes")
                .image_write(image, cs)
                .sampled(heights, cs)
                .executes(move |m: &mut M, r| get(m).record(r)),
        );
        Self {
            image,
            heights,
            pipeline,
            samplers,
            size,
            scale: c.ground.height_scale / (8.0 * c.ground.cell_size),
            baked: false,
            jobs: Vec::new(),
        }
    }

    /// This frame's bakes.
    pub fn update(&mut self, f: &FrameData) {
        let count = (f.ground_edit_count as usize).min(f.ground_edits.len());
        self.jobs = jobs(self.baked, self.size, f.flags, &f.ground_edits[..count]);
        self.baked = true;
    }

    fn record(&self, r: &mut Recorder<'_>) {
        if self.jobs.is_empty() {
            return;
        }
        let mut push = Push::default();
        push.image(0, r.sampled(self.heights))
            .sampler(0, self.samplers.index(&r.indices(), 0));
        push.words2 = [r.storage_image(self.image), self.scale.to_bits(), 0, 0];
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

    /// The first frame and a fresh state bake the whole map; a frame
    /// without edits bakes nothing; an edit bakes its corners and one more
    /// around them, within the map.
    #[test]
    fn edits_bake_their_corners_and_one_more() {
        let size = (9, 5);
        let all = vec![[0, 0, 8, 4]];
        assert_eq!(jobs(false, size, 0, &[]), all);
        assert_eq!(jobs(true, size, FRAME_STATE_FRESH, &[]), all);
        assert_eq!(jobs(true, size, 0, &[[2, 2, 3, 3]]), Vec::<[u32; 4]>::new());
        assert_eq!(jobs(true, size, FRAME_GROUND_CHANGED, &[]), all);
        assert_eq!(
            jobs(true, size, FRAME_GROUND_CHANGED, &[[2, 1, 3, 2], [0, 0, 8, 4]]),
            vec![[1, 0, 4, 3], [0, 0, 8, 4]]
        );
    }
}
