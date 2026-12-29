//! The sun mask: the units' shadow at every opaque pixel of the main view,
//! from the depth prepass, which the terrain's and the units' shading read
//! at their pixel (screen-space percentage-closer soft shadows after
//! MohammadBagher, Kautz, Holzschuch and Soler, "Screen-Space
//! Percentage-Closer Soft Shadows", 2010).
//!
//! - `sun mask` (`sun_mask.comp`), after the casters and their tiles: per
//!   pixel the hard lookup, the penumbra's radius on the receiver (the
//!   tiles and the blocker search of `unit_shadows.glsl`'s soft lookup) and
//!   the receiver's normal, and beside them the particles' coloured shadow.
//!   It counts the lookups that fell back to another level, or found none,
//!   into the shadows' history (`shadow_cache.glsl`'s stats).
//! - `sun mask blur x` and `sun mask blur y` (`sun_mask_blur.comp`): the
//!   hard lookup filtered over each pixel's radius, a Gaussian along each
//!   axis of the penumbra's ellipse on the screen, taps off the pixel's
//!   plane left out. With a point sun they record nothing (the mask is the
//!   bilinear lookup).
//!
//! The water's surface is not in the prepass's depth: it reads the mask at
//! the pixel of the bed down the sun's ray from it (`water.frag`'s
//! `unitSunMaskAt`), which the same units shade. The units drawn over the
//! water keep the shadow map's own lookup.

use crate::shadows::Shadows;
use crate::terrain::{Received, Targets, Terrain};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// The mask's format (`sun_mask.glsl`'s texel: lit, the penumbra's radius
/// in metres, the receiver's normal).
const MASK_FORMAT: u32 = vk::FORMAT_R32G32_UINT;
/// The blur's first pass's lit fraction.
const LIT_FORMAT: u32 = vk::FORMAT_R16_SFLOAT;
/// The particles' coloured shadow.
const TINT_FORMAT: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;

/// What the shading reads: the mask (its lit fraction blurred) and the
/// coloured shadow's tint.
#[derive(Clone, Copy)]
pub struct SunMask {
    pub mask: ImageId,
    pub tint: ImageId,
}

impl SunMask {
    /// The mask and its blur, after the depth prepass and the casters.
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        received: Received,
        history: BufferId,
        stats: bool,
        (w, h): (u32, u32),
        get: impl Fn(&mut M) -> (&Terrain, &Shadows) + Copy + 'static,
    ) -> Self {
        let usage = vk::USAGE_STORAGE | vk::USAGE_SAMPLED;
        let image = |g: &mut Graph<M>, name: &str, format: u32| {
            g.image(name, ImageSpec::color_2d(format, w, h, usage), Class::Transient)
        };
        let mask = image(g, "sun mask", MASK_FORMAT);
        let blurred = image(g, "sun mask.lit", LIT_FORMAT);
        let tint = image(g, "sun mask.tint", TINT_FORMAT);
        // `shadows.stats`: each pixel's level shares (the tests' probe).
        let levels = stats.then(|| image(g, "sun mask.levels", TINT_FORMAT));
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        // The debug build only with `shadows.stats` (`ShadowLod::stats`).
        let lookup = match stats {
            false => compute(g, "sun mask", spirv!("sun_mask.comp")),
            true => compute(g, "sun mask", spirv!("sun_mask_debug.comp")),
        };
        let blur = compute(g, "sun mask blur", spirv!("sun_mask_blur.comp"));
        let cs = ShaderStage::Compute;
        let (depth, visibility) = (targets.depth, targets.visibility);
        let groups = (w.div_ceil(8), h.div_ceil(8));

        let pass = terrain
            .frame_reads(Pass::compute("sun mask"), cs)
            .sampled(depth, cs)
            .sampled(visibility, cs);
        let pass = received
            .sampled_shadows_at(pass, cs)
            .discard(mask, Role::StorageImageWrite(cs))
            .discard(tint, Role::StorageImageWrite(cs))
            .read_write(history, cs);
        let pass = match levels {
            Some(levels) => pass.discard(levels, Role::StorageImageWrite(cs)),
            None => pass,
        };
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (terrain, shadows) = get(m);
            if !shadows.casting() {
                return;
            }
            let mut push = terrain.push_block();
            push.words = [
                r.storage_image(mask),
                r.storage_image(tint),
                r.storage_buffer(history),
                levels.map_or(0, |l| r.storage_image(l)),
            ];
            push.words2[0] = r.sampled(depth);
            push.words2[1] = r.sampled(visibility);
            r.bind(lookup);
            r.push(&push);
            r.dispatch(groups.0, groups.1, 1);
        }));

        // The blur's two passes: the major axis from the mask into
        // `blurred` (every pixel's lit), the minor from there back into the
        // mask (its penumbrae only; the rest keep the lookup).
        for (name, axis) in [("sun mask blur x", 0u32), ("sun mask blur y", 1)] {
            let pass = terrain.frame_reads(Pass::compute(name), cs).sampled(depth, cs);
            let pass = match axis {
                0 => pass.sampled(mask, cs).discard(blurred, Role::StorageImageWrite(cs)),
                _ => pass.sampled(blurred, cs).access(mask, Role::StorageImageReadWrite(cs)),
            };
            g.add_pass(pass.executes(move |m: &mut M, r| {
                let (terrain, shadows) = get(m);
                if !(shadows.casting() && shadows.soft()) {
                    return;
                }
                let words = match axis {
                    0 => [r.sampled(mask), r.storage_image(blurred), 0, 0],
                    _ => [r.sampled(blurred), r.storage_image(mask), 1, 0],
                };
                let mut push = terrain.push_block();
                push.words = words;
                push.words2[0] = r.sampled(depth);
                r.bind(blur);
                r.push(&push);
                r.dispatch(groups.0, groups.1, 1);
            }));
        }
        Self { mask, tint }
    }

    /// A shading pass's reads of the mask and the tint.
    pub fn reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.sampled(self.mask, stage).sampled(self.tint, stage)
    }
}
