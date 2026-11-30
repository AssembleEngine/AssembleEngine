//! The water (master's `water/*` and the terrain renderer's water draws):
//! the surface over the terrain and the units at the map's level, in the
//! tier the client asks for.
//!
//! * Plain: the surface from the terrain's frame block and handle table.
//! * Reflect ([`crate::reflect`]): the surface samples the mirrored scene.
//! * Refract: `water underwater` draws what lies under the surface (the
//!   scene and its depth, the caustic web) into the refraction image, and
//!   the surface samples it (`water_refract`, or `water_full` with the
//!   reflection).
//! * Volume (with refraction): `water volume` shades the underwater volume
//!   over the scene into its own image, which the post chain reads, and the
//!   surface becomes its rich variant.

use crate::lights::LightBuffers;
use crate::terrain::{DEPTH_FORMAT, GLOW_FORMAT, Received, SCENE_FORMAT, Targets, Terrain};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// The water's tiers ([`ae_render_sdk::abi::module`]'s `DECLARE_WATER_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiers {
    pub reflect: bool,
    pub refract: bool,
    pub waves: bool,
    pub volume: bool,
}

/// A surface pipeline: premultiplied over the scene, the glow replaced,
/// depth tested and kept.
pub fn surface_pipeline<M>(g: &mut Graph<M>, name: &str, vertex: &'static [u8], fragment: &'static [u8]) -> PipelineId {
    g.pipeline(&Pipeline::Graphics {
        name,
        vertex,
        fragment,
        topology: tvk::TOPOLOGY_TRIANGLE_LIST,
        polygon: tvk::POLYGON_FILL,
        cull: tvk::CULL_NONE,
        depth: Some(DepthTarget {
            format: DEPTH_FORMAT,
            test: true,
            write: false,
            compare: tvk::COMPARE_GREATER_OR_EQUAL,
        }),
        colors: vec![
            ColorTarget::new(SCENE_FORMAT, Blend::Premultiplied),
            ColorTarget::new(GLOW_FORMAT, Blend::Off),
        ],
        flags: 0,
        extra: Extra::default(),
    })
}

/// A fullscreen pass into one scene-format image (the underwater view,
/// the volume).
fn fullscreen<M>(g: &mut Graph<M>, name: &str, fragment: &'static [u8]) -> PipelineId {
    g.pipeline(&Pipeline::Graphics {
        name,
        vertex: spirv!("fullscreen.vert"),
        fragment,
        topology: tvk::TOPOLOGY_TRIANGLE_LIST,
        polygon: tvk::POLYGON_FILL,
        cull: tvk::CULL_NONE,
        depth: None,
        colors: vec![ColorTarget::new(SCENE_FORMAT, Blend::Off)],
        flags: 0,
        extra: Extra::default(),
    })
}

/// The refraction's images.
#[derive(Clone, Copy)]
pub struct Refraction {
    pub color: ImageId,
    pub caustics: ImageId,
    pub seabed: ImageId,
}

impl Refraction {
    pub fn declare<M>(g: &mut Graph<M>, width: u32, height: u32) -> Self {
        Self {
            color: g.image(
                "water.refraction",
                ImageSpec::color_2d(
                    SCENE_FORMAT,
                    width,
                    height,
                    vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC,
                ),
                Class::Transient,
            ),
            caustics: g.engine_image("engine.water.caustics"),
            seabed: g.engine_image("engine.water.seabed"),
        }
    }
}

pub struct Water {
    surface: PipelineId,
    reflection: Option<ImageId>,
    refraction: Option<(Refraction, PipelineId)>,
    volume: Option<(ImageId, PipelineId)>,
    targets: Targets,
}

impl Water {
    /// The underwater view, before the surface (after everything opaque).
    pub fn declare_underwater<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        refraction: Refraction,
        received: Received,
        clear: [f32; 4],
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) {
        let underwater = fullscreen(g, "water underwater", spirv!("water_underwater.frag"));
        let (gs, fs) = (ShaderStage::Graphics, ShaderStage::Fragment);
        let pass = Pass::raster("water underwater")
            .color_clear(refraction.color, clear)
            .sampled(targets.scene, fs)
            .sampled(targets.depth, fs)
            .sampled(refraction.caustics, fs)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        let pass = received.sampled_shadows(terrain.ground_reads(pass, gs));
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if !t.water_drawn() {
                return;
            }
            let mut push = t.push_block();
            push.image(12, r.sampled(w.targets.scene))
                .image(13, r.sampled(w.targets.depth))
                .image(14, r.sampled(refraction.caustics));
            r.bind(underwater);
            r.push(&push);
            r.draw(3, 1);
        }));
    }

    /// The surface (after the units), choosing its variant by the tiers.
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        received: Received,
        lights: LightBuffers,
        reflection: Option<ImageId>,
        refraction: Option<Refraction>,
        volume: bool,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> Self {
        let vertex = spirv!("water.vert");
        let surface = match (reflection.is_some(), refraction.is_some(), volume) {
            (false, false, _) => surface_pipeline(g, "water", vertex, spirv!("water.frag")),
            (true, false, _) => surface_pipeline(g, "water reflect", vertex, spirv!("water_reflect.frag")),
            (false, true, false) => surface_pipeline(g, "water refract", vertex, spirv!("water_refract.frag")),
            (true, true, false) => surface_pipeline(g, "water full", vertex, spirv!("water_full.frag")),
            (false, true, true) => surface_pipeline(g, "water rich refract", vertex, spirv!("water_rich_refract.frag")),
            (true, true, true) => surface_pipeline(g, "water rich full", vertex, spirv!("water_rich_full.frag")),
        };
        let (gs, fs) = (ShaderStage::Graphics, ShaderStage::Fragment);
        let mut pass = Pass::raster("water")
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .depth_read(targets.depth)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        if let Some(image) = reflection {
            pass = pass.sampled(image, fs);
        }
        if let Some(rf) = refraction {
            pass = pass.sampled(rf.color, fs);
        }
        let pass = terrain.ground_reads(pass, gs);
        let pass = lights.reads(received.sampled_all(pass), fs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if !t.water_drawn() {
                return;
            }
            let mut push = t.push_block();
            if let Some(image) = w.reflection {
                push.image(12, r.sampled(image));
            }
            if let Some((rf, _)) = w.refraction {
                push.image(13, r.sampled(rf.color));
            }
            r.bind(w.surface);
            r.push(&push);
            r.draw(6, 1);
        }));
        let refraction = refraction.map(|rf| (rf, surface));
        Self {
            surface,
            reflection,
            refraction,
            volume: None,
            targets,
        }
    }

    /// The underwater volume over the scene (after the particles); returns
    /// the image the post chain reads in place of the scene.
    pub fn declare_volume<M: 'static>(
        &mut self,
        g: &mut Graph<M>,
        terrain: &Terrain,
        width: u32,
        height: u32,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> Option<ImageId> {
        let (rf, _) = self.refraction?;
        let output = g.image(
            "water.volume.out",
            ImageSpec::color_2d(
                SCENE_FORMAT,
                width,
                height,
                vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC,
            ),
            Class::Transient,
        );
        let pipeline = fullscreen(g, "water volume", spirv!("water_volume.frag"));
        let (gs, fs) = (ShaderStage::Graphics, ShaderStage::Fragment);
        let t = self.targets;
        let pass = Pass::raster("water volume")
            .sampled(t.scene, fs)
            .sampled(t.depth, fs)
            .sampled(rf.color, fs)
            .color(output, LoadOp::DontCare)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        let pass = terrain.ground_reads(pass, gs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            let mut push = t.push_block();
            push.words[0] = u32::from(t.water_drawn());
            push.image(12, r.sampled(w.targets.scene))
                .image(13, r.sampled(w.targets.depth))
                .image(14, r.sampled(rf.color));
            r.bind(pipeline);
            r.push(&push);
            r.draw(3, 1);
        }));
        self.volume = Some((output, pipeline));
        Some(output)
    }
}
