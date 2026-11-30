//! The water (master's `water/*` and the terrain renderer's water draws):
//! the surface over the terrain and the units at the map's level, in the
//! tier the client asks for. The plain tier draws the surface from the
//! terrain's frame block and handle table.

use crate::lights::LightBuffers;
use crate::terrain::{DEPTH_FORMAT, GLOW_FORMAT, Received, SCENE_FORMAT, Targets, Terrain};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::spirv;

/// The water's tiers ([`ae_render_sdk::abi::module`]'s `DECLARE_WATER_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiers {
    pub reflect: bool,
    pub refract: bool,
    pub waves: bool,
    pub volume: bool,
}

pub struct Water {
    surface: PipelineId,
    /// The reflection's image and surface pipeline, with that tier.
    reflection: Option<(ImageId, PipelineId)>,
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

impl Water {
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        received: Received,
        lights: LightBuffers,
        reflection: Option<(ImageId, PipelineId)>,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> Self {
        let surface = surface_pipeline(g, "water", spirv!("water.vert"), spirv!("water.frag"));
        let gs = ShaderStage::Graphics;
        let pass = Pass::raster("water")
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .depth_read(targets.depth)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        let pass = match reflection {
            Some((image, _)) => pass.sampled(image, ShaderStage::Fragment),
            None => pass,
        };
        let pass = terrain.ground_reads(pass, gs);
        let pass = lights.reads(received.sampled_all(pass), ShaderStage::Fragment);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if t.water_drawn() {
                let mut push = t.push_block();
                let pipeline = match w.reflection {
                    Some((image, pipeline)) => {
                        push.image(12, r.sampled(image));
                        pipeline
                    }
                    None => w.surface,
                };
                r.bind(pipeline);
                r.push(&push);
                r.draw(6, 1);
            }
        }));
        Self { surface, reflection }
    }
}
