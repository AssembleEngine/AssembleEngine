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
}

impl Water {
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        received: Received,
        lights: LightBuffers,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> Self {
        let surface = g.pipeline(&Pipeline::Graphics {
            name: "water",
            vertex: spirv!("water.vert"),
            fragment: spirv!("water.frag"),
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
        });
        let gs = ShaderStage::Graphics;
        let pass = Pass::raster("water")
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .depth_read(targets.depth)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        let pass = terrain.ground_reads(pass, gs);
        let pass = lights.reads(received.sampled_all(pass), ShaderStage::Fragment);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if t.water_drawn() {
                r.bind(w.surface);
                r.push(&t.push_block());
                r.draw(6, 1);
            }
        }));
        Self { surface }
    }
}
