//! The water (master's `water/*` and the terrain renderer's water draws):
//! the surface over the terrain and the units at the map's level, in the
//! tier the client asks for.
//!
//! * Plain: the surface from the terrain's frame block and handle table.
//! * Reflect ([`crate::reflect`]): the surface samples the mirrored scene.
//! * Refract: `water underwater` draws what lies under the surface (the
//!   scene and its depth, the caustic web) into the refraction image, and
//!   the surface samples it (`water_refract`, or `water_full` with the
//!   reflection). The water's side at the map's edge (`water_wall.frag`) is
//!   drawn before the surface: without it the untinted bed shows under the
//!   surface's edge from outside the map.
//! * Volume (with refraction): `water volume` shades the underwater volume
//!   over the scene into its own image, which the post chain reads, and the
//!   surface becomes its rich variant. On frames where the near plane is
//!   above the highest the surface gets (or the water is off), the pass
//!   records nothing and the post chain reads the scene itself.

use crate::lights::LightBuffers;
use crate::terrain::{DEPTH_FORMAT, GLOW_FORMAT, Received, SCENE_FORMAT, Targets, Terrain};
use crate::waves::{Patch, WAVE_BOUND, WaveImages};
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

/// The surface's fragment shader `$name` (`water.frag`'s variants): each pixel
/// walks its cluster's lights, or with `$quad` a quad's four share one walk.
macro_rules! lit {
    ($quad:expr, $name:literal) => {
        if $quad {
            spirv!(concat!($name, "_quad.frag"))
        } else {
            spirv!(concat!($name, ".frag"))
        }
    };
}

/// A surface pipeline: premultiplied over the scene, the glow replaced,
/// depth tested and kept.
pub fn surface_pipeline<M>(g: &mut Graph<M>, name: &str, vertex: &'static [u8], fragment: &'static [u8]) -> PipelineId {
    surface_pass(
        g,
        name,
        vertex,
        fragment,
        vec![
            ColorTarget::new(SCENE_FORMAT, Blend::Premultiplied),
            ColorTarget::new(GLOW_FORMAT, Blend::Off),
        ],
    )
}

fn surface_pass<M>(
    g: &mut Graph<M>,
    name: &str,
    vertex: &'static [u8],
    fragment: &'static [u8],
    colors: Vec<ColorTarget>,
) -> PipelineId {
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
        colors,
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
        }
    }
}

pub struct Water {
    surface: PipelineId,
    reflection: Option<ImageId>,
    refraction: Option<(Refraction, PipelineId)>,
    volume: Option<(ImageId, PipelineId)>,
    targets: Targets,
    waves: Option<WaveImages>,
    /// This frame's: the waves' patch and image index, and the meshed
    /// surface's push block (`Waves::surface_push`).
    pub ride: Option<(Patch, u32)>,
    /// Whether the churn image has anything in it (`Sources::stirred`).
    pub stirred: bool,
    /// The far patch's origin.
    pub far: glam::Vec2,
    pub surface_push: Option<Push>,
    /// This frame's: the volume is drawn ([`Water::volume_shows`]).
    pub volume_drawn: bool,
}

impl Water {
    /// Only the surface samples the mirror. Test the same geometry and
    /// depth first, without writing any attachment or reading back to CPU.
    pub fn declare_mirror_test<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        depth: ImageId,
        waves: Option<WaveImages>,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> BufferId {
        let needed = g.buffer(
            "mirror.needed",
            (1 + 64 * 64) * 4,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST,
            Class::Transient,
        );
        g.add_pass(
            Pass::transfer("mirror reset")
                .discard(needed, Role::TransferDst)
                .executes(move |_: &mut M, r| r.fill(needed, 0, WHOLE_SIZE, 0)),
        );
        let vertex: &'static [u8] = if waves.is_some() {
            spirv!("water_mesh.vert")
        } else {
            spirv!("water.vert")
        };
        let pipeline = surface_pass(g, "mirror needed", vertex, spirv!("mirror_needed.frag"), Vec::new());
        let vs = ShaderStage::Vertex;
        let mut pass = Pass::raster("mirror needed")
            .depth_read(depth)
            .uniform(terrain.frame, vs)
            .access(needed, Role::StorageBufferReadWrite(ShaderStage::Fragment));
        if let Some(wv) = waves {
            pass = pass.sampled(wv.waves, vs).read(wv.leaves, vs).indirect(wv.indirect);
        }
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if !t.water_drawn() {
                return;
            }
            let mut push = w.surface_push.unwrap_or_else(|| t.push_block());
            push.words[0] = r.storage_buffer(needed);
            r.bind(pipeline);
            r.push(&push);
            match waves {
                Some(wv) => r.draw_indirect(wv.indirect, 3 * 4, 1, 0),
                None => r.draw(6, 1),
            }
        }));
        needed
    }

    /// The underwater view, before the surface (after everything opaque).
    #[allow(clippy::too_many_arguments)]
    pub fn declare_underwater<M: 'static>(
        g: &mut Graph<M>,
        terrain: &Terrain,
        targets: Targets,
        refraction: Refraction,
        received: Received,
        sun: Option<crate::sun_mask::SunMask>,
        clear: [f32; 4],
        waves: Option<WaveImages>,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) {
        let underwater = match waves {
            Some(_) => fullscreen(g, "water underwater", spirv!("water_underwater_waves.frag")),
            None => fullscreen(g, "water underwater", spirv!("water_underwater.frag")),
        };
        let (gs, fs) = (ShaderStage::Graphics, ShaderStage::Fragment);
        let pass = Pass::raster("water underwater")
            .color_clear(refraction.color, clear)
            .sampled(targets.scene, fs)
            .sampled(targets.depth, fs)
            .sampled(targets.visibility, fs)
            .sampled(refraction.caustics, fs)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        let pass = match waves {
            Some(wv) => pass.sampled(wv.waves, fs).sampled(wv.churn, fs).sampled(wv.far, fs),
            None => pass,
        };
        // The units' shadow from the sun mask (images 7 and 8), as the
        // terrain's shading reads it; without shadows the stand-ins, which
        // the shader does not read.
        let pass = terrain.ground_reads(pass, gs);
        let pass = match sun {
            Some(sun) => sun.reads(pass, fs),
            None => received.sampled_shadows(pass),
        };
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if !t.water_drawn() {
                return;
            }
            let mut push = t.push_block();
            if let Some(sun) = sun {
                push.image(7, r.sampled(sun.mask)).image(8, r.sampled(sun.tint));
            }
            push.image(9, r.sampled(w.targets.visibility))
                .image(12, r.sampled(w.targets.scene))
                .image(13, r.sampled(w.targets.depth))
                .image(14, r.sampled(refraction.caustics));
            if let Some((patch, image)) = w.ride {
                patch.push(&mut push);
                push.image(15, image);
            }
            if let Some(wv) = waves {
                // The silt (their fourth channel): the far one's index from one, 0
                // where there is none, and where it lies.
                push.words[0] = r.sampled(wv.churn);
                push.words[1] = if w.stirred { r.sampled(wv.far) + 1 } else { 0 };
                push.words[2..].copy_from_slice(&w.far.to_array().map(f32::to_bits));
            }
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
        sun: Option<crate::sun_mask::SunMask>,
        lights: LightBuffers,
        quad: bool,
        reflection: Option<ImageId>,
        refraction: Option<Refraction>,
        volume: bool,
        waves: Option<WaveImages>,
        get: impl Fn(&mut M) -> (&Water, &Terrain) + Copy + 'static,
    ) -> Self {
        let vertex = spirv!("water.vert");
        let mesh = spirv!("water_mesh.vert");
        let surface = match (waves.is_some(), reflection.is_some(), refraction.is_some(), volume) {
            (true, false, false, _) => surface_pipeline(g, "water mesh", mesh, lit!(quad, "water_mesh")),
            (true, true, false, _) => surface_pipeline(g, "water mesh reflect", mesh, lit!(quad, "water_mesh_reflect")),
            (true, false, true, false) => {
                surface_pipeline(g, "water mesh refract", mesh, lit!(quad, "water_mesh_refract"))
            }
            (true, true, true, false) => surface_pipeline(g, "water mesh full", mesh, lit!(quad, "water_mesh_full")),
            (true, false, true, true) => surface_pipeline(
                g,
                "water mesh rich refract",
                mesh,
                lit!(quad, "water_mesh_rich_refract"),
            ),
            (true, true, true, true) => {
                surface_pipeline(g, "water mesh rich full", mesh, lit!(quad, "water_mesh_rich_full"))
            }
            (false, ..) => Self::flat_surface(g, vertex, reflection.is_some(), refraction.is_some(), volume, quad),
        };
        // Without the refraction the terrain tints its own bed.
        let wall = refraction.map(|_| match waves {
            Some(_) => surface_pipeline(
                g,
                "water wall waves",
                spirv!("water_wall_waves.vert"),
                spirv!("water_wall_waves.frag"),
            ),
            None => surface_pipeline(g, "water wall", spirv!("water_wall.vert"), spirv!("water_wall.frag")),
        });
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
        if let Some(wv) = waves {
            pass = pass
                .sampled(wv.waves, gs)
                .read(wv.leaves, ShaderStage::Vertex)
                .indirect(wv.indirect)
                .sampled(wv.churn, fs)
                .sampled(wv.shore, fs)
                .sampled(wv.still, fs)
                .sampled(wv.ripples, fs)
                .sampled(wv.foam, fs);
        }
        let pass = terrain.ground_reads(pass, gs);
        let pass = lights.reads(received.sampled_all(pass), fs);
        // The units' shadow from the sun mask, at the pixel of the bed down
        // the sun's ray (`water.frag`'s `unitSunMaskAt`; images 10 and 11,
        // the terrain's decal surface and noise, which the surface does not
        // read). Without shadows those stay, and the shader reads neither.
        let pass = match sun {
            Some(sun) => sun.reads(pass, fs),
            None => pass,
        };
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            if !t.water_drawn() {
                return;
            }
            let mut push = w.surface_push.unwrap_or_else(|| t.push_block());
            if let Some(sun) = sun {
                push.image(10, r.sampled(sun.mask)).image(11, r.sampled(sun.tint));
            }
            if let Some(image) = w.reflection {
                push.image(12, r.sampled(image));
            }
            if let Some((rf, _)) = w.refraction {
                push.image(13, r.sampled(rf.color));
            }
            if let Some(wall) = wall {
                r.bind(wall);
                r.push(&push);
                r.draw(4 * 6, 1);
            }
            r.bind(w.surface);
            r.push(&push);
            match w.waves {
                Some(wv) => r.draw_indirect(wv.indirect, 3 * 4, 1, 0),
                None => r.draw(6, 1),
            }
        }));
        let refraction = refraction.map(|rf| (rf, surface));
        Self {
            surface,
            reflection,
            refraction,
            volume: None,
            targets,
            waves,
            ride: None,
            stirred: false,
            far: glam::Vec2::ZERO,
            surface_push: None,
            volume_drawn: false,
        }
    }

    fn flat_surface<M>(
        g: &mut Graph<M>,
        vertex: &'static [u8],
        reflect: bool,
        refract: bool,
        volume: bool,
        quad: bool,
    ) -> PipelineId {
        match (reflect, refract, volume) {
            (false, false, _) => surface_pipeline(g, "water", vertex, lit!(quad, "water")),
            (true, false, _) => surface_pipeline(g, "water reflect", vertex, lit!(quad, "water_reflect")),
            (false, true, false) => surface_pipeline(g, "water refract", vertex, lit!(quad, "water_refract")),
            (true, true, false) => surface_pipeline(g, "water full", vertex, lit!(quad, "water_full")),
            (false, true, true) => surface_pipeline(g, "water rich refract", vertex, lit!(quad, "water_rich_refract")),
            (true, true, true) => surface_pipeline(g, "water rich full", vertex, lit!(quad, "water_rich_full")),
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
        let pipeline = match self.waves {
            Some(_) => fullscreen(g, "water volume", spirv!("water_volume_waves.frag")),
            None => fullscreen(g, "water volume", spirv!("water_volume.frag")),
        };
        let (gs, fs) = (ShaderStage::Graphics, ShaderStage::Fragment);
        let t = self.targets;
        let mut pass = Pass::raster("water volume")
            .sampled(t.scene, fs)
            .sampled(t.depth, fs)
            .sampled(rf.color, fs)
            .color(output, LoadOp::DontCare)
            .uniform(terrain.frame, gs)
            .uniform(terrain.table, gs);
        if let Some(wv) = self.waves {
            pass = pass.sampled(wv.waves, fs);
        }
        let pass = terrain.ground_reads(pass, gs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (w, t) = get(m);
            // Nothing recorded: the pass is skipped and the post chain
            // reads the scene (`Post::update`).
            if !w.volume_drawn {
                return;
            }
            let mut push = t.push_block();
            push.words[0] = u32::from(t.water_drawn());
            push.image(12, r.sampled(w.targets.scene))
                .image(13, r.sampled(w.targets.depth))
                .image(14, r.sampled(rf.color));
            if let Some((patch, image)) = w.ride {
                patch.push(&mut push);
                push.image(15, image);
            }
            r.bind(pipeline);
            r.push(&push);
            r.draw(3, 1);
        }));
        self.volume = Some((output, pipeline));
        Some(output)
    }

    /// Whether the volume can shade a pixel this frame. `waterEntry`
    /// (`water_volume.glsl`) is 0 where the near plane's point is above the
    /// surface, so with the water drawn the volume shows only when the near
    /// plane's lowest corner is below the highest the surface gets: the
    /// level, plus the waves' bound when they displace it, plus a margin for
    /// the GPU's unprojection.
    pub fn volume_shows(&self, water_drawn: bool, level: f32, view_proj: glam::Mat4) -> bool {
        if self.volume.is_none() || !water_drawn {
            return false;
        }
        let inverse = view_proj.inverse();
        // Reverse-Z: the near plane is at depth 1.
        let lowest = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
            .map(|(x, y)| inverse.project_point3(glam::Vec3::new(x, y, 1.0)).y)
            .into_iter()
            .fold(f32::INFINITY, f32::min);
        let crest = level + if self.waves.is_some() { WAVE_BOUND } else { 0.0 };
        lowest < crest + 0.25
    }
}
