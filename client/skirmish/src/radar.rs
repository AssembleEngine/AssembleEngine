//! The radar dots: a marker for each unit the player has only on radar
//! (`Shown::Blip`). Radar gives a rough place and a side, so the marker is
//! a flat dot the same at any heading, drawn over the scene after
//! everything in it (`radar dots`), its size in pixels within bounds.
//!
//! The sim streams a contact's place off by up to `WOBBLE` metres
//! (`games/skirmish`'s `view.rs`); the vertex shader moves one that this
//! puts on ground in sight, or out of radar's coverage, back over the edge,
//! by the fog of war's field (`vision.rs`).

use crate::feed::{ATTR_PREV_X, ATTR_PREV_Y, ATTR_X, ATTR_Y, Feed, Shown};
use crate::frame::mat;
use crate::program::{TABLE_WORDS, bytes_of};
use crate::settings::Config;
use crate::terrain::{SCENE_FORMAT, Targets};
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// A contact's colour (BT.709), of the sun's white: no side's.
const COLOR: [f32; 3] = [0.55, 0.57, 0.60];

#[repr(C)]
#[derive(Clone, Copy)]
struct Block {
    view_proj: [f32; 16],
    eye: [f32; 4],
    screen: [f32; 4],
    ground: [f32; 4],
    map: [f32; 4],
    color: [f32; 4],
}

pub struct RadarDots {
    pipeline: PipelineId,
    block: BufferId,
    table: BufferId,
    list: BufferId,
    sampler: SamplerId,
    depth: ImageId,
    heights: ImageId,
    field: Option<ImageId>,
    capacity: usize,
    size: (u32, u32),
    dots: Vec<[f32; 4]>,
}

/// The contacts of `feed` at `alpha` between its last two ticks: the place,
/// the ping's phase.
fn contacts(feed: &Feed, alpha: f32, dots: &mut Vec<[f32; 4]>) {
    dots.clear();
    let at = |column: usize, i: usize| f32::from_bits(feed.columns[column][i]);
    for (i, _) in feed.shown.iter().enumerate().filter(|(_, s)| **s == Shown::Blip) {
        let mid = |prev, now| at(prev, i) + (at(now, i) - at(prev, i)) * alpha;
        // Neighbours in rows ping apart (the golden ratio's steps).
        let phase = (feed.entities[i] as u32).wrapping_mul(0x9e37_79b9) as f32 / u32::MAX as f32;
        dots.push([mid(ATTR_PREV_X, ATTR_X), mid(ATTR_PREV_Y, ATTR_Y), phase, 0.0]);
    }
}

impl RadarDots {
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        targets: Targets,
        heights: ImageId,
        field: Option<ImageId>,
        capacity: u32,
        size: (u32, u32),
        get: impl Fn(&mut M) -> &RadarDots + Copy + 'static,
    ) -> Self {
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name: "radar dots",
            vertex: spirv!("radar_dots.vert"),
            fragment: spirv!("radar_dots.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_STRIP,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![ColorTarget::new(SCENE_FORMAT, Blend::Premultiplied)],
            flags: 0,
            extra: Extra::default(),
        });
        let block = g.buffer(
            "radar dots.frame",
            size_of::<Block>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer(
            "radar dots.handles",
            4 * TABLE_WORDS as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let capacity = capacity.max(1) as usize;
        let list = g.buffer(
            "radar dots.list",
            16 * capacity as u64,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let sampler = g.sampler(&Sampler {
            mag: tvk::FILTER_LINEAR,
            min: tvk::FILTER_LINEAR,
            mipmap: tvk::MIPMAP_NEAREST,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        });
        let vs = ShaderStage::Vertex;
        let mut pass = Pass::raster("radar dots")
            .color(targets.scene, LoadOp::Load)
            .sampled(targets.depth, vs)
            .sampled(heights, vs)
            .uniform(block, ShaderStage::Graphics)
            .uniform(table, vs)
            .read(list, vs);
        if let Some(field) = field {
            pass = pass.sampled(field, vs);
        }
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            if s.dots.is_empty() {
                return;
            }
            r.bind(s.pipeline);
            let words = [r.uniform(s.block), r.sampler(s.sampler), r.uniform(s.table), 0];
            r.push_words(0, &words);
            r.draw(4, s.dots.len() as u32);
        }));
        Self {
            pipeline,
            block,
            table,
            list,
            sampler,
            depth: targets.depth,
            heights,
            field,
            capacity,
            size,
            dots: Vec::new(),
        }
    }

    /// This frame's dots. `field`: the fog of war's field is this frame's.
    pub fn update(&mut self, c: &Config, f: &FrameData, feed: &Feed, field: bool, ix: &Indices<'_>, up: &mut Uploads) {
        contacts(feed, f.alpha, &mut self.dots);
        self.dots.truncate(self.capacity);
        if self.dots.is_empty() {
            return;
        }
        let (w, h) = self.size;
        // The projection's y scale: the view turns, it does not stretch.
        let tall = mat(&f.view_proj).row(1).truncate().length();
        let white = c.sun_lux * crate::lighting::exposure(c.ev100) / std::f32::consts::PI;
        let [r, g, b] = c.working.from_709(COLOR);
        let field = self.field.filter(|_| field);
        let per_metre = c.vision.filter(|_| field.is_some());
        let [x, y] = per_metre.map_or([0.0; 2], |[w, h, cell, _]| [1.0 / (w * cell), 1.0 / (h * cell)]);
        let block = Block {
            view_proj: f.view_proj,
            eye: [f.eye[0], f.eye[1], f.eye[2], f.clip[0]],
            screen: [
                w as f32,
                h as f32,
                2.0 / (tall.max(1e-6) * h.max(1) as f32),
                f.lod[1] % 2600.0,
            ],
            ground: [
                c.ground.height_scale,
                c.ground.height_offset,
                1.0 / (c.ground.cells.0 + 1) as f32,
                1.0 / (c.ground.cells.1 + 1) as f32,
            ],
            map: [
                c.ground.cell_size,
                c.ground.water_level.filter(|_| c.water).unwrap_or(f32::MIN),
                x,
                y,
            ],
            color: [r * white, g * white, b * white, 0.0],
        };
        up.write(self.block, 0, bytes_of(&block));
        up.write_pod(self.list, 0, &self.dots);
        let mut table = [ae_render_sdk::abi::table::NO_INDEX; TABLE_WORDS];
        table[0] = ix.sampled(self.depth);
        table[1] = ix.sampled(self.heights);
        // Unread without a field (the block's 0).
        table[2] = ix.sampled(field.unwrap_or(self.heights));
        table[3] = ix.storage_buffer(self.list);
        up.write_pod(self.table, 0, &table);
    }
}
