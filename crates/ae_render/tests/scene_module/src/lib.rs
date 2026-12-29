//! The render contract's test scene (version 6): a compute pass counts
//! frames into a State buffer, an idle pass records nothing (and is
//! skipped), a raster pass paints a Transient image from an Upload uniform
//! and the counter, and a copy writes the display.
//!
//! Settings: `threshold=N` (the count that turns green on, default 3),
//! `red=0|1`.
//!
//! It also reads the render world when the host attached one: the sum of
//! component `0x20` (a `u32`) over R's rows goes into the upload's second
//! word (0 without a world, as the shader expects). With the engine's worker
//! the sum is the worker's; the fourth word says whose (1: `update`'s own,
//! 2: the worker's).

use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk, world};
use std::cell::Cell;
use std::sync::Mutex;

struct Test {
    params: BufferId,
    counter: BufferId,
    scene: ImageId,
    count: PipelineId,
    paint: PipelineId,
    copy: PipelineId,
    sampler: SamplerId,
    threshold: u32,
    red: f32,
}

impl SceneModule for Test {
    fn declare(env: &Env, g: &mut Graph<Self>, _previous: Option<Self>) -> Option<Self> {
        let (w, h) = (env.width, env.height);
        let params = g.buffer("test.params", 16, vk::BUFFER_UNIFORM, Class::Upload);
        let counter = g.buffer("test.counter", 16, vk::BUFFER_STORAGE, Class::State);
        let scene = g.image(
            "test.scene",
            ImageSpec::color_2d(
                vk::FORMAT_R16G16B16A16_SFLOAT,
                w,
                h,
                vk::USAGE_SAMPLED | vk::USAGE_COLOR_ATTACHMENT,
            ),
            Class::Transient,
        );
        let display = g.image(DISPLAY_NAME, display_spec(w, h), Class::Transient);
        let count = g.pipeline(&Pipeline::Compute {
            name: "count",
            code: spirv!("count.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let raster = |g: &mut Graph<Self>, name: &'static str, fragment: &'static [u8]| {
            g.pipeline(&Pipeline::Graphics {
                name,
                vertex: spirv!("fullscreen.vert"),
                fragment,
                topology: ae_render_sdk::abi::table::vk::TOPOLOGY_TRIANGLE_LIST,
                polygon: 0,
                cull: 0,
                depth: None,
                colors: vec![ColorTarget::new(vk::FORMAT_R16G16B16A16_SFLOAT, Blend::Off)],
                flags: 0,
                extra: Extra::default(),
            })
        };
        let paint = raster(g, "paint", spirv!("paint.frag"));
        let copy = raster(g, "copy", spirv!("copy.frag"));
        let sampler = g.sampler(&Sampler::nearest(ae_render_sdk::abi::table::vk::ADDRESS_CLAMP_TO_EDGE));
        g.add_pass(
            Pass::compute("count")
                .read_write(counter, ShaderStage::Compute)
                .executes(|m: &mut Test, r| {
                    r.bind(m.count);
                    let words = [r.storage_buffer(m.counter)];
                    r.push_words(0, &words);
                    r.dispatch(1, 1, 1);
                }),
        );
        // Writes the counter (so it is kept) but records nothing: skipped.
        g.add_pass(Pass::compute("idle").read_write(counter, ShaderStage::Compute));
        g.add_pass(
            Pass::raster("paint")
                .color_clear(scene, [0.0, 0.0, 0.0, 1.0])
                .uniform(params, ShaderStage::Fragment)
                .read(counter, ShaderStage::Fragment)
                .executes(|m: &mut Test, r| {
                    r.bind(m.paint);
                    let words = [r.uniform(m.params), r.storage_buffer(m.counter), m.threshold];
                    r.push_words(0, &words);
                    r.draw(3, 1);
                }),
        );
        g.add_pass(
            Pass::raster("tonemap")
                .sampled(scene, ShaderStage::Fragment)
                .color(display, LoadOp::DontCare)
                .executes(|m: &mut Test, r| {
                    r.bind(m.copy);
                    let mut push = Push::default();
                    push.image(0, r.sampled(m.scene)).sampler(0, r.sampler(m.sampler));
                    r.push(&push);
                    r.draw(3, 1);
                }),
        );
        Some(Test {
            params,
            counter,
            scene,
            count,
            paint,
            copy,
            sampler,
            threshold: env.setting_or("threshold", 3),
            red: env.setting_or("red", 1.0),
        })
    }

    fn update(&mut self, _frame: &FrameData, _ix: &Indices<'_>, uploads: &mut Uploads) {
        let (mut sum, mut by) = (0u32, 1.0);
        if let Some(frame) = world::acquire() {
            // What the worker made of this very frame, else the same here.
            let made = SUMS[world::store()].lock().unwrap().filter(|m| m.0 == frame.tick);
            world::go_on(made.is_some());
            (sum, by) = made.map_or_else(|| (add(), 1.0), |m| (m.1, 2.0));
            CALLS.with(|c| assert_eq!(c.get(), 0, "the worker's thread locals are its own"));
        }
        uploads.write_pod(self.params, 0, &[self.red, sum as f32, 0.0, by]);
    }
}

/// Per store of the render world: the tick, and the worker's sum of it.
static SUMS: [Mutex<Option<(u64, u32)>>; world::STORES] = [const { Mutex::new(None) }; world::STORES];

thread_local! {
    static CALLS: Cell<u32> = const { Cell::new(0) };
}

fn add() -> u32 {
    let mut rows: Vec<u32> = Vec::new();
    for chunk in world::Query::new(&[0x20]).chunks() {
        rows.extend(unsafe { chunk.column::<u32>(0) });
    }
    rows.iter().sum()
}

/// The worker's part: component `0x20`'s sum (a panic at 13).
fn ahead(tick: u64, _observer: u32) {
    CALLS.with(|c| c.set(c.get() + 1));
    let sum = add();
    assert_ne!(sum, 13, "unlucky");
    *SUMS[world::store()].lock().unwrap() = Some((tick, sum));
}

ae_render_sdk::scene_module!(Test);
ae_render_sdk::scene_ahead!(ahead);
