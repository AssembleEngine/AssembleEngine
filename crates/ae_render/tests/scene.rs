//! The render contract (version 6) on the GPU, with the tiny test module in
//! `tests/scene_module`: State survives frames, Upload reaches the shader,
//! a pass that records nothing is skipped, the tail encodes the display and
//! reads it back. Ignored by default (needs a Vulkan 1.3 GPU and the
//! validation layer): `cargo test -p ae_render --test scene -- --ignored --test-threads=1`.

use ae_framegraph::BakeOptions;
use ae_render::bindless::Bindless;
use ae_render::colorspace::{Gamut, WorkingSpace};
use ae_render::device::{GpuDevice, GpuInstance};
use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::executor::ExecutorConfig;
use ae_render::scene::{EngineSide, NoAssets, NoInputs, Output, OutputSpec, SceneApp, Tail};
use ae_render::thread::{Headless, RenderApp, TargetInfo};
use ae_render_abi::module::FrameData;
use anyhow::Result;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

fn gpu() -> Arc<GpuDevice> {
    let instance = Arc::new(GpuInstance::new(&[], Some(true)).expect("Vulkan instance"));
    assert!(instance.validation, "these tests need VK_LAYER_KHRONOS_validation");
    Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"))
}

fn module() -> Vec<u8> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/scene_module");
    ae_render::module::build_crate(&dir, "ae_render_scene_test").expect("build the test scene module")
}

/// No engine inputs; the settings are the test's.
struct Inputs(String);

impl ae_render::scene::EngineInputs for Inputs {
    fn desc(&self, name: &str) -> Option<ae_framegraph::ResourceDesc> {
        NoInputs.desc(name)
    }
    fn binding(&self, name: &str, slot: usize) -> Option<ae_render::executor::Binding> {
        NoInputs.binding(name, slot)
    }
    fn indices(&self, name: &str) -> [u32; 4] {
        NoInputs.indices(name)
    }
}

impl EngineSide for Inputs {
    fn settings(&self) -> String {
        self.0.clone()
    }
    fn prepare(&mut self, _: &Arc<GpuDevice>, _: &mut Bindless, _: usize, _: vk::Extent2D) -> Result<FrameData> {
        Ok(FrameData::default())
    }
}

const EXTENT: vk::Extent2D = vk::Extent2D { width: 64, height: 32 };

fn app(settings: &str) -> SceneApp {
    let spec = OutputSpec {
        encoding: OutputEncoding::Sdr,
        levels: DisplayLevels::FLAT,
        working: WorkingSpace::Bt709,
        gamut: Gamut::Bt709,
    };
    SceneApp::new(
        module(),
        Tail::new(Output::Readback, spec),
        Box::new(Inputs(settings.into())),
        Box::new(NoAssets),
    )
}

fn headless(gpu: &Arc<GpuDevice>, app: &mut SceneApp) -> Headless<ae_render::scene::GamePass> {
    let target = TargetInfo {
        extent: EXTENT,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    Headless::new(gpu, app, target, config).unwrap()
}

fn pixel(frame: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = 4 * (y * EXTENT.width + x) as usize;
    frame[at..at + 4].try_into().unwrap()
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_scene_module_keeps_state_reads_uploads_and_skips_idle_passes() {
    let gpu = gpu();
    let mut app = app("threshold=3");
    let mut h = headless(&gpu, &mut app);
    // Frame 1: the counter is 1, below the threshold: red only.
    h.frames(&mut app, 1).unwrap();
    h.wait().unwrap();
    let first = app.readback().unwrap();
    assert_eq!(pixel(&first, 10, 10), [255, 0, 0, 255]);
    let stats = h.stats();
    assert!(stats.skipped_passes >= 1, "the idle pass is skipped: {stats:?}");
    // Two frames in flight: per-slot copies would each count to 2 by frame
    // 4. One kept copy counts to 4.
    h.frames(&mut app, 3).unwrap();
    h.wait().unwrap();
    let fourth = app.readback().unwrap();
    assert_eq!(pixel(&fourth, 10, 10), [255, 255, 0, 255]);
    assert_eq!(pixel(&fourth, 63, 31), [255, 255, 0, 255]);
    drop(h);
    RenderApp::destroy(&mut app, &gpu);
    let counters = &gpu.instance.counters;
    assert_eq!(
        (counters.errors(), counters.warnings()),
        (0, 0),
        "validation messages (see stderr)"
    );
}

/// While the client step has the scene stand still, its last picture stays and
/// the module does not run; another number draws it once more, as does another
/// size; then it goes on from where it stood. Without a module there is only
/// the UI, over black.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_scene_that_stands_still_keeps_its_picture_and_goes_on() {
    use ae_render::scene::{ClientStep, ModuleUi};
    use std::sync::Mutex;
    struct Step(Arc<Mutex<Option<u64>>>);
    impl ClientStep for Step {
        fn step(&mut self, _: &mut ModuleUi<'_>, _: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
            None
        }
        fn still(&self) -> Option<u64> {
            *self.0.lock().unwrap()
        }
    }
    const RED: [u8; 4] = [255, 0, 0, 255];
    const YELLOW: [u8; 4] = [255, 255, 0, 255];
    let gpu = gpu();
    let still = Arc::new(Mutex::new(None));
    let theirs = still.clone();
    // Yellow from the module's sixth frame on.
    let mut app = app("threshold=6").with_client(Box::new(move || Ok(Box::new(Step(theirs)) as Box<dyn ClientStep>)));
    let mut h = headless(&gpu, &mut app);
    let shows = |h: &mut Headless<_>, app: &mut SceneApp, frames: usize, colour: [u8; 4], what: &str| {
        h.frames(app, frames).unwrap();
        h.wait().unwrap();
        let picture = app.readback().unwrap();
        assert_eq!(pixel(&picture, 10, 10), colour, "{what}");
        assert_eq!(picture[picture.len() - 4..], colour, "{what}: its last pixel");
        (h.stats().bakes, picture.len())
    };
    shows(&mut h, &mut app, 1, RED, "the first frame");
    *still.lock().unwrap() = Some(1);
    // This frame hears of it (2), the next keeps the picture (3).
    let bakes = shows(&mut h, &mut app, 3, RED, "kept");
    assert_eq!(
        shows(&mut h, &mut app, 20, RED, "the module does not run"),
        bakes,
        "one graph"
    );
    // Another picture: a still frame hears of it, and the module's fourth
    // frame is kept. Another size: its fifth.
    *still.lock().unwrap() = Some(2);
    shows(&mut h, &mut app, 20, RED, "one more frame of the module");
    let larger = vk::Extent2D { width: 96, height: 40 };
    h.resize(larger);
    let (bakes, size) = shows(&mut h, &mut app, 20, RED, "one more frame, of the new size");
    assert_eq!(size, 96 * 40 * 4);
    assert_eq!(shows(&mut h, &mut app, 20, RED, "and no more of them").0, bakes);
    *still.lock().unwrap() = None;
    // A still frame hears of it; then the module's sixth.
    shows(&mut h, &mut app, 2, YELLOW, "it goes on");
    shows(&mut h, &mut app, 10, YELLOW, "and on");
    drop(h);
    RenderApp::destroy(&mut app, &gpu);

    let spec = app.tail.spec;
    let mut app = SceneApp::ui_only(Tail::new(Output::Readback, spec));
    let mut h = headless(&gpu, &mut app);
    h.frames(&mut app, 3).unwrap();
    h.wait().unwrap();
    assert_eq!(pixel(&app.readback().unwrap(), 10, 10), [0, 0, 0, 255], "no scene");
    h.resize(larger);
    h.frames(&mut app, 3).unwrap();
    h.wait().unwrap();
    assert_eq!(app.readback().unwrap().len(), 96 * 40 * 4);
    drop(h);
    RenderApp::destroy(&mut app, &gpu);
    let counters = &gpu.instance.counters;
    assert_eq!(
        (counters.errors(), counters.warnings()),
        (0, 0),
        "validation messages (see stderr)"
    );
}

/// Not a GPU test: the module reads the render world the host attached, in
/// its own memory, through `ae-render-sdk`'s `world` (its `update` sums
/// component `0x20` into the upload's second word).
#[test]
fn the_scene_module_reads_the_render_world() -> Result<()> {
    use ae_render::module::{DeclareTarget, SceneWasm, engine};
    use ae_store::ComponentId;
    use ae_store::render::RenderComponent;
    let mut m = SceneWasm::load(&engine(), &module())?;
    let target = DeclareTarget {
        width: EXTENT.width,
        height: EXTENT.height,
        color_format: vk::Format::R8G8B8A8_SRGB,
        flags: 0,
        encoding: OutputEncoding::Sdr,
        levels: DisplayLevels::FLAT,
        working: WorkingSpace::Bt709,
        gamut: Gamut::Bt709,
    };
    m.declare(&target, "", 2)?.expect("the module declares");
    let data = FrameData {
        width: EXTENT.width,
        height: EXTENT.height,
        ..FrameData::default()
    };
    let second = |m: &mut SceneWasm| -> Result<Vec<f32>> {
        Ok(m.frame(&data)?
            .uploads
            .iter()
            .filter(|(_, bytes)| bytes.len() == 16)
            .map(|(_, bytes)| f32::from_le_bytes(bytes[4..8].try_into().unwrap()))
            .collect())
    };
    assert_eq!(second(&mut m)?, [0.0], "no world yet");
    let hp = RenderComponent {
        name: "Hp".into(),
        id: 0x20,
        size: 4,
        align: 4,
    };
    let mut writer = m.attach_render_world(&[hp], Default::default())?;
    let mut frame = writer.begin();
    for e in 1..=100u64 {
        frame.push(e, &[(ComponentId(0x20), &(e as u32).to_le_bytes())])?;
    }
    frame.publish(1);
    assert_eq!(second(&mut m)?, [5050.0], "the sum of R's rows");
    Ok(())
}

/// Not a GPU test: a second instance of the module, on a thread of its own,
/// works on each frame of the render world before the module's `frame` takes
/// it, over many frames with both using the heap at once; it stops with the
/// world and the module; and its trap is the next frame's error.
#[test]
fn a_worker_works_on_each_frame_before_the_module_takes_it() -> Result<()> {
    use ae_render::module::{DeclareTarget, SceneWasm, engine};
    use ae_store::ComponentId;
    use ae_store::render::{RenderComponent, Writer};
    use std::time::{Duration, Instant};
    let mut m = SceneWasm::load(&engine(), &module())?;
    let target = DeclareTarget {
        width: EXTENT.width,
        height: EXTENT.height,
        color_format: vk::Format::R8G8B8A8_SRGB,
        flags: 0,
        encoding: OutputEncoding::Sdr,
        levels: DisplayLevels::FLAT,
        working: WorkingSpace::Bt709,
        gamut: Gamut::Bt709,
    };
    m.declare(&target, "", 2)?.expect("the module declares");
    let data = FrameData {
        width: EXTENT.width,
        height: EXTENT.height,
        ..FrameData::default()
    };
    let hp = || {
        [RenderComponent {
            name: "Hp".into(),
            id: 0x20,
            size: 4,
            align: 4,
        }]
    };
    let put = |w: &mut Writer, tick: u64, rows: u64, value: u32| -> Result<()> {
        let mut frame = w.begin();
        for e in 1..=rows {
            frame.push(e, &[(ComponentId(0x20), &value.to_le_bytes())])?;
        }
        frame.publish(tick);
        Ok(())
    };
    // The sum and who made it.
    let drawn = |m: &mut SceneWasm| -> Result<[f32; 2]> {
        let frame = m.frame(&data)?;
        let (_, b) = frame.uploads.iter().find(|(_, b)| b.len() == 16).expect("the params");
        Ok([4, 12].map(|at| f32::from_le_bytes(b[at..at + 4].try_into().unwrap())))
    };
    let until = |m: &mut SceneWasm, want: [f32; 2]| -> Result<()> {
        let started = Instant::now();
        loop {
            let got = drawn(m)?;
            if got == want {
                return Ok(());
            }
            anyhow::ensure!(started.elapsed() < Duration::from_secs(10), "{got:?}, not {want:?}");
        }
    };
    assert!(!m.start_worker()?, "no world to work on");
    let mut writer = m.attach_render_world(&hp(), Default::default())?;
    put(&mut writer, 1, 100, 1)?;
    assert_eq!(drawn(&mut m)?, [100.0, 1.0], "no worker: the module's own sum");
    assert!(m.start_worker()?);
    assert!(m.start_worker()?, "started already");
    for tick in 2..=500u64 {
        put(&mut writer, tick, 300, tick as u32)?;
        if tick % 7 == 0 {
            until(&mut m, [300.0 * tick as f32, 2.0])?;
        } else {
            let [_, by] = drawn(&mut m)?;
            assert!(tick < 8 || by == 2.0, "tick {tick}: all it draws now is the worker's");
        }
    }
    // A new world stops the worker; one is started for it again.
    let mut writer = m.attach_render_world(&hp(), Default::default())?;
    put(&mut writer, 1, 5, 1)?;
    assert_eq!(drawn(&mut m)?, [5.0, 1.0]);
    assert!(m.start_worker()?);
    put(&mut writer, 2, 6, 1)?;
    until(&mut m, [6.0, 2.0])?;
    put(&mut writer, 3, 13, 1)?;
    let error = loop {
        if let Err(e) = m.frame(&data) {
            break format!("{e:#}");
        }
    };
    assert!(
        error.contains("unlucky") && error.contains("ae_render_ahead"),
        "{error}"
    );
    Ok(())
}
