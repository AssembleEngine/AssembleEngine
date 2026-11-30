//! A scene module's frame graph without a GPU: declared, checked, the
//! engine's tail appended, baked and written as `.dot` (the golden test and
//! `ae-tool render-graph`). The engine's inputs keep the module's
//! placeholders; the plan is the one the client bakes for the same target
//! and settings.

use super::{GamePass, ModuleScene, Output, OutputSpec, Placeholders, Tail};
use crate::module::{DeclareTarget, engine};
use ae_framegraph::{BakeOptions, FrameGraph, bake, dot};
use anyhow::{Context as _, Result};

/// What to declare: the module, its target and settings, and the tail.
pub struct Describe<'a> {
    pub wasm: &'a [u8],
    pub target: DeclareTarget,
    /// The `key=value` lines the module reads (as `GameInputs::settings`
    /// writes them).
    pub settings: &'a str,
    pub output: Output,
    /// The tail composites a UI (its passes and stencil mask).
    pub ui: bool,
    /// Frames in flight.
    pub frames: u32,
}

/// The declared graph with the engine's tail.
pub fn graph(d: &Describe<'_>) -> Result<FrameGraph<GamePass>> {
    let mut scene = ModuleScene::load(&engine(), d.wasm).context("load the scene module")?;
    let mut t = d.target;
    if d.output == Output::Readback {
        t.flags |= ae_render_abi::module::DECLARE_READBACK;
    }
    let spec = OutputSpec {
        encoding: t.encoding,
        levels: t.levels,
        working: t.working,
        gamut: t.gamut,
    };
    let format = match d.output {
        Output::Present => t.color_format,
        Output::Readback => t.encoding.readback_format(),
    };
    let mut tail = Tail::described(d.output, spec, format, d.ui);
    let declaration = scene.describe(&t, d.settings, d.frames, &Placeholders, &mut tail)?;
    Ok(declaration.graph)
}

/// The baked plan as `.dot`, with each resource's bindless indices.
pub fn dot(d: &Describe<'_>) -> Result<String> {
    let graph = graph(d)?;
    let baked = bake(&graph, BakeOptions::default()).map_err(|e| anyhow::anyhow!("bake: {e:?}"))?;
    let indices = crate::bindless::graph_indices(&graph, &baked);
    Ok(dot::to_dot_with_indices(&graph, &baked, &indices))
}
