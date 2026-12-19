//! `ae-tool model wreck`: a model's wreck or corpse, made from the model
//! (`ae_wreck`), with its levels of detail (`ae_gltf::lod`).
//!
//! ```text
//! ae-tool model wreck list
//! ae-tool model wreck [WORKFLOW] [--recipe FILE.json] [--seed N] [--deform PCT] [--shred PCT]
//!     [--set FIELD=VALUE]... [--preview FILE.ppm] IN.aemodel OUT.aemodel
//! ```
//! The recipe is the workflow's, then the recipe file's fields over it (a
//! JSON object of `ae_wreck::Recipe` fields; its `"workflow"` names the
//! workflow when none is given), then the flags', in the order given.
//! `--deform` and `--shred` are percentages of the surface: deform that much
//! of the model, break off that much of the rest.

use ae_wreck::preview::{self, View};
use ae_wreck::{Recipe, WORKFLOWS};
use anyhow::{Context, Result, bail, ensure};

const USAGE: &str = "usage: ae-tool model wreck list | ae-tool model wreck [WORKFLOW] [--recipe FILE.json] [--seed N] [--deform PCT] [--shred PCT] [--set FIELD=VALUE]... [--preview FILE.ppm] IN.aemodel OUT.aemodel";

/// The side of one picture of `--preview`, in pixels.
const PREVIEW: usize = 640;

pub fn wreck(args: &[String]) -> Result<()> {
    if args.first().is_some_and(|a| a == "list") {
        for (name, what) in WORKFLOWS {
            println!("{name}: {what}");
            println!("  {}", serde_json::to_string(&Recipe::workflow(name)?)?);
        }
        return Ok(());
    }
    let mut words = Vec::new();
    // Field changes, in order: a field and its JSON value or string.
    let mut changes: Vec<(String, String)> = Vec::new();
    let (mut file, mut preview_file) = (None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().with_context(|| format!("{name} needs a value"));
        match a.as_str() {
            "--recipe" => file = Some(value(a)?),
            "--preview" => preview_file = Some(value(a)?),
            "--seed" => changes.push(("seed".into(), value(a)?)),
            "--deform" | "--shred" => {
                let v = value(a)?;
                let pct: f32 = v.parse().with_context(|| format!("{a} {v}"))?;
                ensure!((0.0..=100.0).contains(&pct), "{a} {v}: a percentage, 0 to 100");
                changes.push((a[2..].into(), (pct / 100.0).to_string()));
            }
            "--set" => {
                let v = value(a)?;
                let (field, to) = v.split_once('=').with_context(|| format!("--set {v}: FIELD=VALUE"))?;
                changes.push((field.into(), to.into()));
            }
            _ if a.starts_with("--") => bail!("unknown flag {a}\n{USAGE}"),
            _ => words.push(a.clone()),
        }
    }
    let file: Option<serde_json::Value> = match &file {
        Some(path) => {
            let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
            Some(serde_json::from_str(&text).with_context(|| path.clone())?)
        }
        None => None,
    };
    let (workflow, input, output) = match (words.as_slice(), &file) {
        ([workflow, input, output], _) => (workflow.clone(), input, output),
        ([input, output], Some(file)) => {
            let name = file.get("workflow").and_then(|w| w.as_str());
            (
                name.context("the recipe file names no \"workflow\", and none was given")?
                    .to_string(),
                input,
                output,
            )
        }
        _ => bail!("{USAGE}"),
    };
    ensure!(
        input.ends_with(".aemodel"),
        "{input}: a wreck is made from an .aemodel (convert the glTF first, so its stance and footprint are the model's)"
    );
    let mut recipe = Recipe::workflow(&workflow)?;
    if let Some(mut file) = file {
        file.as_object_mut()
            .context("a recipe file is a JSON object")?
            .remove("workflow");
        recipe = recipe.with(&file)?;
    }
    for (field, to) in &changes {
        recipe = recipe.set(field, to)?;
    }

    let start = std::time::Instant::now();
    let bytes = std::fs::read(input).with_context(|| format!("read {input}"))?;
    let source = ae_model::Model::from_bytes(&bytes).with_context(|| input.clone())?;
    let (mut model, report) = ae_wreck::wreck(&source, &recipe).with_context(|| input.clone())?;
    let rungs = ae_gltf::lod::generate_debris(&mut model);
    model.validate()?;
    let converted = ae_gltf::Converted {
        model,
        warnings: Vec::new(),
        scan: None,
        lod: rungs,
    };
    println!("{workflow}: {}", serde_json::to_string(&recipe)?);
    println!(
        "  pose: {}, {} bones bent, {} cut-out shells removed",
        report.posed.as_deref().unwrap_or("rest"),
        report.bent,
        report.stripped
    );
    println!(
        "  {} parts: {} deformed ({:.1}% of the surface), {} broken off ({:.1}%)",
        report.parts,
        report.deformed,
        report.deformed_share * 100.0,
        report.pieces,
        report.shredded_share * 100.0
    );
    println!(
        "  cuts: {} loops closed, {} chains left open (the surface was open there), {} holes",
        report.closed.loops, report.closed.open, report.holes
    );
    println!(
        "  triangles at level 0: {} from {} ({} before simplifying)",
        report.triangles.1, report.triangles.0, report.unsimplified
    );
    super::print_lod_rungs(&converted);
    let model = converted.model;
    let bytes = model.to_bytes();
    std::fs::write(output, &bytes).with_context(|| format!("write {output}"))?;
    println!(
        "{output}: {} bytes, made in {:.1} ms",
        bytes.len(),
        start.elapsed().as_secs_f64() * 1e3
    );
    if let Some(path) = preview_file {
        // The source and the wreck in one frame: the source's box, widened
        // for what the wreck spreads over the ground.
        let (lo, hi) = (source.bounds.min, source.bounds.max);
        let reach = 0.25 * (0..3).map(|k| (hi[k] - lo[k]) * (hi[k] - lo[k])).sum::<f32>().sqrt();
        let frame = ae_model::Bounds {
            min: [lo[0] - reach, lo[1], lo[2] - reach],
            max: [hi[0] + reach, hi[1], hi[2] + reach],
        };
        let mut rgb = vec![0u8; 2 * PREVIEW * PREVIEW * 3];
        for (i, m) in [&source, &model].into_iter().enumerate() {
            let tile = preview::render(m, &frame, View::default(), PREVIEW, PREVIEW);
            for y in 0..PREVIEW {
                let to = (y * 2 + i) * PREVIEW * 3;
                rgb[to..to + PREVIEW * 3].copy_from_slice(&tile[y * PREVIEW * 3..(y + 1) * PREVIEW * 3]);
            }
        }
        std::fs::write(&path, preview::ppm(&rgb, 2 * PREVIEW, PREVIEW)).with_context(|| format!("write {path}"))?;
        println!("{path}: the source and the wreck, drawn on the CPU (shape and stains, no textures)");
    }
    super::model_info(output)
}
