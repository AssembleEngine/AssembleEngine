//! `ae-tool model wreck`: a model's wreck or corpse, made from the model
//! (`ae_wreck`), with its levels of detail (`ae_gltf::lod`).
//!
//! ```text
//! ae-tool model wreck list
//! ae-tool model wreck SUBJECT --degree 0..1 [--living LIVING.aemodel] [--content DIR] [--error SHARE] [--centre] ... IN.aemodel OUT.aemodel
//! ae-tool model wreck [WORKFLOW] [--recipe FILE.json] [--seed N] [--deform PCT] [--shred PCT]
//!     [--set FIELD=VALUE]... [--preview FILE.ppm] IN.aemodel OUT.aemodel
//! ```
//! The recipe is the workflow's, then the recipe file's fields over it (a
//! JSON object of `ae_wreck::Recipe` fields; its `"workflow"` names the
//! workflow when none is given), then the flags', in the order given.
//! `--deform` and `--shred` are percentages of the surface: deform that much
//! of the model, break off that much of the rest.
//!
//! With `--degree` the recipe is that for a thing of its kind (`ae_wreck::SUBJECTS`:
//! `robot`, `rock`, ..) wrecked so far, and the other flags change it as they
//! do a workflow.
//!
//! `IN` may be a wreck, for one that is wrecked again. `--living` then names the
//! model it was: the limits are shares of its triangles, and what was done
//! to it once is not done again (`Recipe::again`).
//!
//! With `--content` (the folder of the content the models are in) the wreck's
//! textures are not written again: its file names the living model's
//! (`Model::borrow_textures`), as `ae-client` reads it from the content.
//!
//! With `--centre` the wreck's middle is put over the origin, and where it was is
//! printed: a unit's death takes it off its place.
//!
//! With `--error` the finest levels are left out for a coarser one whose surface is
//! on average (RMS) within this share of a footprint of theirs: the flat faces
//! of many cuts are in many triangles that show nothing.

use ae_wreck::preview::{self, View};
use ae_wreck::{Recipe, SUBJECTS, WORKFLOWS};
use anyhow::{Context, Result, bail, ensure};

const USAGE: &str = "usage: ae-tool model wreck list | ae-tool model wreck [WORKFLOW | SUBJECT --degree 0..1] [--living LIVING.aemodel] [--content DIR] [--error SHARE] [--centre] [--recipe FILE.json] [--seed N] [--deform PCT] [--shred PCT] [--set FIELD=VALUE]... [--preview FILE.ppm] IN.aemodel OUT.aemodel";

/// The side of one picture of `--preview`, in pixels.
const PREVIEW: usize = 640;

pub fn wreck(args: &[String]) -> Result<()> {
    if args.first().is_some_and(|a| a == "list") {
        for (name, what) in WORKFLOWS {
            println!("{name}: {what}");
            println!("  {}", serde_json::to_string(&Recipe::workflow(name)?)?);
        }
        println!("by --degree, from 0 (worn, whole) to 1:");
        for (name, what) in SUBJECTS {
            println!("  {name}: {what}");
        }
        return Ok(());
    }
    let mut words = Vec::new();
    // Field changes, in order: a field and its JSON value or string.
    let mut changes: Vec<(String, String)> = Vec::new();
    let (mut file, mut preview_file) = (None, None);
    let (mut degree, mut living, mut content) = (None, None, None);
    let (mut error, mut centre) = (0.0f32, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().with_context(|| format!("{name} needs a value"));
        match a.as_str() {
            "--recipe" => file = Some(value(a)?),
            "--degree" => degree = Some(value(a)?.parse::<f32>().context("--degree")?),
            "--content" => content = Some(value(a)?),
            "--centre" => centre = true,
            "--error" => error = value(a)?.parse().context("--error")?,
            "--living" => living = Some(value(a)?),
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
    let mut recipe = match degree {
        Some(degree) => Recipe::degree(&workflow, degree)?,
        None => Recipe::workflow(&workflow)?,
    };
    if let Some(path) = &living {
        let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
        let living = ae_model::Model::from_bytes(&bytes).with_context(|| path.clone())?;
        recipe = recipe.again((living.indices.len() / 3) as u32);
    }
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
    if centre {
        let [x, z] = ae_wreck::centre(&mut model)?;
        println!("  centred: its middle was at [{x:.2}, {z:.2}] footprints");
    }
    if let Some(content) = &content {
        let whose = living.as_ref().unwrap_or(input);
        let path = std::fs::canonicalize(whose).with_context(|| whose.clone())?;
        let name = path
            .strip_prefix(std::fs::canonicalize(content).with_context(|| content.clone())?)
            .with_context(|| format!("{whose} is not in {content}"))?;
        let of = ae_model::Model::from_bytes(&std::fs::read(&path)?)?;
        let name = name.to_str().context("the model's path")?.replace('\\', "/");
        println!("  {} textures left to {name}", model.borrow_textures(&of, &name));
    }
    let rungs = ae_gltf::lod::generate_debris(&mut model);
    let within = error * model.footprint();
    let kept = rungs.iter().filter_map(|r| r.level.as_ref());
    let first = kept.take_while(|l| l.full.rms <= within).count();
    model.start_at(first);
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
        "  its lowest point in the pose: {:.3} footprints under its origin",
        report.keel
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
    if first > 0 {
        println!("  of these, level {first} is the file's level 0");
    }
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
