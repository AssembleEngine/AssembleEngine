//! A contact sheet: a model, then its wreck by each workflow, four to a
//! row, drawn on the CPU (`ae_wreck::preview`).
//!
//! ```text
//! cargo run -p ae_wreck --example sheet -- MODEL.aemodel OUT.ppm [--seed N] [--size PIXELS] [--set FIELD=VALUE]... [WORKFLOW...]
//! ```
//! Without workflows, all of them. `--set` changes a field of every
//! workflow's recipe.

use ae_model::{Bounds, Model};
use ae_wreck::preview::{self, View};
use ae_wreck::{Recipe, WORKFLOWS, wreck};
use anyhow::{Context, Result, bail};

fn main() -> Result<()> {
    let mut files = Vec::new();
    let (mut seed, mut size) = (1u64, 384usize);
    let mut changes: Vec<(String, String)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().context("--seed needs a number")?.parse()?,
            "--size" => size = args.next().context("--size needs a number")?.parse()?,
            "--set" => {
                let change = args.next().context("--set needs FIELD=VALUE")?;
                let (field, value) = change.split_once('=').context("--set FIELD=VALUE")?;
                changes.push((field.to_string(), value.to_string()));
            }
            _ => files.push(a),
        }
    }
    let [input, output, names @ ..] = files.as_slice() else {
        bail!("usage: sheet MODEL.aemodel OUT.ppm [--seed N] [--size PIXELS] [--set FIELD=VALUE]... [WORKFLOW...]");
    };
    let names: Vec<&str> = if names.is_empty() {
        WORKFLOWS.iter().map(|w| w.0).collect()
    } else {
        names.iter().map(String::as_str).collect()
    };
    let source = Model::from_bytes(&std::fs::read(input).with_context(|| input.clone())?)?;
    let mut models = vec![source.clone()];
    for name in &names {
        let mut recipe = Recipe {
            seed,
            ..Recipe::workflow(name)?
        };
        for (field, value) in &changes {
            recipe = recipe.set(field, value)?;
        }
        let (model, report) = wreck(&source, &recipe)?;
        println!("{name}: {report:?}");
        models.push(model);
    }
    // One frame for all, so sizes compare: the source's box, widened for
    // what a wreck spreads over the ground.
    let (lo, hi) = (glam::Vec3::from(source.bounds.min), glam::Vec3::from(source.bounds.max));
    let reach = (hi - lo).length() * 0.25;
    let frame = Bounds {
        min: (lo - glam::Vec3::new(reach, 0.0, reach)).to_array(),
        max: (hi + glam::Vec3::new(reach, 0.0, reach)).to_array(),
    };
    let columns = models.len().min(4);
    let rows = models.len().div_ceil(columns);
    let mut sheet = vec![0u8; columns * rows * size * size * 3];
    for (i, model) in models.iter().enumerate() {
        let tile = preview::render(model, &frame, View::default(), size, size);
        let (column, row) = (i % columns, i / columns);
        for y in 0..size {
            let to = ((row * size + y) * columns + column) * size * 3;
            sheet[to..to + size * 3].copy_from_slice(&tile[y * size * 3..(y + 1) * size * 3]);
        }
    }
    std::fs::write(output, preview::ppm(&sheet, columns * size, rows * size)).with_context(|| output.clone())?;
    Ok(())
}
