//! `--model [CLASS=]FILE`: unit classes drawn with a model (M11,
//! `ae_render::models`). A model is also the sim's animation model of its
//! file's lower-case stem (`Fox.glb` is model `fox`): units whose `Anim`
//! names it are posed from their channels (`poser.rs`).
//!
//! FILE is an engine model (`.aemodel`); `ae-tool model convert` makes one
//! from a glTF. The client does not link the converter (its image decoders and
//! the C++ Basis transcoder).

use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;

pub use ae_model::Model;

/// A class's model (`None`: every class but the observer's blips), and
/// its name as the sim's animation model.
#[derive(Clone, Debug)]
pub struct ClassModel {
    pub class: Option<u32>,
    pub name: String,
    pub model: Arc<Model>,
}

/// `--model [CLASS=]FILE`.
pub fn parse_arg(text: &str) -> Result<ClassModel> {
    let (class, file) = match text.split_once('=') {
        Some((c, f)) if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) => {
            (Some(c.parse().context("--model CLASS=FILE")?), f)
        }
        _ => (None, text),
    };
    let model = load(Path::new(file))?;
    let name = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .context("model file name")?
        .to_ascii_lowercase();
    eprintln!(
        "model {name} ({file}): {} vertices, {} joints, {} clip(s){}{}",
        model.vertices.len(),
        model.joints.len(),
        model.clips.len(),
        clip_names(&model),
        match model.lights.len() {
            0 => String::new(),
            n => format!(", {n} light(s)"),
        }
    );
    Ok(ClassModel {
        class,
        name,
        model: Arc::new(model),
    })
}

/// Of these models as the sim gets them, by name; `None` for none.
pub fn hash(models: &[ClassModel]) -> Option<u128> {
    let mut bytes = Vec::new();
    for m in models {
        let model = m.model.to_bytes();
        for part in [m.name.as_bytes(), &model] {
            bytes.extend((part.len() as u64).to_le_bytes());
            bytes.extend(part);
        }
    }
    (!models.is_empty()).then(|| ae_replay::hash(&bytes))
}

fn clip_names(model: &Model) -> String {
    if model.clips.is_empty() {
        return String::new();
    }
    let names: Vec<String> = model
        .clips
        .iter()
        .enumerate()
        .map(|(k, c)| format!("{} {}", k + 1, c.name))
        .collect();
    format!(" ({})", names.join(", "))
}

/// Read an engine model.
pub fn load(file: &Path) -> Result<Model> {
    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "aemodel" => {}
        "glb" | "gltf" => bail!(
            "{0} is a glTF: convert it first (`ae-tool model convert {0} {1}`) and name the .aemodel",
            file.display(),
            file.with_extension("aemodel").display()
        ),
        _ => bail!("{}: expected a .aemodel file", file.display()),
    }
    let bytes = std::fs::read(file).with_context(|| format!("read {}", file.display()))?;
    let mut model = Model::from_bytes(&bytes).with_context(|| format!("{}", file.display()))?;
    // A wreck's textures are in the model it was, a path in the content: the
    // folder above the file that has it.
    let content = file.canonicalize()?;
    model.fetch_textures(|name| {
        let found = content.ancestors().map(|d| d.join(name)).find(|p| p.is_file());
        let found = found.with_context(|| format!("{}: no {name} in the folders above it", file.display()))?;
        std::fs::read(&found).with_context(|| format!("read {}", found.display()))
    })?;
    Ok(model)
}

/// Content model `name` (`models/<name>.aemodel`, with its rig file
/// beside it) in `vfs` for each of `classes`, or nothing if
/// the content has no such model.
pub fn from_content(vfs: &ae_vfs::Vfs, name: &str, classes: &[u32]) -> Result<Vec<ClassModel>> {
    let file = format!("models/{name}.aemodel");
    if !vfs.exists(&file) {
        return Ok(Vec::new());
    }
    let model = Arc::new(Model::from_bytes(&vfs.read(&file)?).with_context(|| file.clone())?);
    Ok(classes
        .iter()
        .map(|&c| ClassModel {
            class: Some(c),
            name: name.to_string(),
            model: model.clone(),
        })
        .collect())
}

/// `UnitsSetup::models` for `classes` classes: each class's model, the
/// last `--model` naming it winning; a model without a class goes to
/// every class but `blip`. Classes past `classes` are left out (the caller
/// refuses them).
pub fn per_class(models: &[ClassModel], classes: usize, blip: Option<usize>) -> Vec<Option<Arc<Model>>> {
    assign(models, classes, blip)
        .into_iter()
        .map(|m| m.map(|m| m.model.clone()))
        .collect()
}

/// As [`per_class`], each class's model name.
pub fn names_per_class(models: &[ClassModel], classes: usize, blip: Option<usize>) -> Vec<Option<String>> {
    assign(models, classes, blip)
        .into_iter()
        .map(|m| m.map(|m| m.name.clone()))
        .collect()
}

fn assign(models: &[ClassModel], classes: usize, blip: Option<usize>) -> Vec<Option<&ClassModel>> {
    let mut out = vec![None; if models.is_empty() { 0 } else { classes }];
    for m in models {
        match m.class {
            Some(c) => {
                if let Some(slot) = out.get_mut(c as usize) {
                    *slot = Some(m);
                }
            }
            None => {
                for (c, slot) in out.iter_mut().enumerate() {
                    if Some(c) != blip {
                        *slot = Some(m);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        let a = Arc::new(Model::default());
        let b = Arc::new(Model::default());
        let given = [
            ClassModel {
                class: None,
                name: "a".into(),
                model: a.clone(),
            },
            ClassModel {
                class: Some(1),
                name: "b".into(),
                model: b.clone(),
            },
        ];
        let per = per_class(&given, 4, Some(3));
        assert!(
            Arc::ptr_eq(per[0].as_ref().unwrap(), &a)
                && Arc::ptr_eq(per[1].as_ref().unwrap(), &b)
                && per[2].is_some()
                && per[3].is_none()
        );
        assert_eq!(
            names_per_class(&given, 4, Some(3)),
            [Some("a".to_string()), Some("b".into()), Some("a".into()), None]
        );
        assert!(per_class(&[], 4, None).is_empty());
    }
}
