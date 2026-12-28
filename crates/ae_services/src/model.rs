//! The model service: the content's models as read-only data for sim
//! modules (docs/animation.md §4). It has no systems: it publishes names
//! (`ae_abi::lookup`: each model's clips and bones, scope the model's id)
//! and answers queries (`ae_abi::query::MODEL_*`): a model's shape, its
//! clips' durations, a bone's chain of rest locals to the root, its rest
//! TRS, and a clip's track and keys. All are pure functions of the content,
//! the same on every peer.
//!
//! The sim never samples clips: `ae-sdk`'s animation keeps clip layers as
//! synced state and evaluates only custom bones and rest locals
//! (`ae_sdk::anim`, `ae_sdk::aim::bone_world`). Keys are served for an
//! on-demand sampler a game may add.

use ae_abi::{lookup, name_id, name_id_from, query};
use ae_model::Model;
use ae_model::api::{self, Name, Op};
use ae_sim::host::{HostDecl, HostInit, HostPlugin, HostSystem};
use ae_sim::schema::Schema;
use anyhow::{Context as _, Result, bail, ensure};
use std::collections::BTreeMap;
use std::sync::Arc;

pub use ae_model::api::affine_rows;

#[derive(Clone, Default)]
pub struct ModelPlugin {
    /// By model id (`name_id` of the name).
    models: Arc<BTreeMap<u64, (String, Arc<Model>)>>,
}

impl ModelPlugin {
    /// The content's models by name.
    pub fn new(models: impl IntoIterator<Item = (String, Model)>) -> Self {
        let models = models
            .into_iter()
            .map(|(name, m)| (name_id(&name), (name, Arc::new(m))))
            .collect();
        Self {
            models: Arc::new(models),
        }
    }

    /// Models already loaded (shared with a renderer), by name.
    pub fn shared(models: impl IntoIterator<Item = (String, Arc<Model>)>) -> Self {
        let models = models
            .into_iter()
            .map(|(name, m)| (name_id(&name), (name, m)))
            .collect();
        Self {
            models: Arc::new(models),
        }
    }

    /// The content's models: every `models/*.aemodel` (`models/stan.aemodel`
    /// is model `stan`), but not those in folders of it (the props', which
    /// only the client draws); none without any.
    pub fn from_content(vfs: &ae_vfs::Vfs) -> Result<Self> {
        let mut models = Vec::new();
        for f in vfs.list("models", "aemodel")? {
            let name = f.trim_start_matches("models/").trim_end_matches(".aemodel").to_string();
            if name.contains('/') {
                continue;
            }
            let model = Model::from_bytes(&vfs.read(&f)?).with_context(|| format!("model {f}"))?;
            models.push((name, model));
        }
        Ok(Self::new(models))
    }

    pub fn model(&self, id: u64) -> Option<&Arc<Model>> {
        self.models.get(&id).map(|(_, m)| m)
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}

impl HostPlugin for ModelPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        Vec::new()
    }

    fn check(&self, name: &str, _schema: &Schema) -> Result<()> {
        bail!("the model service has no system `{name}`")
    }

    fn instantiate(&self, _init: &HostInit, _schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        ensure!(names.is_empty(), "the model service has no systems: {names:?}");
        Ok(Vec::new())
    }

    fn names(&self) -> Vec<(u64, u64, u32)> {
        let mut out = Vec::new();
        for (&model, (_, m)) in self.models.iter() {
            for (kind, name, number) in api::names(m) {
                let prefix = match kind {
                    Name::Clip => lookup::CLIP,
                    Name::Bone => lookup::BONE,
                };
                out.push((model, name_id_from(name_id(prefix), name), number));
            }
        }
        out
    }

    fn queries(&self) -> Vec<u64> {
        [
            query::MODEL_INFO,
            query::MODEL_CLIP,
            query::MODEL_CHAIN,
            query::MODEL_BONE,
            query::MODEL_TRACK,
        ]
        .map(name_id)
        .to_vec()
    }

    fn query(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        let op = [
            (query::MODEL_INFO, Op::Info),
            (query::MODEL_CLIP, Op::Clip),
            (query::MODEL_CHAIN, Op::Chain),
            (query::MODEL_BONE, Op::Bone),
            (query::MODEL_TRACK, Op::Track),
        ]
        .into_iter()
        .find(|(name, _)| name_id(name) == op)
        .map(|(_, op)| op)
        .with_context(|| format!("query {op:#x} is not the model service's"))?;
        match self.model(api::model_id(input)?) {
            Some(m) => api::query(m, op, input, out),
            None => Ok(0),
        }
    }
}
