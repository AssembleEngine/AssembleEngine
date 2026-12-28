//! A save's header and what must match for a world to take it. The body, the
//! guest memory and the host systems' states, is `ae_sim`'s
//! (`runtime::snapshot`).

use crate::runtime::RuntimeConfig;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use xxhash_rust::xxh3::xxh3_128;

/// The first bytes of an image, its format's version the last of them.
pub const MAGIC: &[u8; 8] = b"AESNAP\0\x04";
/// [`MAGIC`], then the checksum of the rest.
pub const PREFIX: usize = 24;
pub const MAX_BYTES: usize = 512 << 20;

/// What a world is made of that its module does not say. The program that
/// makes the runtime knows it (`Runtime::set_origin`).
#[derive(Serialize, Deserialize, Debug, Default, Clone, PartialEq, Eq)]
pub struct Origin {
    /// The engine's build (`ae_version::ENGINE`): an image holds the state
    /// of its host systems.
    pub engine: String,
    /// The content's hash, the map and the host plugins' other settings.
    pub config: BTreeMap<String, String>,
}

/// The first setting of `there` that is not the same `here`, said with
/// where `there` is from ("the save").
pub fn same_config(there: &BTreeMap<String, String>, here: &BTreeMap<String, String>, from: &str) -> Result<()> {
    for (k, v) in there {
        match here.get(k) {
            Some(here) if here == v => {}
            Some(here) => bail!("{k} = {v} in {from}, {here} here"),
            None => bail!("{k} = {v} in {from}, unset here"),
        }
    }
    if let Some(k) = here.keys().find(|k| !there.contains_key(*k)) {
        bail!("{k} is set here but not in {from}");
    }
    Ok(())
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub origin: Origin,
    pub module_hash: u128,
    pub schema_hash: u128,
    pub tick: u64,
    pub params: [u64; 2],
    pub cfg: RuntimeConfig,
    pub digest: u128,
    // Where the runtime keeps things in guest memory. Only `ae_sim` makes
    // and reads these three.
    #[doc(hidden)]
    pub events_at: u32,
    #[doc(hidden)]
    pub scripts: Option<(u32, u32, u32)>,
    #[doc(hidden)]
    pub accessible: usize,
}

impl Header {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        Ok(postcard::take_from_bytes(payload(bytes)?)?.0)
    }

    /// Whether a world of this module, these parameters and this origin is
    /// the one the image is of, and what differs if not.
    pub fn check(&self, module_hash: u128, schema_hash: u128, params: [u64; 2], origin: &Origin) -> Result<()> {
        ensure!(
            self.origin.engine == origin.engine,
            "the save was made with engine {}, this is {}",
            self.origin.engine,
            origin.engine
        );
        ensure!(
            self.module_hash == module_hash,
            "the game module differs (save {:032x}, here {module_hash:032x})",
            self.module_hash
        );
        ensure!(self.schema_hash == schema_hash, "the game schema differs");
        ensure!(
            self.params == params,
            "game parameters {:x?} in the save, {params:x?} here",
            self.params
        );
        same_config(&self.origin.config, &origin.config, "the save")
    }
}

/// What follows the prefix of a whole and undamaged image: the header, then
/// the compressed body.
pub fn payload(bytes: &[u8]) -> Result<&[u8]> {
    ensure!(
        (PREFIX..=MAX_BYTES).contains(&bytes.len()) && &bytes[..8] == MAGIC,
        "invalid snapshot version or length"
    );
    let data = &bytes[PREFIX..];
    ensure!(xxh3_128(data).to_le_bytes() == bytes[8..PREFIX], "damaged snapshot");
    Ok(data)
}

/// Bound file input before allocating space for its contents.
pub fn read_file(path: impl AsRef<std::path::Path>) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= MAX_BYTES, "snapshot exceeds size limit");
    Ok(bytes)
}

/// Publish a complete save, keeping the previous file on write failure.
pub fn write_file(path: impl AsRef<std::path::Path>, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let path = path.as_ref();
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let mut file = std::fs::File::create_new(&name)?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&name, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&name);
    }
    result
}
