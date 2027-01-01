//! Content file system.
//!
//! Content paths are relative, `/`-separated (`units/tank.json`). A [`Vfs`]
//! is a stack of mounts; a later mount overrides an earlier one file by
//! file, so a mod can replace single files of a game. A mount is a
//! directory or a zip archive ([`zip`]); both look the same from above.
//! A clone of a [`Vfs`] shares its archives: one mapping of each, whose
//! files are read in place. Open a package once and clone what it is
//! mounted in.
//!
//! A package is a directory or an archive with a `manifest.json` at its
//! root ([`Manifest`]: name, version, kind, the packages it depends on).
//! [`Library`] finds packages in directories and resolves one with its
//! dependencies into a mount order (dependencies first, so a package
//! overrides what it builds on). The manifest itself is package metadata:
//! it is not a content file and not part of the content hash.
//!
//! [`Vfs::content_hash`] hashes synced files (path and bytes, in path order).
//! The `ui/`, `client/` and `audio/` namespaces are client content. Replay and lockstep headers carry
//! the synced hash so clients can detect different gameplay content.

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

pub mod zip;

pub use bytes;
pub use zip::Archive;

/// A package's metadata file, at its root.
pub const MANIFEST: &str = "manifest.json";
/// The HUD's documents, styles, images and fonts: client-only content,
/// excluded from the synced hash.
pub const UI_PREFIX: &str = "ui/";
/// A game's client module (its HUD and scene, one WASM) lives under this
/// prefix; client-only, so it is excluded from the synced hash too.
pub const CLIENT_PREFIX: &str = "client/";
/// A game's sounds and its sound table: client-only, so tuning them does
/// not change the synced hash.
pub const AUDIO_PREFIX: &str = "audio/";
/// A game's decal textures (its scars, `decals/scars`): client-only, as its
/// sounds are.
pub const DECALS_PREFIX: &str = "decals/";
/// A game's pictures for its particles: client-only, as its decals are.
pub const PARTICLES_PREFIX: &str = "particles/";
/// The engine's version. `ae-tool pack` writes it into a package that holds
/// WASM modules ([`Manifest::engine`]).
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Path used by the packer when adding a game's client module.
pub const DEFAULT_CLIENT_MODULE: &str = "client/module.wasm";
/// The same of its menu's.
pub const DEFAULT_MENU_MODULE: &str = "client/menu.wasm";

#[derive(Clone, Debug)]
enum Mount {
    Dir(PathBuf),
    Archive(Archive),
}

impl Mount {
    /// The directory or archive file at `path`.
    fn open(path: &Path) -> Result<Self> {
        Ok(if path.is_dir() {
            Self::Dir(path.into())
        } else {
            Self::Archive(Archive::open(path)?)
        })
    }

    fn read(&self, path: &str, limit: usize) -> Option<Result<Bytes>> {
        match self {
            Mount::Dir(dir) => {
                let file = dir.join(path);
                file.is_file().then(|| {
                    let read = || -> Result<Bytes> {
                        if limit == usize::MAX {
                            return Ok(std::fs::read(&file)?.into());
                        }
                        let mut bytes = Vec::new();
                        std::fs::File::open(&file)?
                            .take((limit as u64).saturating_add(1))
                            .read_to_end(&mut bytes)?;
                        ensure!(bytes.len() <= limit, "file exceeds the {limit}-byte limit");
                        Ok(bytes.into())
                    };
                    read().with_context(|| format!("read {}", file.display()))
                })
            }
            Mount::Archive(a) => a.read_limited(path, limit),
        }
    }

    fn has(&self, path: &str) -> bool {
        match self {
            Mount::Dir(dir) => dir.join(path).is_file(),
            Mount::Archive(a) => a.contains(path),
        }
    }

    fn walk(&self, f: &mut dyn FnMut(String)) -> Result<()> {
        match self {
            Mount::Dir(dir) => walk(dir, dir, f),
            Mount::Archive(a) => {
                a.paths().for_each(|p| f(p.to_owned()));
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Vfs {
    mounts: Vec<Mount>,
}

/// A content path: relative, `/`-separated, no `..`, no empty parts.
fn check_path(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty() && !path.starts_with('/') && !path.contains('\\'),
        "content path {path:?} must be relative with `/` separators"
    );
    ensure!(
        path.split('/').all(|p| !p.is_empty() && p != "." && p != ".."),
        "content path {path:?} has an empty, `.` or `..` part"
    );
    Ok(())
}

/// Validate a package-relative path in the client-only `ui/` namespace.
pub fn check_ui_path(path: &str) -> Result<()> {
    check_path(path)?;
    ensure!(
        path.starts_with(UI_PREFIX) && !path.chars().any(char::is_control),
        "UI path {:?} must be inside ui/",
        path.escape_debug().to_string()
    );
    Ok(())
}

/// Validate a package-relative path in the client-only `audio/` namespace.
pub fn check_audio_path(path: &str) -> Result<()> {
    check_path(path)?;
    ensure!(
        path.starts_with(AUDIO_PREFIX) && !path.chars().any(char::is_control),
        "audio path {:?} must be inside audio/",
        path.escape_debug().to_string()
    );
    Ok(())
}

/// Validate a package-relative path to a game's client module, or its menu's
/// (`client/*.wasm`).
pub fn check_client_module_path(path: &str) -> Result<()> {
    check_path(path)?;
    ensure!(
        path.starts_with(CLIENT_PREFIX) && path.ends_with(".wasm") && !path.chars().any(char::is_control),
        "client module path {:?} must be a client/*.wasm path",
        path.escape_debug().to_string()
    );
    Ok(())
}

impl Vfs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount a directory on top of the existing mounts.
    pub fn mount_dir(&mut self, dir: impl Into<PathBuf>) -> Result<&mut Self> {
        let dir = dir.into();
        ensure!(dir.is_dir(), "{} is not a directory", dir.display());
        self.mounts.push(Mount::Dir(dir));
        Ok(self)
    }

    /// Mount a zip archive on top of the existing mounts.
    pub fn mount_archive(&mut self, file: impl AsRef<Path>) -> Result<&mut Self> {
        self.mounts.push(Mount::Archive(Archive::open(file.as_ref())?));
        Ok(self)
    }

    /// Mount an archive that is open already.
    pub fn mount_opened(&mut self, archive: Archive) -> &mut Self {
        self.mounts.push(Mount::Archive(archive));
        self
    }

    /// Mount a directory or an archive file.
    pub fn mount(&mut self, path: impl AsRef<Path>) -> Result<&mut Self> {
        self.mounts.push(Mount::open(path.as_ref())?);
        Ok(self)
    }

    /// Mount `packages` in order (as [`Library::resolve`] gives them), each
    /// as it was opened.
    pub fn mount_packages(&mut self, packages: &[Package]) -> &mut Self {
        self.mounts.extend(packages.iter().map(|p| p.mount.clone()));
        self
    }

    /// How many mounts there are.
    pub fn len(&self) -> usize {
        self.mounts.len()
    }

    /// Nothing is mounted.
    pub fn is_empty(&self) -> bool {
        self.mounts.is_empty()
    }

    /// The bytes of `path` from the topmost mount that has it: a slice of
    /// the archive if it is stored in one.
    pub fn read(&self, path: &str) -> Result<Bytes> {
        self.read_limited(path, usize::MAX)
    }

    /// Read a file with a bound on its uncompressed size.
    pub fn read_limited(&self, path: &str, limit: usize) -> Result<Bytes> {
        check_path(path)?;
        ensure!(path != MANIFEST, "{MANIFEST} is package metadata, not content");
        for m in self.mounts.iter().rev() {
            if let Some(r) = m.read(path, limit) {
                return r;
            }
        }
        bail!("no content file {path:?} in {} mount(s)", self.mounts.len())
    }

    pub fn read_string(&self, path: &str) -> Result<String> {
        String::from_utf8(self.read(path)?.into()).with_context(|| format!("{path} is not UTF-8"))
    }

    pub fn exists(&self, path: &str) -> bool {
        check_path(path).is_ok() && path != MANIFEST && self.mounts.iter().any(|m| m.has(path))
    }

    /// Every visible file path, sorted.
    pub fn files(&self) -> Result<Vec<String>> {
        let mut all = BTreeMap::new();
        for (i, m) in self.mounts.iter().enumerate() {
            m.walk(&mut |p| {
                if p != MANIFEST {
                    all.insert(p, i);
                }
            })?;
        }
        Ok(all.into_keys().collect())
    }

    /// Every visible file under directory `dir`, at any depth, sorted (none:
    /// there is no such directory).
    pub fn under(&self, dir: &str) -> Result<Vec<String>> {
        check_path(dir)?;
        let mut files = self.files()?;
        files.retain(|p| p.strip_prefix(dir).is_some_and(|rest| rest.starts_with('/')));
        Ok(files)
    }

    /// Files under `prefix` (a directory path, `""` for all) with
    /// extension `ext`, sorted.
    pub fn list(&self, prefix: &str, ext: &str) -> Result<Vec<String>> {
        Ok(self
            .files()?
            .into_iter()
            .filter(|p| (prefix.is_empty() || p.starts_with(&format!("{prefix}/"))) && p.ends_with(&format!(".{ext}")))
            .collect())
    }

    /// xxh3-128 over visible synced files, excluding the client-only UI,
    /// client module, audio, decal and particle namespaces.
    pub fn content_hash(&self) -> Result<u128> {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        for p in self.files()? {
            if [UI_PREFIX, CLIENT_PREFIX, AUDIO_PREFIX, DECALS_PREFIX, PARTICLES_PREFIX]
                .iter()
                .any(|client| p.starts_with(client))
            {
                continue;
            }
            let bytes = self.read(&p)?;
            h.update(&(p.len() as u64).to_le_bytes());
            h.update(p.as_bytes());
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
        Ok(h.digest128())
    }
}

fn walk(root: &Path, dir: &Path, f: &mut dyn FnMut(String)) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if path.is_dir() {
            walk(root, &path, f)?;
        } else if path.is_file() {
            let rel = path.strip_prefix(root).unwrap();
            let parts: Vec<String> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            f(parts.join("/"));
        }
    }
    Ok(())
}

/// Every file of a directory, by content path (for packing it).
pub fn dir_files(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut paths = Vec::new();
    walk(dir, dir, &mut |p| paths.push(p))?;
    paths
        .into_iter()
        .map(|p| {
            Ok((
                p.clone(),
                std::fs::read(dir.join(&p)).with_context(|| format!("read {p}"))?,
            ))
        })
        .collect()
}

/// A package's `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Letters, digits, `-` and `_`.
    pub name: String,
    pub version: String,
    /// `game`, `map`, `mod` or `library`.
    pub kind: String,
    /// Package names, each optionally `name@version` (that exact version).
    #[serde(default)]
    pub depends: Vec<String>,
    /// The game's client module, a `client/*.wasm` path: its HUD (with
    /// the documents under `ui/`) and its scene renderer, one WASM
    /// (`--client-module` overrides it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_module: Option<String>,
    /// The game's menu module, a `client/*.wasm` path: the UI of its start
    /// menu and of the one in a match, over the same documents
    /// (`--menu-module` overrides it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub menu_module: Option<String>,
    /// The engine version ([`ENGINE_VERSION`]) the package's WASM modules
    /// were built for, written by `ae-tool pack`. The interfaces between a
    /// module and the engine change between versions, so only that version
    /// runs them ([`Package::check_engine`]). None in a source directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

pub const KINDS: [&str; 4] = ["game", "map", "mod", "library"];

impl Manifest {
    pub fn parse(text: &str) -> Result<Self> {
        let m: Manifest = serde_json::from_str(text).context("manifest.json")?;
        let ok = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
        };
        ensure!(
            ok(&m.name) && !m.name.contains('.'),
            "package name {:?}: letters, digits, `-` and `_`",
            m.name
        );
        ensure!(ok(&m.version), "package {} version {:?}", m.name, m.version);
        ensure!(
            KINDS.contains(&m.kind.as_str()),
            "package {} kind {:?} (one of {KINDS:?})",
            m.name,
            m.kind
        );
        for entry in [&m.client_module, &m.menu_module].into_iter().flatten() {
            ensure!(m.kind == "game", "only game packages may declare a client module");
            check_client_module_path(entry)?;
        }
        for d in &m.depends {
            let (n, v) = d.split_once('@').unwrap_or((d, "x"));
            ensure!(ok(n) && ok(v), "package {} depends on {d:?}", m.name);
        }
        Ok(m)
    }
}

/// A package found by [`Library::scan`] or opened with [`Package::open`].
#[derive(Clone, Debug)]
pub struct Package {
    pub manifest: Manifest,
    /// Its directory or archive file.
    pub source: PathBuf,
    /// `source`, opened.
    mount: Mount,
}

impl Package {
    /// The package at `source` (a directory or an archive with a manifest).
    pub fn open(source: impl Into<PathBuf>) -> Result<Self> {
        let source = source.into();
        let mount = Mount::open(&source)?;
        let text = mount
            .read(MANIFEST, usize::MAX)
            .with_context(|| format!("{} has no {MANIFEST}", source.display()))??;
        let text = std::str::from_utf8(&text).with_context(|| format!("{MANIFEST} of {}", source.display()))?;
        Ok(Self {
            manifest: Manifest::parse(text).with_context(|| format!("package {}", source.display()))?,
            source,
            mount,
        })
    }

    /// The archive it is, unless it is a directory.
    pub fn archive(&self) -> Option<&Archive> {
        match &self.mount {
            Mount::Dir(_) => None,
            Mount::Archive(a) => Some(a),
        }
    }

    /// Refuse a package whose modules were built for another engine version.
    pub fn check_engine(&self) -> Result<()> {
        if let Some(engine) = &self.manifest.engine {
            ensure!(
                engine == ENGINE_VERSION,
                "{} was made for engine {engine}; this is engine {ENGINE_VERSION}",
                self.source.display()
            );
        }
        Ok(())
    }
}

/// Packages by name (and version), from directories of packages.
#[derive(Clone, Debug, Default)]
pub struct Library {
    packages: BTreeMap<(String, String), Package>,
}

impl Library {
    /// Every package directly inside `dirs`: subdirectories with a
    /// manifest and zip files (any extension) with one. Other entries are
    /// skipped; a package name and version found twice is an error.
    pub fn scan(dirs: &[impl AsRef<Path>]) -> Result<Self> {
        let mut lib = Self::default();
        for d in dirs {
            let d = d.as_ref();
            let mut entries: Vec<_> = std::fs::read_dir(d)
                .with_context(|| format!("read {}", d.display()))?
                .collect::<Result<_, _>>()?;
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let path = e.path();
                let is_package = if path.is_dir() {
                    path.join(MANIFEST).is_file()
                } else {
                    std::fs::File::open(&path)
                        .ok()
                        .and_then(|mut f| {
                            let mut sig = [0u8; 4];
                            std::io::Read::read_exact(&mut f, &mut sig)
                                .ok()
                                .map(|()| sig == *b"PK\x03\x04")
                        })
                        .unwrap_or(false)
                };
                if is_package {
                    lib.add(Package::open(path)?)?;
                }
            }
        }
        Ok(lib)
    }

    /// Those of `dirs`, and of the `engine`'s own ones they have not.
    fn with_engine(dirs: &[impl AsRef<Path>], engine: &[impl AsRef<Path>]) -> Result<Self> {
        let mut lib = Self::scan(dirs)?;
        for (key, package) in Self::scan(engine)?.packages {
            lib.packages.entry(key).or_insert(package);
        }
        Ok(lib)
    }

    pub fn add(&mut self, p: Package) -> Result<()> {
        let key = (p.manifest.name.clone(), p.manifest.version.clone());
        if let Some(old) = self.packages.get(&key) {
            bail!(
                "package {}@{} twice: {} and {}",
                key.0,
                key.1,
                old.source.display(),
                p.source.display()
            );
        }
        self.packages.insert(key, p);
        Ok(())
    }

    /// `name` or `name@version`: that version, or the only version there is.
    pub fn get(&self, spec: &str) -> Result<&Package> {
        let (name, version) = match spec.split_once('@') {
            Some((n, v)) => (n, Some(v)),
            None => (spec, None),
        };
        let found: Vec<&Package> = self
            .packages
            .values()
            .filter(|p| p.manifest.name == name && version.is_none_or(|v| p.manifest.version == v))
            .collect();
        match found[..] {
            [p] => Ok(p),
            [] => bail!(
                "no package {spec} (have: {})",
                self.packages
                    .keys()
                    .map(|(n, v)| format!("{n}@{v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            _ => bail!(
                "package {name} in several versions ({}): name one",
                found
                    .iter()
                    .map(|p| p.manifest.version.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    /// `spec` and everything it depends on, dependencies first (each once,
    /// in the order the manifests list them); a cycle is an error.
    pub fn resolve(&self, spec: &str) -> Result<Vec<Package>> {
        fn visit(lib: &Library, spec: &str, path: &mut Vec<String>, out: &mut Vec<Package>) -> Result<()> {
            let p = lib.get(spec).with_context(|| {
                if let Some(by) = path.last() {
                    format!("needed by {by}")
                } else {
                    "the package to run".into()
                }
            })?;
            let id = format!("{}@{}", p.manifest.name, p.manifest.version);
            ensure!(!path.contains(&id), "dependency cycle: {} -> {id}", path.join(" -> "));
            if out.iter().any(|o| o.manifest.name == p.manifest.name) {
                ensure!(
                    out.iter().any(|o| o.manifest == p.manifest),
                    "package {} needed in two versions",
                    p.manifest.name
                );
                return Ok(());
            }
            path.push(id);
            for d in &p.manifest.depends {
                visit(lib, d, path, out)?;
            }
            path.pop();
            out.push(p.clone());
            Ok(())
        }
        let mut out = Vec::new();
        visit(self, spec, &mut Vec::new(), &mut out)?;
        Ok(out)
    }
}

/// `package` and everything it depends on, dependencies first, found in the
/// libraries `dirs`, else among the `engine`'s own packages.
pub fn with_dependencies(
    dirs: &[impl AsRef<Path>],
    engine: &[impl AsRef<Path>],
    package: Package,
) -> Result<Vec<Package>> {
    if package.manifest.depends.is_empty() {
        return Ok(vec![package]);
    }
    let mut lib = Library::with_engine(dirs, engine)?;
    // (Another of its name and version may be in `dirs`: this one is meant.)
    let spec = format!("{}@{}", package.manifest.name, package.manifest.version);
    lib.packages.insert(
        (package.manifest.name.clone(), package.manifest.version.clone()),
        package,
    );
    lib.resolve(&spec)
}

/// The packages `specs` name (package paths, or `name[@version]` found in
/// the libraries `dirs`, else among the `engine`'s own packages), each after
/// its dependencies, each once; one
/// name in two versions is an error, and so is a package made for another
/// engine version ([`Package::check_engine`]).
pub fn resolve_specs(dirs: &[impl AsRef<Path>], engine: &[impl AsRef<Path>], specs: &[String]) -> Result<Vec<Package>> {
    let mut lib = Library::with_engine(dirs, engine)?;
    let mut out: Vec<Package> = Vec::new();
    for spec in specs {
        let name = if Path::new(spec).exists() {
            let p = Package::open(spec)?;
            let name = format!("{}@{}", p.manifest.name, p.manifest.version);
            if lib.get(&name).is_err() {
                lib.add(p)?;
            }
            name
        } else {
            spec.clone()
        };
        for p in lib.resolve(&name)? {
            p.check_engine()?;
            match out.iter().find(|o| o.manifest.name == p.manifest.name) {
                Some(o) => ensure!(
                    o.manifest.version == p.manifest.version,
                    "package {} in versions {} and {}",
                    p.manifest.name,
                    o.manifest.version,
                    p.manifest.version
                ),
                None => out.push(p),
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ae-vfs-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for (p, text) in files {
            let f = d.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, text).unwrap();
        }
        d
    }

    #[test]
    fn later_mounts_override_and_the_hash_follows_content() {
        let base = dir(
            "base",
            &[
                ("units/tank.json", "base tank"),
                ("units/scout.json", "scout"),
                ("maps/a.txt", "map"),
            ],
        );
        let moded = dir("mod", &[("units/tank.json", "mod tank")]);
        let mut v = Vfs::new();
        v.mount_dir(&base).unwrap();
        let h0 = v.content_hash().unwrap();
        assert_eq!(
            v.files().unwrap(),
            ["maps/a.txt", "units/scout.json", "units/tank.json"]
        );
        v.mount_dir(&moded).unwrap();
        assert_eq!(v.read_string("units/tank.json").unwrap(), "mod tank");
        assert_eq!(v.read_string("units/scout.json").unwrap(), "scout");
        // Under a directory, not one whose name only begins the same.
        assert_eq!(v.under("units").unwrap(), v.list("units", "json").unwrap());
        assert_eq!(v.under("unit").unwrap(), [""; 0]);
        assert!(v.under("../units").is_err());
        assert_eq!(
            v.list("units", "json").unwrap(),
            ["units/scout.json", "units/tank.json"]
        );
        assert_ne!(v.content_hash().unwrap(), h0, "an override changes the hash");
        let mut again = Vfs::new();
        again.mount_dir(&base).unwrap();
        assert_eq!(again.content_hash().unwrap(), h0, "same files, same hash");
        for bad in ["/etc/passwd", "../x", "a//b", "a\\b", ""] {
            assert!(v.read(bad).is_err(), "{bad}");
        }
        assert!(v.read("units/none.json").is_err());
        for d in [base, moded] {
            std::fs::remove_dir_all(d).ok();
        }
    }

    /// A game's client module is a `client/*.wasm` path of a game package,
    /// and like the UI it is client-only: it does not change the synced hash.
    #[test]
    fn a_game_client_module_is_checked_and_excluded_from_the_synced_hash() -> Result<()> {
        let manifest = r#"{"name":"sample","version":"1","kind":"game","client_module":"client/scene.wasm"}"#;
        let base = dir("game-client", &[(MANIFEST, manifest), ("module.wasm", "sim")]);
        let game = Package::open(&base)?;
        let entry = game.manifest.client_module.as_deref().unwrap();
        let mut v = Vfs::new();
        v.mount(&base)?;
        let hash = v.content_hash()?;
        std::fs::create_dir_all(base.join("client"))?;
        std::fs::write(base.join(entry), "scene")?;
        assert_eq!(v.read(entry)?, "scene");
        assert_eq!(v.content_hash()?, hash);
        for wrong in [
            manifest.replace(r#""game""#, r#""map""#),
            manifest.replace("client/scene.wasm", "client/../module.wasm"),
            manifest.replace("client/scene.wasm", "scene.wasm"),
            manifest.replace("client/scene.wasm", "client/scene.json"),
            manifest.replace("client/scene.wasm", "ui/scene.wasm"),
            manifest.replace(r#""client_module""#, r#""menu_module":"menu.wasm","client_module""#),
        ] {
            assert!(Manifest::parse(&wrong).is_err(), "{wrong}");
        }
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    fn ui_files_are_bounded_and_excluded_from_the_synced_hash() -> Result<()> {
        let manifest = r#"{"name":"sample","version":"1","kind":"game"}"#;
        let base = dir("game-ui", &[(MANIFEST, manifest), ("module.wasm", "sim")]);
        let entry = "ui/hud.rml";
        let mut v = Vfs::new();
        v.mount(&base)?;
        let hash = v.content_hash()?;

        std::fs::create_dir_all(base.join("ui"))?;
        std::fs::write(base.join(entry), "widget")?;
        assert_eq!(v.read_limited(entry, 6)?, "widget");
        assert!(v.read_limited(entry, 5).is_err());
        assert_eq!(v.content_hash()?, hash);

        let archive = base.with_extension("aegame");
        let mut files = dir_files(&base)?;
        files.insert(entry.into(), vec![0; 1024]);
        std::fs::write(&archive, zip::write(&files)?)?;
        let mut packed = Vfs::new();
        packed.mount(&archive)?;
        assert!(packed.read_limited(entry, 6).is_err());
        assert_eq!(packed.content_hash()?, hash);

        // The old UI entry point is not a manifest key.
        assert!(Manifest::parse(r#"{"name":"s","version":"1","kind":"game","ui_module":"ui/m.wasm"}"#).is_err());
        for bad in [
            "ui/../module.wasm",
            "defs/unit.json",
            "ui/a\nb.rml",
            "/ui/x.rml",
            "ui//x.rml",
        ] {
            assert!(check_ui_path(bad).is_err(), "{bad}");
        }
        check_ui_path("ui/images/icon.png")?;

        std::fs::remove_dir_all(base)?;
        drop(packed); // Windows removes no mapped file.
        std::fs::remove_file(archive)?;
        Ok(())
    }

    /// Sounds and their table are the client's: they do not change the
    /// synced hash, in a directory or an archive.
    #[test]
    fn audio_files_are_excluded_from_the_synced_hash() -> Result<()> {
        let manifest = r#"{"name":"sample","version":"1","kind":"game"}"#;
        let base = dir("game-audio", &[(MANIFEST, manifest), ("data/effects.json", "{}")]);
        let mut v = Vfs::new();
        v.mount(&base)?;
        let hash = v.content_hash()?;
        std::fs::create_dir_all(base.join("audio"))?;
        std::fs::write(base.join("audio/click.wav"), "RIFF")?;
        std::fs::write(base.join("audio/sounds.json"), "{}")?;
        assert_eq!(v.read("audio/click.wav")?, "RIFF");
        assert_eq!(v.content_hash()?, hash);
        // A file outside it still counts.
        std::fs::write(base.join("data/click.wav"), "RIFF")?;
        assert_ne!(v.content_hash()?, hash);
        std::fs::remove_file(base.join("data/click.wav"))?;

        let archive = base.with_extension("aegame");
        std::fs::write(&archive, zip::write(&dir_files(&base)?)?)?;
        let mut packed = Vfs::new();
        packed.mount(&archive)?;
        assert_eq!(packed.read("audio/click.wav")?, "RIFF");
        assert_eq!(packed.content_hash()?, hash);

        for bad in [
            "audio/../data/x.wav",
            "data/x.wav",
            "audio/a\nb.wav",
            "/audio/x.wav",
            "audio//x.wav",
            "audio",
        ] {
            assert!(check_audio_path(bad).is_err(), "{bad}");
        }
        check_audio_path("audio/ui/click.wav")?;
        std::fs::remove_dir_all(base)?;
        drop(packed); // Windows removes no mapped file.
        std::fs::remove_file(archive)?;
        Ok(())
    }

    /// Decal textures and the particles' pictures are the client's too.
    #[test]
    fn decals_are_excluded_from_the_synced_hash() -> Result<()> {
        let base = dir("game-decals", &[("data/effects.json", "{}")]);
        let mut v = Vfs::new();
        v.mount(&base)?;
        let hash = v.content_hash()?;
        std::fs::create_dir_all(base.join("decals/scars"))?;
        std::fs::write(base.join("decals/scars/scar1.tga"), "TGA")?;
        assert_eq!(v.read("decals/scars/scar1.tga")?, "TGA");
        std::fs::create_dir_all(base.join("particles"))?;
        std::fs::write(base.join("particles/glow.ktx2"), "KTX")?;
        assert_eq!(v.content_hash()?, hash);
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    /// A package made for another engine version is refused by name; one
    /// made for this version, or with no version (a source directory), runs.
    #[test]
    fn a_package_for_another_engine_is_refused() -> Result<()> {
        let of = |engine: &str| format!(r#"{{"name":"sample","version":"1","kind":"game"{engine}}}"#);
        let resolve = |name: &str, engine: &str| {
            let base = dir(name, &[(MANIFEST, &of(engine))]);
            let r = resolve_specs(&[] as &[&Path], &[] as &[&Path], &[base.to_string_lossy().into_owned()]);
            std::fs::remove_dir_all(base).unwrap();
            r
        };
        resolve("engine-none", "")?;
        resolve("engine-this", &format!(r#","engine":"{ENGINE_VERSION}""#))?;
        let e = format!("{:#}", resolve("engine-other", r#","engine":"0.0.0""#).unwrap_err());
        assert!(
            e.contains("made for engine 0.0.0") && e.contains(&format!("this is engine {ENGINE_VERSION}")),
            "{e}"
        );
        Ok(())
    }

    fn manifest(name: &str, kind: &str, depends: &[&str]) -> String {
        format!("{{\"name\": \"{name}\", \"version\": \"1\", \"kind\": \"{kind}\", \"depends\": {depends:?}}}")
    }

    #[test]
    fn archives_mount_like_directories() {
        let base = dir(
            "arc-base",
            &[("units/tank.json", "base tank"), ("units/scout.json", "scout")],
        );
        let mut files = BTreeMap::new();
        files.insert("units/tank.json".to_string(), b"zip tank".to_vec());
        files.insert(MANIFEST.to_string(), manifest("tanks", "mod", &[]).into_bytes());
        let zip = base.with_extension("aepkg");
        std::fs::write(&zip, zip::write(&files).unwrap()).unwrap();
        let mut v = Vfs::new();
        v.mount(&base).unwrap().mount(&zip).unwrap();
        assert_eq!(v.read_string("units/tank.json").unwrap(), "zip tank");
        assert_eq!(
            v.files().unwrap(),
            ["units/scout.json", "units/tank.json"],
            "the manifest is not content"
        );
        assert!(v.read(MANIFEST).is_err() && !v.exists(MANIFEST));
        // An archive of a directory hashes like the directory.
        let mut packed = Vfs::new();
        let z2 = base.with_extension("zip");
        std::fs::write(&z2, zip::write(&dir_files(&base).unwrap()).unwrap()).unwrap();
        packed.mount(&z2).unwrap();
        let mut plain = Vfs::new();
        plain.mount(&base).unwrap();
        assert_eq!(packed.content_hash().unwrap(), plain.content_hash().unwrap());
        drop((v, packed)); // Windows removes no mapped file.
        for p in [zip, z2] {
            std::fs::remove_file(p).ok();
        }
        std::fs::remove_dir_all(base).ok();
    }

    #[test]
    fn libraries_resolve_dependencies_first() {
        let root = std::env::temp_dir().join(format!("ae-vfs-{}-lib", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pkg = |name: &str, kind: &str, deps: &[&str], file: &str| {
            let d = root.join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(MANIFEST), manifest(name, kind, deps)).unwrap();
            std::fs::write(d.join("who.txt"), file).unwrap();
        };
        pkg("core", "library", &[], "core");
        pkg("game", "game", &["core"], "game");
        pkg("map", "map", &["core"], "map");
        pkg("match", "mod", &["game", "map@1"], "match");
        pkg("loop_a", "mod", &["loop_b"], "a");
        pkg("loop_b", "mod", &["loop_a"], "b");
        pkg("broken", "mod", &["nowhere"], "x");
        // Not a package: no manifest.
        std::fs::create_dir_all(root.join("stray")).unwrap();
        let lib = Library::scan(&[&root]).unwrap();
        let order: Vec<String> = lib
            .resolve("match")
            .unwrap()
            .into_iter()
            .map(|p| p.manifest.name)
            .collect();
        assert_eq!(order, ["core", "game", "map", "match"]);
        let mut v = Vfs::new();
        v.mount_packages(&lib.resolve("match").unwrap());
        assert_eq!(
            v.read_string("who.txt").unwrap(),
            "match",
            "the package overrides what it builds on"
        );
        // A map found by its path, its dependency in the given libraries or the engine's.
        let none: [&Path; 0] = [];
        let names = |found: Result<Vec<Package>>| -> Vec<(String, PathBuf)> {
            (found.unwrap().into_iter())
                .map(|p| (p.manifest.name, p.source))
                .collect()
        };
        let map = || Package::open(root.join("map")).unwrap();
        let both = [("core".into(), root.join("core")), ("map".into(), root.join("map"))];
        assert_eq!(names(with_dependencies(&none, &[&root], map())), both);
        assert_eq!(names(with_dependencies(&[&root], &none, map())), both);
        assert!(with_dependencies(&none, &none, map()).is_err());
        let spec = [root.join("map").to_string_lossy().into_owned()];
        assert_eq!(names(resolve_specs(&none, &[&root], &spec)), both);
        // One in the given libraries goes before the engine's of its name.
        let other = root.join("stray");
        std::fs::create_dir_all(other.join("core")).unwrap();
        std::fs::write(other.join("core").join(MANIFEST), manifest("core", "library", &[])).unwrap();
        assert_eq!(
            names(with_dependencies(&[&other], &[&root], map()))[0].1,
            other.join("core")
        );
        let e = format!("{:#}", lib.resolve("loop_a").unwrap_err());
        assert!(e.contains("cycle"), "{e}");
        let e = format!("{:#}", lib.resolve("broken").unwrap_err());
        assert!(
            e.contains("no package nowhere") && e.contains("needed by broken@1"),
            "{e}"
        );
        assert!(lib.get("game@2").is_err());
        assert!(Manifest::parse(&manifest("bad name", "game", &[])).is_err());
        assert!(Manifest::parse(&manifest("x", "weapon", &[])).is_err());
        assert!(Manifest::parse(r#"{"name": "x", "version": "1", "kind": "game", "extra": 1}"#).is_err());
        std::fs::remove_dir_all(root).ok();
    }
}
