//! The module table (render contract version 6): what a game's render
//! module declares beside its frame graph. Pipelines (each pass's shaders and
//! fixed state), samplers, the content assets the engine loads for it, and
//! the clear values of its attachments.
//!
//! # Wire format (version 1)
//!
//! Little-endian `u32` words. Header: `magic, version, pipelines, samplers,
//! assets, clears, blob bytes`. Then the records, each of a fixed size and
//! in that order, then the blob (names, paths, SPIR-V; 4-byte aligned).
//!
//! | Record | Words | Content |
//! |---|---|---|
//! | pipeline | [`PIPELINE_WORDS`] | kind, name, two shaders, raster state, depth, up to four colour attachments, flags |
//! | sampler | [`SAMPLER_WORDS`] | filters, address modes, comparison, anisotropy, LOD range, border |
//! | asset | [`ASSET_WORDS`] | kind, path, flags, data |
//! | clear | [`CLEAR_WORDS`] | pass, resource, four values |
//!
//! After every bake the host writes the global bindless indices into the
//! index table the module handed it with `declare` ([`IndexTable`]):
//! [`RESOURCE_INDEX_WORDS`] per graph resource, one per sampler,
//! [`ASSET_INDEX_WORDS`] per asset, then the storage handles per mip: one
//! word per level of each image with storage usage and more than one mip
//! ([`storage_mips`]), in resource order, each the storage index of a view
//! of that level alone (a resource's storage image word is a view of all
//! its levels, which a shader writes at level 0). [`NO_INDEX`] marks an
//! index the resource does not have (a buffer has no sampled image; the
//! host makes per-mip handles for the module's own `State` and `Upload`
//! images only).

pub const TABLE_MAGIC: u32 = u32::from_le_bytes(*b"AEMT");
pub const TABLE_VERSION: u32 = 1;
pub const TABLE_HEADER_WORDS: usize = 7;
pub const PIPELINE_WORDS: usize = 64;
pub const MAX_SPEC: usize = 8;
/// A graphics pipeline's sample count's word (after the vertex
/// attributes'; 0 in tables written before it, single-sampled).
pub const PIPELINE_SAMPLES_WORD: usize = 61;
pub const MAX_VERTEX_BINDINGS: usize = 2;
pub const MAX_VERTEX_ATTRIBUTES: usize = 4;
pub const SAMPLER_WORDS: usize = 12;
pub const ASSET_WORDS: usize = 6;
pub const CLEAR_WORDS: usize = 6;
pub const MAX_PIPELINES: usize = 1024;
pub const MAX_SAMPLERS: usize = 32;
pub const MAX_ASSETS: usize = 1024;
pub const MAX_CLEARS: usize = 4096;
pub const MAX_TABLE_BLOB: usize = 32 << 20;
pub const MAX_COLORS: usize = 4;

/// The index of a resource, sampler or asset that has none of that kind.
pub const NO_INDEX: u32 = u32::MAX;
/// Per graph resource: sampled image, storage image, storage buffer,
/// uniform buffer.
pub const RESOURCE_INDEX_WORDS: usize = 4;
/// Per asset: see [`AssetKind`].
pub const ASSET_INDEX_WORDS: usize = 4;

pub const PIPELINE_GRAPHICS: u32 = 0;
pub const PIPELINE_COMPUTE: u32 = 1;

/// Pipeline flags.
pub const PIPELINE_DYNAMIC_FRONT_FACE: u32 = 1 << 0;
/// A compute pipeline whose subgroups are pinned to 32 lanes (all of them
/// full); the host refuses it on a device that cannot.
pub const PIPELINE_SUBGROUP_32: u32 = 1 << 1;
pub const PIPELINE_DEPTH_CLAMP: u32 = 1 << 2;

/// `VkPrimitiveTopology`, `VkPolygonMode`, `VkCullModeFlags` and
/// `VkCompareOp` travel as raw Vulkan values.
pub mod vk {
    pub const TOPOLOGY_POINT_LIST: u32 = 0;
    pub const TOPOLOGY_LINE_LIST: u32 = 1;
    pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
    pub const TOPOLOGY_TRIANGLE_STRIP: u32 = 4;
    pub const POLYGON_FILL: u32 = 0;
    pub const POLYGON_LINE: u32 = 1;
    pub const CULL_NONE: u32 = 0;
    pub const CULL_FRONT: u32 = 1;
    pub const CULL_BACK: u32 = 2;
    pub const COMPARE_NEVER: u32 = 0;
    pub const COMPARE_LESS: u32 = 1;
    pub const COMPARE_EQUAL: u32 = 2;
    pub const COMPARE_LESS_OR_EQUAL: u32 = 3;
    pub const COMPARE_GREATER: u32 = 4;
    pub const COMPARE_NOT_EQUAL: u32 = 5;
    pub const COMPARE_GREATER_OR_EQUAL: u32 = 6;
    pub const COMPARE_ALWAYS: u32 = 7;
    pub const FILTER_NEAREST: u32 = 0;
    pub const FILTER_LINEAR: u32 = 1;
    pub const MIPMAP_NEAREST: u32 = 0;
    pub const MIPMAP_LINEAR: u32 = 1;
    pub const ADDRESS_REPEAT: u32 = 0;
    pub const ADDRESS_MIRRORED_REPEAT: u32 = 1;
    pub const ADDRESS_CLAMP_TO_EDGE: u32 = 2;
    pub const ADDRESS_CLAMP_TO_BORDER: u32 = 3;
    pub const BORDER_FLOAT_TRANSPARENT_BLACK: u32 = 0;
    pub const BORDER_FLOAT_OPAQUE_BLACK: u32 = 2;
    pub const BORDER_FLOAT_OPAQUE_WHITE: u32 = 4;
}

/// How a colour attachment's output blends with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Blend {
    /// Overwrite.
    #[default]
    Off = 0,
    /// `src × a + dst × (1 − a)`.
    Straight = 1,
    /// `src + dst × (1 − a)`.
    Premultiplied = 2,
    /// Premultiplied over RGB, the attachment's alpha unchanged.
    PremultipliedRgb = 3,
    /// `src + dst`.
    Additive = 4,
    /// Colour `src + dst`, alpha `max(src, dst)`.
    AdditiveMaxAlpha = 5,
    /// `max(src, dst)`.
    Max = 6,
}

impl Blend {
    pub fn from_wire(value: u32) -> Option<Self> {
        use Blend::*;
        Some(match value {
            0 => Off,
            1 => Straight,
            2 => Premultiplied,
            3 => PremultipliedRgb,
            4 => Additive,
            5 => AdditiveMaxAlpha,
            6 => Max,
            _ => return None,
        })
    }
}

/// One colour attachment of a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    /// `VkFormat`.
    pub format: u32,
    pub blend: Blend,
    /// `VkColorComponentFlags` (RGBA = 0xf).
    pub write_mask: u32,
}

impl ColorTarget {
    pub fn new(format: u32, blend: Blend) -> Self {
        Self {
            format,
            blend,
            write_mask: 0xf,
        }
    }
}

/// Depth test and write of a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    /// `VkFormat`; a combined depth-stencil format also sets the stencil
    /// attachment's format.
    pub format: u32,
    pub test: bool,
    pub write: bool,
    pub compare: u32,
}

/// A vertex buffer binding: its stride, and per instance (else per vertex).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBinding {
    pub stride: u32,
    pub per_instance: bool,
}

/// A vertex attribute: `location`, the binding it reads, its `VkFormat`
/// and its offset in the binding's stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

/// The rarer pipeline state: specialization constants (constant id `i` is
/// `spec[i]`, in every stage that declares it), depth bias, vertex input,
/// multisampling.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extra {
    pub spec: Vec<u32>,
    /// Constant and slope factors; both 0: no bias.
    pub depth_bias: [f32; 2],
    pub vertex_bindings: Vec<VertexBinding>,
    pub vertex_attributes: Vec<VertexAttribute>,
    /// The rasterization's sample count (a power of two, at most 64; 0 and
    /// 1 are single-sampled): the pass's attachments must have as many.
    pub samples: u32,
}

/// A pipeline as the module declares it.
#[derive(Clone, Debug, PartialEq)]
pub enum Pipeline<'a> {
    Graphics {
        name: &'a str,
        vertex: &'a [u8],
        /// Empty: no fragment stage (depth only).
        fragment: &'a [u8],
        topology: u32,
        polygon: u32,
        cull: u32,
        depth: Option<DepthTarget>,
        colors: Vec<ColorTarget>,
        flags: u32,
        extra: Extra,
    },
    Compute {
        name: &'a str,
        code: &'a [u8],
        flags: u32,
        spec: Vec<u32>,
    },
}

impl Pipeline<'_> {
    pub fn name(&self) -> &str {
        match self {
            Self::Graphics { name, .. } | Self::Compute { name, .. } => name,
        }
    }
}

/// A sampler as the module declares it (raw Vulkan values).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    pub mag: u32,
    pub min: u32,
    pub mipmap: u32,
    pub address: [u32; 3],
    /// A comparison sampler's `VkCompareOp`, `None` for a plain one.
    pub compare: Option<u32>,
    /// 0 or 1: off.
    pub anisotropy: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: u32,
}

impl Sampler {
    pub fn linear(address: u32) -> Self {
        Self {
            mag: vk::FILTER_LINEAR,
            min: vk::FILTER_LINEAR,
            mipmap: vk::MIPMAP_LINEAR,
            address: [address; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            border: vk::BORDER_FLOAT_TRANSPARENT_BLACK,
        }
    }

    pub fn nearest(address: u32) -> Self {
        Self {
            mag: vk::FILTER_NEAREST,
            min: vk::FILTER_NEAREST,
            mipmap: vk::MIPMAP_NEAREST,
            ..Self::linear(address)
        }
    }
}

/// What a content asset is, and what its [`ASSET_INDEX_WORDS`] indices are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum AssetKind {
    /// A 2D texture with its mips (KTX2 or PNG): `[sampled, width, height, mips]`.
    Texture = 0,
    /// A texture array, one layer per file of a directory, sorted by name:
    /// `[sampled array, width, height, layers]`.
    TextureArray = 1,
    /// A 2D texture the module made: `data` is [`TexelsHeader`]'s four
    /// words, then mip 0's texels, tightly packed; the engine makes the
    /// mips with its mip generator. `path` names it (a label). Indices:
    /// `[sampled, width, height, mips]`.
    Texels = 2,
}

/// The header of a [`AssetKind::Texels`] asset's data: a Vulkan format,
/// the size, and the mip filter (`0` average; the engine's `MipFilter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelsHeader {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub filter: u32,
}

impl TexelsHeader {
    pub const BYTES: usize = 16;

    pub fn bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0; Self::BYTES];
        for (k, w) in [self.format, self.width, self.height, self.filter]
            .into_iter()
            .enumerate()
        {
            out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// The header and the texels of a [`AssetKind::Texels`] asset's data.
    pub fn split(data: &[u8]) -> Option<(Self, &[u8])> {
        let w = |k: usize| Some(u32::from_le_bytes(data.get(4 * k..4 * k + 4)?.try_into().ok()?));
        let header = Self {
            format: w(0)?,
            width: w(1)?,
            height: w(2)?,
            filter: w(3)?,
        };
        Some((header, &data[Self::BYTES..]))
    }
}

impl AssetKind {
    pub fn from_wire(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Texture),
            1 => Some(Self::TextureArray),
            2 => Some(Self::Texels),
            _ => None,
        }
    }
}

/// Asset flags.
pub const ASSET_SRGB: u32 = 1 << 0;
/// Missing is not an error: the indices stay [`NO_INDEX`].
pub const ASSET_OPTIONAL: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asset<'a> {
    pub kind: AssetKind,
    /// A content path (`textures/scar.ktx2`), resolved by the engine's
    /// package file system.
    pub path: &'a str,
    pub flags: u32,
    /// [`AssetKind::Texels`]' header and texels; empty for content.
    pub data: &'a [u8],
}

/// A clear value for one attachment of one pass: four floats for a colour
/// attachment, depth and stencil (as a float) for a depth attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clear {
    pub pass: u32,
    pub resource: u32,
    pub value: [f32; 4],
}

fn put_spec(w: &mut [u32; PIPELINE_WORDS], spec: &[u32]) {
    w[30] = spec.len() as u32;
    w[31..31 + spec.len()].copy_from_slice(spec);
}

fn get_spec(w: &impl Fn(usize) -> Result<u32, String>) -> Result<Vec<u32>, String> {
    let n = w(30)? as usize;
    if n > MAX_SPEC {
        return Err("too many specialization constants".into());
    }
    (0..n).map(|i| w(31 + i)).collect()
}

/// Writes a module table.
#[derive(Default)]
pub struct TableBuilder {
    pipelines: Vec<[u32; PIPELINE_WORDS]>,
    samplers: Vec<[u32; SAMPLER_WORDS]>,
    assets: Vec<[u32; ASSET_WORDS]>,
    clears: Vec<[u32; CLEAR_WORDS]>,
    blob: Vec<u8>,
}

impl TableBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn put(&mut self, bytes: &[u8]) -> (u32, u32) {
        while !self.blob.len().is_multiple_of(4) {
            self.blob.push(0);
        }
        let offset = self.blob.len() as u32;
        self.blob.extend_from_slice(bytes);
        (offset, bytes.len() as u32)
    }

    /// Add a pipeline; returns its index (what `bind` takes).
    pub fn pipeline(&mut self, p: &Pipeline<'_>) -> u32 {
        let mut w = [0u32; PIPELINE_WORDS];
        match p {
            Pipeline::Graphics {
                name,
                vertex,
                fragment,
                topology,
                polygon,
                cull,
                depth,
                colors,
                flags,
                extra,
            } => {
                assert!(
                    colors.len() <= MAX_COLORS,
                    "pipeline {name}: more than {MAX_COLORS} colours"
                );
                let (no, nl) = self.put(name.as_bytes());
                let (vo, vl) = self.put(vertex);
                let (fo, fl) = self.put(fragment);
                w[..10].copy_from_slice(&[PIPELINE_GRAPHICS, no, nl, vo, vl, fo, fl, *topology, *polygon, *cull]);
                if let Some(d) = depth {
                    w[10..14].copy_from_slice(&[d.format, d.test as u32, d.write as u32, d.compare]);
                }
                w[14] = colors.len() as u32;
                for (i, c) in colors.iter().enumerate() {
                    w[15 + 3 * i..18 + 3 * i].copy_from_slice(&[c.format, c.blend as u32, c.write_mask]);
                }
                w[27] = *flags;
                assert!(
                    extra.spec.len() <= MAX_SPEC
                        && extra.vertex_bindings.len() <= MAX_VERTEX_BINDINGS
                        && extra.vertex_attributes.len() <= MAX_VERTEX_ATTRIBUTES,
                    "pipeline {name}: too many constants, bindings or attributes"
                );
                w[28] = extra.depth_bias[0].to_bits();
                w[29] = extra.depth_bias[1].to_bits();
                put_spec(&mut w, &extra.spec);
                w[39] = extra.vertex_bindings.len() as u32;
                for (i, b) in extra.vertex_bindings.iter().enumerate() {
                    w[40 + 2 * i] = b.stride;
                    w[41 + 2 * i] = b.per_instance as u32;
                }
                w[44] = extra.vertex_attributes.len() as u32;
                for (i, a) in extra.vertex_attributes.iter().enumerate() {
                    w[45 + 4 * i..49 + 4 * i].copy_from_slice(&[a.location, a.binding, a.format, a.offset]);
                }
                assert!(
                    extra.samples <= 64 && (extra.samples == 0 || extra.samples.is_power_of_two()),
                    "pipeline {name}: {} samples",
                    extra.samples
                );
                w[PIPELINE_SAMPLES_WORD] = extra.samples;
            }
            Pipeline::Compute {
                name,
                code,
                flags,
                spec,
            } => {
                assert!(spec.len() <= MAX_SPEC, "pipeline {name}: too many constants");
                let (no, nl) = self.put(name.as_bytes());
                let (co, cl) = self.put(code);
                w[..5].copy_from_slice(&[PIPELINE_COMPUTE, no, nl, co, cl]);
                w[27] = *flags;
                put_spec(&mut w, spec);
            }
        }
        self.pipelines.push(w);
        self.pipelines.len() as u32 - 1
    }

    /// Add a sampler; returns its index in the index table's sampler part.
    pub fn sampler(&mut self, s: &Sampler) -> u32 {
        let w = [
            s.mag,
            s.min,
            s.mipmap,
            s.address[0],
            s.address[1],
            s.address[2],
            s.compare.is_some() as u32,
            s.compare.unwrap_or(0),
            s.anisotropy.to_bits(),
            s.min_lod.to_bits(),
            s.max_lod.to_bits(),
            s.border,
        ];
        self.samplers.push(w);
        self.samplers.len() as u32 - 1
    }

    pub fn asset(&mut self, a: &Asset<'_>) -> u32 {
        let (po, pl) = self.put(a.path.as_bytes());
        let (d_o, dl) = self.put(a.data);
        self.assets.push([a.kind as u32, po, pl, a.flags, d_o, dl]);
        self.assets.len() as u32 - 1
    }

    pub fn clear(&mut self, c: &Clear) {
        let v = c.value.map(f32::to_bits);
        self.clears.push([c.pass, c.resource, v[0], v[1], v[2], v[3]]);
    }

    pub fn sampler_count(&self) -> usize {
        self.samplers.len()
    }

    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut put = |w: u32| out.extend_from_slice(&w.to_le_bytes());
        for w in [
            TABLE_MAGIC,
            TABLE_VERSION,
            self.pipelines.len() as u32,
            self.samplers.len() as u32,
            self.assets.len() as u32,
            self.clears.len() as u32,
            self.blob.len() as u32,
        ] {
            put(w);
        }
        for w in self.pipelines.iter().flatten() {
            put(*w);
        }
        for w in self.samplers.iter().flatten() {
            put(*w);
        }
        for w in self.assets.iter().flatten() {
            put(*w);
        }
        for w in self.clears.iter().flatten() {
            put(*w);
        }
        out.extend_from_slice(&self.blob);
        out
    }
}

/// A decoded module table, borrowing the bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Table<'a> {
    pub pipelines: Vec<Pipeline<'a>>,
    pub samplers: Vec<Sampler>,
    pub assets: Vec<Asset<'a>>,
    pub clears: Vec<Clear>,
}

impl<'a> Table<'a> {
    pub fn decode(bytes: &'a [u8]) -> Result<Self, String> {
        let word = |i: usize| -> Result<u32, String> {
            bytes
                .get(i * 4..i * 4 + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| format!("module table truncated at word {i}"))
        };
        if word(0)? != TABLE_MAGIC {
            return Err("not a module table (bad magic)".into());
        }
        if word(1)? != TABLE_VERSION {
            return Err(format!(
                "module table version {} (this host reads {TABLE_VERSION})",
                word(1)?
            ));
        }
        let [np, ns, na, nc, blob_len] = [2, 3, 4, 5, 6].map(|i| word(i).unwrap_or(u32::MAX) as usize);
        if np > MAX_PIPELINES || ns > MAX_SAMPLERS || na > MAX_ASSETS || nc > MAX_CLEARS || blob_len > MAX_TABLE_BLOB {
            return Err(format!(
                "module table too large: {np} pipelines, {ns} samplers, {na} assets, {nc} clears, {blob_len} blob bytes"
            ));
        }
        let at_samplers = TABLE_HEADER_WORDS + np * PIPELINE_WORDS;
        let at_assets = at_samplers + ns * SAMPLER_WORDS;
        let at_clears = at_assets + na * ASSET_WORDS;
        let blob_start = (at_clears + nc * CLEAR_WORDS) * 4;
        if bytes.len() != blob_start + blob_len {
            return Err(format!(
                "module table is {} bytes; its header says {}",
                bytes.len(),
                blob_start + blob_len
            ));
        }
        let blob = &bytes[blob_start..];
        let slice = |offset: u32, len: u32, what: &str| -> Result<&'a [u8], String> {
            blob.get(offset as usize..offset as usize + len as usize)
                .ok_or_else(|| format!("{what} out of bounds"))
        };
        let text = |offset: u32, len: u32, what: &str| -> Result<&'a str, String> {
            core::str::from_utf8(slice(offset, len, what)?).map_err(|_| format!("{what} is not UTF-8"))
        };
        let mut pipelines = Vec::with_capacity(np);
        for i in 0..np {
            let w = |k: usize| word(TABLE_HEADER_WORDS + i * PIPELINE_WORDS + k);
            let name = text(w(1)?, w(2)?, &format!("pipeline {i}: name"))?;
            let what = |s: &str| format!("pipeline {name}: {s}");
            pipelines.push(match w(0)? {
                PIPELINE_GRAPHICS => {
                    let count = w(14)? as usize;
                    if count > MAX_COLORS {
                        return Err(what("more than four colour attachments"));
                    }
                    let mut colors = Vec::with_capacity(count);
                    for c in 0..count {
                        colors.push(ColorTarget {
                            format: w(15 + 3 * c)?,
                            blend: Blend::from_wire(w(16 + 3 * c)?).ok_or_else(|| what("unknown blend"))?,
                            write_mask: w(17 + 3 * c)?,
                        });
                    }
                    let depth = (w(10)? != 0).then_some(DepthTarget {
                        format: w(10)?,
                        test: w(11)? != 0,
                        write: w(12)? != 0,
                        compare: w(13)?,
                    });
                    let (nb, na) = (w(39)? as usize, w(44)? as usize);
                    if nb > MAX_VERTEX_BINDINGS || na > MAX_VERTEX_ATTRIBUTES {
                        return Err(what("too many vertex bindings or attributes"));
                    }
                    let mut vertex_bindings = Vec::with_capacity(nb);
                    for b in 0..nb {
                        vertex_bindings.push(VertexBinding {
                            stride: w(40 + 2 * b)?,
                            per_instance: w(41 + 2 * b)? != 0,
                        });
                    }
                    let mut vertex_attributes = Vec::with_capacity(na);
                    for a in 0..na {
                        vertex_attributes.push(VertexAttribute {
                            location: w(45 + 4 * a)?,
                            binding: w(46 + 4 * a)?,
                            format: w(47 + 4 * a)?,
                            offset: w(48 + 4 * a)?,
                        });
                    }
                    let extra = Extra {
                        spec: get_spec(&w).map_err(|e| what(&e))?,
                        depth_bias: [f32::from_bits(w(28)?), f32::from_bits(w(29)?)],
                        vertex_bindings,
                        vertex_attributes,
                        samples: match w(PIPELINE_SAMPLES_WORD)? {
                            n if n <= 64 && (n == 0 || n.is_power_of_two()) => n,
                            _ => return Err(what("a sample count that is not 0..64 and a power of two")),
                        },
                    };
                    Pipeline::Graphics {
                        name,
                        extra,
                        vertex: slice(w(3)?, w(4)?, &what("vertex shader"))?,
                        fragment: slice(w(5)?, w(6)?, &what("fragment shader"))?,
                        topology: w(7)?,
                        polygon: w(8)?,
                        cull: w(9)?,
                        depth,
                        colors,
                        flags: w(27)?,
                    }
                }
                PIPELINE_COMPUTE => Pipeline::Compute {
                    name,
                    code: slice(w(3)?, w(4)?, &what("compute shader"))?,
                    flags: w(27)?,
                    spec: get_spec(&w).map_err(|e| what(&e))?,
                },
                kind => return Err(what(&format!("unknown kind {kind}"))),
            });
        }
        let mut samplers = Vec::with_capacity(ns);
        for i in 0..ns {
            let w = |k: usize| word(at_samplers + i * SAMPLER_WORDS + k);
            samplers.push(Sampler {
                mag: w(0)?,
                min: w(1)?,
                mipmap: w(2)?,
                address: [w(3)?, w(4)?, w(5)?],
                compare: (w(6)? != 0).then_some(w(7)?),
                anisotropy: f32::from_bits(w(8)?),
                min_lod: f32::from_bits(w(9)?),
                max_lod: f32::from_bits(w(10)?),
                border: w(11)?,
            });
        }
        let mut assets = Vec::with_capacity(na);
        for i in 0..na {
            let w = |k: usize| word(at_assets + i * ASSET_WORDS + k);
            assets.push(Asset {
                kind: AssetKind::from_wire(w(0)?).ok_or_else(|| format!("asset {i}: unknown kind"))?,
                path: text(w(1)?, w(2)?, &format!("asset {i}: path"))?,
                flags: w(3)?,
                data: slice(w(4)?, w(5)?, &format!("asset {i}: data"))?,
            });
        }
        let mut clears = Vec::with_capacity(nc);
        for i in 0..nc {
            let w = |k: usize| word(at_clears + i * CLEAR_WORDS + k);
            clears.push(Clear {
                pass: w(0)?,
                resource: w(1)?,
                value: [w(2)?, w(3)?, w(4)?, w(5)?].map(f32::from_bits),
            });
        }
        Ok(Self {
            pipelines,
            samplers,
            assets,
            clears,
        })
    }
}

/// The storage handles per mip an image has in the index table: one per
/// level when its usage (`VkImageUsageFlags`) has storage and it has more
/// than one level, else none.
pub fn storage_mips(usage: u32, mip_levels: u32) -> usize {
    const USAGE_STORAGE: u32 = 0x8;
    if usage & USAGE_STORAGE != 0 && mip_levels > 1 {
        mip_levels as usize
    } else {
        0
    }
}

/// The index table's layout for a declaration: where each part starts, in
/// words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexTable {
    pub resources: usize,
    pub samplers: usize,
    pub assets: usize,
    /// The storage handles per mip, all images together ([`storage_mips`]).
    pub mips: usize,
}

impl IndexTable {
    pub fn words(&self) -> usize {
        self.mip(0) + self.mips
    }

    /// Word `at` of the storage handles per mip (an image's run starts at
    /// the sum of [`storage_mips`] of the images declared before it).
    pub fn mip(&self, at: usize) -> usize {
        self.resources * RESOURCE_INDEX_WORDS + self.samplers + self.assets * ASSET_INDEX_WORDS + at
    }

    pub fn resource(&self, index: usize) -> usize {
        index * RESOURCE_INDEX_WORDS
    }

    pub fn sampler(&self, index: usize) -> usize {
        self.resources * RESOURCE_INDEX_WORDS + index
    }

    pub fn asset(&self, index: usize) -> usize {
        self.resources * RESOURCE_INDEX_WORDS + self.samplers + index * ASSET_INDEX_WORDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> TableBuilder {
        let mut t = TableBuilder::new();
        let spirv = [0x0723_0203u32.to_le_bytes(), [1, 2, 3, 4]].concat();
        t.pipeline(&Pipeline::Graphics {
            name: "terrain",
            vertex: &spirv,
            fragment: &spirv[..4],
            topology: vk::TOPOLOGY_TRIANGLE_LIST,
            polygon: vk::POLYGON_LINE,
            cull: vk::CULL_NONE,
            depth: Some(DepthTarget {
                format: 126,
                test: true,
                write: true,
                compare: vk::COMPARE_GREATER,
            }),
            colors: vec![ColorTarget::new(97, Blend::Off), ColorTarget::new(122, Blend::Additive)],
            flags: PIPELINE_DYNAMIC_FRONT_FACE,
            extra: Extra {
                spec: vec![1, 0, 2],
                depth_bias: [4.0, 1.0],
                vertex_bindings: vec![VertexBinding {
                    stride: 16,
                    per_instance: false,
                }],
                vertex_attributes: vec![VertexAttribute {
                    location: 0,
                    binding: 0,
                    format: 107,
                    offset: 0,
                }],
                samples: 4,
            },
        });
        t.pipeline(&Pipeline::Compute {
            name: "lod",
            code: &spirv,
            flags: PIPELINE_SUBGROUP_32,
            spec: vec![7],
        });
        t.sampler(&Sampler {
            compare: Some(vk::COMPARE_GREATER),
            ..Sampler::linear(vk::ADDRESS_CLAMP_TO_EDGE)
        });
        t.asset(&Asset {
            kind: AssetKind::TextureArray,
            path: "textures/scars",
            flags: ASSET_OPTIONAL,
            data: &[],
        });
        t.asset(&Asset {
            kind: AssetKind::Texels,
            path: "puff",
            flags: 0,
            data: &[
                TexelsHeader {
                    format: 9,
                    width: 2,
                    height: 1,
                    filter: 0,
                }
                .bytes()
                .as_slice(),
                &[7, 9],
            ]
            .concat(),
        });
        t.clear(&Clear {
            pass: 3,
            resource: 1,
            value: [0.5, 0.0, 0.0, 1.0],
        });
        t
    }

    #[test]
    fn module_tables_round_trip_and_reject_damage() {
        let bytes = table().finish();
        let t = Table::decode(&bytes).unwrap();
        assert_eq!(t.pipelines.len(), 2);
        assert_eq!(t.pipelines[0].name(), "terrain");
        let Pipeline::Graphics {
            colors,
            depth,
            polygon,
            extra,
            ..
        } = &t.pipelines[0]
        else {
            panic!("graphics")
        };
        assert_eq!(extra.spec, [1, 0, 2]);
        assert_eq!(extra.depth_bias, [4.0, 1.0]);
        assert_eq!(extra.vertex_attributes[0].format, 107);
        let Pipeline::Compute { spec, .. } = &t.pipelines[1] else {
            panic!("compute")
        };
        assert_eq!(spec, &[7]);
        assert_eq!(colors[1], ColorTarget::new(122, Blend::Additive));
        assert_eq!(depth.unwrap().compare, vk::COMPARE_GREATER);
        assert_eq!(*polygon, vk::POLYGON_LINE);
        assert_eq!(t.samplers[0].compare, Some(vk::COMPARE_GREATER));
        assert_eq!(t.assets[0].path, "textures/scars");
        let (header, texels) = TexelsHeader::split(t.assets[1].data).unwrap();
        assert_eq!(
            (t.assets[1].kind, header.width, header.format, texels),
            (AssetKind::Texels, 2, 9, &[7u8, 9][..])
        );
        assert_eq!(t.clears[0].value, [0.5, 0.0, 0.0, 1.0]);
        for n in 0..bytes.len() {
            assert!(Table::decode(&bytes[..n]).is_err(), "truncated to {n}");
        }
        let mut bad = bytes.clone();
        bad[0] ^= 1;
        assert!(Table::decode(&bad).is_err());
        let mut bad = bytes.clone();
        bad[TABLE_HEADER_WORDS * 4 + 16 * 4] = 9; // pipeline 0's first blend
        assert!(Table::decode(&bad).unwrap_err().contains("unknown blend"));
        let mut bad = bytes;
        bad[TABLE_HEADER_WORDS * 4 + 4] = 200; // pipeline 0's name offset
        assert!(Table::decode(&bad).unwrap_err().contains("out of bounds"));
    }

    #[test]
    fn the_index_table_puts_samplers_after_resources_then_assets_then_mips() {
        let t = IndexTable {
            resources: 3,
            samplers: 2,
            assets: 2,
            mips: 5,
        };
        assert_eq!(
            (t.resource(2), t.sampler(1), t.asset(1), t.mip(1), t.words()),
            (8, 13, 18, 23, 27)
        );
        assert_eq!(
            (storage_mips(0x8 | 0x4, 4), storage_mips(0x8, 1), storage_mips(0x4, 4)),
            (4, 0, 0)
        );
    }
}
