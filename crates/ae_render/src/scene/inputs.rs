//! The engine's inputs as a set of named bindings ([`InputSet`]), and the
//! helpers that register an owned image or buffer under a name.

use super::EngineInputs;
use crate::bindless::Bindless;
use crate::executor::{Binding, BufferBinding, ImageBinding};
use crate::memory::OwnedImage;
use ae_framegraph::{BufferDesc, ResourceDesc};
use ae_render_abi::table::NO_INDEX;
use anyhow::Result;
use ash::vk;
use std::collections::BTreeMap;

struct Entry {
    desc: ResourceDesc,
    /// One per frame slot, or one for all.
    bindings: Vec<Binding>,
    indices: [u32; 4],
}

/// How an input image is sampled (its bindless array's kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampled {
    Float,
    Uint,
    Array,
}

/// Named engine inputs.
#[derive(Default)]
pub struct InputSet {
    entries: BTreeMap<String, Entry>,
    next_identity: u64,
}

impl InputSet {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            next_identity: 0xAE6 << 40,
        }
    }

    fn identity(&mut self) -> u64 {
        self.next_identity += 16;
        self.next_identity
    }

    /// An uploaded image (in `SHADER_READ_ONLY_OPTIMAL`), sampled.
    pub fn image(&mut self, bindless: &mut Bindless, name: &str, image: &OwnedImage, kind: Sampled) -> Result<()> {
        let layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let index = match kind {
            Sampled::Float => bindless.sampled_2d(image.view, layout)?.0.index,
            Sampled::Uint => bindless.sampled_u2d(image.view, layout)?.0.index,
            Sampled::Array => bindless.sampled_2d_array(image.view, layout)?.0.index,
        };
        let identity = self.identity();
        let binding = Binding::Image(ImageBinding {
            initial: layout,
            image: image.image,
            view: image.view,
            format: image.desc.format,
            extent: image.desc.extent(),
            range: image.range(),
            identity,
            sampled: Some(index),
            storage: None,
        });
        self.entries.insert(
            name.into(),
            Entry {
                desc: ResourceDesc::Image(image.desc),
                bindings: vec![binding],
                indices: [index, NO_INDEX, NO_INDEX, NO_INDEX],
            },
        );
        Ok(())
    }

    /// A buffer, one copy for every slot, or one per slot (`buffers.len()`
    /// is the frames in flight), as a storage buffer and/or a uniform block
    /// by its usage. `buffers` are `(buffer, size)`; the caller owns them.
    pub fn buffer(
        &mut self,
        bindless: &mut Bindless,
        name: &str,
        buffers: &[(vk::Buffer, u64)],
        usage: vk::BufferUsageFlags,
    ) -> Result<()> {
        let slotted = buffers.len() > 1;
        let storage = usage
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            .then(|| -> Result<u32> {
                Ok(if slotted {
                    let h = bindless.slotted_buffer()?;
                    for (slot, &(b, size)) in buffers.iter().enumerate() {
                        bindless.update_slotted_buffer(h, slot, b, 0, size);
                    }
                    h.index
                } else {
                    bindless.buffer(buffers[0].0, 0, buffers[0].1)?.index
                })
            })
            .transpose()?;
        let uniform = usage
            .contains(vk::BufferUsageFlags::UNIFORM_BUFFER)
            .then(|| -> Result<u32> {
                Ok(if slotted {
                    let h = bindless.slotted_uniform_buffer()?;
                    for (slot, &(b, size)) in buffers.iter().enumerate() {
                        bindless.update_slotted_uniform_buffer(h, slot, b, 0, size);
                    }
                    h.index
                } else {
                    bindless.uniform_buffer(buffers[0].0, 0, buffers[0].1)?.index
                })
            })
            .transpose()?;
        let identity = self.identity();
        let bindings = buffers
            .iter()
            .enumerate()
            .map(|(slot, &(buffer, size))| {
                Binding::Buffer(BufferBinding {
                    buffer,
                    offset: 0,
                    size,
                    identity: identity + slot as u64,
                    storage,
                })
            })
            .collect();
        self.entries.insert(
            name.into(),
            Entry {
                desc: ResourceDesc::Buffer(BufferDesc {
                    size: buffers[0].1,
                    usage,
                }),
                bindings,
                indices: [
                    NO_INDEX,
                    NO_INDEX,
                    storage.unwrap_or(NO_INDEX),
                    uniform.unwrap_or(NO_INDEX),
                ],
            },
        );
        Ok(())
    }

    /// A range of one buffer (the same in every slot), as a storage
    /// buffer, an index buffer or a transfer source by its usage.
    pub fn buffer_range(
        &mut self,
        bindless: &mut Bindless,
        name: &str,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<()> {
        let storage = usage
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            .then(|| bindless.buffer(buffer, offset, size).map(|h| h.index))
            .transpose()?;
        let identity = self.identity();
        self.entries.insert(
            name.into(),
            Entry {
                desc: ResourceDesc::Buffer(BufferDesc { size, usage }),
                bindings: vec![Binding::Buffer(BufferBinding {
                    buffer,
                    offset,
                    size,
                    identity,
                    storage,
                })],
                indices: [NO_INDEX, NO_INDEX, storage.unwrap_or(NO_INDEX), NO_INDEX],
            },
        );
        Ok(())
    }

    pub fn remove(&mut self, name: &str) {
        self.entries.remove(name);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
}

impl EngineInputs for InputSet {
    fn desc(&self, name: &str) -> Option<ResourceDesc> {
        self.entries.get(name).map(|e| e.desc)
    }

    fn binding(&self, name: &str, slot: usize) -> Option<Binding> {
        let e = self.entries.get(name)?;
        e.bindings.get(slot).or(e.bindings.first()).copied()
    }

    fn indices(&self, name: &str) -> [u32; 4] {
        self.entries.get(name).map_or([NO_INDEX; 4], |e| e.indices)
    }
}
