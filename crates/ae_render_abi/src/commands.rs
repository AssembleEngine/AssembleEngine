//! A frame's commands (render contract version 6): what a game's render
//! module's `frame` returns. One word stream for the whole frame. Each pass
//! that records anything opens with [`Command::Pass`], and the commands up to
//! the next one are that pass's. A pass the stream does not open records
//! nothing and is skipped. The uploads travel beside the stream (byte
//! ranges of the module's memory copied into its `Upload` resources before
//! any pass records).
//!
//! # Wire format
//!
//! Little-endian `u32` words. Each command is a header word,
//! `opcode | (argument words << 16)`, then its arguments. Resources are graph
//! resource indices, offsets and sizes are bytes, 64-bit values are two words
//! (low first), floats are their bits. The host checks every command against
//! the pass's declared accesses before recording it (`ae_render::replay`).

pub const OP_PASS: u32 = 1;
pub const OP_PIPELINE: u32 = 2;
pub const OP_PUSH: u32 = 3;
pub const OP_VIEWPORT: u32 = 4;
pub const OP_SCISSOR: u32 = 5;
pub const OP_INDEX_BUFFER: u32 = 6;
pub const OP_DRAW: u32 = 7;
pub const OP_DRAW_INDEXED: u32 = 8;
pub const OP_DRAW_INDIRECT: u32 = 9;
pub const OP_DRAW_INDEXED_INDIRECT: u32 = 10;
pub const OP_DISPATCH: u32 = 11;
pub const OP_DISPATCH_INDIRECT: u32 = 12;
pub const OP_FILL_BUFFER: u32 = 13;
pub const OP_COPY_BUFFER: u32 = 14;
pub const OP_BARRIER: u32 = 15;
pub const OP_CLEAR_IMAGE: u32 = 16;
pub const OP_FRONT_FACE: u32 = 17;
pub const OP_VERTEX_BUFFER: u32 = 18;

/// The most bytes one push writes: the whole push block.
pub const PUSH_BYTES: u32 = 128;
/// A fill's or copy's size meaning "to the end of the buffer".
pub const WHOLE_SIZE: u64 = u64::MAX;

pub const MAX_COMMAND_WORDS: usize = 1 << 22;
pub const MAX_UPLOADS: usize = 1 << 16;
pub const UPLOAD_WORDS: usize = 5;

/// What the module's memory accesses wait for, in a [`Command::Barrier`]
/// inside a pass: a global memory barrier between two of its own commands
/// (a compute step reading what the previous one wrote). The graph orders
/// passes; this orders steps within one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// `VkPipelineStageFlags2`.
    pub src_stages: u64,
    /// `VkAccessFlags2`.
    pub src_access: u64,
    pub dst_stages: u64,
    pub dst_access: u64,
}

impl Barrier {
    pub const COMPUTE: u64 = 0x800;
    pub const DRAW_INDIRECT: u64 = 0x2;
    pub const TRANSFER: u64 = 0x1000;
    pub const VERTEX: u64 = 0x8;
    pub const FRAGMENT: u64 = 0x80;
    pub const INDIRECT_READ: u64 = 0x1;
    pub const SHADER_READ: u64 = 0x20;
    pub const SHADER_WRITE: u64 = 0x40;
    pub const TRANSFER_WRITE: u64 = 0x1000;
    pub const TRANSFER_READ: u64 = 0x800;

    /// Compute writes, then compute reads and writes.
    pub fn compute() -> Self {
        Self {
            src_stages: Self::COMPUTE,
            src_access: Self::SHADER_WRITE,
            dst_stages: Self::COMPUTE,
            dst_access: Self::SHADER_READ | Self::SHADER_WRITE,
        }
    }

    /// Compute writes, then an indirect dispatch or draw reads its
    /// arguments and the shaders read the data.
    pub fn compute_to_indirect() -> Self {
        Self {
            src_stages: Self::COMPUTE,
            src_access: Self::SHADER_WRITE,
            dst_stages: Self::COMPUTE | Self::DRAW_INDIRECT,
            dst_access: Self::SHADER_READ | Self::SHADER_WRITE | Self::INDIRECT_READ,
        }
    }

    /// A transfer (fill, copy, clear) writes, then compute reads and writes.
    pub fn transfer_to_compute() -> Self {
        Self {
            src_stages: Self::TRANSFER,
            src_access: Self::TRANSFER_WRITE,
            dst_stages: Self::COMPUTE,
            dst_access: Self::SHADER_READ | Self::SHADER_WRITE,
        }
    }
}

/// One command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command<'a> {
    /// The commands that follow are this pass's (its index in the graph).
    Pass(u32),
    /// Bind a pipeline of the module table.
    Pipeline(u32),
    /// Write push-block bytes at a byte offset (both multiples of 4).
    Push {
        offset: u32,
        words: &'a [u32],
    },
    Viewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    Scissor {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    IndexBuffer {
        buffer: u32,
        offset: u64,
        /// 4-byte indices (else 2-byte).
        wide: bool,
    },
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: u32,
        offset: u64,
        count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer: u32,
        offset: u64,
        count: u32,
        stride: u32,
    },
    Dispatch([u32; 3]),
    DispatchIndirect {
        buffer: u32,
        offset: u64,
    },
    FillBuffer {
        buffer: u32,
        offset: u64,
        size: u64,
        value: u32,
    },
    CopyBuffer {
        src: u32,
        src_offset: u64,
        dst: u32,
        dst_offset: u64,
        size: u64,
    },
    Barrier(Barrier),
    /// Clear a whole colour image (transfer; the pass declares it
    /// `TransferDst`).
    ClearImage {
        image: u32,
        value: [f32; 4],
    },
    /// Set the front face of a pipeline declared with a dynamic front face
    /// (counter-clockwise by default; a mirrored view flips it).
    FrontFace {
        clockwise: bool,
    },
    /// Bind a vertex buffer (the pass declares it `VertexBuffer`).
    VertexBuffer {
        binding: u32,
        buffer: u32,
        offset: u64,
    },
}

/// Writes a frame's commands and uploads.
#[derive(Default)]
pub struct CommandWriter {
    pub words: Vec<u32>,
    pub uploads: Vec<[u32; UPLOAD_WORDS]>,
}

fn lo(v: u64) -> u32 {
    v as u32
}

fn hi(v: u64) -> u32 {
    (v >> 32) as u32
}

impl CommandWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.words.clear();
        self.uploads.clear();
    }

    fn op(&mut self, op: u32, args: &[u32]) {
        self.words.push(op | ((args.len() as u32) << 16));
        self.words.extend_from_slice(args);
    }

    pub fn push(&mut self, command: Command<'_>) {
        use Command::*;
        match command {
            Pass(p) => self.op(OP_PASS, &[p]),
            Pipeline(p) => self.op(OP_PIPELINE, &[p]),
            Push { offset, words } => {
                self.words.push(OP_PUSH | ((words.len() as u32 + 1) << 16));
                self.words.push(offset);
                self.words.extend_from_slice(words);
            }
            Viewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => self.op(
                OP_VIEWPORT,
                &[x, y, width, height, min_depth, max_depth].map(f32::to_bits),
            ),
            Scissor { x, y, width, height } => self.op(OP_SCISSOR, &[x as u32, y as u32, width, height]),
            IndexBuffer { buffer, offset, wide } => {
                self.op(OP_INDEX_BUFFER, &[buffer, lo(offset), hi(offset), wide as u32])
            }
            Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => self.op(OP_DRAW, &[vertices, instances, first_vertex, first_instance]),
            DrawIndexed {
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            } => self.op(
                OP_DRAW_INDEXED,
                &[indices, instances, first_index, vertex_offset as u32, first_instance],
            ),
            DrawIndirect {
                buffer,
                offset,
                count,
                stride,
            } => self.op(OP_DRAW_INDIRECT, &[buffer, lo(offset), hi(offset), count, stride]),
            DrawIndexedIndirect {
                buffer,
                offset,
                count,
                stride,
            } => self.op(
                OP_DRAW_INDEXED_INDIRECT,
                &[buffer, lo(offset), hi(offset), count, stride],
            ),
            Dispatch(g) => self.op(OP_DISPATCH, &g),
            DispatchIndirect { buffer, offset } => self.op(OP_DISPATCH_INDIRECT, &[buffer, lo(offset), hi(offset)]),
            FillBuffer {
                buffer,
                offset,
                size,
                value,
            } => self.op(
                OP_FILL_BUFFER,
                &[buffer, lo(offset), hi(offset), lo(size), hi(size), value],
            ),
            CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => self.op(
                OP_COPY_BUFFER,
                &[
                    src,
                    lo(src_offset),
                    hi(src_offset),
                    dst,
                    lo(dst_offset),
                    hi(dst_offset),
                    lo(size),
                    hi(size),
                ],
            ),
            Barrier(b) => self.op(
                OP_BARRIER,
                &[
                    lo(b.src_stages),
                    hi(b.src_stages),
                    lo(b.src_access),
                    hi(b.src_access),
                    lo(b.dst_stages),
                    hi(b.dst_stages),
                    lo(b.dst_access),
                    hi(b.dst_access),
                ],
            ),
            ClearImage { image, value } => {
                let v = value.map(f32::to_bits);
                self.op(OP_CLEAR_IMAGE, &[image, v[0], v[1], v[2], v[3]])
            }
            FrontFace { clockwise } => self.op(OP_FRONT_FACE, &[clockwise as u32]),
            VertexBuffer {
                binding,
                buffer,
                offset,
            } => self.op(OP_VERTEX_BUFFER, &[binding, buffer, lo(offset), hi(offset)]),
        }
    }

    /// Copy `len` bytes at `src` (an address in the module's memory) into
    /// the `Upload` resource `resource` at `offset`, before the frame's
    /// passes record.
    pub fn upload(&mut self, resource: u32, offset: u64, src: u32, len: u32) {
        self.uploads.push([resource, lo(offset), hi(offset), src, len]);
    }
}

/// One upload, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upload {
    pub resource: u32,
    pub offset: u64,
    pub src: u32,
    pub len: u32,
}

pub fn decode_uploads(words: &[u32]) -> Result<Vec<Upload>, String> {
    if !words.len().is_multiple_of(UPLOAD_WORDS) || words.len() / UPLOAD_WORDS > MAX_UPLOADS {
        return Err(format!("{} upload words", words.len()));
    }
    Ok(words
        .chunks(UPLOAD_WORDS)
        .map(|w| Upload {
            resource: w[0],
            offset: w[1] as u64 | (w[2] as u64) << 32,
            src: w[3],
            len: w[4],
        })
        .collect())
}

/// Decodes a command stream, command by command.
pub struct Commands<'a> {
    words: &'a [u32],
    at: usize,
}

impl<'a> Commands<'a> {
    pub fn new(words: &'a [u32]) -> Self {
        Self { words, at: 0 }
    }
}

impl<'a> Iterator for Commands<'a> {
    /// The command, or why the stream is bad (and the iteration ends).
    type Item = Result<Command<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        let header = *self.words.get(self.at)?;
        let (op, n) = (header & 0xffff, (header >> 16) as usize);
        let start = self.at + 1;
        let Some(a) = self.words.get(start..start + n) else {
            self.at = self.words.len();
            return Some(Err(format!("command at word {} runs past the stream", self.at)));
        };
        self.at = start + n;
        let u64_at = |i: usize| a[i] as u64 | (a[i + 1] as u64) << 32;
        let f = |i: usize| f32::from_bits(a[i]);
        let want = |count: usize| -> Result<(), String> {
            if n == count {
                Ok(())
            } else {
                Err(format!("opcode {op} takes {count} words, has {n}"))
            }
        };
        let command = (|| {
            Ok(match op {
                OP_PASS => {
                    want(1)?;
                    Command::Pass(a[0])
                }
                OP_PIPELINE => {
                    want(1)?;
                    Command::Pipeline(a[0])
                }
                OP_PUSH => {
                    if n == 0 {
                        return Err("push without an offset".into());
                    }
                    Command::Push {
                        offset: a[0],
                        words: &a[1..],
                    }
                }
                OP_VIEWPORT => {
                    want(6)?;
                    Command::Viewport {
                        x: f(0),
                        y: f(1),
                        width: f(2),
                        height: f(3),
                        min_depth: f(4),
                        max_depth: f(5),
                    }
                }
                OP_SCISSOR => {
                    want(4)?;
                    Command::Scissor {
                        x: a[0] as i32,
                        y: a[1] as i32,
                        width: a[2],
                        height: a[3],
                    }
                }
                OP_INDEX_BUFFER => {
                    want(4)?;
                    Command::IndexBuffer {
                        buffer: a[0],
                        offset: u64_at(1),
                        wide: a[3] != 0,
                    }
                }
                OP_DRAW => {
                    want(4)?;
                    Command::Draw {
                        vertices: a[0],
                        instances: a[1],
                        first_vertex: a[2],
                        first_instance: a[3],
                    }
                }
                OP_DRAW_INDEXED => {
                    want(5)?;
                    Command::DrawIndexed {
                        indices: a[0],
                        instances: a[1],
                        first_index: a[2],
                        vertex_offset: a[3] as i32,
                        first_instance: a[4],
                    }
                }
                OP_DRAW_INDIRECT | OP_DRAW_INDEXED_INDIRECT => {
                    want(5)?;
                    let (buffer, offset, count, stride) = (a[0], u64_at(1), a[3], a[4]);
                    if op == OP_DRAW_INDIRECT {
                        Command::DrawIndirect {
                            buffer,
                            offset,
                            count,
                            stride,
                        }
                    } else {
                        Command::DrawIndexedIndirect {
                            buffer,
                            offset,
                            count,
                            stride,
                        }
                    }
                }
                OP_DISPATCH => {
                    want(3)?;
                    Command::Dispatch([a[0], a[1], a[2]])
                }
                OP_DISPATCH_INDIRECT => {
                    want(3)?;
                    Command::DispatchIndirect {
                        buffer: a[0],
                        offset: u64_at(1),
                    }
                }
                OP_FILL_BUFFER => {
                    want(6)?;
                    Command::FillBuffer {
                        buffer: a[0],
                        offset: u64_at(1),
                        size: u64_at(3),
                        value: a[5],
                    }
                }
                OP_COPY_BUFFER => {
                    want(8)?;
                    Command::CopyBuffer {
                        src: a[0],
                        src_offset: u64_at(1),
                        dst: a[3],
                        dst_offset: u64_at(4),
                        size: u64_at(6),
                    }
                }
                OP_BARRIER => {
                    want(8)?;
                    Command::Barrier(Barrier {
                        src_stages: u64_at(0),
                        src_access: u64_at(2),
                        dst_stages: u64_at(4),
                        dst_access: u64_at(6),
                    })
                }
                OP_CLEAR_IMAGE => {
                    want(5)?;
                    Command::ClearImage {
                        image: a[0],
                        value: [f(1), f(2), f(3), f(4)],
                    }
                }
                OP_VERTEX_BUFFER => {
                    want(4)?;
                    Command::VertexBuffer {
                        binding: a[0],
                        buffer: a[1],
                        offset: u64_at(2),
                    }
                }
                OP_FRONT_FACE => {
                    want(1)?;
                    Command::FrontFace { clockwise: a[0] != 0 }
                }
                _ => return Err(format!("unknown opcode {op}")),
            })
        })();
        if command.is_err() {
            self.at = self.words.len();
        }
        Some(command)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_round_trip_and_reject_damage() {
        let all = [
            Command::Pass(2),
            Command::Pipeline(7),
            Command::Push {
                offset: 16,
                words: &[1, 2, 3],
            },
            Command::Viewport {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            Command::Scissor {
                x: -1,
                y: 0,
                width: 64,
                height: 32,
            },
            Command::IndexBuffer {
                buffer: 3,
                offset: 1 << 33,
                wide: true,
            },
            Command::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            Command::DrawIndexed {
                indices: 48,
                instances: 9,
                first_index: 0,
                vertex_offset: -4,
                first_instance: 1,
            },
            Command::DrawIndirect {
                buffer: 4,
                offset: 16,
                count: 1,
                stride: 16,
            },
            Command::DrawIndexedIndirect {
                buffer: 4,
                offset: 0,
                count: 2,
                stride: 20,
            },
            Command::Dispatch([8, 4, 1]),
            Command::DispatchIndirect { buffer: 5, offset: 12 },
            Command::FillBuffer {
                buffer: 5,
                offset: 0,
                size: WHOLE_SIZE,
                value: 0,
            },
            Command::CopyBuffer {
                src: 1,
                src_offset: 4,
                dst: 2,
                dst_offset: 8,
                size: 12,
            },
            Command::Barrier(Barrier::compute_to_indirect()),
            Command::ClearImage {
                image: 6,
                value: [0.0, 0.5, 1.0, 1.0],
            },
            Command::FrontFace { clockwise: true },
            Command::VertexBuffer {
                binding: 0,
                buffer: 3,
                offset: 64,
            },
        ];
        let mut w = CommandWriter::new();
        for c in all {
            w.push(c);
        }
        let back: Vec<_> = Commands::new(&w.words).collect::<Result<_, _>>().unwrap();
        assert_eq!(back, all);
        // A truncated stream fails at its last command and ends there.
        let cut = &w.words[..w.words.len() - 1];
        let back: Vec<_> = Commands::new(cut).collect();
        assert!(back.last().unwrap().is_err());
        assert_eq!(back.len(), all.len());
        // An unknown opcode or a wrong length is an error, not a guess.
        assert!(Commands::new(&[99]).next().unwrap().is_err());
        assert!(Commands::new(&[OP_DRAW | (3 << 16), 1, 2, 3]).next().unwrap().is_err());
        w.upload(3, 1 << 32, 0x100, 64);
        let ups = decode_uploads(w.uploads.as_flattened()).unwrap();
        assert_eq!(
            ups,
            [Upload {
                resource: 3,
                offset: 1 << 32,
                src: 0x100,
                len: 64
            }]
        );
        assert!(decode_uploads(&[1, 2, 3]).is_err());
    }
}
