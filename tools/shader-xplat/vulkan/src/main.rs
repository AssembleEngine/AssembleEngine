//! Runs the probe's SPIR-V on Vulkan 1.3 with the validation layer and checks
//! every word it writes (see `../README.md` for the layout and the values).
//!
//!   shader-xplat-vulkan <probe.spv>...
//!
//! Exit code: the number of files that failed (a wrong word, a validation
//! message, or an error).

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

/// Array capacity per binding.
const N: u32 = 1024;
/// The specialization constant's value.
const K: u32 = 3;
/// Where the host puts each resource in its array (the push block's bases).
const T: u32 = 5; // images (rgba32f, R = 10 (k + 1))
const U: u32 = 9; // images_uint (r32ui, 100 + k)
const S: u32 = 3; // samplers: nearest, linear
const C: u32 = 7; // the comparison sampler (LESS_OR_EQUAL)
const D: u32 = 11; // depths (d32, 0.2 (k + 1))
const I: u32 = 2; // storage images (r32ui, zero)
const IN: u32 = 20; // input buffers (10000 k + i)
const OUT: u32 = 30; // output buffer (12 words per invocation)
const COUNTER: u32 = 31; // the atomic counter
const B: u32 = 40; // uniform buffers (v.x = 1000 + k)

static VALIDATION_MESSAGES: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if severity
        .intersects(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
    {
        VALIDATION_MESSAGES.fetch_add(1, Ordering::SeqCst);
        let msg = unsafe { CStr::from_ptr((*data).p_message) };
        eprintln!("validation: {}", msg.to_string_lossy());
    }
    vk::FALSE
}

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    let gpu = unsafe { Gpu::new() };
    println!("device: {}", gpu.name);
    let mut failed = 0;
    for f in &files {
        VALIDATION_MESSAGES.store(0, Ordering::SeqCst);
        let result = std::fs::read(f)
            .map_err(|e| e.to_string())
            .and_then(|bytes| unsafe { gpu.run(&bytes) });
        let messages = VALIDATION_MESSAGES.load(Ordering::SeqCst);
        match result.and_then(|out| check(&out)) {
            Ok(s) if messages == 0 => println!("PASS  {f} (subgroup size {s})"),
            Ok(_) => {
                failed += 1;
                println!("FAIL  {f}: {messages} validation message(s)");
            }
            Err(e) => {
                failed += 1;
                println!("FAIL  {f}: {e}");
            }
        }
    }
    std::process::exit(failed);
}

/// What the probe wrote: 64 invocations of 12 words, the counter and the four
/// storage images' texels.
struct Output {
    words: Vec<u32>,
    counter: u32,
    images: [u32; 4],
}

/// Checks every word; returns the subgroup size.
fn check(out: &Output) -> Result<u32, String> {
    let s = out.words[10];
    if s == 0 || 64 % s != 0 || s % 4 != 0 {
        return Err(format!("subgroup size {s} is not a divisor of 64 and a multiple of 4"));
    }
    let mut wrong = Vec::new();
    for i in 0..64u32 {
        let k = i & 3;
        let expected = [
            10 * (k + 1),
            100 + k,
            10 * (k + 1),
            u32::from(k >= 2), // 0.5 <= 0.2 (k + 1)
            1000 + k,
            10000 * k + i,
            s / 4 * 6,
            i % s,
            s / 4,
            i - i % s,
            s,
            K * i,
        ];
        for (w, e) in expected.iter().enumerate() {
            let got = out.words[(i * 12) as usize + w];
            if got != *e {
                wrong.push(format!("invocation {i} word {w}: {got}, expected {e}"));
            }
        }
    }
    if out.counter != 64 {
        wrong.push(format!("counter {}, expected 64", out.counter));
    }
    for (k, v) in out.images.iter().enumerate() {
        if *v != 16 {
            wrong.push(format!("storage image {k}: {v}, expected 16"));
        }
    }
    if wrong.is_empty() {
        Ok(s)
    } else {
        let n = wrong.len();
        wrong.truncate(8);
        Err(format!("{n} wrong value(s): {}", wrong.join("; ")))
    }
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    family: u32,
    name: String,
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
}

struct Image {
    image: vk::Image,
    view: vk::ImageView,
    _memory: vk::DeviceMemory,
}

impl Gpu {
    unsafe fn new() -> Gpu {
        unsafe {
            let entry = ash::Entry::load().expect("loading Vulkan");
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
            let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
            let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(on_message));
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app)
                        .enabled_layer_names(&layers)
                        .enabled_extension_names(&extensions)
                        .push_next(&mut messenger_info),
                    None,
                )
                .expect("creating the instance (is VK_LAYER_KHRONOS_validation installed?)");
            let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let _messenger = debug.create_debug_utils_messenger(&messenger_info, None).unwrap();

            let physical = instance.enumerate_physical_devices().unwrap()[0];
            let props = instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .unwrap() as u32;

            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .runtime_descriptor_array(true)
                .descriptor_binding_partially_bound(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .shader_storage_image_array_non_uniform_indexing(true)
                .shader_storage_buffer_array_non_uniform_indexing(true)
                .shader_uniform_buffer_array_non_uniform_indexing(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true);
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .push_next(&mut f12)
                        .push_next(&mut f13),
                    None,
                )
                .expect("creating the device");
            let queue = device.get_device_queue(family, 0);
            Gpu {
                _entry: entry,
                instance,
                device,
                physical,
                queue,
                family,
                name,
            }
        }
    }

    unsafe fn memory(&self, req: vk::MemoryRequirements, flags: vk::MemoryPropertyFlags) -> vk::DeviceMemory {
        unsafe {
            let props = self.instance.get_physical_device_memory_properties(self.physical);
            let index = (0..props.memory_type_count)
                .find(|&t| {
                    req.memory_type_bits & (1 << t) != 0
                        && props.memory_types[t as usize].property_flags.contains(flags)
                })
                .expect("no memory type");
            self.device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index),
                    None,
                )
                .unwrap()
        }
    }

    unsafe fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Buffer {
        unsafe {
            let buffer = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(buffer);
            let memory = self.memory(
                req,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
            let ptr = self
                .device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8;
            std::ptr::write_bytes(ptr, 0, size as usize);
            Buffer { buffer, memory, ptr }
        }
    }

    unsafe fn image(&self, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags) -> Image {
        unsafe {
            let image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: 2,
                            height: 2,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(usage | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC),
                    None,
                )
                .unwrap();
            let req = self.device.get_image_memory_requirements(image);
            let memory = self.memory(req, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            self.device.bind_image_memory(image, memory, 0).unwrap();
            let view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range(aspect)),
                    None,
                )
                .unwrap();
            Image {
                image,
                view,
                _memory: memory,
            }
        }
    }

    unsafe fn run(&self, spirv: &[u8]) -> Result<Output, String> {
        unsafe {
            let d = &self.device;
            let words: Vec<u32> = spirv
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("shader module: {e}"))?;

            // Set 0: eight arrays of N, partially bound.
            let types = [
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::UNIFORM_BUFFER,
            ];
            let bindings: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(b, t)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b as u32)
                        .descriptor_type(*t)
                        .descriptor_count(N)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND; 8];
            let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&bindings)
                        .push_next(&mut binding_flags),
                    None,
                )
                .unwrap();
            let push_range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(48)];
            let set_layouts = [set_layout];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&push_range),
                    None,
                )
                .unwrap();
            let spec_entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4)];
            let spec_data = K.to_le_bytes();
            let spec = vk::SpecializationInfo::default()
                .map_entries(&spec_entries)
                .data(&spec_data);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            let pipeline = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                    None,
                )
                .map_err(|(_, e)| format!("pipeline: {e}"))?[0];

            let pool_sizes: Vec<_> = types
                .iter()
                .map(|t| vk::DescriptorPoolSize {
                    ty: *t,
                    descriptor_count: N,
                })
                .collect();
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&set_layouts),
                )
                .unwrap()[0];

            // Resources.
            let sampled = vk::ImageUsageFlags::SAMPLED;
            let color = vk::ImageAspectFlags::COLOR;
            let images: Vec<Image> = (0..4)
                .map(|_| self.image(vk::Format::R32G32B32A32_SFLOAT, sampled, color))
                .collect();
            let images_uint: Vec<Image> = (0..4)
                .map(|_| self.image(vk::Format::R32_UINT, sampled, color))
                .collect();
            let depths: Vec<Image> = (0..4)
                .map(|_| self.image(vk::Format::D32_SFLOAT, sampled, vk::ImageAspectFlags::DEPTH))
                .collect();
            let storage: Vec<Image> = (0..4)
                .map(|_| self.image(vk::Format::R32_UINT, vk::ImageUsageFlags::STORAGE, color))
                .collect();
            let sampler = |filter: vk::Filter, compare: bool| {
                d.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(filter)
                        .min_filter(filter)
                        .compare_enable(compare)
                        .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                    None,
                )
                .unwrap()
            };
            let samplers = [sampler(vk::Filter::NEAREST, false), sampler(vk::Filter::LINEAR, false)];
            let shadow = sampler(vk::Filter::NEAREST, true);
            let storage_usage = vk::BufferUsageFlags::STORAGE_BUFFER;
            let inputs: Vec<Buffer> = (0..4u32)
                .map(|k| {
                    let b = self.buffer(64 * 4, storage_usage);
                    for i in 0..64u32 {
                        (b.ptr as *mut u32).add(i as usize).write(10000 * k + i);
                    }
                    b
                })
                .collect();
            let out = self.buffer(64 * 12 * 4, storage_usage);
            let counter = self.buffer(4, storage_usage);
            let ubos: Vec<Buffer> = (0..4u32)
                .map(|k| {
                    let b = self.buffer(16, vk::BufferUsageFlags::UNIFORM_BUFFER);
                    (b.ptr as *mut u32).write(1000 + k);
                    b
                })
                .collect();

            // Texel data: four 2x2 texels per image.
            let staging = self.buffer(4096, vk::BufferUsageFlags::TRANSFER_SRC);
            let mut offset = 0usize;
            let mut put = |bytes: &[u8]| {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr.add(offset), bytes.len());
                offset += bytes.len();
                (offset - bytes.len()) as u64
            };
            let mut copies = Vec::new();
            for k in 0..4u32 {
                let rgba: Vec<u8> = (0..4)
                    .flat_map(|_| [10.0 * (k + 1) as f32, 0.0, 0.0, 1.0])
                    .flat_map(f32::to_le_bytes)
                    .collect();
                copies.push((images[k as usize].image, put(&rgba), color));
                let uints: Vec<u8> = (0..4).flat_map(|_| (100 + k).to_le_bytes()).collect();
                copies.push((images_uint[k as usize].image, put(&uints), color));
                let depth: Vec<u8> = (0..4).flat_map(|_| (0.2 * (k + 1) as f32).to_le_bytes()).collect();
                copies.push((depths[k as usize].image, put(&depth), vk::ImageAspectFlags::DEPTH));
            }

            // Descriptors at their bases.
            let image_info = |view: vk::ImageView, layout: vk::ImageLayout| {
                vk::DescriptorImageInfo::default().image_view(view).image_layout(layout)
            };
            let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let infos_images: Vec<_> = images.iter().map(|i| image_info(i.view, ro)).collect();
            let infos_uint: Vec<_> = images_uint.iter().map(|i| image_info(i.view, ro)).collect();
            let infos_depth: Vec<_> = depths.iter().map(|i| image_info(i.view, ro)).collect();
            let infos_storage: Vec<_> = storage
                .iter()
                .map(|i| image_info(i.view, vk::ImageLayout::GENERAL))
                .collect();
            let infos_samplers: Vec<_> = samplers
                .iter()
                .map(|s| vk::DescriptorImageInfo::default().sampler(*s))
                .collect();
            let infos_shadow = [vk::DescriptorImageInfo::default().sampler(shadow)];
            let buffer_info = |b: &Buffer| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(vk::WHOLE_SIZE)
            };
            let infos_inputs: Vec<_> = inputs.iter().map(buffer_info).collect();
            let infos_out = [buffer_info(&out), buffer_info(&counter)];
            let infos_ubos: Vec<_> = ubos.iter().map(buffer_info).collect();
            let write = |binding: u32, base: u32, ty: vk::DescriptorType| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .dst_array_element(base)
                    .descriptor_type(ty)
            };
            let writes = [
                write(0, T, types[0]).image_info(&infos_images),
                write(1, U, types[1]).image_info(&infos_uint),
                write(2, S, types[2]).image_info(&infos_samplers),
                write(3, C, types[3]).image_info(&infos_shadow),
                write(4, D, types[4]).image_info(&infos_depth),
                write(5, I, types[5]).image_info(&infos_storage),
                write(6, IN, types[6]).buffer_info(&infos_inputs),
                write(6, OUT, types[6]).buffer_info(&infos_out),
                write(7, B, types[7]).buffer_info(&infos_ubos),
            ];
            d.update_descriptor_sets(&writes, &[]);

            // Record: upload, clear, dispatch, read back the storage images.
            let cmd_pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let barrier = |image: vk::Image, aspect, from, to| {
                vk::ImageMemoryBarrier::default()
                    .image(image)
                    .subresource_range(range(aspect))
                    .old_layout(from)
                    .new_layout(to)
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            };
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let undefined = vk::ImageLayout::UNDEFINED;
            let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            let mut to_dst: Vec<_> = copies
                .iter()
                .map(|(img, _, a)| barrier(*img, *a, undefined, dst))
                .collect();
            to_dst.extend(storage.iter().map(|s| barrier(s.image, color, undefined, dst)));
            d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &to_dst);
            for (img, off, aspect) in &copies {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(*off)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(*aspect)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: 2,
                        height: 2,
                        depth: 1,
                    });
                d.cmd_copy_buffer_to_image(cmd, staging.buffer, *img, dst, &[region]);
            }
            for s in &storage {
                d.cmd_clear_color_image(
                    cmd,
                    s.image,
                    dst,
                    &vk::ClearColorValue { uint32: [0; 4] },
                    &[range(color)],
                );
            }
            let mut to_read: Vec<_> = copies.iter().map(|(img, _, a)| barrier(*img, *a, dst, ro)).collect();
            to_read.extend(
                storage
                    .iter()
                    .map(|s| barrier(s.image, color, dst, vk::ImageLayout::GENERAL)),
            );
            d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &to_read);

            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            let push: [u32; 12] = [T, U, S, C, D, I, IN, B, OUT, COUNTER, 0, 0];
            let push_bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push_bytes);
            d.cmd_dispatch(cmd, 1, 1, 1);

            let to_src: Vec<_> = storage
                .iter()
                .map(|s| {
                    barrier(
                        s.image,
                        color,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                })
                .collect();
            d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &to_src);
            let readback = self.buffer(64, vk::BufferUsageFlags::TRANSFER_DST);
            for (k, s) in storage.iter().enumerate() {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(16 * k as u64)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(color).layer_count(1))
                    .image_extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    });
                d.cmd_copy_image_to_buffer(
                    cmd,
                    s.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback.buffer,
                    &[region],
                );
            }
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                cmd,
                all,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host],
                &[],
                &[],
            );
            d.end_command_buffer(cmd).unwrap();

            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let cmds = [cmd];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)
                .map_err(|e| format!("submit: {e}"))?;
            d.wait_for_fences(&[fence], true, 10_000_000_000)
                .map_err(|e| format!("wait: {e}"))?;

            let words = std::slice::from_raw_parts(out.ptr as *const u32, 64 * 12).to_vec();
            let counter_value = (counter.ptr as *const u32).read();
            let mut texels = [0u32; 4];
            for (k, t) in texels.iter_mut().enumerate() {
                *t = (readback.ptr as *const u32).add(4 * k).read();
            }
            d.device_wait_idle().unwrap();
            // The process exits after the last file; a leak per file is fine here.
            let _ = (
                pipeline,
                pool,
                cmd_pool,
                inputs.len(),
                ubos.len(),
                readback.memory,
                staging.memory,
            );
            Ok(Output {
                words,
                counter: counter_value,
                images: texels,
            })
        }
    }
}

fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(1)
        .layer_count(1)
}
