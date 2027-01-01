//! Vulkan instance and device (§3.7). Vulkan 1.3 core with
//! `dynamicRendering` and `synchronization2` required, `timelineSemaphore`
//! enabled for later. One graphics queue (that can present, when a surface
//! is given) serves graphics, compute and transfer passes.
//!
//! Validation is enumerated, never assumed: it is on by default in debug
//! builds when the Khronos layer is installed, opt-out/in with
//! `AE_VK_VALIDATION=0|1`, with synchronization validation
//! (`AE_VK_SYNC_VALIDATION`, default on with validation). Every
//! validation error and warning is counted (`ValidationCounters`) so smoke
//! runs can fail on them.

use anyhow::{Context as _, Result, anyhow, bail};
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Validation messages seen by the debug messenger.
#[derive(Debug, Default)]
pub struct ValidationCounters {
    pub errors: AtomicU64,
    pub warnings: AtomicU64,
    printed: AtomicU64,
}

impl ValidationCounters {
    pub fn errors(&self) -> u64 {
        self.errors.load(Ordering::Acquire)
    }

    pub fn warnings(&self) -> u64 {
        self.warnings.load(Ordering::Acquire)
    }
}

const MAX_PRINTED_MESSAGES: u64 = 32;

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // Safety: `user` is the `ValidationCounters` owned by `GpuInstance`,
    // which outlives the messenger.
    let counters = unsafe { &*(user as *const ValidationCounters) };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        counters.errors.fetch_add(1, Ordering::AcqRel);
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        counters.warnings.fetch_add(1, Ordering::AcqRel);
    }
    let printed = counters.printed.fetch_add(1, Ordering::AcqRel);
    if printed < MAX_PRINTED_MESSAGES {
        let message = unsafe {
            data.as_ref()
                .filter(|data| !data.p_message.is_null())
                .map(|data| CStr::from_ptr(data.p_message).to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        eprintln!("[vulkan] {severity:?} {kind:?}: {message}");
    } else if printed == MAX_PRINTED_MESSAGES {
        eprintln!("[vulkan] further validation messages suppressed (counted)");
    }
    vk::FALSE
}

fn env_flag(key: &str, default: bool) -> bool {
    match std::env::var(key).as_deref().map(str::trim) {
        Ok("1") | Ok("true") | Ok("on") | Ok("yes") => true,
        Ok("0") | Ok("false") | Ok("off") | Ok("no") => false,
        _ => default,
    }
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Instance-level state; may be created on the main thread (surface
/// creation) and shared with the render thread.
pub struct GpuInstance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub validation: bool,
    /// `VK_EXT_debug_utils` is enabled (object names, labels).
    pub debug_utils_enabled: bool,
    /// GPU-assisted validation is on (`AE_VK_GPU_AV=1`; the layer and its
    /// features must be there). Test-only: it slows every shader down.
    pub gpu_assisted: bool,
    pub counters: Arc<ValidationCounters>,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub surface_loader: ash::khr::surface::Instance,
}

impl GpuInstance {
    /// `extensions`: what the surface needs (empty for headless).
    /// `validation`: `None` reads `AE_VK_VALIDATION` (default: on in
    /// debug builds).
    pub fn new(extensions: &[*const c_char], validation: Option<bool>) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan library")?;
        let version = unsafe { entry.try_enumerate_instance_version() }?.unwrap_or(vk::API_VERSION_1_0);
        if version < vk::API_VERSION_1_3 {
            bail!(
                "Vulkan 1.3 instance required, loader reports {}.{}",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            );
        }
        let layers = unsafe { entry.enumerate_instance_layer_properties() }?;
        let has_validation = layers
            .iter()
            .any(|layer| layer.layer_name_as_c_str().ok() == Some(VALIDATION_LAYER));
        let want_validation = validation.unwrap_or_else(|| env_flag("AE_VK_VALIDATION", cfg!(debug_assertions)));
        if want_validation && !has_validation {
            eprintln!("[vulkan] validation requested but VK_LAYER_KHRONOS_validation is not installed");
        }
        let validation = want_validation && has_validation;
        // Synchronization validation is enabled through VK_EXT_validation_features,
        // which the validation layer provides; enable it explicitly.
        let has_validation_features = validation
            && unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER)) }
                .unwrap_or_default()
                .iter()
                .any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::ext::validation_features::NAME));
        let want_sync = validation && env_flag("AE_VK_SYNC_VALIDATION", true);
        if want_sync && !has_validation_features {
            eprintln!("[vulkan] synchronization validation unavailable: the layer lacks VK_EXT_validation_features");
        }
        let sync_validation = want_sync && has_validation_features;
        // GPU-assisted validation (M15 F): the layer runs shader-side checks
        // (a descriptor read past what the set binds is reported). It is
        // slow and is meant for one test at a time, not with sync validation.
        let want_gpu_av = validation && env_flag("AE_VK_GPU_AV", false);
        if want_gpu_av && !has_validation_features {
            eprintln!("[vulkan] GPU-assisted validation unavailable: the layer lacks VK_EXT_validation_features");
        }
        let gpu_assisted = want_gpu_av && has_validation_features;

        let available = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let has_debug_utils = available
            .iter()
            .any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::ext::debug_utils::NAME));
        // HDR swapchain colour spaces (PQ, extended linear) require this
        // instance extension (M13 stage 5). It only widens the offered
        // pairs; SDR creates the same swapchain as before.
        let has_swapchain_colorspace = available
            .iter()
            .any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::ext::swapchain_colorspace::NAME));

        let mut extension_names: Vec<*const c_char> = extensions.to_vec();
        if has_debug_utils {
            extension_names.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        // Only with a surface: the extension requires VK_KHR_surface.
        let has_surface = extension_names
            .iter()
            .any(|name| unsafe { CStr::from_ptr(*name) } == ash::khr::surface::NAME);
        if has_swapchain_colorspace
            && has_surface
            && !extension_names
                .iter()
                .any(|name| unsafe { CStr::from_ptr(*name) } == ash::ext::swapchain_colorspace::NAME)
        {
            extension_names.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        if sync_validation {
            extension_names.push(ash::ext::validation_features::NAME.as_ptr());
        }
        let layer_names: Vec<*const c_char> = if validation {
            vec![VALIDATION_LAYER.as_ptr()]
        } else {
            Vec::new()
        };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"AssembleEngine")
            .engine_name(c"AssembleEngine")
            .api_version(vk::API_VERSION_1_3);
        let counters = Arc::new(ValidationCounters::default());
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback))
            .user_data(Arc::as_ptr(&counters) as *mut c_void);
        let mut enabled_features = Vec::new();
        if sync_validation {
            enabled_features.push(vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION);
        }
        if gpu_assisted {
            enabled_features.push(vk::ValidationFeatureEnableEXT::GPU_ASSISTED);
            enabled_features.push(vk::ValidationFeatureEnableEXT::GPU_ASSISTED_RESERVE_BINDING_SLOT);
        }
        let mut validation_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_features);
        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_names)
            .enabled_extension_names(&extension_names);
        if validation && has_debug_utils {
            create_info = create_info.push_next(&mut messenger_info);
        }
        if !enabled_features.is_empty() {
            create_info = create_info.push_next(&mut validation_features);
        }
        let instance = unsafe { entry.create_instance(&create_info, None) }.context("vkCreateInstance")?;
        let debug_utils = if validation && has_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT {
                p_next: std::ptr::null(),
                ..messenger_info
            };
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }?;
            Some((loader, messenger))
        } else {
            None
        };
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        Ok(Self {
            entry,
            instance,
            validation,
            debug_utils_enabled: has_debug_utils,
            gpu_assisted,
            counters,
            debug_utils,
            surface_loader,
        })
    }

    pub fn destroy_surface(&self, surface: vk::SurfaceKHR) {
        if surface != vk::SurfaceKHR::null() {
            unsafe { self.surface_loader.destroy_surface(surface, None) };
        }
    }
}

impl Drop for GpuInstance {
    fn drop(&mut self) {
        unsafe {
            if let Some((loader, messenger)) = self.debug_utils.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Device-level state, owned by the render thread.
pub struct GpuDevice {
    pub instance: Arc<GpuInstance>,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    /// Every pipeline is made through it, so a shader the process compiled
    /// before is not compiled again: not by a scene made anew on this device,
    /// nor on a later device ([`PIPELINES`]).
    pub pipeline_cache: vk::PipelineCache,
    pub queue_family: u32,
    pub queue: vk::Queue,
    pub allocator: Mutex<Option<Allocator>>,
    pub debug_utils: Option<ash::ext::debug_utils::Device>,
    /// `VK_EXT_hdr_metadata` was enabled (the swapchain sets its metadata).
    pub hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    /// `VK_NV_device_diagnostic_checkpoints` was enabled: the executor sets
    /// a checkpoint at each pass's start ([`GpuDevice::checkpoint`]), read
    /// back after a device loss ([`GpuDevice::checkpoint_data`]).
    pub checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    /// Nanoseconds per timestamp tick (0 if timestamps are unsupported).
    pub timestamp_period: f32,
    pub device_name: String,
    /// `fillModeNonSolid` is enabled (line-mode wireframe pipelines).
    pub fill_mode_non_solid: bool,
    /// The enabled anisotropic sampler's device limit, if supported.
    pub max_sampler_anisotropy: Option<f32>,
    /// `fragmentStoresAndAtomics` is enabled (the particles' exact
    /// per-pixel reference, tests only).
    pub fragment_stores: bool,
    /// Colour (16-bit floats included) and depth targets may have 8 samples.
    pub samples_8: bool,
    /// The most bytes of a storage buffer that a shader may bind.
    pub storage_buffer_range: u32,
    /// `textureCompressionBC` is enabled (BC1–BC7 model textures).
    pub texture_compression_bc: bool,
    /// `pipelineStatisticsQuery` is enabled (the profiler counts each
    /// pass's vertex, primitive and fragment work).
    pub pipeline_statistics: bool,
    /// A compute pipeline can pin 32-lane, full subgroups
    /// (`subgroupSizeControl` and `computeFullSubgroups` are enabled, 32 is in
    /// the size range for compute, eight subgroups fit a workgroup, which can
    /// share 32 KB, and compute has the basic, ballot and arithmetic
    /// operations), as the tile-binned particle blend needs
    /// ([`crate::pipeline::compute_pipeline_subgroup32`]).
    pub compute_subgroups_32: bool,
    /// Fragment shaders have the basic and quad subgroup operations, and
    /// `shaderQuadControl` and `shaderMaximalReconvergence` are enabled.
    pub fragment_quads: bool,
    /// `multiDrawIndirect`, `shaderDrawParameters` and
    /// `descriptorBindingPartiallyBound` are enabled: the units' models
    /// (one multi-draw per pipeline, per-draw records by `gl_DrawID`, a
    /// partially bound texture array).
    pub gpu_driven: bool,
    /// A frame fence timed out: the GPU may still be executing, so waiting
    /// for idle could block forever and destroying objects is unsafe.
    hung: AtomicBool,
}

impl GpuDevice {
    pub(crate) fn optimal_format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags2 {
        let mut features = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut features);
        unsafe {
            self.instance
                .instance
                .get_physical_device_format_properties2(self.physical, format, &mut properties);
        }
        features.optimal_tiling_features
    }

    /// Pick a Vulkan 1.3 device with a graphics queue (that presents to
    /// `surface`, if given; compute support preferred).
    pub fn new(instance: Arc<GpuInstance>, surface: Option<vk::SurfaceKHR>) -> Result<Self> {
        let vk_instance = &instance.instance;
        let physicals = unsafe { vk_instance.enumerate_physical_devices() }?;
        let mut candidates = Vec::new();
        let mut rejected: Option<String> = None;
        for physical in physicals {
            let properties = unsafe { vk_instance.get_physical_device_properties(physical) };
            if properties.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut features12)
                .push_next(&mut features13);
            unsafe { vk_instance.get_physical_device_features2(physical, &mut features) };
            let base = features.features;
            if features13.dynamic_rendering == vk::FALSE
                || base.shader_clip_distance == vk::FALSE
                || base.independent_blend == vk::FALSE
                || base.shader_storage_image_extended_formats == vk::FALSE
                || base.shader_storage_image_write_without_format == vk::FALSE
                || features13.synchronization2 == vk::FALSE
                || features13.shader_demote_to_helper_invocation == vk::FALSE
                || features12.timeline_semaphore == vk::FALSE
            {
                continue;
            }
            let families = unsafe { vk_instance.get_physical_device_queue_family_properties(physical) };
            let mut chosen: Option<u32> = None;
            // One queue runs every pass: it must do graphics and compute.
            for (index, family) in families.iter().enumerate() {
                if !family
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                {
                    continue;
                }
                if let Some(surface) = surface {
                    let present = unsafe {
                        instance
                            .surface_loader
                            .get_physical_device_surface_support(physical, index as u32, surface)
                    }
                    .unwrap_or(false);
                    if !present {
                        continue;
                    }
                }
                chosen = Some(index as u32);
                break;
            }
            let Some(family) = chosen else { continue };
            let rank = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                _ => 2,
            };
            let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut features12b = vk::PhysicalDeviceVulkan12Features::default();
            let mut more = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut features11)
                .push_next(&mut features12b);
            unsafe { vk_instance.get_physical_device_features2(physical, &mut more) };
            // Partially bound is not here: the global set requires it (M15),
            // so it is part of every candidate that gets this far.
            let gpu_driven = base.multi_draw_indirect == vk::TRUE && features11.shader_draw_parameters == vk::TRUE;
            // M15: the global set's arrays. Vulkan 1.3 makes the minimum
            // descriptor-indexing set mandatory (given the promoted
            // VK_EXT_descriptor_indexing), but not the storage-image
            // dynamic/non-uniform flags, so they are checked here too. The
            // uniform array (binding 4) is indexed only with dynamically
            // uniform values (push words and handle-table words), so it
            // needs dynamic indexing and not the non-uniform flag.
            let bindless = features12b.descriptor_indexing == vk::TRUE
                && features12b.runtime_descriptor_array == vk::TRUE
                && features12b.descriptor_binding_partially_bound == vk::TRUE
                && features12b.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                && features12b.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
                && features12b.shader_storage_image_array_non_uniform_indexing == vk::TRUE
                && base.shader_sampled_image_array_dynamic_indexing == vk::TRUE
                && base.shader_storage_buffer_array_dynamic_indexing == vk::TRUE
                && base.shader_storage_image_array_dynamic_indexing == vk::TRUE
                && base.shader_uniform_buffer_array_dynamic_indexing == vk::TRUE;
            if !bindless {
                let name = properties
                    .device_name_as_c_str()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                rejected.get_or_insert_with(|| {
                    format!(
                        "{name} lacks the descriptor-indexing feature subset M15 needs \
                         (runtimeDescriptorArray, partially bound, and dynamic/non-uniform \
                         sampled-image, storage-image and storage-buffer arrays, dynamic uniform-buffer arrays)"
                    )
                });
                continue;
            }
            if let Err(err) = crate::bindless::check_limits(&properties.limits) {
                rejected.get_or_insert(err);
                continue;
            }
            let optional = (
                base.fill_mode_non_solid == vk::TRUE,
                base.fragment_stores_and_atomics == vk::TRUE,
                base.texture_compression_bc == vk::TRUE,
                base.sampler_anisotropy == vk::TRUE,
                gpu_driven,
                base.pipeline_statistics_query == vk::TRUE,
            );
            candidates.push((rank, physical, family, properties, optional));
        }
        candidates.sort_by_key(|(rank, ..)| *rank);
        let (_, physical, queue_family, properties, (fill_mode_non_solid, fragment_stores, texture_compression_bc, sampler_anisotropy, gpu_driven, pipeline_statistics)) = candidates
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("no Vulkan 1.3 device with dynamic rendering, synchronization2, clip distances, storage images of any format, a graphics+compute queue and the M15 descriptor-indexing set{}", rejected.map(|why| format!(": {why}")).unwrap_or_default()))?;
        let device_name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        // Pinned 32-lane subgroups (the packets' particle blend); the
        // features are core in 1.3 but optional.
        let compute_subgroups_32 = {
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features13);
            unsafe { vk_instance.get_physical_device_features2(physical, &mut features) };
            let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut properties2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut control)
                .push_next(&mut subgroup);
            unsafe { vk_instance.get_physical_device_properties2(physical, &mut properties2) };
            let shared = properties2.properties.limits.max_compute_shared_memory_size;
            features13.subgroup_size_control == vk::TRUE
                && features13.compute_full_subgroups == vk::TRUE
                && (control.min_subgroup_size..=control.max_subgroup_size).contains(&32)
                && control
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && control.max_compute_workgroup_subgroups >= 8
                && shared >= 32 << 10
                && subgroup.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup.supported_operations.contains(
                    vk::SubgroupFeatureFlags::BASIC
                        | vk::SubgroupFeatureFlags::BALLOT
                        | vk::SubgroupFeatureFlags::ARITHMETIC,
                )
        };
        let device_extensions = unsafe { vk_instance.enumerate_device_extension_properties(physical) }?;
        let has_extension = |name: &CStr| {
            device_extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str().ok() == Some(name))
        };
        // Quad operations in fragment shaders (the water's lights), on quads
        // whose four invocations all run and meet again after a loop. The
        // features are asked for only where the extensions are.
        let fragment_quads = has_extension(ash::khr::shader_quad_control::NAME)
            && has_extension(ash::khr::shader_maximal_reconvergence::NAME)
            && {
                let mut quads = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
                let mut converges = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut quads)
                    .push_next(&mut converges);
                unsafe { vk_instance.get_physical_device_features2(physical, &mut features) };
                let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
                let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
                unsafe { vk_instance.get_physical_device_properties2(physical, &mut properties2) };
                quads.shader_quad_control == vk::TRUE
                    && converges.shader_maximal_reconvergence == vk::TRUE
                    && subgroup.supported_stages.contains(vk::ShaderStageFlags::FRAGMENT)
                    && subgroup
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::QUAD)
            };
        let has_hdr_metadata = has_extension(ash::ext::hdr_metadata::NAME);
        // Checkpoints (NVIDIA): the executor marks each pass's start, and
        // after a device loss the queue tells the last marker each stage
        // reached. Only when the queue family reports stages to watch.
        let has_checkpoints = has_extension(ash::nv::device_diagnostic_checkpoints::NAME) && {
            let count = unsafe { vk_instance.get_physical_device_queue_family_properties2_len(physical) };
            let mut checkpoint_props = vec![vk::QueueFamilyCheckpointPropertiesNV::default(); count];
            let mut props: Vec<_> = checkpoint_props
                .iter_mut()
                .map(|c| vk::QueueFamilyProperties2::default().push_next(c))
                .collect();
            unsafe { vk_instance.get_physical_device_queue_family_properties2(physical, &mut props) };
            drop(props);
            !checkpoint_props[queue_family as usize]
                .checkpoint_execution_stage_mask
                .is_empty()
        };
        let mut extensions: Vec<*const c_char> = if surface.is_some() {
            vec![ash::khr::swapchain::NAME.as_ptr()]
        } else {
            Vec::new()
        };
        // The metadata extension requires VK_KHR_swapchain, so only with a
        // surface (a headless device never sets metadata).
        if has_hdr_metadata && surface.is_some() {
            extensions.push(ash::ext::hdr_metadata::NAME.as_ptr());
        }
        if has_checkpoints {
            extensions.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }
        if fragment_quads {
            extensions.push(ash::khr::shader_quad_control::NAME.as_ptr());
            extensions.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        // `discard` compiles to OpDemoteToHelperInvocation for Vulkan 1.3
        // targets (a required 1.3 feature, but it must be enabled).
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true)
            .subgroup_size_control(compute_subgroups_32)
            .compute_full_subgroups(compute_subgroups_32);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_buffer_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true);
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(gpu_driven);
        // Clip distances: the terrain clips its power-of-two LEB square to the map.
        let base_features = vk::PhysicalDeviceFeatures::default()
            .shader_clip_distance(true)
            .independent_blend(true)
            // The mip generator (shaders/mipgen.comp) writes R8, RG8 and
            // RGBA8 images through one storage image without a format.
            .shader_storage_image_extended_formats(true)
            .shader_storage_image_write_without_format(true)
            .fill_mode_non_solid(fill_mode_non_solid)
            .sampler_anisotropy(sampler_anisotropy)
            .fragment_stores_and_atomics(fragment_stores)
            .texture_compression_bc(texture_compression_bc)
            .pipeline_statistics_query(pipeline_statistics)
            .multi_draw_indirect(gpu_driven)
            .shader_sampled_image_array_dynamic_indexing(true)
            .shader_storage_buffer_array_dynamic_indexing(true)
            .shader_storage_image_array_dynamic_indexing(true)
            .shader_uniform_buffer_array_dynamic_indexing(true);
        let mut quads = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);
        let mut converges =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extensions)
            .enabled_features(&base_features)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);
        if fragment_quads {
            create_info = create_info.push_next(&mut quads).push_next(&mut converges);
        }
        let device = unsafe { vk_instance.create_device(physical, &create_info, None) }.context("vkCreateDevice")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: vk_instance.clone(),
            device: device.clone(),
            physical_device: physical,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .map_err(|err| anyhow!("gpu-allocator: {err}"));
        let allocator = match allocator {
            Ok(allocator) => allocator,
            Err(err) => {
                unsafe { device.destroy_device(None) };
                return Err(err);
            }
        };
        let hdr_metadata = (has_hdr_metadata && surface.is_some())
            .then(|| ash::ext::hdr_metadata::Device::new(&instance.instance, &device));
        let debug_utils = instance
            .debug_utils_enabled
            .then(|| ash::ext::debug_utils::Device::new(vk_instance, &device));
        let checkpoints =
            has_checkpoints.then(|| ash::nv::device_diagnostic_checkpoints::Device::new(vk_instance, &device));
        let timestamp_period = if properties.limits.timestamp_compute_and_graphics == vk::TRUE {
            properties.limits.timestamp_period
        } else {
            0.0
        };
        let pipeline_cache = pipeline_cache(&device)?;
        Ok(Self {
            instance,
            physical,
            device,
            pipeline_cache,
            queue_family,
            queue,
            allocator: Mutex::new(Some(allocator)),
            debug_utils,
            hdr_metadata,
            checkpoints,
            timestamp_period,
            device_name,
            fill_mode_non_solid,
            max_sampler_anisotropy: sampler_anisotropy.then_some(properties.limits.max_sampler_anisotropy),
            fragment_stores,
            samples_8: (properties.limits.framebuffer_color_sample_counts
                & properties.limits.framebuffer_depth_sample_counts
                & properties.limits.sampled_image_color_sample_counts)
                .contains(vk::SampleCountFlags::TYPE_8),
            storage_buffer_range: properties.limits.max_storage_buffer_range,
            texture_compression_bc,
            pipeline_statistics,
            compute_subgroups_32,
            fragment_quads,
            gpu_driven,
            hung: AtomicBool::new(false),
        })
    }

    pub fn allocator(&self) -> std::sync::MutexGuard<'_, Option<Allocator>> {
        self.allocator.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Name a Vulkan object for validation messages and captures.
    pub fn set_name<H: vk::Handle>(&self, handle: H, name: &str) {
        let Some(debug_utils) = &self.debug_utils else { return };
        let Ok(name) = std::ffi::CString::new(name) else { return };
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(&name);
        unsafe {
            let _ = debug_utils.set_debug_utils_object_name(&info);
        }
    }

    pub fn begin_label(&self, cmd: vk::CommandBuffer, name: &str) {
        let Some(debug_utils) = &self.debug_utils else { return };
        let Ok(name) = std::ffi::CString::new(name) else { return };
        let label = vk::DebugUtilsLabelEXT::default()
            .label_name(&name)
            .color([0.4, 0.6, 0.9, 1.0]);
        unsafe { debug_utils.cmd_begin_debug_utils_label(cmd, &label) };
    }

    pub fn end_label(&self, cmd: vk::CommandBuffer) {
        let Some(debug_utils) = &self.debug_utils else { return };
        unsafe { debug_utils.cmd_end_debug_utils_label(cmd) };
    }

    /// Wait for the device to go idle; a no-op once the device is marked
    /// hung (that wait has no timeout).
    pub fn wait_idle(&self) {
        if self.is_hung() {
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
        }
    }

    /// Wait for the device to go idle: whether it did (a lost or hung one
    /// does not).
    pub(crate) fn is_idle(&self) -> bool {
        !self.is_hung() && unsafe { self.device.device_wait_idle() }.is_ok()
    }

    /// Whether the device's queue can present to `surface`.
    pub(crate) fn presents_to(&self, surface: vk::SurfaceKHR) -> bool {
        let loader = &self.instance.surface_loader;
        unsafe { loader.get_physical_device_surface_support(self.physical, self.queue_family, surface) }
            .unwrap_or(false)
    }

    /// The live allocations and their bytes.
    pub(crate) fn allocated(&self) -> (usize, u64) {
        self.allocator().as_ref().map_or((0, 0), |allocator| {
            let report = allocator.generate_report();
            (report.allocations.len(), report.total_allocated_bytes)
        })
    }

    pub fn mark_hung(&self) {
        self.hung.store(true, Ordering::Release);
    }

    pub fn is_hung(&self) -> bool {
        self.hung.load(Ordering::Acquire)
    }

    /// Record a checkpoint carrying `marker` (any nonzero value; the
    /// executor packs the frame and the pass) if checkpoints are enabled.
    pub fn checkpoint(&self, cmd: vk::CommandBuffer, marker: usize) {
        if let Some(checkpoints) = &self.checkpoints {
            unsafe { checkpoints.cmd_set_checkpoint(cmd, marker as *const c_void) };
        }
    }

    /// After a device loss, the last checkpoint marker each watched
    /// pipeline stage reached on the queue (top of pipe: the last work
    /// started; bottom of pipe: the last finished). Empty without the
    /// extension. Valid only once the device is lost (the extension's
    /// rule).
    pub fn checkpoint_data(&self) -> Vec<(vk::PipelineStageFlags, usize)> {
        let Some(checkpoints) = &self.checkpoints else {
            return Vec::new();
        };
        unsafe {
            let mut data = vec![vk::CheckpointDataNV::default(); checkpoints.get_queue_checkpoint_data_len(self.queue)];
            checkpoints.get_queue_checkpoint_data(self.queue, &mut data);
            data.iter().map(|d| (d.stage, d.p_checkpoint_marker as usize)).collect()
        }
    }
}

/// The pipeline cache's data as the process's last device left it, for the
/// next device. The driver checks its header and starts empty on data of
/// another GPU or driver.
static PIPELINES: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// The directory of the pipeline cache files, once [`keep_pipelines_on_disk`]
/// set it, and when that run began.
static PIPELINES_DIR: OnceLock<(PathBuf, SystemTime)> = OnceLock::new();

/// The pipeline cache files' total size: past it, the files least recently
/// used go ([`evict_pipeline_files`]).
pub const PIPELINES_CAP: u64 = 64 << 20;

/// Keep pipelines on disk between runs, one cache file per pipeline in
/// `assemble-engine/pipelines/` of the user's cache directory
/// (`$XDG_CACHE_HOME`, else `~/.cache`; `%LOCALAPPDATA%` on Windows).
/// A pipeline found there is not compiled again: the driver keys each entry
/// by the pipeline's whole state and rejects data of another GPU or driver,
/// so a stale file costs a compile, never a wrong pipeline. A file's mtime
/// is when a run last used it, and [`evict_pipeline_files`] keeps the files
/// under [`PIPELINES_CAP`] by dropping the oldest.
///
/// The client calls it; tests do not, so they neither read nor write the
/// files. Without the files every start creates its pipelines anew: 125
/// for Skirmish's scene, 10 s on an RTX 3060 Ti whose driver cache missed
/// every time (2026-12-23; 0.2 s from the cache).
pub fn keep_pipelines_on_disk() {
    if let Some(dir) = cache_dir("pipelines")
        && std::fs::create_dir_all(&dir).is_ok()
    {
        let _ = PIPELINES_DIR.set((dir, SystemTime::now()));
    }
}

/// `assemble-engine/<name>` in the user's cache directory
/// (`$XDG_CACHE_HOME`, else `~/.cache`; `%LOCALAPPDATA%` on Windows).
pub(crate) fn cache_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .map(|base| base.join("assemble-engine").join(name))
}

/// A pipeline cache that starts from [`PIPELINES`].
fn pipeline_cache(device: &ash::Device) -> Result<vk::PipelineCache> {
    let kept = PIPELINES.lock().unwrap_or_else(|p| p.into_inner());
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&kept);
    unsafe { device.create_pipeline_cache(&info, None) }.context("vkCreatePipelineCache")
}

/// The key of a pipeline's cache file: a hash of its shaders' SPIR-V and
/// specialization data. It need not cover the rest of the pipeline's state:
/// variants of one set of shaders share a file, which holds them all.
pub fn pipeline_key(parts: &[&[u8]]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    for part in parts {
        part.hash(&mut h);
    }
    h.finish()
}

impl GpuDevice {
    /// Run `create` (a `vkCreate*Pipelines` call) with the pipeline cache to
    /// make the pipeline keyed `key` ([`pipeline_key`]) through. After
    /// [`keep_pipelines_on_disk`] that is a cache of its own read from the
    /// key's file, written back when the pipeline added to it and touched
    /// when not; otherwise the device's [`GpuDevice::pipeline_cache`].
    pub fn with_pipeline_cache<T>(&self, key: u64, create: impl FnOnce(vk::PipelineCache) -> T) -> T {
        let Some((dir, _)) = PIPELINES_DIR.get() else {
            return create(self.pipeline_cache);
        };
        let path = dir.join(format!("{key:016x}.bin"));
        let old = std::fs::read(&path).ok();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(old.as_deref().unwrap_or_default());
        let Ok(cache) = (unsafe { self.device.create_pipeline_cache(&info, None) }) else {
            return create(self.pipeline_cache);
        };
        let made = create(cache);
        if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(cache) } {
            let written = if old.as_deref() == Some(&data[..]) {
                std::fs::File::options()
                    .write(true)
                    .open(&path)
                    .and_then(|f| f.set_modified(SystemTime::now()))
                    .map_err(anyhow::Error::from)
            } else {
                write_atomically(&path, &data)
            };
            if let Err(e) = written {
                eprintln!("warning: pipeline cache {}: {e:#}", path.display());
            }
        }
        unsafe { self.device.destroy_pipeline_cache(cache, None) };
        made
    }
}

/// Write `data` to `path` through a temporary file and a rename, so a reader
/// (another client starting) never sees half a file.
fn write_atomically(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

/// Keep the pipeline cache files under [`PIPELINES_CAP`]: drop the least
/// recently used ones, never one this run used, and temporary files a
/// crashed writer left an hour or more ago. The render thread calls it
/// after its first frame, when the scene's pipelines are made.
pub fn evict_pipeline_files() {
    let Some((dir, began)) = PIPELINES_DIR.get() else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let (Ok(meta), path) = (entry.metadata(), entry.path()) else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        if path.extension().is_some_and(|e| e == "bin") {
            files.push((path, meta.len(), modified));
        } else if modified.elapsed().is_ok_and(|age| age.as_secs() >= 3600) {
            let _ = std::fs::remove_file(path);
        }
    }
    for path in least_recently_used(files, PIPELINES_CAP, *began) {
        let _ = std::fs::remove_file(path);
    }
}

/// The files (path, size, last used) to drop, oldest first, to bring their
/// total to `cap` or under; files used since `began` stay.
pub fn least_recently_used(mut files: Vec<(PathBuf, u64, SystemTime)>, cap: u64, began: SystemTime) -> Vec<PathBuf> {
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.2);
    let mut drop = Vec::new();
    for (path, size, used) in files {
        if total <= cap || used >= began {
            break;
        }
        total -= size;
        drop.push(path);
    }
    drop
}

impl Drop for GpuDevice {
    fn drop(&mut self) {
        self.wait_idle();
        unsafe {
            if let Ok(data) = self.device.get_pipeline_cache_data(self.pipeline_cache) {
                *PIPELINES.lock().unwrap_or_else(|p| p.into_inner()) = data;
            }
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
        }
        // The allocator must free its memory blocks before the device goes.
        drop(self.allocator().take());
        unsafe { self.device.destroy_device(None) };
    }
}

/// Turn a Vulkan error into an error report. Device loss is fatal: there is
/// no recovery path (the render thread exits and the run reports it, with
/// the checkpoints' passes when the device has them). The loss keeps its
/// `vk::Result` in the chain ([`is_device_lost`]).
pub fn fatal(err: vk::Result) -> anyhow::Error {
    if err == vk::Result::ERROR_DEVICE_LOST {
        anyhow::Error::new(err).context("Vulkan device lost (fatal: device-loss recovery is not implemented)")
    } else {
        anyhow!("{err:?}")
    }
}

/// `err` is, or wraps, `VK_ERROR_DEVICE_LOST` (through [`fatal`] or a `?`
/// on a `vk::Result`).
pub fn is_device_lost(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|e| e.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn eviction_drops_the_least_recently_used_but_none_of_this_run() {
        let t = |s| SystemTime::UNIX_EPOCH + Duration::from_secs(s);
        let f = |name: &str, size, used| (PathBuf::from(name), size, t(used));
        let files = vec![f("c", 30, 30), f("a", 30, 10), f("now", 30, 100), f("b", 30, 20)];
        // 120 bytes, cap 60: the two oldest go.
        assert_eq!(
            least_recently_used(files.clone(), 60, t(50)),
            [PathBuf::from("a"), "b".into()]
        );
        // Under the cap: nothing goes.
        assert!(least_recently_used(files.clone(), 120, t(50)).is_empty());
        // Cap 0: all but this run's file.
        assert_eq!(least_recently_used(files, 0, t(50)).len(), 3);
    }
}
