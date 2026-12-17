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
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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
    // Safety: `user` is the `ValidationCounters` of a `GpuInstance`, which
    // outlives its messenger, or of a `SharedInstance`, which is never freed.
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

/// What an instance is created with: two callers that ask for the same get
/// the same `VkInstance`.
#[derive(Clone, PartialEq, Eq)]
struct InstanceKey {
    extensions: Vec<CString>,
    validation: bool,
    sync_validation: bool,
    gpu_assisted: bool,
}

/// A `VkInstance`, made once per [`InstanceKey`] and never destroyed.
///
/// The process keeps it because destroying the last instance unloads the
/// drivers, and on arm64 glibc (2.39 to 2.44) does not get back all the
/// static TLS of a library it unloads: after some 16 instances made and
/// destroyed in turn the NVIDIA driver failed to load ("cannot allocate
/// memory in static TLS block").
struct SharedInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    validation: bool,
    debug_utils_enabled: bool,
    gpu_assisted: bool,
    /// The messages of the instance's creation.
    created: Arc<ValidationCounters>,
}

static INSTANCES: Mutex<Vec<(InstanceKey, Arc<SharedInstance>)>> = Mutex::new(Vec::new());

/// Instance-level state; may be created on the main thread (surface
/// creation) and shared with the render thread. The `VkInstance` is the
/// process's ([`SharedInstance`]); the messenger and its counters are this
/// value's own, so they count from its creation to its drop. Two values of
/// one configuration alive at once each count the messages of both.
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

/// The messenger's settings. `counters` must outlive the messenger.
fn messenger_info(counters: &Arc<ValidationCounters>) -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
        .user_data(Arc::as_ptr(counters) as *mut c_void)
}

impl SharedInstance {
    /// The process's instance for `key`, made on the first call.
    fn get(key: InstanceKey) -> Result<Arc<Self>> {
        let mut instances = INSTANCES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, shared)) = instances.iter().find(|(k, _)| *k == key) {
            return Ok(shared.clone());
        }
        let shared = Arc::new(Self::create(&key)?);
        instances.push((key, shared.clone()));
        Ok(shared)
    }

    fn create(key: &InstanceKey) -> Result<Self> {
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
        let want_validation = key.validation;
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
        let want_sync = validation && key.sync_validation;
        if want_sync && !has_validation_features {
            eprintln!("[vulkan] synchronization validation unavailable: the layer lacks VK_EXT_validation_features");
        }
        let sync_validation = want_sync && has_validation_features;
        // GPU-assisted validation (M15 F): the layer runs shader-side checks
        // (a descriptor read past what the set binds is reported). It is
        // slow and is meant for one test at a time, not with sync validation.
        let want_gpu_av = validation && key.gpu_assisted;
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

        let mut extension_names: Vec<*const c_char> = key.extensions.iter().map(|name| name.as_ptr()).collect();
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
        let mut messenger_info = messenger_info(&counters);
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
        Ok(Self {
            entry,
            instance,
            validation,
            debug_utils_enabled: has_debug_utils,
            gpu_assisted,
            created: counters,
        })
    }
}

impl GpuInstance {
    /// `extensions`: what the surface needs (empty for headless).
    /// `validation`: `None` reads `AE_VK_VALIDATION` (default: on in
    /// debug builds). The `VkInstance` is made on the first call with a
    /// configuration; its creation's messages count in every later value too.
    pub fn new(extensions: &[*const c_char], validation: Option<bool>) -> Result<Self> {
        let mut extensions: Vec<CString> = extensions
            .iter()
            .map(|name| unsafe { CStr::from_ptr(*name) }.to_owned())
            .collect();
        extensions.sort();
        extensions.dedup();
        let shared = SharedInstance::get(InstanceKey {
            extensions,
            validation: validation.unwrap_or_else(|| env_flag("AE_VK_VALIDATION", cfg!(debug_assertions))),
            sync_validation: env_flag("AE_VK_SYNC_VALIDATION", true),
            gpu_assisted: env_flag("AE_VK_GPU_AV", false),
        })?;
        let (entry, instance) = (shared.entry.clone(), shared.instance.clone());
        let counters = Arc::new(ValidationCounters {
            errors: AtomicU64::new(shared.created.errors()),
            warnings: AtomicU64::new(shared.created.warnings()),
            printed: AtomicU64::new(0),
        });
        let debug_utils = if shared.validation && shared.debug_utils_enabled {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info(&counters), None) }?;
            Some((loader, messenger))
        } else {
            None
        };
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        Ok(Self {
            entry,
            instance,
            validation: shared.validation,
            debug_utils_enabled: shared.debug_utils_enabled,
            gpu_assisted: shared.gpu_assisted,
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
        // The `VkInstance` stays: it is the process's ([`SharedInstance`]).
        if let Some((loader, messenger)) = self.debug_utils.take() {
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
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
    /// The most bytes of a storage buffer that a shader may bind.
    pub storage_buffer_range: u32,
    /// `textureCompressionBC` is enabled (BC1–BC7 model textures).
    pub texture_compression_bc: bool,
    /// `pipelineStatisticsQuery` is enabled (the profiler counts each
    /// pass's vertex, primitive and fragment work).
    pub pipeline_statistics: bool,
    /// A compute pipeline can pin 32-lane, full subgroups
    /// (`subgroupSizeControl` and `computeFullSubgroups` are enabled, 32 is in
    /// the size range for compute, eight subgroups fit a workgroup, and
    /// compute has the basic, ballot and arithmetic operations), as the
    /// tile-binned particle blend needs
    /// ([`crate::pipeline::compute_pipeline_subgroup32`]).
    pub compute_subgroups_32: bool,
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
            features13.subgroup_size_control == vk::TRUE
                && features13.compute_full_subgroups == vk::TRUE
                && (control.min_subgroup_size..=control.max_subgroup_size).contains(&32)
                && control
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && control.max_compute_workgroup_subgroups >= 8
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
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extensions)
            .enabled_features(&base_features)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);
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
            storage_buffer_range: properties.limits.max_storage_buffer_range,
            texture_compression_bc,
            pipeline_statistics,
            compute_subgroups_32,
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

/// A pipeline cache that starts from [`PIPELINES`].
fn pipeline_cache(device: &ash::Device) -> Result<vk::PipelineCache> {
    let kept = PIPELINES.lock().unwrap_or_else(|p| p.into_inner());
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&kept);
    unsafe { device.create_pipeline_cache(&info, None) }.context("vkCreatePipelineCache")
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
