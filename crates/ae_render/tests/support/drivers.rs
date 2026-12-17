//! Keeps the Vulkan drivers loaded between a test binary's tests.

use ae_render::device::GpuInstance;
use std::sync::OnceLock;

/// Hold one spare instance until the test process ends.
///
/// Each test makes and destroys an instance of its own, so that its validation
/// messages are its own and the layer checks what it left behind. Without a
/// spare one the drivers would be unloaded after each test, and on arm64 glibc
/// (2.39 to 2.44) does not get back all the static TLS of a library it
/// unloads: after some 16 tests the NVIDIA driver failed to load ("cannot
/// allocate memory in static TLS block"). The test harness has no `main` of
/// ours to own the spare, hence the static. It has no validation layer.
pub fn keep_loaded() {
    static SPARE: OnceLock<GpuInstance> = OnceLock::new();
    SPARE.get_or_init(|| GpuInstance::new(&[], Some(false)).expect("Vulkan instance"));
}
