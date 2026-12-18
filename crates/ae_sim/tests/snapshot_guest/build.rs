//! Exports `ae_wasm::InstanceSetBuilder` needs: the heap owner's allocator and
//! constructors, and every instance's stack pointer and TLS setup; and the
//! memory's maximum.
fn main() {
    for export in [
        "malloc",
        "free",
        "__wasm_call_ctors",
        "__stack_pointer",
        "__tls_base",
        "__tls_size",
        "__tls_align",
        "__wasm_init_tls",
    ] {
        println!("cargo:rustc-link-arg=--export={export}");
    }
    // The sim creates the memory at its final size, 4 GiB (65,536 pages);
    // without this the target declares a 1 GiB maximum.
    println!("cargo:rustc-link-arg=--max-memory=4294967296");
}
