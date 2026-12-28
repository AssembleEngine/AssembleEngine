//! Macros of the sim module SDK. Each one writes a record into the
//! `ae.schema` custom section (layout in `ae_abi`). Lengths and names are
//! known here; sizes, offsets and component ids need the compiler, so the
//! record is a byte template patched in a `const` block.

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::punctuated::Punctuated;
use syn::{Data, DeriveInput, Error, Fields, Ident, ItemFn, LitInt, Path, Token, parenthesized, parse_macro_input};

use ae_abi as abi;

/// Record bytes plus statements that patch type-dependent values into `__b`.
struct Record {
    bytes: Vec<u8>,
    patches: Vec<Tokens>,
}

impl Record {
    fn new(kind: u32) -> Self {
        let mut r = Record {
            bytes: Vec::new(),
            patches: Vec::new(),
        };
        r.u32(kind);
        r.u32(0); // length, fixed in finish()
        r
    }
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn raw_name(&mut self, s: &str) {
        self.bytes.extend_from_slice(s.as_bytes());
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
    }
    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.raw_name(s);
    }
    fn patch_u32(&mut self, value: Tokens) {
        let at = self.bytes.len();
        self.u32(0);
        self.patches
            .push(quote! { ::ae_sdk::abi::put_u32(&mut __b, #at, (#value) as u32); });
    }
    fn patch_u64(&mut self, value: Tokens) {
        let at = self.bytes.len();
        self.u64(0);
        self.patches
            .push(quote! { ::ae_sdk::abi::put_u64(&mut __b, #at, (#value) as u64); });
    }
    /// A `const` expression of type `[u8; N]`.
    fn finish(mut self) -> (usize, Tokens) {
        let len = self.bytes.len() as u32;
        self.bytes[4..8].copy_from_slice(&len.to_le_bytes());
        let n = self.bytes.len();
        let bytes = &self.bytes;
        let patches = &self.patches;
        (
            n,
            quote! { { let mut __b: [u8; #n] = [#(#bytes),*]; #(#patches)* __b } },
        )
    }
}

/// The section static. Only wasm builds get the link section; native builds
/// (SDK unit tests) keep the bytes as a plain const.
fn section_static(ident: &Ident, n: usize, value: Tokens) -> Tokens {
    quote! {
        #[used]
        #[allow(non_upper_case_globals)]
        #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
        static #ident: [u8; #n] = #value;
    }
}

fn parse_id(meta: &syn::meta::ParseNestedMeta) -> syn::Result<u64> {
    let lit: LitInt = meta.value()?.parse()?;
    lit.base10_parse()
}

/// `#[derive(Component)]` on a `#[repr(C)] #[derive(Clone, Copy)]` struct
/// with named fields.
///
/// * `#[component(id = N)]`: stable id (default: FNV-1a of the type name).
/// * `#[component(event)]`: the type is an event stream (implements
///   `ae_sdk::Event` instead of `ae_sdk::Component`).
/// * `#[component(event, command)]`: players may also send events of this
///   stream as commands (the runtime's tick inputs); implements
///   `ae_sdk::Command` too. One `u32` field is the
///   `#[field(sender)]`: the runtime writes the number of the player who
///   sent the command there, so that the game can refuse one for what is
///   not theirs. Whoever is in the game can send any bytes in the others.
/// * `#[component(view = "los")]`: the component's view class (`never`, the
///   default, `always`, `owner`, `los`, `radar`, `ghost`): what observers
///   may see of it, every field alike. A stream system gives each row a
///   level (`Run::stream_view`) and the SDK copies the components whose
///   class shows at it (`ae_sdk::stream::shows`); `never` ones never reach a
///   render world. Fields that need different classes go in separate
///   components. Events have none.
/// * `#[component(interpolated)]`: the engine keeps the component's value
///   at the end of the previous tick beside it, for the renderer to
///   interpolate from. Not for events.
/// * `#[component(singleton)]`: one value of the world, of no entity
///   (implements `ae_sdk::Singleton` instead of `ae_sdk::Component`). The
///   world has none until a system calls `ae_sdk::set_single`. Its view
///   class is `never` or `always`.
/// * `#[field(unhashed)]`, `#[field(unsynced)]`, `#[field(unsaved)]`: clear
///   the default flags.
/// * `#[field(bytes)]`: opaque bytes instead of a typed value.
#[proc_macro_derive(Component, attributes(component, field))]
pub fn derive_component(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    derive(input).unwrap_or_else(Error::into_compile_error).into()
}

fn derive(input: DeriveInput) -> syn::Result<Tokens> {
    let ty = &input.ident;
    if !input.generics.params.is_empty() {
        return Err(Error::new_spanned(&input.generics, "components cannot be generic"));
    }
    let mut repr_c = false;
    for attr in input.attrs.iter().filter(|a| a.path().is_ident("repr")) {
        attr.parse_nested_meta(|m| {
            if m.path.is_ident("C") || m.path.is_ident("transparent") {
                repr_c = true;
            }
            Ok(())
        })?;
    }
    if !repr_c {
        return Err(Error::new_spanned(
            ty,
            "components need #[repr(C)]: the host and other modules read their layout",
        ));
    }
    let name = ty.to_string();
    let mut id = abi::name_id(&name);
    let mut event = false;
    let mut command = false;
    let mut view = abi::VIEW_NEVER;
    let mut interpolated = false;
    let mut singleton = false;
    for attr in input.attrs.iter().filter(|a| a.path().is_ident("component")) {
        attr.parse_nested_meta(|m| {
            if m.path.is_ident("id") {
                id = parse_id(&m)?;
            } else if m.path.is_ident("event") {
                event = true;
            } else if m.path.is_ident("command") {
                command = true;
            } else if m.path.is_ident("interpolated") {
                interpolated = true;
            } else if m.path.is_ident("singleton") {
                singleton = true;
            } else if m.path.is_ident("view") {
                let lit: syn::LitStr = m.value()?.parse()?;
                view = abi::view_class(&lit.value())
                    .ok_or_else(|| m.error("view classes: never, always, owner, los, radar, ghost"))?;
            } else {
                return Err(
                    m.error("expected `id = N`, `event`, `command`, `interpolated`, `singleton` or `view = \"...\"`")
                );
            }
            Ok(())
        })?;
    }
    if command && !event {
        return Err(Error::new_spanned(
            ty,
            "`command` needs `event`: commands are events players send",
        ));
    }
    if event && interpolated {
        return Err(Error::new_spanned(
            ty,
            "events are not interpolated: only components are",
        ));
    }
    if event && view != abi::VIEW_NEVER {
        return Err(Error::new_spanned(
            ty,
            "events have no view class: only components reach views",
        ));
    }
    if singleton && (event || interpolated) {
        return Err(Error::new_spanned(
            ty,
            "a singleton is neither an event nor interpolated",
        ));
    }
    if singleton && !matches!(view, abi::VIEW_NEVER | abi::VIEW_ALWAYS) {
        return Err(Error::new_spanned(
            ty,
            "a singleton has no owner and no place: its view class is `never` or `always`",
        ));
    }
    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(ty, "components must be structs"));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(ty, "components need named fields"));
    };
    if fields.named.is_empty() {
        return Err(Error::new_spanned(
            ty,
            "components need at least one field (tags are not supported yet)",
        ));
    }

    let mut r = Record::new(abi::KIND_COMPONENT);
    r.u64(id);
    r.patch_u32(quote! { ::core::mem::size_of::<#ty>() });
    r.patch_u32(quote! { ::core::mem::align_of::<#ty>() });
    r.u32(
        if event { abi::COMPONENT_EVENT } else { 0 }
            | if command { abi::COMPONENT_COMMAND } else { 0 }
            | if interpolated { abi::COMPONENT_INTERPOLATED } else { 0 }
            | if singleton { abi::COMPONENT_SINGLETON } else { 0 }
            | view << abi::COMPONENT_VIEW_SHIFT,
    );
    r.u32(fields.named.len() as u32);
    r.u32(name.len() as u32);
    r.u32(0);
    r.raw_name(&name);
    let mut senders = 0;
    for field in &fields.named {
        let fname = field.ident.as_ref().unwrap();
        let fty = &field.ty;
        let fname_s = fname.to_string();
        let mut flags = abi::FIELD_DEFAULT;
        let mut bytes = false;
        for attr in field.attrs.iter().filter(|a| a.path().is_ident("field")) {
            attr.parse_nested_meta(|m| {
                if m.path.is_ident("unhashed") {
                    flags &= !abi::FIELD_HASHED;
                } else if m.path.is_ident("unsynced") {
                    flags &= !abi::FIELD_SYNCED;
                } else if m.path.is_ident("unsaved") {
                    flags &= !abi::FIELD_SAVED;
                } else if m.path.is_ident("bytes") {
                    bytes = true;
                } else if m.path.is_ident("sender") {
                    flags |= abi::FIELD_SENDER;
                    senders += 1;
                } else if m.path.is_ident("view") {
                    return Err(m.error(
                        "view classes are per component: `#[component(view = \"...\")]` (split fields that need different classes into their own component)",
                    ));
                } else {
                    return Err(m.error("expected `unhashed`, `unsynced`, `unsaved`, `bytes` or `sender`"));
                }
                Ok(())
            })?;
        }
        r.patch_u32(quote! { ::core::mem::offset_of!(#ty, #fname) });
        r.patch_u32(quote! { ::core::mem::size_of::<#fty>() });
        if bytes {
            r.u32(abi::FIELD_BYTES);
        } else {
            r.patch_u32(quote! { <#fty as ::ae_sdk::Field>::KIND });
        }
        r.u32(flags);
        r.u32(fname_s.len() as u32);
        r.u32(0);
        r.raw_name(&fname_s);
    }
    if senders != command as u32 {
        return Err(Error::new_spanned(
            ty,
            "a command stream has one `#[field(sender)]` (a u32: who sent it), and nothing else has",
        ));
    }
    let (n, value) = r.finish();
    let trait_path = if event {
        quote!(::ae_sdk::Event)
    } else if singleton {
        quote!(::ae_sdk::Singleton)
    } else {
        quote!(::ae_sdk::Component)
    };
    let sendable = command.then(|| quote!(unsafe impl ::ae_sdk::Command for #ty {}));
    let section = section_static(&format_ident!("__AE_SCHEMA_{}", ty), n, quote!(<#ty>::__AE_SCHEMA));
    Ok(quote! {
        impl #ty {
            #[doc(hidden)]
            pub const __AE_SCHEMA: [u8; #n] = #value;
        }
        unsafe impl #trait_path for #ty {
            const ID: u64 = #id;
            const NAME: &'static str = #name;
            const SCHEMA: &'static [u8] = &<#ty>::__AE_SCHEMA;
        }
        #sendable
        const _: () = {
            fn __ae_component_is_copy<T: ::core::marker::Copy + 'static>() {}
            fn __ae_check() { __ae_component_is_copy::<#ty>(); }
        };
        #section
    })
}

#[derive(Default)]
struct SystemArgs {
    terms: Vec<(Path, u32)>,
    /// Singletons, with `ACCESS_SINGLE` or `ACCESS_SINGLE_MUT`.
    singles: Vec<(Path, u32)>,
    emits: Vec<Path>,
    reads: Vec<Path>,
    gets: Vec<Path>,
    after: Vec<Ident>,
    mode: u32,
    cadence: (u32, u32, u32),
}

fn list<T: syn::parse::Parse>(m: &syn::meta::ParseNestedMeta) -> syn::Result<Vec<T>> {
    let content;
    parenthesized!(content in m.input);
    Ok(Punctuated::<T, Token![,]>::parse_terminated(&content)?
        .into_iter()
        .collect())
}

/// `#[system(...)]` on `fn name(run: &ae_sdk::Run)`. Exports
/// `ae_sys_name(desc: u32)` and records the declaration.
///
/// Arguments, any order: `write(A, ..)`, `read(B, ..)` (query terms, in the
/// order written), `without(C, ..)` (query terms the rows must not have; no
/// column), `emits(E, ..)`, `reads_events(E, ..)`, `get(T, ..)` (components
/// read of other entities during the run, not query terms),
/// `single(T, ..)`, `single_mut(T, ..)` (singletons, read, or written in
/// place too, by a system that is `serial` or has no query terms),
/// `after(system, ..)`, `serial`, and one cadence: `every(n)`,
/// `every(n, phase)`, `staggered(n)` or `once`.
///
/// `stream` makes a stream system: not scheduled in the tick, run by the
/// host on request to fill a render world (`Run::observer`,
/// `Run::stream_view`, `ae_sdk::StreamRow`). It may only read: `read` and
/// `without` terms and `get`s, no events, no cadence. Its ranges run on
/// several workers; with `serial` they run in order on one, after the other
/// stream systems', which a system that takes a channel's turn
/// (`ae_sdk::channel::begin`) must ask for.
#[proc_macro_attribute]
pub fn system(args: TokenStream, item: TokenStream) -> TokenStream {
    let func = parse_macro_input!(item as ItemFn);
    let mut a = SystemArgs::default();
    let parser = syn::meta::parser(|m| {
        let is = |s: &str| m.path.is_ident(s);
        if is("write") || is("read") {
            let access = if is("write") {
                abi::ACCESS_WRITE
            } else {
                abi::ACCESS_READ
            };
            for p in list::<Path>(&m)? {
                a.terms.push((p, access));
            }
        } else if is("without") {
            for p in list::<Path>(&m)? {
                a.terms.push((p, abi::ACCESS_WITHOUT));
            }
        } else if is("single") || is("single_mut") {
            let access = match is("single") {
                true => abi::ACCESS_SINGLE,
                false => abi::ACCESS_SINGLE_MUT,
            };
            for p in list::<Path>(&m)? {
                a.singles.push((p, access));
            }
        } else if is("emits") {
            a.emits.extend(list::<Path>(&m)?);
        } else if is("reads_events") {
            a.reads.extend(list::<Path>(&m)?);
        } else if is("get") {
            a.gets.extend(list::<Path>(&m)?);
        } else if is("after") {
            a.after.extend(list::<Ident>(&m)?);
        } else if is("serial") {
            a.mode = match a.mode {
                abi::MODE_STREAM => abi::MODE_STREAM_SERIAL,
                _ => abi::MODE_SERIAL,
            };
        } else if is("parallel") {
            a.mode = abi::MODE_PARALLEL;
        } else if is("stream") {
            a.mode = match a.mode {
                abi::MODE_SERIAL => abi::MODE_STREAM_SERIAL,
                _ => abi::MODE_STREAM,
            };
        } else if is("once") {
            a.cadence = (abi::CADENCE_ONCE, 0, 0);
        } else if is("every") || is("staggered") {
            let nums: Vec<u32> = list::<LitInt>(&m)?
                .iter()
                .map(|l| l.base10_parse())
                .collect::<syn::Result<_>>()?;
            a.cadence = match (is("every"), nums.as_slice()) {
                (true, [n]) => (abi::CADENCE_EVERY, *n, 0),
                (true, [n, p]) => (abi::CADENCE_EVERY, *n, *p),
                (false, [n]) => (abi::CADENCE_STAGGERED, *n, 0),
                _ => return Err(m.error("expected every(n), every(n, phase) or staggered(n)")),
            };
        } else {
            return Err(m.error("unknown system argument"));
        }
        Ok(())
    });
    parse_macro_input!(args with parser);
    system_impl(func, a).unwrap_or_else(Error::into_compile_error).into()
}

fn system_impl(func: ItemFn, a: SystemArgs) -> syn::Result<Tokens> {
    let name = &func.sig.ident;
    let name_s = name.to_string();
    if a.terms.len() + a.singles.len() > abi::MAX_TERMS {
        return Err(Error::new_spanned(
            name,
            format!("at most {} query terms and singletons", abi::MAX_TERMS),
        ));
    }
    if a.reads.len() > abi::MAX_EVENT_READS {
        return Err(Error::new_spanned(
            name,
            format!("at most {} event streams read", abi::MAX_EVENT_READS),
        ));
    }
    if a.gets.len() > abi::MAX_GETS {
        return Err(Error::new_spanned(
            name,
            format!("at most {} components read with `get`", abi::MAX_GETS),
        ));
    }
    let mut r = Record::new(abi::KIND_SYSTEM);
    for v in [
        abi::SYSTEM_RECORD_VERSION,
        a.mode,
        a.cadence.0,
        a.cadence.1,
        a.cadence.2,
        (a.terms.len() + a.singles.len()) as u32,
        a.emits.len() as u32,
        a.reads.len() as u32,
        a.gets.len() as u32,
        a.after.len() as u32,
        name_s.len() as u32,
        0,
    ] {
        r.u32(v);
    }
    r.raw_name(&name_s);
    for (ty, access) in &a.terms {
        r.patch_u64(quote! { <#ty as ::ae_sdk::Component>::ID });
        r.u32(*access);
        r.u32(0);
    }
    for (ty, access) in &a.singles {
        r.patch_u64(quote! { <#ty as ::ae_sdk::Singleton>::ID });
        r.u32(*access);
        r.u32(0);
    }
    for ty in &a.emits {
        r.patch_u64(quote! { <#ty as ::ae_sdk::Event>::ID });
    }
    for ty in &a.reads {
        r.patch_u64(quote! { <#ty as ::ae_sdk::Event>::ID });
    }
    for ty in &a.gets {
        r.patch_u64(quote! { <#ty as ::ae_sdk::Component>::ID });
    }
    for dep in &a.after {
        r.string(&dep.to_string());
    }
    let (n, value) = r.finish();
    let export = format_ident!("{}{}", abi::SYSTEM_EXPORT_PREFIX, name);
    let section = section_static(&format_ident!("__AE_SCHEMA_SYS_{}", name), n, value);
    // Copies of the records of every type the system names, in this crate:
    // a type's own record lives in its defining crate's object, which the
    // linker drops when nothing references it (an SDK event a game only
    // emits). The schema parser accepts identical duplicates.
    let types: Vec<&Path> = a
        .terms
        .iter()
        .chain(&a.singles)
        .map(|(t, _)| t)
        .chain(&a.emits)
        .chain(&a.reads)
        .chain(&a.gets)
        .collect();
    let uses = types.iter().enumerate().map(|(i, ty)| {
        let id = format_ident!("__AE_USES_{}_{}", name, i);
        quote! {
            #[used]
            #[allow(non_upper_case_globals)]
            #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
            static #id: [u8; <#ty>::__AE_SCHEMA.len()] = <#ty>::__AE_SCHEMA;
        }
    });
    Ok(quote! {
        #func
        #[doc(hidden)]
        #[unsafe(no_mangle)]
        pub extern "C" fn #export(desc: u32) {
            let run = unsafe { ::ae_sdk::Run::from_desc(desc) };
            #name(&run);
        }
        #section
        #(#uses)*
    })
}

/// One `schedule!` entry: a module system, or `host(name)` for a system the
/// engine provides (e.g. `host(nav)`).
enum Entry {
    Module(Ident),
    Host(Ident),
}

impl syn::parse::Parse for Entry {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        if name == "host" && input.peek(syn::token::Paren) {
            let content;
            parenthesized!(content in input);
            return Ok(Entry::Host(content.parse()?));
        }
        Ok(Entry::Module(name))
    }
}

/// `schedule!(a, host(nav), b)`: the registration order of the module's
/// systems and of the host systems it uses. Exactly one per module; every
/// module system must be listed.
#[proc_macro]
pub fn schedule(input: TokenStream) -> TokenStream {
    let entries = parse_macro_input!(input with Punctuated::<Entry, Token![,]>::parse_terminated);
    let mut r = Record::new(abi::KIND_ORDER);
    r.u32(entries.len() as u32);
    r.u32(0);
    let mut funcs = Vec::new();
    for e in &entries {
        match e {
            Entry::Module(n) => {
                r.string(&n.to_string());
                funcs.push(n);
            }
            Entry::Host(n) => r.string(&format!("{}{}", abi::HOST_SYSTEM_PREFIX, n)),
        }
    }
    let (n, value) = r.finish();
    let count = funcs.len();
    let section = section_static(&Ident::new("__AE_SCHEMA_ORDER", Span::call_site()), n, value);
    // Naming each function checks at compile time that the systems exist.
    quote! {
        const _: [fn(&::ae_sdk::Run); #count] = [#(#funcs),*];
        #section
    }
    .into()
}
