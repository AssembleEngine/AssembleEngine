//! Validate a linked SDK guest before distributing it for snapshot play.
use anyhow::{Result, bail, ensure};
use wasmparser::{ExternalKind, Operator, Parser, Payload, TypeRef, ValType};

pub fn run(args: &[String]) -> Result<()> {
    ensure!(args.len() <= 1, "usage: ae-tool check-snapshot [GAME|FILE.wasm]");
    let game = args.first().map_or("skirmish", String::as_str);
    check(&ae_sim::build::game(game)?)?;
    println!("check-snapshot passed for {game}");
    Ok(())
}

fn check(bytes: &[u8]) -> Result<()> {
    let mut function = 0;
    let mut start = None;
    let mut mutable = Vec::new();
    let mut exports = Vec::new();
    let mut memories = 0;
    for item in Parser::new(0).parse_all(bytes) {
        match item? {
            Payload::ImportSection(imports) => {
                for import in imports.into_imports() {
                    match import?.ty {
                        TypeRef::Func(_) => function += 1,
                        TypeRef::Memory(ty) if ty.shared && !ty.memory64 => memories += 1,
                        _ => bail!("unsupported snapshot import"),
                    }
                }
            }
            Payload::MemorySection(_) => bail!("expected only imported shared memory"),
            Payload::GlobalSection(items) => {
                for (index, item) in items.into_iter().enumerate() {
                    let ty = item?.ty;
                    if ty.mutable {
                        ensure!(ty.content_type == ValType::I32, "unsupported global type");
                        mutable.push(index as u32);
                    }
                }
            }
            Payload::ExportSection(items) => {
                for item in items {
                    let e = item?;
                    if e.kind == ExternalKind::Global && matches!(e.name, "__stack_pointer" | "__tls_base") {
                        exports.push(e.index);
                    }
                }
            }
            Payload::StartSection { func, .. } => start = Some(func),
            Payload::CodeSectionEntry(body) => {
                for op in body.get_operators_reader()? {
                    match op? {
                        Operator::MemoryGrow { .. } => bail!("memory.grow in function {function}"),
                        Operator::TableSet { .. }
                        | Operator::TableGrow { .. }
                        | Operator::TableCopy { .. }
                        | Operator::TableFill { .. }
                        | Operator::TableInit { .. }
                        | Operator::ElemDrop { .. } => bail!("table mutation in function {function}"),
                        Operator::DataDrop { .. } if start != Some(function) => {
                            bail!("data.drop outside startup in function {function}")
                        }
                        _ => (),
                    }
                }
                function += 1;
            }
            _ => (),
        }
    }
    exports.sort_unstable();
    ensure!(
        memories == 1 && mutable.len() == 2 && mutable == exports,
        "snapshot requires one shared memory and only __stack_pointer and __tls_base mutable globals"
    );
    Ok(())
}

#[test]
fn snapshot_rejects_memory_growth() {
    // A code section with one function containing memory.grow 0.
    let err = check(b"\0asm\x01\0\0\0\x03\x02\x01\0\x0a\x09\x01\x07\0\x41\0\x40\0\x1a\x0b").unwrap_err();
    assert!(err.to_string().contains("memory.grow"), "{err}");
}
