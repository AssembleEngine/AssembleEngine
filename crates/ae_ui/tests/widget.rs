use ae_ui::widget::Layout;
use ae_ui::widget::{Compiled, Sandbox};
use ae_ui_sdk::Text;
use ae_view::{RowState, ViewTable};
use anyhow::{Result, ensure};
use std::fmt::Write as _;
use std::sync::Arc;

const DECLARATION: &str =
    r#"{"panels":[{"anchor":"top_left","title":"Test","items":[{"id":7,"kind":"button","text":"Ready"}]}]}"#;
const DELTA: &str = r#"{"text":[{"id":7,"text":"<img src='something'>"}]}"#;

fn literal(text: &str, address: u32) -> (String, u64) {
    let mut escaped = String::new();
    for byte in text.bytes() {
        write!(escaped, "\\{byte:02x}").unwrap();
    }
    let segment = format!("(data (i32.const {address}) \"{escaped}\")");
    (segment, (text.len() as u64) << 32 | u64::from(address))
}

fn compile(sandbox: &Sandbox, imports: &str, pages: u32, declaration: &str, update: &str) -> Result<Compiled> {
    let (document, document_ptr) = literal(declaration, 0);
    let (delta, delta_ptr) = literal(DELTA, 1024);
    let wasm = wat::parse_str(format!(
        r#"
        (module
          {imports}
          (memory (export "memory") {pages})
          {document}
          {delta}
          (func (export "ae_ui_version") (result i32) i32.const 1)
          (func (export "ae_ui_declare") (result i64) i64.const {document_ptr})
          (func (export "ae_ui_update") (param i32) (result i64)
            {update}
            i64.const {delta_ptr}))
    "#
    ))?;
    sandbox.compiler().compile(&wasm)
}

#[test]
fn exposes_only_masked_view_data_and_validates_model_changes() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let imports = r#"
      (import "ae_ui" "view_tick" (func $tick (result i64)))
      (import "ae_ui" "view_row" (func $row (param i32) (result i64)))
      (import "ae_ui" "view_word" (func $word (param i32 i32) (result i64)))
    "#;
    let update = r#"
      local.get 0 i32.const 7 i32.ne if unreachable end
      call $tick i64.const 37 i64.ne if unreachable end
      i32.const 0 call $row i64.const 4294967301 i64.ne if unreachable end
      i32.const 1 call $row i64.const -1 i64.ne if unreachable end
      i32.const 0 i32.const 0 call $word i64.const 123 i64.ne if unreachable end
      i32.const 0 i32.const 1 call $word i64.const -1 i64.ne if unreachable end
      i32.const 0 i32.const -1 call $word i64.const -1 i64.ne if unreachable end
    "#;
    let module = compile(&sandbox, imports, 1, DECLARATION, update)?;
    let (mut guest, mut layout) = sandbox.instantiate(&module)?;
    let view = Arc::new(ViewTable {
        tick: 37,
        ids: vec![5],
        state: vec![RowState::Seen],
        mask: vec![1],
        columns: vec![vec![123], vec![456]],
        fields: vec![0, 2],
    });
    assert!(layout.is_button(7));
    assert!(layout.apply(guest.update(Some(view), Some(7), &[])?.text)?);
    assert_eq!(layout.values()[1], "<img src='something'>");
    assert!(!Layout::compose([(0, 1, &layout)]).contains("<img"));
    assert!(guest.update(None, Some(7), &[]).is_err());

    let original = layout.values().to_vec();
    let invalid = vec![
        Text {
            id: 7,
            text: "Valid".into(),
        },
        Text {
            id: 99,
            text: "Unknown".into(),
        },
    ];
    assert!(layout.apply(invalid).is_err());
    assert_eq!(layout.values(), original);
    Ok(())
}

#[test]
fn rejects_forbidden_imports_and_bounds_memory_execution_and_output() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let forbidden = compile(
        &sandbox,
        r#"(import "wasi_snapshot_preview1" "fd_write" (func))"#,
        1,
        DECLARATION,
        "",
    )?;
    assert!(sandbox.instantiate(&forbidden).is_err());

    let too_large = compile(&sandbox, "", 129, DECLARATION, "")?;
    assert!(sandbox.instantiate(&too_large).is_err());
    let grows = compile(
        &sandbox,
        "",
        1,
        DECLARATION,
        "i32.const 128 memory.grow i32.const -1 i32.ne if unreachable end",
    )?;
    let (mut grows, _) = sandbox.instantiate(&grows)?;
    grows.update(None, None, &[])?;

    let loops = compile(&sandbox, "", 1, DECLARATION, "(loop br 0)")?;
    let (mut loops, _) = sandbox.instantiate(&loops)?;
    let fuel = loops.update(None, None, &[]).unwrap_err();
    ensure!(format!("{fuel:#}").contains("fuel"), "{fuel:#}");

    let bad_output = compile(&sandbox, "", 1, DECLARATION, "i64.const 8589934591 return")?;
    let (mut bad_output, _) = sandbox.instantiate(&bad_output)?;
    let range = bad_output.update(None, None, &[]).unwrap_err();
    assert!(format!("{range:#}").contains("outside memory"));

    let duplicate_id = DECLARATION.replace(
        r#"{"id":7,"kind":"button","text":"Ready"}"#,
        r#"{"id":7,"kind":"button","text":"Ready"},{"id":7,"kind":"label","text":"Duplicate"}"#,
    );
    let bad_layout = compile(&sandbox, "", 1, &duplicate_id, "")?;
    assert!(sandbox.instantiate(&bad_layout).is_err());
    Ok(())
}
