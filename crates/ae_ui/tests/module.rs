use ae_ui::module::{Compiled, Sandbox};
use ae_ui_sdk::{Command, Event, Type};
use ae_view::{RowState, ViewTable};
use anyhow::{Result, ensure};
use std::fmt::Write as _;
use std::sync::Arc;

const DECLARATION: &str = r#"{"models":[{"name":"hud","fields":{"clock":"string","roster":{"list":{"struct":{"id":"int"}}}},"events":["pick"]}]}"#;
const COMMANDS: &str =
    r#"[{"command":"open","document":"ui/hud.rml"},{"command":"set","model":"hud","field":"clock","value":"00:01"}]"#;

fn literal(text: &str, address: u32) -> (String, u64) {
    let mut escaped = String::new();
    for byte in text.bytes() {
        write!(escaped, "\\{byte:02x}").unwrap();
    }
    let segment = format!("(data (i32.const {address}) \"{escaped}\")");
    (segment, (text.len() as u64) << 32 | u64::from(address))
}

fn compile(sandbox: &Sandbox, imports: &str, pages: u32, update: &str) -> Result<Compiled> {
    let (declaration, declaration_ptr) = literal(DECLARATION, 0);
    let (commands, commands_ptr) = literal(COMMANDS, 1024);
    let wasm = wat::parse_str(format!(
        r#"
        (module
          {imports}
          (memory (export "memory") {pages})
          {declaration}
          {commands}
          (func (export "ae_ui_version") (result i32) i32.const 4)
          (func (export "ae_ui_init") (result i64) i64.const {declaration_ptr})
          (func (export "ae_ui_update") (result i64)
            {update}
            i64.const {commands_ptr}))
    "#
    ))?;
    sandbox.compiler().compile(&wasm)
}

#[test]
fn declares_models_reads_masked_view_data_and_returns_commands() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let imports = r#"
      (import "ae_ui" "view_tick" (func $tick (result i64)))
      (import "ae_ui" "view_row" (func $row (param i32) (result i64)))
      (import "ae_ui" "view_word" (func $word (param i32 i32) (result i64)))
      (import "ae_ui" "view_screen" (func $screen (param i32) (result i64)))
      (import "ae_ui" "inbox_size" (func $inbox (result i32)))
    "#;
    let update = r#"
      i32.const 0 call $screen i64.const 4704009811922386944 i64.ne if unreachable end
      i32.const 1 call $screen i64.const -1 i64.ne if unreachable end
      call $inbox i32.eqz if unreachable end
      call $tick i64.const 37 i64.ne if unreachable end
      i32.const 0 call $row i64.const 4294967301 i64.ne if unreachable end
      i32.const 1 call $row i64.const -1 i64.ne if unreachable end
      i32.const 0 i32.const 0 call $word i64.const 123 i64.ne if unreachable end
      i32.const 0 i32.const 1 call $word i64.const -1 i64.ne if unreachable end
      i32.const 0 i32.const -1 call $word i64.const -1 i64.ne if unreachable end
    "#;
    let module = compile(&sandbox, imports, 1, update)?;
    let (mut module, declaration) = sandbox.instantiate(&module)?;
    let hud = &declaration.models[0];
    assert_eq!(hud.fields["clock"], Type::String);
    assert_eq!(hud.events, ["pick"]);
    let view = Arc::new(ViewTable {
        tick: 37,
        ids: vec![5],
        state: vec![RowState::Seen],
        mask: vec![1],
        columns: vec![vec![123], vec![456]],
        fields: vec![0, 2],
    });
    // Row 0 at (12.5, 300) on the screen; a screen entry past the view's
    // rows is not read.
    let screen = Arc::from([Some([12.5, 300.0]), Some([1.0, 1.0])]);
    let commands = module.update(Some(view), Some(screen), &[Event::Started])?;
    assert_eq!(commands[0], Command::open("ui/hud.rml"));
    assert_eq!(commands[1], Command::set("hud", "clock", "00:01"));
    // No view and no events: the guest's checks trap.
    assert!(module.update(None, None, &[]).is_err());
    Ok(())
}

#[test]
fn rejects_foreign_imports_and_bounds_memory_execution_and_output() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let forbidden = compile(
        &sandbox,
        r#"(import "wasi_snapshot_preview1" "fd_write" (func))"#,
        1,
        "",
    )?;
    assert!(sandbox.instantiate(&forbidden).is_err());

    let too_large = compile(&sandbox, "", 4097, "")?;
    assert!(sandbox.instantiate(&too_large).is_err());
    let grows = compile(
        &sandbox,
        "",
        1,
        "i32.const 4096 memory.grow i32.const -1 i32.ne if unreachable end",
    )?;
    let (mut grows, _) = sandbox.instantiate(&grows)?;
    grows.update(None, None, &[])?;

    let loops = compile(&sandbox, "", 1, "(loop br 0)")?;
    let (mut loops, _) = sandbox.instantiate(&loops)?;
    let fuel = loops.update(None, None, &[]).unwrap_err();
    ensure!(format!("{fuel:#}").contains("fuel"), "{fuel:#}");

    let bad_output = compile(&sandbox, "", 1, "i64.const 8589934591 return")?;
    let (mut bad_output, _) = sandbox.instantiate(&bad_output)?;
    let range = bad_output.update(None, None, &[]).unwrap_err();
    assert!(format!("{range:#}").contains("outside memory"));
    Ok(())
}

#[test]
fn a_module_of_another_abi_version_is_refused() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let wasm = wat::parse_str(
        r#"(module (memory (export "memory") 1)
             (func (export "ae_ui_version") (result i32) i32.const 3)
             (func (export "ae_ui_init") (result i64) i64.const 0)
             (func (export "ae_ui_update") (result i64) i64.const 0))"#,
    )?;
    let compiled = sandbox.compiler().compile(&wasm)?;
    let error = sandbox
        .instantiate(&compiled)
        .err()
        .expect("a version 2 module is refused");
    assert!(
        format!("{error:#}").contains("UI module ABI 3, expected 4"),
        "{error:#}"
    );
    Ok(())
}

/// The input events as a module reads them: one JSON object each, tagged
/// by `event`.
#[test]
fn input_events_have_a_stable_wire_format() -> Result<()> {
    use ae_ui_sdk::{MouseButton, json};
    let events = [
        Event::Viewport {
            width: 1600,
            height: 900,
        },
        Event::Pointer {
            x: 800.0,
            y: 450.5,
            over_ui: false,
            mods: 2,
        },
        Event::PointerLeft,
        Event::Button {
            button: MouseButton::Right,
            down: false,
            x: 1.0,
            y: 2.0,
            mods: 0,
            click: true,
        },
        Event::Wheel {
            x: 1.0,
            y: 2.0,
            dx: 0.0,
            dy: -1.0,
            mods: 0,
        },
        Event::Key {
            key: 20,
            down: true,
            repeat: false,
            mods: 1,
        },
        Event::FocusLost,
    ];
    let wire = serde_json::to_value(&events)?;
    assert_eq!(
        wire,
        json!([
            {"event": "viewport", "width": 1600, "height": 900},
            {"event": "pointer", "x": 800.0, "y": 450.5, "over_ui": false, "mods": 2},
            {"event": "pointer_left"},
            {"event": "button", "button": "right", "down": false, "x": 1.0, "y": 2.0, "mods": 0, "click": true},
            {"event": "wheel", "x": 1.0, "y": 2.0, "dx": 0.0, "dy": -1.0, "mods": 0},
            {"event": "key", "key": 20, "down": true, "repeat": false, "mods": 1},
            {"event": "focus_lost"},
        ])
    );
    assert_eq!(serde_json::from_value::<Vec<Event>>(wire)?, events);
    assert_eq!(ae_ui_sdk::key::letter('i'), Some(20));
    Ok(())
}

#[test]
fn claim_and_select_have_a_stable_wire_format() -> Result<()> {
    use ae_ui_sdk::{MouseButton, json};
    let commands = vec![
        Command::claim(&[MouseButton::Left, MouseButton::X2], true),
        Command::select([7, 11]),
    ];
    let wire = serde_json::to_value(&commands)?;
    assert_eq!(
        wire,
        json!([
            {"command": "claim", "buttons": ["left", "x2"], "wheel": true},
            {"command": "select", "ids": [7, 11]},
        ])
    );
    assert_eq!(serde_json::from_value::<Vec<Command>>(wire)?, commands);
    Ok(())
}
