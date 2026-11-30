use ae_ui::module::{HasUi, Rows, UiExports, UiHost, UiRows};
use ae_ui_sdk::{Command, Event, Type};
use anyhow::{Result, ensure};
use std::fmt::Write as _;
use std::sync::Arc;
use wasmtime::{Engine, Linker, Module, Store};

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

#[derive(Default)]
struct Host(UiHost);

impl HasUi for Host {
    fn ui(&self) -> &UiHost {
        &self.0
    }
    fn ui_mut(&mut self) -> &mut UiHost {
        &mut self.0
    }
}

/// One row (id 5, seen) with two columns, the second hidden.
struct OneRow;

impl UiRows for OneRow {
    fn tick(&self) -> u64 {
        37
    }
    fn len(&self) -> usize {
        1
    }
    fn row(&self, row: usize) -> Option<u64> {
        (row == 0).then_some(1 << 32 | 5)
    }
    fn columns(&self) -> usize {
        2
    }
    fn field(&self, column: usize) -> Option<u32> {
        [0, 2].get(column).copied()
    }
    fn word(&self, row: usize, column: usize) -> Option<u32> {
        (row == 0 && column == 0).then_some(123)
    }
}

fn wasm(imports: &str, update: &str, version: u32) -> Result<Vec<u8>> {
    let (declaration, declaration_ptr) = literal(DECLARATION, 0);
    let (commands, commands_ptr) = literal(COMMANDS, 1024);
    Ok(wat::parse_str(format!(
        r#"
        (module
          {imports}
          (memory (export "memory") 1)
          {declaration}
          {commands}
          (func (export "ae_ui_version") (result i32) i32.const {version})
          (func (export "ae_ui_init") (result i64) i64.const {declaration_ptr})
          (func (export "ae_ui_update") (result i64)
            {update}
            i64.const {commands_ptr}))
    "#
    ))?)
}

fn start(bytes: &[u8]) -> Result<(Store<Host>, Option<UiExports>)> {
    let engine = Engine::default();
    let mut linker = Linker::new(&engine);
    ae_ui::module::link(&mut linker)?;
    let mut store = Store::new(&engine, Host::default());
    let instance = linker.instantiate(&mut store, &Module::new(&engine, bytes)?)?;
    let ui = UiExports::find(&instance, &mut store)?;
    Ok((store, ui))
}

#[test]
fn declares_models_reads_masked_view_data_and_returns_commands() -> Result<()> {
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
    let (mut store, ui) = start(&wasm(imports, update, ae_ui_sdk::VERSION)?)?;
    let ui = ui.expect("a UI");
    let declaration = ui.init(&mut store)?;
    let hud = &declaration.models[0];
    assert_eq!(hud.fields["clock"], Type::String);
    assert_eq!(hud.events, ["pick"]);
    let rows: Rows = Arc::new(OneRow);
    // Row 0 at (12.5, 300) on the screen; a screen entry past the rows is
    // not read.
    let screen = Arc::from([Some([12.5, 300.0]), Some([1.0, 1.0])]);
    let commands = ui.update(&mut store, Some(rows), Some(screen), &[Event::Started])?;
    assert_eq!(commands[0], Command::open("ui/hud.rml"));
    assert_eq!(commands[1], Command::set("hud", "clock", "00:01"));
    // No rows and no events: the guest's checks trap.
    assert!(ui.update(&mut store, None, None, &[]).is_err());
    Ok(())
}

#[test]
fn rejects_foreign_imports_and_bad_output() -> Result<()> {
    let forbidden = wasm(
        r#"(import "wasi_snapshot_preview1" "fd_write" (func))"#,
        "",
        ae_ui_sdk::VERSION,
    )?;
    assert!(start(&forbidden).is_err());
    let (mut store, ui) = start(&wasm("", "i64.const 8589934591 return", ae_ui_sdk::VERSION)?)?;
    let range = ui.unwrap().update(&mut store, None, None, &[]).unwrap_err();
    ensure!(format!("{range:#}").contains("outside memory"), "{range:#}");
    Ok(())
}

#[test]
fn a_module_of_another_abi_version_is_refused_and_one_without_a_ui_has_none() -> Result<()> {
    let error = start(&wasm("", "", 4)?).err().expect("a version 4 module is refused");
    assert!(
        format!("{error:#}").contains("UI module ABI 4, expected 5"),
        "{error:#}"
    );
    let (_, ui) = start(&wat::parse_str(r#"(module (memory (export "memory") 1))"#)?)?;
    assert!(ui.is_none());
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
