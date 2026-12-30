use ae_ui::module::{HasUi, Projector, UiExports, UiHost, ViewCamera};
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
fn declares_models_projects_points_and_returns_commands() -> Result<()> {
    let imports = r#"
      (import "ae_ui" "project" (func $project (param i32 i32 i32) (result i32)))
      (import "ae_ui" "inbox_size" (func $inbox (result i32)))
    "#;
    // Two points, (1, 2) and (3, 4), projected: the first to (10, 20), the
    // second (behind the camera) to NaN.
    let update = r#"
      i32.const 8192 f32.const 1 f32.store
      i32.const 8196 f32.const 2 f32.store
      i32.const 8200 f32.const 3 f32.store
      i32.const 8204 f32.const 4 f32.store
      i32.const 8192 i32.const 2 i32.const 8300 call $project i32.const 2 i32.ne if unreachable end
      i32.const 8300 f32.load f32.const 10 f32.ne if unreachable end
      i32.const 8304 f32.load f32.const 20 f32.ne if unreachable end
      i32.const 8308 f32.load i32.const 8308 f32.load f32.eq if unreachable end
      call $inbox i32.eqz if unreachable end
    "#;
    let (mut store, ui) = start(&wasm(imports, update, ae_ui_sdk::VERSION)?)?;
    let ui = ui.expect("a UI");
    let declaration = ui.init(&mut store)?;
    let hud = &declaration.models[0];
    assert_eq!(hud.fields["clock"], Type::String);
    assert_eq!(hud.events, ["pick"]);
    let projector: Projector = Arc::new(|x: f32, y: f32| (x < 2.0).then_some([x * 10.0, y * 10.0]));
    let commands = ui.update(&mut store, Some(projector), &[Event::Started])?;
    assert_eq!(commands[0], Command::open("ui/hud.rml"));
    assert_eq!(commands[1], Command::set("hud", "clock", "00:01"));
    // No projector and no events: the guest's checks trap.
    assert!(ui.update(&mut store, None, &[]).is_err());
    Ok(())
}

/// `camera` writes the matrix (16 floats) and the drawable's size (2) and
/// returns 18; without a camera it returns 0. The guest checks what it
/// got and traps otherwise.
#[test]
fn gives_the_camera_when_there_is_one() -> Result<()> {
    let imports = r#"(import "ae_ui" "camera" (func $camera (param i32) (result i32)))"#;
    // Matrix entry k is k + 0.5; the size 800 x 450.
    let with = r#"
      i32.const 8192 call $camera i32.const 18 i32.ne if unreachable end
      i32.const 8192 f32.load f32.const 0.5 f32.ne if unreachable end
      i32.const 8252 f32.load f32.const 15.5 f32.ne if unreachable end
      i32.const 8256 f32.load f32.const 800 f32.ne if unreachable end
      i32.const 8260 f32.load f32.const 450 f32.ne if unreachable end
    "#;
    let without = r#"i32.const 8192 call $camera if unreachable end"#;
    let (mut store, ui) = start(&wasm(imports, without, ae_ui_sdk::VERSION)?)?;
    let ui = ui.expect("a UI");
    ui.init(&mut store)?;
    ui.update(&mut store, None, &[])?;
    let (mut store, ui) = start(&wasm(imports, with, ae_ui_sdk::VERSION)?)?;
    let ui = ui.expect("a UI");
    ui.init(&mut store)?;
    ensure!(ui.update(&mut store, None, &[]).is_err(), "no camera: the guest traps");
    store.data_mut().0.set_camera(Some(ViewCamera {
        matrix: std::array::from_fn(|k| k as f32 + 0.5),
        size: [800.0, 450.0],
    }));
    ui.update(&mut store, None, &[])?;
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
    let range = ui.unwrap().update(&mut store, None, &[]).unwrap_err();
    ensure!(format!("{range:#}").contains("outside memory"), "{range:#}");
    Ok(())
}

#[test]
fn a_module_of_another_abi_version_is_refused_and_one_without_a_ui_has_none() -> Result<()> {
    let error = start(&wasm("", "", 5)?).err().expect("a version 5 module is refused");
    assert!(
        format!("{error:#}").contains(&format!("UI module ABI 5, expected {}", ae_ui_sdk::VERSION)),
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
            desktop: 1.5,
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
            {"event": "viewport", "width": 1600, "height": 900, "desktop": 1.5},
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
