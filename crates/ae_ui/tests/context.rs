use ae_ui::{Button, Command, Context, Event, Value};
use ae_ui_sdk::{Declaration, Model, Type, json};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const STYLE: &str = r#"
    body { display: block; width: 100%; height: 100%; margin: 0;
        font-family: sans-serif; font-size: 20px; pointer-events: none; }
    div, p { display: block; }
    #panel { position: absolute; left: 80px; top: 12px; width: 64px;
        height: 24px; overflow: hidden; white-space: nowrap; background-color: #224466;
        pointer-events: auto; }
    p { margin: 0; white-space: pre; }
    button { display: block; position: absolute; left: 20px; top: 50px;
        width: 80px; height: 24px; pointer-events: auto; }
    input { position: absolute; left: 120px; top: 50px; width: 20px; height: 20px;
        pointer-events: auto; }
"#;

const DOCUMENT: &str = r#"
    <rml><head><link type="text/rcss" href="style.rcss"/><link type="text/rcss" href="../outside.rcss"/></head>
    <body data-model="hud">
        <p>One
Two</p>
        <div id="panel">{{title}}</div>
        <p data-for="item : items">{{item.name}}</p>
        <button id="pick" data-event-click="pick('first', 2)">Pick</button>
        <input id="armed" type="checkbox" data-checked="armed"/>
    </body></rml>"#;

fn declaration() -> Declaration {
    let item = Type::record([("name", Type::String)]);
    Declaration {
        models: vec![Model {
            name: "hud".into(),
            fields: [
                ("title", Type::String),
                ("items", Type::list(item)),
                ("armed", Type::Bool),
            ]
            .into_iter()
            .map(|(name, ty)| (name.into(), ty))
            .collect(),
            events: vec!["pick".into()],
        }],
    }
}

/// RmlUi allows one context per process; tests take turns.
static RUNTIME: Mutex<()> = Mutex::new(());

fn context(requested: Arc<Mutex<Vec<String>>>) -> Result<Context> {
    let files: BTreeMap<&str, &str> = [("ui/hud.rml", DOCUMENT), ("ui/style.rcss", STYLE)].into();
    Context::new(Box::new(move |path| {
        requested.lock().unwrap().push(path.into());
        files
            .get(path)
            .map(|text| text.as_bytes().to_vec())
            .ok_or_else(|| anyhow::anyhow!("missing"))
    }))
}

#[test]
fn validates_models_and_refuses_paths_outside_ui() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let requested = Arc::default();
    let mut ui = context(Arc::clone(&requested))?;
    let mut bad = declaration();
    bad.models[0].fields.insert("ev".into(), Type::Int);
    assert!(ui.declare(&bad).is_err());
    ui.declare(&declaration())?;

    ui.set("hud", "title", &json!("Ready"))?;
    ui.set("hud", "items", &json!([{ "name": "a" }, { "name": "b" }]))?;
    ui.set("hud", "items.1.name", &json!("c"))?;
    for (field, value) in [
        ("title", json!(7)),
        ("items", json!([{ "name": "a", "extra": 1 }])),
        ("items.5.name", json!("x")),
        ("missing", json!(1)),
    ] {
        assert!(ui.set("hud", field, &value).is_err(), "{field} = {value}");
    }
    assert_eq!(ui.get("hud", "title"), Some(json!("Ready")));
    assert_eq!(ui.get("hud", "items"), Some(json!([{ "name": "a" }, { "name": "c" }])));

    assert!(ui.apply(&Command::open("defs/hud.rml")).is_err());
    assert!(ui.apply(&Command::open("ui/missing.rml")).is_err());
    ui.apply(&Command::open("ui/hud.rml"))?;
    assert!(ui.apply(&Command::open("ui/hud.rml")).is_err(), "already open");
    assert!(ui.apply(&Command::hide("ui/other.rml")).is_err());
    {
        let requested = requested.lock().unwrap();
        assert!(requested.iter().all(|path| path.starts_with("ui/")), "{requested:?}");
        assert!(requested.contains(&"ui/style.rcss".to_string()));
    }

    // A reset drops models and documents so a module can declare again.
    ui.reset();
    assert_eq!(ui.get("hud", "title"), None);
    ui.declare(&declaration())?;
    ui.apply(&Command::open("ui/hud.rml"))?;
    Ok(())
}

#[test]
#[ignore = "needs installed sans-serif outline fonts"]
fn renders_bound_values_and_raises_markup_events() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    // Reinitialise in the same process after tearing down cached RmlUi meshes.
    for _ in 0..2 {
        let mut ui = context(Arc::default())?;
        ui.declare(&declaration())?;
        ui.apply(&Command::open("ui/hud.rml"))?;
        ui.set("hud", "title", &json!("One One One One"))?;
        ui.set("hud", "items", &json!([{ "name": "first" }, { "name": "second" }]))?;
        let first = ui.render([160, 100])?;
        assert!(first.vertices.iter().any(|v| v.msdf == 0));
        let text = first.vertices.iter().filter(|v| v.msdf != 0 && v.position[0] < 70.0);
        assert!(text.clone().any(|v| v.position[1] < 16.0));
        assert!(text.clone().any(|v| v.position[1] > 38.0));
        assert!(first.draws.iter().any(|draw| {
            draw.clip
                .is_some_and(|clip| clip.min == [80, 12] && clip.max == [144, 36])
        }));

        let cached = ui.render([160, 100])?;
        assert!(Arc::ptr_eq(&first.atlas, &cached.atlas));
        ui.set("hud", "title", &json!("Changed"))?;
        let next = ui.render([192, 108])?;
        assert_eq!(next.extent, [192, 108]);
        assert!(!Arc::ptr_eq(&first.atlas, &next.atlas));
        assert_ne!(first.vertices.len(), next.vertices.len());

        let [x, y, w, h] = ui.element_rect("ui/hud.rml", "pick").expect("button");
        ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
        assert!(!ui.click([150, 95], Button::Left), "the body passes clicks through");
        let [x, y, w, h] = ui.element_rect("ui/hud.rml", "armed").expect("checkbox");
        ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
        let events = ui.take_events();
        assert_eq!(
            events,
            [
                Event::Ui {
                    document: "ui/hud.rml".into(),
                    model: "hud".into(),
                    name: "pick".into(),
                    args: vec![json!("first"), json!(2)],
                },
                Event::Changed {
                    model: "hud".into(),
                    field: "armed".into(),
                    value: Value::Bool(true),
                },
            ]
        );
        assert_eq!(ui.get("hud", "armed"), Some(json!(true)));
    }
    Ok(())
}
