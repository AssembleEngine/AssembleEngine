use ae_ui::{Button, Command, Context, Event, Fill, Frame, MaskOp, Op, Value, Vertex};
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
    #name { left: 20px; top: 76px; width: 100px; }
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
        <input id="name" type="text" data-value="name"/>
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
                ("name", Type::String),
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
    serve(
        [("ui/hud.rml", DOCUMENT), ("ui/style.rcss", STYLE)]
            .map(|(path, text)| (path, text.as_bytes().to_vec()))
            .into(),
        requested,
    )
}

fn serve(files: BTreeMap<&'static str, Vec<u8>>, requested: Arc<Mutex<Vec<String>>>) -> Result<Context> {
    Context::new(Box::new(move |path| {
        requested.lock().unwrap().push(path.into());
        files.get(path).cloned().ok_or_else(|| anyhow::anyhow!("missing"))
    }))
}

/// The vertices of the draws that paint with `fill`.
fn painted(frame: &Frame, fill: Fill) -> impl Iterator<Item = &Vertex> + Clone {
    frame
        .draws
        .iter()
        .filter(move |draw| matches!(draw.op, Op::Paint { fill: f, .. } if f == fill))
        .flat_map(|draw| &frame.vertices[draw.vertices.start as usize..draw.vertices.end as usize])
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

/// A `dp` is as many pixels as the scale says, at once in the documents that
/// are open; a `px` stays one.
#[test]
fn the_scale_is_the_pixels_of_a_dp() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    const BOXES: &str = r#"<rml><head><style>
        div { display: block; position: absolute; left: 10dp; top: 10px; width: 40dp; height: 40px; }
        </style></head><body><div id="box"/></body></rml>"#;
    let files = [("ui/box.rml", BOXES.as_bytes().to_vec())].into();
    let mut ui = serve(files, Arc::default())?;
    let place = |ui: &mut Context| -> Result<_> {
        ui.render([400, 300])?;
        Ok(ui.element_rect("ui/box.rml", "box"))
    };
    ui.apply(&Command::open("ui/box.rml"))?;
    assert_eq!(place(&mut ui)?, Some([10.0, 10.0, 40.0, 40.0]));
    assert!(ui.apply(&Command::Scale { scale: 1.5 })?, "it changed");
    assert_eq!(place(&mut ui)?, Some([15.0, 10.0, 60.0, 40.0]));
    assert!(!ui.apply(&Command::Scale { scale: 1.5 })?, "it did not");
    for bad in [0.0, -1.0, 11.0, f32::NAN, f32::INFINITY] {
        assert!(ui.apply(&Command::Scale { scale: bad }).is_err(), "{bad}");
    }
    // Another module starts with 1.
    ui.reset();
    ui.apply(&Command::open("ui/box.rml"))?;
    assert_eq!(place(&mut ui)?, Some([10.0, 10.0, 40.0, 40.0]));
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
        assert!(painted(&first, Fill::Color).next().is_some());
        let text = painted(&first, Fill::Text).filter(|v| v.position[0] < 70.0);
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

        // The wheel over a panel is the UI's; over the bare body it is not.
        ui.pointer(Some([100, 20]), 0);
        ensure!(ui.wheel([0.0, 1.0], 0));
        ui.pointer(Some([150, 95]), 0);
        assert!(!ui.wheel([0.0, 1.0], 0));

        // A press on the button released off it is no click; a press on
        // the body is not taken.
        let [x, y, w, h] = ui.element_rect("ui/hud.rml", "pick").expect("button");
        ui.pointer(Some([(x + w / 2.0) as i32, (y + h / 2.0) as i32]), 0);
        ensure!(ui.button(Button::Left, true, 0));
        ui.pointer(Some([150, 95]), 0);
        assert!(!ui.button(Button::Left, false, 0));
        assert!(!ui.button(Button::Left, true, 0));
        ui.button(Button::Left, false, 0);
        assert_eq!(ui.take_events(), []);

        // A text field takes focus, then typing, until it is blurred.
        assert!(!ui.typing());
        let [x, y, w, h] = ui.element_rect("ui/hud.rml", "name").expect("text field");
        ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
        ensure!(ui.typing(), "the field has focus");
        ui.text("Ab");
        ui.key(69, true, 0); // Backspace
        ui.key(69, false, 0);
        ui.text("c");
        ui.blur();
        assert!(!ui.typing());
        // Enter is the end of a field of one line.
        ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
        ensure!(ui.typing());
        ui.key(72, true, 0); // Return
        ui.key(72, false, 0);
        assert!(!ui.typing());
        // A hidden document's field does not keep the keyboard.
        ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
        ensure!(ui.typing());
        ui.apply(&Command::hide("ui/hud.rml"))?;
        assert!(!ui.typing(), "hiding the document drops its focus");
        ui.apply(&Command::show("ui/hud.rml"))?;
        assert_eq!(ui.get("hud", "name"), Some(json!("Ac")));
        let changed = ui.take_events();
        assert_eq!(
            changed.last(),
            Some(&Event::Changed {
                model: "hud".into(),
                field: "name".into(),
                value: json!("Ac"),
            }),
            "{changed:?}"
        );
    }
    Ok(())
}

fn png(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let image = image::RgbaImage::from_fn(width, height, |x, y| image::Rgba(pixel(x, y)));
    let mut bytes = std::io::Cursor::new(Vec::new());
    image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    bytes.into_inner()
}

const IMAGES: &str = r#"
    <rml><head><style>
        body { display: block; width: 100%; height: 100%; margin: 0; }
        div { display: block; }
        #round { position: absolute; left: 10px; top: 10px; width: 60px; height: 60px;
            border-radius: 20px; overflow: hidden; }
        #fill { width: 100%; height: 100%; background-color: #ff0000; }
        img { position: absolute; top: 10px; }
    </style></head>
    <body>
        <div id="round"><div id="fill"/></div>
        <img id="icon" src="images/icon.png" style="left: 100px;"/>
        <img src="images/huge.png" style="left: 140px;"/>
        <img src="../defs/outside.png" style="left: 180px;"/>
    </body></rml>"#;

#[test]
fn images_and_rounded_clips_reach_the_frame() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let icon = png(4, 2, |x, _| [x as u8 * 60, 128, 255, if x == 0 { 128 } else { 255 }]);
    let requested = Arc::default();
    let mut ui = serve(
        [
            ("ui/images.rml", IMAGES.as_bytes().to_vec()),
            ("ui/images/icon.png", icon),
            // Over the 4096 side every device supports.
            ("ui/images/huge.png", png(4097, 1, |_, _| [0; 4])),
        ]
        .into(),
        Arc::clone(&requested),
    )?;
    ui.declare(&Declaration::default())?;
    ui.apply(&Command::open("ui/images.rml"))?;
    let frame = ui.render([240, 100])?;

    // Only the icon decodes: the huge image is refused before decoding and
    // the outside path is never read.
    assert_eq!(frame.images.len(), 1);
    let image = &frame.images[0];
    assert_eq!(image.size, [4, 2]);
    assert!(image.srgb);
    assert_eq!(
        &image.rgba[..8],
        &[0, 128, 255, 128, 60, 128, 255, 255],
        "straight alpha, as stored"
    );
    let icon: Vec<_> = painted(&frame, Fill::Image(0)).collect();
    assert!(!icon.is_empty());
    assert!(icon.iter().all(|v| (100.0..=104.0).contains(&v.position[0])));
    assert!(requested.lock().unwrap().iter().all(|path| path.starts_with("ui/")));

    // The rounded box sets a clip mask, and its child paints inside it.
    let set = frame
        .draws
        .iter()
        .position(|draw| draw.op == Op::Mask(MaskOp::Set))
        .expect("a clip mask for the rounded box");
    assert!(
        frame.draws[set + 1..].iter().any(|draw| matches!(
            draw.op,
            Op::Paint {
                fill: Fill::Color,
                mask: 1
            }
        )),
        "the child tests the mask"
    );
    assert!(
        frame.draws[..set]
            .iter()
            .all(|draw| !matches!(draw.op, Op::Paint { mask: 1.., .. })),
        "nothing tests a mask before it is set"
    );

    // An unchanged image keeps its Arc, so the renderer uploads it once.
    let again = ui.render([240, 100])?;
    assert!(Arc::ptr_eq(&frame.images[0], &again.images[0]));
    ui.apply(&Command::close("ui/images.rml"))?;
    assert!(ui.render([240, 100])?.images.is_empty());

    // A reset (a package reload) reads the image again.
    ui.reset();
    ui.declare(&Declaration::default())?;
    ui.apply(&Command::open("ui/images.rml"))?;
    let reloaded = ui.render([240, 100])?;
    assert_eq!(reloaded.images.len(), 1);
    assert!(!Arc::ptr_eq(&frame.images[0], &reloaded.images[0]));
    Ok(())
}

const RELOAD_STYLE: &str = r#"
    body { display: block; width: 100%; height: 100%; margin: 0; pointer-events: none; }
    div, img { display: block; position: absolute; pointer-events: auto; }
    .pick { left: 10px; top: 10px; width: 40px; height: 20px; }
    #h { left: 100px; top: 10px; width: 40px; height: 20px; }
    #flag { left: 10px; top: 60px; width: 30px; height: 10px; }
    input { left: 60px; top: 60px; width: 10px; height: 10px; pointer-events: auto; }
    img { left: 100px; top: 60px; }
"#;

/// A document with one pick target bound to `pick(name, 0)`.
fn reload_document(id: &str, extra: &str) -> Vec<u8> {
    format!(
        r#"<rml><head><link type="text/rcss" href="reload.rcss"/></head>
        <body data-model="hud"><div id="{id}" class="pick" data-event-click="pick('{id}', 0)"/>{extra}</body></rml>"#
    )
    .into_bytes()
}

#[test]
fn a_reload_keeps_values_order_and_visibility() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let files: Arc<Mutex<BTreeMap<&str, Vec<u8>>>> = Arc::new(Mutex::new(
        [
            ("ui/reload.rcss", RELOAD_STYLE.as_bytes().to_vec()),
            // Opened first, so below the others; a reload in path order
            // would put it on top.
            (
                "ui/z.rml",
                reload_document(
                    "z",
                    r#"<div id="flag" data-if="armed"/><input id="armed" type="checkbox" data-checked="armed"/>
                    <img id="late" src="images/late.png"/>"#,
                ),
            ),
            ("ui/a.rml", reload_document("a", "")),
            ("ui/h.rml", reload_document("h", "")),
        ]
        .into(),
    ));
    let served = Arc::clone(&files);
    let mut ui = Context::new(Box::new(move |path| {
        served
            .lock()
            .unwrap()
            .get(path)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing"))
    }))?;
    ui.declare(&declaration())?;
    for document in ["ui/z.rml", "ui/a.rml", "ui/h.rml"] {
        ui.apply(&Command::open(document))?;
    }
    ui.apply(&Command::hide("ui/h.rml"))?;
    ui.set("hud", "armed", &json!(true))?;
    ui.set("hud", "title", &json!("kept"))?;
    assert!(ui.render([200, 100])?.images.is_empty(), "the image is missing");

    // The document on top takes a click; a hidden one does not.
    let picked = |ui: &mut Context, at: [i32; 2]| -> Option<String> {
        ui.click(at, Button::Left);
        ui.take_events().into_iter().find_map(|event| match event {
            Event::Ui { document, .. } => Some(document),
            _ => None,
        })
    };
    assert_eq!(picked(&mut ui, [20, 20]).as_deref(), Some("ui/a.rml"));
    assert_eq!(picked(&mut ui, [110, 20]), None);
    let flag = |ui: &mut Context| ui.element_rect("ui/z.rml", "flag").map(|[_, _, w, _]| w);
    assert_eq!(flag(&mut ui), Some(30.0));

    // Edit the style and add the missing image, then reload.
    files.lock().unwrap().insert(
        "ui/reload.rcss",
        RELOAD_STYLE.replace("width: 30px", "width: 50px").into_bytes(),
    );
    files
        .lock()
        .unwrap()
        .insert("ui/images/late.png", png(2, 2, |_, _| [255; 4]));
    ui.reload()?;
    let frame = ui.render([200, 100])?;
    assert_eq!(ui.take_events(), [], "binding the new documents raises nothing");
    assert_eq!(flag(&mut ui), Some(50.0), "the new style, and armed still true");
    assert_eq!(ui.get("hud", "title"), Some(json!("kept")));
    assert_eq!(frame.images.len(), 1, "a missing image is read again");
    assert_eq!(picked(&mut ui, [20, 20]).as_deref(), Some("ui/a.rml"));
    assert_eq!(picked(&mut ui, [110, 20]), None, "still hidden");
    ui.apply(&Command::show("ui/h.rml"))?;
    assert_eq!(picked(&mut ui, [110, 20]).as_deref(), Some("ui/h.rml"));

    // The checkbox shows the kept value: a click unchecks it, and pulls
    // its document to the front.
    let [x, y, w, h] = ui.element_rect("ui/z.rml", "armed").expect("checkbox");
    ensure!(ui.click([(x + w / 2.0) as i32, (y + h / 2.0) as i32], Button::Left));
    assert_eq!(ui.get("hud", "armed"), Some(json!(false)));
    ui.take_events();
    assert_eq!(picked(&mut ui, [20, 20]).as_deref(), Some("ui/z.rml"));

    // A document that cannot be read keeps every open document.
    let a = files.lock().unwrap().remove("ui/a.rml").unwrap();
    assert!(ui.reload().is_err());
    ui.render([200, 100])?;
    assert_eq!(picked(&mut ui, [20, 20]).as_deref(), Some("ui/z.rml"));
    assert_eq!(picked(&mut ui, [110, 20]).as_deref(), Some("ui/h.rml"));

    // A reload keeps the stacking as it is now, not the opening order.
    files.lock().unwrap().insert("ui/a.rml", a);
    ui.reload()?;
    ui.render([200, 100])?;
    assert_eq!(picked(&mut ui, [20, 20]).as_deref(), Some("ui/z.rml"));
    assert_eq!(picked(&mut ui, [110, 20]).as_deref(), Some("ui/h.rml"));
    assert_eq!(ui.get("hud", "armed"), Some(json!(false)));
    Ok(())
}

/// DejaVu Sans Mono under a family no system has: same-length names keep
/// every offset in the font valid.
fn renamed_mono() -> Option<Vec<u8>> {
    let mut font = std::fs::read("/usr/share/fonts/TTF/DejaVuSansMono.ttf").ok()?;
    let utf16 = |text: &str| text.encode_utf16().flat_map(u16::to_be_bytes).collect::<Vec<u8>>();
    let (from, to) = ("DejaVu Sans Mono", "ZqPkgMonoForTest");
    for (from, to) in [
        (from.as_bytes().to_vec(), to.as_bytes().to_vec()),
        (utf16(from), utf16(to)),
    ] {
        let mut at = 0;
        while let Some(found) = font[at..].windows(from.len()).position(|w| w == from) {
            font[at + found..at + found + to.len()].copy_from_slice(&to);
            at += found + to.len();
        }
    }
    Some(font)
}

const FONTS: &str = r#"
    <rml><head><style>
        body { display: block; width: 100%; height: 100%; margin: 0; font-size: 20px;
            font-family: ZqPkgMonoForTest; }
        div { display: inline-block; }
    </style></head>
    <body><div id="probe">iiiiiiii</div></body></rml>"#;

#[test]
#[ignore = "needs DejaVu Sans Mono and an installed sans-serif fallback"]
fn a_package_font_is_used_by_its_family_name() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let font = renamed_mono().expect("DejaVu Sans Mono");
    let mut ui = serve([("ui/fonts.rml", FONTS.as_bytes().to_vec())].into(), Arc::default())?;
    ui.declare(&Declaration::default())?;
    let width = |ui: &mut Context| -> Result<f32> {
        ui.apply(&Command::open("ui/fonts.rml"))?;
        ui.render([400, 100])?;
        let [_, _, width, _] = ui.element_rect("ui/fonts.rml", "probe").expect("probe");
        ui.apply(&Command::close("ui/fonts.rml"))?;
        Ok(width)
    };
    // Unknown, the family falls back to a proportional face.
    let fallback = width(&mut ui)?;
    assert_eq!(ui.add_font(font.clone())?, ["ZqPkgMonoForTest"]);
    assert!(ui.add_font(font)?.is_empty(), "the same font registers once");
    assert!(ui.add_font(b"not a font".to_vec()).is_err());
    let mono = width(&mut ui)?;
    // Eight monospace cells of 0.6 em at 20 px.
    assert!((mono - 96.0).abs() < 4.0, "monospace width {mono}");
    assert!(mono > fallback * 1.5, "monospace {mono} against fallback {fallback}");

    // Clearing the package fonts drops the face, and it registers again.
    ui.clear_fonts()?;
    assert_eq!(width(&mut ui)?, fallback);
    assert_eq!(ui.add_font(renamed_mono().unwrap())?, ["ZqPkgMonoForTest"]);
    assert_eq!(width(&mut ui)?, mono);
    Ok(())
}

/// Two modules' contexts on one runtime: each has its own documents, models
/// and events, resetting one leaves the other's, and their frames stack,
/// unless the atlas started over between them.
#[test]
#[ignore = "needs installed sans-serif outline fonts"]
fn contexts_beside_each_other_share_only_the_glyphs() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let extent = [320, 200];
    let mut hud = context(Arc::default())?;
    let mut menu = hud.beside()?;
    for (context, title) in [(&mut hud, "Hud"), (&mut menu, "Menu")] {
        context.declare(&declaration())?;
        context.apply(&Command::set("hud", "title", json!(title)))?;
        context.apply(&Command::open("ui/hud.rml"))?;
    }
    let below = hud.render(extent)?;
    let above = menu.render(extent)?;
    ensure!(below.glyphs == above.glyphs, "one atlas");
    let both = below.under(&above);
    ensure!(both.draws.len() == below.draws.len() + above.draws.len());
    ensure!(both.vertices.len() == below.vertices.len() + above.vertices.len());
    ensure!(
        both.atlas.revision == below.atlas.revision.max(above.atlas.revision),
        "the later atlas has the glyphs of both"
    );
    let last = both.draws.last().unwrap().vertices.end as usize;
    ensure!(last <= both.vertices.len(), "the draws are over their own vertices");

    // A press in the one is no event of the other.
    menu.pointer(Some([60, 62]), 0);
    menu.button(Button::Left, true, 0);
    menu.button(Button::Left, false, 0);
    ensure!(!menu.take_events().is_empty() && hud.take_events().is_empty());

    // The menu goes; the HUD draws as before.
    menu.reset();
    let again = hud.render(extent)?;
    ensure!(again.draws.len() == below.draws.len() && again.vertices.len() == below.vertices.len());

    // A fresh atlas (whoever starts it): the old frame no longer fits.
    menu.reset_atlas()?;
    ensure!(hud.glyphs() != again.glyphs, "the HUD's frame is stale");
    let above = menu.render(extent)?;
    ensure!(
        again.under(&above).draws.len() == above.draws.len(),
        "a stale frame is left out"
    );
    let again = hud.render(extent)?;
    ensure!(again.glyphs == above.glyphs && again.draws.len() == below.draws.len());

    // Either may go first.
    drop(hud);
    menu.declare(&declaration())?;
    menu.apply(&Command::open("ui/hud.rml"))?;
    ensure!(!menu.render(extent)?.draws.is_empty());
    drop(menu);
    context(Arc::default())?;
    Ok(())
}

/// A clip mask is the area of its box whatever the scissor is meanwhile: one
/// set for a row scrolled out of sight is still the panel's for what follows
/// the list (RmlUi sets a mask again only for another box).
#[test]
fn a_clip_mask_is_not_cut_by_the_scissor() -> Result<()> {
    let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let row = "<div class='row'><div class='round'><div class='tall'/></div></div>";
    let rml = format!(
        "<rml><head><style>
            body, div {{ display: block; }}
            body {{ width: 100%; height: 100%; }}
            #panel {{ position: absolute; top: 10px; left: 10px; width: 200px; height: 200px;
                overflow: hidden; border-radius: 5px; }}
            #list {{ height: 100px; overflow: hidden auto; }}
            scrollbarvertical {{ width: 8px; }}
            .row {{ height: 40px; background-color: #333; }}
            .round {{ height: 20px; overflow: hidden; border-radius: 4px; }}
            .tall {{ height: 30px; background-color: #444; }}
            #after {{ position: absolute; bottom: 5px; left: 5px; width: 50px; height: 20px;
                background-color: #f00; }}
        </style></head><body><div id='panel'><div id='list'>{}</div><div id='after'/></div></body></rml>",
        row.repeat(10)
    );
    let mut ui = Context::new(Box::new(move |_| Ok(rml.clone().into_bytes())))?;
    ui.apply(&Command::open("ui/list.rml"))?;
    let frame = ui.render([400, 300])?;
    let masks: Vec<_> = frame.draws.iter().filter(|d| matches!(d.op, Op::Mask(_))).collect();
    ensure!(
        masks.len() > 2 && frame.draws.iter().any(|d| d.clip.is_some()),
        "masks and a scissor"
    );
    ensure!(masks.iter().all(|d| d.clip.is_none()), "a mask is cut by a scissor");
    let last = frame.draws.last().unwrap();
    ensure!(
        matches!(last.op, Op::Paint { mask: 1, .. }) && last.clip.is_none(),
        "the box after the list"
    );
    Ok(())
}
