use ae_ui::Document;
use std::sync::Arc;

#[test]
#[ignore = "needs installed sans-serif outline fonts"]
fn shapes_multiline_rml_and_refreshes_bound_text() -> anyhow::Result<()> {
    const RML: &str = r#"
        <rml><head><style>
            body { font-family: sans-serif; font-size: 20px; margin: 0; }
            #clip { position: absolute; left: 80px; top: 12px; width: 64px;
                height: 24px; overflow: hidden; white-space: nowrap; background-color: #224466; }
            p { margin: 0; white-space: pre; }
        </style></head>
        <body data-model="hud">
            <p>One
Two</p>
            <div id="clip">{{value}}</div>
        </body></rml>"#;

    // Reinitialise in the same process after tearing down cached RmlUi meshes.
    for _ in 0..2 {
        let mut document = Document::new(&[c"value"])?;
        document.load(RML)?;
        document.set(c"value", "One One One One")?;
        let first = document.render([160, 100])?;
        assert!(first.vertices.iter().any(|v| v.msdf == 0));
        let text = first.vertices.iter().filter(|v| v.msdf != 0 && v.position[0] < 70.0);
        assert!(text.clone().any(|v| v.position[1] < 16.0));
        assert!(text.clone().any(|v| v.position[1] > 38.0));
        assert!(first.draws.iter().any(|draw| {
            draw.clip
                .is_some_and(|clip| clip.min == [80, 12] && clip.max == [144, 36])
        }));

        let cached = document.render([160, 100])?;
        assert!(Arc::ptr_eq(&first.atlas, &cached.atlas));
        document.set(c"value", "Changed")?;
        let next = document.render([192, 108])?;
        assert_eq!(next.extent, [192, 108]);
        assert!(!Arc::ptr_eq(&first.atlas, &next.atlas));
        assert_ne!(first.vertices.len(), next.vertices.len());

        document.load(
            r#"<rml><head><style>
            body { pointer-events: none; font-family: sans-serif; }
            button { position: absolute; left: 20px; top: 20px;
                width: 80px; height: 24px; pointer-events: auto; }
            </style></head><body><button data-widget-action="4294967303">Switch</button></body></rml>"#,
        )?;
        document.reset_atlas()?;
        document.render([192, 108])?;
        assert_eq!(document.click([40, 30]), Some((1u64 << 32) | 7));
        assert_eq!(document.click([150, 60]), None);
    }
    Ok(())
}
