//! Archived from `bins/ae-client/tests/water_visibility.rs` with the
//! `crossing` game (`archive/games/crossing`): the coast map's submarines
//! dive and surface in the client's unit stream. Skirmish has no diving
//! units, so nothing covers this end to end now.

#[test]
fn coast_submarines_dive_and_surface_in_the_client_stream() -> Result<()> {
    use ae_render::units::{ATTR_CLASS, ATTR_WATER};

    let _sim = SIM_TEST.lock().unwrap();
    let opts = sim::SimOptions {
        map: Map::Coast,
        map_cells: 256,
        units: 80,
        workers: 1,
        quake: 0,
        teams: 0,
        observer: None,
        game: "crossing".into(),
        mounts: vec![],
        param: None,
        wasm: None,
        loaded_map: None,
        models: vec![],
    };
    let mut sim = sim::Sim::new(&opts, None)?;
    let mut dived = false;
    let mut surfaced = false;
    for tick in 1..=340 {
        sim.tick()?;
        if tick % 10 != 0 {
            continue;
        }
        let stream = sim.stream(0.0)?;
        let depths: Vec<_> = stream.columns[ATTR_CLASS]
            .iter()
            .zip(&stream.columns[ATTR_WATER])
            .filter_map(|(&class, &depth)| (class == 5).then_some(f32::from_bits(depth)))
            .collect();
        assert!(!depths.is_empty(), "the coast has submarines");
        if dived && depths.contains(&0.0) {
            surfaced = true;
            break;
        }
        dived |= depths.iter().any(|&d| d >= 3.9);
    }
    assert!(dived && surfaced, "dived={dived}, surfaced={surfaced}");
    Ok(())
}

