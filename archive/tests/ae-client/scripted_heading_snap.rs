//! Archived from `bins/ae-client/src/main.rs`'s tests with the `scripted`
//! game (`archive/games/scripted`), whose foxes reverse their heading in
//! one tick: the client's stream snaps the rotation (no interpolation) on
//! such a reversal. Skirmish's foxes turn at a fixed rate, so nothing
//! reverses in one tick now.

    #[test]
    fn scripted_foxes_snap_their_heading_when_they_reverse() -> Result<()> {
        use ae_render::units::{ATTR_PREV_ROT_X, ATTR_PREV_X, ATTR_ROT_X, ATTR_X, InstanceStream};

        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let options = Options {
            game: "scripted".into(),
            units: 8,
            workers: 1,
            map_cells: 512,
            ..Default::default()
        };
        let mut sim = sim::Sim::new(&sim_options(&options).unwrap(), None)?;
        let mut previous: Option<InstanceStream> = None;
        let mut reversals = 0;
        for _ in 0..151 {
            sim.tick()?;
            let next = sim.stream(ae_nav::math::TICK_SECONDS)?;
            if let Some(prev) = previous {
                for row in 0..next.len() {
                    // Upright scripted units face either +x or -x.
                    if next.columns[ATTR_ROT_X + 3][row] == prev.columns[ATTR_ROT_X + 3][row] {
                        continue;
                    }
                    for k in 0..4 {
                        assert_eq!(
                            next.columns[ATTR_PREV_ROT_X + k][row],
                            next.columns[ATTR_ROT_X + k][row]
                        );
                    }
                    assert_ne!(next.columns[ATTR_PREV_X][row], next.columns[ATTR_X][row]);
                    reversals += 1;
                }
            }
            previous = Some(next);
        }
        assert!(reversals >= options.units, "one full walk/stand cycle");
        Ok(())
    }

