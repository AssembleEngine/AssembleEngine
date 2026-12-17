//! How the match ended, for who looks at it.

use ae_skirmish_components::{DRAW, Match, NO_WINNER};

use crate::feed::SPECTATOR;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Victory,
    Defeat,
    Draw,
    /// For a spectator: the allyteam that won.
    Won(u32),
}

/// The match's outcome for `observer` and the tick it was decided at;
/// `None` while it goes on.
pub fn outcome(m: &Match, observer: u32) -> Option<(Outcome, u64)> {
    // What is not an allyteam first: `NO_WINNER` and `SPECTATOR` are the
    // same number.
    let outcome = match m.winner {
        NO_WINNER => return None,
        DRAW => Outcome::Draw,
        ally if observer == SPECTATOR => Outcome::Won(ally),
        ally if ally == observer => Outcome::Victory,
        _ => Outcome::Defeat,
    };
    Some((outcome, m.ended_at))
}

/// The match as the render world has it.
pub fn read() -> Option<Match> {
    use ae_sdk::Component;
    let chunks = ae_render_sdk::world::Query::new(&[Match::ID]).chunks();
    // SAFETY: the column holds the query's component.
    chunks
        .iter()
        .find_map(|c| unsafe { c.column::<Match>(0) }.first().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_observer_has_its_own_outcome() {
        let ended = |winner| Match {
            winner,
            reserved: 0,
            ended_at: 900,
            base_x: [0.0; 2],
            base_y: [0.0; 2],
        };
        let of = |winner| [0, 1, SPECTATOR].map(|o| outcome(&ended(winner), o).map(|(o, _)| o));
        use Outcome::*;
        assert_eq!(of(NO_WINNER), [None; 3]);
        assert_eq!(of(0), [Some(Victory), Some(Defeat), Some(Won(0))]);
        assert_eq!(of(1), [Some(Defeat), Some(Victory), Some(Won(1))]);
        assert_eq!(of(DRAW), [Some(Draw); 3]);
        assert_eq!(outcome(&ended(0), 0), Some((Victory, 900)));
    }
}
