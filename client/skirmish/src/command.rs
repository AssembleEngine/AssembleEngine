//! The player's orders: the module turns a click into the game's command
//! records and sends them to the sim itself (`ae_ui_sdk::guest::send`); the
//! engine only puts them into the tick bundle as the player's. Each names its
//! unit (the selection never reaches the sim), and the sim takes orders only
//! for the sender's own units.

use ae_sdk::Entity;
use ae_skirmish_components::{UnitCommand, command};

/// What a right click on the world orders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Click {
    /// On an enemy: attack it.
    Enemy(u64),
    /// On the ground at world `(x, y)`: go there (`fight`: engaging on the
    /// way).
    Ground { x: f32, y: f32, fight: bool },
}

/// The commands that order `units` as `click` says, `append`ed to their
/// queues or replacing them.
pub fn unit_commands(units: &[u64], click: Click, append: bool) -> Vec<UnitCommand> {
    let (kind, x, y, target) = match click {
        Click::Enemy(id) => (command::ATTACK_UNIT, 0.0, 0.0, id),
        Click::Ground { x, y, fight: true } => (command::ATTACK, x, y, 0),
        Click::Ground { x, y, fight: false } => (command::MOVE, x, y, 0),
    };
    units
        .iter()
        .map(|&unit| UnitCommand {
            entity: Entity(unit),
            kind,
            append: append as u32,
            x,
            y,
            target: Entity(target),
            player: 0,
            reserved: 0,
        })
        .collect()
}

/// Send `commands` to the sim; false if the client did not take them.
#[cfg(target_arch = "wasm32")]
pub fn send(commands: &[UnitCommand]) -> bool {
    use ae_sdk::Event;
    commands.is_empty() || ae_ui_sdk::guest::send(UnitCommand::ID, crate::program::slice_bytes(commands))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_orders_every_unit() {
        let ground = unit_commands(
            &[3, 5],
            Click::Ground {
                x: 10.0,
                y: 20.0,
                fight: true,
            },
            true,
        );
        assert_eq!(ground.len(), 2);
        assert_eq!(
            (ground[1].entity, ground[1].kind, ground[1].append),
            (Entity(5), command::ATTACK, 1)
        );
        assert_eq!((ground[0].x, ground[0].y), (10.0, 20.0));
        let enemy = unit_commands(&[3], Click::Enemy(42), false);
        assert_eq!(
            (enemy[0].kind, enemy[0].target, enemy[0].append),
            (command::ATTACK_UNIT, Entity(42), 0)
        );
    }
}
