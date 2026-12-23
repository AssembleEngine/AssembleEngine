//! The player's orders: the module turns input into the game's order
//! records and sends them to the sim itself (`ae_ui_sdk::guest::send`); the
//! engine only puts them into the tick bundle as the player's. An order
//! names its units (the selection never reaches the sim): an [`Order`] with
//! the first [`ORDER_UNITS`], [`OrderUnits`] with the rest, and
//! [`OrderPath`] with a drawn line's points, paired by the order's `seq`.
//! The sim takes orders only for the sender's own units.

use ae_sdk::Entity;
use ae_skirmish_components::{ORDER_UNITS, Order, OrderPath, OrderUnits, PART, formation};

/// What an order says (the game's `Order` fields but its units and line).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spec {
    pub kind: u32,
    pub options: u32,
    pub x: f32,
    pub y: f32,
    pub target: u64,
    pub radius: f32,
}

/// One order's records.
#[derive(Default)]
pub struct Records {
    pub order: Vec<Order>,
    pub units: Vec<OrderUnits>,
    pub path: Vec<OrderPath>,
}

/// The records of order `seq` (unique among this player's orders of a
/// tick): `spec` for `units`, with the drawn `line` (at most
/// [`formation::MAX_POINTS`] points; more are thinned).
pub fn records(seq: u32, spec: Spec, units: &[u64], line: &[[f32; 2]]) -> Records {
    let line = thin(line, formation::MAX_POINTS);
    let mut first = [Entity(0); ORDER_UNITS];
    for (k, &u) in units.iter().take(ORDER_UNITS).enumerate() {
        first[k] = Entity(u);
    }
    let order = Order {
        kind: spec.kind,
        options: spec.options,
        x: spec.x,
        y: spec.y,
        target: Entity(spec.target),
        radius: spec.radius,
        seq,
        count: units.len() as u32,
        points: line.len() as u32,
        units: first,
        player: 0,
        reserved: 0,
    };
    let more = units.get(ORDER_UNITS..).unwrap_or(&[]).chunks(PART).map(|chunk| {
        let mut units = [Entity(0); PART];
        for (k, &u) in chunk.iter().enumerate() {
            units[k] = Entity(u);
        }
        OrderUnits { seq, player: 0, units }
    });
    let path = line.chunks(PART).enumerate().map(|(part, chunk)| {
        let (mut x, mut y) = ([0.0; PART], [0.0; PART]);
        for (k, p) in chunk.iter().enumerate() {
            (x[k], y[k]) = (p[0], p[1]);
        }
        OrderPath {
            seq,
            part: part as u32,
            x,
            y,
            player: 0,
            reserved: 0,
        }
    });
    Records {
        order: vec![order],
        units: more.collect(),
        path: path.collect(),
    }
}

/// `line` with at most `max` points: evenly picked, the ends kept.
pub fn thin(line: &[[f32; 2]], max: usize) -> Vec<[f32; 2]> {
    if line.len() <= max || max < 2 {
        return line.to_vec();
    }
    let last = line.len() - 1;
    (0..max).map(|k| line[k * last / (max - 1)]).collect()
}

/// Send `records` to the sim; false if the client did not take them.
#[cfg(target_arch = "wasm32")]
pub fn send(records: &Records) -> bool {
    use crate::program::slice_bytes as bytes;
    use ae_sdk::Event;
    use ae_ui_sdk::guest;
    let sent = |stream, b: &[u8]| b.is_empty() || guest::send(stream, b);
    // The parts first: the order is not taken without them.
    sent(OrderUnits::ID, bytes(&records.units))
        && sent(OrderPath::ID, bytes(&records.path))
        && sent(Order::ID, bytes(&records.order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_skirmish_components::command;

    #[test]
    fn an_order_names_its_units_and_its_line() {
        let units: Vec<u64> = (1..=13).collect();
        let spec = Spec {
            kind: command::FIGHT,
            x: 10.0,
            y: 20.0,
            ..Spec::default()
        };
        let line: Vec<[f32; 2]> = (0..10).map(|k| [k as f32, 2.0 * k as f32]).collect();
        let r = records(7, spec, &units, &line);
        let o = r.order[0];
        assert_eq!((o.kind, o.seq, o.count, o.points), (command::FIGHT, 7, 13, 10));
        assert_eq!(o.units, [Entity(1), Entity(2), Entity(3), Entity(4)]);
        assert_eq!(r.units.len(), 2, "9 more units in two parts");
        assert_eq!((r.units[1].units[0], r.units[1].units[1]), (Entity(13), Entity(0)));
        assert_eq!(r.path.iter().map(|p| p.part).collect::<Vec<_>>(), [0, 1]);
        assert_eq!((r.path[1].x[1], r.path[1].y[1]), (9.0, 18.0));
        let one = records(8, spec, &[5], &[]);
        assert!(one.units.is_empty() && one.path.is_empty() && one.order[0].count == 1);
    }

    #[test]
    fn a_long_line_is_thinned_to_its_ends_and_between() {
        let line: Vec<[f32; 2]> = (0..200).map(|k| [k as f32, 0.0]).collect();
        let thinned = thin(&line, 64);
        assert_eq!(thinned.len(), 64);
        assert_eq!((thinned[0], thinned[63]), ([0.0, 0.0], [199.0, 0.0]));
    }
}
