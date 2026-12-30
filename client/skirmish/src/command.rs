//! The player's orders: the module turns input into the game's order
//! records and sends them to the sim itself (`ae_ui_sdk::guest::send`); the
//! engine only puts them into the tick bundle as the player's. An order
//! names its units (the selection never reaches the sim): an [`Order`] with
//! the first [`ORDER_UNITS`], [`OrderUnits`] with the rest, and
//! [`OrderPath`] with a drawn line's points, paired by the order's `seq`.
//! The sim takes orders only for the sender's own units.

use ae_sdk::Entity;
use ae_skirmish_components::{ORDER_UNITS, Order, OrderPath, OrderUnits, PART, command, formation, options};
use std::collections::BTreeMap;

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

/// What is under a pixel, as the input sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Under {
    /// A live enemy (seen, on radar or remembered).
    Enemy(u64),
    /// One of the player's own units.
    Own(u64),
    /// The ground at world `(x, y)`.
    Ground([f32; 2]),
    /// Nothing on the map.
    Nothing,
}

/// The world as the input asks it: what is under a pixel, and the ground
/// there.
pub trait Ask {
    fn under(&self, px: [f32; 2]) -> Under;
    fn ground(&self, px: [f32; 2]) -> Option<[f32; 2]>;
    /// Whether [`Self::under`] is an enemy there (the pointer's question,
    /// asked far more often than an order's: it need not look further).
    fn enemy(&self, px: [f32; 2]) -> bool {
        matches!(self.under(px), Under::Enemy(_))
    }
}

/// `ae_sdk::weapons::Stance`'s fire states and its hold-position flag (the
/// module builds without the SDK's weapons).
pub const AT_WILL: u32 = 0;
pub const RETURN_FIRE: u32 = 1;
pub const HOLD_FIRE: u32 = 2;
pub const HOLD_POSITION: u32 = 4;

/// A press moving this far (dp, either way) is a drag.
pub const DRAG: f32 = 6.0;
/// A drag adds a point of its line each time the pointer moved this far
/// (pixels), at most [`MAX_DRAWN`] points.
pub const SAMPLE: f32 = 8.0;
pub const MAX_DRAWN: usize = 512;
/// A drawn line shorter than this (metres) is a click where it ends.
pub const MIN_LINE: f32 = 8.0;

/// The mouse buttons orders are given with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
}

/// A press being held: where, and the ground points the pointer went over.
#[derive(Clone, Debug, PartialEq)]
struct Press {
    button: Button,
    at: [f32; 2],
    last: [f32; 2],
    dragged: bool,
    points: Vec<[f32; 2]>,
}

/// What is being drawn, for the scene's preview: the command's kind and the
/// line's points, or an area's middle and radius.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawing {
    pub kind: u32,
    pub line: Vec<[f32; 2]>,
    pub area: Option<([f32; 2], f32)>,
    /// Queued (Shift): the places are laid out from the units' last points.
    pub append: bool,
}

/// An order just given, for the scene to mark: its kind and its points
/// (one for a click, a line's, an area's middle with its radius).
#[derive(Clone, Debug, PartialEq)]
pub struct Given {
    pub kind: u32,
    pub points: Vec<[f32; 2]>,
    pub radius: f32,
}

/// The player's order input: the command armed (a key or a button of the
/// command card), the press being held, the modifiers that change orders.
/// The right button gives the smart order (an enemy: attack it; an own unit:
/// guard it; the ground: move, with Ctrl fight) and draws a line when
/// dragged; with a command armed the left gives it (a drag draws its line,
/// an attack's drag its area, an attack's click on the ground has the ground
/// shot at) and the right disarms it. Shift queues (and
/// keeps the command armed; a second Shift-click on a queued point removes
/// it), Space puts the order before what the units do now. With nothing
/// armed, the pointer over an enemy shows the attack the right button would
/// give.
#[derive(Default)]
pub struct Intent {
    pub armed: Option<u32>,
    press: Option<Press>,
    /// Space is held.
    pub front: bool,
    /// Shift is held: every own unit's queue is drawn.
    pub shift: bool,
    seq: u32,
    /// Orders given since the scene last took them.
    pub given: Vec<Given>,
    /// The pointer is over an enemy the right button would have attacked
    /// ([`Self::hover`]).
    over_enemy: bool,
}

fn far(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

impl Intent {
    /// Whether a press of `button` is the input's (the left one only with a
    /// command armed).
    pub fn takes(&self, button: Button) -> bool {
        button == Button::Right || self.armed.is_some()
    }

    /// Whether a press of `button` is being held for an order.
    pub fn pressing(&self, button: Button) -> bool {
        self.press.as_ref().is_some_and(|p| p.button == button)
    }

    pub fn press(&mut self, button: Button, px: [f32; 2], world: &dyn Ask) {
        if !self.takes(button) {
            return;
        }
        self.press = Some(Press {
            button,
            at: px,
            last: px,
            dragged: false,
            points: world.ground(px).into_iter().collect(),
        });
    }

    pub fn moved(&mut self, px: [f32; 2], world: &dyn Ask) {
        let Some(p) = &mut self.press else { return };
        p.dragged |= (px[0] - p.at[0]).abs() + (px[1] - p.at[1]).abs() >= DRAG * crate::scale::pixels();
        if far(px, p.last) >= SAMPLE && p.points.len() < MAX_DRAWN {
            p.last = px;
            p.points.extend(world.ground(px));
        }
    }

    /// Where the pointer rests (`None`: nowhere an order could go: over a
    /// panel, with no unit picked, while units are being picked): whether
    /// an enemy is under it.
    pub fn hover(&mut self, px: Option<[f32; 2]>, world: &dyn Ask) {
        self.over_enemy = px.is_some_and(|px| world.enemy(px));
    }

    /// The press is lost (focus, an observer change).
    pub fn cancel(&mut self) {
        self.press = None;
        self.armed = None;
        self.over_enemy = false;
        // Their keys' releases may never come.
        self.front = false;
        self.shift = false;
    }

    /// The command the pointer shows: the one armed, while it is over the
    /// world (`over_ui`: a panel is under it) or its press is held; with
    /// none armed, the attack of the smart order over an enemy, until a
    /// drag draws a line.
    pub fn cursor(&self, over_ui: bool) -> Option<u32> {
        if self.armed.is_some() {
            return self.armed.filter(|_| !over_ui || self.press.is_some());
        }
        let drawing = self.press.as_ref().is_some_and(|p| p.dragged);
        (self.over_enemy && !over_ui && !drawing).then_some(command::ATTACK)
    }

    /// What is being drawn now, if anything.
    pub fn drawing(&self) -> Option<Drawing> {
        let p = self.press.as_ref().filter(|p| p.dragged)?;
        let kind = self.kind(p.button, false);
        let mut d = Drawing {
            kind,
            append: self.shift,
            ..Drawing::default()
        };
        match kind {
            command::ATTACK => {
                let (&first, &last) = (p.points.first()?, p.points.last()?);
                d.area = Some((first, far(first, last)));
            }
            command::GUARD => return None,
            _ => d.line = p.points.clone(),
        }
        Some(d)
    }

    /// The kind a press of `button` gives (on the ground).
    fn kind(&self, button: Button, ctrl: bool) -> u32 {
        match (button, self.armed) {
            (Button::Left, Some(kind)) => kind,
            _ if ctrl => command::FIGHT,
            _ => command::MOVE,
        }
    }

    /// A key: an order letter arms its command (A attack, F fight, M move,
    /// P patrol, G guard) or gives one at once (S stop, H hold position on
    /// and off, as `holding` says the units are); Space is held for
    /// [`Intent::front`]. The records of an order given, if any.
    /// A key: the records of the orders it gives `units` (`now`: a unit's
    /// stance as the player last gave it).
    pub fn key(
        &mut self,
        key: u8,
        down: bool,
        mods: u8,
        units: &[u64],
        now: &dyn Fn(u64) -> (u32, bool),
    ) -> Vec<Records> {
        use ae_ui_sdk::{key, mods as m};
        self.shift = mods & m::SHIFT != 0;
        if key == key::SPACE {
            self.front = down;
            return Vec::new();
        }
        if !down || mods & (m::CTRL | m::ALT | m::META) != 0 || units.is_empty() {
            return Vec::new();
        }
        let letter = |c| key::letter(c) == Some(key);
        let arm = [
            ('a', command::ATTACK),
            ('f', command::FIGHT),
            ('m', command::MOVE),
            ('p', command::PATROL),
            ('g', command::GUARD),
        ];
        if let Some(&(_, kind)) = arm.iter().find(|(c, _)| letter(*c)) {
            self.armed = Some(kind);
            return Vec::new();
        }
        if letter('s') {
            return vec![self.order(
                Spec {
                    kind: command::STOP,
                    ..Spec::default()
                },
                units,
                &[],
            )];
        }
        if letter('h') {
            let hold = !units.iter().all(|&u| now(u).1);
            return self.stances(None, Some(hold), units, now);
        }
        Vec::new()
    }

    /// The stance orders that set `units`' fire state to `fire` and their
    /// holding to `hold` (`None` keeps each unit's, `now` gives it): one
    /// order a group of units that end up alike.
    pub fn stances(
        &mut self,
        fire: Option<u32>,
        hold: Option<bool>,
        units: &[u64],
        now: &dyn Fn(u64) -> (u32, bool),
    ) -> Vec<Records> {
        let mut groups: BTreeMap<(u32, bool), Vec<u64>> = BTreeMap::new();
        for &u in units {
            let (f, h) = now(u);
            groups
                .entry((fire.unwrap_or(f), hold.unwrap_or(h)))
                .or_default()
                .push(u);
        }
        groups.into_iter().map(|((f, h), us)| self.stance(f, h, &us)).collect()
    }

    /// A stance order: fire state `fire`, holding position or not.
    fn stance(&mut self, fire: u32, hold: bool, units: &[u64]) -> Records {
        let flags = if hold { HOLD_POSITION } else { 0 };
        let spec = Spec {
            kind: command::STANCE,
            options: (fire & 0xFF) | flags << 8,
            ..Spec::default()
        };
        self.order(spec, units, &[])
    }

    /// The press of `button` ends at `px` (`click`: it stayed put): the
    /// records of the order it gives to `units`, if any.
    pub fn release(
        &mut self,
        button: Button,
        px: [f32; 2],
        mods: u8,
        units: &[u64],
        world: &dyn Ask,
    ) -> Option<Records> {
        use ae_ui_sdk::mods as m;
        let p = self.press.take().filter(|p| p.button == button)?;
        if units.is_empty() {
            return None;
        }
        let (shift, ctrl) = (mods & m::SHIFT != 0, mods & m::CTRL != 0);
        self.shift = shift;
        let line: Vec<[f32; 2]> = match p.dragged {
            true => p.points.iter().copied().chain(world.ground(px)).collect(),
            false => Vec::new(),
        };
        let length: f32 = line.windows(2).map(|w| far(w[0], w[1])).sum();
        let kind = self.kind(button, ctrl);
        let mut options = 0;
        if shift {
            options |= options::APPEND;
        }
        if self.front {
            options |= options::FRONT;
        }
        // The right button's click disarms an armed command.
        if button == Button::Right && self.armed.is_some() && !p.dragged {
            self.armed = None;
            return None;
        }
        let records = if kind == command::ATTACK && p.dragged && length >= MIN_LINE {
            let (first, last) = (line[0], *line.last().unwrap());
            let spec = Spec {
                kind: command::AREA,
                options,
                x: first[0],
                y: first[1],
                radius: far(first, last),
                ..Spec::default()
            };
            self.order(spec, units, &[])
        } else if length >= MIN_LINE && kind != command::GUARD {
            let end = *line.last().unwrap();
            let spec = Spec {
                kind,
                options: options | options::LINE,
                x: end[0],
                y: end[1],
                ..Spec::default()
            };
            self.order(spec, units, &line)
        } else {
            let spec = match (world.under(px), kind) {
                (Under::Enemy(id), command::ATTACK) => Some(Spec {
                    kind: command::ATTACK,
                    target: id,
                    ..Spec::default()
                }),
                (Under::Enemy(id), _) if button == Button::Right && !ctrl => Some(Spec {
                    kind: command::ATTACK,
                    target: id,
                    ..Spec::default()
                }),
                (Under::Own(id), command::GUARD) => Some(Spec {
                    kind: command::GUARD,
                    target: id,
                    ..Spec::default()
                }),
                (Under::Own(id), _) if button == Button::Right && !ctrl && !units.contains(&id) => Some(Spec {
                    kind: command::GUARD,
                    target: id,
                    ..Spec::default()
                }),
                (_, command::GUARD) => None,
                (under, kind) => {
                    let at = match under {
                        Under::Ground(at) => Some(at),
                        _ => world.ground(px),
                    };
                    at.map(|[x, y]| Spec {
                        kind: match kind {
                            command::ATTACK => command::GROUND,
                            _ => kind,
                        },
                        x,
                        y,
                        // A second Shift-click on a queued point takes it off.
                        options: if shift { options::TOGGLE } else { 0 },
                        ..Spec::default()
                    })
                }
            };
            let mut spec = spec?;
            spec.options |= options;
            self.order(spec, units, &[])
        };
        if button == Button::Left && !shift {
            self.armed = None;
        }
        Some(records)
    }

    /// The records of an order, numbered, and the mark it leaves.
    pub fn order(&mut self, spec: Spec, units: &[u64], line: &[[f32; 2]]) -> Records {
        self.seq = self.seq.wrapping_add(1);
        let points = match (line.is_empty(), spec.kind) {
            (false, _) => thin(line, formation::MAX_POINTS),
            (true, kind) if command::has_point(kind) => vec![[spec.x, spec.y]],
            _ => Vec::new(),
        };
        if !points.is_empty() {
            // The scene takes them each frame; without one, the newest few.
            if self.given.len() >= 16 {
                self.given.remove(0);
            }
            self.given.push(Given {
                kind: spec.kind,
                points,
                radius: spec.radius,
            });
        }
        records(self.seq, spec, units, line)
    }
}

thread_local! {
    static INTENT: std::cell::RefCell<Intent> = std::cell::RefCell::default();
}

/// The player's order input, shared by the HUD (which feeds it) and the
/// scene (which draws what it holds).
pub fn with<R>(f: impl FnOnce(&mut Intent) -> R) -> R {
    INTENT.with_borrow_mut(f)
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

    /// A flat world where pixels are metres: an enemy at (100, 100) and an
    /// own unit at (200, 200) (within 5 px), the ground elsewhere.
    struct Flat;

    impl Ask for Flat {
        fn under(&self, px: [f32; 2]) -> Under {
            let near = |x: f32, y: f32| (px[0] - x).abs() < 5.0 && (px[1] - y).abs() < 5.0;
            if near(100.0, 100.0) {
                Under::Enemy(42)
            } else if near(200.0, 200.0) {
                Under::Own(7)
            } else {
                Under::Ground(px)
            }
        }

        fn ground(&self, px: [f32; 2]) -> Option<[f32; 2]> {
            Some(px)
        }
    }

    const UNITS: [u64; 2] = [3, 5];

    fn click(i: &mut Intent, button: Button, px: [f32; 2], mods: u8) -> Option<Order> {
        i.press(button, px, &Flat);
        i.release(button, px, mods, &UNITS, &Flat).map(|r| r.order[0])
    }

    fn drag(i: &mut Intent, button: Button, from: [f32; 2], to: [f32; 2], mods: u8) -> Option<Records> {
        i.press(button, from, &Flat);
        for k in 1..=10 {
            let t = k as f32 / 10.0;
            i.moved(
                [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t],
                &Flat,
            );
        }
        i.release(button, to, mods, &UNITS, &Flat)
    }

    #[test]
    fn a_right_click_gives_the_smart_order() {
        use ae_ui_sdk::mods::{CTRL, SHIFT};
        let mut i = Intent::default();
        let o = click(&mut i, Button::Right, [10.0, 20.0], 0).unwrap();
        assert_eq!(
            (o.kind, o.options, o.x, o.y, o.count),
            (command::MOVE, 0, 10.0, 20.0, 2)
        );
        assert_eq!(
            click(&mut i, Button::Right, [10.0, 20.0], CTRL).unwrap().kind,
            command::FIGHT
        );
        let queued = click(&mut i, Button::Right, [10.0, 20.0], SHIFT).unwrap();
        assert_eq!(queued.options, options::APPEND | options::TOGGLE);
        i.front = true;
        assert_eq!(
            click(&mut i, Button::Right, [10.0, 20.0], 0).unwrap().options,
            options::FRONT
        );
        i.front = false;
        let attack = click(&mut i, Button::Right, [100.0, 100.0], 0).unwrap();
        assert_eq!((attack.kind, attack.target), (command::ATTACK, Entity(42)));
        let guard = click(&mut i, Button::Right, [200.0, 200.0], 0).unwrap();
        assert_eq!((guard.kind, guard.target), (command::GUARD, Entity(7)));
        assert_eq!(i.given.len(), 4, "the clicks on the ground are marked");
        assert!(
            click(&mut i, Button::Left, [10.0, 20.0], 0).is_none(),
            "the left button selects"
        );
    }

    #[test]
    fn a_right_drag_draws_a_line() {
        let mut i = Intent::default();
        let r = drag(&mut i, Button::Right, [0.0, 0.0], [0.0, 100.0], 0).unwrap();
        let o = r.order[0];
        assert_eq!(
            (o.kind, o.options & options::LINE, (o.x, o.y)),
            (command::MOVE, options::LINE, (0.0, 100.0))
        );
        assert!(o.points >= 10, "the line's points: {}", o.points);
        // Too short for a line: a click where it ends.
        let short = drag(&mut i, Button::Right, [0.0, 0.0], [0.0, 7.0], 0).unwrap().order[0];
        assert_eq!((short.options & options::LINE, short.y), (0, 7.0));
    }

    #[test]
    fn an_armed_command_goes_with_the_left_button() {
        use ae_ui_sdk::{key, mods::SHIFT};
        let mut i = Intent::default();
        let letter = |c| key::letter(c).unwrap();
        let free = |_| (AT_WILL, false);
        assert!(i.key(letter('a'), true, 0, &UNITS, &free).is_empty());
        assert_eq!(i.armed, Some(command::ATTACK));
        let area = drag(&mut i, Button::Left, [0.0, 0.0], [30.0, 40.0], 0).unwrap().order[0];
        assert_eq!(
            (area.kind, area.radius, (area.x, area.y)),
            (command::AREA, 50.0, (0.0, 0.0))
        );
        assert_eq!(i.armed, None, "given: disarmed");
        i.key(letter('a'), true, 0, &UNITS, &free);
        let one = click(&mut i, Button::Left, [100.0, 100.0], SHIFT).unwrap();
        assert_eq!((one.kind, one.target), (command::ATTACK, Entity(42)));
        assert_eq!(i.armed, Some(command::ATTACK), "Shift keeps it armed");
        let ground = click(&mut i, Button::Left, [10.0, 10.0], 0).unwrap();
        assert_eq!((ground.kind, ground.x, ground.y), (command::GROUND, 10.0, 10.0));
        i.key(letter('p'), true, 0, &UNITS, &free);
        let patrol = drag(&mut i, Button::Left, [0.0, 0.0], [100.0, 0.0], 0).unwrap().order[0];
        assert_eq!((patrol.kind, patrol.options), (command::PATROL, options::LINE));
        // A right click disarms, giving nothing.
        i.key(letter('f'), true, 0, &UNITS, &free);
        assert!(click(&mut i, Button::Right, [10.0, 10.0], 0).is_none());
        assert_eq!(i.armed, None);
        // Guard takes an own unit, nothing else.
        i.key(letter('g'), true, 0, &UNITS, &free);
        assert!(click(&mut i, Button::Left, [10.0, 10.0], 0).is_none());
        let guard = click(&mut i, Button::Left, [200.0, 200.0], 0).unwrap();
        assert_eq!((guard.kind, guard.target), (command::GUARD, Entity(7)));
    }

    #[test]
    fn the_pointer_shows_the_armed_command_over_the_world() {
        let mut i = Intent::default();
        assert_eq!(i.cursor(false), None);
        i.armed = Some(command::ATTACK);
        assert_eq!((i.cursor(false), i.cursor(true)), (Some(command::ATTACK), None));
        // An area drawn over a panel is still an attack.
        i.press(Button::Left, [10.0, 10.0], &Flat);
        assert_eq!(i.cursor(true), Some(command::ATTACK));
        i.release(Button::Left, [10.0, 10.0], 0, &UNITS, &Flat);
        assert_eq!(i.cursor(false), None, "given: the usual pointer");
    }

    #[test]
    fn the_pointer_shows_the_attack_over_an_enemy() {
        let mut i = Intent::default();
        i.hover(Some([100.0, 100.0]), &Flat);
        assert_eq!((i.cursor(false), i.cursor(true)), (Some(command::ATTACK), None));
        // An own unit, the ground and nowhere show the usual pointer.
        for px in [Some([200.0, 200.0]), Some([10.0, 10.0]), None] {
            i.hover(px, &Flat);
            assert_eq!(i.cursor(false), None, "{px:?}");
        }
        // A command armed shows itself, over an enemy too.
        i.hover(Some([100.0, 100.0]), &Flat);
        i.armed = Some(command::MOVE);
        assert_eq!(i.cursor(false), Some(command::MOVE));
        i.armed = None;
        // The right button held on it still shows the attack; dragged away
        // it draws a line.
        i.press(Button::Right, [100.0, 100.0], &Flat);
        assert_eq!(i.cursor(false), Some(command::ATTACK));
        i.moved([140.0, 100.0], &Flat);
        assert_eq!(i.cursor(false), None);
        i.cancel();
        assert_eq!(i.cursor(false), None, "the focus lost");
    }

    #[test]
    fn keys_stop_and_hold_at_once() {
        use ae_ui_sdk::key;
        let mut i = Intent::default();
        let free = |_| (AT_WILL, false);
        let stop = i.key(key::letter('s').unwrap(), true, 0, &UNITS, &free)[0].order[0];
        assert_eq!(stop.kind, command::STOP);
        let hold = i.key(key::letter('h').unwrap(), true, 0, &UNITS, &free)[0].order[0];
        assert_eq!((hold.kind, hold.options), (command::STANCE, HOLD_POSITION << 8));
        // H keeps each unit's fire state, and lets go when all hold.
        let held = |u| (if u == UNITS[0] { HOLD_FIRE } else { RETURN_FIRE }, true);
        let off = i.key(key::letter('h').unwrap(), true, 0, &UNITS, &held);
        let mut options: Vec<u32> = off.iter().map(|r| r.order[0].options).collect();
        options.sort();
        assert_eq!(options, [RETURN_FIRE, HOLD_FIRE]);
        assert!(i.key(key::letter('a').unwrap(), true, 0, &[], &free).is_empty() && i.armed.is_none());
        i.key(key::SPACE, true, 0, &UNITS, &free);
        assert!(i.front);
    }
}
