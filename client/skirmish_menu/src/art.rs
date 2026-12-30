//! What is behind the start menu: a field of the logo's pieces, and the logo
//! itself in the corner, its last piece on its way in.
//!
//! It is boxes, not a picture: the module lays them out for the window it is
//! told of, on whole pixels, so that every edge is sharp and every gap as wide
//! as the next at any size. The open panel takes the place of whole pieces: a
//! column of the field is in the window's middle, where the panel is, and its
//! rows stand on the window's lower edge. A larger window shows more of it.

use ae_ui_sdk::{Type, Value, json};

/// From a piece to the next, dp.
const PITCH: f32 = 120.0;
/// Between two pieces, dp. A piece is `PITCH - GAP` wide.
const GAP: f32 = 8.0;
/// The notch two neighbours share, dp.
const JOINT: f32 = 32.0;
/// Under the lowest whole row, dp: a page's eight rows are in the middle of a
/// window 1080 high.
const BELOW: f32 = 64.0;
/// The least room between the window's edge and the logo or a page's top, dp.
const MARGIN: f32 = 24.0;
/// Where the first page's top is, of the window's height; the row nearest to
/// it is taken.
const TOP: f32 = 0.16;
/// The field's own pattern: one with no two holes near each other.
const SEED: u32 = 244;
/// How far up and to the right of its place the logo's last piece is, dp.
const AWAY: [f32; 2] = [17.0, 20.0];
/// An outline's colour and how wide its line is, dp: a piece's to come, and
/// the logo's last one's.
const OUTLINE: ([u8; 3], f32) = ([0x2c, 0x55, 0x57], 2.0);
const LAST: ([u8; 3], f32) = ([0x5c, 0xb8, 0xb8], 5.0);
/// The logo's colours: lower left, lower right, upper left.
const COLOURS: [[u8; 3]; 3] = [[0x34, 0x61, 0x7c], [0xa2, 0xb6, 0xc6], [0x5f, 0x7f, 0x98]];
/// What shows between the pieces (`#menu-back.start`).
const GROUND: [u8; 3] = [0x0b, 0x10, 0x15];
/// The field's two paints, seen faintly over the ground.
const PAINTS: [[u8; 3]; 2] = [[0x3a, 0x4f, 0x60], [0x34, 0x61, 0x7c]];

/// What it is laid out for.
#[derive(Clone, Copy, PartialEq)]
pub struct Room {
    /// The window, pixels.
    pub window: [u32; 2],
    /// The pixels of a dp.
    pub pixels: f32,
    /// How many pieces wide the open panel is (odd, to be in the middle) and
    /// how many high: `None`, as many as there is room for.
    pub columns: i32,
    pub rows: Option<i32>,
}

/// The lengths, in whole pixels.
struct Sizes {
    pixels: f32,
    /// A piece's side.
    side: i32,
    /// A notch along the edge, and into the piece.
    joint: i32,
    deep: i32,
}

#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Piece([u8; 3]),
    /// A piece of the logo.
    Logo([u8; 3]),
    /// The logo's last piece, beside its place.
    Last,
    /// The outline of a piece to come.
    Outline,
    Empty,
}

/// The model's fields; the places are in pixels.
pub fn fields() -> [(&'static str, Type); 13] {
    let at = || Type::record([("x", Type::Int), ("y", Type::Int)]);
    let line = Type::record([
        ("x", Type::Int),
        ("y", Type::Int),
        ("w", Type::Int),
        ("h", Type::Int),
        ("css", Type::String),
    ]);
    let piece = Type::record([("x", Type::Int), ("y", Type::Int), ("css", Type::String)]);
    [
        ("pieces", Type::list(piece)),
        ("joints", Type::list(at())),
        ("lines", Type::list(line)),
        ("piece_side", Type::Int),
        ("joint_side", Type::Int),
        ("logo", Type::Bool),
        ("logo_x", Type::Int),
        ("logo_y", Type::Int),
        ("logo_wide", Type::Int),
        ("panel_x", Type::Int),
        ("panel_y", Type::Int),
        ("panel_wide", Type::Int),
        ("panel_high", Type::Int),
    ]
}

/// Their values. No room: no field (a match is behind the menu).
pub fn values(room: Option<Room>) -> [(&'static str, Value); 13] {
    let (mut pieces, mut joints, mut lines) = (Vec::new(), Vec::new(), Vec::new());
    let (mut logo, mut corner, mut wide, mut sides, mut panel) = (false, [0; 2], 0, [0; 2], [0; 4]);
    if let Some(Room {
        window,
        pixels,
        columns,
        rows,
    }) = room
    {
        let whole = |dp: f32| (dp * pixels).round() as i32;
        let (pitch, gap, joint) = (whole(PITCH).max(1), whole(GAP), whole(JOINT));
        let [width, height] = window.map(|side| side as i32);
        let sizes = Sizes {
            pixels,
            side: pitch - gap,
            joint,
            deep: (joint - gap) / 2,
        };
        // Cell [0, 0] is the middle column's lowest whole piece.
        let origin = [(width - sizes.side) / 2, whole(BELOW)];
        // A piece's left and bottom edge.
        let place = |cell: [i32; 2]| [0, 1].map(|k| origin[k] + cell[k] * pitch);
        let across = |pieces: i32| pieces * pitch - gap;

        // The panel, from its lower left cell. The rows that fit are whole
        // below the margin.
        let fit = ((height - whole(MARGIN) - origin[1] + gap) / pitch).max(1);
        let (high, top) = match rows {
            None => (fit, fit),
            Some(rows) => {
                let up = (1.0 - TOP) * height as f32 - (origin[1] - gap) as f32;
                let top = (up / pitch as f32).round() as i32;
                (rows.min(fit), top.clamp(rows.min(fit), fit))
            }
        };
        let first = [-(columns / 2), top - high];
        let [x, y] = place(first);
        panel = [x, y, across(columns), across(high)];

        // The logo, as far left as it is whole, with its name under it.
        let left = -((origin[0] - whole(MARGIN)).max(0) / pitch);
        let at = [left, 1];
        logo = left + 3 <= first[0];
        (corner, wide) = (place(at), across(2));
        sides = [sizes.side, joint];

        let columns = -((origin[0] + pitch - 1) / pitch)..=(width - origin[0]) / pitch;
        let rows = -((origin[1] + pitch - 1) / pitch)..=(height - origin[1]) / pitch;
        let cell = |place| cell(place, at, logo);
        for (i, j) in columns.flat_map(|i| rows.clone().map(move |j| (i, j))) {
            let here = cell([i, j]);
            let [x, y] = place([i, j]);
            match here {
                Cell::Piece([r, g, b]) | Cell::Logo([r, g, b]) => {
                    pieces.push(json!({"x": x, "y": y, "css": css([r, g, b])}));
                }
                Cell::Outline => lines.extend(outline([x, y], &sizes, OUTLINE, true)),
                Cell::Last => {
                    let away = AWAY.map(whole);
                    lines.extend(outline([x + away[0], y + away[1]], &sizes, LAST, false));
                }
                Cell::Empty => {}
            }
            // The notches it shares with the next to the right and above.
            let (middle, edge) = ((pitch - gap - joint) / 2, pitch - gap + (gap - joint) / 2);
            for (next, x, y) in [([i + 1, j], x + edge, y + middle), ([i, j + 1], x + middle, y + edge)] {
                if notched(here, cell(next)) {
                    joints.push(json!({"x": x, "y": y}));
                }
            }
        }
    }
    [
        ("pieces", json!(pieces)),
        ("joints", json!(joints)),
        ("lines", json!(lines)),
        ("piece_side", json!(sides[0])),
        ("joint_side", json!(sides[1])),
        ("logo", json!(logo)),
        ("logo_x", json!(corner[0])),
        ("logo_y", json!(corner[1])),
        ("logo_wide", json!(wide)),
        ("panel_x", json!(panel[0])),
        ("panel_y", json!(panel[1])),
        ("panel_wide", json!(panel[2])),
        ("panel_high", json!(panel[3])),
    ]
}

/// A piece's outline as boxes, each over those before it: the line's colour,
/// the ground inside it, and the same for each notch (all four, or the logo's
/// two: left and below).
fn outline(at: [i32; 2], sizes: &Sizes, (colour, line): ([u8; 3], f32), all: bool) -> Vec<Value> {
    let Sizes { side, joint, deep, .. } = *sizes;
    let line = ((line * sizes.pixels).round() as i32).max(1);
    let (start, end) = ((side - joint) / 2, side - deep);
    let mut boxes = vec![
        ([0, 0, side, side], colour),
        ([line, line, side - 2 * line, side - 2 * line], GROUND),
    ];
    for (notch, there) in [
        ([0, start, deep, joint], true),
        ([start, 0, joint, deep], true),
        ([end, start, deep, joint], all),
        ([start, end, joint, deep], all),
    ] {
        if there {
            // The line goes around the notch, but for its open side.
            let [x, y, w, h] = notch;
            let (left, low) = ((x - line).max(0), (y - line).max(0));
            let (right, high) = ((x + w + line).min(side), (y + h + line).min(side));
            boxes.push(([left, low, right - left, high - low], colour));
            boxes.push((notch, GROUND));
        }
    }
    let shown = |([x, y, w, h], colour): ([i32; 4], [u8; 3])| json!({"x": at[0] + x, "y": at[1] + y, "w": w, "h": h, "css": css(colour)});
    boxes.into_iter().map(shown).collect()
}

fn css([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Whether two neighbours have a notch between them: the logo has its own
/// inside and a straight edge around it.
fn notched(a: Cell, b: Cell) -> bool {
    let of_logo = |c| matches!(c, Cell::Logo(_) | Cell::Last);
    let filled = |c| matches!(c, Cell::Piece(_) | Cell::Logo(_));
    of_logo(a) == of_logo(b) && (filled(a) || filled(b))
}

/// What is at a place of the field. `corner`: the logo's lower left cell, if
/// there is room for it.
fn cell(at: [i32; 2], corner: [i32; 2], logo: bool) -> Cell {
    let [i, j] = [at[0] - corner[0], at[1] - corner[1]];
    if logo {
        match (i, j) {
            (0, 0) => return Cell::Logo(COLOURS[0]),
            (1, 0) => return Cell::Logo(COLOURS[1]),
            (0, 1) => return Cell::Logo(COLOURS[2]),
            (1, 1) => return Cell::Last,
            // Its name's place, and the way the last piece comes.
            (0..=2, -1) | (2, 1 | 2) | (1, 2) => return Cell::Empty,
            _ => {}
        }
    }
    let [kind, shade] = [0, 1].map(|salt| chance(at, salt));
    match kind {
        ..0.04 => return Cell::Outline,
        ..0.08 => return Cell::Empty,
        _ => {}
    }
    // Lit from the logo's corner.
    let far = ((i as f32 - 0.5).powi(2) + (j as f32 - 0.5).powi(2)).sqrt();
    let light = 0.10 + 0.28 * (1.0 - far / 11.0).max(0.0) + 0.14 * (shade - 0.5);
    let paint = PAINTS[usize::from(shade > 0.55)];
    Cell::Piece([0, 1, 2].map(|k| {
        let (from, to) = (f32::from(GROUND[k]), f32::from(paint[k]));
        (from + (to - from) * light).round() as u8
    }))
}

/// A cell's own number, 0 to 1.
fn chance([i, j]: [i32; 2], salt: u32) -> f32 {
    let n = (i as u32).wrapping_mul(374_761_393)
        ^ (j as u32).wrapping_mul(668_265_263)
        ^ salt.wrapping_mul(2_147_483_647)
        ^ SEED;
    let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0xffff) as f32 / 65_536.0
}
