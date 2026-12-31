//! A recipe: every knob of one wreck. A workflow ([`Recipe::workflow`]) is a
//! recipe by name; a caller starts from one and overrides what it wants
//! ([`Recipe::set`], or a JSON object of the fields it changes).
//!
//! Shares are of the model's surface area, 0 to 1. Lengths are in footprints
//! (`ae_model::Model::footprint`: the radius the model is drawn to), so a
//! recipe fits a small model and a large one alike.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// What a part is: the unit the shares pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// A shell: triangles joined by shared positions (a plate, a bolt, a
    /// chunk between cuts).
    Shells,
    /// What one joint carries, on one side of every cut.
    Joints,
    /// A limb: the largest subtree of bones that carries at most
    /// [`Recipe::limb`] of the surface; a bone above the limbs is a part of
    /// its own.
    Limbs,
    /// What lies between the cuts, whatever it is joined to (a tree's top
    /// with its leaves).
    Cells,
}

/// What a cut shows inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interior {
    Metal,
    Flesh,
    Rock,
    Wood,
}

/// How flesh parts: the faces of a cut through a closed surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wound {
    /// Flat and straight, as a blade or a beam leaves it.
    Cut,
    /// Torn: the cut wanders, its edge is uneven and its face a pit.
    Torn,
}

/// A way to mangle a machine's part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// Torn off whole: a ragged stump where it was joined, and cables out of
    /// it. (A part broken off; one that stayed gets another way.)
    Sever,
    /// A few deep dents with a flat floor.
    Dent,
    /// Torn through the middle: the halves askew, cables between them.
    Tear,
    /// Wrung about its length and collapsed at a hinge; a part broken off is
    /// kinked there too.
    Twist,
    /// Two gouges side by side, down to bare metal.
    Ditch,
    /// A bite out of an end or a corner, or a hole burst into a face.
    Bite,
}

impl Way {
    pub const ALL: [Way; 6] = [Way::Sever, Way::Dent, Way::Tear, Way::Twist, Way::Ditch, Way::Bite];
}

/// The skeleton of the wreck.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bones {
    /// One bone: every piece is moved to where it lies.
    Collapse,
    /// A bone per piece, at rest where the piece lies: the vertices stay
    /// where they were in the pose, so the game can move a piece, and
    /// [`Recipe::break_seconds`] can animate the fall.
    Pieces,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    pub seed: u64,
    /// The clip whose last key is the pose the wreck is made from; the rest
    /// pose when empty or when the model has no such clip.
    pub pose: String,
    /// The share of the bones bent out of that pose, each by up to
    /// `bend_degrees` about a random axis (a broken limb).
    pub bend: f32,
    pub bend_degrees: f32,
    /// The share of the cut-out shells (alpha-masked: leaves, twigs)
    /// removed.
    pub strip: f32,
    /// Cuts, each through the largest shell there is at the time, across
    /// its length: that many more shells.
    pub fracture: u32,
    /// A level cut through everything at this share of the model's height
    /// (0: none).
    pub chop: f32,
    /// Cuts through everything, each near the middle and nearer upright
    /// than level (a beam's).
    pub slash: u32,
    /// Whether a cut through a closed surface, and the hole a piece leaves
    /// in a skin, are closed with the interior material.
    pub cap: bool,
    /// How the cuts' faces are made, and those where a part comes off a
    /// skin.
    pub wound: Wound,
    /// Shots: holes punched into the side that took the blow, some going
    /// through to the far side. With `cap` a hole in a closed surface is a
    /// pit in the interior material; without, it is a hole.
    pub holes: u32,
    /// A hole's radius, in footprints (less where the body is thin). In flesh
    /// it is a crater's, give or take a third.
    pub hole_radius: f32,
    /// Pieces broken off the edges and the corners, gone from the wreck: how
    /// many, and how wide, in footprints (a solid thing's: with `cap`).
    pub chips: u32,
    pub chip_radius: f32,
    /// How far the cuts and the holes are burnt shut, 0 to 1: soot in
    /// place of blood around them, and a charred interior.
    pub sear: f32,
    pub split: Split,
    /// [`Split::Limbs`]: the largest share of the surface a limb may carry.
    pub limb: f32,
    /// How much the parts nearest one side are the ones damaged: 0 picks
    /// parts at random, 1 by their distance from a random point of impact.
    pub focus: f32,
    /// The share of the surface dented and crumpled where it is.
    pub deform: f32,
    pub dents: u32,
    /// A dent's depth and radius, in footprints.
    pub dent_depth: f32,
    pub dent_radius: f32,
    /// The size of the crumpling of the deformed parts, in footprints.
    pub crumple: f32,
    /// The size of the unevenness of every part, in footprints: no panel
    /// stays flat.
    pub batter: f32,
    /// The share of the rest broken off, each part a piece of its own.
    pub shred: f32,
    /// How far a piece lands from where it was, in footprints.
    pub scatter: f32,
    /// Small debris on the ground about the breaks: lumps of the interior, or
    /// a machine's scraps of sheet.
    pub rubble: u32,
    /// How far a piece turns as it falls: 0 keeps its attitude, 1 lets it
    /// lie on any side (the lowest of a few random ones).
    pub tumble: f32,
    /// A piece falls over about its base rather than tumbling (a tree).
    pub topple: bool,
    /// The way a toppling piece falls, in degrees from the model's +x toward its
    /// +z; a random one by default.
    pub heading: Option<f32>,
    /// The lowest part is never broken off (a stump stays in the ground).
    pub rooted: bool,
    /// How far the whole is pulled out of true, as a share of its height: its
    /// top, the rest by how high it is, each place its own way. Its foot
    /// stays.
    pub warp: f32,
    /// How much the whole is pressed towards the ground, as a share of its
    /// height.
    pub sag: f32,
    /// The tilt of what is left standing, in degrees.
    pub lean: f32,
    /// Whether what is left standing comes down to the ground when its
    /// supports are gone.
    pub drop: bool,
    /// What no longer stands on the ground, or on something that does, comes
    /// down as a piece of its own.
    pub fall: bool,
    /// How deep a piece beds into the ground, as a share of its height.
    pub sink: f32,
    pub interior: Interior,
    /// The interior's colour (linear RGB) in place of [`Interior`]'s own.
    pub interior_colour: Option<[f32; 3]>,
    /// Soot, 0 to 1: darkens the surface, most at the dents and the cuts.
    pub char: f32,
    /// Pale ash on what faces up, in patches, 0 to 1 (a textured thing's:
    /// the only stain that can lighten one).
    pub ash: f32,
    /// The soot and the ash need points to be as fine as this, in footprints:
    /// longer edges are split first (0: as they are).
    pub grain: f32,
    /// Blood, 0 to 1: at a creature's cuts, running down from them and in
    /// splashes near them.
    pub blood: f32,
    /// The blood's colour (linear RGB), and with it the flesh's.
    pub blood_colour: [f32; 3],
    /// How far an untextured material's colour fades to grey, 0 to 1.
    pub pallor: f32,
    /// How much the materials lose their finish: rougher, less metallic.
    pub dull: f32,
    /// Drops the model's lights and its materials' emission.
    pub lights_out: bool,
    /// Keeps the team-coloured material (`ae.class_colour`) team-coloured.
    pub team_colour: bool,
    pub bones: Bones,
    /// [`Bones::Pieces`]: the most pieces that get a bone; the smallest
    /// past it ride the body's.
    pub max_pieces: u32,
    /// [`Bones::Pieces`]: the length of a `Break` clip from the pose to the
    /// wreck (0: no clip).
    pub break_seconds: f32,
    /// How hard the pieces of that clip are thrown: 1 as on land. One under a
    /// half (what breaks up in the water) comes apart slower and slower, and no
    /// piece tumbles a whole turn.
    pub break_throw: f32,
    /// Whether the body died off the ground (afloat): the clip starts with its
    /// lowest point on the ground, as it ends. How far under the body's origin that is is the
    /// report's `keel`.
    pub afloat: bool,
    /// How worn and dead a creature's skin is, 0 to 1: greyer, blotched, livid
    /// where the blood settled, dirty low down.
    pub wear: f32,
    /// The share of a creature's skin in burns and soot of older fights.
    pub scorch: f32,
    /// How much of a creature's skin is burnt to a black crust, 0 to 1.
    pub crust: f32,
    /// Beams that only graze a creature: burnt trenches in the side that took
    /// the blow.
    pub grazes: u32,
    /// The `fracture` cuts tear instead: jagged edges that curl, with the
    /// sheet's thickness showing (a machine's; with `cap` off).
    pub rip: bool,
    /// Struts and cables hang out of the tears `rip` makes.
    pub cables: bool,
    /// The share of a machine's parts that are mangled, each in a way of its
    /// own: `ways` are dealt out in turn, so a wreck has some of each.
    pub mangle: f32,
    pub ways: Vec<Way>,
    /// The triangles to simplify the wreck towards, as a share of the
    /// source's (0: no simplifying). Hard edges may keep it above.
    pub budget: f32,
    /// The most triangles the wreck may have, all it is made of counted, as a
    /// share of the source's (0: no limit). A last pass simplifies it as far
    /// as that takes; the texture's seams may keep it above a low one.
    pub most: f32,
    /// How far simplifying towards the budget may move a point, in footprints.
    pub slack: f32,
    /// The triangles `budget` and `most` are shares of: the living model's,
    /// for a wreck made from a wreck (0: the source's own).
    pub living: u32,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe {
            seed: 1,
            pose: "Death".into(),
            bend: 0.0,
            bend_degrees: 30.0,
            strip: 0.0,
            fracture: 0,
            chop: 0.0,
            slash: 0,
            cap: true,
            wound: Wound::Cut,
            holes: 0,
            hole_radius: 0.07,
            chips: 0,
            chip_radius: 0.06,
            sear: 0.0,
            split: Split::Joints,
            limb: 0.2,
            focus: 0.6,
            deform: 0.0,
            dents: 0,
            dent_depth: 0.2,
            dent_radius: 0.6,
            crumple: 0.0,
            batter: 0.0,
            shred: 0.0,
            scatter: 0.5,
            rubble: 0,
            tumble: 1.0,
            topple: false,
            heading: None,
            rooted: false,
            warp: 0.0,
            sag: 0.0,
            lean: 0.0,
            drop: true,
            fall: false,
            sink: 0.03,
            interior: Interior::Metal,
            interior_colour: None,
            char: 0.0,
            ash: 0.0,
            grain: 0.0,
            blood: 0.0,
            blood_colour: [0.32, 0.018, 0.015],
            pallor: 0.0,
            dull: 0.0,
            lights_out: true,
            team_colour: true,
            bones: Bones::Collapse,
            max_pieces: 32,
            break_seconds: 0.0,
            break_throw: 1.0,
            afloat: false,
            wear: 0.0,
            scorch: 0.0,
            crust: 0.0,
            grazes: 0,
            rip: false,
            cables: false,
            mangle: 0.0,
            ways: Way::ALL.to_vec(),
            budget: 0.0,
            most: 0.0,
            slack: 0.03,
            living: 0,
        }
    }
}

/// What can be wrecked by a degree ([`Recipe::degree`]), and what a degree of
/// 0.5 and of 1 makes of it.
pub const SUBJECTS: [(&str, &str); 6] = [
    ("robot", "a machine: 0.5 crushed where it fell, 1 a heap of torn parts"),
    ("creature", "0.5 torn open, 1 nothing but pieces"),
    ("metal_building", "0.5 burnt out but standing, 1 a low heap of scrap"),
    ("stone_building", "0.5 burnt out but standing, 1 a low heap of rubble"),
    (
        "rock",
        "0.5 split into a few chunks that still stand together, 1 low rubble",
    ),
    ("tree", "0.5 felled beside its stump, 1 the trunk in pieces, no leaves"),
];

/// The workflows: a name and what it makes.
pub const WORKFLOWS: [(&str, &str); 12] = [
    (
        "robot_deformation",
        "a machine crushed where it fell: torn open, most of it dented and crumpled, limbs bent and twisted, a few parts off, charred",
    ),
    (
        "robot_shred_to_pieces",
        "a machine blown apart: shells torn open with cables hanging out, its parts scattered about, each its own way: severed whole, dented, torn through, twisted, gouged or burst; charred",
    ),
    (
        "bloody_organic",
        "a creature blown apart: limbs torn off with ragged wounds and thrown about, the rest slumped, bloody (blue by default), scorched and sooty",
    ),
    (
        "shot_organic",
        "a creature shot dead by a blaster: whole, with ragged craters burnt shut where the shots went in and where some came out, charred (sear=0.25: bullets, which bleed)",
    ),
    (
        "seared_organic",
        "a creature cut by a beam: sliced straight through, the cuts flat with a burnt lip, grazed where the beam only touched, charred all over, no blood",
    ),
    (
        "metal_building_damaged",
        "a metal building burnt out: it stands, crooked, dented and gouged, bits torn out of it, its lights dead",
    ),
    (
        "metal_building_destroyed",
        "a metal building blown apart: torn into sections with cables hanging out, what nothing holds up fallen in, scraps about",
    ),
    (
        "stone_building_damaged",
        "a stone building burnt out: it stands, crooked, chunks broken off its edges, sooty and ashen",
    ),
    (
        "stone_building_destroyed",
        "a stone building blown apart: broken into slabs with rough faces, its pillars down, rubble about",
    ),
    (
        "rock_shatter",
        "a rock broken up: cut into chunks that fall apart into a pile, the fresh faces showing",
    ),
    (
        "tree_fell",
        "a tree felled: cut near the base, the top toppled beside the stump, some of the leaves gone",
    ),
    (
        "burnt",
        "a husk: nothing moved, everything charred, most of the leaves gone",
    ),
];

impl Recipe {
    /// The recipe that wrecks a `subject` ([`SUBJECTS`]) to a `degree`, from 0
    /// (worn, whole) to 1 (as little left as there can be).
    ///
    /// Each has a few recipes at set degrees, the workflows among them.
    /// Between two of them every number is in proportion, and what is no number
    /// is the nearer one's.
    pub fn degree(subject: &str, degree: f32) -> Result<Recipe> {
        ensure!((0.0..=1.0).contains(&degree), "a degree of {degree}: 0 to 1");
        let ladder = Self::ladder(subject)?;
        let above = ladder.iter().position(|k| k.0 >= degree).expect("the last is at 1");
        let (hi, to) = &ladder[above];
        if above == 0 || *hi == degree {
            return Ok(to.clone());
        }
        let (lo, from) = &ladder[above - 1];
        let t = (degree - lo) / (hi - lo);
        let near = if t < 0.5 { from } else { to };
        let mut out = serde_json::to_value(near)?;
        let (from, to) = (serde_json::to_value(from)?, serde_json::to_value(to)?);
        for (key, v) in out.as_object_mut().expect("a recipe serialises as an object") {
            let (Some(a), Some(b)) = (from[key].as_f64(), to[key].as_f64()) else {
                continue;
            };
            let x = a + (b - a) * t as f64;
            *v = if v.is_u64() {
                (x.round() as u64).into()
            } else {
                x.into()
            };
        }
        let recipe: Recipe = serde_json::from_value(out)?;
        recipe.check()?;
        Ok(recipe)
    }

    /// This recipe for a source that is a wreck already, of a model of `living`
    /// triangles. Its sheets have their inner sides, its wounds their layers and
    /// all of it its stains, so it is not torn, mangled or stained again: a
    /// machine and a creature are cut straight through, whatever is joined
    /// to what, and come apart there.
    pub fn again(&self, living: u32) -> Recipe {
        let mut r = Recipe {
            living,
            pose: String::new(),
            rip: false,
            cables: false,
            mangle: 0.0,
            batter: 0.0,
            holes: 0,
            grazes: 0,
            char: 0.0,
            ash: 0.0,
            grain: 0.0,
            pallor: 0.0,
            wear: 0.0,
            scorch: 0.0,
            crust: 0.0,
            ..self.clone()
        };
        if matches!(self.interior, Interior::Metal | Interior::Flesh) {
            (r.slash, r.fracture) = ((self.slash + self.fracture.div_ceil(2)).min(6), 0);
            r.split = Split::Cells;
        }
        r
    }

    /// A subject's recipes by their degrees, from 0 to 1.
    fn ladder(subject: &str) -> Result<Vec<(f32, Recipe)>> {
        // As the workflow `name`, but nothing broken, bent or moved.
        let whole = |name: &str| -> Result<Recipe> {
            Ok(Recipe {
                bend: 0.0,
                strip: 0.0,
                fracture: 0,
                chop: 0.0,
                chips: 0,
                deform: 0.0,
                dents: 0,
                crumple: 0.0,
                mangle: 0.0,
                shred: 0.0,
                scatter: 0.0,
                rubble: 0,
                topple: false,
                warp: 0.0,
                sag: 0.0,
                lean: 0.0,
                ..Recipe::workflow(name)?
            })
        };
        let of = Recipe::workflow;
        Ok(match subject {
            "robot" => vec![
                (0.0, whole("robot_deformation")?),
                (0.5, of("robot_deformation")?),
                (0.75, of("robot_shred_to_pieces")?),
                (
                    1.0,
                    Recipe {
                        fracture: 9,
                        shred: 1.0,
                        scatter: 0.9,
                        sag: 0.35,
                        sink: 0.2,
                        rubble: 24,
                        ..of("robot_shred_to_pieces")?
                    },
                ),
            ],
            "creature" => vec![
                (0.0, whole("bloody_organic")?),
                (0.5, of("bloody_organic")?),
                (
                    1.0,
                    Recipe {
                        fracture: 4,
                        limb: 0.12,
                        shred: 1.0,
                        scatter: 1.0,
                        sag: 0.3,
                        ..of("bloody_organic")?
                    },
                ),
            ],
            "metal_building" => vec![
                (0.0, whole("metal_building_damaged")?),
                (0.5, of("metal_building_damaged")?),
                (0.75, of("metal_building_destroyed")?),
                (
                    1.0,
                    Recipe {
                        fracture: 12,
                        shred: 1.0,
                        scatter: 0.4,
                        sag: 0.4,
                        sink: 0.25,
                        rubble: 50,
                        ..of("metal_building_destroyed")?
                    },
                ),
            ],
            "stone_building" => vec![
                (0.0, whole("stone_building_damaged")?),
                (0.5, of("stone_building_damaged")?),
                (0.75, of("stone_building_destroyed")?),
                (
                    1.0,
                    Recipe {
                        fracture: 16,
                        shred: 1.0,
                        scatter: 0.35,
                        tumble: 1.0,
                        sink: 0.3,
                        rubble: 80,
                        ..of("stone_building_destroyed")?
                    },
                ),
            ],
            "rock" => vec![
                (0.0, whole("rock_shatter")?),
                (
                    0.5,
                    Recipe {
                        fracture: 5,
                        wound: Wound::Torn,
                        scatter: 0.2,
                        tumble: 0.12,
                        rubble: 14,
                        most: 1.0,
                        ..of("rock_shatter")?
                    },
                ),
                (0.75, of("rock_shatter")?),
                (
                    1.0,
                    Recipe {
                        fracture: 14,
                        scatter: 0.4,
                        tumble: 1.0,
                        sink: 0.35,
                        rubble: 40,
                        most: 1.0,
                        ..of("rock_shatter")?
                    },
                ),
            ],
            "tree" => vec![
                (0.0, whole("tree_fell")?),
                (0.5, of("tree_fell")?),
                (
                    1.0,
                    Recipe {
                        strip: 1.0,
                        fracture: 3,
                        scatter: 0.1,
                        ..of("tree_fell")?
                    },
                ),
            ],
            _ => {
                let names: Vec<&str> = SUBJECTS.iter().map(|s| s.0).collect();
                bail!("nothing known of a {subject}: one of {}", names.join(", "))
            }
        })
    }

    /// The workflow named `name` ([`WORKFLOWS`]).
    pub fn workflow(name: &str) -> Result<Recipe> {
        let d = Recipe::default();
        let organic = Recipe {
            interior: Interior::Flesh,
            blood_colour: [0.015, 0.12, 0.7],
            char: 0.9,
            pallor: 0.2,
            dull: 1.0,
            wear: 1.0,
            scorch: 1.0,
            crust: 0.9,
            budget: 0.75,
            ..Recipe::default()
        };
        let robot = Recipe {
            cap: false,
            rip: true,
            cables: true,
            mangle: 0.88,
            batter: 0.012,
            dull: 1.0,
            budget: 0.5,
            slack: 0.06,
            // A limb that what held it up was knocked off comes down.
            fall: true,
            ..Recipe::default()
        };
        let stone = Recipe {
            pose: String::new(),
            wound: Wound::Torn,
            split: Split::Shells,
            interior: Interior::Rock,
            interior_colour: Some([0.22, 0.2, 0.18]),
            fall: true,
            char: 0.7,
            dull: 1.0,
            budget: 1.5,
            ..Recipe::default()
        };
        Ok(match name {
            "metal_building_damaged" => Recipe {
                most: 1.5,
                pose: String::new(),
                rip: false,
                cables: false,
                fracture: 5,
                ways: vec![Way::Dent, Way::Ditch, Way::Bite],
                deform: 0.35,
                dents: 7,
                dent_depth: 0.1,
                dent_radius: 0.3,
                crumple: 0.012,
                warp: 0.15,
                fall: true,
                rubble: 12,
                char: 0.75,
                budget: 0.75,
                ..robot
            },
            "metal_building_destroyed" => Recipe {
                most: 1.5,
                pose: String::new(),
                fracture: 7,
                deform: 0.25,
                dents: 4,
                crumple: 0.03,
                shred: 0.6,
                scatter: 0.5,
                lean: 4.0,
                fall: true,
                rubble: 35,
                char: 0.8,
                ..robot
            },
            "stone_building_damaged" => Recipe {
                most: 1.5,
                chips: 24,
                chip_radius: 0.11,
                warp: 0.1,
                rubble: 16,
                ash: 0.8,
                grain: 0.2,
                ..stone
            },
            "stone_building_destroyed" => Recipe {
                most: 1.5,
                fracture: 10,
                chips: 10,
                chip_radius: 0.12,
                focus: 0.0,
                shred: 0.92,
                scatter: 0.3,
                tumble: 0.45,
                sink: 0.08,
                rubble: 60,
                ash: 0.6,
                ..stone
            },
            "robot_deformation" => Recipe {
                bend: 0.3,
                bend_degrees: 40.0,
                fracture: 2,
                deform: 0.6,
                dents: 7,
                dent_depth: 0.28,
                crumple: 0.035,
                shred: 0.15,
                scatter: 0.6,
                sag: 0.12,
                lean: 8.0,
                char: 0.85,
                ..robot
            },
            "robot_shred_to_pieces" => Recipe {
                bend: 0.15,
                fracture: 6,
                deform: 0.25,
                dents: 4,
                crumple: 0.03,
                shred: 0.7,
                scatter: 1.1,
                lean: 12.0,
                char: 0.9,
                ..robot
            },
            "bloody_organic" => Recipe {
                bend: 0.35,
                bend_degrees: 30.0,
                wound: Wound::Torn,
                split: Split::Limbs,
                deform: 0.2,
                dents: 3,
                dent_depth: 0.1,
                dent_radius: 0.35,
                shred: 0.35,
                scatter: 0.8,
                tumble: 0.8,
                sag: 0.18,
                blood: 0.8,
                char: 0.75,
                crust: 0.72,
                ..organic
            },
            "shot_organic" => Recipe {
                bend: 0.2,
                bend_degrees: 20.0,
                wound: Wound::Torn,
                holes: 8,
                hole_radius: 0.276,
                sear: 1.0,
                sag: 0.15,
                blood: 0.7,
                ..organic
            },
            "seared_organic" => Recipe {
                slash: 1,
                grazes: 3,
                sear: 1.0,
                blood_colour: [0.01, 0.045, 0.26],
                split: Split::Cells,
                focus: 0.0,
                shred: 0.5,
                scatter: 0.7,
                tumble: 0.5,
                sag: 0.1,
                pallor: 0.3,
                ..organic
            },
            "rock_shatter" => Recipe {
                pose: String::new(),
                fracture: 5,
                split: Split::Shells,
                focus: 0.0,
                shred: 1.0,
                scatter: 0.3,
                tumble: 0.35,
                sink: 0.08,
                interior: Interior::Rock,
                lights_out: false,
                budget: 0.5,
                slack: 0.06,
                ..d
            },
            "tree_fell" => Recipe {
                pose: String::new(),
                strip: 0.4,
                chop: 0.12,
                split: Split::Cells,
                focus: 0.0,
                shred: 1.0,
                scatter: 0.0,
                topple: true,
                rooted: true,
                drop: false,
                sink: 0.05,
                interior: Interior::Wood,
                lights_out: false,
                budget: 0.5,
                ..d
            },
            "burnt" => Recipe {
                strip: 0.85,
                sag: 0.05,
                drop: false,
                interior: Interior::Wood,
                char: 1.0,
                dull: 1.0,
                budget: 0.5,
                ..d
            },
            _ => {
                let names: Vec<&str> = WORKFLOWS.iter().map(|w| w.0).collect();
                bail!("no workflow {name}: one of {}", names.join(", "))
            }
        })
    }

    /// Whether the cuts are a beam's: flat and burnt shut, with a blistered
    /// lip.
    pub fn cauterised(&self) -> bool {
        self.wound == Wound::Cut && self.sear > 0.0
    }

    /// Whether it tears or mangles a machine's parts, which then show bare
    /// metal.
    pub fn mangles(&self) -> bool {
        self.interior == Interior::Metal && (self.rip || self.mangle > 0.0)
    }

    /// This recipe with the fields of the JSON object `changes` replaced.
    pub fn with(&self, changes: &serde_json::Value) -> Result<Recipe> {
        let changes = changes.as_object().context("a recipe is a JSON object of its fields")?;
        let mut value = serde_json::to_value(self)?;
        let fields = value.as_object_mut().expect("a recipe serialises as an object");
        for (key, v) in changes {
            ensure!(fields.contains_key(key), "a recipe has no field {key}");
            fields.insert(key.clone(), v.clone());
        }
        let recipe: Recipe = serde_json::from_value(value)?;
        recipe.check()?;
        Ok(recipe)
    }

    /// This recipe with field `key` set from `value`: JSON if it parses as
    /// such (`0.4`, `true`, `[0.3, 0.1, 0.05]`), else a string (`Death`,
    /// `limbs`).
    pub fn set(&self, key: &str, value: &str) -> Result<Recipe> {
        let v = serde_json::from_str(value).unwrap_or_else(|_| serde_json::Value::String(value.into()));
        self.with(&serde_json::json!({ key: v }))
            .with_context(|| format!("{key}={value}"))
    }

    /// The ranges the fields must lie in.
    pub fn check(&self) -> Result<()> {
        let shares = [
            ("bend", self.bend),
            ("strip", self.strip),
            ("chop", self.chop),
            ("limb", self.limb),
            ("focus", self.focus),
            ("deform", self.deform),
            ("shred", self.shred),
            ("tumble", self.tumble),
            ("warp", self.warp),
            ("sag", self.sag),
            ("sink", self.sink),
            ("char", self.char),
            ("ash", self.ash),
            ("blood", self.blood),
            ("wear", self.wear),
            ("scorch", self.scorch),
            ("crust", self.crust),
            ("mangle", self.mangle),
            ("sear", self.sear),
            ("pallor", self.pallor),
            ("dull", self.dull),
        ];
        for (name, v) in shares {
            ensure!((0.0..=1.0).contains(&v), "{name} is {v}: a share, 0 to 1");
        }
        let sizes = [
            ("bend_degrees", self.bend_degrees),
            ("dent_depth", self.dent_depth),
            ("dent_radius", self.dent_radius),
            ("crumple", self.crumple),
            ("batter", self.batter),
            ("grain", self.grain),
            ("hole_radius", self.hole_radius),
            ("chip_radius", self.chip_radius),
            ("budget", self.budget),
            ("most", self.most),
            ("slack", self.slack),
            ("scatter", self.scatter),
            ("lean", self.lean),
            ("break_seconds", self.break_seconds),
            ("break_throw", self.break_throw),
        ];
        for (name, v) in sizes {
            ensure!(v.is_finite() && v >= 0.0, "{name} is {v}: not below 0");
        }
        ensure!(self.sag < 1.0, "sag is 1: nothing would be left");
        ensure!(
            (self.fracture + self.slash) as usize + (self.chop > 0.0) as usize <= 16,
            "{} cuts: at most 16",
            (self.fracture + self.slash) as usize + (self.chop > 0.0) as usize
        );
        ensure!(self.heading.is_none_or(f32::is_finite), "heading is not an angle");
        for (name, c) in [
            ("interior_colour", self.interior_colour),
            ("blood_colour", Some(self.blood_colour)),
        ] {
            ensure!(
                c.is_none_or(|c| c.iter().all(|x| (0.0..=1.0).contains(x))),
                "{name} is {c:?}: linear RGB, 0 to 1"
            );
        }
        Ok(())
    }
}
