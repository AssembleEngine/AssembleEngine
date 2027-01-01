//! What stands and lies on a map, in two files of one form, both optional:
//! its props (`props.json`: rocks, trees) and its decor (`decor.json`:
//! stones, grass, branches: nothing that is in anybody's way). The client
//! draws them; the sim gets the props (`ae_services`' `map_props`) and
//! never the decor. The files are the map's, so every player of a
//! network game has the same ones (the content hash).

use ae_vfs::Vfs;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const PROPS_JSON: &str = "props.json";
pub const DECOR_JSON: &str = "decor.json";
/// The files' version.
pub const VERSION: u32 = 1;

/// One prop.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prop(
    /// Its kind: an index into [`Props::kinds`].
    pub u32,
    /// Where it stands, world units (x, z).
    pub f32,
    pub f32,
    /// Its turn about the vertical, degrees.
    pub f32,
    /// Its body radius, metres: its model's footprint is drawn this wide.
    pub f32,
    /// How deep it is sunk into the ground, metres.
    pub f32,
    /// How far it leans from upright (0) to the ground's normal (1).
    pub f32,
);

/// `props.json` or `decor.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Props {
    pub version: u32,
    /// The kinds, by name: a prop's is the content's model
    /// `models/props/<kind>`, decor's `client/decor/<kind>`.
    pub kinds: Vec<String>,
    pub props: Vec<Prop>,
}

impl Props {
    /// `file` ([`PROPS_JSON`], [`DECOR_JSON`]) of a map with sides of
    /// `extent` world units in `vfs`; `None` when it has none.
    pub fn load(vfs: &Vfs, file: &'static str, extent: [f32; 2]) -> Result<Option<Self>> {
        if !vfs.exists(file) {
            return Ok(None);
        }
        let p: Self = serde_json::from_slice(&vfs.read(file)?).context(file)?;
        p.validate(extent).context(file)?;
        Ok(Some(p))
    }

    fn validate(&self, extent: [f32; 2]) -> Result<()> {
        ensure!(
            self.version == VERSION,
            "version {} (this engine reads {VERSION})",
            self.version
        );
        for (i, &Prop(kind, x, z, turn, radius, sink, lean)) in self.props.iter().enumerate() {
            ensure!(
                (kind as usize) < self.kinds.len(),
                "prop {i}: kind {kind} of {}",
                self.kinds.len()
            );
            ensure!(
                (0.0..extent[0]).contains(&x) && (0.0..extent[1]).contains(&z),
                "prop {i} at {x}, {z}: outside the map ({} by {})",
                extent[0],
                extent[1]
            );
            ensure!(
                turn.is_finite()
                    && sink.is_finite()
                    && radius > 0.0
                    && radius.is_finite()
                    && (0.0..=1.0).contains(&lean),
                "prop {i}: turn {turn}, radius {radius}, sink {sink}, lean {lean}"
            );
        }
        Ok(())
    }

    /// How many there are of each kind.
    pub fn counts(&self) -> Vec<u32> {
        let mut n = vec![0; self.kinds.len()];
        for p in &self.props {
            n[p.0 as usize] += 1;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props(p: Prop) -> Props {
        Props {
            version: VERSION,
            kinds: vec!["a".into(), "b".into()],
            props: vec![Prop(0, 1.0, 2.0, 30.0, 1.5, 0.1, 0.5), p],
        }
    }

    #[test]
    fn a_prop_off_the_map_or_of_no_kind_is_refused() {
        let ok = Prop(1, 9.0, 9.0, 0.0, 1.0, 0.0, 1.0);
        props(ok).validate([10.0; 2]).unwrap();
        assert_eq!(props(ok).counts(), [1, 1]);
        for bad in [
            Prop(2, 9.0, 9.0, 0.0, 1.0, 0.0, 1.0),
            Prop(1, 10.0, 9.0, 0.0, 1.0, 0.0, 1.0),
            Prop(1, 9.0, 9.0, 0.0, 0.0, 0.0, 1.0),
            Prop(1, 9.0, 9.0, 0.0, 1.0, 0.0, 1.5),
        ] {
            assert!(props(bad).validate([10.0; 2]).is_err(), "{bad:?}");
        }
    }
}
