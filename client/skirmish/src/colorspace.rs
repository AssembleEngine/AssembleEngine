//! Colour spaces and gamut mapping (M13 stages 3 and 4).
//!
//! The scene is lit in the *working space*, [`WorkingSpace`]: BT.709 (the
//! default, sRGB's primaries) or BT.2020. White is D65 in both, so a
//! conversion is a linear 3x3 matrix that keeps luminance and white. Every
//! colour the engine authors carries a *gamut tag* ([`Gamut`]): BT.709
//! unless the author says otherwise (`srgb` is the default, and effects and
//! unit looks can be `p3` or `bt2020`). The host converts a
//! tagged colour into the working space once, at upload
//! ([`WorkingSpace::from_gamut`]), and the shaders convert the textures and
//! literals they sample, so every colour enters the lighting in the working
//! space. Nothing maps to the *output* there: SDR's `post.tonemap` and
//! HDR's `post.encode` are the only places that do, and anything that writes
//! the HDR display intermediate keeps the colour in the working space.
//!
//! The output gamut ([`Gamut`]) is separate from the range: the display's
//! primaries. `post.encode` maps the display intermediate from the working
//! space to the output gamut and, when the output gamut is narrower than the
//! working space (BT.2020 content on a P3 or BT.709 display), compresses the
//! colour toward the achromatic axis with [`compress`]: luminance and hue are
//! kept and in-gamut colours are untouched, so out-of-gamut light loses
//! chroma instead of clipping a channel. SDR output has no encode pass and
//! `post.tonemap` does the same mapping to BT.709 itself; in HDR the tonemap
//! leaves the display intermediate in the working space, so the map happens
//! once, in `post.encode`.
//!
//! P3 is Display P3: DCI-P3's primaries with D65 white (its transfer
//! function is sRGB's, which plays no part here: only the primaries matter,
//! [`Gamut::primaries`]).

/// A set of RGB primaries with D65 white: BT.709/sRGB, Display P3 or
/// BT.2020.
///
/// As an authored colour's tag it is written `srgb` (the default), `p3` or
/// `bt2020`; a catalogue's parser rejects any other tag (serde's enum
/// deserialiser knows only these variants and aliases).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Gamut {
    /// BT.709 / sRGB: the default working space and the SDR output's gamut.
    #[default]
    Bt709,
    /// Display P3: the default output gamut for HDR10 (M13 stage 3), and a
    /// wider gamut authors can tag.
    P3,
    /// BT.2020: HDR10's container primaries and the wide working space.
    Bt2020,
}

/// The space the scene is lit in (M13 stage 3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkingSpace {
    /// BT.709 / sRGB primaries: the default, and what all captures used
    /// before stage 3.
    #[default]
    Bt709,
    /// BT.2020 primaries, D65 white.
    Bt2020,
}

/// `rgb_to_xyz` and `xyz_to_rgb` per gamut, row-major, D65.
const BT709_TO_XYZ: [[f32; 3]; 3] = [
    [0.412_390_8, 0.357_584_3, 0.180_480_8],
    [0.212_639, 0.715_168_7, 0.072_192_3],
    [0.019_330_8, 0.119_194_8, 0.950_532_1],
];
const XYZ_TO_BT709: [[f32; 3]; 3] = [
    [3.240_97, -1.537_383_2, -0.498_610_8],
    [-0.969_243_6, 1.875_967_5, 0.041_555_1],
    [0.055_630_1, -0.203_977, 1.056_971_5],
];
const BT2020_TO_XYZ: [[f32; 3]; 3] = [
    [0.636_958_1, 0.144_616_9, 0.168_881],
    [0.262_700_2, 0.677_998_1, 0.059_301_7],
    [0.0, 0.028_072_7, 1.060_985_1],
];
const XYZ_TO_BT2020: [[f32; 3]; 3] = [
    [1.716_651_2, -0.355_670_8, -0.253_366_3],
    [-0.666_684_3, 1.616_481_2, 0.015_768_5],
    [0.017_639_9, -0.042_770_6, 0.942_103_1],
];
const P3_TO_XYZ: [[f32; 3]; 3] = [
    [0.486_571, 0.265_667_7, 0.198_217_3],
    [0.228_974_6, 0.691_738_5, 0.079_286_9],
    [0.0, 0.045_113_4, 1.043_944_4],
];
const XYZ_TO_P3: [[f32; 3]; 3] = [
    [2.493_497, -0.931_383_6, -0.402_710_8],
    [-0.829_489, 1.762_664_1, 0.023_624_7],
    [0.035_845_8, -0.076_172_4, 0.956_884_5],
];

impl Gamut {
    /// The catalogue tag: `srgb` (the default), `p3` or `bt2020`.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Bt709 => "srgb",
            Self::P3 => "p3",
            Self::Bt2020 => "bt2020",
        }
    }

    /// The R, G and B primaries' chromaticities (`x`, `y`).
    pub fn primaries(self) -> [[f32; 2]; 3] {
        use ae_render_sdk::abi::module::Gamut as Wire;
        match self {
            Self::Bt709 => Wire::Bt709.primaries(),
            Self::P3 => Wire::P3.primaries(),
            Self::Bt2020 => Wire::Bt2020.primaries(),
        }
    }

    /// The wire value a render module's declaration receives
    /// ([`ae_render_sdk::abi::module::Gamut`]).
    pub fn to_wire(self) -> u32 {
        use ae_render_sdk::abi::module::Gamut as Wire;
        match self {
            Self::Bt709 => Wire::Bt709 as u32,
            Self::P3 => Wire::P3 as u32,
            Self::Bt2020 => Wire::Bt2020 as u32,
        }
    }

    /// Linear RGB to CIE XYZ (D65), row-major.
    pub fn rgb_to_xyz(self) -> [[f32; 3]; 3] {
        match self {
            Self::Bt709 => BT709_TO_XYZ,
            Self::P3 => P3_TO_XYZ,
            Self::Bt2020 => BT2020_TO_XYZ,
        }
    }

    /// CIE XYZ (D65) to linear RGB, row-major.
    pub fn xyz_to_rgb(self) -> [[f32; 3]; 3] {
        match self {
            Self::Bt709 => XYZ_TO_BT709,
            Self::P3 => XYZ_TO_P3,
            Self::Bt2020 => XYZ_TO_BT2020,
        }
    }

    /// The luminance weights (the second row of [`Self::rgb_to_xyz`], at the
    /// conventional precision: Rec. 709's 0.2126/0.7152/0.0722 etc.).
    pub fn luminance_row(self) -> [f32; 3] {
        match self {
            Self::Bt709 => [0.2126, 0.7152, 0.0722],
            Self::P3 => [0.2290, 0.6917, 0.0793],
            Self::Bt2020 => [0.2627, 0.6780, 0.0593],
        }
    }

    /// Whether every colour in `space` is inside this gamut (BT.709 is
    /// inside P3, and both are inside BT.2020).
    pub fn contains(self, space: WorkingSpace) -> bool {
        matches!(
            (self, space),
            (_, WorkingSpace::Bt709) | (Self::Bt2020, WorkingSpace::Bt2020)
        )
    }

    /// Luminance of a linear RGB colour in this gamut.
    pub fn luminance(self, c: [f32; 3]) -> f32 {
        let w = self.luminance_row();
        w[0] * c[0] + w[1] * c[1] + w[2] * c[2]
    }
}

impl WorkingSpace {
    /// The wire value a render module's declaration receives
    /// ([`ae_render_sdk::abi::module::WorkingSpace`]).
    pub fn to_wire(self) -> u32 {
        use ae_render_sdk::abi::module::WorkingSpace as Wire;
        match self {
            Self::Bt709 => Wire::Bt709 as u32,
            Self::Bt2020 => Wire::Bt2020 as u32,
        }
    }

    /// The primaries of the working space.
    pub fn gamut(self) -> Gamut {
        match self {
            Self::Bt709 => Gamut::Bt709,
            Self::Bt2020 => Gamut::Bt2020,
        }
    }

    /// The luminance weights of the scene's stored light.
    pub fn luminance_row(self) -> [f32; 3] {
        self.gamut().luminance_row()
    }

    /// Whether the space is wider than BT.709 (the shaders' working flag).
    pub fn is_wide(self) -> bool {
        self != Self::Bt709
    }

    /// A colour authored in `gamut` in this working space (M13 stage 4: the
    /// gamut tag's conversion at upload).
    // (Named as in `ae_render`'s copy of this type.)
    #[allow(clippy::wrong_self_convention)]
    pub fn from_gamut(self, gamut: Gamut, c: [f32; 3]) -> [f32; 3] {
        convert(gamut, self.gamut(), c)
    }

    /// A colour authored in BT.709 in this working space.
    // (Named as in `ae_render`'s copy of this type.)
    #[allow(clippy::wrong_self_convention)]
    pub fn from_709(self, c: [f32; 3]) -> [f32; 3] {
        self.from_gamut(Gamut::Bt709, c)
    }

    /// `c` (authored in BT.709) scaled to unit luminance here (a tint whose
    /// scalar is an illuminance).
    pub fn unit_tint(self, c: [f32; 3]) -> [f32; 3] {
        unit_tint_in(self.gamut(), self.from_709(c))
    }

    /// `c` authored in `gamut`, converted into this working space and scaled
    /// to unit luminance there (a tagged tint whose scalar is an
    /// illuminance).
    pub fn unit_tint_from(self, gamut: Gamut, c: [f32; 3]) -> [f32; 3] {
        unit_tint_in(self.gamut(), self.from_gamut(gamut, c))
    }
}

/// `c` scaled to unit luminance in `gamut` (a tint whose scalar is an
/// illuminance).
pub fn unit_tint_in(gamut: Gamut, c: [f32; 3]) -> [f32; 3] {
    let y = gamut.luminance(c).max(1e-6);
    [c[0] / y, c[1] / y, c[2] / y]
}

/// Multiply row-major 3x3 `a` by `b`.
fn mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (k, slot) in row.iter_mut().enumerate() {
            *slot = a[r][0] * b[0][k] + a[r][1] * b[1][k] + a[r][2] * b[2][k];
        }
    }
    out
}

/// A row-major matrix's columns (the layout a shader's `mat3` is uploaded
/// in, each padded to a `vec4` by std140).
pub fn columns(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|c| std::array::from_fn(|r| m[r][c]))
}

/// Apply a row-major 3x3 matrix to a column vector.
pub fn apply(m: [[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[r][0] * c[0] + m[r][1] * c[1] + m[r][2] * c[2])
}

/// The linear matrix from `from` to `to` (both D65, so white stays white).
pub fn matrix(from: Gamut, to: Gamut) -> [[f32; 3]; 3] {
    if from == to {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    mul(to.xyz_to_rgb(), from.rgb_to_xyz())
}

/// `c` from `from`'s primaries to `to`'s.
pub fn convert(from: Gamut, to: Gamut, c: [f32; 3]) -> [f32; 3] {
    if from == to { c } else { apply(matrix(from, to), c) }
}

/// Compress `c` (in `gamut`'s primaries) into the gamut by moving it toward
/// its own achromatic (grey) value, as far as the most negative channel
/// needs and no further: luminance is kept exactly, hue is kept (every
/// channel's distance from the grey scales by the same factor), and a colour
/// already inside the gamut is returned unchanged. This is not a clip: an
/// out-of-gamut primaries' light loses chroma but not brightness.
///
/// Only negative channels count as out of gamut: values above white are
/// brightness (an HDR emitter), not a chromaticity.
pub fn compress(gamut: Gamut, c: [f32; 3]) -> [f32; 3] {
    let lo = c[0].min(c[1]).min(c[2]);
    if lo >= 0.0 {
        return c;
    }
    let y = gamut.luminance(c);
    if y <= 0.0 || y.is_nan() {
        // Black, or a colour whose imaginary primaries have no light.
        return [0.0; 3];
    }
    let t = y / (y - lo);
    c.map(|v| y + t * (v - y))
}
