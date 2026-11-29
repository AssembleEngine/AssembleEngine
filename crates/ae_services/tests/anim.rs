//! The animation service's pieces that need no game: the Fox's rig file
//! (upper and lower masks) and the aiming helpers (`aim_angle`,
//! `turn_toward`, the `anim:dir_in` query). Skirmish's tests drive the
//! service in a game (`skirmish.rs`); the `scripted` game's walk-and-stand
//! test is in `archive/`.

use ae_model::anim::Rig;
use ae_sdk::anim::Anim;
use ae_services::anim::AnimPlugin;
use anyhow::{Result, ensure};
use std::path::Path;

const TICK: f32 = 1.0 / 30.0;

fn fox() -> Rig {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb");
    let mut rig = Rig::new(&ae_gltf::convert_file(&path).unwrap().model);
    // The masks from content, as the plugin and the renderer get them.
    rig.apply_rig_file(&std::fs::read(path.with_extension("rig.json")).unwrap())
        .unwrap();
    rig
}

/// The Fox's rig file: the spine subtree holds the neck, head and arms; the
/// hip's own children (minus the spine) the tail and the legs; the two do
/// not overlap.
#[test]
fn the_fox_rig_file_separates_upper_and_lower() {
    let rig = fox();
    let (upper, lower) = (rig.mask("upper").unwrap(), rig.mask("lower").unwrap());
    let weights = |k: u16| &rig.masks()[k as usize - 1].weights[..];
    let (u, l) = (weights(upper), weights(lower));
    let bone = |name: &str| rig.bone(name).unwrap() as usize;
    for name in [
        "b_Spine01_02",
        "b_Spine02_03",
        "b_Neck_04",
        "b_Head_05",
        "b_RightUpperArm_06",
    ] {
        assert_eq!(u[bone(name)], 1.0, "{name} is upper");
        assert_eq!(l[bone(name)], 0.0, "{name} is not lower");
    }
    for name in ["b_Hip_01", "b_Tail01_012", "b_LeftLeg01_015", "b_RightFoot02_022"] {
        assert_eq!(l[bone(name)], 1.0, "{name} is lower");
        assert_eq!(u[bone(name)], 0.0, "{name} is not upper");
    }
    assert!(u.iter().zip(l).all(|(a, b)| a * b == 0.0), "no bone is both");
    assert_eq!(
        (u[bone("b_Root_00")], l[bone("b_Root_00")]),
        (0.0, 0.0),
        "the root is neither"
    );
}

/// Aiming helpers: `aim_angle` and `turn_toward` (pure SDK math), and the
/// `anim:dir_in` query, whose bytes give `Rig::dir_in`.
#[test]
fn aiming_helpers() -> Result<()> {
    use ae_sdk::anim::{Axis, aim_angle};
    use ae_sim::host::HostPlugin;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    ensure!(
        (aim_angle(Axis::UP, Axis::FORWARD, [0.0, 0.0, -1.0]) - FRAC_PI_2).abs() < 1e-6,
        "left is a positive turn about up"
    );
    ensure!(
        (aim_angle(Axis::RIGHT, Axis::FORWARD, [1.0, 1.0, 0.3]) - FRAC_PI_4).abs() < 1e-6,
        "up 45°, sideways ignored"
    );
    ensure!(
        aim_angle(Axis::UP, Axis::FORWARD, [0.0, 1.0, 0.0]) == 0.0,
        "along the axis"
    );
    // turn_toward: the goal's axis and angle take forward onto the direction.
    let d = [0.36, 0.48, -0.8];
    let mut a = Anim::new(0);
    a.turn_toward(3, Axis::FORWARD, d, 1.0);
    let [x, y, z, angle] = a.goal[0];
    let (s, c) = angle.sin_cos();
    // Rodrigues on (1, 0, 0).
    let p = [1.0f32, 0.0, 0.0];
    let k = [x, y, z];
    let kxp = [
        k[1] * p[2] - k[2] * p[1],
        k[2] * p[0] - k[0] * p[2],
        k[0] * p[1] - k[1] * p[0],
    ];
    let kp = k[0];
    let r: Vec<f32> = (0..3).map(|i| p[i] * c + kxp[i] * s + k[i] * kp * (1.0 - c)).collect();
    ensure!(
        r.iter().zip(d).all(|(a, b)| (a - b).abs() < 1e-5),
        "forward turned onto {d:?}: {r:?}"
    );
    ensure!(
        a.manual_flags[0] & ae_sdk::anim::manual_flags::SHORT != 0,
        "the short way"
    );
    // The query's bytes against the rig, on a Fox mid-clip with a turned neck.
    let plugin = AnimPlugin::new([("fox".to_string(), fox())], TICK);
    let rig = plugin.rig(ae_sdk::anim::model_id("fox")).unwrap().clone();
    let (head, neck) = (rig.bone("b_Head_05").unwrap(), rig.bone("b_Neck_04").unwrap());
    let mut a = Anim::new(ae_sdk::anim::model_id("fox"));
    a.play(0, rig.clip("Survey").unwrap()).at(1.3);
    a.turn(neck, Axis::UP, 0.5, 1.0);
    let mut input = vec![0u8; size_of::<Anim>()];
    input.copy_from_slice(unsafe { std::slice::from_raw_parts((&a as *const Anim).cast::<u8>(), size_of::<Anim>()) });
    input.extend_from_slice(&(head as u32).to_le_bytes());
    for v in [0.6f32, 0.0, -0.8] {
        input.extend_from_slice(&v.to_le_bytes());
    }
    let op = ae_abi::name_id(ae_abi::query::ANIM_DIR_IN);
    let bounds_op = ae_abi::name_id(ae_abi::query::ANIM_BOUNDS);
    ensure!(plugin.queries() == vec![op, bounds_op, ae_abi::name_id(ae_abi::query::ANIM_BONE_WORLD)]);
    // anim:bounds: the rig's box as min then max; zeros for an unknown model.
    let mut out = [0u8; 24];
    ensure!(plugin.query(bounds_op, &input[..size_of::<Anim>()], &mut out)? == 24);
    let got: Vec<f32> = out
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let want = rig.bounds(&ae_services::anim::channels(&a));
    ensure!(got[..3] == want.min && got[3..] == want.max, "{got:?} vs {want:?}");
    let unknown = Anim::new(5);
    let bytes = unsafe { std::slice::from_raw_parts((&unknown as *const Anim).cast::<u8>(), size_of::<Anim>()) };
    ensure!(plugin.query(bounds_op, bytes, &mut out)? == 24 && out == [0; 24]);
    ensure!(
        plugin.query(bounds_op, &input, &mut out).is_err(),
        "the wrong input length is an error"
    );
    let mut out = [0u8; 12];
    ensure!(plugin.query(op, &input, &mut out)? == 12);
    let got: Vec<f32> = out
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let want = rig.dir_in(&ae_services::anim::channels(&a), head, [0.6, 0.0, -0.8]);
    ensure!(got == want, "{got:?} vs {want:?}");
    ensure!(
        (want[0] - 0.6).abs() > 1e-3 || (want[2] + 0.8).abs() > 1e-3,
        "the clip and the neck turn move it: {want:?}"
    );
    ensure!(
        plugin.query(op, &input[..10], &mut out).is_err(),
        "short input is an error, not a panic"
    );
    Ok(())
}
