//! Imports of a small map made here.

use super::*;

const SIDE: usize = 128;

/// A map's directory: a slope from west to east with a wall, a mesa in the
/// south-west, a sea in the east (and land past it on a wide one); green in the north and grey in the south.
struct Made {
    dir: PathBuf,
}

impl Drop for Made {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The height in metres at a corner.
fn height(x: usize, y: usize) -> f64 {
    match () {
        _ if (10..30).contains(&x) && (90..110).contains(&y) => 90.0,
        _ if x >= 160 => 10.0,
        _ if x >= 120 => -60.0,
        _ if x >= 100 => -10.0,
        _ => 10.0 + (100 - x) as f64 * 0.25,
    }
}

const LOW: f64 = -100.0;
const HIGH: f64 = 155.0;

impl Made {
    fn new(test: &str, [w, h]: [usize; 2], info: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ae-map-import-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let put = |path: &str, bytes: &[u8]| {
            let path = dir.join("map").join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        };
        put("MapInfo.lua", info.as_bytes());

        let heights: Vec<u8> = (0..(w + 1) * (h + 1))
            .flat_map(|i| {
                (((height(i % (w + 1), i / (w + 1)) - LOW) / (HIGH - LOW) * 65536.0).round() as u16).to_le_bytes()
            })
            .collect();
        // Type 7 in the two by two cells at (4, 2).
        let mut types = vec![0u8; w * h / 4];
        types[w / 2 + 2] = 7;
        // Two tiles, one colour each: green in the north, grey in the south.
        let solid = |c: u16| [c.to_le_bytes(), c.to_le_bytes(), [0; 2], [0; 2]].concat();
        let (green, grey) = (solid(0x0400), solid(0x8410));
        let index: Vec<u8> = (0..w * h / 16)
            .flat_map(|i| ((i / (w / 4) >= h / 8) as u32).to_le_bytes())
            .collect();
        let mut tiles: Vec<u8> = [1i32.to_le_bytes(), 2i32.to_le_bytes(), 2i32.to_le_bytes()].concat();
        tiles.extend(b"Made.smt\0");
        tiles.extend(index);
        let mut features: Vec<u8> = [2i32.to_le_bytes(), 2i32.to_le_bytes()].concat();
        features.extend(b"TreeType0\0GeoVent\0");
        for (kind, x, z) in [(0i32, 200.0f32, 300.0f32), (1, 100.0, 100.0)] {
            features.extend(kind.to_le_bytes());
            [x, 0.0, z, 16384.0, 1.0]
                .iter()
                .for_each(|v| features.extend(v.to_le_bytes()));
        }
        let parts = [
            heights,
            types,
            tiles,
            green.repeat(1024 * 1024 / 16),
            vec![0; w * h / 4],
            features,
        ];
        let mut smf = b"spring map file\0".to_vec();
        for v in [1, 0, w as i32, h as i32, 8, 8, 32] {
            smf.extend(v.to_le_bytes());
        }
        // The heights in the file are not the ones `mapinfo.lua` says.
        smf.extend(0f32.to_le_bytes());
        smf.extend(1f32.to_le_bytes());
        let mut at = 80;
        for p in &parts {
            smf.extend((at as i32).to_le_bytes());
            at += p.len();
        }
        smf.extend(0i32.to_le_bytes());
        assert_eq!(smf.len(), 80);
        parts.iter().for_each(|p| smf.extend(p));
        put("maps/Made.smf", &smf);
        let mut smt = b"spring tilefile\0".to_vec();
        [1i32, 2, 32, 1].iter().for_each(|v| smt.extend(v.to_le_bytes()));
        smt.extend(green.repeat(85));
        smt.extend(grey.repeat(85));
        put("maps/made.smt", &smt);

        // Detail 1 in the north, 2 in the south: red and green of the distribution.
        let mut weights = picture::tests::header(2, 2, None);
        weights.extend([0, 0, 255, 0].repeat(2));
        weights.extend([0, 255, 0, 0].repeat(2));
        put("maps/weights.dds", &weights);
        let mut normal = picture::tests::header(4, 4, None);
        normal.extend([255, 128, 128, 100].repeat(8));
        normal.extend([255, 128, 128, 156].repeat(8));
        put("maps/Grass_1k_dnts.dds", &normal);
        put("maps/Rock_dnts.dds", &normal);
        put(
            "mapconfig/featureplacer/set.lua",
            br#"local setcfg = { unitlist = {}, objectlist = {
                { name = "Oak_1", x = 400, z = 80, rot = "-16384" }, { name = "pdrock2", x = 320, z = 480, rot = 0 },
                { name = "oak_1", x = 900, z = 80, rot = 0 }, { name = "oak_1", x = 5000, z = 80, rot = 0 } } }
                return setcfg"#,
        );
        Self { dir }
    }

    fn import(&self, scale: f64) -> Result<(GameMap, ae_vfs::Vfs)> {
        let out = self.dir.join("out");
        import(&Options {
            source: self.dir.join("map"),
            out: out.clone(),
            name: None,
            scale,
            sheet: Some(self.dir.join("sheet.png")),
            texels: 16,
            grain: 1.0,
            props: PROPS,
            trees: PLANTS,
            gltf: Some(self.dir.join("gltf")),
        })?;
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(&out)?;
        Ok((GameMap::load(&vfs)?, vfs))
    }
}

fn info(more: &str) -> String {
    format!(
        r#"local mapinfo = {{ name = "Made Map v1", author = "me", description = "A test.", mapfile = "maps/Made.smf",
            maphardness = 300, smf = {{ minheight = {LOW}, maxheight = {HIGH} }},
            resources = {{ splatDistrTex = "weights.dds", splatDetailNormalDiffuseAlpha = 1,
                splatDetailNormalTex1 = "grass_1k_dnts.dds", splatDetailNormalTex2 = "rock_dnts.dds" }},
            splats = {{ texScales = {{ 0.02, 0.01, 0.1, 0.1 }}, texMults = {{ 1, 0.5, 1, 1 }} }},
            terrainTypes = {{ [7] = {{ hardness = 2, moveSpeeds = {{ tank = 0.5, kbot = 1 }} }} }},
            teams = {{ [0] = {{ startPos = {{ x = 400, z = 400 }} }}, [1] = {{ startPos = {{ x = 100, z = 120 }} }},
                [2] = {{ startPos = {{ x = 840, z = 700 }} }} }},
            {more} }}
        return mapinfo"#
    )
}

#[test]
fn a_map_keeps_its_ground_its_shore_and_its_starts() {
    let made = Made::new("whole", [SIDE; 2], &info(""));
    let (map, vfs) = made.import(1.0).unwrap();
    assert_eq!(map.info.cells, [SIDE as i32; 2]);
    assert_eq!(map.info.description, "A test., by me (from Made Map v1)");
    // The deepest ground is 60 m under the water there; a ford's 18.1 m less here.
    let level = map.info.water_level.unwrap() as f64 / 10.0;
    assert!((level - (BED + 60.0 - 18.1)).abs() < 0.1, "{level}");
    let heights = map.heights();
    for (x, y) in [(0, 0), (50, 7), (99, 40), (20, 100), (100, 3), (128, 128)] {
        let h = match height(x, y) {
            h if h >= 0.0 => h,
            -10.0 => -WADED / 2.0,
            h => h + FORD - WADED,
        };
        let here = heights[y * (SIDE + 1) + x] as f64 - level;
        assert!((here - h).abs() < 0.02, "corner {x}, {y}: {here}, not {h}");
    }
    let cell = |x: usize, y: usize| &map.info.types[map.types[y * SIDE + x] as usize];
    assert!(
        cell(9, 100).solid && !cell(20, 100).solid,
        "the mesa's side and its top"
    );
    assert!(!cell(95, 20).solid);
    assert_eq!((cell(4, 2).cost, cell(4, 2).hardness), (20, 6), "the map's own type");
    assert_eq!((cell(6, 2).cost, cell(6, 2).hardness), (10, 3));
    // The start in the sea's shallows is farthest, but under a cliff: no base.
    assert_eq!(map.info.starts, [[400.0, 400.0], [100.0, 120.0], [840.0, 700.0]]);
    let (north, south) = (&cell(50, 10).material, &cell(50, 120).material);
    assert_eq!((&north[..], &south[..]), ("grass", "rock"));

    // The tileset: what the cells name, in the colours they had.
    let name = map.info.tileset.clone().unwrap();
    assert_eq!(name, "bar-made-map-v1");
    let t = ae_render::terrain::tileset::load_with(&|f| vfs.read(&format!("tilesets/{name}/{f}"))).unwrap();
    let (t, missing) = t.for_map(&map.info.materials);
    assert!(missing.is_empty(), "{missing:?}");
    let of = |m: &str| {
        let material = t.materials.iter().find(|t| t.name == m).unwrap();
        let layer = material.ground as usize;
        (&t.layers[layer].settings, t.baked.as_ref().unwrap().means[layer])
    };
    let (grass, rock) = (of(north), of(south));
    // The tiles of whole metres nearest to their details' repeats, 50 and 100.
    assert_eq!((grass.0.tile_size, rock.0.tile_size), (48.0, 96.0));
    let [r, g, b, _] = grass.1;
    assert!(g > 0.15 && r < 0.05 && b < 0.05, "green: {r} {g} {b}");
    let [r, g, b, _] = rock.1;
    assert!(
        (r - g).abs() < 0.03 && (b - g).abs() < 0.03 && g > 0.15,
        "grey: {r} {g} {b}"
    );
    assert!(t.materials.len() > 3 && map.info.materials[3] == "blocked");
    // Every cliff is of the game's rock.
    let cliffs = t.materials.iter().map(|m| &t.layers[m.cliff as usize].settings);
    assert!(cliffs.clone().count() > 3 && cliffs.into_iter().all(|l| l.name == "rock" && l.strata.0 == 0.0));

    // Two of the engine's firs, as the map has no model of its trees, and a rock; not the vent, the tree in the sea and the one off the map.
    let props = Props::load(&vfs, PROPS_JSON, map.extent()).unwrap().unwrap();
    let places: Vec<(&str, f32, f32, f32)> = (props.props.iter())
        .map(|p| (props.kinds[p.0 as usize].trim_start_matches("standard_"), p.1, p.2, p.3))
        .collect();
    assert_eq!(
        places,
        [
            ("fir_tree_a", 200.0, 300.0, 90.0),
            ("fir_tree_b", 400.0, 80.0, 270.0),
            ("boulder_a", 320.0, 480.0, 0.0)
        ]
    );
    assert!(vfs.exists("ui/preview.png"));

    // Again over it: the same bytes.
    let hash = vfs.content_hash().unwrap();
    assert_eq!(made.import(1.0).unwrap().1.content_hash().unwrap(), hash);
}

/// Four lands, west to east: one start, three, two and none.
#[test]
fn the_bases_are_on_one_land_when_they_can_be() {
    let cells = 64;
    let land: Vec<u32> = (0..cells * cells).map(|i| [2, 1, 3, 0][i % cells / 16]).collect();
    let team = |x: usize, z: usize| format!("{{ startPos = {{ x = {}, z = {} }} }}", x * 8, z * 8);
    let first = |places: &[(usize, usize)]| {
        let teams: Vec<String> = places.iter().map(|p| team(p.0, p.1)).collect();
        let info = lua::read(
            format!("return {{ teams = {{ {} }} }}", teams.join(", ")).as_bytes(),
            "x",
        )
        .unwrap();
        let out = starts(&info, 1.0, &land, [cells; 2]);
        assert_eq!(out.len(), places.len(), "none is lost");
        [out[0], out[1]].map(|p| (p[0] as usize / 8, p[1] as usize / 8))
    };
    let all = [(1, 1), (20, 10), (22, 30), (18, 20), (40, 1), (40, 60)];
    assert_eq!(
        first(&all),
        [(20, 10), (22, 30)],
        "not the farthest, nor the farther pair of a land with fewer"
    );
    assert_eq!(
        first(&[(20, 10), (1, 1), (40, 60)]),
        [(1, 1), (40, 60)],
        "no land has two"
    );
}

/// Smaller, and as high as it is.
#[test]
fn a_scaled_map_keeps_its_slopes_and_a_high_one_its_height() {
    let high = |by: f64| {
        info("")
            .replace(&format!("maxheight = {HIGH}"), &format!("maxheight = {}", by * HIGH))
            .replace(&format!("minheight = {LOW}"), &format!("minheight = {}", by * LOW))
    };
    let made = Made::new("half", [SIDE; 2], &high(1.0));
    let (map, _) = made.import(0.5).unwrap();
    assert_eq!(map.info.cells, [64; 2]);
    assert!(
        [[200.0, 200.0], [50.0, 60.0], [420.0, 350.0]]
            .iter()
            .all(|s| map.info.starts.contains(s))
    );
    let level = map.info.water_level.unwrap() as f32 / 10.0;
    let here = map.heights()[50 * 65 + 10] - level;
    assert!((here - 45.0).abs() < 0.02, "the mesa: {here} m");

    // A mesa 2,700 m high beside a sea 1,800 m deep.
    let made = Made::new("high", [SIDE; 2], &high(30.0));
    let (map, _) = made.import(1.0).unwrap();
    let level = map.info.water_level.unwrap() as f32 / 10.0;
    let here = |x: usize, y: usize| map.heights()[y * (SIDE + 1) + x] - level;
    for (x, y, h) in [(20, 100, 2700.0), (0, 0, 1050.0), (125, 50, -1781.9)] {
        assert!((here(x, y) - h).abs() < 0.1, "{x}, {y}: {} m", here(x, y));
    }
}

/// Wider than high, and higher than wide: what stands past the shorter side
/// is where it was.
#[test]
fn a_map_keeps_its_sides() {
    for [w, h] in [[2 * SIDE, SIDE], [SIDE, 2 * SIDE]] {
        let wide = w > h;
        // A start past the shorter side.
        let far = if wide { [1800.0, 400.0] } else { [400.0, 1800.0] };
        let at = format!("startPos = {{ x = {}, z = {} }}", far[0], far[1]);
        let info = info("").replace("startPos = { x = 840, z = 700 }", &at);
        let made = Made::new(if wide { "wide" } else { "tall" }, [w, h], &info);
        let (map, vfs) = made.import(1.0).unwrap();
        assert_eq!(map.info.cells, [w as i32, h as i32]);
        let heights = map.heights();
        let level = map.info.water_level.unwrap() as f64 / 10.0;
        for (x, y) in [(0, 0), (20, 100), (50, 128), (12, 91), (50, h), (90, h - 1)] {
            let here = heights[y * (w + 1) + x] as f64 - level;
            assert!(
                (here - height(x, y)).abs() < 0.02,
                "{w} by {h}, corner {x}, {y}: {here}"
            );
        }
        let cell = |x: usize, y: usize| &map.info.types[map.types[y * w + x] as usize];
        assert!(
            cell(9, 100).solid && !cell(20, 100).solid,
            "the mesa's side and its top"
        );
        assert!(!cell(50, 0).solid && !cell(50, h - 1).solid, "open to its edges");
        assert_eq!((cell(4, 2).cost, cell(4, 2).hardness), (20, 6), "the map's own type");
        assert_eq!(cell(50, 10).material, "grass");
        assert_eq!(cell(50, h - 8).material, "rock");
        assert!(map.info.starts.contains(&far), "{:?}", map.info.starts);
        let props = Props::load(&vfs, PROPS_JSON, map.extent()).unwrap().unwrap();
        assert_eq!((props.props[0].1, props.props[0].2), (200.0, 300.0));
        let tint = ae_render::scene::ground::load_tint(&vfs.read(ae_map::TINT_KTX2).unwrap()).unwrap();
        assert_eq!((tint.width, tint.height), (w as u32 * 8, h as u32 * 8));
        let picture = image::load_from_memory(&vfs.read("ui/preview.png").unwrap()).unwrap();
        assert_eq!((picture.width(), picture.height()), (384, 384));
    }
}

/// One scale for both sides, which are whole sectors.
#[test]
fn a_scale_is_one_both_sides_can_have() {
    assert_eq!(scaled([1024, 1024], 0.7), ([704, 704], 0.6875));
    assert_eq!(scaled([768, 1280], 1.0), ([768, 1280], 1.0));
    assert_eq!(scaled([768, 1280], 0.6), ([384, 640], 0.5));
    assert_eq!(scaled([1280, 768], 0.01), ([320, 192], 0.25));
}

#[test]
fn a_directory_with_other_things_is_left_alone() {
    let made = Made::new("other", [SIDE; 2], &info(""));
    let out = made.dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("letter.txt"), "mine").unwrap();
    assert!(format!("{:#}", made.import(1.0).unwrap_err()).contains("nothing written"));
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);
}

#[test]
fn a_map_cut_short_is_an_error() {
    let made = Made::new("short", [SIDE; 2], &info(""));
    let path = made.dir.join("map/maps/Made.smf");
    let whole = std::fs::read(&path).unwrap();
    // (The last four bytes are a feature's size, which is not used.)
    for n in [10, 79, 5000, 60_000, whole.len() - 5] {
        std::fs::write(&path, &whole[..n]).unwrap();
        assert!(made.import(1.0).is_err(), "{n} bytes");
    }
}

/// A model of two pieces: a slab `wide` by 2 by 4 whose corners are the wrong
/// way round, and on it, 2 up and 1 to the east, a roof of two triangles in a strip.
fn model(wide: f32, textures: [&str; 2]) -> Vec<u8> {
    let corner = |p: [f32; 3], n: [f32; 3], uv: [f32; 2]| -> Vec<u8> {
        (p.iter().chain(&n).chain(&uv)).flat_map(|v| v.to_le_bytes()).collect()
    };
    let (w, d) = (wide / 2.0, 2.0);
    let (mut slab, mut quads) = (Vec::new(), Vec::new());
    for (axis, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0f32)] {
        let mut n = [0.0; 3];
        n[axis] = sign;
        for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0f32)] {
            let mut p = [0.0; 3];
            (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (sign, a, b);
            quads.push((slab.len() / 32) as u32);
            slab.extend(corner(
                [p[0] * w, p[1] + 1.0, p[2] * d],
                n,
                [a * 0.5 + 0.5, b * 0.5 + 0.5],
            ));
        }
    }
    let up = [0.0, 1.0, 0.0];
    let roof: Vec<u8> = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]
        .iter()
        .flat_map(|p| corner(*p, up, [p[0], p[2]]))
        .collect();
    let strip: Vec<u32> = vec![0, 1, 2, 3];
    let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
    // The header, then the two pieces, then what they point to.
    let (root, child) = (52u32, 52 + 52);
    let mut tail = Vec::new();
    let mut put = |bytes: Vec<u8>| {
        let at = child + 52 + tail.len() as u32;
        tail.extend(bytes);
        at
    };
    let names = textures.map(|t| put([t.as_bytes(), b"\0"].concat()));
    let name = put(b"piece\0".to_vec());
    let table = put(words(&[child]));
    let (slab_at, quads_at) = (put(slab), put(words(&quads)));
    let (roof_at, strip_at) = (put(roof), put(words(&strip)));
    let mut out = b"Spring unit\0".to_vec();
    out.extend(words(&[0]));
    out.extend([9.0f32, 9.0, 0.0, 0.0, 0.0].iter().flat_map(|v| v.to_le_bytes()));
    out.extend(words(&[root, 0, names[0], names[1]]));
    let mut piece = |w: [u32; 10], at: [f32; 3]| {
        out.extend(words(&w));
        out.extend(at.iter().flat_map(|v| v.to_le_bytes()));
    };
    piece([name, 1, table, 24, slab_at, 0, 2, 24, quads_at, 0], [0.0; 3]);
    piece([name, 0, 0, 4, roof_at, 0, 1, 4, strip_at, 0], [1.0, 2.0, 0.0]);
    out.extend(tail);
    out
}

#[test]
fn a_model_is_read_as_it_stands() {
    let bytes = model(8.0, ["Skin.TGA", ""]);
    let mesh = s3o::read(&bytes).unwrap();
    assert_eq!(mesh.textures, ["skin.tga", ""]);
    assert_eq!((mesh.positions.len(), mesh.indices.len()), (28, 3 * (12 + 2)));
    assert_eq!(
        mesh.positions[24..],
        [[1.0, 2.0, 0.0], [1.0, 2.0, 1.0], [2.0, 2.0, 0.0], [2.0, 2.0, 1.0]]
    );
    // Every triangle is seen from outside: all volumes from the middle are one way.
    for t in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
        let (p, q): ([f32; 3], [f32; 3]) = (
            std::array::from_fn(|i| b[i] - a[i]),
            std::array::from_fn(|i| c[i] - a[i]),
        );
        let n = [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ];
        assert!(n[0] * a[0] + n[1] * (a[1] - 1.0) + n[2] * a[2] > 0.0, "{t:?}");
    }
    // Cut short or pointing nowhere, it is an error and no more.
    for n in 0..bytes.len() {
        assert!(s3o::read(&bytes[..n]).is_err(), "{n} bytes");
    }
    let mut round = bytes.clone();
    round[bytes.len() - 4 * 4 - 4 * 32 - 24 * 4 - 24 * 32 - 4..][..4].copy_from_slice(&52u32.to_le_bytes());
    assert!(s3o::read(&round).is_err(), "a piece in itself");
}

#[test]
fn a_maps_own_models_come_with_it() {
    let made = Made::new("own", [SIDE; 2], &info(""));
    let put = |path: &str, bytes: &[u8]| {
        let path = made.dir.join("map").join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    };
    let speckled = |c: [u8; 4], speck: [u8; 4]| {
        let mut out = std::io::Cursor::new(Vec::new());
        let mut image = image::RgbaImage::from_pixel(8, 8, image::Rgba(c));
        image.put_pixel(3, 3, image::Rgba(speck));
        image.write_to(&mut out, image::ImageFormat::Tga).unwrap();
        out.into_inner()
    };
    let picture = |c: [u8; 4]| speckled(c, c);
    // (Its colour's alpha is a side's colour: the prop is not glass.)
    put("unittextures/Cap_1.tga", &picture([200, 40, 10, 0]));
    put("unittextures/Cap_2.tga", &picture([0, 20, 180, 255]));
    put("objects3d/toadstool1.s3o", &model(8.0, ["Cap_1.tga", "Cap_2.tga"]));
    put(
        "features/rocks.lua",
        b"for i = 1, 3 do\n\tlocal name = 'pdrock' .. i\n\tdef.object = 'rocks/stone' .. i .. '.s3o'\nend\n",
    );
    put("objects3d/rocks/stone2.s3o", &model(16.0, ["Cap_1.tga", "Cap_2.tga"]));
    put(
        "features/plants.lua",
        b"-- toadstools\nlocal Base = {\n\tblocking = false,\n\tupright = true,\n}\n",
    );
    put(
        "mapconfig/featureplacer/set.lua",
        br#"return { objectlist = { { name = "Toadstool1", x = 400, z = 80, rot = 16384 }, { name = "toadstool1", x = 9000, z = 80 },
            { name = "pdrock2", x = 320, z = 480, rot = 0 }, { name = "toadstool7", x = 320, z = 480, rot = 0 } } }"#,
    );
    let (map, vfs) = made.import(1.0).unwrap();
    let props = Props::load(&vfs, PROPS_JSON, map.extent()).unwrap().unwrap();
    // (After the game's, and of those only what stands here.)
    let n = props.kinds.iter().position(|k| k == "toadstool1").unwrap() as u32;
    assert_eq!(
        props.kinds[n as usize..],
        ["toadstool1", "pdrock2", "standard_fir_tree_a"],
        "those with most first, then the engine's"
    );
    assert_eq!(n, 0, "none of the game's stands here");
    let own: Vec<_> = props.props.iter().filter(|p| (n..n + 2).contains(&p.0)).collect();
    use ae_map::props::Prop;
    // The slab's half length, a quarter as large. One stands upright, the other on the slope.
    assert_eq!(
        own,
        [
            &Prop(n, 400.0, 80.0, 90.0, 1.0, 0.0, 0.0),
            &Prop(n + 1, 320.0, 480.0, 0.0, 2.0, 0.0, 1.0)
        ]
    );

    let model = |name: &str| ae_model::Model::from_bytes(&vfs.read(&own::model_path(name)).unwrap()).unwrap();
    let mut cap = model("toadstool1");
    assert_eq!(
        (cap.bounds.min, cap.bounds.max),
        ([-4.0, 0.0, -2.0], [4.0, 2.0, 2.0]),
        "as it stood"
    );
    assert!(cap.materials[0].emissive_texture.is_none() && cap.materials[0].metallic_roughness_texture.is_some());
    assert_eq!(cap.materials[0].alpha, ae_model::AlphaMode::Opaque);
    // A second texture that is black, but for a speck, is of a thing that reflects nothing.
    put("unittextures/Cap_2.tga", &speckled([0, 0, 0, 255], [0, 0, 8, 255]));
    let (_, matte) = made.import(1.0).unwrap();
    let matte = ae_model::Model::from_bytes(&matte.read(&own::model_path("pdrock2")).unwrap()).unwrap();
    let m = &matte.materials[0];
    assert!(m.metallic_roughness_texture.is_none() && (m.metallic, m.roughness) == (0.0, 0.8));
    put("unittextures/Cap_2.tga", &picture([0, 20, 180, 255]));
    made.import(1.0).unwrap();
    // It is what `ae-tool model convert` makes of its glTF.
    let gltf = ae_gltf::convert_file(&made.dir.join("gltf/pdrock2.glb")).unwrap();
    assert_eq!(gltf.warnings, [""; 0]);
    assert!(gltf.model.to_bytes() == vfs.read(&own::model_path("pdrock2")).unwrap()[..]);
    // The two share their textures, and only one has them.
    assert!(cap.textures.iter().all(|t| t.is_empty()));
    cap.fetch_textures(|f| vfs.read(f)).unwrap();
    assert_eq!(cap.textures, model("pdrock2").textures);

    let kinds: serde_json::Value = serde_json::from_slice(&vfs.read(own::KINDS_JSON).unwrap()).unwrap();
    let (cap, rock) = (&kinds["kinds"]["toadstool1"], &kinds["kinds"]["pdrock2"]);
    assert!(cap.get("cover").is_none() && cap["health"] == 1.0, "{cap}");
    // 16 by 4, in half lengths.
    assert_eq!(
        (&rock["radius"], &rock["half"], &rock["turn"]),
        (&0.25.into(), &0.75.into(), &0.into()),
        "{rock}"
    );
    assert_eq!(rock["height"], 0.25);

    // Without them there are only the game's rock and the engine's fir.
    std::fs::remove_dir_all(made.dir.join("map/objects3d")).unwrap();
    let (map, vfs) = made.import(1.0).unwrap();
    assert!(vfs.list("models/props", "aemodel").unwrap().is_empty());
    let props = Props::load(&vfs, PROPS_JSON, map.extent()).unwrap().unwrap();
    assert_eq!(props.kinds, ["boulder_b", "standard_fir_tree_a"]);
}

/// A picture of two halves: `left` and `right`.
fn halves(left: [u8; 4], right: [u8; 4]) -> Vec<u8> {
    let image = image::RgbaImage::from_fn(8, 8, |x, _| image::Rgba(if x < 4 { left } else { right }));
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Tga).unwrap();
    out.into_inner()
}

#[test]
fn a_maps_trees_come_with_it() {
    let made = Made::new("trees", [SIDE; 2], &info(""));
    let put = |path: &str, bytes: &[u8]| {
        let path = made.dir.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    };
    put("map/unittextures/leaf_1.tga", &halves([30, 40, 15, 0], [0, 0, 0, 0]));
    put(
        "map/unittextures/leaf_2.tga",
        &halves([0, 20, 180, 255], [0, 20, 180, 0]),
    );
    put("map/objects3d/cedar1.s3o", &model(40.0, ["leaf_1.tga", "leaf_2.tga"]));
    put(
        "map/features/cedar.lua",
        b"local Cedar1 = {\n\tblocking = true,\n\tupright = true,\n}\n",
    );
    // Two that only name Recoil's own, and one of crystals, whose model the map lacks.
    put(
        "map/mapconfig/featureplacer/set.lua",
        br#"return { objectlist = { { name = "cedar1", x = 400, z = 80, rot = 0 }, { name = "cedar1", x = 0, z = 80, rot = 0 },
            { name = "treetype6", x = 320, z = 480, rot = 0 }, { name = "treetype4", x = 480, z = 80, rot = 0 },
            { name = "old oak.4", x = 560, z = 80, rot = 0 }, { name = "x_crystal_teal2", x = 320, z = 400, rot = 0 } } }"#,
    );
    let (map, vfs) = made.import(1.0).unwrap();
    let props = Props::load(&vfs, PROPS_JSON, map.extent()).unwrap().unwrap();
    let of = |name: &str| -> Vec<_> {
        let k = props
            .kinds
            .iter()
            .position(|k| k == name)
            .unwrap_or_else(|| panic!("{name}: {:?}", props.kinds)) as u32;
        props
            .props
            .iter()
            .filter(|p| p.0 == k)
            .map(|p| (p.1, p.2, p.4))
            .collect()
    };
    // A tree's name has `tree` in it, by which it falls over; one on the map's edge stays.
    assert_eq!(of("tree_cedar1"), [(400.0, 80.0, 3.0), (1.0, 80.0, 3.0)]);
    // `treetype6` is as `treetype2`: the first fir, 1.3 times as large.
    let firs = of("standard_fir_tree_a");
    assert_eq!(
        firs.len(),
        4,
        "with the one the .smf has, and one whose name is no file's"
    );
    let size = |x: f32| firs.iter().find(|f| f.0 == x).unwrap().2;
    assert!((size(320.0) / size(480.0) - 1.3).abs() < 0.01, "{firs:?}");
    assert_eq!(of("crystal_teal2").len(), 1);

    let read = |name: &str| ae_model::Model::from_bytes(&vfs.read(&own::model_path(name)).unwrap()).unwrap();
    let cedar = read("tree_cedar1").materials[0].clone();
    assert_eq!(cedar.alpha, ae_model::AlphaMode::Mask { cutoff: 0.5 });
    assert!(cedar.transmission > 0.0 && cedar.metallic_roughness_texture.is_none());
    // The firs are the engine's: the map names them and depends on their package.
    assert!(!vfs.exists(&own::model_path("standard_fir_tree_a")));
    let map = ae_vfs::Package::open(made.dir.join("out")).unwrap();
    assert_eq!(map.manifest.depends, [STANDARD]);
    let none: [&Path; 0] = [];
    let whole = ae_vfs::with_dependencies(&none, &ae_sim::build::engine_packages(), map).unwrap();
    let mut all = ae_vfs::Vfs::new();
    all.mount_packages(&whole);
    let fir = ae_model::Model::from_bytes(&all.read(&own::model_path("standard_fir_tree_a")).unwrap()).unwrap();
    assert_eq!(fir.materials[0].alpha, ae_model::AlphaMode::Mask { cutoff: 0.5 });
    assert!(read("crystal_teal2").materials[0].emissive_texture.is_some());
    let kinds: serde_json::Value = serde_json::from_slice(&vfs.read(own::KINDS_JSON).unwrap()).unwrap();
    let (cedar, crystal) = (&kinds["kinds"]["tree_cedar1"], &kinds["kinds"]["crystal_teal2"]);
    assert_eq!(kinds["kinds"]["standard_fir_tree_a"]["burns"], true);
    assert!(
        cedar["burns"] == true && cedar["health"] == 4.0 && cedar.get("cover").is_none(),
        "{cedar}"
    );
    assert!(crystal.get("cover").is_some(), "{crystal}");
}
