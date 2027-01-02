use super::rock::RockRecipe;
use super::tree::ChunkTree;
use super::*;

/// The cells of a list of balls, later ones over earlier (0: air).
struct Balls(Vec<(DVec3, f64, u8)>);

impl BodyShape for Balls {
    fn bounds(&self) -> [IVec3; 2] {
        let boxes = self
            .0
            .iter()
            .map(|(c, r, _)| [(*c - *r).floor(), (*c + *r).ceil()]);
        let all = boxes.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        all.unwrap_or_default().map(|v| v.as_ivec3())
    }
    fn uniform(&self, lo: IVec3, size: i32) -> Option<u8> {
        // Slow and exact, on small boxes only: the shape's own promise is
        // what is under test elsewhere.
        if size > BLOCK {
            return None;
        }
        let first = self.cell(lo);
        let cells =
            (0..size.pow(3)).map(|i| IVec3::new(i % size, i / size % size, i / size / size));
        cells
            .into_iter()
            .all(|c| self.cell(lo + c) == first)
            .then_some(first)
    }
    fn cell(&self, c: IVec3) -> u8 {
        let p = c.as_dvec3() + 0.5;
        let last = self.0.iter().rev().find(|(at, r, _)| p.distance(*at) <= *r);
        last.map_or(0, |(_, _, m)| *m)
    }
}

fn rock(seed: u32) -> RockRecipe {
    RockRecipe {
        seed,
        size: 9.0,
        voxel: 0.1,
        roughness: 1.0,
        craters: 0.7,
        surface: 5,
        inside: 3,
        ore: 9,
        ore_share: 0.05,
        voxels: Surface::Blocks,
    }
}

fn cells_in([lo, hi]: [IVec3; 2]) -> impl Iterator<Item = IVec3> {
    let s = hi - lo;
    (0..s.x * s.y * s.z).map(move |i| lo + IVec3::new(i % s.x, i / s.x % s.y, i / s.x / s.y))
}

/// What is stored is the shape, cell for cell, negative cells and chunk
/// borders included, however it is packed; and the renderer's trees of
/// every level hold what the body does.
#[test]
fn a_body_and_its_trees_hold_the_shape() {
    let shape = Balls(vec![
        (DVec3::new(3.0, -2.0, 1.0), 40.0, 3),
        (DVec3::new(20.0, 10.0, 0.0), 24.0, 7),
        (DVec3::new(-30.0, 4.0, 8.0), 6.0, 0),
        (DVec3::new(60.0, 61.0, 62.0), 9.0, 4),
    ]);
    let body = VoxelBody::new(0.5, Surface::Blocks, &shape);
    let [lo, hi] = shape.bounds();
    let mut solid = 0;
    for c in cells_in([lo - 3, hi + 3]) {
        assert_eq!(body.material(c).unwrap_or(0), shape.cell(c), "{c}");
        solid += u64::from(shape.cell(c) != 0);
    }
    assert_eq!(body.voxels(), solid);
    assert!(body.levels() >= 4);
    for level in 0..body.levels() {
        let mut held = 0;
        for key in body.chunks(level) {
            let tree: ChunkTree = body.tree(level, key).unwrap();
            let chunk = &body.levels[level as usize][&key];
            let mut layers = [CHUNK, 0];
            for c in cells_in([IVec3::ZERO, IVec3::splat(CHUNK)]) {
                let m = chunk.block(block_index(c >> 3)).cell(c & 7);
                assert_eq!(tree.cell(c), m, "level {level} chunk {key} cell {c}");
                if m != 0 {
                    layers = [layers[0].min(c.z), layers[1].max(c.z + 1)];
                    held += 1;
                }
            }
            // Full mids say 16 layers at once.
            assert!(
                tree.z[0] <= layers[0] && tree.z[1] >= layers[1],
                "{key}: {:?}",
                tree.z
            );
        }
        // Halving keeps the volume, nearly: a cell is solid from half full.
        let volume = held as f64 * f64::from(8u32.pow(level));
        let off = volume / solid as f64 - 1.0;
        assert!(
            off.abs() < 0.03 * f64::from(1 << level),
            "level {level}: {off}"
        );
    }
}

/// The hull holds every voxel and touches some with each side, a rock's is
/// far smaller than its box, and it is closed: every edge is of two sides,
/// once each way.
#[test]
fn a_hull_is_close_around_the_voxels() {
    let ball = |x: f64, r: f64, m: u8| (DVec3::new(x, 0.3 * x, 2.0), r, m);
    let bodies = [
        VoxelBody::new(0.5, Surface::Blocks, &Balls(vec![ball(0.0, 30.0, 3)])),
        VoxelBody::new(
            0.5,
            Surface::Blocks,
            &Balls(vec![ball(-20.0, 11.0, 3), ball(40.0, 1.2, 4)]),
        ),
        VoxelBody::new(0.5, Surface::Blocks, &Balls(vec![ball(0.0, 0.9, 1)])),
        VoxelBody::new(
            0.5,
            Surface::Blocks,
            &Balls(vec![
                ball(7.0, 9.0, 3),
                ball(-9.0, 14.0, 2),
                ball(3.0, 17.0, 5),
            ]),
        ),
    ];
    for (n, body) in bodies.into_iter().enumerate() {
        let hull = body.hull().unwrap();
        let mut edges: FxHashMap<[u32; 2], i32> = FxHashMap::default();
        let mut volume = 0.0;
        let [lo, hi] = body.bounds().unwrap().map(|c| (c / 0.5).round().as_ivec3());
        for t in &hull.triangles {
            let [a, b, c] = t.map(|i| hull.corners[i as usize].as_dvec3());
            volume += a.dot(b.cross(c)) / 6.0;
            for i in 0..3 {
                *edges.entry([t[i], t[(i + 1) % 3]]).or_default() += 1;
            }
            let out = (b - a).cross(c - a);
            if out.length() < 1e-3 {
                continue;
            }
            let out = out.normalize();
            // The furthest corner of a voxel along the side's way out is on it.
            let furthest = cells_in([lo, hi])
                .filter(|c| body.material(*c).is_some())
                .map(|c| {
                    out.dot(
                        c.as_dvec3()
                            + DVec3::select(out.cmpgt(DVec3::ZERO), DVec3::ONE, DVec3::ZERO),
                    )
                })
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                (furthest - out.dot(a)).abs() < 1e-2,
                "body {n}: {furthest} {}",
                out.dot(a)
            );
        }
        for (&[a, b], &times) in &edges {
            assert_eq!((times, edges.get(&[b, a])), (1, Some(&1)), "body {n}");
        }
        assert!(hull.triangles.len() <= 92, "{}", hull.triangles.len());
        assert!(volume >= body.voxels() as f64 * 0.999, "body {n}");
        if n == 0 {
            let whole = (hi - lo).as_dvec3().element_product();
            assert!(volume < 0.66 * whole, "{}", volume / whole);
        }
    }
    // A dug body's follows what is left.
    let mut half = VoxelBody::new(1.0, Surface::Blocks, &Balls(vec![ball(0.0, 20.0, 3)]));
    half.edit(IVec3::new(0, -40, -40), IVec3::splat(40), |_, _| 0);
    assert_eq!(half.bounds().unwrap()[1].x, 0.0);
    half.edit(IVec3::splat(-40), IVec3::splat(41), |_, _| 0);
    assert!(half.bounds().is_none() && half.hull().is_none());
}

/// Trees made ahead are those made when asked for, and a dig after them
/// leaves none of the old ones behind.
#[test]
fn trees_made_ahead_are_the_bodys() {
    let mut body = VoxelBody::new(0.1, Surface::Blocks, &Balls(vec![(DVec3::ZERO, 50.0, 3u8)]));
    let same = |body: &VoxelBody| {
        let asked = body.clone();
        for level in 0..body.levels() {
            for key in body.chunks(level) {
                assert_eq!(
                    body.tree(level, key),
                    asked.tree(level, key),
                    "{level} {key}"
                );
            }
        }
    };
    body.make_trees();
    same(&body);
    body.make_trees();
    body.ball(DVec3::new(4.0, 0.3, 0.0), 1.55, None);
    same(&body);
}

/// A dug body is the body made without what was dug, at every level, its
/// trees and counts with it; another body that shared its blocks is as it
/// was.
#[test]
fn a_dig_is_the_shape_without_it() {
    let ball = (DVec3::ZERO, 50.0, 3u8);
    let body = VoxelBody::new(0.1, Surface::Blocks, &Balls(vec![ball]));
    let mut dug = body.clone();
    let edit = dug.ball(DVec3::new(4.0, 0.3, 0.0), 1.55, None);
    let hole = (DVec3::new(40.0, 3.0, 0.0), 15.5, 0u8);
    let want = VoxelBody::new(0.1, Surface::Blocks, &Balls(vec![ball, hole]));
    assert_eq!(dug, want);
    assert_eq!(edit.taken, [(3, body.voxels() - dug.voxels())]);
    assert!(edit.put.is_empty());
    for level in 0..body.levels() {
        let changed: FxHashSet<IVec3> = edit
            .chunks
            .iter()
            .filter(|(l, _)| *l == level)
            .map(|(_, key)| *key)
            .collect();
        for key in body.chunks(level).chain(dug.chunks(level)) {
            assert_eq!(
                body.tree(level, key) != dug.tree(level, key),
                changed.contains(&key),
                "level {level} {key}"
            );
        }
    }
    // Filling the hole with another material: what was solid stays.
    let put = dug.ball(DVec3::new(4.0, 0.3, 0.0), 1.55, Some(8));
    assert!(put.taken.is_empty() && put.put.len() == 1);
    assert_eq!(dug.material(IVec3::new(40, 3, 0)), Some(8));
    assert_eq!(dug.material(IVec3::ZERO), Some(3));
    assert!(dug.ball(DVec3::new(90.0, 0.0, 0.0), 2.0, None).is_empty());
    assert_eq!(
        body,
        VoxelBody::new(0.1, Surface::Blocks, &Balls(vec![ball]))
    );
}

/// A ray meets the first solid voxel, on the side it comes from: checked
/// against the ray's own steps through single voxels.
#[test]
fn rays_meet_the_first_voxel() {
    let body = VoxelBody::rock(rock(3));
    let mut met = 0;
    for n in 0..400 {
        let f =
            |k: i32| f64::from(crate::noise::hash3(n, k, 1, 77)) / f64::from(u32::MAX) * 2.0 - 1.0;
        let from = DVec3::new(f(0), f(1), f(2)).normalize_or(DVec3::X) * 7.0;
        let to = DVec3::new(f(3), f(4), f(5)) * 3.0;
        let dir = (to - from).normalize();
        let hit = body.raycast(from, dir, 20.0);
        // Every voxel the ray crosses, in order, by its crossings.
        let inv = dir.recip();
        let mut c = (from / 0.1).floor().as_ivec3();
        let (mut t, mut first) = (0.0, None);
        while t < 20.0 {
            if body.material(c).is_some() {
                first = Some((c, t));
                break;
            }
            let side = (c.as_dvec3()
                + DVec3::select(dir.cmpgt(DVec3::ZERO), DVec3::ONE, DVec3::ZERO))
                * 0.1;
            let to = (side - from) * inv;
            t = to.min_element();
            let axis = to.to_array().iter().position(|v| *v == t).unwrap();
            c[axis] += if dir[axis] > 0.0 { 1 } else { -1 };
        }
        match (hit, first) {
            (None, None) => {}
            (Some(hit), Some((cell, t))) => {
                assert_eq!(hit.cell, cell, "ray {n}");
                assert!(
                    (hit.distance - t).abs() < 1e-9,
                    "ray {n}: {} {t}",
                    hit.distance
                );
                assert!(hit.normal.dot(dir) < 0.0);
                assert_eq!(Some(hit.material), body.material(cell));
                met += 1;
            }
            other => panic!("ray {n}: {other:?}"),
        }
    }
    assert!(met > 100, "{met}");
    let inside = body.raycast(DVec3::ZERO, DVec3::X, 1.0).unwrap();
    assert_eq!((inside.distance, inside.normal), (0.0, DVec3::ZERO));
    // Along an axis, on the cells' own planes.
    assert!(body
        .raycast(DVec3::new(0.0, 0.0, 9.0), -DVec3::Z, 20.0)
        .is_some());
    assert!(body
        .raycast(DVec3::new(0.0, 0.0, 9.0), DVec3::Z, 20.0)
        .is_none());
}

/// Pieces are what no face joins: two balls that touch at an edge are two,
/// a cut through a bar leaves its halves where they were.
#[test]
fn what_no_longer_touches_is_a_piece() {
    struct Bar;
    impl BodyShape for Bar {
        fn bounds(&self) -> [IVec3; 2] {
            [IVec3::new(-100, -20, -20), IVec3::new(200, 20, 20)]
        }
        fn uniform(&self, _: IVec3, _: i32) -> Option<u8> {
            None
        }
        fn cell(&self, c: IVec3) -> u8 {
            let [lo, hi] = self.bounds();
            u8::from(c.cmpge(lo).all() && c.cmplt(hi).all()) * 2
        }
    }
    let mut bar = VoxelBody::new(0.1, Surface::Blocks, &Bar);
    assert_eq!(bar.split(), [bar.clone()]);
    // A cut one voxel thick, but for one voxel of it.
    let bridge = IVec3::new(30, -20, 19);
    bar.edit(
        IVec3::new(30, -20, -20),
        IVec3::new(31, 20, 20),
        |c, was| if c == bridge { was } else { 0 },
    );
    assert_eq!(bar.split().len(), 1);
    bar.edit(bridge, bridge + 1, |_, _| 0);
    let pieces = bar.split();
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0].voxels(), 169 * 1600);
    assert_eq!(pieces[1].voxels(), 130 * 1600);
    assert_eq!(pieces[0].material(IVec3::new(31, 0, 0)), Some(2));
    assert_eq!(pieces[1].material(IVec3::new(31, 0, 0)), None);
    assert_eq!(pieces[1].material(IVec3::new(29, 0, 0)), Some(2));
    // Corner to corner.
    let mut two = VoxelBody::new(
        0.1,
        Surface::Blocks,
        &Balls(vec![(DVec3::splat(0.5), 0.1, 1)]),
    );
    two.edit(IVec3::new(1, 1, 0), IVec3::new(2, 2, 1), |_, _| 1);
    assert_eq!(two.split().len(), 2);
}

/// A rock is one piece about its size, bumpy, of its three materials, the
/// same every time; and its shape's word about whole boxes is true.
#[test]
fn rocks_are_irregular_and_whole() {
    let mut volumes = Vec::new();
    for seed in 0..6 {
        let recipe = rock(seed);
        let body = VoxelBody::rock(recipe);
        assert_eq!(body, VoxelBody::rock(recipe), "seed {seed}");
        assert_eq!(body.split().len(), 1);
        let [lo, hi] = body.bounds().unwrap();
        let across = (hi - lo).max_element();
        assert!((6.0..12.0).contains(&across), "seed {seed}: {across} m");
        let ball = std::f64::consts::PI / 6.0 * 9.0f64.powi(3);
        let volume = body.voxels() as f64 * 0.001;
        assert!(
            (0.12..0.9).contains(&(volume / ball)),
            "seed {seed}: {volume} m3"
        );
        volumes.push(body.voxels());
        let mut by = [0u64; 128];
        body.cubes(|_, size, m| by[usize::from(m)] += (size as u64).pow(3));
        let share = |m: usize| by[m] as f64 / body.voxels() as f64;
        assert!(
            share(3) > 0.4 && share(5) > 0.02 && share(9) > 0.005,
            "seed {seed}: {} {} {}",
            share(3),
            share(5),
            share(9)
        );
    }
    volumes.dedup();
    assert_eq!(volumes.len(), 6);
}

/// Mass, centre and inertia of a plain box are the text book's.
#[test]
fn a_body_weighs_what_its_voxels_do() {
    struct Box3;
    impl BodyShape for Box3 {
        fn bounds(&self) -> [IVec3; 2] {
            [IVec3::new(-8, 0, 3), IVec3::new(72, 20, 13)]
        }
        fn uniform(&self, _: IVec3, _: i32) -> Option<u8> {
            None
        }
        fn cell(&self, c: IVec3) -> u8 {
            let [lo, hi] = self.bounds();
            u8::from(c.cmpge(lo).all() && c.cmplt(hi).all())
        }
    }
    let body = VoxelBody::new(0.5, Surface::Blocks, &Box3);
    let it = body.mass(|_| 2000.0).unwrap();
    let s = DVec3::new(40.0, 10.0, 5.0);
    let mass = s.x * s.y * s.z * 2000.0;
    assert!((it.mass / mass - 1.0).abs() < 1e-12);
    assert!(it.centre.distance(DVec3::new(16.0, 5.0, 4.0)) < 1e-9);
    let want = DVec3::new(
        s.y * s.y + s.z * s.z,
        s.x * s.x + s.z * s.z,
        s.x * s.x + s.y * s.y,
    ) * mass
        / 12.0;
    for a in 0..3 {
        for b in 0..3 {
            let want = if a == b { want[a] } else { 0.0 };
            assert!((it.inertia.col(a)[b] - want).abs() < 1e-6 * mass, "{a} {b}");
        }
    }
}

/// A leaf of a ball's surface faces away from the ball's centre, across
/// chunk borders too, and one inside or in a slab's middle faces nowhere in
/// particular.
#[test]
fn a_leaf_faces_out_of_the_solid() {
    let centre = DVec3::new(3.0, -5.0, 60.0);
    let body = VoxelBody::new(1.0, Surface::Blocks, &Balls(vec![(centre, 40.0, 7)]));
    let (mut leaves, mut worst) = (0, 1.0f64);
    for key in body.chunks(0) {
        let tree = body.tree(0, key).unwrap();
        for mid in 0..64 {
            let [occ, full] = tree.mids[mid];
            let leaves_set = (0..64).filter(|leaf| (occ & !full) >> leaf & 1 != 0);
            for (next, leaf) in (tree.first[mid] as usize..).zip(leaves_set) {
                let bits = |b: i32| IVec3::new(b & 3, b >> 2 & 3, b >> 4);
                let at = key * 64 + bits(mid as i32) * 16 + bits(leaf) * 4;
                let out = (at.as_dvec3() + 2.0 - centre).normalize();
                worst = worst.min(out.dot(tree.leaves[next].normal.as_dvec3()));
                leaves += 1;
            }
        }
    }
    // A leaf's own size against the ball's radius, and the steps of cells.
    assert!(leaves > 1000 && worst > 0.93, "{leaves} leaves, {worst}");
}

/// A dug copy keeps the chunks the dig did not touch, and only those.
#[test]
fn a_dug_copy_shares_the_chunks_it_kept() {
    let body = VoxelBody::new(1.0, Surface::Blocks, &Balls(vec![(DVec3::ZERO, 70.0, 7)]));
    let mut dug = body.clone();
    let edit = dug.ball(DVec3::new(70.0, 0.0, 0.0), 6.0, None);
    for level in 0..body.levels() {
        for key in body.chunks(level) {
            assert_eq!(
                body.chunk(level, key) != dug.chunk(level, key),
                edit.chunks.contains(&(level, key)),
                "level {level} chunk {key}"
            );
        }
    }
}
