use super::*;
use crate::body::rock::RockRecipe;

/// A ball without another, their exact distances in cells.
struct Bitten {
    centre: DVec3,
    radius: f64,
    bite: Option<(DVec3, f64)>,
}

impl Bitten {
    fn depth(&self, p: DVec3) -> f64 {
        let ball = self.radius - p.distance(self.centre);
        self.bite
            .map_or(ball, |(at, r)| ball.min(p.distance(at) - r))
    }
}

impl BodyShape for Bitten {
    fn bounds(&self) -> [IVec3; 2] {
        [
            (self.centre - self.radius).floor().as_ivec3(),
            (self.centre + self.radius).ceil().as_ivec3(),
        ]
    }
    fn uniform(&self, lo: IVec3, size: i32) -> Option<u8> {
        let half = f64::from(size) * 0.5;
        let depth = self.depth(lo.as_dvec3() + half);
        (depth.abs() > half * 3f64.sqrt()).then_some(if depth > 0.0 { 3 } else { 0 })
    }
    fn cell(&self, _: IVec3) -> u8 {
        unreachable!("a smooth body asks for samples")
    }
    fn sample(&self, c: IVec3) -> (f64, u8) {
        let depth = self.depth(c.as_dvec3());
        (depth, if depth > 0.0 { 3 } else { 0 })
    }
}

const VOXEL: f64 = 0.25;

fn ball() -> Bitten {
    Bitten {
        centre: DVec3::new(3.3, -7.2, 1.7),
        radius: 41.0,
        bite: None,
    }
}

fn body(shape: &Bitten) -> VoxelBody {
    VoxelBody::new(VOXEL, Surface::Smooth, shape)
}

fn random(n: i32, k: i32) -> f64 {
    f64::from(crate::noise::hash3(n, k, 1, 77)) / f64::from(u32::MAX) * 2.0 - 1.0
}

fn way(n: i32, k: i32) -> DVec3 {
    DVec3::new(random(n, k), random(n, k + 1), random(n, k + 2)).normalize_or(DVec3::X)
}

/// Rays meet a ball where it is, and say which way its surface faces, whether
/// it was made so or a bite was dug out of it.
#[test]
fn rays_meet_the_shape_itself() {
    let whole = ball();
    let bitten = Bitten {
        bite: Some((DVec3::new(38.0, -3.0, 6.0), 15.0)),
        ..ball()
    };
    let mut dug = body(&whole);
    let (at, r) = bitten.bite.unwrap();
    assert!(!dug.ball(at * VOXEL, r * VOXEL, None).is_empty());
    for (name, body, shape) in [
        ("whole", body(&whole), &whole),
        ("made bitten", body(&bitten), &bitten),
        ("dug", dug, &bitten),
    ] {
        let mut met = 0;
        for n in 0..2000 {
            let from = shape.centre + way(n, 0) * 70.0;
            let dir = (shape.centre + way(n, 3) * 40.0 - from).normalize();
            let hit = body.raycast(from * VOXEL, dir, 200.0 * VOXEL);
            // The shape's own surface along the ray, by its distances.
            let mut t = 0.0;
            while t < 150.0 && shape.depth(from + dir * t) < -1e-4 {
                t += -shape.depth(from + dir * t);
            }
            let graze = |t: f64| {
                let near = |k: i32| shape.depth(from + dir * (t + f64::from(k) * 0.2));
                (-20..20).map(near).fold(f64::MIN, f64::max) < 0.3
            };
            match (hit, t < 150.0) {
                (Some(hit), true) => {
                    let p = from + dir * (hit.distance / VOXEL);
                    // Where the bite's rim is sharp, a cell rounds it.
                    let rim = bitten.bite.is_some_and(|(at, r)| {
                        (p.distance(at) - r).abs() < 2.0
                            && (p.distance(shape.centre) - shape.radius).abs() < 2.0
                    });
                    if rim || graze(t) {
                        continue;
                    }
                    assert!(
                        shape.depth(p).abs() < 0.04,
                        "{name} ray {n}: {}",
                        shape.depth(p)
                    );
                    let out = match shape.bite {
                        Some((at, r)) if (p.distance(at) - r).abs() < 0.1 => at - p,
                        _ => p - shape.centre,
                    };
                    let along = hit.normal.dot(out.normalize());
                    assert!(along > 0.995, "{name} ray {n}: {along}");
                    assert_eq!(hit.material, 3);
                    met += 1;
                }
                (None, false) => {}
                _ => assert!(
                    graze(t.min(150.0)) || t >= 150.0,
                    "{name} ray {n}: {hit:?} {t}"
                ),
            }
        }
        assert!(met > 1000, "{name}: {met}");
        assert!(body.solid(shape.centre * VOXEL));
        assert_eq!(
            body.material_at((shape.centre - DVec3::X * 41.1) * VOXEL),
            None
        );
        assert_eq!(
            body.material_at((shape.centre - DVec3::X * 40.9) * VOXEL),
            Some(3)
        );
    }
}

/// Every level's surface is the ball's, to a small part of its cells: where an
/// edge between two samples leaves the solid is where it leaves the ball.
#[test]
fn coarser_levels_keep_the_surface() {
    let shape = ball();
    let mut dug = body(&shape);
    let (at, r) = (DVec3::new(40.0, -7.0, 0.0), 12.0);
    dug.ball(at * VOXEL, r * VOXEL, None);
    let bitten = Bitten {
        bite: Some((at, r)),
        ..ball()
    };
    for (body, shape) in [(body(&shape), shape), (dug, bitten)] {
        assert!((4..8).contains(&body.levels()), "{}", body.levels());
        for (l, level) in body.levels.iter().enumerate().take(4) {
            let cell = f64::from(1 << l);
            let mut reader = Reader::new(level);
            let (mut edges, mut worst) = (0, 0.0f64);
            let [lo, hi] = shape.bounds();
            for c in boxed((hi - lo).max_element() / (1 << l) + 4) {
                let c = c + (lo >> l as i32) - 2;
                let a = reader.sample(c);
                assert_eq!(
                    a.distance > 0,
                    shape.depth(c.as_dvec3() * cell) > 0.0,
                    "{l} {c}"
                );
                assert_eq!(a.material != 0, a.distance > 0);
                for axis in IVec3::AXES {
                    let b = reader.sample(c + axis);
                    if (a.distance > 0) == (b.distance > 0) {
                        continue;
                    }
                    let share = f64::from(a.distance) / f64::from(a.distance - b.distance);
                    let p = (c.as_dvec3() + axis.as_dvec3() * share) * cell;
                    // A cell rounds the sharp rim of the bite.
                    let rim = shape.bite.is_some_and(|(at, r)| {
                        (p.distance(at) - r).abs() < 2.0 * cell
                            && (p.distance(shape.centre) - shape.radius).abs() < 2.0 * cell
                    });
                    if rim {
                        continue;
                    }
                    worst = worst.max(shape.depth(p).abs() / cell);
                    edges += 1;
                }
            }
            assert!(edges > 100, "level {l}: {edges}");
            // A ball of a few cells bends within one.
            let bend = 0.04 + 0.6 * cell / shape.bite.map_or(41.0, |(_, r)| r);
            assert!(worst < bend, "level {l}: {worst} of {bend}");
        }
    }
}

/// The renderer's tree holds what the body does: a cell is there where any of
/// its corners is solid, full where all are, and a stored leaf keeps its
/// samples, across the chunks' sides too.
#[test]
fn trees_hold_the_samples() {
    let mut body = body(&ball());
    body.ball(DVec3::new(0.0, 0.0, 30.0) * VOXEL, 17.0 * VOXEL, Some(9));
    for level in 0..body.levels() {
        let mut reader = Reader::new(&body.levels[level as usize]);
        let (mut leaves, mut cells) = (0, 0u64);
        for key in body.chunks(level) {
            let tree = body.tree(level, key).expect("a chunk that shows something");
            for bit in 0..64 * 64 {
                let (mid, leaf) = (bit / 64, bit % 64);
                let at = tree::cell_of_64(mid) * 16 + tree::cell_of_64(leaf) * 4;
                let mut any = 0u64;
                for cell in 0..64 {
                    let c = key * CHUNK + at + tree::cell_of_64(cell);
                    any |= u64::from(reader.corners(c).iter().any(|d| *d > 0)) << cell;
                }
                cells += u64::from(any.count_ones());
                let in_mid = tree.root_occ >> mid & 1 != 0;
                let [occupied, full] = match tree.root_full >> mid & 1 != 0 {
                    true => [u64::MAX; 2],
                    false => tree.mids[mid],
                };
                assert_eq!(
                    in_mid && occupied >> leaf & 1 != 0,
                    any != 0,
                    "{level} {key} {at}"
                );
                if any == 0 {
                    continue;
                }
                assert!(tree.z[0] <= at.z + 3 && tree.z[1] > at.z);
                if full >> leaf & 1 != 0 {
                    assert_eq!(any, u64::MAX);
                    continue;
                }
                let before = (occupied & !full) & ((1u64 << leaf) - 1);
                let held = &tree.leaves[(tree.first[mid] + before.count_ones()) as usize];
                assert_eq!(held.mask, any);
                let bytes = held.samples.as_ref().expect("a smooth leaf's samples");
                for n in 0..125 {
                    let c = key * CHUNK + at + IVec3::new(n % 5, n / 5 % 5, n / 25);
                    let (byte, want) = (bytes[n as usize], reader.sample(c));
                    let distance = i32::from(byte & 0x7f) * 2 - 127;
                    assert!((distance - want.distance).abs() <= 1, "{distance} {want:?}");
                    assert_eq!(byte & 0x40 != 0, want.distance > 0);
                    if want.distance > 0 {
                        assert_eq!(bytes[125 + usize::from(byte >> 7)], want.material);
                    }
                }
                leaves += 1;
            }
        }
        // Nothing shows in a chunk that is not listed.
        let mut all = 0u64;
        let around: FxHashSet<IVec3> = body.levels[level as usize]
            .keys()
            .flat_map(|key| boxed(3).map(move |c| *key + c - 1))
            .collect();
        for key in around {
            for c in boxed(CHUNK) {
                let c = key * CHUNK + c;
                all += u64::from(reader.corners(c).iter().any(|d| *d > 0));
            }
        }
        assert_eq!(all, cells, "level {level}");
        assert!(leaves > 0, "level {level}");
    }
}

/// A dug copy shares the chunks whose cells a dig left alone.
#[test]
fn a_dug_copy_shares_what_it_kept() {
    let body = body(&ball());
    let mut dug = body.clone();
    dug.ball(DVec3::new(44.0, -7.0, 1.0) * VOXEL, 4.0 * VOXEL, None);
    let mut kept = 0;
    for key in body.chunks(0) {
        let same = body.chunk(0, key) == dug.chunk(0, key);
        assert!(!same || body.tree(0, key) == dug.tree(0, key), "{key}");
        kept += usize::from(same);
    }
    assert!(kept > 0 && kept < body.chunks(0).count());
    // A dig beside the ball is none.
    assert!(dug
        .ball(DVec3::new(90.0, 0.0, 0.0) * VOXEL, 3.0 * VOXEL, None)
        .is_empty());
}

/// A cut ball is two, each with the surface it had and the cut's; and nothing
/// of one is left on the other.
#[test]
fn pieces_keep_their_surface() {
    let shape = ball();
    let mut body = body(&shape);
    // A trench of balls through the middle.
    for y in -14..15 {
        for z in -14..15 {
            let at = shape.centre + DVec3::new(0.0, f64::from(y), f64::from(z)) * 3.2;
            body.ball(at * VOXEL, 3.0 * VOXEL, None);
        }
    }
    let pieces = body.split();
    assert_eq!(pieces.len(), 2);
    assert_eq!(
        pieces.iter().map(VoxelBody::voxels).sum::<u64>(),
        body.voxels()
    );
    let mut met = 0;
    for n in 0..2000 {
        let from = shape.centre + way(n, 0) * 70.0;
        let dir = (shape.centre + way(n, 3) * 35.0 - from).normalize();
        let ray = |body: &VoxelBody| body.raycast(from * VOXEL, dir, 200.0 * VOXEL);
        let first = pieces.iter().filter_map(ray);
        let first = first.min_by(|a, b| a.distance.total_cmp(&b.distance));
        match (ray(&body), first) {
            (Some(a), Some(b)) => {
                assert!(
                    (a.distance - b.distance).abs() < 1e-9,
                    "ray {n}: {a:?} {b:?}"
                );
                met += 1;
            }
            (None, None) => {}
            other => panic!("ray {n}: {other:?}"),
        }
    }
    assert!(met > 1000);
    // One dug to nothing is nothing.
    body.ball(shape.centre * VOXEL, 60.0 * VOXEL, None);
    assert!(body.is_empty() && body.any_voxel().is_none() && body.hull().is_none());
}

/// Solid that touches only at a corner is apart, and neither piece loses the
/// surface there.
#[test]
fn corners_that_touch_part_cleanly() {
    let mut body = VoxelBody::new(
        1.0,
        Surface::Smooth,
        &Bitten {
            centre: DVec3::splat(7.4),
            radius: 0.8,
            bite: None,
        },
    );
    body.ball(DVec3::splat(8.6), 0.8, Some(5));
    let pieces = body.split();
    assert_eq!(pieces.len(), 2, "{}", body.voxels());
    for piece in &pieces {
        for level in 0..piece.levels() {
            let mut reader = Reader::new(&piece.levels[level as usize]);
            for c in boxed(24) {
                let shows = reader.corners(c - 4).iter().any(|d| *d > 0);
                let air = block_of(&piece.levels[level as usize], (c - 4) >> 3) == Block::Air;
                assert!(!shows || !air, "{c}");
            }
        }
    }
}

/// What physics gets: a closed surface on the ball, and the cells under it.
#[test]
fn the_skin_is_closed_and_on_the_surface() {
    let shape = ball();
    let body = body(&shape);
    let keys: Vec<IVec3> = body.chunks(0).collect();
    assert!(keys.len() > 1);
    // The parts meet: a corner of two is the same number in both.
    let (mut numbers, mut vertices, mut triangles) = (FxHashMap::default(), Vec::new(), Vec::new());
    for (corners, of_part) in body.skin(&keys) {
        let at: Vec<u32> = corners
            .iter()
            .map(|v| {
                *numbers
                    .entry(v.to_array().map(f32::to_bits))
                    .or_insert_with(|| {
                        vertices.push(*v);
                        vertices.len() as u32 - 1
                    })
            })
            .collect();
        triangles.extend(of_part.iter().map(|t| t.map(|i| at[i as usize])));
    }
    let mut edges = FxHashMap::<[u32; 2], i32>::default();
    let mut volume = 0.0;
    for t in &triangles {
        let [a, b, c] = t.map(|i| vertices[i as usize].as_dvec3() - shape.centre);
        volume += a.dot(b.cross(c)) / 6.0;
        for i in 0..3 {
            *edges.entry([t[i], t[(i + 1) % 3]]).or_default() += 1;
        }
    }
    for (&[a, b], &times) in &edges {
        assert_eq!((times, edges.get(&[b, a])), (1, Some(&1)));
    }
    let far = |v: &Vec3| (v.as_dvec3().distance(shape.centre) - shape.radius).abs();
    assert!(vertices.iter().map(far).fold(0.0, f64::max) < 0.04);
    let real = 4.0 / 3.0 * std::f64::consts::PI * shape.radius.powi(3);
    assert!((volume / real - 1.0).abs() < 2e-3, "{}", volume / real);
    let shell = body.shell();
    assert!(!shell.is_empty());
    for c in shell {
        for i in 0..8 {
            assert!(shape.depth((c + corner(i)).as_dvec3()) > -0.02);
        }
    }
    // And it weighs what the ball does.
    let mass = body.mass(|_| 1000.0).unwrap();
    let want = real * VOXEL.powi(3) * 1000.0;
    assert!((mass.mass / want - 1.0).abs() < 2e-3);
    assert!(mass.centre.distance(shape.centre * VOXEL) < 0.01 * VOXEL);
}

/// A smooth rock is the rock of blocks without the steps: as much of it, in
/// one piece, inside the same hull to a cell.
#[test]
fn a_smooth_rock_is_the_same_rock() {
    for seed in 0..4 {
        let recipe = RockRecipe {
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
        };
        let blocks = VoxelBody::rock(recipe);
        let smooth = VoxelBody::rock(RockRecipe {
            voxels: Surface::Smooth,
            ..recipe
        });
        assert_eq!(smooth.split().len(), 1);
        let share = smooth.voxels() as f64 / blocks.voxels() as f64;
        assert!((share - 1.0).abs() < 0.01, "seed {seed}: {share}");
        let (mut met, mut off) = (0, 0.0f64);
        for n in 0..500 {
            let from = way(n, 0) * 9.0;
            let dir = (way(n, 3) * 2.0 - from).normalize();
            let ray = |body: &VoxelBody| body.raycast(from, dir, 20.0);
            if let (Some(a), Some(b)) = (ray(&smooth), ray(&blocks)) {
                off += (a.distance - b.distance).abs();
                met += 1;
            }
        }
        assert!(met > 200 && off / f64::from(met) < 0.1, "{met}: {off}");
    }
}
