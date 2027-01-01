use super::*;
use crate::feature_recipe::FeatureRecipe;
use crate::grid::Shape as World;
use crate::layers::TerrainLayers;
use crate::{BrushOp, BrushShape, Matter, PlanetRecipe, Surface};

/// Flat ground of one-metre cells, solid under y = 0.
fn flat() -> Planet {
    Planet::new(PlanetRecipe {
        shape: World::InfinitePlane,
        voxel_size_m: 1.0,
        terrain: TerrainLayers::flat_at(0.0).source(3),
        ..Default::default()
    })
    .unwrap()
}

/// A box of cells about the middle of the cell at (x, y, z), y up.
fn cube(at: [i32; 3], radius: f64, height: f64, op: BrushOp) -> Brush {
    Brush {
        center: at.map(|v| f64::from(v) + 0.5),
        radius,
        shape: BrushShape::Cube,
        op,
        material: 5,
        height,
    }
}

/// The y of the first air over the ground at (x, z).
fn ground(planet: &Planet, x: i32, z: i32) -> i32 {
    let over = DVec3::new(f64::from(x) + 0.5, 500.0, f64::from(z) + 0.5);
    planet.surface_point_of(over, 0.0, Matter::Ground).y.round() as i32
}

/// A slab of 9x9 cells on a post `under` cells tall, on the ground at (x, z).
fn table(planet: &mut Planet, x: i32, z: i32, under: i32) -> i32 {
    let y = ground(planet, x, z);
    for up in 0..under {
        planet
            .apply(cube([x, y + up, z], 0.5, 0.5, BrushOp::Add))
            .unwrap();
    }
    planet
        .apply(cube([x, y + under, z], 4.5, 0.5, BrushOp::Add))
        .unwrap();
    y
}

#[test]
fn what_hangs_on_nothing_is_loose_and_the_rest_holds() {
    let mut planet = flat();
    let y = table(&mut planet, 20, 20, 6);
    let at = |x: i32, y: i32, z: i32| {
        let p = DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
        planet.grid().locate(p).0
    };
    let slab = at(17, y + 6, 23);
    assert!(planet.solid(slab));
    assert_eq!(planet.loose_at(slab, MAX_LOOSE), None, "it stands");
    // The ground beside it, and air.
    assert_eq!(planet.loose_at(at(30, y - 1, 30), MAX_LOOSE), None);
    assert_eq!(planet.loose_at(at(30, y + 9, 30), MAX_LOOSE), None);

    let dig = cube([20, y + 2, 20], 0.5, 0.5, BrushOp::Remove);
    planet.apply(dig).unwrap();
    let pieces = planet.loose_after(&dig, MAX_LOOSE);
    assert_eq!(pieces.len(), 1, "the foot stands");
    // The slab and the three cells of post under it.
    assert_eq!(pieces[0].cells, 81 + 3);
    assert_eq!(planet.loose_at(slab, MAX_LOOSE).as_ref(), Some(&pieces[0]));
    assert!(planet.solid(pieces[0].cell()));
    assert!(planet.loose_after(&dig, 83).is_empty(), "too large to fall");
    assert_eq!(planet.loose_after(&dig, 84), pieces);

    // As a body it is where it was, cell for cell.
    let (body, place) = planet.loose_body(&pieces[0]);
    assert_eq!(body.voxels(), 84);
    for x in 10..30 {
        for z in 10..30 {
            for up in 3..9 {
                let p = DVec3::new(x as f64 + 0.5, (y + up) as f64 + 0.5, z as f64 + 0.5);
                let cell = planet.grid().locate(p).0;
                assert_eq!(body.solid(place.to_local(p)), planet.solid(cell), "{p}");
            }
        }
    }
    let up = place.rotation * DVec3::Y;
    assert!((up - DVec3::Y).length() < 1.0e-9);
}

/// A beam on two posts holds until both are cut.
#[test]
fn a_bridge_falls_when_its_last_post_goes() {
    let mut planet = flat();
    let y = ground(&planet, 0, 0);
    for x in [0, 40] {
        for up in 0..5 {
            planet
                .apply(cube([x, y + up, 0], 0.5, 0.5, BrushOp::Add))
                .unwrap();
        }
    }
    for x in 0..=40 {
        planet
            .apply(cube([x, y + 5, 0], 0.5, 0.5, BrushOp::Add))
            .unwrap();
    }
    let mut cut = |x: i32| {
        let dig = cube([x, y, 0], 0.5, 0.5, BrushOp::Remove);
        planet.apply(dig).unwrap();
        let pieces = planet.loose_after(&dig, MAX_LOOSE);
        pieces.iter().map(|piece| piece.cells).collect::<Vec<_>>()
    };
    assert!(cut(0).is_empty());
    assert_eq!(cut(40), [41 + 4 + 4]);
}

/// The trees of the Earth preset stand; one whose trunk is cut through does
/// not, and what falls is what stood over the cut.
#[test]
fn a_tree_falls_when_its_trunk_is_cut() {
    let planet = Planet::new(PlanetRecipe {
        voxel_size_m: 0.1,
        terrain: TerrainLayers::earth().source(7),
        features: FeatureRecipe::earth().grow(0.1, 7),
        ..Default::default()
    })
    .unwrap();
    let grid = *planet.grid();
    let mut felled = 0;
    // Where trees stood last; elsewhere only if the preset's woods have moved.
    let known = [19, 121, 155];
    for t in known.into_iter().chain(0..512) {
        let a = f64::from(t) * 0.37;
        let way = DVec3::new(a.cos(), 0.8 + 0.1 * (a * 1.3).sin(), a.sin()).normalize();
        let foot = planet.surface_point_of(way * planet.outer_radius(), 0.0, Matter::Ground);
        // Trees stand on land, on trunks wider than three cells.
        if foot.length() < crate::planet::EARTH_RADIUS {
            continue;
        }
        let near = grid.locate(foot).0;
        let trunk = (-60..60)
            .step_by(3)
            .flat_map(|dj| {
                let along = (-60..60).step_by(3);
                along.map(move |di| (near.i + di, near.j + dj))
            })
            .map(|(i, j)| Cell::new(near.face, i, j, planet.terrain_top(near.face, i, j) + 12))
            .find(|&cell| planet.solid(cell) && planet.loose_at(cell, MAX_LOOSE).is_none());
        let Some(trunk) = trunk else { continue };
        let mut cut = planet.clone();
        let dig = Brush {
            center: grid.cell_center(trunk).to_array(),
            radius: 1.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        cut.apply(dig).unwrap();
        let started = std::time::Instant::now();
        let pieces = cut.loose_after(&dig, MAX_LOOSE);
        let took = started.elapsed();
        let Some(crown) = pieces.first().filter(|piece| piece.cells > 2000) else {
            continue;
        };
        let started = std::time::Instant::now();
        let (body, place) = cut.loose_body(crown);
        println!(
            "{} cells found in {took:?}, a body in {:?}",
            crown.cells,
            started.elapsed()
        );
        // Cells are narrower than high away from the middle of a face.
        let c = trunk;
        let at = |i, j, k| grid.cell_center(Cell::new(c.face, c.i + i, c.j + j, c.k + k));
        let sides = [at(1, 0, 0), at(0, 1, 0), at(0, 0, 1)].map(|p| p - at(0, 0, 0));
        let cell = sides[0].cross(sides[1]).dot(sides[2]).abs();
        let off = body.voxels() as f64 * grid.voxel_size().powi(3) / (crown.cells as f64 * cell);
        // A sparse crown resampled into a turned grid gains or loses a little.
        assert!((0.93..1.07).contains(&off), "{off}");
        // Its cells are over the cut, in the way that is up there.
        let up = place.rotation * DVec3::Y;
        assert!(up.dot(foot.normalize()) > 0.9999);
        felled += 1;
        if felled == 3 {
            break;
        }
    }
    assert!(felled > 0, "no tree was found");
}

/// Bit masks move as cells do.
#[test]
fn filling_a_brick_goes_through_faces_only() {
    let mut solid = [0u64; 8];
    let mut put = |x: usize, y: usize, z: usize| solid[z] |= 1 << (x + 8 * y);
    // A way that turns along every axis, and a cell that touches it at an edge.
    for x in 0..8 {
        put(x, 0, 0);
    }
    for y in 0..8 {
        put(7, y, 0);
    }
    for z in 0..8 {
        put(7, 7, z);
    }
    put(6, 6, 7);
    let mut from = [0; 8];
    from[0] = 1;
    let full = fill(&from, &solid);
    let count: u32 = full.iter().map(|slice| slice.count_ones()).sum();
    assert_eq!(count, 8 + 7 + 7);
    assert_eq!(full[7] >> (6 + 8 * 6) & 1, 0);
    for axis in 0..3 {
        for up in [true, false] {
            let moved = across(&full, axis, up);
            let back = across(&moved, axis, !up);
            let side: Mask = std::array::from_fn(|z| full[z] & back[z]);
            assert_eq!(back, side, "axis {axis}");
        }
    }
}

/// Every solid cell around, with its material, at a level.
fn cells(planet: &Planet, level: u32) -> Vec<(u32, u32)> {
    let half = planet.grid().cells() / 2 >> level;
    let mut out = Vec::new();
    for i in -4..40 >> level {
        for j in -40..4 >> level {
            for k in -4..24 >> level {
                out.push(planet.sample_kind(level, 2, half + i, half + j, k));
            }
        }
    }
    out
}

/// Taking a piece away takes its cells and no others, at every level, the same
/// when a level's edits are applied at once; undone, all is as it was; and
/// what a dig that never was would have cut off stays.
#[test]
fn felling_takes_the_piece_and_can_be_undone() {
    let mut planet = flat();
    let y = table(&mut planet, 20, 20, 6);
    let dig = cube([20, y + 2, 20], 0.5, 0.5, BrushOp::Remove);
    planet.apply(dig).unwrap();
    let cut = cells(&planet, 0);
    let piece = planet.loose_after(&dig, MAX_LOOSE).remove(0);
    let fell = planet.fell_brush(&piece);
    let old = planet.clone();
    planet.apply(fell).unwrap();
    let felled = cells(&planet, 0);
    let solid = |cells: &[(u32, u32)]| cells.iter().filter(|c| c.0 == 1).count() as u64;
    assert_eq!(solid(&cut) - solid(&felled), piece.cells);
    let gone = planet.grid().cell_center(piece.cell());
    assert!(!planet.solid(piece.cell()));
    assert!(solid(&cells(&planet, 1)) < solid(&cells(&old, 1)));
    let places = crate::queries::changed_places(&old, &planet).unwrap();
    assert!(places.iter().any(|(at, reach)| at.distance(gone) <= *reach));
    assert!(places.iter().all(|(at, reach)| at.length() + reach < 100.0));

    // More digging on top, and the same edits at once.
    let later = cube([22, y, 21], 1.5, 1.5, BrushOp::Remove);
    planet.apply(later).unwrap();
    let mut brushes = Vec::new();
    let mut again = planet.clone();
    while let Some(brush) = again.undo() {
        brushes.insert(0, brush);
        if brush == fell {
            assert_eq!(cells(&again, 0), cut, "the piece is back");
            let back = crate::queries::changed_places(&planet, &again);
            assert!(back.is_none_or(|places| {
                places.iter().any(|(at, reach)| at.distance(gone) <= *reach)
            }));
        }
    }
    assert_eq!(brushes.len(), planet.edits().len());
    let mut once = flat();
    once.apply_all(&brushes).unwrap();
    assert_eq!(once.edits().hash(), planet.edits().hash());
    for level in 0..3 {
        assert_eq!(cells(&once, level), cells(&planet, level), "level {level}");
    }

    // Without the dig it stands, and the edit takes nothing.
    let mut stands = flat();
    brushes.retain(|brush| *brush != dig);
    stands.apply_all(&brushes).unwrap();
    assert!(stands.solid(piece.cell()));
}

/// A long history, most of it baked at once, is the one applied in turn, and
/// its latest edits undo to the same world, pieces that fell put back.
#[test]
fn a_long_history_with_falls_is_the_same_baked_at_once() {
    let mut planet = flat();
    let mut brushes = Vec::new();
    let mut add = |planet: &mut Planet, brush: Brush| {
        planet.apply(brush).unwrap();
        brushes.push(brush);
    };
    for n in 0..60 {
        let (x, z) = (n % 8 * 5, n / 8 * 5);
        let y = ground(&planet, x, z);
        for up in 0..70 {
            add(&mut planet, cube([x, y + up, z], 0.5, 0.5, BrushOp::Add));
        }
        let dig = cube([x, y + 3, z], 0.5, 0.5, BrushOp::Remove);
        add(&mut planet, dig);
        let pieces = planet.loose_after(&dig, MAX_LOOSE);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].cells, 66);
        let fell = planet.fell_brush(&pieces[0]);
        add(&mut planet, fell);
    }
    let mut once = flat();
    once.apply_all(&brushes).unwrap();
    assert_eq!(once.edits().hash(), planet.edits().hash());
    let assert_alike = |once: &Planet, planet: &Planet| {
        for level in 0..3 {
            assert_eq!(cells(once, level), cells(planet, level), "level {level}");
        }
    };
    assert_alike(&once, &planet);

    let undone = 2048;
    for brush in brushes.iter().rev().take(undone) {
        assert_eq!(once.undo(), Some(*brush));
    }
    let mut before = flat();
    before
        .apply_all(&brushes[..brushes.len() - undone])
        .unwrap();
    assert_eq!(once.edits().hash(), before.edits().hash());
    assert_alike(&once, &before);
}

/// A piece of smooth ground falls as it was seen: rays meet the body where
/// they met the ground, on flat land and on a planet, whose cells the body's
/// are only nearly.
#[test]
fn a_smooth_piece_keeps_the_grounds_surface() {
    let plane = PlanetRecipe {
        shape: World::InfinitePlane,
        voxel_size_m: 0.5,
        surface: Surface::Smooth,
        terrain: TerrainLayers::flat_at(0.0).source(3),
        ..Default::default()
    };
    let round = PlanetRecipe {
        voxel_size_m: 0.5,
        surface: Surface::Smooth,
        terrain: TerrainLayers::flat_at(0.0).source(3),
        ..Default::default()
    };
    for (name, recipe, over) in [
        ("plane", plane, DVec3::new(40.3, 500.0, -17.1)),
        (
            "planet",
            round,
            DVec3::new(0.3, 0.8, 0.52).normalize() * 7.0e6,
        ),
    ] {
        let mut planet = Planet::new(recipe).unwrap();
        let ground = planet.surface_point_of(over, 0.0, Matter::Ground);
        let up = planet.grid().up(ground);
        let side = up.any_orthonormal_vector();
        // A lump over the ground, of two balls and with a bite.
        let ball = |at: DVec3, radius: f64, op: BrushOp| Brush {
            center: at.to_array(),
            radius,
            shape: BrushShape::Sphere,
            op,
            material: if op == BrushOp::Add { 5 } else { 0 },
            height: 0.0,
        };
        let middle = ground + up * 14.0;
        for brush in [
            ball(middle, 4.0, BrushOp::Add),
            ball(middle + side * 3.5, 3.0, BrushOp::Add),
            ball(middle - side * 4.0, 2.0, BrushOp::Remove),
        ] {
            planet.apply(brush).unwrap();
        }
        let (cell, _) = planet.grid().locate(middle);
        let piece = planet.loose_at(cell, MAX_LOOSE).expect(name);
        let (body, place) = planet.loose_body(&piece);
        assert!(body.is_smooth());
        let (mut met, mut worst, mut all) = (0, 0.0f64, 0.0);
        for n in 0..400 {
            let f = |k: i32| {
                f64::from(crate::noise::hash3(n, k, 1, 7)) / f64::from(u32::MAX) * 2.0 - 1.0
            };
            // From the sides and over it: under it is the ground.
            let from = DVec3::new(f(0), f(1), f(2)).normalize_or(DVec3::X) * 12.0;
            let from = middle + from + up * (2.0 * from.dot(up).min(0.0).abs());
            let to = middle + DVec3::new(f(3), f(4), f(5)) * 3.0;
            let way = (to - from).normalize();
            let seen = planet.raycast(from, way, 12.0);
            let to_body = |p: DVec3| place.to_local(p);
            let dir = (to_body(from + way) - to_body(from)).normalize();
            let felt = body.raycast(to_body(from), dir, 12.0);
            if let (Some(seen), Some(felt)) = (seen, felt) {
                let off = (seen.distance - felt.distance).abs() * felt.normal.dot(-dir);
                (worst, all) = (worst.max(off), all + off);
                assert_eq!(felt.material, 5, "{name}");
                met += 1;
            }
        }
        assert!(met > 200, "{name}: {met}");
        // A blend straight across a cell is off a ball of radius r by up to
        // cell^2 / 8 r: 16 mm on the bite. Where the balls meet at an edge,
        // the planet's cells and the body's round it each their way.
        let mean = all / f64::from(met);
        assert!(mean < 0.016 && worst < 0.08, "{name}: {mean} m, {worst} m");
    }
}
