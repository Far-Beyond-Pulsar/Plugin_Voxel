//! Edits where the numbers of layers are the largest a world has: solid cells,
//! rays, coarser levels and the noise domain there are as near the ground, and
//! past them an edit is refused, not wrapped around to the other end.
use glam::DVec3;
use helio_voxel_world::grid::{Shape, MAX_LAYER};
use helio_voxel_world::layers::TerrainLayers;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Cell, Planet, PlanetRecipe};

fn plane(voxel_size_m: f64) -> Planet {
    Planet::new(PlanetRecipe {
        shape: Shape::InfinitePlane,
        voxel_size_m,
        terrain: TerrainLayers::flat().source(3),
        ..Default::default()
    })
    .unwrap()
}

fn brush(at: DVec3, radius: f64, shape: BrushShape, op: BrushOp) -> Brush {
    Brush {
        center: at.to_array(),
        radius,
        shape,
        op,
        material: 3,
        height: 0.0,
    }
}

#[test]
fn the_last_layers_are_as_any_others() {
    for voxel in [0.01, 0.1, 1.0] {
        for end in [1.0, -1.0] {
            for shape in [BrushShape::Cube, BrushShape::Sphere] {
                let what = format!("{voxel} m voxels, {end}, {shape:?}");
                let mut planet = plane(voxel);
                let grid = *planet.grid();
                let mut last = f64::from(MAX_LAYER) * voxel;
                if shape == BrushShape::Sphere {
                    // Its volume points end before its layers.
                    last = last.min(26_000_000.0);
                }
                let at = DVec3::new(300.4 * voxel, end * (last - 200.0 * voxel), -80.0 * voxel);
                let (op, back) = if end > 0.0 {
                    (BrushOp::Add, BrushOp::Remove)
                } else {
                    (BrushOp::Remove, BrushOp::Add)
                };
                planet.apply(brush(at, 40.0 * voxel, shape, op)).unwrap();
                planet.apply(brush(at, 12.0 * voxel, shape, back)).unwrap();
                let solid_out = end < 0.0;
                let middle = grid.locate(at).0;
                let cell = |up: i32| Cell::new(middle.face, middle.i, middle.j, middle.k + up);
                // Out of it, in it, in the hole in it, and through again.
                for (up, solid) in [
                    (-60, solid_out),
                    (-25, !solid_out),
                    (0, solid_out),
                    (25, !solid_out),
                    (60, solid_out),
                ] {
                    assert_eq!(planet.solid(cell(up)), solid, "{what}: {up} layers up");
                }
                // A ray from the middle meets what is solid at its cells.
                for way in [DVec3::Y, DVec3::NEG_Y, DVec3::X] {
                    let hit = planet.raycast(at, way, 1_000.0 * voxel);
                    let from = if solid_out { 0.0 } else { 12.0 };
                    let hit = hit.unwrap_or_else(|| panic!("{what}: {way}"));
                    assert!(
                        (hit.distance / voxel - from).abs() < 2.0,
                        "{what}: {way}: {} cells",
                        hit.distance / voxel
                    );
                    assert!(planet.solid(hit.cell), "{what}");
                }
                // Coarser cells show the same place.
                for level in 1..4 {
                    let [i, j, k] = [middle.i, middle.j, middle.k + 25].map(|v| v >> level);
                    let kind = planet.sample_kind(level, middle.face, i, j, k).0;
                    assert_eq!(kind != 0, !solid_out, "{what}: level {level}");
                }
                // Sealed among many, it is what it was.
                let far = at + DVec3::X * 500.0 * voxel;
                for n in 0..80 {
                    let at = far + DVec3::X * f64::from(n) * 6.0 * voxel;
                    planet.apply(brush(at, 2.0 * voxel, shape, op)).unwrap();
                }
                assert_eq!(planet.solid(cell(25)), !solid_out, "{what}: sealed");
                assert_eq!(planet.solid(cell(0)), solid_out, "{what}: sealed");
            }
        }
    }
}

#[test]
fn past_the_last_layers_an_edit_is_refused() {
    for voxel in [0.01, 0.1, 1.0] {
        for end in [1.0, -1.0] {
            for shape in [BrushShape::Cube, BrushShape::Sphere] {
                for layers in [f64::from(MAX_LAYER) + 1.0, 2.2e9, 4.3e9, 1.0e15] {
                    let mut planet = plane(voxel);
                    let at = DVec3::Y * (end * layers * voxel);
                    let error = planet.apply(brush(at, 4.0 * voxel, shape, BrushOp::Add));
                    let error = error.expect_err("past the last layer");
                    assert!(error.contains("outside"), "{error}");
                }
            }
        }
    }
}

/// Over a planet: as high as its volume points reach, and no higher.
#[test]
fn spheres_far_over_a_planet_are_exact_or_refused() {
    let mut planet = Planet::new(PlanetRecipe {
        radius_m: 5_000.0,
        voxel_size_m: 0.5,
        terrain: TerrainLayers::flat().source(3),
        ..Default::default()
    })
    .unwrap();
    let out = DVec3::new(0.3, 1.0, 0.2).normalize();
    for radii in [1.5, 2.9] {
        let at = out * 5_000.0 * radii;
        let ball = brush(at, 30.0, BrushShape::Sphere, BrushOp::Add);
        planet.apply(ball).unwrap();
        let hit = planet.raycast(at + out * 100.0, -out, 500.0).unwrap();
        assert!((hit.distance - 70.0).abs() < 1.5, "{}", hit.distance);
    }
    for radii in [3.0, 5.0, 1.0e6] {
        let at = out * 5_000.0 * radii;
        let error = planet.apply(brush(at, 30.0, BrushShape::Sphere, BrushOp::Add));
        assert!(error.is_err(), "{radii} radii");
    }
}
