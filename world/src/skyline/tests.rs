use super::*;
use crate::edits::{Brush, BrushOp, BrushShape};
use crate::feature_recipe::FeatureRecipe;
use crate::grid::{Shape, Surface};
use crate::layers::TerrainLayers;
use crate::planet::PlanetRecipe;
use glam::DVec3;
use rayon::prelude::*;

fn numbers(mut state: u64) -> impl FnMut() -> f64 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Things built around `eye`, some small and high, one large.
fn build(planet: &mut Planet, eye: DVec3, next: &mut impl FnMut() -> f64) {
    let up = planet.grid().up(eye);
    let side = up.any_orthonormal_vector();
    let mut brush = |along: f64, across: f64, height: f64, radius: f64, op: BrushOp| {
        let center = eye + side * along + up.cross(side) * across + up * height;
        planet
            .apply(Brush {
                center: center.to_array(),
                radius,
                shape: if radius > 1.0 {
                    BrushShape::Cube
                } else {
                    BrushShape::Sphere
                },
                op,
                material: 7,
                height: 0.0,
            })
            .unwrap();
    };
    for _ in 0..90 {
        let (along, across) = (next() * 200.0 - 100.0, next() * 200.0 - 100.0);
        brush(
            along,
            across,
            next() * 40.0,
            0.3 + next() * 2.0,
            BrushOp::Add,
        );
        brush(across, along, next() * 6.0 - 4.0, 1.0, BrushOp::Remove);
    }
    brush(150.0, 60.0, 0.0, 30.0, BrushOp::Add);
}

/// A ray that passes the open air in steps ends where one through every cell
/// on its way does: over forests, craters, cliffs and caves, on smooth
/// ground and on a plane, past what was built, across the faces' sides.
#[test]
fn skipped_air_holds_nothing() {
    let earth = |voxel: f64, surface: Surface, shape: Shape| PlanetRecipe {
        voxel_size_m: voxel,
        surface,
        shape,
        plane_size_m: 4_000.0,
        terrain: TerrainLayers::earth().source(7),
        features: FeatureRecipe::earth().grow(voxel, 7),
        ..Default::default()
    };
    let worlds = [
        ("earth", earth(0.1, Surface::Blocks, Shape::Sphere)),
        ("smooth", earth(0.25, Surface::Smooth, Shape::Sphere)),
        ("plane", earth(0.2, Surface::Blocks, Shape::Plane)),
        ("smooth plane", earth(0.25, Surface::Smooth, Shape::Plane)),
        (
            "desert",
            PlanetRecipe {
                terrain: TerrainLayers::desert().source(7),
                ..Default::default()
            },
        ),
        (
            "moon",
            PlanetRecipe {
                radius_m: 20_000.0,
                voxel_size_m: 0.5,
                terrain: TerrainLayers::moon().source(7),
                features: FeatureRecipe::moon().grow(0.5, 7),
                ..Default::default()
            },
        ),
    ];
    worlds.into_par_iter().for_each(|(name, recipe)| {
        let mut planet = Planet::new(recipe).unwrap();
        let mut next = numbers(0x51_7cc1);
        let mut rays = Vec::new();
        for spot in 0..5 {
            let at = if planet.grid().is_plane() {
                DVec3::new(next() - 0.5, 0.0, next() - 0.5) * 3_000.0
            } else if spot == 0 {
                // Beside a corner of the cube's faces.
                DVec3::new(1.0, 1.0 + 1e-6, 1.0 - 1e-6).normalize()
            } else {
                DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize()
            };
            let ground = planet.surface_point(at, 1.7);
            if spot < 2 {
                build(&mut planet, ground, &mut next);
            }
            let up = planet.grid().up(ground);
            let side = up.any_orthonormal_vector();
            for n in 0..10 {
                let turn = next() * std::f64::consts::TAU;
                let level = side * turn.cos() + up.cross(side) * turn.sin();
                let height = [0.0, 3.0, 30.0, 200.0][n % 4] * next();
                let slope = (next() - 0.7) * if n % 3 == 0 { 2.0 } else { 0.2 };
                rays.push((ground + up * height, (level + up * slope).normalize()));
            }
        }
        let (mut met, mut far) = (0, 0.0f64);
        for (n, (origin, direction)) in rays.into_iter().enumerate() {
            let matter = [Matter::All, Matter::Ground][n % 2];
            let steps = planet.raycast_of(origin, direction, 250.0, matter);
            let cells = planet.raycast_cell_by_cell(origin, direction, 250.0, matter);
            let same = match (&steps, &cells) {
                (Some(a), Some(b)) => {
                    met += 1;
                    far = far.max(a.distance);
                    a.cell == b.cell
                        && (a.distance - b.distance).abs() < 1e-6
                        && a.normal.dot(b.normal) > 0.999
                }
                (None, None) => true,
                _ => false,
            };
            assert!(
                same,
                "{name}: ray {n} from {origin:?} along {direction:?}: {steps:?}, cell by cell {cells:?}"
            );
        }
        eprintln!("{name}: {met} rays met something, the farthest {far:.0} m away");
        assert!(met > 20, "{name}: {met} rays met something");
    });
}

/// A long ray ends where a walk through every block does, or a block after it, over hills,
/// craters and cliffs, far past where it starts to look at coarser cells.
#[test]
fn long_rays_end_on_the_ground_they_meet() {
    let worlds = [
        ("earth", TerrainLayers::earth(), Surface::Blocks),
        ("smooth", TerrainLayers::earth(), Surface::Smooth),
        ("desert", TerrainLayers::desert(), Surface::Blocks),
        ("moon", TerrainLayers::moon(), Surface::Blocks),
    ];
    worlds.into_par_iter().for_each(|(name, terrain, surface)| {
        let voxel_size_m = 0.5;
        let planet = Planet::new(PlanetRecipe {
            voxel_size_m,
            surface,
            terrain: terrain.source(7),
            ..Default::default()
        })
        .unwrap();
        let mut next = numbers(0x2f_91b3);
        let (mut met, mut far) = (0, 0.0f64);
        for _ in 0..14 {
            let at = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
            let eye = planet.surface_point(at, 2.0 + 80.0 * next());
            let up = planet.grid().up(eye);
            let side = up.any_orthonormal_vector();
            let turn = next() * std::f64::consts::TAU;
            let along = side * turn.cos() + up.cross(side) * turn.sin();
            let way = (along - up * (0.2 * next())).normalize();
            let exact = planet.raycast(eye, way, 2_000.0);
            let long = planet.long_ray(eye, way, 2_000.0, Matter::All);
            let (Some(exact), Some(long)) = (&exact, &long) else {
                assert_eq!(exact.is_some(), long.is_some(), "{name}: {eye:?} {way:?}");
                continue;
            };
            // Where it grazes a crest, the coarser look may pass its edge.
            assert!(
                (-1e-6..2.0 * voxel_size_m).contains(&(long.distance - exact.distance)),
                "{name}: {} m, but there is ground at {} m, from {eye:?} along {way:?}",
                long.distance,
                exact.distance,
            );
            met += 1;
            far = far.max(long.distance);
        }
        eprintln!("{name}: {met} rays met the ground, the farthest {far:.0} m away");
        assert!(met > 6 && far > 500.0, "{name}: {met} rays, {far} m");
    });
}

/// A brush is known of in every square it reaches and all over them, at every
/// level, and nowhere else.
#[test]
fn additions_are_known_of_where_they_are() {
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *planet.grid();
    let mut additions = Additions::default();
    assert_eq!(additions.over(3, 2, 10, 10), i32::MIN);
    let eye = grid.at_radial(DVec3::new(0.2, 1.0, 0.1), grid.radius() + 40.0);
    let (cell, _) = grid.locate(eye);
    for radius in [0.5, 60.0] {
        let faces = Brush {
            center: eye.to_array(),
            radius,
            shape: BrushShape::Sphere,
            op: BrushOp::Add,
            material: 7,
            height: 0.0,
        }
        .resolve(&grid)
        .unwrap();
        for face in &faces {
            additions.add(&grid, face);
        }
        let cells = (radius / grid.voxel_size()) as i32;
        for level in 0..grid.levels() {
            let over = |i: i32| additions.over(level, cell.face, i >> level, cell.j >> level);
            for i in [cell.i - cells, cell.i, cell.i + cells] {
                assert!(over(i) >= cell.k + cells, "level {level}, {radius} m");
            }
            if level < 6 {
                assert_eq!(over(cell.i + 40 * cells + 4096), i32::MIN, "level {level}");
            }
        }
    }
}
