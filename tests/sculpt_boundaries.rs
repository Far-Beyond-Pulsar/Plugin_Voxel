//! Sculpting across the boundaries of the voxel grid: a stamp on a chunk
//! boundary, on the edge and the corner of a planet's cube faces, and a stroke
//! dragged over an edge change the ground on every side, at the coarse levels
//! of detail too, and leave the ground past the brush as it was.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::sync::Arc;
use std::time::Duration;

use glam::DVec3;
use helio_pass_voxel_planet::chunks::CHUNK;
use helio_pass_voxel_planet::{Planet, TerrainSource};
use helio_voxel_data::{VoxelBrushOp, VoxelBrushShape};
use pulsar_scenedb::{Entity, World};
use voxel_component::VoxelTerrainComponent;
use voxel_component::runtime::{VoxelTerrainRuntime, VoxelWorlds, wait_for_voxel_worlds};
use voxel_component::sculpt::{VoxelBrushRequest, VoxelBrushTool, sculpt};

/// A planet of 0.1 m blocks, its world built.
fn planet_scene() -> (World, Entity) {
    let mut terrain = VoxelTerrainComponent::planet(6_371_000.0);
    terrain.generator_parameters = String::new();
    terrain.voxel_size = 0.1;
    terrain.seed = TerrainSource::default().seed;
    let mut world = World::new();
    let owner = world.spawn();
    let entity = pulsar_world_registry::attach_value(&mut world, owner, terrain).unwrap();
    settle(&mut world);
    VoxelTerrainRuntime::of(&world, entity)
        .unwrap()
        .set_wait_for_bricks(true);
    (world, entity)
}

fn settle(world: &mut World) {
    assert!(wait_for_voxel_worlds(world, Duration::from_secs(300)));
}

fn shown(world: &World, entity: Entity) -> Arc<Planet> {
    VoxelTerrainRuntime::of(world, entity)
        .and_then(|r| r.world())
        .expect("a built world")
}

/// Half a metre under the ground, `metres` along `toward` from over `at`.
fn under(planet: &Planet, at: DVec3, toward: DVec3, metres: f64) -> DVec3 {
    let up = at.normalize();
    let along = (toward - up * toward.dot(up)).normalize();
    planet.surface_point(at + along * metres, -0.5)
}

/// Whether the block at `p` is solid at level of detail `level`.
fn solid(planet: &Planet, p: DVec3, level: u32) -> bool {
    let cell = planet.grid().locate(p).0;
    let (i, j, k) = (cell.i >> level, cell.j >> level, cell.k >> level);
    planet.sample_kind(level, cell.face, i, j, k).0 != 0
}

fn brush(shape: VoxelBrushShape, radius: f32) -> VoxelBrushRequest {
    VoxelBrushRequest {
        op: VoxelBrushOp::Remove,
        shape,
        radius,
        material: 0,
        form: None,
        single_block: false,
        align: Default::default(),
        tool: VoxelBrushTool::Stamp,
        strength: 1.0,
        falloff: 0.0,
    }
}

/// One sample of a stroke from over `at`, straight down, stamped.
fn click(world: &mut World, entity: Entity, at: DVec3, brush: VoxelBrushRequest, start: bool) {
    let up = at.normalize();
    sculpt(world, entity, at + up * 3.0, -up, brush, start).unwrap();
    // A sample far from the last stamp waits for a pick nobody answers here,
    // then walks the exact ground.
    std::thread::sleep(Duration::from_millis(200));
    VoxelWorlds::default().step(world);
    settle(world);
}

/// Dig a 3 m brush at `direction` and check the ground 1 m from it `toward`
/// each side is gone at every level checked, and 5 m from it is left.
fn dig_reaches(direction: DVec3, toward: &[DVec3], shape: VoxelBrushShape, sides: &[u8]) {
    let (mut world, entity) = planet_scene();
    let planet = shown(&world, entity);
    let at = planet.surface_point(direction, 0.0);
    let inside: Vec<_> = toward.iter().map(|&t| under(&planet, at, t, 1.0)).collect();
    let outside: Vec<_> = toward.iter().map(|&t| under(&planet, at, t, 5.0)).collect();
    let mut faces: Vec<u8> = inside
        .iter()
        .map(|&p| planet.grid().locate(p).0.face)
        .collect();
    faces.sort_unstable();
    faces.dedup();
    assert_eq!(faces, sides, "the probes lie on the faces meant");
    for &p in inside.iter().chain(&outside) {
        assert!(solid(&planet, p, 0), "ground before the dig at {p}");
    }

    click(&mut world, entity, at, brush(shape, 3.0), true);

    let planet = shown(&world, entity);
    for &p in &inside {
        for level in 0..4 {
            assert!(!solid(&planet, p, level), "dug at {p}, level {level}");
        }
    }
    for &p in &outside {
        assert!(solid(&planet, p, 0), "left at {p}");
    }
}

/// The edge of the cube faces +X and +Y.
const EDGE: DVec3 = DVec3::new(1.0, 1.0, 0.1);
/// Across [`EDGE`]: into +X, into +Y.
const OVER_EDGE: [DVec3; 2] = [DVec3::new(1.0, -1.0, 0.0), DVec3::new(-1.0, 1.0, 0.0)];

#[test]
fn a_ball_on_a_face_edge_digs_both_faces() {
    dig_reaches(EDGE, &OVER_EDGE, VoxelBrushShape::Sphere, &[0, 2]);
}

#[test]
fn a_cube_on_a_face_edge_digs_both_faces() {
    dig_reaches(EDGE, &OVER_EDGE, VoxelBrushShape::Cube, &[0, 2]);
}

#[test]
fn a_ball_on_a_cube_corner_digs_all_three_faces() {
    let toward = [DVec3::X, DVec3::Y, DVec3::Z];
    dig_reaches(DVec3::ONE, &toward, VoxelBrushShape::Sphere, &[0, 2, 4]);
}

#[test]
fn a_ball_on_a_chunk_boundary_digs_both_chunks() {
    let (world, entity) = planet_scene();
    let grid = *shown(&world, entity).grid();
    let (cell, _) = grid.locate(DVec3::new(0.2, 1.0, 0.3).normalize() * grid.radius());
    // The first column of the chunk, at its boundary with the one before.
    let i = f64::from(cell.i / CHUNK * CHUNK);
    let j = f64::from(cell.j) + 0.5;
    let k = f64::from(cell.k);
    let at = grid.position(cell.face, [i, j, k]);
    let along = grid.position(cell.face, [i + 10.0, j, k]) - at;
    let chunk = |p: DVec3| grid.locate(p).0.i / CHUNK;
    assert_ne!(chunk(at + along), chunk(at - along));
    drop(world);
    dig_reaches(at, &[along, -along], VoxelBrushShape::Sphere, &[cell.face]);
}

/// A drag from one face to the other digs a trench with no gap at the edge.
#[test]
fn a_stroke_over_a_face_edge_leaves_no_gap() {
    let (mut world, entity) = planet_scene();
    let planet = shown(&world, entity);
    let at = planet.surface_point(EDGE, 0.0);
    let [from, to] = OVER_EDGE.map(|t| under(&planet, at, -t, 3.0));
    let trench: Vec<_> = (-4..=4)
        .map(|k| {
            let p = from.lerp(to, 0.5 + f64::from(k) / 10.0);
            planet.surface_point(p, -0.3)
        })
        .collect();
    for &p in &trench {
        assert!(solid(&planet, p, 0), "ground before the stroke at {p}");
    }

    let ball = brush(VoxelBrushShape::Sphere, 1.0);
    click(&mut world, entity, from, ball, true);
    click(&mut world, entity, to, ball, false);

    let planet = shown(&world, entity);
    for &p in &trench {
        assert!(!solid(&planet, p, 0), "dug at {p}");
    }
}
