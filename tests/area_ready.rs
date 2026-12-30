//! Whether the ground of a place is made, as whoever waits to go there asks
//! (`AreaReadyRegistration`): what a terrain that is not built, does not build,
//! is elsewhere or moves answers, and that physics then finds every block.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::time::{Duration, Instant};

use engine_backend::scene::level_streaming::sources::{AreaReadyRegistration, StreamingSource};
use glam::DVec3;
use pulsar_scene_model::{Transform, TransformValue};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::{Block, Placement, Region};
use voxel_component::runtime::{VoxelWorlds, wait_for_voxel_worlds};
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent};

/// Just over the ground of [`flat`].
const PLACE: DVec3 = DVec3::new(3.0, 3.0, -5.0);

/// `terrain` with level ground at 2 m, on an object at `position`. Returns the
/// component.
fn add(world: &mut World, terrain: VoxelTerrainComponent, position: [f64; 3]) -> Entity {
    let owner = world.spawn();
    world.insert(
        owner,
        Transform::new(TransformValue {
            position,
            ..TransformValue::default()
        }),
    );
    let terrain = pulsar_world_registry::attach_value(world, owner, terrain).unwrap();
    let ground = VoxelTerrainLayersComponent::flat(2.0);
    pulsar_world_registry::attach_value(world, owner, ground).unwrap();
    terrain
}

/// A world with level ground at 2 m, and its terrain.
fn flat() -> (World, Entity) {
    let mut world = World::new();
    let terrain = add(
        &mut world,
        VoxelTerrainComponent::infinite_plane(),
        [0.0; 3],
    );
    (world, terrain)
}

fn settle(world: &mut World) {
    assert!(wait_for_voxel_worlds(world, Duration::from_secs(120)));
}

fn is_ready(world: &World, place: DVec3) -> bool {
    let source = StreamingSource::at(place.to_array());
    let mut asked = 0;
    let ready = pulsar_plugins::registered::<AreaReadyRegistration>().all(|plugin| {
        asked += 1;
        (plugin.is_ready)(world, &source)
    });
    assert!(asked > 0, "the plugin answers");
    ready
}

/// Ask for `place` until it is ready, with `meanwhile` after each time.
fn wait(world: &mut World, place: DVec3, mut meanwhile: impl FnMut(&mut World)) {
    // Less than the time after which a place counts as ready without its ground.
    let deadline = Instant::now() + Duration::from_secs(20);
    while !is_ready(world, place) {
        assert!(Instant::now() < deadline, "{place} never got ready");
        meanwhile(world);
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The blocks a character at `place` needs that are not known yet, and all.
fn blocks_around(world: &World, place: DVec3) -> (usize, usize) {
    let (mut loading, mut all) = (0, 0);
    for (_, placed) in pulsar_solids::sources(world) {
        let near = Region::around(place, DVec3::new(1.5, 2.0, 1.5));
        let at = placed.source.frame().unwrap_or(Placement::IDENTITY);
        let mut blocks = Vec::new();
        placed.source.blocks(&at.around(&near), &mut blocks);
        for (id, _) in blocks {
            all += 1;
            loading += usize::from(matches!(placed.source.block(id), Block::Loading));
        }
    }
    (loading, all)
}

#[test]
fn a_ready_place_has_every_block_physics_asks_for() {
    let (mut world, _) = flat();
    assert!(
        !is_ready(&world, PLACE),
        "nothing looked at the terrain yet"
    );
    VoxelWorlds::default().step(&mut world);
    assert!(!is_ready(&world, PLACE), "its world is not built");
    settle(&mut world);
    assert!(!is_ready(&world, PLACE), "nobody asked for its ground yet");
    wait(&mut world, PLACE, |_| {});
    let (loading, all) = blocks_around(&world, PLACE);
    assert!(all > 0 && loading == 0, "{loading} of {all} are missing");
    assert!(is_ready(&world, PLACE), "it stays ready");
    let elsewhere = PLACE + DVec3::X * 100.0;
    assert!(!is_ready(&world, elsewhere), "each place for itself");
}

#[test]
fn a_place_without_ground_waits_for_none() {
    assert!(is_ready(&World::new(), PLACE), "there is no terrain");
    let (mut world, _) = flat();
    settle(&mut world);
    assert!(is_ready(&world, PLACE + DVec3::Y * 500.0), "high above it");

    // A planet that is still being built holds up what is on it alone.
    let mut world = World::new();
    add(
        &mut world,
        VoxelTerrainComponent::planet(2_000.0),
        [1.0e6, 0.0, 0.0],
    );
    assert!(is_ready(&world, PLACE), "the planet is far away");
    assert!(!is_ready(&world, DVec3::new(1.0e6, 2_002.0, 0.0)));
}

#[test]
fn a_terrain_that_does_not_build_holds_nobody_up() {
    let mut world = World::new();
    let mut terrain = VoxelTerrainComponent::infinite_plane();
    terrain.voxel_size = -1.0;
    add(&mut world, terrain, [0.0; 3]);
    assert!(!is_ready(&world, PLACE), "nobody knows yet");
    settle(&mut world);
    assert!(is_ready(&world, PLACE));
}

/// Two terrains over each other: both have to be there.
#[test]
fn every_terrain_at_the_place_counts() {
    let (mut world, _) = flat();
    settle(&mut world);
    wait(&mut world, PLACE, |_| {});
    add(&mut world, VoxelTerrainComponent::plane(64.0), [0.0; 3]);
    assert!(!is_ready(&world, PLACE), "the second is not built");
    settle(&mut world);
    assert!(!is_ready(&world, PLACE), "its ground is not made");
    wait(&mut world, PLACE, |_| {});
    assert_eq!(blocks_around(&world, PLACE).0, 0);
}

#[test]
fn many_places_are_ready_at_the_same_time() {
    let (mut world, _) = flat();
    settle(&mut world);
    let places: Vec<DVec3> = (0..20)
        .map(|n| PLACE + DVec3::X * 2.5 * f64::from(n))
        .collect();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        // All are asked each time, as many scripts would.
        let ready = places.iter().filter(|place| is_ready(&world, **place));
        if ready.count() == places.len() {
            break;
        }
        assert!(Instant::now() < deadline, "they never got ready together");
        std::thread::sleep(Duration::from_millis(1));
    }
    let loading = places.iter().map(|place| blocks_around(&world, *place).0);
    assert_eq!(loading.sum::<usize>(), 0);
}

/// Another world in its place has other ground, whatever was ready before.
#[test]
fn a_rebuilt_terrain_is_made_again() {
    let (mut world, terrain) = flat();
    settle(&mut world);
    wait(&mut world, PLACE, |_| {});
    world
        .get_mut::<VoxelTerrainComponent>(terrain)
        .unwrap()
        .seed += 1;
    VoxelWorlds::default().step(&mut world);
    assert!(!is_ready(&world, PLACE), "other ground is being built");
    settle(&mut world);
    assert!(!is_ready(&world, PLACE), "its ground is not made");
    wait(&mut world, PLACE, |_| {});
    assert_eq!(blocks_around(&world, PLACE).0, 0);
}

/// Ground that passes under the place gets ready too, however fast it goes,
/// and ground that hardly moved still is.
#[test]
fn ground_that_moves_gets_ready() {
    let (mut world, terrain) = flat();
    settle(&mut world);
    let owner = pulsar_scene_model::attachments::owner_of(&world, terrain).unwrap();
    let shift = move |world: &mut World, metres: f64| {
        let mut transform = world.get_mut::<Transform>(owner).unwrap();
        transform.get_mut().position[0] += metres;
    };
    wait(&mut world, PLACE, |world| shift(world, 10.0));
    wait(&mut world, PLACE, |_| {});
    shift(&mut world, 0.5);
    assert!(is_ready(&world, PLACE), "it is made a little further too");
    shift(&mut world, 50.0);
    assert!(!is_ready(&world, PLACE), "other ground is there");
}
