//! Ground stamps in a level (`voxel_component::stamps`): a stamp is part of
//! the world of the terrain it is nearest, and follows its object.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use glam::{DVec3, Quat};
use pulsar_scene_model::Transform;
use pulsar_scenedb::{Entity, World};
use voxel_component::stamps::StampSync;
use voxel_component::world::entity_source;
use voxel_component::{VoxelStampComponent, VoxelTerrainComponent};

fn place(world: &mut World, object: Entity, at: DVec3) {
    let value = pulsar_scene_model::TransformValue {
        position: at.to_array(),
        rotation: Quat::IDENTITY.to_array()[..3].try_into().unwrap(),
        scale: [1.0; 3],
    };
    world.insert(object, Transform::new(value));
}

fn stamps_of(world: &World, terrain: Entity) -> Vec<[i64; 3]> {
    let component = world.get::<VoxelTerrainComponent>(terrain).unwrap();
    let source = entity_source(world, terrain, component).unwrap();
    source.recipe.stamps.0.iter().map(|s| s.place).collect()
}

#[test]
fn a_stamp_follows_its_object_onto_the_nearest_terrain() {
    let mut world = World::new();
    let mut planet = |world: &mut World, at: DVec3| {
        let object = world.spawn();
        place(world, object, at);
        pulsar_world_registry::attach_value(world, object, VoxelTerrainComponent::planet(1_000.0))
            .unwrap()
    };
    let here = planet(&mut world, DVec3::ZERO);
    let there = planet(&mut world, DVec3::new(10_000.0, 0.0, 0.0));
    let object = world.spawn();
    place(&mut world, object, DVec3::new(0.0, 1_010.0, 0.0));
    let stamp =
        pulsar_world_registry::attach_value(&mut world, object, VoxelStampComponent::default())
            .unwrap();
    let mut sync = StampSync::new(&world);
    sync.poll(&mut world);
    // Its place is its direction on the planet, at any height.
    assert_eq!(stamps_of(&world, here), [[0, 100_000, 0]]);
    assert!(stamps_of(&world, there).is_empty());
    place(&mut world, object, DVec3::new(10_000.0, -1_000.0, 0.0));
    sync.poll(&mut world);
    assert!(stamps_of(&world, here).is_empty());
    assert_eq!(stamps_of(&world, there), [[0, -100_000, 0]]);
    world
        .get_mut::<VoxelStampComponent>(stamp)
        .unwrap()
        .enabled = false;
    sync.poll(&mut world);
    assert!(stamps_of(&world, there).is_empty());
}
