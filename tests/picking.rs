//! A click on a planet: its ground is what a ray meets, from space, from an
//! orbit beside it and standing on it, whatever is in its box.

// The plugin as the editor links it: its root, with every registration.
use voxel_plugin as _;

use engine_backend::subsystems::render::helio_renderer::SceneInteraction;
use glam::{DVec3, Vec3};
use pulsar_scene_model::world_ext::SceneWorldExt;
use pulsar_scene_model::{SpawnObject, TransformValue};
use pulsar_scenedb::World;
use voxel_component::VoxelTerrainComponent;

const RADIUS: f64 = 200_000.0;

fn spawn(world: &mut World, id: &str, position: DVec3) {
    let place = TransformValue {
        position: position.to_array(),
        rotation: [20.0, 130.0, -15.0],
        ..Default::default()
    };
    world
        .spawn_object(SpawnObject::new(id).with_id(id).with_transform(place))
        .unwrap();
    let object = world.entity_for(id).unwrap();
    let terrain = VoxelTerrainComponent::planet(RADIUS);
    pulsar_world_registry::attach_value(world, object, terrain).unwrap();
}

#[test]
fn a_planet_is_picked_by_its_ground() {
    let mut world = World::new();
    let far = DVec3::new(3.0e6, 1.0e6, -2.0e6);
    spawn(&mut world, "near", DVec3::ZERO);
    spawn(&mut world, "far", far);
    assert!(voxel_component::runtime::wait_for_voxel_worlds(
        &mut world,
        std::time::Duration::from_secs(120)
    ));

    let interaction = SceneInteraction::default();
    let pick = |from: DVec3, along: DVec3| {
        let along = along.normalize().as_vec3();
        interaction.pick(&world, from, along)
    };
    // From high over one of them: down at it, across at the other, and past
    // its edge, where its box still is.
    let eye = DVec3::Y * (RADIUS * 3.0);
    assert_eq!(pick(eye, -eye).as_deref(), Some("near"));
    assert_eq!(pick(eye, far - eye).as_deref(), Some("far"));
    let corner = DVec3::new(0.97, 0.0, 0.97) * RADIUS;
    assert_eq!(pick(eye, corner - eye), None);
    // Standing on it: the ground under the feet, not the sky.
    let ground = interaction
        .placement_point(&world, eye, Vec3::NEG_Y, None)
        .expect("ground");
    let feet = ground + DVec3::Y * 1.7;
    assert!((ground.length() - RADIUS).abs() < 20_000.0);
    assert_eq!(pick(feet, DVec3::NEG_Y).as_deref(), Some("near"));
    let below = interaction
        .placement_point(&world, feet, Vec3::NEG_Y, None)
        .expect("ground");
    assert!(below.distance(ground) < 0.05, "{below} {ground}");
    assert_eq!(pick(feet, DVec3::Y), None);
}
