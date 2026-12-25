//! Ready-made worlds put into a level (`voxel_component::presets`): an
//! empty level gets the example level, a level's sky, sun, wind, haze, look
//! and terrain are taken over, and a reused terrain object keeps its place.
//! The world's classes resolve by name through the world registry, so the
//! plugin and the kinds the world composes are linked through their roots.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;
// The kinds a voxel world composes register through their roots.
use fog_plugin as _;
use foliage_plugin as _;
use lights_plugin as _;
use post_plugin as _;
use sky_plugin as _;
use water_plugin as _;

use engine_backend::scene::{Name, SceneWorldExt, SpawnObject, TransformValue};
use foliage_component::FoliageComponent;
use lights_component::LightComponent;
use pulsar_scene_model::attachments;
use pulsar_scenedb::World;
use sky_component::AtmosphereComponent;
use voxel_component::presets::{
    VoxelWorldPreset, add_asteroid_field, add_planet, add_voxel_world, object_ids,
    objects_changed_by,
};
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent};

fn level_of(world: &World) -> Vec<(String, Vec<String>)> {
    let mut objects: Vec<_> = world
        .children_of(None)
        .into_iter()
        .map(|object| {
            let mut classes: Vec<String> = attachments::instances(world, object)
                .into_iter()
                .filter_map(|instance| {
                    attachments::meta(world, instance).map(|m| m.class_name.clone())
                })
                .collect();
            classes.sort();
            (
                world
                    .get::<Name>(object)
                    .map(|n| n.0.clone())
                    .unwrap_or_default(),
                classes,
            )
        })
        .collect();
    objects.sort();
    objects
}

/// Every preset in an empty level is its example level, camera included.
#[test]
fn a_preset_in_an_empty_level_is_its_example() {
    for preset in VoxelWorldPreset::ALL {
        let mut world = World::new();
        let setup = add_voxel_world(&mut world, preset).unwrap();
        let template = preset.template().unwrap();
        let example = template.scene();
        assert_eq!(
            level_of(&world),
            level_of(&example.read().world),
            "{preset:?}"
        );
        assert_eq!(setup.camera, template.editor_camera(), "{preset:?}");
        assert!(setup.changed.is_empty());
        assert_eq!(setup.added.len(), world.children_of(None).len());
        let terrain = world.entity_for(&setup.object).unwrap();
        assert_eq!(
            attachments::enabled_components_of::<VoxelTerrainComponent>(&world, terrain).len(),
            1
        );
        assert!(sky_component::atmospheres(&world).len() <= 1);
        assert!(foliage_component::winds(&world).len() <= 1);
        assert_eq!(lights_component::directional_lights(&world).len(), 1);
    }
}

/// A level's sky, sun, wind, haze, look and terrain are taken over, not
/// doubled: the level rules hold and a second setup changes the first
/// world rather than adding another.
#[test]
fn a_second_world_takes_over_the_first() {
    let mut world = World::new();
    let first = add_voxel_world(&mut world, VoxelWorldPreset::Earth).unwrap();
    let objects = world.children_of(None).len();
    let moon = add_voxel_world(&mut world, VoxelWorldPreset::Moon).unwrap();
    assert_eq!(moon.object, first.object, "the terrain's object is kept");
    assert!(moon.added.is_empty(), "{moon:?}");
    // The meadow went with Earth.
    assert_eq!(world.children_of(None).len(), objects - 1);
    assert_eq!(world.query::<&FoliageComponent>().count(), 0);
    assert_eq!(sky_component::atmospheres(&world).len(), 1);
    assert_eq!(foliage_component::winds(&world).len(), 0);
    assert_eq!(lights_component::directional_lights(&world).len(), 1);
    assert_eq!(world.query::<&VoxelTerrainComponent>().count(), 1);
    assert_eq!(world.query::<&VoxelTerrainLayersComponent>().count(), 1);
    let terrain = world.query::<&VoxelTerrainComponent>().next().unwrap().1;
    assert_eq!(terrain.planet_radius, 1_737_400.0);
    let mut changed = moon.changed.clone();
    changed.sort();
    let mut before = first.added.clone();
    before.sort();
    assert_eq!(changed, before, "every Earth object is taken over");
    // An object the world does not know stays as it is.
    let mut sky_only = World::new();
    let lamp = sky_only.spawn_object(SpawnObject::new("Lamp")).unwrap();
    let mut point = LightComponent::default();
    point.general.light_type = lights_component::LightType::Point;
    pulsar_world_registry::attach_value(&mut sky_only, lamp, point).unwrap();
    let sky = sky_only.spawn_object(SpawnObject::new("Sky")).unwrap();
    pulsar_world_registry::attach_value(&mut sky_only, sky, AtmosphereComponent::default())
        .unwrap();
    assert_eq!(objects_changed_by(&sky_only), object_ids(&sky_only, &[sky]));
    add_voxel_world(&mut sky_only, VoxelWorldPreset::Earth).unwrap();
    assert!(!sky_only.is_alive(sky), "the bare sky object is removed");
    assert!(sky_only.is_alive(lamp));
    assert_eq!(sky_component::atmospheres(&sky_only).len(), 1);
}

/// A world replacing a terrain on a moved object sits, with its camera,
/// where that object is.
#[test]
fn a_reused_terrain_object_keeps_its_place() {
    let mut world = World::new();
    let owner = world
        .spawn_object(SpawnObject::new("Ground").with_transform(TransformValue {
            position: [100.0, 0.0, 0.0],
            ..TransformValue::default()
        }))
        .unwrap();
    pulsar_world_registry::attach_value(&mut world, owner, VoxelTerrainComponent::plane(512.0))
        .unwrap();
    let setup = add_voxel_world(&mut world, VoxelWorldPreset::Blocks).unwrap();
    assert_eq!(world.entity_for(&setup.object), Some(owner));
    assert_eq!(setup.changed, object_ids(&world, &[owner]));
    let example = VoxelWorldPreset::Blocks
        .template()
        .unwrap()
        .editor_camera()
        .unwrap();
    assert_eq!(
        setup.camera.unwrap().position[0],
        example.position[0] + 100.0
    );
}

/// Planets are added beside the first world: each its own object with its own
/// ground, air and pull, clear of the others' and in the first one's sky; the
/// level's sun, stars, wind, haze and look stay as they are.
#[test]
fn planets_are_added_beside_the_first_world() {
    let mut world = World::new();
    let earth = add_voxel_world(&mut world, VoxelWorldPreset::Earth).unwrap();
    let before = level_of(&world);
    let mut planets = vec![earth.object];
    for preset in [
        VoxelWorldPreset::Moon,
        VoxelWorldPreset::Desert,
        VoxelWorldPreset::Moon,
    ] {
        let setup = add_planet(&mut world, preset).unwrap();
        assert!(
            setup.changed.is_empty() && setup.camera.is_none(),
            "{setup:?}"
        );
        assert_eq!(
            setup.added,
            std::slice::from_ref(&setup.object),
            "nothing but the planet"
        );
        planets.push(setup.object);
    }
    let after = level_of(&world);
    assert!(before.iter().all(|object| after.contains(object)));
    assert_eq!(after.len(), before.len() + 3);
    assert_eq!(sky_component::ground_skies(&world).len(), 0);
    assert_eq!(foliage_component::winds(&world).len(), 1);
    assert_eq!(lights_component::directional_lights(&world).len(), 1);
    let nights = world
        .query::<&AtmosphereComponent>()
        .filter(|(_, sky)| sky.night_sky_enabled)
        .count();
    assert_eq!(nights, 1, "one night sky");

    let wells = planet_wells(&world);
    assert_eq!(wells.len(), planets.len());
    let of = |id: &String| {
        let object = world.entity_for(id).unwrap();
        *wells.iter().find(|well| well.object == object).unwrap()
    };
    let home = of(&planets[0]);
    let camera = home.centre + glam::DVec3::Y * home.radius;
    for (i, id) in planets.iter().enumerate() {
        let well = of(id);
        for other in &planets[..i] {
            let other = of(other);
            let apart = well.centre.distance(other.centre);
            assert!(apart >= well.reach + other.reach, "{id}: {apart} m apart");
        }
        if i > 0 {
            let seen = well.centre - camera;
            let height = (seen.normalize().y).asin();
            let half = (well.radius / seen.length()).asin();
            assert!(height - half > 0.2, "{id} stands over the horizon");
            assert!(half > 0.02, "{id} is wider than the moon: {half}");
        }
    }
}

/// How every planet of the voxel worlds pulls.
fn planet_wells(world: &World) -> Vec<pulsar_gravity::Well> {
    let mut wells = Vec::new();
    voxel_component::gravity::wells(world, &mut wells);
    wells
}

/// A world that is no planet is not one more of them, and the first planet
/// with a meadow brings it to a level that has none.
#[test]
fn a_planet_brings_what_the_level_lacks() {
    let mut world = World::new();
    assert!(add_planet(&mut world, VoxelWorldPreset::Blocks).is_err());
    assert_eq!(world.children_of(None).len(), 0);
    add_voxel_world(&mut world, VoxelWorldPreset::Moon).unwrap();
    let earth = add_planet(&mut world, VoxelWorldPreset::Earth).unwrap();
    assert_eq!(earth.added.len(), 2, "the planet and its meadow");
    assert!(world.query::<&FoliageComponent>().count() > 0);
    let more = add_planet(&mut world, VoxelWorldPreset::Earth).unwrap();
    assert_eq!(more.added.len(), 1);
}

/// A field of rocks beside a world floats in its sky and brings nothing else;
/// on its own it is the example, and the next one has room of its own.
#[test]
fn an_asteroid_field_is_added_beside_a_world_or_alone() {
    let place = |world: &World, id: &str| {
        let object = world.entity_for(id).unwrap();
        let at = world
            .get::<engine_backend::scene::Transform>(object)
            .unwrap();
        glam::DVec3::from_array(at.load().position)
    };
    let mut world = World::new();
    add_voxel_world(&mut world, VoxelWorldPreset::Moon).unwrap();
    let before = level_of(&world);
    let field = add_asteroid_field(&mut world).unwrap();
    assert_eq!(field.added, std::slice::from_ref(&field.object));
    assert!(field.changed.is_empty() && field.camera.is_none());
    let after = level_of(&world);
    assert!(before.iter().all(|object| after.contains(object)));
    assert_eq!(after.len(), before.len() + 1);
    let seen = place(&world, &field.object) - glam::DVec3::Y * 1_737_400.0;
    assert!(
        seen.normalize().y > 0.4 && seen.length() < 10_000.0,
        "{seen}"
    );

    let mut alone = World::new();
    let field = add_asteroid_field(&mut alone).unwrap();
    assert!(field.camera.is_some());
    assert_eq!(lights_component::directional_lights(&alone).len(), 1);
    assert_eq!(place(&alone, &field.object), glam::DVec3::ZERO);
    let second = add_asteroid_field(&mut alone).unwrap();
    assert_eq!(second.added.len(), 1);
    assert!(second.camera.is_none());
    assert!(place(&alone, &second.object).length() > 1_000.0);
}

/// A world with a sea replaced by one without takes its sea along.
#[test]
fn a_replaced_world_takes_its_sea_along() {
    let mut world = World::new();
    let seas = |world: &World| {
        world
            .query::<&attachments::ComponentMeta>()
            .filter(|(_, meta)| meta.class_name == "WaterVolumeComponent")
            .count()
    };
    add_voxel_world(&mut world, VoxelWorldPreset::Islands).unwrap();
    assert_eq!(seas(&world), 1);
    add_voxel_world(&mut world, VoxelWorldPreset::Moon).unwrap();
    assert_eq!(seas(&world), 0);
}
