//! The voxel terrain's scripting surface (blocks, fills, ray casts), called
//! the way scripts call them.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::any::Any;

use glam::DVec3;
use helio_pass_voxel_planet::terrain::material;
use pulsar_scene_model::attachments;
use pulsar_scene_model::components::{Transform, TransformValue};
use pulsar_scenedb::{Entity, World, component_id};
use voxel_component::world::terrain_world;
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent};

/// An object with a flat terrain and its settings component attached;
/// returns the terrain instance.
fn flat_world() -> (World, Entity) {
    let mut world = World::new();
    let object = world.spawn();
    let entity = pulsar_world_registry::attach_value(
        &mut world,
        object,
        VoxelTerrainComponent::plane(512.0),
    )
    .unwrap();
    pulsar_world_registry::attach_value(&mut world, object, VoxelTerrainLayersComponent::flat(2.0))
        .unwrap();
    (world, entity)
}

/// The settings instance next to terrain instance `terrain`.
fn settings_of(world: &World, terrain: Entity) -> Entity {
    let object = attachments::owner_of(world, terrain).unwrap();
    attachments::enabled_components_of::<VoxelTerrainLayersComponent>(world, object)[0].0
}

/// Step the scene until its terrains' worlds are built (they build off the
/// thread that asked, as the scene's steps do).
fn settle(world: &mut World) {
    assert!(voxel_component::runtime::wait_for_voxel_worlds(
        world,
        std::time::Duration::from_secs(120)
    ));
}

/// Call method `name` as a script does, on the world as its edits left it.
fn call(
    world: &mut World,
    entity: Entity,
    name: &str,
    args: Vec<Box<dyn Any>>,
) -> Result<Option<Box<dyn Any>>, String> {
    settle(world);
    let mut args = args;
    world
        .call_component_method(
            entity,
            component_id::<VoxelTerrainComponent>(),
            name,
            &mut args,
        )
        .map_err(|e| format!("{e:?}"))
}

fn get(world: &mut World, entity: Entity, p: [f64; 3]) -> u32 {
    let out = call(
        world,
        entity,
        "get_block",
        vec![Box::new(p[0]), Box::new(p[1]), Box::new(p[2])],
    )
    .unwrap();
    *out.unwrap().downcast::<u32>().unwrap()
}

fn set(world: &mut World, entity: Entity, p: [f64; 3], material: u32) -> Result<(), String> {
    call(
        world,
        entity,
        "set_block",
        vec![
            Box::new(p[0]),
            Box::new(p[1]),
            Box::new(p[2]),
            Box::new(material),
        ],
    )
    .map(drop)
}

fn down(world: &mut World, entity: Entity, x: f64) -> f64 {
    let args: Vec<Box<dyn Any>> = vec![
        Box::new(x),
        Box::new(10.0f64),
        Box::new(0.0f64),
        Box::new(0.0f64),
        Box::new(-1.0f64),
        Box::new(0.0f64),
        Box::new(100.0f64),
    ];
    *call(world, entity, "raycast_distance", args)
        .unwrap()
        .unwrap()
        .downcast::<f64>()
        .unwrap()
}

#[test]
fn blocks_read_the_generated_ground_and_its_settings_component() {
    let (mut world, entity) = flat_world();
    assert_eq!(
        get(&mut world, entity, [3.0, 1.95, 4.0]),
        material::GRASS,
        "the settings component raised the ground to 2 m"
    );
    assert_eq!(get(&mut world, entity, [3.0, 1.85, 4.0]), material::DIRT);
    assert_eq!(get(&mut world, entity, [3.0, 2.05, 4.0]), material::AIR);
}

#[test]
fn set_block_changes_exactly_one_block_and_is_journaled() {
    let (mut world, entity) = flat_world();
    // Cells are k * 0.1 m on the plane; any point inside a cell addresses it.
    set(&mut world, entity, [3.02, 2.07, 4.01], material::BRICK).unwrap();
    set(&mut world, entity, [5.05, 1.95, 5.05], 0).unwrap();
    assert_eq!(get(&mut world, entity, [3.05, 2.05, 4.05]), material::BRICK);
    assert_eq!(
        get(&mut world, entity, [3.15, 2.05, 4.05]),
        material::AIR,
        "the neighbour stays air"
    );
    assert_eq!(get(&mut world, entity, [3.05, 2.15, 4.05]), material::AIR);
    assert_eq!(get(&mut world, entity, [5.05, 1.95, 5.05]), material::AIR);
    assert_eq!(get(&mut world, entity, [5.05, 1.85, 5.05]), material::DIRT);
    let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
    assert_eq!((terrain.edits.len(), terrain.source_revision), (2, 2));
    assert!(
        set(&mut world, entity, [0.0, 0.0, 0.0], 128).is_err(),
        "a number no material can have is rejected"
    );
    assert_eq!(
        world
            .get::<VoxelTerrainComponent>(entity)
            .unwrap()
            .edits
            .len(),
        2
    );
}

#[test]
fn fills_and_raycasts_through_the_script_surface() {
    let (mut world, entity) = flat_world();
    assert!(
        (down(&mut world, entity, 20.0) - 8.0).abs() < 1e-6,
        "flat ground at 2 m"
    );
    call(
        &mut world,
        entity,
        "fill_sphere",
        vec![
            Box::new(0.0f64),
            Box::new(2.0f64),
            Box::new(0.0f64),
            Box::new(1.0f64),
            Box::new(0u32),
        ],
    )
    .unwrap();
    assert!(
        down(&mut world, entity, 0.05) > 8.5,
        "the crater is deeper than the ground"
    );
    call(
        &mut world,
        entity,
        "fill_cube",
        vec![
            Box::new(20.0f64),
            Box::new(3.0f64),
            Box::new(0.0f64),
            Box::new(0.5f64),
            Box::new(material::COBBLE),
        ],
    )
    .unwrap();
    assert!(
        (down(&mut world, entity, 20.05) - 6.5).abs() < 0.11,
        "a cube 1 m high on top"
    );
    let size = *call(&mut world, entity, "voxel_size", vec![])
        .unwrap()
        .unwrap()
        .downcast::<f64>()
        .unwrap();
    assert_eq!(size, 0.1);
}

#[test]
fn legacy_sample_edits_on_generated_terrain_become_journaled_blocks() {
    let (mut world, entity) = flat_world();
    // Sample (30, 20, 40) is the block around (3.05, 2.05, 4.05).
    call(
        &mut world,
        entity,
        "paint_sample",
        vec![
            Box::new(30i64),
            Box::new(20i64),
            Box::new(40i64),
            Box::new(material::BRICK as u8),
        ],
    )
    .unwrap();
    assert_eq!(get(&mut world, entity, [3.05, 2.05, 4.05]), material::BRICK);
    call(
        &mut world,
        entity,
        "erase_sample",
        vec![Box::new(30i64), Box::new(19i64), Box::new(40i64)],
    )
    .unwrap();
    assert_eq!(get(&mut world, entity, [3.05, 1.95, 4.05]), material::AIR);
    // Sample edits are brushes in the world's journal.
    let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
    assert_eq!(terrain.edits.len(), 2);
}

#[test]
fn the_cached_world_follows_the_journal_and_the_settings() {
    let (mut world, entity) = flat_world();
    settle(&mut world);
    let first = terrain_world(&world, entity).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &first,
        &terrain_world(&world, entity).unwrap()
    ));
    set(&mut world, entity, [1.0, 2.05, 1.0], material::SAND).unwrap();
    settle(&mut world);
    let edited = terrain_world(&world, entity).unwrap();
    assert!(!std::sync::Arc::ptr_eq(&first, &edited));
    let settings = settings_of(&world, entity);
    world
        .get_mut::<VoxelTerrainLayersComponent>(settings)
        .unwrap()
        .stack
        .layers[0]
        .height_m = 5.0;
    settle(&mut world);
    let raised = terrain_world(&world, entity).unwrap();
    let (cell, _) = raised.grid().locate(DVec3::new(9.0, 4.95, 9.0));
    assert_eq!(raised.material(cell), material::GRASS);
}

#[test]
fn moved_and_rotated_terrains_answer_blocks_rays_and_ground_in_world_space() {
    use glam::DQuat;
    use helio_pass_voxel_planet::engine::PlanetFrame;

    let (mut world, entity) = flat_world();
    let owner = attachments::owner_of(&world, entity).unwrap();
    world.insert(
        owner,
        Transform::new(TransformValue {
            position: [100.0, 25.0, -40.0],
            rotation: [0.0, 0.0, 90.0],
            scale: [1.0, 1.0, 1.0],
        }),
    );
    // Rotating local +Y by +90 deg around Z places local (x, y, z) at (100 - y, 25 + x, -40 + z).
    // Local cell (3.05, 1.95, 4.05) is GRASS at world (98.05, 28.05, -35.95).
    assert_eq!(
        get(&mut world, entity, [98.05, 28.05, -35.95]),
        material::GRASS
    );
    // Just above local y = 2.0 (world x = 97.95) is AIR until filled.
    set(&mut world, entity, [97.95, 28.05, -35.95], material::BRICK).unwrap();
    assert_eq!(
        get(&mut world, entity, [97.95, 28.05, -35.95]),
        material::BRICK
    );

    // Raycast along +X toward the tilted plane hits the newly placed brick at local y in [2.0, 2.1].
    let ray_args: Vec<Box<dyn Any>> = vec![
        Box::new(90.0f64),
        Box::new(28.05f64),
        Box::new(-35.95f64),
        Box::new(1.0f64),
        Box::new(0.0f64),
        Box::new(0.0f64),
        Box::new(50.0f64),
    ];
    let hit_dist = *call(&mut world, entity, "raycast_distance", ray_args)
        .unwrap()
        .unwrap()
        .downcast::<f64>()
        .unwrap();
    assert!(
        (hit_dist - 7.9).abs() < 0.05,
        "expected hit near 7.9 m, got {hit_dist}"
    );

    // Ground altitude & world-space up at local y = 5.0 (world x = 95.0).
    let alt = *call(
        &mut world,
        entity,
        "ground_altitude",
        vec![Box::new(95.0f64), Box::new(28.05f64), Box::new(-35.95f64)],
    )
    .unwrap()
    .unwrap()
    .downcast::<f64>()
    .unwrap();
    assert!(
        (alt - 3.0).abs() < 0.2,
        "expected altitude ~3.0 m, got {alt}"
    );

    let up_x = *call(
        &mut world,
        entity,
        "ground_up_x",
        vec![Box::new(95.0f64), Box::new(28.05f64), Box::new(-35.95f64)],
    )
    .unwrap()
    .unwrap()
    .downcast::<f64>()
    .unwrap();
    let up_y = *call(
        &mut world,
        entity,
        "ground_up_y",
        vec![Box::new(95.0f64), Box::new(28.05f64), Box::new(-35.95f64)],
    )
    .unwrap()
    .unwrap()
    .downcast::<f64>()
    .unwrap();
    let up_z = *call(
        &mut world,
        entity,
        "ground_up_z",
        vec![Box::new(95.0f64), Box::new(28.05f64), Box::new(-35.95f64)],
    )
    .unwrap()
    .unwrap()
    .downcast::<f64>()
    .unwrap();
    assert!(
        (DVec3::new(up_x, up_y, up_z) - DVec3::NEG_X).length() < 1e-5,
        "expected world-space up -X, got ({up_x}, {up_y}, {up_z})"
    );

    // Payload publishes the rigid VolumeTransform to Helio.
    let mut problems = Vec::new();
    let payload = voxel_component::runtime::publish_payload(&world, &mut problems)
        .expect("published planet frame");
    let frame = payload.downcast_ref::<PlanetFrame>().expect("PlanetFrame");
    assert_eq!(frame.volumes.len(), 1);
    let vt = frame.volumes[0].volume.transform;
    assert_eq!(vt.position, DVec3::new(100.0, 25.0, -40.0));
    assert!(
        vt.rotation
            .angle_between(DQuat::from_rotation_z(90f64.to_radians()))
            < 1e-5
    );

    // Non-uniform scales are still rejected.
    world.insert(
        owner,
        Transform::new(TransformValue {
            position: [100.0, 25.0, -40.0],
            rotation: [0.0, 0.0, 90.0],
            scale: [1.0, 2.0, 1.0],
        }),
    );
    assert!(
        call(
            &mut world,
            entity,
            "get_block",
            vec![Box::new(0.0f64), Box::new(0.0f64), Box::new(0.0f64)]
        )
        .is_err()
    );
}

fn call_layers(
    world: &mut World,
    entity: Entity,
    name: &str,
    args: Vec<Box<dyn Any>>,
) -> Result<Option<Box<dyn Any>>, String> {
    let mut args = args;
    world
        .call_component_method(
            entity,
            component_id::<VoxelTerrainLayersComponent>(),
            name,
            &mut args,
        )
        .map_err(|e| format!("{e:?}"))
}

/// Blueprints shape the layer stack; the world rebuilds from it.
#[test]
fn scripts_shape_the_layer_stack() {
    let (mut world, entity) = flat_world();
    // Scripts address the stack on its own instance, next to the terrain.
    let layers = settings_of(&world, entity);
    call_layers(
        &mut world,
        layers,
        "set_layer_height",
        vec![Box::new(0u32), Box::new(4.0f64)],
    )
    .unwrap();
    assert_eq!(
        get(&mut world, entity, [3.0, 3.95, 4.0]),
        material::GRASS,
        "the plateau rose to 4 m"
    );
    let index = call_layers(
        &mut world,
        layers,
        "add_layer",
        vec![Box::new(String::from("Craters"))],
    )
    .unwrap()
    .unwrap();
    assert_eq!(*index.downcast::<u32>().unwrap(), 1);
    let count = call_layers(&mut world, layers, "layer_count", vec![])
        .unwrap()
        .unwrap();
    assert_eq!(*count.downcast::<u32>().unwrap(), 2);
    call_layers(
        &mut world,
        layers,
        "set_layer_enabled",
        vec![Box::new(1u32), Box::new(false)],
    )
    .unwrap();
    assert!(
        !world
            .get::<VoxelTerrainLayersComponent>(layers)
            .unwrap()
            .stack
            .layers[1]
            .enabled
    );
    call_layers(&mut world, layers, "remove_layer", vec![Box::new(1u32)]).unwrap();
    assert!(call_layers(&mut world, layers, "remove_layer", vec![Box::new(5u32)]).is_err());
    assert!(
        call_layers(
            &mut world,
            layers,
            "add_layer",
            vec![Box::new(String::from("Volcano"))]
        )
        .is_err()
    );
    call_layers(
        &mut world,
        layers,
        "use_preset",
        vec![Box::new(String::from("moon"))],
    )
    .unwrap();
    assert_eq!(
        world
            .get::<VoxelTerrainLayersComponent>(layers)
            .unwrap()
            .stack
            .layers
            .len(),
        3
    );
    assert!(
        call_layers(
            &mut world,
            layers,
            "use_preset",
            vec![Box::new(String::from("mars"))]
        )
        .is_err()
    );
}

/// Every setting of the world is a script method, read and written: a game
/// builds random worlds with them.
#[test]
fn scripts_read_and_set_every_world_setting() {
    use voxel_component::{VoxelAir, VoxelWorldShape};
    let (mut world, entity) = flat_world();
    let text = |world: &mut World, name: &str| {
        *call(world, entity, name, vec![])
            .unwrap()
            .unwrap()
            .downcast::<String>()
            .unwrap()
    };
    let number = |world: &mut World, name: &str| {
        *call(world, entity, name, vec![])
            .unwrap()
            .unwrap()
            .downcast::<f64>()
            .unwrap()
    };
    assert_eq!(text(&mut world, "world_shape"), "plane");
    call(
        &mut world,
        entity,
        "set_world_shape",
        vec![Box::new(String::from("sphere"))],
    )
    .unwrap();
    call(
        &mut world,
        entity,
        "set_planet_radius",
        vec![Box::new(1_737_400.0f64)],
    )
    .unwrap();
    call(
        &mut world,
        entity,
        "set_plane_size",
        vec![Box::new(2048.0f64)],
    )
    .unwrap();
    call(&mut world, entity, "set_voxel_size", vec![Box::new(0.5f64)]).unwrap();
    call(&mut world, entity, "set_seed", vec![Box::new(-3i64)]).unwrap();
    call(
        &mut world,
        entity,
        "set_air",
        vec![Box::new(String::from("none"))],
    )
    .unwrap();
    call(
        &mut world,
        entity,
        "set_air_density",
        vec![Box::new(0.5f64)],
    )
    .unwrap();
    call(
        &mut world,
        entity,
        "set_air_tint",
        vec![Box::new(1.0f64), Box::new(0.8f64), Box::new(0.6f64)],
    )
    .unwrap();
    call(&mut world, entity, "set_air_haze", vec![Box::new(3.0f64)]).unwrap();
    call(&mut world, entity, "set_gravity", vec![Box::new(1.5f64)]).unwrap();
    let reach = vec![Box::new(3.0f64) as Box<dyn std::any::Any>];
    call(&mut world, entity, "set_gravity_reach", reach).unwrap();
    call(&mut world, entity, "set_editable", vec![Box::new(false)]).unwrap();
    assert_eq!(text(&mut world, "world_shape"), "sphere");
    assert_eq!(number(&mut world, "planet_radius"), 1_737_400.0);
    assert_eq!(number(&mut world, "plane_size"), 2048.0);
    assert_eq!(text(&mut world, "air"), "none");
    assert_eq!(number(&mut world, "air_density"), 0.5);
    assert_eq!(number(&mut world, "air_tint_blue"), f64::from(0.6f32));
    assert_eq!(number(&mut world, "air_haze"), 3.0);
    assert_eq!(number(&mut world, "gravity"), 1.5);
    assert_eq!(number(&mut world, "gravity_reach"), 3.0);
    let seed = call(&mut world, entity, "seed", vec![]).unwrap().unwrap();
    assert_eq!(*seed.downcast::<i64>().unwrap(), -3);
    let editable = call(&mut world, entity, "is_editable", vec![])
        .unwrap()
        .unwrap();
    assert!(!*editable.downcast::<bool>().unwrap());
    let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
    assert_eq!(
        (terrain.shape, terrain.voxel_size, terrain.air),
        (VoxelWorldShape::Sphere, 0.5, VoxelAir::None)
    );
    // Nonsense is refused, and changes nothing.
    assert!(
        call(
            &mut world,
            entity,
            "set_world_shape",
            vec![Box::new(String::from("torus"))]
        )
        .is_err()
    );
    assert!(
        call(
            &mut world,
            entity,
            "set_air",
            vec![Box::new(String::from("vacuum"))]
        )
        .is_err()
    );
    assert!(
        call(
            &mut world,
            entity,
            "set_planet_radius",
            vec![Box::new(-1.0f64)]
        )
        .is_err()
    );
    assert!(
        call(
            &mut world,
            entity,
            "set_air_density",
            vec![Box::new(f64::NAN)]
        )
        .is_err()
    );
    assert_eq!(text(&mut world, "air"), "none");
}

/// A ray asked for off the game thread (`cast_ray`, `ray_distance`) answers
/// what the one walked at once does, a moment later and once; and the ray
/// walked at once is the world's own, over resident bricks or not, before
/// and after an edit.
#[test]
fn rays_asked_off_the_thread_answer_as_rays_walked_at_once() {
    let (mut world, entity) = flat_world();
    let ray = |x: f64| -> Vec<Box<dyn Any>> {
        vec![
            Box::new(x),
            Box::new(30.0f64),
            Box::new(0.5f64),
            Box::new(0.0f64),
            Box::new(-1.0f64),
            Box::new(0.0f64),
            Box::new(100.0f64),
        ]
    };
    let at_once = |world: &mut World, x: f64| -> f64 {
        *call(world, entity, "raycast_distance", ray(x))
            .unwrap()
            .unwrap()
            .downcast::<f64>()
            .unwrap()
    };
    let asked = |world: &mut World, x: f64| -> f64 {
        let ticket = *call(world, entity, "cast_ray", ray(x))
            .unwrap()
            .unwrap()
            .downcast::<i64>()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let out = call(world, entity, "ray_distance", vec![Box::new(ticket)]).unwrap();
            let distance = *out.unwrap().downcast::<f64>().unwrap();
            if distance != -2.0 {
                // Taken once.
                let again = call(world, entity, "ray_distance", vec![Box::new(ticket)]).unwrap();
                assert_eq!(*again.unwrap().downcast::<f64>().unwrap(), -2.0);
                return distance;
            }
            assert!(std::time::Instant::now() < deadline, "no answer");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    for x in [0.5, 3.5, 40.5] {
        let now = at_once(&mut world, x);
        assert!(now > 0.0, "{now}");
        assert_eq!(asked(&mut world, x), now);
        let planet = terrain_world(&world, entity).unwrap();
        let direct = planet
            .raycast(DVec3::new(x, 30.0, 0.5), -DVec3::Y, 100.0)
            .unwrap()
            .distance;
        assert_eq!(now, direct);
    }
    // A hole dug under one ray: both see it once the world with it is built.
    let before = at_once(&mut world, 3.5);
    set(&mut world, entity, [3.5, 30.0 - before - 0.05, 0.5], 0).unwrap();
    let after = at_once(&mut world, 3.5);
    assert!(after > before, "{before} -> {after}");
    assert_eq!(asked(&mut world, 3.5), after);
}

fn set_shape(
    world: &mut World,
    entity: Entity,
    p: [f64; 3],
    form: &str,
    toward: DVec3,
    upside_down: bool,
) -> Result<(), String> {
    let args: Vec<Box<dyn Any>> = vec![
        Box::new(p[0]),
        Box::new(p[1]),
        Box::new(p[2]),
        Box::new(material::BRICK),
        Box::new(form.to_owned()),
        Box::new(toward.x),
        Box::new(toward.y),
        Box::new(toward.z),
        Box::new(upside_down),
    ];
    call(world, entity, "set_block_shape", args).map(drop)
}

/// Slabs and stairs placed by a script: rays stop at what they fill, their
/// high side is where they were told to face, each form takes one number, and
/// the world follows without being built again.
#[test]
fn scripts_place_slabs_and_stairs() {
    let (mut world, entity) = flat_world();
    settle(&mut world);
    let ground = 10.0 - down(&mut world, entity, 0.5);
    let voxel = terrain_world(&world, entity).unwrap().grid().voxel_size();
    let y = ground + voxel * 0.5;
    let before = terrain_world(&world, entity).unwrap();
    set_shape(
        &mut world,
        entity,
        [0.0, y, 0.0],
        "slab",
        DVec3::ZERO,
        false,
    )
    .unwrap();
    settle(&mut world);
    let after = terrain_world(&world, entity).unwrap();
    assert!(std::ptr::eq(before.field(), after.field()), "built again");
    let height = |world: &mut World, x: f64| (10.0 - down(world, entity, x) - ground) / voxel;
    assert!((height(&mut world, 0.0) - 0.5).abs() < 1e-3);

    // Hung, its top is the cell's.
    set_shape(&mut world, entity, [0.0, y, 0.0], "slab", DVec3::ZERO, true).unwrap();
    assert!((height(&mut world, 0.0) - 1.0).abs() < 1e-3);

    // Stairs up towards +x, then towards -x.
    let cell = |world: &World| {
        let planet = terrain_world(world, entity).unwrap();
        let (cell, _) = planet.grid().locate(DVec3::new(0.0, y, 0.0));
        planet.grid().cell_center(cell).x
    };
    let middle = cell(&world);
    for (toward, low) in [(DVec3::X, -0.25), (DVec3::NEG_X, 0.25)] {
        let toward = toward + DVec3::new(0.0, 0.4, 0.3);
        set_shape(&mut world, entity, [0.0, y, 0.0], "stairs", toward, false).unwrap();
        let at = |side: f64| middle + side * voxel;
        assert!((height(&mut world, at(low)) - 0.5).abs() < 1e-3);
        assert!((height(&mut world, at(-low)) - 1.0).abs() < 1e-3);
    }

    // What they are: a form, and the material they are made of.
    let id = get(&mut world, entity, [0.0, y, 0.0]);
    let args: Vec<Box<dyn Any>> = vec![Box::new(id)];
    let of = call(&mut world, entity, "block_material", args).unwrap();
    assert_eq!(*of.unwrap().downcast::<u32>().unwrap(), material::BRICK);
    for (up, form) in [(0.0, "stairs"), (1.0, ""), (-1.0, "cube")] {
        let args: Vec<Box<dyn Any>> =
            vec![Box::new(0.0f64), Box::new(y + up * voxel), Box::new(0.0f64)];
        let is = call(&mut world, entity, "block_form", args).unwrap();
        assert_eq!(*is.unwrap().downcast::<String>().unwrap(), form);
    }
    set_shape(&mut world, entity, [4.0, y, 0.0], "slab", DVec3::X, false).unwrap();
    // The edits say what they are: the level lists nothing for them.
    let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
    assert!(terrain.block_shapes.is_empty());
    assert_eq!(terrain.edits.block_names().len(), 4);
    assert!(set_shape(&mut world, entity, [0.0; 3], "ramp", DVec3::X, false).is_err());
}
