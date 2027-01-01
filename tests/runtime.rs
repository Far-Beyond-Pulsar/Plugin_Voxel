//! Each voxel terrain's world, owned by its runtime
//! (`voxel_component::runtime`): built off the thread that asked, kept when
//! a change does not build, configured by its layers, answering the ground
//! methods and stamping sculpt samples. The terrains attach by class name
//! through the world registry, so the plugin is linked through its root.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::sync::Arc;
use std::time::Duration;

use glam::DVec3;
use helio_pass_voxel_planet::Planet;
use helio_pass_voxel_planet::engine::PickHit;
use helio_pass_voxel_planet::engine::PickResult;
use helio_pass_voxel_planet::terrain::material;
use helio_pass_voxel_planet::{PlanetRecipe, TerrainSource};
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};
use pulsar_scenedb::{Entity, World};
use voxel_component::runtime::{VoxelTerrainRuntime, VoxelWorlds, wait_for_voxel_worlds};
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent};

/// The world `PlanetRecipe::default()` describes, as a terrain.
fn planet_terrain() -> VoxelTerrainComponent {
    let mut terrain = VoxelTerrainComponent::planet(6_371_000.0);
    terrain.generator_parameters = String::new();
    terrain.voxel_size = 0.1;
    terrain.seed = TerrainSource::default().seed;
    terrain
}

fn scene_with(terrain: VoxelTerrainComponent) -> (World, Entity) {
    let mut world = World::new();
    let owner = world.spawn();
    let entity = pulsar_world_registry::attach_value(&mut world, owner, terrain).unwrap();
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

/// A ground method by name, as cameras and scripts call it.
fn ground(world: &mut World, entity: Entity, method: &str, p: DVec3) -> Option<f64> {
    let mut args: Vec<Box<dyn std::any::Any>> = vec![Box::new(p.x), Box::new(p.y), Box::new(p.z)];
    let answer = world
        .call_component_method(
            entity,
            pulsar_scenedb::component_id::<VoxelTerrainComponent>(),
            method,
            &mut args,
        )
        .ok()??;
    answer.downcast::<f64>().ok().map(|v| *v)
}

fn dig(center: DVec3, radius: f64) -> VoxelBrushEdit {
    VoxelBrushEdit {
        center: center.to_array(),
        radius,
        shape: VoxelBrushShape::Sphere,
        op: VoxelBrushOp::Remove,
        material: 0,
        height: Default::default(),
    }
}

/// One world per terrain, built off the thread that asked: an edit is in
/// the journal at once and in the world once its build lands (the old
/// world shown meanwhile), with the blocks it broke as events.
#[test]
fn edits_extend_the_terrains_one_world_off_thread() {
    let (mut world, entity) = scene_with(planet_terrain());
    assert!(voxel_component::world::terrain_world(&world, entity).is_err());
    settle(&mut world);
    let first = shown(&world, entity);
    let eye = first.surface_point(DVec3::new(0.2, 1.0, 0.3), 3.0);
    let target = first.raycast(eye, -eye.normalize(), 100.0).unwrap().cell;
    let at = first.grid().cell_center(target);
    voxel_component::world::append_edits(&mut world, entity, vec![dig(at, 0.5)]).unwrap();
    assert!(Arc::ptr_eq(&first, &shown(&world, entity)), "not built yet");
    settle(&mut world);
    let dug = shown(&world, entity);
    assert_eq!(dug.material(target), 0);
    assert_ne!(first.material(target), 0, "old worlds stay as they were");
    let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
    assert!(!terrain.pending_block_broken().is_empty());
    assert_eq!(terrain.edits.len(), 1);
}

/// A terrain whose block events are off digs the same, counts nothing and
/// tells nothing; on again, the next dig is told.
#[test]
fn a_terrain_without_block_events_digs_and_tells_none() {
    let mut terrain = planet_terrain();
    terrain.block_events = false;
    let (mut world, entity) = scene_with(terrain);
    settle(&mut world);
    for (block_events, side) in [(false, 0.3), (true, 0.4)] {
        let mut terrain = world.get_mut::<VoxelTerrainComponent>(entity).unwrap();
        terrain.block_events = block_events;
        drop(terrain);
        let before = shown(&world, entity);
        let eye = before.surface_point(DVec3::new(0.2, 1.0, side), 3.0);
        let target = before.raycast(eye, -eye.normalize(), 100.0).unwrap().cell;
        let at = before.grid().cell_center(target);
        voxel_component::world::append_edits(&mut world, entity, vec![dig(at, 0.5)]).unwrap();
        settle(&mut world);
        assert_ne!(before.material(target), 0);
        assert_eq!(shown(&world, entity).material(target), 0);
        let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
        assert_eq!(!terrain.pending_block_broken().is_empty(), block_events);
    }
}

/// A change that does not build keeps the last good world shown, says
/// why, and is not built again until it changes.
#[test]
fn a_world_that_does_not_build_keeps_the_last_good_one() {
    use helio_pass_voxel_planet::feature_recipe::FeatureRecipe;
    let mut terrain = planet_terrain();
    terrain.features = voxel_component::feature_spawns(&FeatureRecipe::earth());
    let (mut world, entity) = scene_with(terrain);
    settle(&mut world);
    let good = shown(&world, entity);
    assert_eq!(
        good.recipe().features,
        FeatureRecipe::earth().grow(0.1, TerrainSource::default().seed)
    );
    world
        .get_mut::<VoxelTerrainComponent>(entity)
        .unwrap()
        .features
        .reverse();
    settle(&mut world);
    let runtime = VoxelTerrainRuntime::of(&world, entity).unwrap();
    let error = runtime.error().expect("rejected");
    assert!(error.contains("widest spacing"), "{error}");
    assert!(Arc::ptr_eq(&good, &shown(&world, entity)));
    VoxelWorlds::default().step(&mut world);
    assert!(!runtime.building(), "not built again");
}

#[test]
fn a_layers_component_configures_the_generator() {
    let mut terrain = planet_terrain();
    terrain.seed = 99;
    let (mut world, entity) = scene_with(terrain);
    let owner = pulsar_scene_model::attachments::owner_of(&world, entity).unwrap();
    let mut layers = VoxelTerrainLayersComponent::default();
    layers.stack.climate.snow_c = -7.5;
    layers.stack.layers[2].scale_km = 55.0;
    pulsar_world_registry::attach_value(&mut world, owner, layers).unwrap();
    settle(&mut world);
    let recipe = shown(&world, entity).recipe().clone();
    assert_eq!(
        recipe.terrain.generator,
        helio_pass_voxel_planet::layers::ID
    );
    assert_eq!(recipe.terrain.seed, 99);
    let settings: helio_pass_voxel_planet::layers::TerrainLayers =
        serde_json::from_str(&recipe.terrain.settings).unwrap();
    assert_eq!(settings.climate.snow_c, -7.5);
    assert_eq!(settings.layers[2].scale_km, 55.0);
}

#[test]
fn plane_worlds_follow_the_component_and_its_settings() {
    let (mut world, entity) = scene_with(VoxelTerrainComponent::plane(1_024.0));
    let owner = pulsar_scene_model::attachments::owner_of(&world, entity).unwrap();
    let mut flat = VoxelTerrainLayersComponent::flat(12.0);
    flat.stack.surface = voxel_component::VoxelMaterialRef(material::SAND);
    pulsar_world_registry::attach_value(&mut world, owner, flat).unwrap();
    settle(&mut world);
    let planet = shown(&world, entity);
    assert!(planet.grid().is_plane());
    let hit = planet
        .raycast(DVec3::new(3.0, 40.0, -5.0), -DVec3::Y, 100.0)
        .unwrap();
    assert!((hit.distance - 28.0).abs() < 0.11, "{}", hit.distance);
    assert_eq!(planet.material(hit.cell), material::SAND);
    let eye = DVec3::new(10.0, 400.0, -20.0);
    let up = ["ground_up_x", "ground_up_y", "ground_up_z"]
        .map(|m| ground(&mut world, entity, m, eye).unwrap());
    assert_eq!(up, [0.0, 1.0, 0.0]);
}

/// The ground methods cameras call: altitude over the ground below,
/// clip planes that follow the clear air, and a lift out of solid
/// ground that leaves dug caves alone.
/// A planet that has gravity pulls toward its centre, as large as its object
/// makes it, through the engine's own question.
#[test]
fn a_planet_pulls_toward_its_centre_and_a_plane_does_not() {
    use pulsar_scene_model::{Transform, TransformValue};
    let mut terrain = planet_terrain();
    let (mut world, entity) = scene_with(terrain.clone());
    let owner = pulsar_scene_model::attachments::owner_of(&world, entity).unwrap();
    world.insert(
        owner,
        Transform::new(TransformValue {
            position: [1.0e7, -2.0e7, 0.0],
            scale: [2.0; 3],
            ..TransformValue::default()
        }),
    );
    let mut wells = |terrain: &VoxelTerrainComponent| {
        *world.get_mut::<VoxelTerrainComponent>(entity).unwrap() = terrain.clone();
        pulsar_gravity::wells(&world)
    };
    assert!(wells(&terrain).is_empty(), "levels made before have none");
    terrain.gravity = 9.81;
    let [earth] = wells(&terrain)[..] else {
        panic!("one planet pulls");
    };
    assert_eq!(earth.object, owner);
    assert_eq!(earth.centre, DVec3::new(1.0e7, -2.0e7, 0.0));
    let radius = 2.0 * 6_371_000.0;
    assert_eq!((earth.radius, earth.reach), (radius, 2.0 * radius));
    assert!((earth.pull - 9.81).abs() < 1.0e-6);
    terrain.gravity_reach = 0.0;
    assert!(
        wells(&terrain)[0].reach > 1.25 * radius,
        "all of it at its ground"
    );
    terrain.shape = voxel_component::VoxelWorldShape::Plane;
    assert!(wells(&terrain).is_empty());
}

#[test]
fn ground_methods_answer_from_the_world_shown() {
    let (mut world, entity) = scene_with(planet_terrain());
    settle(&mut world);
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let near = planet.surface_point(DVec3::Y, 2.0);
    let altitude = ground(&mut world, entity, "ground_altitude", near).unwrap();
    let orbit = ground(&mut world, entity, "ground_altitude", near * 1.05).unwrap();
    assert!(
        (altitude - 2.0).abs() < 0.2 && orbit > 250_000.0,
        "{altitude} {orbit}"
    );
    let high = planet.surface_point(DVec3::Y, 3000.0);
    let altitude = ground(&mut world, entity, "ground_altitude", high).unwrap();
    assert!((altitude - 3000.0).abs() < 1.0, "{altitude}");
    let far = near.normalize() * (planet.grid().radius() + 300_000.0);
    assert!(ground(&mut world, entity, "clip_near", far).unwrap() > 1_000.0);
    assert!(ground(&mut world, entity, "clip_far", far).unwrap() > far.length());

    let surface = planet.surface_point(DVec3::Y, 0.0);
    let buried = surface - DVec3::Y * 3.0;
    let lift = ground(&mut world, entity, "ground_lift", buried).unwrap();
    assert!((lift - 3.5).abs() < 0.2, "{lift}");
    assert_eq!(
        ground(&mut world, entity, "ground_lift", surface + DVec3::Y * 2.0),
        Some(0.0)
    );
    voxel_component::world::append_edits(&mut world, entity, vec![dig(buried, 1.5)]).unwrap();
    settle(&mut world);
    assert_eq!(ground(&mut world, entity, "ground_lift", buried), Some(0.0));
}

/// Sculpt samples stamp where the renderer drew the surface under them
/// (a pick answered into the runtime's inbox), or with no answer in time
/// on the exact terrain; the stamps go through the journal.
#[test]
fn sculpt_samples_stamp_where_the_ray_hits() {
    use voxel_component::sculpt::{VoxelBrushRequest, VoxelBrushTool, sculpt};
    let (mut world, entity) = scene_with(planet_terrain());
    settle(&mut world);
    let runtime = VoxelTerrainRuntime::of(&world, entity).unwrap();
    runtime.set_wait_for_bricks(true);
    let planet = shown(&world, entity);
    let eye = planet.surface_point(DVec3::new(0.2, 1.0, 0.3), 3.0);
    let down = -eye.normalize();
    let exact = planet.raycast(eye, down, 100.0).unwrap();
    let brush = VoxelBrushRequest {
        op: VoxelBrushOp::Remove,
        shape: VoxelBrushShape::Sphere,
        radius: 0.05,
        material: 0,
        form: None,
        single_block: false,
        align: Default::default(),
        tool: VoxelBrushTool::Stamp,
        strength: 1.0,
        falloff: 0.0,
    };
    // Drawn far from the eye: the renderer's hit is the exact cell.
    let remote = eye - down * 300_000.0;
    sculpt(&mut world, entity, remote, down, brush, true).unwrap();
    // The renderer's side: the pick the runtime asks, answered into its inbox.
    let requests = runtime.volume_requests();
    let pick = requests.picks[0];
    let inbox = requests.answers.expect("the runtime's inbox");
    inbox.push(PickResult {
        id: pick.id,
        hit: Some(PickHit {
            volume: entity.bits(),
            distance: 300_000.0 + exact.distance,
            cell: exact.cell,
            level: 0,
            entered: Some(4),
            material: 0,
        }),
    });
    VoxelWorlds::default().step(&mut world);
    let edits = world
        .get::<VoxelTerrainComponent>(entity)
        .unwrap()
        .edits
        .clone();
    assert_eq!(edits.len(), 1);
    settle(&mut world);
    assert_eq!(shown(&world, entity).material(exact.cell), 0);
    // No answer in time: the exact terrain within reach; the next sample
    // near it stamps at once, into the hole the first made.
    sculpt(&mut world, entity, eye, down, brush, true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    VoxelWorlds::default().step(&mut world);
    let first = world
        .get::<VoxelTerrainComponent>(entity)
        .unwrap()
        .edits
        .len();
    assert_eq!(first, 2);
    sculpt(&mut world, entity, eye, down, brush, false).unwrap();
    let next = world
        .get::<VoxelTerrainComponent>(entity)
        .unwrap()
        .edits
        .clone();
    assert!(next.len() > first, "stamped at once");
    let [a, b] = [first - 1, next.len() - 1].map(|n| next.get(n).unwrap().center);
    assert!(
        DVec3::from_array(a).distance(eye) + 0.05 < DVec3::from_array(b).distance(eye),
        "deeper"
    );
}

/// Before a click, the brush is outlined where the renderer drew the surface
/// under the pointer, and it is where and as large as what the click stamps.
#[test]
fn the_brush_outline_is_where_and_as_large_as_the_stamp() {
    use voxel_component::sculpt::{
        VoxelBrushRequest, VoxelBrushTool, hover, outline, preview, sculpt,
    };
    let (mut world, entity) = scene_with(planet_terrain());
    settle(&mut world);
    let runtime = VoxelTerrainRuntime::of(&world, entity).unwrap();
    runtime.set_wait_for_bricks(true);
    let planet = shown(&world, entity);
    let eye = planet.surface_point(DVec3::new(0.2, 1.0, 0.3), 3.0);
    let down = -eye.normalize();
    let exact = planet.raycast(eye, down, 100.0).unwrap();
    let ball = VoxelBrushRequest {
        op: VoxelBrushOp::Remove,
        shape: VoxelBrushShape::Sphere,
        radius: 1.5,
        material: 0,
        form: None,
        single_block: false,
        align: Default::default(),
        tool: VoxelBrushTool::Stamp,
        strength: 1.0,
        falloff: 0.0,
    };
    hover(&world, entity, eye, down).unwrap();
    assert!(
        preview(&world, entity, ball, false).is_none(),
        "no answer yet"
    );
    let answer = |world: &mut World, hit: Option<PickHit>| {
        let requests = runtime.volume_requests();
        let pick = requests.picks.last().expect("a pick asked");
        requests
            .answers
            .as_ref()
            .expect("the runtime's inbox")
            .push(PickResult { id: pick.id, hit });
        VoxelWorlds::default().step(world);
    };
    let hit = PickHit {
        volume: entity.bits(),
        distance: exact.distance,
        cell: exact.cell,
        level: 0,
        entered: Some(4),
        material: 0,
    };
    answer(&mut world, Some(hit));
    let lines = preview(&world, entity, ball, false).expect("an outline");
    let center = planet.grid().cell_center(exact.cell);
    for p in lines.iter().flatten() {
        assert!((p.distance(center) - 1.5).abs() < 1e-6, "{p}");
    }

    // A cube of one block: its corners are the hit cell's.
    let block = VoxelBrushRequest {
        shape: VoxelBrushShape::Cube,
        single_block: true,
        ..ball
    };
    let lines = preview(&world, entity, block, false).expect("an outline");
    let voxel = planet.grid().voxel_size();
    let far = lines
        .iter()
        .flatten()
        .map(|p| p.distance(center))
        .fold(0.0, f64::max);
    assert!((voxel * 0.6..voxel * 0.9).contains(&far), "{far}");

    // The stamp the click makes is what was outlined.
    sculpt(&mut world, entity, eye, down, ball, true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    VoxelWorlds::default().step(&mut world);
    let edit = *world
        .get::<VoxelTerrainComponent>(entity)
        .unwrap()
        .edits
        .get(0)
        .unwrap();
    assert!(DVec3::from_array(edit.center).distance(center) < voxel);
    assert_eq!(edit.radius, 1.5);
    assert!(!outline(planet.grid(), &edit).is_empty());

    // Over the sky there is none.
    hover(&world, entity, eye, -down).unwrap();
    answer(&mut world, None);
    assert!(preview(&world, entity, ball, false).is_none());
}

/// Blocks the sculpt tool builds in a form: the way the eye looks is their
/// high side, on the ground upright and under a ceiling upside down.
#[test]
fn sculpted_stairs_face_away_from_the_eye() {
    use helio_pass_voxel_planet::shape::BlockShape;
    use voxel_component::VoxelBlockForm;
    use voxel_component::sculpt::{VoxelBrushRequest, VoxelBrushTool, sculpt};
    use voxel_component::world::facing;
    let (mut world, entity) = scene_with(planet_terrain());
    settle(&mut world);
    let runtime = VoxelTerrainRuntime::of(&world, entity).unwrap();
    runtime.set_wait_for_bricks(true);
    let planet = shown(&world, entity);
    let eye = planet.surface_point(DVec3::new(0.2, 1.0, 0.3), 3.0);
    let up = eye.normalize();
    let brush = VoxelBrushRequest {
        op: VoxelBrushOp::Add,
        shape: VoxelBrushShape::Cube,
        radius: 1.0,
        material: material::STONE,
        form: Some(VoxelBlockForm::Stairs),
        single_block: true,
        align: Default::default(),
        tool: VoxelBrushTool::Stamp,
        strength: 1.0,
        falloff: 0.0,
    };
    for side in [up.any_orthonormal_vector(), -up.any_orthonormal_vector()] {
        let look = (side - up).normalize();
        let exact = shown(&world, entity).raycast(eye, look, 100.0).unwrap();
        sculpt(&mut world, entity, eye, look, brush, true).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        VoxelWorlds::default().step(&mut world);
        settle(&mut world);
        let planet = shown(&world, entity);
        let shape = planet.shapes().of(planet.material(exact.previous));
        let quarters = facing(planet.grid(), exact.previous, side);
        assert_eq!(shape, BlockShape::STAIRS.turned(quarters));
    }
    // A roof over the eye.
    let roof = eye + up * 3.0;
    voxel_component::world::append_edits(
        &mut world,
        entity,
        vec![VoxelBrushEdit {
            center: roof.to_array(),
            radius: 1.0,
            shape: VoxelBrushShape::Cube,
            op: VoxelBrushOp::Add,
            material: material::STONE,
            height: 0.0,
        }],
    )
    .unwrap();
    settle(&mut world);
    let exact = shown(&world, entity).raycast(eye, up, 100.0).unwrap();
    sculpt(&mut world, entity, eye, up, brush, true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    VoxelWorlds::default().step(&mut world);
    settle(&mut world);
    let planet = shown(&world, entity);
    let shape = planet.shapes().of(planet.material(exact.previous));
    assert_eq!(shape.flipped().0 & 0x0f, 0x0f, "{shape:?}");
}

/// The ground of a planet that spins is where a house on it is.
#[test]
fn the_ground_of_a_spinning_planet_stays_under_a_house() {
    use pulsar_scene_model::frames::{self, FramePose};
    use pulsar_scene_model::hierarchy_transform::world_matrix_of;
    use pulsar_scene_model::world_ext::SceneWorldExt;
    use pulsar_scene_model::{SpawnObject, TransformValue};
    const SPIN: DVec3 = DVec3::new(0.0, 7.292e-5, 0.0);
    let mut world = World::new();
    let planet = world.spawn_object(SpawnObject::new("Planet")).unwrap();
    let ground = pulsar_world_registry::attach_value(&mut world, planet, planet_terrain()).unwrap();
    let surface = DVec3::new(3.0e6, 5.0e6, 2.5e6);
    let house = SpawnObject::new("House")
        .with_parent(Some(planet))
        .with_transform(TransformValue {
            position: surface.to_array(),
            ..TransformValue::default()
        });
    let house = world.spawn_object(house).unwrap();
    frames::make_frame(&mut world, planet).unwrap();
    let pose = FramePose {
        rotation: glam::DQuat::from_scaled_axis(DVec3::new(0.4, 2.6, 0.3)),
        velocity: DVec3::new(17_000.0, 0.0, 24_450.0),
        spin: SPIN,
        ..FramePose::default()
    };
    frames::set_pose(&mut world, planet, pose).unwrap();
    for _ in 0..100 {
        frames::pass_time(&mut world, Duration::from_millis(20));
        let (at, scale) = voxel_component::world::owner_transform(&world, ground).unwrap();
        let below = at.position + at.rotation * surface;
        let house = world_matrix_of(&world, house).unwrap().w_axis.truncate();
        assert!(house.distance(below) < 1e-3, "{} m", house.distance(below));
        assert_eq!(scale, 1.0);
    }
}

/// Ground in a group goes where the group puts it, and is gone while the group
/// is shrunk to nothing or flat.
#[test]
fn the_ground_in_a_group_goes_with_it() {
    use pulsar_scene_model::hierarchy_transform::world_matrix_of;
    use pulsar_scene_model::world_ext::SceneWorldExt;
    use pulsar_scene_model::{SpawnObject, TransformValue};
    let ground_in = |scale: [f32; 3]| {
        let mut world = World::new();
        let group = SpawnObject::new("Group").with_transform(TransformValue {
            position: [4.0e6, -2.0e6, 1.0e6],
            rotation: [20.0, 130.0, -45.0],
            scale,
        });
        let group = world.spawn_object(group).unwrap();
        let planet = SpawnObject::new("Planet")
            .with_parent(Some(group))
            .with_transform(TransformValue {
                position: [1000.0, 200.0, -30.0],
                rotation: [10.0, 25.0, 40.0],
                ..TransformValue::default()
            });
        let planet = world.spawn_object(planet).unwrap();
        let terrain = planet_terrain();
        let ground = pulsar_world_registry::attach_value(&mut world, planet, terrain).unwrap();
        let there = voxel_component::world::owner_transform(&world, ground);
        (there, world_matrix_of(&world, planet).unwrap())
    };

    let (there, matrix) = ground_in([2.0; 3]);
    let (at, scale) = there.unwrap();
    assert_eq!(scale, 2.0);
    let point = DVec3::new(30.0, -500.0, 70.0);
    let off =
        (at.position + at.rotation * (point * scale)).distance(matrix.transform_point3(point));
    assert!(off < 1e-2, "{off} m");

    assert!(ground_in([0.0; 3]).0.is_err());
    assert!(ground_in([1.0, 0.0, 1.0]).0.is_err());
}

/// A level plane at y = 0 with a flat brush request, built and ready.
fn flat_world() -> (World, Entity) {
    let terrain = VoxelTerrainComponent::plane(512.0);
    let (mut world, entity) = scene_with(terrain);
    settle(&mut world);
    VoxelTerrainRuntime::of(&world, entity)
        .unwrap()
        .set_wait_for_bricks(true);
    (world, entity)
}

fn level_brush(
    tool: voxel_component::sculpt::VoxelBrushTool,
) -> voxel_component::sculpt::VoxelBrushRequest {
    voxel_component::sculpt::VoxelBrushRequest {
        op: VoxelBrushOp::Add,
        shape: VoxelBrushShape::Cube,
        radius: 3.0,
        material: material::STONE,
        form: None,
        single_block: false,
        align: Default::default(),
        tool,
        strength: 1.0,
        falloff: 0.0,
    }
}

/// The height of the ground below (x, z).
fn height_at(world: &World, entity: Entity, x: f64, z: f64) -> f64 {
    let planet = shown(world, entity);
    let hit = planet
        .raycast(DVec3::new(x, 200.0, z), -DVec3::Y, 500.0)
        .expect("ground below");
    200.0 - hit.distance
}

/// Raise a square bump of `rise` metres over the ground at (x, z).
fn bump(world: &mut World, entity: Entity, x: f64, z: f64, rise: f64) {
    let ground = height_at(world, entity, x, z);
    let edit = VoxelBrushEdit {
        center: [x, ground + rise / 2.0, z],
        radius: 1.0,
        shape: VoxelBrushShape::Cube,
        op: VoxelBrushOp::Add,
        material: material::STONE,
        height: rise / 2.0,
    };
    voxel_component::world::append_edits(world, entity, vec![edit]).unwrap();
    settle(world);
}

/// Flatten leaves the whole footprint at the height it was given, carving
/// what was above and filling what was below, and the ground outside alone.
#[test]
fn flatten_leaves_its_footprint_level() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let (mut world, entity) = flat_world();
    let base = height_at(&world, entity, 0.0, 0.0);
    bump(&mut world, entity, 1.0, 1.0, 2.0);
    let outside = height_at(&world, entity, 20.0, 20.0);
    let point = DVec3::new(0.0, base + 0.5, 0.0);
    sculpt_at(
        &mut world,
        entity,
        point,
        level_brush(VoxelBrushTool::Flatten),
    )
    .unwrap();
    settle(&mut world);
    for (x, z) in [(0.0, 0.0), (1.0, 1.0), (-2.0, 2.0), (2.0, -2.0)] {
        let height = height_at(&world, entity, x, z);
        assert!((height - point.y).abs() < 0.15, "({x}, {z}) at {height}");
    }
    assert_eq!(height_at(&world, entity, 20.0, 20.0), outside);
}

/// Smooth moves a bump's top down towards the average of the ground around
/// it, and the ground outside its footprint stays.
#[test]
fn smooth_lowers_a_bump_to_the_average_around_it() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let (mut world, entity) = flat_world();
    let base = height_at(&world, entity, 0.0, 0.0);
    bump(&mut world, entity, 0.0, 0.0, 2.0);
    let top = height_at(&world, entity, 0.0, 0.0);
    let outside = height_at(&world, entity, 20.0, 20.0);
    sculpt_at(
        &mut world,
        entity,
        DVec3::new(0.0, top - 0.05, 0.0),
        level_brush(VoxelBrushTool::Smooth),
    )
    .unwrap();
    settle(&mut world);
    let after = height_at(&world, entity, 0.0, 0.0);
    assert!(
        after < top - 0.5 && after >= base - 0.15,
        "{after} from {top}"
    );
    assert_eq!(height_at(&world, entity, 20.0, 20.0), outside);
}

/// Half strength goes half the way, and a falloff leaves the rim between the
/// ground and the level.
#[test]
fn strength_and_falloff_go_part_of_the_way() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let flatten = |strength: f32, falloff: f32| {
        let (mut world, entity) = flat_world();
        let base = height_at(&world, entity, 0.0, 0.0);
        let brush = voxel_component::sculpt::VoxelBrushRequest {
            strength,
            falloff,
            ..level_brush(VoxelBrushTool::Flatten)
        };
        sculpt_at(&mut world, entity, DVec3::new(0.0, base + 2.4, 0.0), brush).unwrap();
        settle(&mut world);
        let rise = |x: f64| height_at(&world, entity, x, 0.0) - base;
        (rise(0.0), rise(2.6))
    };
    let (half, _) = flatten(0.5, 0.0);
    assert!((half - 1.2).abs() < 0.15, "{half}");
    let (middle, rim) = flatten(1.0, 0.5);
    assert!((middle - 2.4).abs() < 0.15, "{middle}");
    assert!(rim > 0.3 && rim < middle - 0.3, "{rim}");
}

/// On a small planet, away from its top, flatten levels along the sphere:
/// every column of the footprint ends at the same distance from the centre.
#[test]
fn flatten_follows_the_curve_of_a_planet() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let mut terrain = VoxelTerrainComponent::planet(1000.0);
    terrain.voxel_size = 0.25;
    let (mut world, entity) = scene_with(terrain);
    settle(&mut world);
    let runtime = VoxelTerrainRuntime::of(&world, entity).unwrap();
    assert_eq!(runtime.error(), None);
    runtime.set_wait_for_bricks(true);
    let planet = shown(&world, entity);
    let up = DVec3::new(0.7, 0.5, 0.5).normalize();
    let ground = planet.surface_point(up, 0.0).length();
    let target = up * (ground + 1.0);
    let brush = voxel_component::sculpt::VoxelBrushRequest {
        radius: 60.0,
        ..level_brush(VoxelBrushTool::Flatten)
    };
    sculpt_at(&mut world, entity, target, brush).unwrap();
    settle(&mut world);
    let planet = shown(&world, entity);
    let side = up.any_orthonormal_vector();
    // At 50 m out, a flat cut would sit 1.25 m farther from the centre.
    for offset in [0.0, 30.0, -50.0] {
        let above = (up * ground + side * offset).normalize() * (ground + 60.0);
        let hit = planet.raycast(above, -above.normalize(), 200.0).unwrap();
        let radial = ground + 60.0 - hit.distance;
        assert!((radial - target.length()).abs() < 0.6, "{offset}: {radial}");
    }
}

/// The same numbers make the same edit, whatever cameras there are.
#[test]
fn an_edit_at_a_position_is_reproducible() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let edits = || {
        let (mut world, entity) = flat_world();
        let brush = voxel_component::sculpt::VoxelBrushRequest {
            op: VoxelBrushOp::Remove,
            shape: VoxelBrushShape::Sphere,
            tool: VoxelBrushTool::Stamp,
            strength: 1.0,
            falloff: 0.0,
            ..level_brush(VoxelBrushTool::Stamp)
        };
        sculpt_at(&mut world, entity, DVec3::new(12.3, -0.4, -7.7), brush).unwrap();
        let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
        terrain
            .edits
            .iter_from(0)
            .map(|edit| (edit.center, edit.radius))
            .collect::<Vec<_>>()
    };
    let first = edits();
    assert_eq!(first.len(), 1);
    assert_eq!(first, edits());
}

/// A world that is still building refuses a sample with a reason instead of
/// dropping it.
#[test]
fn sculpting_an_unbuilt_world_says_so() {
    use voxel_component::sculpt::{VoxelBrushTool, sculpt_at};
    let (mut world, entity) = scene_with(VoxelTerrainComponent::plane(512.0));
    VoxelWorlds::default().step(&mut world);
    let result = sculpt_at(
        &mut world,
        entity,
        DVec3::ZERO,
        level_brush(VoxelBrushTool::Stamp),
    );
    let error = result.unwrap_err();
    assert!(
        error.contains("building") || error.contains("not built"),
        "{error}"
    );
    settle(&mut world);
}

/// A cancelled stroke makes no edit, even when its pick is answered later,
/// and no later sample of it does.
#[test]
fn a_cancelled_stroke_lands_nothing() {
    use voxel_component::sculpt::{VoxelBrushTool, cancel_stroke, samples_waiting, sculpt};
    let (mut world, entity) = flat_world();
    let brush = level_brush(VoxelBrushTool::Stamp);
    let eye = DVec3::new(0.0, 300.0, 0.0);
    sculpt(&mut world, entity, eye, -DVec3::Y, brush, true).unwrap();
    assert!(samples_waiting(&world, entity));
    cancel_stroke(&mut world, entity);
    assert!(!samples_waiting(&world, entity));
    sculpt(&mut world, entity, eye, -DVec3::Y, brush, false).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    VoxelWorlds::default().step(&mut world);
    assert_eq!(
        world
            .get::<VoxelTerrainComponent>(entity)
            .unwrap()
            .edits
            .len(),
        0
    );
}

/// A sample still waiting for the renderer over ground whose bricks are not
/// loaded is stamped when its stroke closes (an undo, the next click) and
/// when its pick times out.
#[test]
fn a_sample_on_ground_still_loading_is_not_lost() {
    use voxel_component::sculpt::{VoxelBrushTool, flush_stroke, sculpt};
    let brush = level_brush(VoxelBrushTool::Stamp);
    let eye = DVec3::new(0.0, 300.0, 0.0);
    for closed in [true, false] {
        let (mut world, entity) = flat_world();
        VoxelTerrainRuntime::of(&world, entity)
            .unwrap()
            .set_wait_for_bricks(false);
        sculpt(&mut world, entity, eye, -DVec3::Y, brush, true).unwrap();
        if closed {
            flush_stroke(&mut world, entity);
        } else {
            std::thread::sleep(Duration::from_millis(200));
            VoxelWorlds::default().step(&mut world);
        }
        let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
        assert_eq!(terrain.edits.len(), 1, "closed: {closed}");
    }
}

/// Layers are non-destructive: hand edits stay in their own journal while a
/// layer is turned off and on again.
#[test]
fn hand_edits_survive_a_layer_turned_off_and_on() {
    let (mut world, entity) = scene_with(planet_terrain());
    let owner = pulsar_scene_model::attachments::owner_of(&world, entity).unwrap();
    let mut layers = VoxelTerrainLayersComponent::default();
    let layers_entity =
        pulsar_world_registry::attach_value(&mut world, owner, layers.clone()).unwrap();
    settle(&mut world);
    let planet = shown(&world, entity);
    let dug = planet.surface_point(DVec3::Y, -1.0);
    voxel_component::world::append_edits(&mut world, entity, vec![dig(dug, 2.0)]).unwrap();
    settle(&mut world);
    let edits = world
        .get::<VoxelTerrainComponent>(entity)
        .unwrap()
        .edits
        .len();
    let before = shown(&world, entity).material(planet.grid().locate(dug).0);
    for enabled in [false, true] {
        for layer in &mut layers.stack.layers {
            layer.enabled = enabled;
        }
        *world
            .get_mut::<VoxelTerrainLayersComponent>(layers_entity)
            .unwrap() = layers.clone();
        settle(&mut world);
        let terrain = world.get::<VoxelTerrainComponent>(entity).unwrap();
        assert_eq!(terrain.edits.len(), edits);
    }
    assert_eq!(
        shown(&world, entity).material(planet.grid().locate(dug).0),
        before
    );
}
