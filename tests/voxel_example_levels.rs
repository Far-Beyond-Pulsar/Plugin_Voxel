//! The example voxel levels are Helio's voxel_flight worlds
//! (`examples/voxel_flight/worlds.rs`, compiled in here) as Pulsar levels:
//! Earth, Moon and Desert, and Blocks (Earth's world on flat ground). They
//! are also the editor's ready-made worlds (`voxel_component::presets`). Each is
//! loaded as the editor loads it and its ground, features, air, haze,
//! clouds, wind, meadow, exposure and camera are compared with voxel_flight's.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;
// The kinds a voxel world composes register through their roots.
use fog_plugin as _;
use foliage_plugin as _;
use lights_plugin as _;
use post_plugin as _;
use sky_plugin as _;

use std::path::Path;

use engine_backend::scene::{EditorCamera, Name};
use fog_component::GlobalFogComponent;
use foliage_component::{FoliageSourceRow, FoliageVolume, WindComponent};
use glam::DVec3;
use helio_pass_foliage_place::GpuFoliageType;
use helio_pass_voxel_planet::layers::TerrainLayers;
use post_component::PostProcessVolumeComponent;
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use sky_component::AtmosphereComponent;
use voxel_component::presets::{VoxelWorldPreset, add_planet, add_voxel_world};
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent, VoxelWorldShape};

#[expect(dead_code)]
#[path = "../examples/voxel_flight/worlds.rs"]
mod flight;

use flight::Preset;

/// The level of example project `name` in `assets/examples`, loaded, its
/// voxel world's dependents synced and its world built (as the editor's
/// scene steps do), and its camera.
fn level(name: &str) -> (World, EditorCamera) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../assets/examples/{name}/scene/default.level"
    ));
    let mut scene = engine_backend::scene::new_scene();
    let extras = engine_backend::scene::RuntimeLevel::load_into(&path, &mut scene.world)
        .expect("load the level");
    let mut world = scene.world;
    assert!(voxel_component::runtime::wait_for_voxel_worlds(
        &mut world,
        std::time::Duration::from_secs(300)
    ));
    (world, extras.editor_camera.expect("a camera"))
}

/// The layers that a level's `settings` say, with the one difference to a new
/// world taken out: the levels were saved when caves were laid out in blocks,
/// and they keep their caves where they were.
fn layers(settings: &str) -> TerrainLayers {
    let mut layers: TerrainLayers = serde_json::from_str(settings).unwrap();
    assert!(!layers.volumes.caves.regions_in_metres);
    layers.volumes.caves.regions_in_metres = true;
    layers
}

/// The level's only `$class` component, if any.
macro_rules! one {
    ($world:expr, $class:ty) => {{
        let all: Vec<$class> = $world.query::<&$class>().map(|(_, c)| c.clone()).collect();
        assert!(all.len() <= 1, "one {}", stringify!($class));
        all.into_iter().next()
    }};
}

/// How many waters the level has.
fn seas(level: &World) -> usize {
    level
        .query::<&attachments::ComponentMeta>()
        .filter(|(_, meta)| meta.class_name == "WaterVolumeComponent")
        .count()
}

/// Example `name` is voxel_flight's `world`, on flat ground when `flat`.
/// Only the round Earth has a sea.
fn check(name: &str, world: Preset, flat: bool) {
    let (level, camera) = level(name);
    let terrains: Vec<(Entity, VoxelTerrainComponent)> = level
        .query::<&VoxelTerrainComponent>()
        .map(|(instance, terrain)| (instance, terrain.clone()))
        .collect();
    let [(instance, terrain)] = &terrains[..] else {
        panic!("{name}: one terrain");
    };
    let radius = world.radius_m();

    // The ground: form, layer stack and features, editable.
    if flat {
        assert_eq!(terrain.shape, VoxelWorldShape::InfinitePlane, "{name}");
    } else {
        assert_eq!(
            (terrain.shape, terrain.planet_radius),
            (VoxelWorldShape::Sphere, radius),
            "{name}"
        );
    }
    let settings = voxel_component::world::generator_settings(&level, *instance, terrain);
    let layers = layers(&settings);
    assert_eq!(
        layers,
        if flat {
            TerrainLayers::flat_at(0.0)
        } else {
            world.stack()
        },
        "{name}"
    );
    assert_eq!(
        voxel_component::feature_recipe(&terrain.features),
        world.features(),
        "{name}"
    );
    assert!(
        terrain.enabled && terrain.editable,
        "{name}: sculpted as it is"
    );
    let wet = !flat && matches!(world, Preset::Earth);
    assert_eq!(seas(&level), usize::from(wet), "{name}");

    // The air: sky and clouds, the ground haze.
    let sky = one!(level, AtmosphereComponent);
    match world.sky(radius) {
        Some(want) => {
            let sky = sky.expect("a sky");
            assert!(sky.enabled, "{name}");
            let got = sky.to_row();
            let air = |row: &helio_pass_sky::AtmosphereRow| {
                (
                    row.rayleigh_scattering,
                    row.mie_scattering,
                    row.mie_absorption,
                    row.mie_scale_height,
                    row.ozone_absorption,
                    row.ground_albedo,
                )
            };
            assert_eq!(air(&got), air(&want), "{name}");
            assert_eq!(got.clouds(), want.clouds(), "{name}");
        }
        None => assert!(sky.is_none_or(|sky| !sky.enabled), "{name}: no air"),
    }
    let haze = one!(level, GlobalFogComponent).filter(|fog| fog.enabled);
    match world.haze(radius) {
        Some(want) => {
            // Over flat ground heights are along world Y.
            let want = if flat {
                helio_pass_volumetric_fog::GlobalFogRow {
                    planet: [0.0; 4],
                    ..want
                }
            } else {
                want
            };
            assert_eq!(haze.expect("a haze").medium.to_medium(), want, "{name}");
        }
        None => assert!(haze.is_none(), "{name}: no haze"),
    }

    // The meadow, in its wind.
    let mut rows: Vec<GpuFoliageType> = level
        .query::<&FoliageVolume>()
        .flat_map(|(_, volume)| FoliageSourceRow::of(volume).records)
        // A record of an unused or disabled slot is zero.
        .filter(|record| record[0] != 0)
        .map(|record| {
            bytemuck::pod_read_unaligned(
                &bytemuck::bytes_of(&record)[..std::mem::size_of::<GpuFoliageType>()],
            )
        })
        .collect();
    match world.meadow() {
        Some(meadow) => {
            assert_eq!(rows.len(), meadow.types.len(), "{name}");
            for (row, want) in rows.iter_mut().zip(&meadow.types) {
                let want = GpuFoliageType::from(*want);
                // The component's rows carry no impostor (the meadow's is unused).
                row.mesh_or_impostor_id = want.mesh_or_impostor_id;
                assert_eq!(
                    bytemuck::bytes_of(row),
                    bytemuck::bytes_of(&want),
                    "{name}: {row:?}\n{want:?}"
                );
            }
            let wind = one!(level, WindComponent).expect("a wind").to_row();
            for (a, b) in wind
                .direction_speed
                .iter()
                .chain(&wind.gust)
                .zip(meadow.wind.direction_speed.iter().chain(&meadow.wind.gust))
            {
                assert!(
                    (a - b).abs() < 1e-6,
                    "{name}: {wind:?} vs {:?}",
                    meadow.wind
                );
            }
        }
        None => assert!(rows.is_empty(), "{name}: no plants"),
    }

    // The camera's exposure.
    let look = one!(level, PostProcessVolumeComponent).expect("a post-process look");
    assert!(look.unbound && look.overrides.override_tonemap, "{name}");
    assert_eq!(look.settings.tonemap_exposure, world.exposure(), "{name}");

    // The camera starts over the ground, not under it or in space.
    let planet = voxel_component::world::terrain_world(&level, *instance).unwrap();
    let eye = DVec3::from_array(camera.position);
    let (ground, _) = voxel_component::world::frame_view(&planet, eye, DVec3::X, 0.0, None);
    let up = if flat { DVec3::Y } else { ground.normalize() };
    let height = (eye - ground).dot(up);
    assert!(
        (2.0..1_000.0).contains(&height),
        "{name}: the camera is {height} m over the ground"
    );
}

#[test]
fn the_earth_level_is_voxel_flights_earth() {
    check("voxel_planet", Preset::Earth, false);
}

#[test]
fn the_moon_level_is_voxel_flights_moon() {
    check("voxel_moon", Preset::Moon, false);
}

#[test]
fn the_desert_level_is_voxel_flights_desert() {
    check("voxel_desert", Preset::Desert, false);
}

#[test]
fn the_blocks_level_is_voxel_flights_earth_on_flat_ground() {
    check("voxel_blocks", Preset::Earth, true);
}

/// Example `name` is the generator's preset `preset`: its layers and what
/// grows on them, under a sky and with its camera over the ground.
fn check_preset(name: &str, preset: &str, water: bool) {
    let (level, camera) = level(name);
    let (instance, terrain) = level
        .query::<&VoxelTerrainComponent>()
        .next()
        .expect("a terrain");
    let settings = voxel_component::world::generator_settings(&level, instance, terrain);
    assert_eq!(
        Some(layers(&settings)),
        TerrainLayers::preset(preset),
        "{name}"
    );
    assert_eq!(
        Some(voxel_component::feature_recipe(&terrain.features)),
        helio_voxel_world::feature_recipe::FeatureRecipe::preset(preset),
        "{name}"
    );
    let radius = terrain.planet_radius;
    let sky = one!(level, AtmosphereComponent).expect("a sky");
    assert!(sky.enabled, "{name}");
    assert_eq!(f64::from(sky.planet_radius_km) * 1_000.0, radius, "{name}");
    let haze = one!(level, GlobalFogComponent).expect("a haze");
    assert_eq!(f64::from(haze.medium.planet_radius), radius, "{name}");
    assert_eq!(seas(&level), usize::from(water), "{name}");
    let planet = voxel_component::world::terrain_world(&level, instance).unwrap();
    let eye = DVec3::from_array(camera.position);
    let height = planet.ground_height(eye);
    assert!(
        (1.5..60.0).contains(&height),
        "{name}: the camera is {height} m over the ground"
    );
    assert!(!water || eye.length() > radius + 1.0, "{name}: under water");
}

#[test]
fn the_volcanic_level_is_its_preset() {
    check_preset("voxel_volcanic", "volcanic", false);
}

#[test]
fn the_ice_level_is_its_preset() {
    check_preset("voxel_ice", "ice", false);
}

#[test]
fn the_red_desert_level_is_its_preset() {
    check_preset("voxel_red_desert", "red_desert", false);
}

#[test]
fn the_islands_level_is_its_preset() {
    check_preset("voxel_islands", "islands", true);
}

/// Every ready-made world is one of these examples.
#[test]
fn the_presets_are_the_examples() {
    let examples: Vec<&str> = VoxelWorldPreset::ALL
        .iter()
        .map(|preset| preset.example())
        .collect();
    assert_eq!(
        examples,
        [
            "voxel_planet",
            "voxel_moon",
            "voxel_desert",
            "voxel_volcanic",
            "voxel_ice",
            "voxel_red_desert",
            "voxel_islands",
            "voxel_blocks",
        ]
    );
}

/// The level of several worlds is the Earth one with the Moon and the Desert
/// added to it, as the editor adds them.
#[test]
fn the_worlds_level_is_earth_with_two_planets_added() {
    /// The planets' names, places, grounds and airs, in order of their names.
    fn planets(world: &World) -> Vec<(String, [f64; 3], String, String)> {
        let mut planets: Vec<_> = world
            .query::<&VoxelTerrainComponent>()
            .map(|(instance, terrain)| {
                let owner = attachments::owner_of(world, instance).expect("on an object");
                let layers = world
                    .query::<&VoxelTerrainLayersComponent>()
                    .find(|(layers, _)| attachments::owner_of(world, *layers) == Some(owner))
                    .map(|(_, layers)| format!("{layers:?}"));
                let air = world
                    .query::<&AtmosphereComponent>()
                    .find(|(air, _)| attachments::owner_of(world, *air) == Some(owner))
                    .map(|(_, air)| format!("{air:?}"));
                (
                    world.get::<Name>(owner).expect("named").0.clone(),
                    voxel_component::world::owner_transform(world, instance)
                        .unwrap()
                        .0
                        .position
                        .to_array(),
                    format!("{terrain:?} {layers:?}"),
                    air.expect("its own air"),
                )
            })
            .collect();
        planets.sort_by(|a, b| a.0.cmp(&b.0));
        planets
    }
    let mut made = World::new();
    add_voxel_world(&mut made, VoxelWorldPreset::Earth).unwrap();
    add_planet(&mut made, VoxelWorldPreset::Moon).unwrap();
    add_planet(&mut made, VoxelWorldPreset::Desert).unwrap();
    assert!(voxel_component::runtime::wait_for_voxel_worlds(
        &mut made,
        std::time::Duration::from_secs(300)
    ));
    let (level, _) = level("voxel_worlds");
    // The sea too, though this test links no water plugin: it is kept for a
    // build that has one.
    assert_eq!((seas(&level), seas(&made)), (1, 1));
    let (level, made) = (planets(&level), planets(&made));
    assert_eq!(level.len(), 3);
    assert_eq!(level, made);
}

#[test]
fn the_asteroids_level_is_a_field_the_camera_looks_at() {
    use voxel_component::AsteroidFieldComponent;
    use voxel_component::asteroids::field::Field;

    let (level, camera) = level("voxel_asteroids");
    let field = level
        .query::<&AsteroidFieldComponent>()
        .map(|(entity, _)| entity)
        .next()
        .expect("a field");
    assert_eq!(Field::of(&level, field).expect("made").len(), 500);
    let away = DVec3::from_array(camera.position).length();
    assert!(
        (200.0..400.0).contains(&away),
        "the camera is {away} m away"
    );
}

/// A player begins standing: its middle (what `player_start` places) is where
/// a standing player's is, with a step to spare over what the ground carries.
/// Dropped from higher up, it falls through the level's first seconds.
#[test]
fn players_start_on_the_ground() {
    /// The middle of the shipped player over what it stands on.
    const STANDING: f64 = 0.92;
    for name in [
        "voxel_building",
        "voxel_falling",
        "voxel_sea",
        "voxel_worlds",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../../assets/examples/{name}/scene/default.level"
        ));
        let text = engine_fs::virtual_fs::read_to_string(&path).unwrap();
        let file: serde_json::Value = serde_json::from_str(&text).unwrap();
        let start: [f64; 3] =
            serde_json::from_value(file["world_settings"]["player_start"].clone()).unwrap();
        let (level, _) = level(name);
        let start = DVec3::from_array(start);
        let over = level
            .query::<&VoxelTerrainComponent>()
            .map(|(entity, _)| {
                let planet = voxel_component::world::terrain_world(&level, entity).unwrap();
                let at = voxel_component::world::terrain_transform(&level, entity).unwrap();
                planet.ground_height_of(at.to_local(start), helio_voxel_world::Matter::Ground)
            })
            .fold(f64::MAX, f64::min);
        println!("{name}: {over}");
        assert!(
            (STANDING..STANDING + 0.5).contains(&over),
            "{name}: the player starts {over} m over the ground"
        );
    }
}

/// From where the sea level's player starts, the way to the raft is a beach: no
/// ledge on it is higher than the player steps up.
#[test]
fn the_sea_levels_player_walks_to_the_raft() {
    /// The shipped player's `step_height`.
    const STEP: f64 = 0.35;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../assets/examples/voxel_sea/scene/default.level");
    let file: serde_json::Value =
        serde_json::from_str(&engine_fs::virtual_fs::read_to_string(&path).unwrap()).unwrap();
    let place = |value: &serde_json::Value| {
        DVec3::from_array(serde_json::from_value(value.clone()).unwrap())
    };
    let start = place(&file["world_settings"]["player_start"]);
    let objects = file["objects"].as_array().unwrap();
    let raft = objects.iter().find(|o| o["id"] == "raft").unwrap();
    let raft = place(&raft["transform"]["position"]);
    let (level, _) = level("voxel_sea");
    let (terrain, _) = level.query::<&VoxelTerrainComponent>().next().unwrap();
    let planet = voxel_component::world::terrain_world(&level, terrain).unwrap();
    let mut before: Option<f64> = None;
    // A twentieth of a metre a step, over ground lower than any 10 m up.
    let steps = (start.distance(raft) * 20.0) as u32;
    for i in 0..steps {
        let at = start.lerp(raft, f64::from(i) / f64::from(steps));
        let high = at.normalize() * (1000.0 + 10.0);
        let ground = 10.0 - planet.ground_height_of(high, helio_voxel_world::Matter::All);
        if let Some(before) = before {
            assert!(
                ground - before <= STEP,
                "a ledge of {} m at {at}",
                ground - before
            );
        }
        before = Some(ground);
    }
}

/// Each stands until its post is dug, and then all it held up falls.
#[test]
fn what_stands_on_a_post_in_the_falling_level_falls_with_it() {
    use helio_voxel_world::{Brush, BrushOp, BrushShape};

    let (level, _) = level("voxel_falling");
    let (terrain, component) = level
        .query::<&VoxelTerrainComponent>()
        .next()
        .expect("a terrain");
    let planet = voxel_component::world::terrain_world(&level, terrain).unwrap();
    let dig = |center: [f64; 3], radius: f64| Brush {
        center,
        radius,
        shape: BrushShape::Cube,
        op: BrushOp::Remove,
        material: 0,
        height: 0.0,
    };
    let volume = |metres: f64| (metres / component.voxel_size.powi(3)) as u64;
    // A cube of 4 m, the tree's crown and a ball of 3 m, on one post each.
    for (post, holds) in [
        ([-10.0, 2.5, -26.0], volume(64.0)),
        ([8.0, 2.0, -17.0], volume(20.0)),
        ([-22.0, 1.0, -22.0], volume(14.0)),
    ] {
        let near = dig([post[0], post[1], post[2] - 0.9], 0.4);
        assert!(planet.loose_after(&near, 1 << 18).is_empty(), "{post:?}");
        let mut dug = (*planet).clone();
        let dig = dig(post, 0.6);
        dug.apply(dig).unwrap();
        let pieces = dug.loose_after(&dig, component.largest_piece.into());
        assert_eq!(pieces.len(), 1, "{post:?}");
        assert!(pieces[0].cells > holds, "{post:?}: {}", pieces[0].cells);
    }
    // The bridge is held by its other end.
    let mut dug = (*planet).clone();
    for (x, falls) in [(0.0, false), (14.0, true)] {
        let dig = dig([x, 2.0, -26.0], 0.6);
        dug.apply(dig).unwrap();
        assert_eq!(!dug.loose_after(&dig, 1 << 18).is_empty(), falls, "{x}");
    }
}

/// The house's roof is stairs: every shape the level lists is built with, and
/// its steps are half a block high.
#[test]
fn the_building_level_is_built_of_shaped_blocks() {
    let (level, _) = level("voxel_building");
    let (terrain, component) = level
        .query::<&VoxelTerrainComponent>()
        .next()
        .expect("a terrain");
    let planet = voxel_component::world::terrain_world(&level, terrain).unwrap();
    let used: std::collections::BTreeSet<u32> = component
        .edits
        .iter_from(0)
        .map(|edit| edit.material)
        .collect();
    for entry in &component.block_shapes {
        assert!(used.contains(&entry.block.0), "{entry:?} is unused");
        assert_eq!(planet.shapes().of(entry.block.0), entry.shape());
    }
    // Down the front of the roof, a quarter of a block apart.
    let voxel = component.voxel_size;
    let tops: Vec<f64> = (0..16)
        .map(|n| {
            let from = DVec3::new(2.6, 30.0, voxel * (5.125 + 0.25 * f64::from(n)));
            let hit = planet.raycast(from, DVec3::NEG_Y, 60.0).unwrap();
            (30.0 - hit.distance) / voxel
        })
        .collect();
    assert!(tops[0] > 9.0, "{tops:?}");
    for pair in tops.windows(3) {
        assert!((pair[0] - pair[2] - 0.5).abs() < 1e-3, "{tops:?}");
    }
}
