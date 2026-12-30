//! A level's voxel edits in the files beside it
//! (`voxel_component::edit_files`): a save adds the new ones, the level
//! names them, and a loaded terrain is the world it was saved as.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_backend::scene::level_streaming::sources::StreamingSource;
use glam::DVec3;
use helio_pass_voxel_planet::{Cell, Planet};
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};
use pulsar_scene_model::attachments::ComponentInstanceId;
use pulsar_scenedb::{Entity, World};
use voxel_component::runtime::{VoxelTerrainRuntime, VoxelWorlds, wait_for_voxel_worlds};
use voxel_component::{VoxelTerrainComponent, edit_files};

/// The project the levels are in, open.
fn project() -> &'static PathBuf {
    static PROJECT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PROJECT.get_or_init(|| {
        let folder = std::env::temp_dir().join(format!("voxel_edit_files_{}", std::process::id()));
        engine_fs::virtual_fs::create_dir_all(&folder).unwrap();
        engine_fs::virtual_fs::write_file(&folder.join("Pulsar.toml"), b"# a test project\n")
            .unwrap();
        engine_state::EngineContext::new().set_global();
        engine_state::set_project_path(folder.display().to_string());
        folder
    })
}

fn scene_with(terrain: VoxelTerrainComponent) -> (World, Entity) {
    let mut world = World::new();
    let owner = world.spawn();
    let entity = pulsar_world_registry::attach_value(&mut world, owner, terrain).unwrap();
    (world, entity)
}

/// A scene holding the terrain `json`, as a loaded level has it.
fn loaded(json: &str) -> (World, Entity) {
    scene_with(serde_json::from_str(json).unwrap())
}

fn settle(world: &mut World) {
    assert!(wait_for_voxel_worlds(world, Duration::from_secs(300)));
}

fn shown(world: &World, entity: Entity) -> Arc<Planet> {
    let runtime = VoxelTerrainRuntime::of(world, entity).expect("a runtime");
    assert_eq!(runtime.error(), None);
    runtime.world().expect("a built world")
}

fn terrain(world: &World, entity: Entity) -> &VoxelTerrainComponent {
    world.get::<VoxelTerrainComponent>(entity).unwrap()
}

/// What a save of level `name` does to the terrain, and its JSON after.
fn save(world: &mut World, entity: Entity, id: ComponentInstanceId, name: &str) -> String {
    let level = project().join("scene").join(name).with_extension("level");
    let written = edit_files::write(&terrain(world, entity).edits, id, &level).unwrap();
    let mut terrain = world.get_mut::<VoxelTerrainComponent>(entity).unwrap();
    for (grid, filed) in written {
        assert!(terrain.edits.file(grid, filed));
    }
    serde_json::to_string(&*terrain).unwrap()
}

/// Edits about `ground`: balls and cubes, digs, builds and paint, a large
/// one now and then.
fn edits(ground: DVec3, from: usize, to: usize) -> Vec<VoxelBrushEdit> {
    let wide = (to as f64).sqrt() * 0.13;
    let edit = |n: usize| VoxelBrushEdit {
        center: (ground
            + DVec3::new(
                (n as f64 * 0.618_034).fract() * wide - wide * 0.5,
                (n % 9) as f64 * 0.1 - 0.6,
                (n as f64 * 0.754_878).fract() * wide - wide * 0.5,
            ))
        .to_array(),
        radius: if n % 400 == 3 {
            4.0
        } else {
            0.15 + (n % 4) as f64 * 0.1
        },
        shape: [VoxelBrushShape::Sphere, VoxelBrushShape::Cube][n % 2],
        op: [VoxelBrushOp::Remove, VoxelBrushOp::Add, VoxelBrushOp::Paint][n % 3],
        material: 1 + (n % 9) as u32,
        height: 0.0,
    };
    (from..to).map(edit).collect()
}

fn same_ground(a: &Planet, b: &Planet, ground: DVec3) {
    assert_eq!(
        (a.edits().len(), a.edits().hash()),
        (b.edits().len(), b.edits().hash())
    );
    let (cell, _) = a.grid().locate(ground);
    for di in -40..40 {
        for dk in -60..20 {
            let c = Cell::new(cell.face, cell.i + di, cell.j + di / 2, cell.k + dk);
            assert_eq!(a.material(c), b.material(c), "{c:?}");
        }
    }
}

/// `count` edits saved, loaded, edited and saved again; the terrain resized
/// and back, and its seed changed: no edit is lost, and a save adds what is
/// new.
fn levels_keep_their_edits(name: &str, count: usize) {
    project();
    let id = ComponentInstanceId::new();
    let (mut world, entity) = scene_with(VoxelTerrainComponent::plane(512.0));
    settle(&mut world);
    let bare = shown(&world, entity);
    let ground = bare.surface_point(DVec3::ZERO, 0.0);
    voxel_component::world::append_edits(&mut world, entity, edits(ground, 0, count)).unwrap();
    settle(&mut world);
    let made = shown(&world, entity);

    let started = Instant::now();
    let json = save(&mut world, entity, id, name);
    let first_save = started.elapsed();
    let file = terrain(&world, entity).edits.filed().unwrap().file.clone();
    assert!(file.starts_with(&format!("scene/{name}.{id}-")), "{file}");
    let size = || {
        let meta = engine_fs::virtual_fs::metadata(&project().join(&file)).unwrap();
        meta.size
    };
    let first = size();
    assert!(
        json.len() < 8 * 1024,
        "the level holds {} bytes",
        json.len()
    );

    let (mut level, entity) = loaded(&json);
    assert_eq!(terrain(&level, entity).edits.unread(), count);
    let started = Instant::now();
    settle(&mut level);
    eprintln!(
        "EDIT_FILES {count} edits: saved in {first_save:.1?}, {} KB beside a level of {} bytes; loaded in {:.1?}",
        first / 1024,
        json.len(),
        started.elapsed()
    );
    same_ground(&shown(&level, entity), &made, ground);

    // The next save adds the new edits' records and no other.
    voxel_component::world::append_edits(&mut level, entity, edits(ground, count, count + 10))
        .unwrap();
    settle(&mut level);
    let ten = shown(&level, entity);
    let json = save(&mut level, entity, id, name);
    assert_eq!(
        size() - first,
        10 * helio_voxel_data::edit_file::RECORD_BYTES as u64
    );
    assert_eq!(save(&mut level, entity, id, name), json, "nothing new");
    let (mut again, entity) = loaded(&json);
    settle(&mut again);
    same_ground(&shown(&again, entity), &ten, ground);

    // Another size has none of them, and the first size has them again;
    // another seed keeps them.
    let set = |world: &mut World, entity: Entity, change: fn(&mut VoxelTerrainComponent)| {
        change(&mut world.get_mut::<VoxelTerrainComponent>(entity).unwrap());
        settle(world);
    };
    set(&mut again, entity, |t| t.plane_size = 1024.0);
    assert_eq!(shown(&again, entity).edits().len(), 0);
    let json = save(&mut again, entity, id, name);
    let (mut resized, entity) = loaded(&json);
    settle(&mut resized);
    set(&mut resized, entity, |t| t.plane_size = 512.0);
    same_ground(&shown(&resized, entity), &ten, ground);
    set(&mut resized, entity, |t| t.seed += 1);
    assert_eq!(shown(&resized, entity).edits().hash(), ten.edits().hash());

    // Saved as another level, the edits go with it.
    let copy = save(&mut resized, entity, id, &format!("{name}_copy"));
    let (mut copy, entity) = loaded(&copy);
    let filed = terrain(&copy, entity).edits.filed().unwrap().file.clone();
    assert!(filed.starts_with(&format!("scene/{name}_copy.")), "{filed}");
    settle(&mut copy);
    assert_eq!(shown(&copy, entity).edits().hash(), ten.edits().hash());
}

#[test]
fn a_level_keeps_its_edits_in_a_file_beside_it() {
    levels_keep_their_edits("small", 3000);
}

/// The plan's measure for the store: 100,000 edits.
#[test]
#[ignore = "about two minutes; run it by name"]
fn a_hundred_thousand_edits_save_and_load() {
    levels_keep_their_edits("large", 100_000);
}

/// A level whose edits' file is not there (a shared project's, on its way)
/// says so, and is built once it is. Until then its ground is on its way, for
/// who waits to go there and for the bodies that are there.
#[test]
fn a_level_waits_for_its_edits_file() {
    let id = ComponentInstanceId::new();
    project();
    let (mut world, entity) = scene_with(VoxelTerrainComponent::plane(512.0));
    settle(&mut world);
    let ground = shown(&world, entity).surface_point(DVec3::ZERO, 0.0);
    voxel_component::world::append_edits(&mut world, entity, edits(ground, 0, 20)).unwrap();
    let json = save(&mut world, entity, id, "waits");
    let file = project().join(&terrain(&world, entity).edits.filed().unwrap().file);
    let aside = file.with_extension("aside");
    engine_fs::virtual_fs::rename(&file, &aside).unwrap();

    let (mut level, entity) = loaded(&json);
    settle(&mut level);
    let runtime = VoxelTerrainRuntime::of(&level, entity).unwrap();
    let error = runtime.error().expect("no file");
    assert!(error.contains("voxel edits' file"), "{error}");
    assert!(runtime.world().is_none(), "not a world without its edits");
    let place = StreamingSource::at(ground.to_array());
    assert!(
        !voxel_component::area_ready::is_ready(&level, &place),
        "its ground is still to come"
    );
    let sources = pulsar_solids::sources(&level);
    assert!(
        sources
            .iter()
            .any(|(_, placed)| placed.source.coming().is_some()),
        "bodies are held until then"
    );
    engine_fs::virtual_fs::rename(&aside, &file).unwrap();
    let mut worlds = VoxelWorlds::default();
    let deadline = Instant::now() + Duration::from_secs(60);
    while runtime.world().is_none() {
        worlds.step(&mut level);
        assert!(Instant::now() < deadline, "never built");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(shown(&level, entity).edits().len(), 20);
}
