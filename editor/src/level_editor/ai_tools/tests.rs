use ui_level_editor::scene_edit::{ObjectType, SceneObjectData, Transform, components, objects};
use voxel_component::runtime::wait_for_voxel_worlds;

use super::*;

/// A level with `count` flat voxel worlds, none of them built, and their ids.
fn level(count: usize) -> (StateArc, Vec<String>) {
    let state = LevelEditorState::new();
    let ids = (0..count)
        .map(|_| {
            let mut world = state.scene.world_mut();
            let id = objects::add_object(
                &mut world,
                SceneObjectData {
                    id: String::new(),
                    name: "Terrain".into(),
                    object_type: ObjectType::Empty,
                    transform: Transform::default(),
                    visible: true,
                    locked: false,
                    parent: None,
                    children: vec![],
                    scene_path: String::new(),
                    props: Default::default(),
                    component_instances: None,
                },
                None,
            );
            components::add_component(
                &mut world,
                &id,
                "VoxelTerrainComponent".into(),
                serde_json::to_value(VoxelTerrainComponent::plane(512.0)).unwrap(),
            );
            id
        })
        .collect();
    (Arc::new(parking_lot::RwLock::new(state)), ids)
}

/// Build the level's worlds, as its viewport does.
fn build(state: &StateArc) {
    let state = state.read();
    let built = wait_for_voxel_worlds(&mut state.scene.world_mut(), Duration::from_secs(60));
    assert!(built, "the worlds are built");
}

fn soon() -> Instant {
    Instant::now() + Duration::from_millis(60)
}

fn edits(state: &StateArc) -> usize {
    let state = state.read();
    let world = state.scene.world();
    let terrains = world.query::<&VoxelTerrainComponent>();
    terrains.map(|(_, terrain)| terrain.edits.len()).sum()
}

fn heights(state: &StateArc, points: &[DVec3]) -> Vec<f64> {
    // It is built, so this waits for nothing but the reading itself.
    let deadline = Instant::now() + Duration::from_secs(60);
    let answer = read(state, None, points, deadline).expect("the ground");
    let rows = answer["points"].as_array().unwrap();
    rows.iter()
        .map(|row| row["height_m"].as_f64().unwrap())
        .collect()
}

fn read(state: &StateArc, id: Option<&str>, at: &[DVec3], deadline: Instant) -> Result<Value> {
    read_ground(&Level::of(state)?, id, at, deadline)
}

/// A sculpt call in a level that nobody draws.
fn try_sculpt(state: &StateArc, asked: &Sculpt) -> Result<Value> {
    sculpt(&Level::of(state)?, asked, soon())
}

/// A sculpt call while the level's viewport draws.
fn sculpted(state: &StateArc, asked: &Sculpt) -> Value {
    std::thread::scope(|scope| {
        let deadline = Instant::now() + Duration::from_secs(60);
        let call = scope.spawn(move || sculpt(&Level::of(state)?, asked, deadline));
        while !call.is_finished() {
            build(state);
            std::thread::sleep(Duration::from_millis(5));
        }
        call.join().expect("no panic").expect("sculpted")
    })
}

/// Open another, empty level in the editor of `state`.
fn open_another(state: &StateArc) {
    state.write().scene.set_current_scene(None, false);
}

fn asked(tool: &str, points: &[DVec3], radius: f64) -> Sculpt {
    let points = points.iter().map(DVec3::to_array).collect();
    Sculpt::new(tool, points, None, Some(radius), None, None, None, None).expect("a brush")
}

fn error<T>(result: Result<T>) -> String {
    result.err().expect("an error").to_string()
}

#[test]
fn a_call_with_several_points_is_one_undo_step() {
    let (state, ids) = level(1);
    build(&state);
    let mut points = [DVec3::ZERO, DVec3::new(30.0, 0.0, 0.0)];
    let before = heights(&state, &points);
    for (point, height) in points.iter_mut().zip(&before) {
        point.y = *height;
    }

    let answer = sculpted(&state, &asked("dig", &points, 4.0));
    assert_eq!(answer["world_id"], ids[0]);
    assert_eq!(answer["stamps"], 2);
    assert_eq!(answer["ground_is_updated"], true);
    assert!(answer["off_ground"].is_null(), "{answer}");
    assert_eq!(edits(&state), 2);
    for (dug, before) in heights(&state, &points).iter().zip(&before) {
        assert!(before - dug > 2.0, "{before} dug to {dug}");
    }

    assert!(state.write().scene.undo());
    assert_eq!(edits(&state), 0, "one undo takes the whole call back");
    assert!(!state.read().scene.can_undo());
    build(&state);
    assert_eq!(heights(&state, &points), before);
}

#[test]
fn flatten_levels_every_point_to_the_first() {
    let (state, _) = level(1);
    build(&state);
    let mut points = [DVec3::ZERO, DVec3::new(10.0, 0.0, 0.0)];
    // A mound at the second point.
    let mut mound = points[1];
    mound.y = heights(&state, &points)[1] + 2.0;
    sculpted(&state, &asked("build", &[mound], 3.0));
    let before = heights(&state, &points);
    assert!((before[1] - before[0]).abs() > 1.5, "{before:?}");

    points[0].y = before[0];
    let answer = sculpted(&state, &asked("flatten", &points, 9.0));
    assert!(answer["off_ground"].is_null(), "{answer}");
    for height in heights(&state, &points) {
        assert!((height - before[0]).abs() <= 1.0, "{height}, {before:?}");
    }
}

#[test]
fn a_point_past_the_edge_is_refused_and_named() {
    let (state, _) = level(1);
    build(&state);
    let points = [DVec3::ZERO, DVec3::new(1000.0, 0.0, 0.0)];
    let why = error(try_sculpt(&state, &asked("dig", &points, 2.0)));
    assert!(why.contains("points[1]") && why.contains("edge"), "{why}");
    assert_eq!(edits(&state), 0);
}

#[test]
fn a_stamp_in_the_air_is_told() {
    let (state, _) = level(1);
    build(&state);
    let ground = DVec3::Y * heights(&state, &[DVec3::ZERO])[0];
    let points = [ground, ground + DVec3::Y * 40.0];
    let answer = sculpted(&state, &asked("dig", &points, 3.0));
    assert_eq!(answer["off_ground"], json!([1]));
    assert!(answer["note"].as_str().unwrap().contains("in the air"));
}

#[test]
fn stamps_stop_when_the_time_is_up() {
    let (state, _) = level(1);
    build(&state);
    let smooth = asked("smooth", &[DVec3::ZERO, DVec3::X * 9.0], 2.0);
    let why = error(sculpt(&Level::of(&state).unwrap(), &smooth, Instant::now()));
    assert!(why.contains("1 of 2 stamps"), "{why}");
    assert_eq!(edits(&state), 0);
}

#[test]
fn a_call_stops_when_another_level_opens_while_it_waits() {
    let far = || Instant::now() + Duration::from_secs(60);
    let dig = asked("dig", &[DVec3::ZERO], 2.0);
    let preset = VoxelWorldPreset::Moon;
    // Each waits: the world is not built, or somebody sculpts.
    let calls: [&(dyn Fn(&Level) -> Result<Value> + Sync); 3] = [
        &|level| sculpt(level, &dig, far()),
        &|level| read_ground(level, None, &[DVec3::ZERO], far()),
        &|level| run(level, far(), || AddVoxelWorld { preset }),
    ];
    for call in calls {
        let (state, _) = level(1);
        VoxelStroke::begin(&mut state.write());
        let level = Level::of(&state).unwrap();
        let why = std::thread::scope(|scope| {
            let call = scope.spawn(|| call(&level));
            std::thread::sleep(Duration::from_millis(60));
            assert!(!call.is_finished(), "it waits");
            open_another(&state);
            error(call.join().expect("no panic"))
        });
        assert!(why.contains("Another level was opened"), "{why}");
        assert_eq!(edits(&state), 0);
        assert_eq!(terrains(&state.read().scene.world()).len(), 1);
    }

    let (state, _) = level(1);
    state.write().scene.begin_opening(None);
    assert!(error(try_sculpt(&state, &dig)).contains("being loaded"));
}

#[test]
fn a_change_made_before_another_level_opens_is_said_to_be_made() {
    let (state, _) = level(1);
    build(&state);
    let dig = asked("dig", &[DVec3::ZERO], 2.0);
    let level = Level::of(&state).unwrap();
    let answer = std::thread::scope(|scope| {
        let deadline = Instant::now() + Duration::from_secs(60);
        let call = scope.spawn(|| sculpt(&level, &dig, deadline));
        while edits(&state) == 0 && !call.is_finished() {
            std::thread::sleep(Duration::from_millis(5));
        }
        // The edit and its undo step are made under one lock.
        open_another(&state);
        call.join().expect("no panic").expect("sculpted")
    });
    assert_eq!(answer["changed"], true);
    assert_eq!(answer["ground_is_updated"], false);
    let note = answer["note"].as_str().unwrap();
    assert!(note.contains("The change was made"), "{note}");
}

#[test]
fn a_call_over_a_limit_is_refused() {
    let new = |points, radius| {
        Sculpt::new("dig", points, None, Some(radius), None, None, None, None).map(|_| ())
    };
    let most = vec![[0.0; 3]; MAX_POINTS];
    assert!(new(most.clone(), MAX_CALL_RADIUS_M).is_ok());
    let more = vec![[0.0; 3]; MAX_POINTS + 1];
    assert!(error(new(more, 1.0)).contains("at most 256 points"));
    assert!(error(new(most.clone(), 501.0)).contains("at most 500 m"));
    assert!(new(most.clone(), 0.01).is_err());
    assert!(new(most, f64::NAN).is_err());
    assert!(new(Vec::new(), 1.0).is_err());
    assert!(deadline(Some(121.0)).is_err() && deadline(Some(-1.0)).is_err());
    assert!(deadline(Some(0.0)).is_ok() && deadline(None).is_ok());
}

#[test]
fn a_wrong_brush_is_refused() {
    let new = |tool, shape, strength, falloff| {
        let points = vec![[0.0; 3]];
        Sculpt::new(tool, points, None, None, shape, strength, falloff, None).map(|_| ())
    };
    assert!(new("smooth", None, Some(0.05), Some(1.0)).is_ok());
    assert!(error(new("melt", None, None, None)).contains("unknown sculpt tool"));
    assert!(error(new("dig", Some("star"), None, None)).contains("unknown brush shape"));
    assert!(error(new("smooth", None, Some(0.0), None)).contains("strength"));
    assert!(error(new("smooth", None, None, Some(1.5))).contains("falloff"));
}

#[test]
fn a_material_is_asked_for_by_name_or_number() {
    let id = |name: &str| material_id(&[], name);
    assert_eq!(id("stone").unwrap(), material::STONE);
    assert_eq!(id("dark_stone").unwrap(), material::DARK_STONE);
    assert_eq!(id("3").unwrap(), material::STONE);
    assert!(error(id("cheese")).contains("Grass"));
    assert!(id("40").is_err(), "this world has no material of its own");

    let (state, _) = level(1);
    build(&state);
    let paint = asked("paint", &[DVec3::ZERO], 2.0);
    assert!(error(try_sculpt(&state, &paint)).contains("needs a `material`"));
    assert_eq!(edits(&state), 0);
}

#[test]
fn a_missing_world_is_named_clearly() {
    let (state, _) = level(0);
    let dig = asked("dig", &[DVec3::ZERO], 2.0);
    assert!(error(try_sculpt(&state, &dig)).contains("voxel_add_world"));
    let read = |state, id| error(read(state, id, &[DVec3::ZERO], soon()));
    assert!(read(&state, None).contains("no voxel world"));
    assert!(read(&state, Some("nobody")).contains("'nobody'"));

    let (state, ids) = level(2);
    let which = read(&state, None);
    assert!(ids.iter().all(|id| which.contains(id)), "{which}");
}

#[test]
fn a_world_that_is_being_built_is_waited_for_and_said() {
    let (state, _) = level(1);
    let why = error(try_sculpt(&state, &asked("dig", &[DVec3::ZERO], 2.0)));
    assert!(why.contains("still being built"), "{why}");
    assert!(why.contains("Nothing was changed"), "{why}");
    assert_eq!(edits(&state), 0);
    let listed = worlds_json(&state.read().scene.world());
    assert_eq!(listed["worlds"][0]["status"], "building");
    build(&state);
    let listed = worlds_json(&state.read().scene.world());
    assert_eq!(listed["worlds"][0]["status"], "ready");
}

#[test]
fn a_persons_stroke_is_left_alone() {
    let (state, _) = level(1);
    build(&state);
    VoxelStroke::begin(&mut state.write());
    let why = error(try_sculpt(&state, &asked("dig", &[DVec3::ZERO], 2.0)));
    assert!(why.contains("sculpting"), "{why}");
    let preset = VoxelWorldPreset::Moon;
    let why = error(run(&Level::of(&state).unwrap(), soon(), || AddVoxelWorld {
        preset,
    }));
    assert!(why.contains("sculpting"), "{why}");
    assert!(in_progress(&state.read()).is_some());
    assert_eq!(edits(&state), 0);
}

#[test]
fn every_preset_is_found_by_its_id() {
    for wanted in VoxelWorldPreset::ALL {
        let found = preset(VoxelWorldPreset::ALL.into_iter(), &preset_id(wanted)).unwrap();
        assert_eq!(found, wanted);
    }
    assert_eq!(preset_id(VoxelWorldPreset::RedDesert), "red_desert");
    assert!(matches!(sky_object("asteroids"), Ok(SkyObject::Asteroids)));
    assert!(matches!(
        sky_object("moon"),
        Ok(SkyObject::Planet(VoxelWorldPreset::Moon))
    ));
    assert!(error(sky_object("blocks")).contains("asteroids"));
    let listed = voxel_list_presets().unwrap();
    for row in listed["presets"].as_array().unwrap() {
        let text = row["description"].as_str().unwrap();
        assert!(!text.contains("LevelEditor."), "{text} has no words");
    }
}
