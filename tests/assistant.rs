//! The assistant's voxel tools in an open level, called as the editor's MCP
//! server calls them: through the level editor's tool entry point.

#![expect(clippy::disallowed_methods)]

// The plugin as the editor links it: its root, with every registration.
use voxel_plugin as _;
// The kinds a voxel world composes register through their roots.
use fog_plugin as _;
use foliage_plugin as _;
use lights_plugin as _;
use post_plugin as _;
use sky_plugin as _;
use water_plugin as _;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use ui_level_editor::LevelEditorState;
use ui_level_editor::ai_tools::{StateArc, execute_ai_tool};

struct OpenLevel {
    state: StateArc,
    file: PathBuf,
    _folder: tempfile::TempDir,
}

impl OpenLevel {
    fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("voxels.level");
        std::fs::write(&file, "{}").unwrap();
        let state = Arc::new(parking_lot::RwLock::new(LevelEditorState::new()));
        state.write().scene.current_scene = Some(file.clone());
        ui_level_editor::ai_sessions::register_editor(&state);
        Self {
            state,
            file,
            _folder: folder,
        }
    }

    fn call(&self, tool: &str, args: Value) -> Value {
        execute_ai_tool(&self.file, tool, args).unwrap_or_else(|why| panic!("{tool}: {why}"))
    }

    /// How many voxel worlds and asteroid fields the level has.
    fn counts(&self) -> (usize, usize) {
        let listed = self.call("voxel_list_worlds", json!({}));
        let count = |key: &str| listed[key].as_array().unwrap().len();
        (count("worlds"), count("asteroid_fields"))
    }

    fn undo(&self) {
        assert!(self.state.write().scene.undo());
    }

    /// Build the level's worlds, as its viewport does.
    fn build(&self) {
        let state = self.state.read();
        let built = voxel_component::runtime::wait_for_voxel_worlds(
            &mut state.scene.world_mut(),
            Duration::from_secs(120),
        );
        assert!(built, "the worlds are built");
    }
}

impl Drop for OpenLevel {
    fn drop(&mut self) {
        ui_level_editor::ai_sessions::unregister_editor(&self.state);
    }
}

#[test]
fn a_world_is_added_read_sculpted_and_taken_back() {
    let level = OpenLevel::new();
    let added = level.call("voxel_add_world", json!({ "preset": "blocks" }));
    assert_eq!(added["changed"], true);
    let world = added["world_id"].as_str().unwrap();
    let listed = level.call("voxel_list_worlds", json!({}));
    assert_eq!(listed["worlds"][0]["world_id"], world);
    assert_eq!(listed["worlds"][0]["status"], "building");

    level.build();
    let read = level.call(
        "voxel_read_ground",
        json!({ "points": [[0.0, 0.0, 0.0]], "world_id": world }),
    );
    let ground = &read["points"][0]["ground"];
    assert!(ground.is_array(), "{read}");
    // Nothing draws this level, so do not wait for the ground to show it.
    let dug = level.call(
        "voxel_sculpt",
        json!({ "tool": "dig", "points": [ground], "radius": 3.0, "timeout_seconds": 0.0 }),
    );
    assert_eq!(dug["changed"], true, "{dug}");
    let edits = || level.call("voxel_list_worlds", json!({}))["worlds"][0]["edits"].clone();
    assert_eq!(edits(), 1);

    level.undo();
    assert_eq!((edits(), level.counts()), (json!(0), (1, 0)));
    level.undo();
    assert_eq!(level.counts(), (0, 0), "the world is one step too");
    assert!(!level.state.read().scene.can_undo());
}

#[test]
fn a_planet_and_asteroids_are_added_beside_a_world() {
    let level = OpenLevel::new();
    level.call("voxel_add_world", json!({ "preset": "moon" }));
    let ice = level.call("voxel_add_to_sky", json!({ "preset": "ice" }));
    assert!(ice["world_id"].is_string(), "{ice}");
    assert_eq!(level.counts(), (2, 0));
    let field = level.call("voxel_add_to_sky", json!({ "preset": "asteroids" }));
    assert!(field["object_id"].is_string(), "{field}");
    assert_eq!(level.counts(), (2, 1));

    level.undo();
    assert_eq!(level.counts(), (2, 0));
    level.undo();
    assert_eq!(level.counts(), (1, 0));
    level.undo();
    assert_eq!(level.counts(), (0, 0));
}
