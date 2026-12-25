//! Adding a ready-made voxel world (`voxel_component::presets`): its
//! terrain, sky, sun, haze, ground cover, wind and look, taking over the
//! level's own. One undo step (a plugin command,
//! `ui_level_editor::extend::ExtensionCommand`); selects the terrain and
//! moves the camera over its ground. [`AddToSky`] adds a planet or a field
//! of asteroids to the worlds there are instead.

use engine_backend::scene::EditorCamera;
use pulsar_scenedb::World;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::CommandResult;
use ui_level_editor::extend::ExtensionCommand;
use ui_level_editor::scene_edit::LevelEditorCameraState;
use voxel_component::presets::VoxelWorldPreset;

pub struct AddVoxelWorld {
    pub preset: VoxelWorldPreset,
}

impl ExtensionCommand for AddVoxelWorld {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.AddVoxelWorld").to_string()
    }

    fn scope(&self, world: &World) -> Vec<String> {
        voxel_component::presets::objects_changed_by(world)
    }

    fn apply(self: Box<Self>, state: &mut LevelEditorState) -> CommandResult {
        let setup =
            voxel_component::presets::add_voxel_world(&mut state.scene.world_mut(), self.preset);
        let setup = match setup {
            Ok(setup) => setup,
            Err(error) => {
                tracing::error!("Could not add the voxel world: {error}");
                return CommandResult::noop("The voxel world could not be added");
            }
        };
        state.scene.select_object(Some(setup.object.clone()));
        state.scene.pending_selection_sync = true;
        state.editor.camera_request = setup.camera.map(camera_state);
        state.scene.bump_revision(true);
        let mut ids = vec![setup.object];
        for id in setup.added.into_iter().chain(setup.changed) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        CommandResult::ok(ids)
    }

    fn describe(&self) -> String {
        format!("AddVoxelWorld({:?})", self.preset)
    }
}

/// What [`AddToSky`] adds.
#[derive(Clone, Copy, Debug)]
pub enum SkyObject {
    /// A ready-made planet (`voxel_component::presets::add_planet`).
    Planet(VoxelWorldPreset),
    /// A field of rocks (`voxel_component::presets::add_asteroid_field`).
    Asteroids,
}

/// Adding a planet or an asteroid field beside the level's worlds: one undo
/// step; selects it and leaves the camera where it is, which has it in its
/// sky. A field in a level with no world brings its own camera.
pub struct AddToSky(pub SkyObject);

impl ExtensionCommand for AddToSky {
    fn label(&self) -> String {
        match self.0 {
            SkyObject::Planet(_) => rust_i18n::t!("LevelEditor.Undo.AddPlanet"),
            SkyObject::Asteroids => rust_i18n::t!("LevelEditor.Undo.AddAsteroids"),
        }
        .to_string()
    }

    fn scope(&self, _: &World) -> Vec<String> {
        Vec::new()
    }

    fn apply(self: Box<Self>, state: &mut LevelEditorState) -> CommandResult {
        let setup = {
            let world = &mut state.scene.world_mut();
            match self.0 {
                SkyObject::Planet(preset) => voxel_component::presets::add_planet(world, preset),
                SkyObject::Asteroids => voxel_component::presets::add_asteroid_field(world),
            }
        };
        let setup = match setup {
            Ok(setup) => setup,
            Err(error) => {
                tracing::error!("Could not add {:?}: {error}", self.0);
                return CommandResult::noop("It could not be added");
            }
        };
        state.scene.select_object(Some(setup.object));
        state.scene.pending_selection_sync = true;
        if let Some(camera) = setup.camera {
            state.editor.camera_request = Some(camera_state(camera));
        }
        state.scene.bump_revision(true);
        CommandResult::ok(setup.added)
    }

    fn describe(&self) -> String {
        format!("AddToSky({:?})", self.0)
    }
}

fn camera_state(camera: EditorCamera) -> LevelEditorCameraState {
    LevelEditorCameraState {
        position: camera.position,
        yaw: camera.yaw,
        pitch: camera.pitch,
    }
}
