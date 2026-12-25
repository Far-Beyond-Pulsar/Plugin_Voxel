//! A sculpt stroke's undo step: the edits it appended to each terrain's
//! edit journal (a plugin undo step, `ui_level_editor::extend::ExtensionUndo`).
//! Undo takes those edits out by name, so the ones others made since stay.

use ui_level_editor::extend::ExtensionUndo;
use ui_level_editor::scene_edit::ObjectId;
use ui_level_editor::state::SceneDomain;

#[derive(Clone, Debug)]
pub struct VoxelEditJournal {
    pub(crate) entries: Vec<VoxelEditJournalEntry>,
}

#[derive(Clone, Debug)]
pub(crate) struct VoxelEditJournalEntry {
    /// The terrain's object, for scoping the history entry.
    pub(crate) id: ObjectId,
    /// The terrain component instance itself (Pulsar-Native#1035).
    pub(crate) instance: engine_backend::scene::attachments::ComponentInstanceId,
    pub(crate) edits: Vec<voxel_component::data::VoxelBrushEdit>,
    /// Their names while they are in the journal.
    pub(crate) keys: Vec<voxel_component::data::EditKey>,
}

impl VoxelEditJournal {
    /// The terrains' objects.
    pub fn ids(&self) -> Vec<ObjectId> {
        self.entries.iter().map(|entry| entry.id.clone()).collect()
    }

    /// Remove the stroke's edits (`redo`: append them again), through the
    /// terrain component's edit journal.
    fn apply(&mut self, scene: &mut SceneDomain, redo: bool) -> bool {
        let mut world = scene.world_mut();
        for entry in &mut self.entries {
            let Some(entity) =
                engine_backend::scene::attachments::instance_by_id(&world, entry.instance)
            else {
                return false;
            };
            let Some(mut terrain) = world.get_mut::<voxel_component::VoxelTerrainComponent>(entity)
            else {
                return false;
            };
            if redo {
                let before = terrain.edits.len();
                terrain
                    .edits
                    .extend(voxel_component::author(), entry.edits.iter().copied());
                entry.keys = terrain.edits.keys_from(before);
            } else if !terrain.edits.remove(&entry.keys) {
                return false;
            }
            terrain.source_revision = terrain.source_revision.wrapping_add(1);
        }
        true
    }
}

impl ExtensionUndo for VoxelEditJournal {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.Sculpt").to_string()
    }
    fn undo(&mut self, scene: &mut SceneDomain) -> bool {
        self.apply(scene, false)
    }
    fn redo(&mut self, scene: &mut SceneDomain) -> bool {
        self.apply(scene, true)
    }
}
