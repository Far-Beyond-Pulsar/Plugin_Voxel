//! What a level save does first for the voxel worlds (a save hook,
//! `ui_level_editor::extend::SaveHook`): the edits made since the last one go
//! to the terrains' files beside the level
//! ([`voxel_component::edit_files`]), off the scene lock but for the moment
//! each is recorded.

use std::path::Path;

use engine_backend::scene::{SharedScene, attachments};
use voxel_component::VoxelTerrainComponent;

/// Write every terrain's new edits into its files beside `level`. Edits that
/// cannot be written stay listed in the level. One machine writes a shared
/// project's files: a participant's level lists its edits until the host's
/// save.
pub fn write_edits(scene: &SharedScene, level: &Path) {
    profiling::profile_scope!("level_editor::save::write_voxel_edits");
    if !engine_fs::sync_status::store().owns_files() {
        return;
    }
    let terrains: Vec<_> = {
        let scene = scene.read();
        scene
            .world
            .query::<&VoxelTerrainComponent>()
            .filter_map(|(entity, terrain)| {
                let meta = attachments::meta(&scene.world, entity)?;
                Some((entity, meta.id, terrain.edits.clone()))
            })
            .collect()
    };
    for (entity, instance, edits) in terrains {
        let written = match voxel_component::edit_files::write(&edits, instance, level) {
            Ok(written) if written.is_empty() => continue,
            Ok(written) => written,
            Err(error) => {
                tracing::warn!("Voxel edits stay in the level: {error}");
                continue;
            }
        };
        let mut scene = scene.write();
        if let Some(mut terrain) = scene.world.get_mut::<VoxelTerrainComponent>(entity) {
            for (grid, filed) in written {
                // Another history since (an undo past it): listed, still.
                terrain.edits.file(grid, filed);
            }
        }
    }
}
