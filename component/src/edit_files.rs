//! The files a level's voxel edits are in (`helio_voxel_data::edit_file`):
//! beside the level, one for each terrain and each size it had.
//!
//! A level save ([`write`]) appends the edits made since the last one and
//! leaves the level naming them (`VoxelEditJournal::file`), so what a save
//! costs is what was edited, not what the level holds. A loaded journal is
//! read ([`read`]) by the builder of its terrain's world.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use engine_fs::virtual_fs;
use helio_voxel_data::{Filed, VoxelEditJournal, edit_file};
use pulsar_scene_model::attachments::ComponentInstanceId;

pub mod compaction;

/// Held while an edit file is written, so that a compaction never replaces a
/// file a save is appending to.
fn writing() -> MutexGuard<'static, ()> {
    static WRITING: Mutex<()> = Mutex::new(());
    WRITING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A project-relative file's path.
fn path_of(file: &str) -> Result<PathBuf, String> {
    let project = engine_state::get_project_path().ok_or("no project is open")?;
    Ok(Path::new(&project).join(file))
}

/// Read `edits`' unread edits from their file.
pub fn read(edits: &mut VoxelEditJournal) -> Result<(), String> {
    let Some(filed) = edits.filed().filter(|_| edits.unread() > 0) else {
        return Ok(());
    };
    let path = path_of(&filed.file)?;
    let bytes = virtual_fs::read_file(&path)
        .map_err(|e| format!("the voxel edits' file {}: {e}", filed.file))?;
    edits.read(&bytes)
}

/// Write the edits of terrain `instance` into its files beside `level`:
/// what to tell its journal (`VoxelEditJournal::file`), by grid. Empty when
/// they hold them all, or the level is not in the project (it lists them
/// itself then).
pub fn write(
    edits: &VoxelEditJournal,
    instance: ComponentInstanceId,
    level: &Path,
) -> Result<Vec<(u64, Filed)>, String> {
    let project = engine_state::get_project_path().ok_or("no project is open")?;
    let Ok(level) = level.strip_prefix(&project) else {
        return Ok(Vec::new());
    };
    let _writing = writing();
    let mut written = Vec::new();
    for part in edits.parts().filter(|part| !part.is_empty()) {
        let name = format!("{instance}-{:016x}.{}", part.grid(), edit_file::EXTENSION);
        // `with_extension` drops the level's: `city.level`, `city.<name>`.
        let file = level.with_extension(name);
        let file = file.to_string_lossy().replace('\\', "/");
        let here = part.filed().is_some_and(|filed| filed.file == file);
        if here && part.unfiled() == 0 {
            continue;
        }
        let mut part = part.clone();
        read(&mut part)?;
        let path = path_of(&file)?;
        let failed = |e| format!("the voxel edits' file {file}: {e}");
        let held = match virtual_fs::exists(&path).map_err(failed)? {
            true => Some(virtual_fs::read_file(&path).map_err(failed)?),
            false => None,
        };
        let records = part.records(held.as_deref())?;
        match held {
            Some(_) if records.is_empty() => Ok(()),
            Some(_) => virtual_fs::append_file(&path, &records),
            None => virtual_fs::write_file_atomically(&path, &records),
        }
        .map_err(failed)?;
        written.push((part.grid(), part.filed_in(file)));
    }
    Ok(written)
}
