#![cfg_attr(test, expect(clippy::disallowed_methods))]

use super::*;
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape, VoxelEditJournal};

const GRID: u64 = 7;
const FILE: &str = "scene/city.level.terrain.voxeledits";

fn edit(x: f64) -> VoxelBrushEdit {
    VoxelBrushEdit {
        center: [x, 0.0, 0.0],
        radius: 1.0,
        shape: VoxelBrushShape::Sphere,
        op: VoxelBrushOp::Remove,
        material: 0,
        height: 0.0,
    }
}

/// Save the list of edits at `x` to the project's edit file, as a level save
/// does, and give the journal the level would hold.
fn save(project: &Path, x: &[f64]) -> VoxelEditJournal {
    let path = project.join(FILE);
    let mut journal = VoxelEditJournal::default();
    journal.on_grid(GRID);
    journal.extend(0, x.iter().map(|&x| edit(x)));
    let held = std::fs::read(&path).ok();
    let mut bytes = held.clone().unwrap_or_default();
    bytes.extend(journal.records(held.as_deref()).unwrap());
    std::fs::write(&path, bytes).unwrap();
    assert!(journal.file(GRID, journal.filed_in(FILE.to_owned())));
    journal
}

fn level(project: &Path, name: &str, journal: &VoxelEditJournal) {
    let level = serde_json::json!({"objects": [{"components": [{"data": {"edits": journal}}]}]});
    std::fs::write(project.join("scene").join(name), level.to_string()).unwrap();
}

/// The edits a level with `journal` finds in the file.
fn loaded(project: &Path, journal: &VoxelEditJournal) -> usize {
    let mut journal: VoxelEditJournal =
        serde_json::from_value(serde_json::to_value(journal).unwrap()).unwrap();
    journal
        .read(&std::fs::read(project.join(FILE)).unwrap())
        .unwrap();
    assert_eq!(journal.unread(), 0);
    journal.len()
}

#[test]
fn compaction_keeps_what_the_project_names_and_a_copy_of_the_rest() {
    let folder = tempfile::tempdir().unwrap();
    let project = folder.path();
    std::fs::create_dir(project.join("scene")).unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.display().to_string());

    save(project, &[1.0, 2.0, 3.0]);
    let kept = save(project, &[1.0, 4.0, 5.0, 6.0]);
    let now = save(project, &[1.0, 7.0]);
    level(project, "city.level", &now);
    level(project, "old_city.level", &kept);
    let before = std::fs::read(project.join(FILE)).unwrap();

    // A file that mentions the edit file without saying which edits: nothing
    // is dropped.
    std::fs::write(project.join("notes.txt"), "city.level.terrain.voxeledits").unwrap();
    assert_eq!(plan().unwrap(), Vec::new());
    std::fs::remove_file(project.join("notes.txt")).unwrap();

    let planned = plan().unwrap();
    assert_eq!(planned.len(), 1);
    assert!(planned[0].freed() > 0);
    assert_eq!(std::fs::read(project.join(FILE)).unwrap(), before);

    // Stopped after the copy, before the file is replaced: nothing is lost,
    // and it can be done again.
    let writes = std::cell::Cell::new(0);
    let stopped = compact_with(|path, bytes| {
        writes.set(writes.get() + 1);
        if writes.get() == 2 {
            std::fs::write(path.with_extension("partial"), &bytes[..bytes.len() / 2]).unwrap();
            return Err("stopped".to_owned());
        }
        std::fs::write(path, bytes).map_err(|e| e.to_string())
    });
    assert!(stopped.is_err());
    assert_eq!(std::fs::read(project.join(FILE)).unwrap(), before);
    assert_eq!(loaded(project, &now), 2);

    assert_eq!(compact().unwrap(), planned);
    assert_eq!(loaded(project, &now), 2);
    assert_eq!(loaded(project, &kept), 4);
    let backup = project.join(format!("{FILE}.{BACKUP}"));
    assert_eq!(std::fs::read(backup).unwrap(), before);
    assert_eq!(plan().unwrap(), Vec::new());

    // The next save goes on in the compacted file.
    let next = save(project, &[1.0, 7.0, 8.0]);
    assert_eq!(loaded(project, &next), 3);
}
