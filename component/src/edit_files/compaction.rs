//! Making the edit files smaller, when someone asks for it.
//!
//! A file is only ever appended to ([`edit_file`]), so it keeps the edits that
//! were undone and replaced. [`compact`] writes it again with only what the
//! project's files name, in the same format, and keeps the file as it was
//! beside it. A copy of a level from outside the project (a backup, an older
//! revision) that names edits dropped this way no longer finds them.
//!
//! Nothing here runs by itself.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use engine_fs::virtual_fs;
use helio_voxel_data::{Filed, edit_file};
use serde_json::Value;

/// Added to an edit file's name for the copy made before it is compacted.
pub const BACKUP: &str = "backup";

/// An edit file that compaction makes smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compaction {
    /// Relative to the project.
    pub file: String,
    pub before: u64,
    pub after: u64,
}

impl Compaction {
    pub fn freed(&self) -> u64 {
        self.before - self.after
    }
}

/// Files that name nothing, and are large.
const MEDIA: [&str; 12] = [
    "png", "jpg", "jpeg", "exr", "hdr", "dds", "ktx2", "mesh", "wav", "ogg", "mp3", "mp4",
];

/// What the project's files say about its edit files.
#[derive(Default)]
struct Named {
    /// The lists named, by edit file.
    states: BTreeMap<String, Vec<Filed>>,
    /// Edit file names a file mentions in a way that says nothing about which
    /// list it means: those files are left alone.
    unclear: BTreeSet<String>,
}

/// What [`compact`] would do.
pub fn plan() -> Result<Vec<Compaction>, String> {
    let project = project()?;
    let mut plan = Vec::new();
    for (file, states) in named(&project)? {
        if let Some((before, after)) = smaller(&project.join(&file), &states)? {
            plan.push(Compaction {
                file,
                before: before.len() as u64,
                after: after.len() as u64,
            });
        }
    }
    Ok(plan)
}

/// Compact every edit file of the project that gets smaller by it, each after
/// copying it to `<name>.backup` (which replaces an earlier one). Returns what
/// was done.
pub fn compact() -> Result<Vec<Compaction>, String> {
    compact_with(|path, bytes| virtual_fs::write_file_atomically(path, bytes))
}

fn compact_with<E: std::fmt::Display>(
    write: impl Fn(&Path, &[u8]) -> Result<(), E>,
) -> Result<Vec<Compaction>, String> {
    let project = project()?;
    let _writing = super::writing();
    let mut done = Vec::new();
    for (file, states) in named(&project)? {
        let path = project.join(&file);
        let Some((before, after)) = smaller(&path, &states)? else {
            continue;
        };
        let failed = |e: E| format!("the voxel edits' file {file}: {e}");
        let mut backup = path.clone().into_os_string();
        backup.push(".");
        backup.push(BACKUP);
        // The copy first: until the file is replaced, whole, it is as it was.
        write(Path::new(&backup), &before).map_err(failed)?;
        write(&path, &after).map_err(failed)?;
        done.push(Compaction {
            before: before.len() as u64,
            after: after.len() as u64,
            file,
        });
    }
    Ok(done)
}

fn project() -> Result<PathBuf, String> {
    if !engine_fs::sync_status::store().owns_files() {
        return Err("only the host of a shared project writes its files".into());
    }
    let project = engine_state::get_project_path().ok_or("no project is open")?;
    Ok(PathBuf::from(project))
}

/// The file's bytes and its compacted bytes, when those are fewer.
fn smaller(path: &Path, states: &[Filed]) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
    let failed = |e| format!("the voxel edits' file {}: {e}", path.display());
    if !virtual_fs::exists(path).map_err(failed)? {
        return Ok(None);
    }
    let before = virtual_fs::read_file(path).map_err(failed)?;
    // A file that does not hold what is named is damaged, or not ours to guess
    // at: left as it is.
    let Ok(after) = edit_file::compacted(&before, states) else {
        return Ok(None);
    };
    Ok((after.len() < before.len()).then_some((before, after)))
}

/// Every list the project's files name, by edit file.
fn named(project: &Path) -> Result<BTreeMap<String, Vec<Filed>>, String> {
    let mut found = Named::default();
    let mut edit_files = BTreeSet::new();
    let mut folders = vec![project.to_path_buf()];
    while let Some(folder) = folders.pop() {
        let entries = virtual_fs::list_dir(&folder)
            .map_err(|e| format!("reading {}: {e}", folder.display()))?;
        for entry in entries {
            let path = folder.join(&entry.name);
            if entry.is_dir {
                // Of the editor's own data only saved games can name a level's
                // edits; its logs mention the files without meaning a list.
                let skipped = matches!(entry.name.as_str(), ".git" | "target")
                    || folder.ends_with(".pulsar") && entry.name != "saves";
                if !skipped {
                    folders.push(path);
                }
                continue;
            }
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if extension == edit_file::EXTENSION {
                edit_files.insert(entry.name.clone());
            } else if extension != BACKUP && !MEDIA.contains(&extension) {
                let bytes = virtual_fs::read_file(&path)
                    .map_err(|e| format!("reading {}: {e}", path.display()))?;
                found.read(&bytes);
            }
        }
    }
    found
        .states
        .retain(|file, _| !found.unclear.contains(name_of(file)));
    // The level saved last is not known: the longest list ends the file.
    for states in found.states.values_mut() {
        states.sort_by_key(|state| (state.edits, state.hash));
        states.dedup();
    }
    Ok(found.states)
}

fn name_of(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

impl Named {
    /// Take what the file of `bytes` names.
    fn read(&mut self, bytes: &[u8]) {
        let mentioned = mentioned(bytes);
        if mentioned.is_empty() {
            return;
        }
        let mut states = Vec::new();
        if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
            collect(&value, &mut states);
        }
        for name in mentioned {
            if !states.iter().any(|state| name_of(&state.file) == name) {
                self.unclear.insert(name);
            }
        }
        for state in states {
            self.states
                .entry(state.file.clone())
                .or_default()
                .push(state);
        }
    }
}

/// The edit file names `bytes` mention.
fn mentioned(bytes: &[u8]) -> BTreeSet<String> {
    let suffix = format!(".{}", edit_file::EXTENSION);
    let suffix = suffix.as_bytes();
    let ends_name = |b: &u8| matches!(b, b'"' | b'\'' | b'/' | b'\\' | b'\n' | 0);
    let mut names = BTreeSet::new();
    for (at, window) in bytes.windows(suffix.len()).enumerate() {
        if window == suffix {
            let start = bytes[..at].iter().rposition(ends_name).map_or(0, |i| i + 1);
            let name = String::from_utf8_lossy(&bytes[start..at + suffix.len()]);
            names.insert(name.into_owned());
        }
    }
    names
}

fn collect(value: &Value, states: &mut Vec<Filed>) {
    if let Ok(state) = serde_json::from_value::<Filed>(value.clone()) {
        if state.file.ends_with(edit_file::EXTENSION) {
            states.push(state);
            return;
        }
    }
    match value {
        Value::Object(map) => map.values().for_each(|v| collect(v, states)),
        Value::Array(list) => list.iter().for_each(|v| collect(v, states)),
        _ => {}
    }
}

#[cfg(test)]
mod tests;
