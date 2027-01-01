//! The ordered edits of a voxel world.
//!
//! What a level saves of them is where they are: in its edit file
//! ([`crate::edit_file`]) up to a place, and past it one by one, each under
//! a key of its own. Shared editing sends a component's fields as they
//! change, so a stroke travels as its own few records, two people's strokes
//! at the same time both arrive, and every copy orders them the same.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::brush::{VoxelBrushEdit, VoxelBrushShape};
use crate::edit_file::{self, Filed};

mod entries;

pub use entries::{Entries, MAX_ENTRIES_BYTES};

/// Edits per shared chunk of a [`VoxelEditJournal`].
const JOURNAL_CHUNK: usize = 1024;

/// An edit's name in its journal: its order, then who made it (0: not
/// known), so edits made at once by two people have two names and one order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EditKey {
    order: u32,
    author: u32,
}

impl EditKey {
    /// Who made the edit; 0: not known.
    pub fn author(self) -> u32 {
        self.author
    }
    fn after(last: Option<Self>, unread: usize, author: u32) -> Self {
        Self {
            order: last.map_or(unread as u32, |k| k.order.saturating_add(1)),
            author,
        }
    }
    fn parse(text: &str) -> Option<Self> {
        let (order, author) = text.split_at_checked(8)?;
        Some(Self {
            order: u32::from_str_radix(order, 16).ok()?,
            author: u32::from_str_radix(author, 16).ok()?,
        })
    }
}

impl Serialize for EditKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for EditKey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Self::parse(&text)
            .ok_or_else(|| serde::de::Error::custom(format!("not a voxel edit's name: {text}")))
    }
}

impl std::fmt::Display for EditKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:08x}{:08x}", self.order, self.author)
    }
}

#[derive(Clone, Copy)]
struct Entry {
    key: EditKey,
    edit: VoxelBrushEdit,
    /// Hash of the journal up to this edit.
    hash: u64,
}

/// The ordered edit journal of a voxel world.
///
/// Copies share structure (edits live in shared chunks), and every edit
/// records a hash of the journal up to it, so the scene projection can hand
/// the journal to renderers every frame and they can tell in O(1) whether
/// it changed or only grew.
///
/// Edits belong to the grid their positions are on: `grid` is its
/// fingerprint (form, size and voxel size; 0 before any). They stay when the
/// ground under them changes (another seed, layer or setting). A terrain
/// whose grid changes sets them aside and shows those it has for the new one,
/// none at first ([`Self::on_grid`]): changing back finds them again.
///
/// A level keeps the edits it saw saved in a file beside it
/// ([`Self::filed`]) and lists only those made since. A journal just loaded
/// has not read its file: it knows how many edits are in it and their hash
/// ([`Self::unread`]), which is all it needs to be compared and to grow, and
/// takes them with [`Self::read`].
///
/// Serialized as `{"grid": .., "filed": .., "edits": {key: record},
/// "aside": [..]}`. A plain list of edits loads too.
#[derive(Clone, Default)]
pub struct VoxelEditJournal {
    filed: Option<Arc<Filed>>,
    /// Edits not listed: all those filed, until the file is read.
    unread: usize,
    /// The edits after the unread ones.
    chunks: Vec<Arc<Vec<Entry>>>,
    /// Every edit, the unread included.
    len: usize,
    grid: u64,
    /// The edits of the other grids the terrain had (each with some, none
    /// with edits set aside of its own).
    aside: Arc<Vec<VoxelEditJournal>>,
    /// How many edits of each author no file has, on every grid
    /// ([`Self::counts`]). Says nothing in a journal set aside.
    counts: Arc<BTreeMap<u32, u32>>,
    /// The sum of the hashes of the edits on this grid that no file has and
    /// nobody is known to have made ([`Self::brought`]).
    unnamed: u64,
    /// How many those are.
    nameless: usize,
    /// The block names the listed edits use ([`VoxelBrushEdit::block_name`]),
    /// each with the first edit that does, in the order of those.
    names: Arc<Vec<(EditKey, u32)>>,
    /// Who writes here ([`Self::write`]), on this grid. Never saved: whoever
    /// loads the journal is somebody else.
    writer: Option<u32>,
}

/// FNV-1a over an edit, continuing `seed`.
pub(crate) fn edit_hash(seed: u64, edit: &VoxelBrushEdit) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for byte in v.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    };
    for c in edit.center {
        eat(c.to_bits());
    }
    eat(edit.radius.to_bits());
    eat(match edit.shape {
        VoxelBrushShape::Sphere => 0,
        VoxelBrushShape::Cube => 1,
        VoxelBrushShape::Tilted { up } => {
            // The turn is part of the shape.
            2 | u64::from(up[0] as u16) << 8 | u64::from(up[1] as u16) << 24
        }
    });
    eat(edit.op as u64);
    eat(u64::from(edit.material));
    // Boxes only: cubes and balls keep the hashes they always had.
    if edit.height != 0.0 {
        eat(edit.height.to_bits());
    }
    h
}

impl VoxelEditJournal {
    /// Every edit, the unread included.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The edits in the level's edit file (the journal's first).
    pub fn filed(&self) -> Option<&Filed> {
        self.filed.as_deref()
    }
    /// Edits in the file and not read from it yet (none of them listed).
    pub fn unread(&self) -> usize {
        self.unread
    }
    /// Edits the level itself lists: those not in its file.
    pub fn unfiled(&self) -> usize {
        self.len - self.filed.as_ref().map_or(0, |f| f.edits)
    }
    fn entry(&self, index: usize) -> Option<&Entry> {
        let i = index.checked_sub(self.unread)?;
        self.chunks.get(i / JOURNAL_CHUNK)?.get(i % JOURNAL_CHUNK)
    }
    /// Entries from `start` on (from its chunk, not by walking the ones
    /// before). `start` must not be among the unread.
    fn entries(&self, start: usize) -> impl Iterator<Item = &Entry> + Clone {
        let i = start
            .checked_sub(self.unread)
            .expect("unread edits are not listed");
        self.chunks
            .iter()
            .skip(i / JOURNAL_CHUNK)
            .flat_map(|chunk| chunk.iter())
            .skip(i % JOURNAL_CHUNK)
    }
    /// Edit `index`, when it is listed (read).
    pub fn get(&self, index: usize) -> Option<&VoxelBrushEdit> {
        self.entry(index).map(|e| &e.edit)
    }
    /// Edits from `start` on, which must not be among the unread.
    pub fn iter_from(&self, start: usize) -> impl Iterator<Item = &VoxelBrushEdit> {
        self.entries(start).map(|e| &e.edit)
    }
    /// The newest edit's name, when one is listed.
    pub fn last_key(&self) -> Option<EditKey> {
        self.chunks.last()?.last().map(|e| e.key)
    }
    /// The edits after the one named `since`, with their names, the newest
    /// first.
    pub fn since(
        &self,
        since: Option<EditKey>,
    ) -> impl Iterator<Item = (EditKey, VoxelBrushEdit)> + '_ {
        let newest = self.chunks.iter().rev().flat_map(|c| c.iter().rev());
        newest
            .take_while(move |e| Some(e.key) > since)
            .map(|e| (e.key, e.edit))
    }
    /// Whether the journal has `edit` under the name `key`.
    pub fn has(&self, key: EditKey, edit: &VoxelBrushEdit) -> bool {
        self.find(key).and_then(|at| self.get(at)) == Some(edit)
    }
    /// The edits that `before`, an earlier state of the journal, does not have,
    /// in order, wherever they came in.
    pub fn new_since(&self, before: &Self) -> Vec<(EditKey, VoxelBrushEdit)> {
        let alike = self.common(before).unwrap_or(self.len);
        let after = self.entries(alike).map(|e| (e.key, e.edit));
        after
            .filter(|(key, edit)| !before.has(*key, edit))
            .collect()
    }
    /// The names of the edits from `start` on ([`Self::remove`]).
    pub fn keys_from(&self, start: usize) -> Vec<EditKey> {
        self.entries(start).map(|e| e.key).collect()
    }
    /// Which edit is named `key`, when it is listed.
    pub fn find(&self, key: EditKey) -> Option<usize> {
        // Keys go up.
        let (mut low, mut high) = (self.unread, self.len);
        while low < high {
            let n = low + (high - low) / 2;
            match self.entry(n)?.key.cmp(&key) {
                std::cmp::Ordering::Less => low = n + 1,
                std::cmp::Ordering::Equal => return Some(n),
                std::cmp::Ordering::Greater => high = n,
            }
        }
        None
    }
    /// Which edit is named `key`, also when it is not read yet.
    pub fn place(&self, key: EditKey) -> Option<usize> {
        // As [`Self::read`] names them.
        let unread = key.author == 0 && (key.order as usize) < self.unread;
        match unread {
            true => Some(key.order as usize),
            false => self.find(key),
        }
    }
    /// The name of edit `index`, when it is listed.
    pub fn key(&self, index: usize) -> Option<EditKey> {
        self.entry(index).map(|e| e.key)
    }
    /// Hash of the first `count` edits (0 for none), for counts from the
    /// unread on.
    pub fn prefix_hash(&self, count: usize) -> Option<u64> {
        match count.checked_sub(self.unread)? {
            0 if self.unread > 0 => self.filed().map(|f| f.hash),
            0 => Some(0),
            _ => self.entry(count - 1).map(|e| e.hash),
        }
    }
    fn hash(&self) -> u64 {
        self.prefix_hash(self.len)
            .expect("the journal's own length")
    }
    fn put(&mut self, key: EditKey, edit: VoxelBrushEdit) {
        let hash = edit_hash(self.hash(), &edit);
        if (self.len - self.unread).is_multiple_of(JOURNAL_CHUNK) {
            self.chunks
                .push(Arc::new(Vec::with_capacity(JOURNAL_CHUNK)));
        }
        // Copies only this chunk when another journal still shares it.
        let chunk = Arc::make_mut(self.chunks.last_mut().expect("pushed above"));
        chunk.push(Entry { key, edit, hash });
        self.len += 1;
        self.name(key, &edit);
        self.tally(key, &edit, true);
    }
    /// `edit` comes after all others: note the name it uses first.
    fn name(&mut self, key: EditKey, edit: &VoxelBrushEdit) {
        let Some(name) = edit.block_name() else {
            return;
        };
        if !self.names.iter().any(|(_, known)| *known == name) {
            Arc::make_mut(&mut self.names).push((key, name));
        }
    }
    /// The block names the edits use, in the order they first do, each with
    /// that edit's name. Those of unread edits are missing.
    pub fn block_names(&self) -> &[(EditKey, u32)] {
        &self.names
    }
    /// Add `author`'s edit after all others.
    pub fn push(&mut self, author: u32, edit: VoxelBrushEdit) {
        let last = self.len.checked_sub(1).and_then(|i| self.entry(i));
        let key = EditKey::after(last.map(|e| e.key), self.unread, author);
        self.put(key, edit);
    }
    /// Add `author`'s edits after all others.
    pub fn extend(&mut self, author: u32, edits: impl IntoIterator<Item = VoxelBrushEdit>) {
        edits.into_iter().for_each(|edit| self.push(author, edit));
    }
    /// Remove the newest edit (never an unread one).
    pub fn pop(&mut self) -> Option<VoxelBrushEdit> {
        let chunk = self.chunks.last_mut()?;
        let entry = Arc::make_mut(chunk).pop()?;
        if chunk.is_empty() {
            self.chunks.pop();
        }
        self.len -= 1;
        if self.names.last().is_some_and(|(key, _)| *key == entry.key) {
            Arc::make_mut(&mut self.names).pop();
        }
        // The file has the edits before it, too.
        if self.filed().is_none_or(|f| f.edits <= self.len) {
            self.tally(entry.key, &entry.edit, false);
        } else {
            let file = self.filed().expect("just seen").file.clone();
            let (edits, hash) = (self.len, self.hash());
            self.filed = (edits > 0).then(|| Arc::new(Filed { file, edits, hash }));
        }
        Some(entry.edit)
    }
    /// Remove the edits named `keys` (in their order), wherever others have
    /// come since. Returns false, and changes nothing, unless all are listed.
    pub fn remove(&mut self, keys: &[EditKey]) -> bool {
        let Some(first) = keys.first() else {
            return true;
        };
        // From the end: what is undone is seldom far from it.
        let (mut at, mut after) = (self.len, Vec::new());
        while at > self.unread {
            at -= 1;
            let entry = *self.entry(at).expect("listed");
            after.push(entry);
            if entry.key == *first {
                break;
            }
        }
        after.reverse();
        let held = after.iter().filter(|e| keys.contains(&e.key)).count();
        if held != keys.len() {
            return false;
        }
        while self.len > at {
            self.pop();
        }
        for entry in after.iter().filter(|e| !keys.contains(&e.key)) {
            self.put(entry.key, entry.edit);
        }
        true
    }
    /// Whether `prefix` is this journal's beginning (O(1), by hash; a
    /// journal that has not read its file does not know its beginnings).
    pub fn starts_with(&self, prefix: &VoxelEditJournal) -> bool {
        prefix.grid == self.grid
            && prefix.len <= self.len
            && self.prefix_hash(prefix.len) == Some(prefix.hash())
    }
    /// How many edits this journal and `other` begin with alike, as far as
    /// both have read them; `None` when they do not even share those one of
    /// them has not read.
    pub fn common(&self, other: &VoxelEditJournal) -> Option<usize> {
        let alike = |n: usize| self.prefix_hash(n) == other.prefix_hash(n);
        let (mut low, high) = (self.unread.max(other.unread), self.len.min(other.len));
        if self.grid != other.grid || low > high || !alike(low) {
            return None;
        }
        // Hashes go on from each other: once apart, apart.
        let mut apart = high + 1;
        while apart - low > 1 {
            let n = low + (apart - low) / 2;
            if alike(n) {
                low = n;
            } else {
                apart = n;
            }
        }
        Some(low)
    }

    /// List `read` (the edits of the file) before the listed ones.
    fn list(&mut self, read: impl Iterator<Item = Entry>) {
        let since: Vec<Entry> = self.entries(self.unread).copied().collect();
        let all: Vec<Entry> = read.chain(since).collect();
        self.names = Arc::default();
        for entry in &all {
            self.name(entry.key, &entry.edit);
        }
        self.unread = 0;
        self.len = all.len();
        self.chunks = all
            .chunks(JOURNAL_CHUNK)
            .map(|chunk| {
                let mut shared = Vec::with_capacity(JOURNAL_CHUNK);
                shared.extend_from_slice(chunk);
                Arc::new(shared)
            })
            .collect();
    }
    /// Read the unread edits from their file's `bytes`: the journal is the
    /// same, and lists them.
    pub fn read(&mut self, bytes: &[u8]) -> Result<(), String> {
        let Some(filed) = self.filed.clone().filter(|_| self.unread > 0) else {
            return Ok(());
        };
        let read = edit_file::read(bytes, self.grid, &filed)?;
        self.list(read.into_iter().enumerate().map(|(at, (edit, hash))| {
            let key = EditKey {
                order: at as u32,
                author: 0,
            };
            Entry { key, edit, hash }
        }));
        Ok(())
    }
    /// Take the unread edits from `other`, a journal that lists them: whether
    /// it does.
    pub fn read_from(&mut self, other: &VoxelEditJournal) -> bool {
        let unread = self.unread;
        if unread == 0 {
            return true;
        }
        let same = other.grid == self.grid
            && other.unread == 0
            && other.len >= unread
            && other.prefix_hash(unread) == self.prefix_hash(unread);
        if same {
            self.list(other.entries(0).take(unread).copied());
        }
        same
    }

    /// The journal and those set aside for other grids ([`Self::on_grid`]):
    /// each has a file of its own.
    pub fn parts(&self) -> impl Iterator<Item = &VoxelEditJournal> {
        std::iter::once(self).chain(self.aside.iter())
    }
    /// Every edit of the journal as in `file` ([`Self::file`]).
    pub fn filed_in(&self, file: String) -> Filed {
        Filed {
            file,
            edits: self.len,
            hash: self.hash(),
        }
    }
    /// What to append to an edit file holding `bytes` (`None`: no file yet)
    /// for it to hold every edit of the journal, which must be read.
    pub fn records(&self, bytes: Option<&[u8]>) -> Result<Vec<u8>, String> {
        if self.unread > 0 {
            return Err("the edits are not read from their file yet".into());
        }
        edit_file::append(bytes, self.grid, self.entries(0).map(|e| (&e.edit, e.hash)))
    }
    /// The edits of `grid` that `filed` counts are in its file: they are no
    /// longer listed by the level. Returns false, and changes nothing, when
    /// they are not this journal's.
    pub fn file(&mut self, grid: u64, filed: Filed) -> bool {
        if self.grid != grid {
            let mut aside = self.aside.to_vec();
            let part = aside.iter_mut().find(|part| part.grid == grid);
            let done = part.is_some_and(|part| part.file(grid, filed));
            if done {
                self.aside = aside.into();
                self.count();
            }
            return done;
        }
        let ours = self.unread <= filed.edits && self.prefix_hash(filed.edits) == Some(filed.hash);
        if ours && self.filed() != Some(&filed) {
            self.filed = Some(Arc::new(filed));
            self.count();
        }
        ours
    }

    /// Fingerprint of the grid the edits are on (0: none yet).
    pub fn grid(&self) -> u64 {
        self.grid
    }
    /// Edits set aside for other grids ([`Self::on_grid`]).
    pub fn set_aside(&self) -> usize {
        self.aside.iter().map(Self::len).sum()
    }
    /// Put the journal on `grid`: the edits of another are set aside (they
    /// would land somewhere else) and those set aside for this one are back.
    /// A journal with no grid yet adopts it. Returns whether its edits
    /// changed.
    pub fn on_grid(&mut self, grid: u64) -> bool {
        if self.grid == grid {
            return false;
        }
        if self.grid == 0 {
            self.grid = grid;
            return false;
        }
        let mut aside = std::mem::take(&mut self.aside).to_vec();
        let back = aside
            .iter()
            .position(|journal| journal.grid == grid)
            .map(|at| aside.remove(at));
        let left = std::mem::replace(
            self,
            back.unwrap_or_else(|| Self {
                grid,
                ..Self::default()
            }),
        );
        let changed = !left.is_empty() || !self.is_empty();
        // They are of all grids.
        self.counts = Arc::clone(&left.counts);
        if !left.is_empty() {
            aside.push(left);
        }
        self.aside = aside.into();
        changed
    }
}

impl PartialEq for VoxelEditJournal {
    /// Equal length and equal hash, on every grid (O(1) each).
    fn eq(&self, other: &Self) -> bool {
        self.grid == other.grid
            && self.len == other.len
            && self.hash() == other.hash()
            && self.aside == other.aside
    }
}

impl std::fmt::Debug for VoxelEditJournal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoxelEditJournal")
            .field("grid", &self.grid)
            .field("filed", &self.filed)
            .field("unread", &self.unread)
            .field("len", &self.len)
            .field("set_aside", &self.set_aside())
            .finish()
    }
}

impl FromIterator<VoxelBrushEdit> for VoxelEditJournal {
    fn from_iter<I: IntoIterator<Item = VoxelBrushEdit>>(edits: I) -> Self {
        let mut journal = Self::default();
        journal.extend(0, edits);
        journal
    }
}

/// The edits a level lists: records (base64) by key, or a plain list.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Listed {
    Keyed(BTreeMap<String, String>),
    Plain(Vec<VoxelBrushEdit>),
}

impl Default for Listed {
    fn default() -> Self {
        Self::Keyed(BTreeMap::new())
    }
}

/// The saved form of a [`VoxelEditJournal`].
#[derive(Serialize, Deserialize)]
struct Saved {
    /// Absent before the journal saw a terrain: it adopts the first.
    #[serde(default)]
    grid: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    filed: Option<Filed>,
    #[serde(default)]
    edits: Listed,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    aside: Vec<VoxelEditJournal>,
}

impl Serialize for VoxelEditJournal {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let edits = self
            .entries(self.len - self.unfiled())
            .map(|e| {
                let record = edit_file::encode(e.key.order, &e.edit);
                (e.key.to_string(), crate::base64::encode(&record))
            })
            .collect();
        Saved {
            grid: self.grid,
            filed: self.filed().cloned(),
            edits: Listed::Keyed(edits),
            aside: self.aside.to_vec(),
        }
        .serialize(serializer)
    }
}

/// The most edits a journal's edit file can hold.
const MAX_FILED_EDITS: usize = u32::MAX as usize;

impl<'de> Deserialize<'de> for VoxelEditJournal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let saved = Saved::deserialize(deserializer)?;
        let unread = saved.filed.as_ref().map_or(0, |f| f.edits);
        // Edits are counted on from this one: a count no file has would overflow.
        if unread > MAX_FILED_EDITS {
            return Err(D::Error::custom(format!("{unread} filed voxel edits")));
        }
        let mut journal = Self {
            filed: saved.filed.map(Arc::new),
            unread,
            len: unread,
            grid: saved.grid,
            ..Self::default()
        };
        match saved.edits {
            Listed::Plain(edits) => journal.extend(0, edits),
            Listed::Keyed(edits) => {
                for (key, record) in edits {
                    let key = EditKey::parse(&key)
                        .ok_or_else(|| D::Error::custom(format!("voxel edit key {key}")))?;
                    let (_, edit) = crate::base64::decode(&record)
                        .and_then(|record| edit_file::decode(&record))
                        .ok_or_else(|| D::Error::custom(format!("voxel edit {key}")))?;
                    journal.put(key, edit);
                }
            }
        }
        if !saved.aside.is_empty() {
            journal.aside = saved.aside.into();
            journal.count();
        }
        Ok(journal)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_count_of_filed_edits_no_file_has_is_refused() {
        let saved = format!(
            r#"{{"grid":1,"filed":{{"asset":"x","edits":{},"hash":0}},"edits":{{}}}}"#,
            u64::MAX
        );
        assert!(serde_json::from_str::<super::VoxelEditJournal>(&saved).is_err());
    }

    use super::*;
    use crate::VoxelBrushOp;

    fn edit(x: f64) -> VoxelBrushEdit {
        VoxelBrushEdit {
            center: [x * 0.1 + 1.0 / 3.0, 0.0, 0.0],
            radius: 1.0,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        }
    }
    fn journal(edits: std::ops::Range<usize>) -> VoxelEditJournal {
        let mut j: VoxelEditJournal = edits.map(|k| edit(k as f64)).collect();
        j.on_grid(6);
        j
    }
    fn saved(j: &VoxelEditJournal) -> VoxelEditJournal {
        serde_json::from_str(&serde_json::to_string(j).unwrap()).unwrap()
    }
    /// Save the journal's edits to `file`, as a level does.
    fn write(j: &mut VoxelEditJournal, file: &mut Option<Vec<u8>>) {
        let more = j.records(file.as_deref()).unwrap();
        file.get_or_insert_default().extend(more);
        let filed = j.filed_in("a".into());
        assert!(j.file(j.grid(), filed));
    }

    #[test]
    fn journals_compare_by_prefix_and_keep_each_grids_edits() {
        let a: VoxelEditJournal = (0..3000).map(|k| edit(k as f64)).collect();
        let mut b = a.clone();
        b.push(0, edit(-1.0));
        assert!(b.starts_with(&a) && !a.starts_with(&b) && a != b);
        assert_eq!((a.common(&b), b.common(&a)), (Some(3000), Some(3000)));
        assert_eq!(b.pop(), Some(edit(-1.0)));
        assert_eq!(a, b);
        b.pop();
        b.push(0, edit(12345.0));
        assert!(!b.starts_with(&a), "a changed edit is no longer a prefix");
        assert_eq!(b.common(&a), Some(2999));
        assert_eq!(a.get(2999), Some(&edit(2999.0)));
        assert_eq!(a.iter_from(2998).count(), 2);

        let mut a = a;
        assert!(!a.on_grid(6), "a journal without a grid adopts the first");
        let on_six = a.clone();
        assert!(a.on_grid(7), "edits of another grid are set aside");
        assert_eq!((a.grid(), a.len(), a.set_aside()), (7, 0, 3000));
        a.extend(0, (0..3).map(|k| edit(k as f64)));
        assert!(!a.on_grid(7));
        assert_eq!(saved(&a), a);
        let mut other = saved(&a);
        other.on_grid(8);
        assert!(!other.starts_with(&a) && other != a && other.common(&a).is_none());
        // Back on the first grid: its edits again, the second's set aside.
        other.on_grid(6);
        assert!(other.starts_with(&on_six) && on_six.starts_with(&other));
        assert_eq!((other.len(), other.set_aside()), (3000, 3));
        // On a grid with no edits nothing is kept of it.
        other.on_grid(9);
        other.on_grid(7);
        assert_eq!(other, a);
    }

    #[test]
    fn a_level_lists_only_the_edits_its_file_lacks() {
        let mut j = journal(0..2500);
        assert_eq!(saved(&j), j, "every edit's bits survive saving");
        let mut file = None;
        write(&mut j, &mut file);
        assert_eq!((j.unfiled(), j.unread()), (0, 0));
        j.push(0, edit(-1.0));
        let json = serde_json::to_value(&j).unwrap();
        assert_eq!(json["edits"].as_object().unwrap().len(), 1);

        // Loaded, it is the same journal before it has read its file.
        let mut loaded = saved(&j);
        assert_eq!((loaded.len(), loaded.unread()), (2501, 2500));
        assert_eq!(loaded, j);
        assert!(loaded.get(2499).is_none() && loaded.get(2500).is_some());
        assert_eq!(loaded.common(&j), Some(2501));
        loaded.push(0, edit(-2.0));
        assert!(loaded.starts_with(&j));
        assert_eq!(
            (loaded.pop(), loaded.pop()),
            (Some(edit(-2.0)), Some(edit(-1.0)))
        );
        assert_eq!(loaded.pop(), None, "unread edits are not undone");
        assert!(loaded.records(None).is_err());

        let mut from_file = saved(&j);
        from_file.read(file.as_ref().unwrap()).unwrap();
        let mut from_other = saved(&j);
        assert!(!from_other.read_from(&journal(1..2502)));
        assert!(from_other.read_from(&j));
        for read in [from_file, from_other] {
            assert_eq!((read.unread(), read.len()), (0, 2501));
            assert!(read == j && read.iter_from(0).eq(j.iter_from(0)));
            assert_eq!(read.unfiled(), 1);
        }
    }

    #[test]
    fn a_file_is_only_appended_to_and_keeps_every_state_a_level_saved() {
        let (mut j, mut file) = (journal(0..100), None);
        write(&mut j, &mut file);
        let first = saved(&j);
        // Undone below what is filed, then other edits.
        for _ in 0..40 {
            j.pop();
        }
        assert_eq!((j.filed().unwrap().edits, j.unfiled()), (60, 0));
        let undone = saved(&j);
        j.extend(0, (500..510).map(|k| edit(k as f64)));
        assert_eq!(j.unfiled(), 10);
        let before = file.clone().unwrap();
        write(&mut j, &mut file);
        let bytes = file.clone().unwrap();
        assert!(bytes.starts_with(&before));
        assert_eq!(bytes.len() - before.len(), 10 * edit_file::RECORD_BYTES);
        assert!(j.records(file.as_deref()).unwrap().is_empty());
        for (mut level, edits) in [(first, 100), (undone, 60), (saved(&j), 70)] {
            level.read(&bytes).unwrap();
            assert_eq!((level.unread(), level.iter_from(0).count()), (0, edits));
        }
        // A file that does not hold the level's edits yet says so.
        let mut early = saved(&j);
        assert!(early.read(&before).is_err() && early.unread() == 70);
        assert!(early.read(&[1, 2, 3]).is_err());
        let mut elsewhere = saved(&j);
        elsewhere.grid = 7;
        assert!(elsewhere.read(&bytes).is_err());
        // A torn append is completed, and its edits written again.
        let torn = bytes[..bytes.len() - 30].to_vec();
        let mut mended = torn.clone();
        mended.extend(j.records(Some(&torn)).unwrap());
        assert_eq!(mended.len() % edit_file::RECORD_BYTES, 16);
        let mut level = saved(&j);
        level.read(&mended).unwrap();
        assert_eq!(level.iter_from(0).count(), 70);
    }

    #[test]
    fn strokes_made_at_once_merge_into_one_order_and_undo_alone() {
        let base = journal(0..10);
        let mut by_two = [base.clone(), base.clone()];
        for (person, j) in by_two.iter_mut().enumerate() {
            for k in 0..3 {
                let key = EditKey {
                    order: 10 + k,
                    author: person as u32 + 1,
                };
                j.put(key, edit((100 * (person + 1)) as f64 + f64::from(k)));
            }
        }
        // As a shared session merges them: key by key.
        let [a, b] = by_two.map(|j| serde_json::to_value(&j).unwrap());
        let mut merged = a.clone();
        let edits = merged["edits"].as_object_mut().unwrap();
        edits.extend(b["edits"].as_object().unwrap().clone());
        let mut j: VoxelEditJournal = serde_json::from_value(merged).unwrap();
        assert_eq!(j.len(), 16);
        let xs: Vec<_> = j.iter_from(10).copied().collect();
        assert_eq!(xs[..2], [edit(100.0), edit(200.0)]);
        // The first person's stroke is undone, the other's stays.
        let (first, _): (Vec<EditKey>, Vec<_>) = {
            let mut own: Vec<_> = j.since(base.last_key()).collect();
            own.retain(|(key, _)| key.author() == 1);
            own.reverse();
            own.into_iter().unzip()
        };
        assert!(j.keys_from(10).into_iter().step_by(2).eq(first.clone()));
        assert!(j.remove(&first));
        assert!(j.iter_from(10).eq(&[edit(200.0), edit(201.0), edit(202.0)]));
        assert!(!j.remove(&first), "already undone");
        assert_eq!(j.len(), 13);
        // A new edit comes after everyone's.
        j.push(0, edit(1.0));
        assert_eq!(saved(&j).get(13), Some(&edit(1.0)));
    }

    #[test]
    fn a_plain_list_loads() {
        let plain = r#"{"grid": 6, "edits": [{"center": [1.0, 2.0, 3.0], "radius": 2.0,
            "shape": "Sphere", "op": "Remove"}]}"#;
        let j: VoxelEditJournal = serde_json::from_str(plain).unwrap();
        assert_eq!((j.len(), j.grid()), (1, 6));
    }
}
