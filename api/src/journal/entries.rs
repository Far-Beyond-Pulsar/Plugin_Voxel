//! A journal as the log that the servers and players of one world have copies
//! of: what one copy has that another lacks, and how that gets into its place.
//!
//! Every server writes under a name of its own ([`VoxelEditJournal::write`]),
//! and an edit is the so-manieth of its author, which is counted and not
//! saved. The order of all edits is that of their names ([`EditKey`]),
//! whichever came first. The edits a level's file has, and those that nobody
//! is known to have made, are not told: everyone has them with the level
//! ([`VoxelEditJournal::brought`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use super::{edit_hash, EditKey, Entry, VoxelEditJournal};
use crate::brush::VoxelBrushEdit;
use crate::edit_file::{self, RECORD_BYTES};

/// Edits that go in one piece at most.
const PIECE_EDITS: usize = 800;
/// The grid they are on.
const HEAD_BYTES: usize = 8;
/// Most bytes of [`Entries::bytes`].
pub const MAX_ENTRIES_BYTES: usize = HEAD_BYTES + PIECE_EDITS * RECORD_BYTES;

/// Edits of one author, one after the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entries<B = Vec<u8>> {
    pub author: u32,
    /// Which of the author's the first of them is, from 1.
    pub first: u32,
    pub count: u32,
    pub bytes: B,
}

/// One number of several.
fn mix(seed: u64, value: u64) -> u64 {
    (seed ^ value)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29)
}

impl VoxelEditJournal {
    /// How many edits of each author the journal has, on every grid, besides
    /// what the level brought.
    pub fn counts(&self) -> &Arc<BTreeMap<u32, u32>> {
        &self.counts
    }

    /// What the level brought: the same on every copy, whatever was made since.
    pub fn brought(&self) -> u64 {
        self.of_every_grid(|part| {
            let filed = part.filed().map_or(0, |f| mix(f.hash, f.edits as u64));
            (filed != 0 || part.unnamed != 0).then(|| mix(filed, part.unnamed))
        })
    }

    /// What all edits come to: the same on copies that have the same.
    pub fn digest(&self) -> u64 {
        self.of_every_grid(|part| (part.len > 0).then(|| mix(part.hash(), part.len as u64)))
    }

    /// The parts may be in any order.
    fn of_every_grid(&self, of: impl Fn(&Self) -> Option<u64>) -> u64 {
        let parts = self.parts();
        let parts = parts.filter_map(|part| Some(mix(part.grid, of(part)?)));
        parts.fold(0, u64::wrapping_add)
    }

    /// Who writes on this copy, once somebody did.
    pub fn writer(&self) -> Option<u32> {
        self.writer
    }

    /// Whether the edit named `key` was made here, on this copy.
    pub fn is_own(&self, key: EditKey) -> bool {
        self.writer == Some(key.author)
    }

    /// Add edits after all others, as this copy's own. `draw` gives numbers at
    /// random, to be the author's.
    pub fn write(
        &mut self,
        edits: impl IntoIterator<Item = VoxelBrushEdit>,
        mut draw: impl FnMut() -> u32,
    ) {
        let writer = self.writer.unwrap_or_else(|| {
            // Whoever wrote before may go on elsewhere, or have written more
            // than is here: its numbers are taken.
            let free = |author: &u32| *author != 0 && !self.counts.contains_key(author);
            std::iter::repeat_with(&mut draw)
                .find(free)
                .expect("it goes on")
        });
        self.writer = Some(writer);
        self.extend(writer, edits);
    }

    /// Note that an edit no file has came or went.
    pub(super) fn tally(&mut self, key: EditKey, edit: &VoxelBrushEdit, came: bool) {
        if key.author == 0 {
            let hash = edit_hash(u64::from(key.order), edit);
            (self.unnamed, self.nameless) = match came {
                true => (self.unnamed.wrapping_add(hash), self.nameless + 1),
                false => (self.unnamed.wrapping_sub(hash), self.nameless - 1),
            };
            return;
        }
        let counts = Arc::make_mut(&mut self.counts);
        let count = counts.entry(key.author).or_default();
        *count = match came {
            true => *count + 1,
            false => count.saturating_sub(1),
        };
        if *count == 0 {
            counts.remove(&key.author);
        }
    }

    /// Count anew what no file has.
    pub(super) fn count(&mut self) {
        let unfiled = |part: &Self| {
            let since = part.entries(part.len - part.unfiled());
            since.copied().collect::<Vec<Entry>>()
        };
        (self.counts, self.unnamed, self.nameless) = Default::default();
        for entry in unfiled(self) {
            self.tally(entry.key, &entry.edit, true);
        }
        let aside = Arc::clone(&self.aside);
        let counts = Arc::make_mut(&mut self.counts);
        for entry in aside.iter().flat_map(unfiled) {
            if entry.key.author != 0 {
                *counts.entry(entry.key.author).or_default() += 1;
            }
        }
    }

    /// Hand `say` the edits that a copy lacks which has `from(author)` of each
    /// author's, each author's in order. What was made last is found without
    /// going through the rest.
    pub fn entries_since(&self, from: impl Fn(u32) -> u32, mut say: impl FnMut(Entries)) {
        let mut lacks: BTreeMap<u32, u32> = BTreeMap::new();
        for (author, count) in self.counts.iter() {
            let more = count.saturating_sub(from(*author));
            if more > 0 {
                lacks.insert(*author, more);
            }
        }
        let mut left: u64 = lacks.values().map(|more| u64::from(*more)).sum();
        for part in self.parts() {
            if left == 0 {
                break;
            }
            // The newest first.
            let mut found: BTreeMap<u32, Vec<&Entry>> = BTreeMap::new();
            let filed = part.len - part.unfiled();
            let newest = part.chunks.iter().rev().flat_map(|c| c.iter().rev());
            for entry in newest.take(part.len - filed.max(part.unread)) {
                if left == 0 {
                    break;
                }
                let more = lacks.get_mut(&entry.key.author).filter(|more| **more > 0);
                if let Some(more) = more {
                    *more -= 1;
                    left -= 1;
                    found.entry(entry.key.author).or_default().push(entry);
                }
            }
            for (author, mut entries) in found {
                entries.reverse();
                // All of the author's before these are on another grid, or known.
                let mut first = self.counts[&author] - lacks[&author] - entries.len() as u32 + 1;
                for piece in entries.chunks(PIECE_EDITS) {
                    let mut bytes = Vec::with_capacity(HEAD_BYTES + piece.len() * RECORD_BYTES);
                    bytes.extend(part.grid.to_le_bytes());
                    for entry in piece {
                        bytes.extend(edit_file::encode(entry.key.order, &entry.edit));
                    }
                    let count = piece.len() as u32;
                    say(Entries {
                        author,
                        first,
                        count,
                        bytes,
                    });
                    first += count;
                }
            }
        }
    }

    /// Put edits that others made in their places, in one pass. Those that are
    /// here already are passed over. Returns the number of the first edit that
    /// is another than before. An error changes nothing.
    pub fn merge<'a>(
        &mut self,
        all: impl IntoIterator<Item = Entries<&'a [u8]>>,
    ) -> Result<usize, String> {
        let mut has: BTreeMap<u32, u32> = BTreeMap::new();
        let mut new: BTreeMap<u64, Vec<(EditKey, VoxelBrushEdit)>> = BTreeMap::new();
        for entries in all {
            let author = entries.author;
            let has = has
                .entry(author)
                .or_insert_with(|| self.counts.get(&author).copied().unwrap_or(0));
            let known = (*has + 1)
                .checked_sub(entries.first)
                .ok_or("edits before these are missing")?;
            let (grid, records) = entries
                .bytes
                .split_first_chunk()
                .ok_or("edits without a grid")?;
            if records.len() != entries.count as usize * RECORD_BYTES || author == 0 {
                return Err("edits that cannot be read".into());
            }
            let of_grid = new.entry(u64::from_le_bytes(*grid)).or_default();
            for record in records.chunks(RECORD_BYTES).skip(known as usize) {
                let (order, edit) =
                    edit_file::decode(record).ok_or("an edit that cannot be read")?;
                of_grid.push((EditKey { order, author }, edit));
                *has += 1;
            }
        }
        new.retain(|_, edits| !edits.is_empty());
        let own = self.grid;
        for (grid, edits) in &mut new {
            edits.sort_unstable_by_key(|(key, _)| *key);
            // The first of them comes after all that the level's file has.
            let part = match own {
                0 => Some(&*self),
                _ => self.parts().find(|part| part.grid == *grid),
            };
            let first = edits[0].0;
            if let Some(part) = part {
                let filed = part.len - part.unfiled();
                let last = part.entry(filed.wrapping_sub(1)).map(|entry| entry.key);
                let behind = last.map_or((first.order as usize) < filed, |last| first < last);
                if behind {
                    return Err(
                        "the edits before them are others here: is it the same level?".into(),
                    );
                }
            }
        }
        let mut changed = self.len;
        for (grid, edits) in new {
            // The edits of another size of the terrain wait for it to have that.
            self.on_grid(grid);
            let first = self.insert(edits);
            if own == 0 || own == grid {
                changed = first;
            }
            if own != 0 {
                self.on_grid(own);
            }
        }
        Ok(changed)
    }

    /// Forget every edit that is counted ([`Self::counts`]) and take in `all`
    /// ([`Self::merge`]), in one go: the journal its edits came from went back
    /// to an earlier state.
    pub fn restart<'a>(
        &mut self,
        all: impl IntoIterator<Item = Entries<&'a [u8]>>,
    ) -> Result<usize, String> {
        let mut new = self.clone();
        let mut aside = std::mem::take(&mut new.aside).to_vec();
        std::iter::once(&mut new)
            .chain(&mut aside)
            .for_each(Self::keep_brought);
        aside.retain(|part| !part.is_empty());
        new.aside = aside.into();
        new.count();
        new.merge(all)?;
        let alike = self.common(&new).unwrap_or(new.unread);
        *self = new;
        Ok(alike)
    }

    /// The journal without the edits that are counted ([`Self::counts`]), on
    /// every grid: what the level brought. [`Self::merge`] puts the others back.
    /// It costs what stays, and has not read its file.
    pub fn uncounted(&self) -> Self {
        let aside = self.aside.iter().map(Self::uncounted_here);
        Self {
            aside: Arc::new(aside.filter(|part| !part.is_empty()).collect()),
            ..self.uncounted_here()
        }
    }

    fn uncounted_here(&self) -> Self {
        let filed = self.len - self.unfiled();
        let mut rest = Self {
            filed: self.filed.clone(),
            unread: filed,
            len: filed,
            grid: self.grid,
            ..Self::default()
        };
        let unnamed = self.entries(filed).filter(|entry| entry.key.author == 0);
        for entry in unnamed.take(self.nameless) {
            rest.put(entry.key, entry.edit);
        }
        rest
    }

    /// Leave of this grid's edits what the level brought.
    fn keep_brought(&mut self) {
        let filed = self.len - self.unfiled();
        let brought: Vec<Entry> = (self.entries(filed))
            .filter(|entry| entry.key.author == 0)
            .copied()
            .collect();
        while self.len > filed {
            self.pop();
        }
        for entry in brought {
            self.put(entry.key, entry.edit);
        }
    }

    /// Put `new`, in their order, between the others. Returns the number of the
    /// first of them.
    fn insert(&mut self, new: Vec<(EditKey, VoxelBrushEdit)>) -> usize {
        let mut after = Vec::new();
        while self.len > self.unread && self.last_key() > Some(new[0].0) {
            let last = *self.entry(self.len - 1).expect("listed");
            after.push((last.key, last.edit));
            self.pop();
        }
        let first = self.len;
        let mut after = after.into_iter().rev().peekable();
        for (key, edit) in new {
            while let Some((key, edit)) = after.next_if(|(other, _)| *other < key) {
                self.put(key, edit);
            }
            self.put(key, edit);
        }
        after.for_each(|(key, edit)| self.put(key, edit));
        first
    }
}

#[cfg(test)]
#[path = "entries_tests.rs"]
mod tests;
