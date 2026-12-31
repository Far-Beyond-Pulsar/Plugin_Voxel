//! The edits of a field's rocks, as the log that the servers and players of
//! one world have copies of ([`crate::online::rocks`]).
//!
//! An edit has an order and an author: every program that digs writes under a
//! number of its own. All copies have the edits in the order of these two,
//! whichever came first. What a level or save lists without an author is
//! [`LISTED`]'s, in the order it lists them.
//!
//! Edits of two rocks have nothing to do with each other: one that comes late
//! changes its own rock alone ([`RockEdits::differences`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use pulsar_class::replication::{Entries, Heads, MAX_PIECE};
use serde::{Deserialize, Serialize};

use super::RockEdit;

/// The author of edits that do not say who made them.
const LISTED: u32 = 1;
const ENTRY_BYTES: usize = 25;
const PIECE_EDITS: usize = 1900;
const _: () = assert!(PIECE_EDITS * ENTRY_BYTES <= MAX_PIECE);

/// By its order, then by who made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    order: u32,
    author: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    key: Key,
    edit: RockEdit,
}

/// What was dug out of a field's rocks and put on them, in order.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(from = "Vec<Listed>", into = "Vec<Listed>")]
pub struct RockEdits {
    entries: Arc<Vec<Entry>>,
    heads: Arc<Heads>,
    /// The sum of the entries' hashes.
    digest: u64,
}

/// An edit as a level lists it.
#[derive(Serialize, Deserialize)]
struct Listed {
    #[serde(flatten)]
    edit: RockEdit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    order: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<u32>,
}

impl From<Vec<Listed>> for RockEdits {
    fn from(listed: Vec<Listed>) -> Self {
        let entries = listed.into_iter().enumerate().map(|(n, listed)| {
            let key = match (listed.order, listed.author) {
                (Some(order), Some(author)) => Key { order, author },
                _ => Key {
                    order: n as u32,
                    author: LISTED,
                },
            };
            let edit = listed.edit;
            Entry { key, edit }
        });
        let mut entries: Vec<Entry> = entries.collect();
        entries.sort_by_key(|entry| entry.key);
        Self::of(entries)
    }
}

impl From<RockEdits> for Vec<Listed> {
    fn from(edits: RockEdits) -> Self {
        let listed = edits.entries.iter().enumerate().map(|(n, entry)| {
            let Key { order, author } = entry.key;
            let is_plain = author == LISTED && order as usize == n;
            Listed {
                edit: entry.edit,
                order: (!is_plain).then_some(order),
                author: (!is_plain).then_some(author),
            }
        });
        listed.collect()
    }
}

/// Copies with the same edits are the same.
impl PartialEq for RockEdits {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.entries, &other.entries)
            || self.digest == other.digest && self.entries == other.entries
    }
}

/// What to do to a rock to go from one list of edits to another.
#[derive(Debug, PartialEq)]
pub(super) struct Difference {
    pub rock: u32,
    /// It starts again as the field made it, and `edits` are all it has.
    /// Otherwise they are those it has more.
    pub anew: bool,
    pub edits: Vec<RockEdit>,
}

impl RockEdits {
    fn of(entries: Vec<Entry>) -> Self {
        let mut heads = Heads::default();
        for Entry { key, .. } in &entries {
            heads.set(key.author, heads.of(key.author) + 1);
        }
        Self {
            digest: entries.iter().map(hash).fold(0, u64::wrapping_add),
            heads: Arc::new(heads),
            entries: Arc::new(entries),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &RockEdit> {
        self.entries.iter().map(|entry| &entry.edit)
    }

    /// How many edits of each author there are.
    pub(crate) fn heads(&self) -> &Arc<Heads> {
        &self.heads
    }

    /// What the edits come to: the same on copies that have the same.
    pub(crate) fn digest(&self) -> u64 {
        self.digest
    }

    /// Adds `edits` after all others, as `author`'s.
    pub(super) fn write(&mut self, author: u32, edits: Vec<RockEdit>) {
        let last = self.entries.last();
        let next = last.map_or(0, |last| last.key.order.saturating_add(1));
        let new = edits.into_iter().zip(next..).map(|(edit, order)| Entry {
            key: Key { order, author },
            edit,
        });
        self.add(new.collect());
    }

    /// Hand `say` what a copy with `from` lacks. What was made last is found
    /// without going through the rest.
    pub(crate) fn since(&self, from: &Heads, say: &mut dyn FnMut(Entries)) {
        let mut left = from.lacks(&self.heads);
        let mut found: BTreeMap<u32, Vec<&Entry>> = BTreeMap::new();
        for entry in self.entries.iter().rev() {
            if left == 0 {
                break;
            }
            let author = entry.key.author;
            let lacks = self.heads.of(author).saturating_sub(from.of(author));
            let of_author = found.entry(author).or_default();
            if of_author.len() < lacks as usize {
                of_author.push(entry);
                left -= 1;
            }
        }
        for (author, mut entries) in found {
            entries.reverse();
            let mut first = self.heads.of(author) - entries.len() as u32 + 1;
            for piece in entries.chunks(PIECE_EDITS) {
                let mut bytes = Vec::with_capacity(piece.len() * ENTRY_BYTES);
                piece.iter().for_each(|entry| write(entry, &mut bytes));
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

    /// Put edits that others made in their places. Those that are here already
    /// are passed over. An error changes nothing.
    pub(crate) fn merge(&mut self, all: &[Entries]) -> Result<(), String> {
        let mut heads = Heads::clone(&self.heads);
        let mut new = Vec::new();
        for entries in all {
            let (records, rest) = entries.bytes.as_chunks::<ENTRY_BYTES>();
            if records.len() != entries.count as usize || !rest.is_empty() || entries.author == 0 {
                return Err("edits of rocks that cannot be read".into());
            }
            let known = heads
                .take(entries)
                .ok_or("the edits before it are not here")?;
            for record in &records[known as usize..] {
                let entry = read(record, entries.author);
                new.push(entry.ok_or("an edit of a rock that cannot be read")?);
            }
        }
        new.sort_by_key(|entry| entry.key);
        self.add(new);
        Ok(())
    }

    /// The log began again: `all` is what it has.
    pub(crate) fn restart(&mut self, all: &[Entries]) -> Result<(), String> {
        let mut new = Self::default();
        new.merge(all)?;
        *self = new;
        Ok(())
    }

    /// Puts `new`, which are in order, between the others.
    fn add(&mut self, new: Vec<Entry>) {
        let Some(first) = new.first() else {
            return;
        };
        let heads = Arc::make_mut(&mut self.heads);
        for entry in &new {
            let author = entry.key.author;
            heads.set(author, heads.of(author) + 1);
            self.digest = self.digest.wrapping_add(hash(entry));
        }
        let entries = Arc::make_mut(&mut self.entries);
        let at = entries.partition_point(|entry| entry.key < first.key);
        let is_last = at == entries.len();
        entries.extend(new);
        if !is_last {
            entries[at..].sort_by_key(|entry| entry.key);
        }
    }

    /// Which rocks are others by these edits than by those of `before`, and
    /// what makes them so. In the order of the rocks.
    pub(super) fn differences(&self, before: &Self) -> Vec<Difference> {
        if self == before {
            return Vec::new();
        }
        let both = self.entries.iter().zip(before.entries.iter());
        let same = both.take_while(|(now, before)| now == before).count();
        // What each rock had after that, and what it has.
        let mut rocks: BTreeMap<u32, [Vec<Entry>; 2]> = BTreeMap::new();
        for (side, edits) in [before, self].into_iter().enumerate() {
            for entry in &edits.entries[same..] {
                rocks.entry(entry.edit.rock).or_default()[side].push(*entry);
            }
        }
        let edits_of = |entries: &[Entry]| entries.iter().map(|entry| entry.edit).collect();
        let mut again = BTreeMap::new();
        let mut all = Vec::new();
        for (rock, [had, has]) in rocks {
            if !has.starts_with(&had) {
                again.insert(rock, all.len());
            }
            let edits = edits_of(has.get(had.len()..).unwrap_or_default());
            let anew = false;
            all.push(Difference { rock, anew, edits });
        }
        for at in again.values() {
            (all[*at].anew, all[*at].edits) = (true, Vec::new());
        }
        if !again.is_empty() {
            for edit in self.iter() {
                if let Some(at) = again.get(&edit.rock) {
                    all[*at].edits.push(*edit);
                }
            }
        }
        all.retain(|it| it.anew || !it.edits.is_empty());
        all
    }
}

fn write(entry: &Entry, out: &mut Vec<u8>) {
    out.extend(entry.key.order.to_le_bytes());
    out.extend(entry.edit.rock.to_le_bytes());
    for value in entry.edit.centre.into_iter().chain([entry.edit.radius]) {
        out.extend(value.to_le_bytes());
    }
    out.push(entry.edit.material);
}

fn read(bytes: &[u8; ENTRY_BYTES], author: u32) -> Option<Entry> {
    let (words, material) = bytes.as_chunks::<4>();
    let whole = |n: usize| u32::from_le_bytes(words[n]);
    let number = |n: usize| f32::from_le_bytes(words[n]);
    let edit = RockEdit {
        rock: whole(1),
        centre: [number(2), number(3), number(4)],
        radius: number(5),
        material: material[0],
    };
    let mut numbers = edit.centre.into_iter().chain([edit.radius]);
    let order = whole(0);
    let key = Key { order, author };
    numbers.all(f32::is_finite).then_some(Entry { key, edit })
}

fn hash(entry: &Entry) -> u64 {
    let mut bytes = entry.key.author.to_le_bytes().to_vec();
    write(entry, &mut bytes);
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// A number for who writes that nobody has in `heads`.
pub(super) fn new_author(heads: &Heads, mut draw: impl FnMut() -> u32) -> u32 {
    loop {
        let author = draw();
        if author > LISTED && heads.of(author) == 0 {
            return author;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit(rock: u32, at: f32) -> RockEdit {
        RockEdit {
            rock,
            centre: [at, 0.0, 0.0],
            radius: 1.0,
            material: 0,
        }
    }

    fn all_since(edits: &RockEdits, from: &Heads) -> Vec<Entries> {
        let mut all = Vec::new();
        edits.since(from, &mut |entries| all.push(entries));
        all
    }

    /// Two who wrote at once, and one who hears of both the other way round.
    #[test]
    fn copies_come_to_the_same_in_any_order() {
        let mut level = RockEdits::default();
        level.write(LISTED, vec![edit(0, 0.0), edit(1, 0.5)]);
        let [mut a, mut b, mut c] = [level.clone(), level.clone(), level];
        a.write(7, vec![edit(0, 1.0), edit(2, 1.0)]);
        b.write(5, vec![edit(0, 2.0)]);
        b.write(5, (0..4000).map(|n| edit(3, n as f32)).collect());
        let (of_a, of_b) = (all_since(&a, c.heads()), all_since(&b, c.heads()));
        assert_eq!((of_a.len(), of_b.len()), (1, 3), "in pieces");
        assert!(of_b.iter().all(|entries| entries.bytes.len() <= MAX_PIECE));
        a.merge(&of_b).unwrap();
        b.merge(&of_a).unwrap();
        c.merge(&of_a).unwrap();
        assert!(c.clone().merge(&of_b[1..]).is_err(), "some are missing");
        c.merge(&of_b).unwrap();
        for other in [&b, &c] {
            assert_eq!(a, *other);
            assert_eq!((a.digest(), a.heads()), (other.digest(), other.heads()));
        }
        // Heard again, nothing changes, and some of it is new to nobody.
        c.merge(&of_b).unwrap();
        assert_eq!(a, c);
        assert_eq!(all_since(&a, c.heads()), []);

        let saved = serde_json::to_value(&a).unwrap();
        let loaded: RockEdits = serde_json::from_value(saved).unwrap();
        assert_eq!((&loaded, loaded.digest()), (&a, a.digest()));
    }

    /// Levels from before edits had authors load, and are written as they were.
    #[test]
    fn a_list_without_authors_is_the_levels() {
        let old = serde_json::json!([
            { "rock": 4, "centre": [1.0, 2.0, 3.0], "radius": 0.5, "material": 0 },
            { "rock": 2, "centre": [1.0, 2.0, 3.0], "radius": 1.5, "material": 3 },
        ]);
        let mut edits: RockEdits = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(
            edits.iter().map(|edit| edit.rock).collect::<Vec<_>>(),
            [4, 2]
        );
        assert_eq!(
            *edits.heads(),
            Arc::new([(LISTED, 2)].into_iter().collect())
        );
        assert_eq!(serde_json::to_value(&edits).unwrap(), old);
        edits.write(9, vec![edit(1, 0.0)]);
        let saved = serde_json::to_value(&edits).unwrap();
        assert_eq!((&saved[0], &saved[1]), (&old[0], &old[1]));
        assert_eq!(
            (&saved[2]["order"], &saved[2]["author"]),
            (&2.into(), &9.into())
        );
        assert_eq!(serde_json::from_value::<RockEdits>(saved).unwrap(), edits);
    }

    #[test]
    fn a_late_edit_changes_its_rock_alone() {
        let mut before = RockEdits::default();
        before.write(3, vec![edit(0, 0.0), edit(1, 0.0)]);
        let level = before.clone();
        before.write(9, vec![edit(0, 1.0), edit(2, 1.0)]);
        let mut other = level;
        other.write(4, vec![edit(0, 5.0)]);
        let late = all_since(&other, before.heads());
        let mut now = before.clone();
        now.merge(&late).unwrap();
        now.write(9, vec![edit(1, 7.0)]);
        let differs = |rock, anew, edits| Difference { rock, anew, edits };
        assert_eq!(
            now.differences(&before),
            [
                differs(0, true, vec![edit(0, 0.0), edit(0, 5.0), edit(0, 1.0)]),
                differs(1, false, vec![edit(1, 7.0)]),
            ]
        );
        // Taken back, as undo does.
        let gone = RockEdits::default().differences(&before);
        assert!(gone.iter().all(|it| it.anew && it.edits.is_empty()));
        assert_eq!(gone.len(), 3);
    }
}
