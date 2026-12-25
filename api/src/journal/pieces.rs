//! What one copy of a journal has that another lacks, as pieces to send: a
//! multiplayer server's edits on their way to its players.
//!
//! A piece names the edits it goes on from by their number and hash, so a
//! copy that is not the same up to there refuses it, and one that has more
//! (they were undone) drops those first.

use super::{EditKey, VoxelEditJournal};
use crate::edit_file::{self, RECORD_BYTES};

/// Edits a piece holds at most.
const PIECE_EDITS: usize = 800;
/// Bytes of an edit: who made it, and its record.
const EDIT_BYTES: usize = 4 + RECORD_BYTES;
/// Most bytes of a piece.
pub const MAX_PIECE_BYTES: usize = HEAD_BYTES + PIECE_EDITS * EDIT_BYTES;
/// The grid, how many edits are before it and their hash.
const HEAD_BYTES: usize = 3 * 8;

impl VoxelEditJournal {
    /// What a copy that was like `before` lacks; `None`: one that has the
    /// edits of the level's file.
    pub fn pieces_since(&self, before: Option<&Self>) -> impl Iterator<Item = Vec<u8>> + '_ {
        let filed = || self.filed().map_or(0, |filed| filed.edits);
        let alike = before.and_then(|before| self.common(before));
        let first = alike.unwrap_or_else(filed);
        let undone =
            before.is_some_and(|before| alike.map_or(!before.is_empty(), |n| n < before.len));
        let starts = (first..self.len).step_by(PIECE_EDITS);
        let empty = (undone && first == self.len).then_some(first);
        starts.chain(empty).filter_map(|start| {
            let hash = self.prefix_hash(start)?;
            let mut piece = Vec::with_capacity(HEAD_BYTES);
            for word in [self.grid, start as u64, hash] {
                piece.extend(word.to_le_bytes());
            }
            for entry in self.entries(start).take(PIECE_EDITS) {
                piece.extend(entry.key.author.to_le_bytes());
                piece.extend(edit_file::encode(entry.key.order, &entry.edit));
            }
            Some(piece)
        })
    }

    /// Take in a piece of [`Self::pieces_since`]. Returns the number of the
    /// first edit that is another than before. An error changes nothing.
    pub fn take_piece(&mut self, piece: &[u8]) -> Result<usize, String> {
        let (head, edits) = piece
            .split_first_chunk::<HEAD_BYTES>()
            .ok_or("a piece of edits without a head")?;
        let word = |n: usize| {
            head[n * 8..][..8]
                .iter()
                .rev()
                .fold(0, |all, byte| all << 8 | u64::from(*byte))
        };
        let (grid, start, hash) = (word(0), word(1), word(2));
        let edits: Option<Vec<_>> = edits
            .chunks(EDIT_BYTES)
            .map(|edit| {
                let (author, record) = edit.split_first_chunk()?;
                let author = u32::from_le_bytes(*author);
                let (order, edit) = edit_file::decode(record)?;
                Some((EditKey { order, author }, edit))
            })
            .collect();
        let edits = edits.ok_or("an edit that cannot be read")?;
        // The edits of another size of the terrain wait for it to have that.
        let own = self.grid;
        self.on_grid(grid);
        let start = start as usize;
        let known = start <= self.len && self.prefix_hash(start) == Some(hash);
        if known {
            while self.len > start {
                self.pop();
            }
            for (key, edit) in edits {
                self.put(key, edit);
            }
        }
        if own != 0 {
            self.on_grid(own);
        }
        if known {
            Ok(start)
        } else {
            Err("the edits before it are others here: is it the same level?".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};

    fn edit(x: usize) -> VoxelBrushEdit {
        VoxelBrushEdit {
            center: [x as f64, 0.5, -1.0],
            radius: 1.5,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        }
    }

    fn journal(edits: std::ops::Range<usize>) -> VoxelEditJournal {
        let mut journal = VoxelEditJournal::default();
        journal.on_grid(6);
        journal.extend(3, edits.map(edit));
        journal
    }

    fn send(
        from: &VoxelEditJournal,
        before: Option<&VoxelEditJournal>,
        to: &mut VoxelEditJournal,
    ) -> usize {
        let pieces: Vec<_> = from.pieces_since(before).collect();
        for piece in &pieces {
            assert!(piece.len() <= MAX_PIECE_BYTES);
            to.take_piece(piece).expect("it goes on from there");
        }
        pieces.len()
    }

    #[test]
    fn a_copy_follows_what_is_added_and_undone() {
        let (mut ours, mut theirs) = (journal(0..0), journal(0..0));
        ours.extend(9, (0..2000).map(edit));
        assert_eq!(send(&ours, None, &mut theirs), 3);
        assert!(theirs == ours && theirs.keys_from(0) == ours.keys_from(0));
        assert_eq!(send(&ours, Some(&ours.clone()), &mut theirs), 0);

        let told = ours.clone();
        ours.pop();
        ours.pop();
        assert_eq!(send(&ours, Some(&told), &mut theirs), 1, "undone");
        assert_eq!((theirs.len(), &theirs), (1998, &ours));
        let told = ours.clone();
        ours.pop();
        ours.extend(4, [edit(7), edit(8)]);
        assert_eq!(send(&ours, Some(&told), &mut theirs), 1);
        assert_eq!(theirs, ours);
        assert_eq!(theirs.last_key(), ours.last_key());
    }

    #[test]
    fn who_has_the_levels_file_is_told_only_what_came_since() {
        let mut ours = journal(0..1000);
        let file = ours.records(None).unwrap();
        assert!(ours.file(6, ours.filed_in("a".into())));
        // Loaded, and not read yet on one side.
        let loaded = |journal: &VoxelEditJournal| -> VoxelEditJournal {
            serde_json::from_str(&serde_json::to_string(journal).unwrap()).unwrap()
        };
        let mut theirs = loaded(&ours);
        assert_eq!(ours.pieces_since(None).count(), 0);
        ours.push(1, edit(5000));
        assert_eq!(
            ours.pieces_since(None).map(|p| p.len()).sum::<usize>(),
            HEAD_BYTES + EDIT_BYTES
        );
        send(&ours, None, &mut theirs);
        theirs.read(&file).unwrap();
        assert_eq!(theirs, ours);
    }

    #[test]
    fn a_piece_that_does_not_go_on_from_here_changes_nothing() {
        let ours = journal(0..10);
        let piece = ours.pieces_since(Some(&journal(0..5))).next().unwrap();
        for mut other in [journal(0..3), journal(1..9)] {
            let before = other.clone();
            assert!(other.take_piece(&piece).is_err());
            assert_eq!(other, before);
        }
        let mut same = journal(0..5);
        for short in [0, 7, 23, 25, piece.len() - 1] {
            assert!(same.take_piece(&piece[..short]).is_err(), "{short}");
        }
        assert_eq!(same, journal(0..5));
        same.take_piece(&piece).unwrap();
        assert_eq!(same, ours);
    }

    #[test]
    fn edits_of_another_size_wait_for_it() {
        let (mut ours, mut theirs) = (journal(0..4), journal(0..4));
        let told = ours.clone();
        ours.on_grid(7);
        assert_eq!(send(&ours, Some(&told), &mut theirs), 1, "it shows none");
        let told = ours.clone();
        ours.push(1, edit(50));
        send(&ours, Some(&told), &mut theirs);
        assert!(theirs.iter_from(0).eq(journal(0..4).iter_from(0)));
        assert_eq!(theirs.set_aside(), 1);
        theirs.on_grid(7);
        assert_eq!(theirs, ours);
    }
}
