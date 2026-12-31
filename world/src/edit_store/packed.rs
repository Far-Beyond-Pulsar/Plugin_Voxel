//! A brick as the store keeps it: read-only words, as few as its edits need.
use super::planes::{self, Planes};
use super::{Brick, CellEdit, BRICK_CELLS};
use std::sync::Arc;

/// A stored brick: the distinct edits of its cells, then each cell's place
/// among them in 0, 1, 2, 4 or 8 bits. Most bricks are one side of a brush's
/// surface or the other (76 bytes, not 2 KB), or all inside it (one edit).
/// One of many edits, as a smooth world's are where each sample has its own
/// depth, is kept in [`planes`] where that is smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packed(Arc<[u32]>);

impl Packed {
    pub(super) fn of(brick: &Brick) -> Self {
        let listed = Self::listed(brick);
        // (A list of two edits takes a bit a cell: planes never less.)
        if listed.len() <= 1 + 2 + BRICK_CELLS / 32 {
            return Self(listed.into());
        }
        let planes = planes::pack(&brick.cells);
        Self(if planes.len() < listed.len() {
            planes.into()
        } else {
            listed.into()
        })
    }
    /// Bytes its words take.
    pub fn bytes(&self) -> u64 {
        std::mem::size_of_val(&*self.0) as u64
    }
    /// The words of a brick that lists its edits: how many, the edits, and
    /// each cell's place among them.
    fn listed(brick: &Brick) -> Vec<u32> {
        let mut edits: Vec<CellEdit> = Vec::with_capacity(4);
        let mut last = 0;
        let places: [u8; BRICK_CELLS] = std::array::from_fn(|c| {
            let cell = brick.cells[c];
            // Neighbours are mostly alike.
            if edits.get(last) != Some(&cell) {
                last = edits.iter().position(|e| *e == cell).unwrap_or_else(|| {
                    edits.push(cell);
                    edits.len() - 1
                });
            }
            last as u8
        });
        let bits = Self::bits(edits.len());
        if bits == 32 {
            return std::iter::once(0).chain(brick.cells.map(|c| c.0)).collect();
        }
        let mut words = vec![0u32; 1 + edits.len() + BRICK_CELLS * bits / 32];
        words[0] = edits.len() as u32;
        for (word, edit) in words[1..].iter_mut().zip(&edits) {
            *word = edit.0;
        }
        if let Some(per_word) = 32usize.checked_div(bits) {
            let places = places.chunks_exact(per_word);
            for (word, places) in words[1 + edits.len()..].iter_mut().zip(places) {
                *word = places
                    .iter()
                    .rev()
                    .fold(0, |w, p| (w << bits) | u32::from(*p));
            }
        }
        words
    }
    /// Bits a cell of a brick with `edits` distinct ones (32: the edits
    /// themselves, their count written as 0).
    fn bits(edits: usize) -> usize {
        match edits {
            1 => 0,
            2 => 1,
            3..=4 => 2,
            5..=16 => 4,
            17..=256 => 8,
            _ => 32,
        }
    }
    /// Cell `index`'s edit.
    pub fn cell(&self, index: usize) -> CellEdit {
        if let Some(planes) = Planes::of(&self.0) {
            return planes.cell(index);
        }
        let edits = self.0[0] as usize;
        let bits = Self::bits(edits);
        CellEdit(match bits {
            0 => self.0[1],
            32 => self.0[1 + index],
            _ => {
                let word = self.0[1 + edits + index * bits / 32];
                let place = (word >> (index * bits % 32)) & ((1 << bits) - 1);
                self.0[1 + place as usize]
            }
        })
    }
    pub fn unpack(&self) -> Brick {
        let cells = match Planes::of(&self.0) {
            Some(planes) => planes.cells(),
            None => std::array::from_fn(|c| self.cell(c)),
        };
        Brick { cells }
    }
    /// The edit of every cell, when they have the same.
    pub fn uniform(&self) -> Option<CellEdit> {
        (self.0[0] == 1).then(|| CellEdit(self.0[1]))
    }
    /// What tells this brick from others while it is held.
    pub fn id(&self) -> usize {
        self.0.as_ptr() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit_store::tests::random;
    use crate::edits::BrushOp;
    use crate::smooth::{signed, CELL, EDIT_FAR};

    /// A stored brick gives back every cell, one by one and all at once,
    /// however its edits are kept.
    #[test]
    fn a_brick_comes_back_as_it_was_stored() {
        let mut next = random();
        let mut in_planes = 0;
        for round in 0..3_000 {
            // Numbers of any mix: alike, a few values, depths near and far.
            let mut numbers = |end: u32| {
                let mix = (next() * 6.0) as u32;
                let base = (next() * f64::from(end)) as u32;
                let few = 1 + (next() * 20.0) as u32;
                std::array::from_fn::<u32, BRICK_CELLS, _>(|_| {
                    let v = next();
                    match mix {
                        0 => base,
                        1 => (base + (v * f64::from(few)) as u32) % end,
                        2 => (v * f64::from(end)) as u32,
                        3 if v < 0.5 => 0,
                        3 if v < 0.7 => end - 1,
                        4 if v < 0.97 => base,
                        _ => (EDIT_FAR as u32 - 127 + (next() * 255.0) as u32) % end,
                    }
                })
            };
            let bounds = 2 * EDIT_FAR as u32 + 1;
            let (least, most) = (numbers(bounds), numbers(bounds));
            let material = numbers(257);
            let brick = Brick {
                cells: std::array::from_fn(|c| {
                    CellEdit::of(
                        least[c] as i32 - EDIT_FAR,
                        EDIT_FAR - most[c] as i32,
                        material[c].checked_sub(1),
                    )
                }),
            };
            let packed = Packed::of(&brick);
            in_planes += usize::from(Planes::of(&packed.0).is_some());
            assert!(packed.0.len() <= 1 + BRICK_CELLS, "round {round}");
            assert!(packed.unpack() == brick, "round {round}");
            for (index, cell) in brick.cells.iter().enumerate() {
                assert_eq!(packed.cell(index), *cell, "round {round}, cell {index}");
            }
        }
        assert!((300..2_700).contains(&in_planes), "{in_planes} in planes");
    }

    /// The side of a ball dug 20 cells wide into smooth ground, where every
    /// sample has a depth of its own, takes a quarter of its cells' 2 KB.
    #[test]
    fn a_brick_at_the_side_of_a_smooth_dig_is_small() {
        let mut dug = Brick::default();
        for (index, cell) in dug.cells.iter_mut().enumerate() {
            let at = [index % 8, index / 8 % 8, index / 64].map(|v| v as f64);
            let deep = 20.0 - (at[0] + 16.0).hypot(at[1]).hypot(at[2]);
            if deep > -2.0 {
                let depth = signed((deep * f64::from(CELL)) as f32, deep > 0.0, EDIT_FAR);
                *cell = cell.then(BrushOp::Remove, 0, depth).kept(index);
            }
        }
        let bytes = Packed::of(&dug).0.len() * 4;
        assert!(bytes < 500, "{bytes} bytes");
    }
}
