//! How high anything can stand over an area of a world: what a ray's walk
//! passes in one step ([`Planet::open_from`]).
//!
//! A level column's own height and the terrain's margin at that level bound
//! every finer column in it (`TerrainField::bound_margins`: what the GPU
//! culls chunks by), the features and overhangs over the ground add to it,
//! and [`Additions`] remember how high brushes built. A bound may be higher
//! than what stands there, never lower, so a walk that skips the air over it
//! meets the cells it would meet one by one.

use crate::edits::FaceBrush;
use crate::grid::{Cell, Grid};
use crate::planet::{Matter, Planet};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The finest level whose columns are worth a bound: a step of fewer cells
/// costs about what they do.
pub(crate) const FINEST: u32 = 3;
/// The finest squares additions are kept in (16 cells wide).
const SQUARE: u32 = 4;
const SHARDS: usize = 16;

/// A square of a face: `(i, j)` in cells of `level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Square {
    face: u8,
    level: u8,
    i: i32,
    j: i32,
}

impl Square {
    fn parent(self) -> Self {
        Self {
            level: self.level + 1,
            i: self.i >> 1,
            j: self.j >> 1,
            ..self
        }
    }

    fn shard(&self) -> usize {
        // Neighbours together: an edit copies the shard it is in.
        ((self.i >> 3) as usize ^ (self.j >> 3) as usize ^ self.level as usize) % SHARDS
    }
}

/// One over the highest layer built in a square: by brushes kept at it, and
/// by those kept in finer squares under it.
#[derive(Clone, Copy, Debug)]
struct Top {
    own: i32,
    under: i32,
}

/// How high brushes added cells, by area: a tree of squares, each brush kept
/// at the level where it covers a few. Undone ones stay (a bound is never too
/// low). Copies share what they did not change since.
#[derive(Clone, Debug, Default)]
pub(crate) struct Additions {
    shards: [Arc<FxHashMap<Square, Top>>; SHARDS],
    /// The coarsest level a brush is kept at.
    coarsest: u32,
}

impl Additions {
    fn get(&self, square: &Square) -> Option<Top> {
        self.shards[square.shard()].get(square).copied()
    }

    /// Raises `square` to `top` by `raise`; false where it was that high.
    fn raise(&mut self, square: Square, top: i32, of: fn(&mut Top) -> &mut i32) -> bool {
        if self
            .get(&square)
            .is_some_and(|mut known| *of(&mut known) >= top)
        {
            return false;
        }
        let known = Arc::make_mut(&mut self.shards[square.shard()])
            .entry(square)
            .or_insert(Top {
                own: i32::MIN,
                under: i32::MIN,
            });
        *of(known) = top;
        true
    }

    /// `brush` added cells.
    pub fn add(&mut self, grid: &Grid, brush: &FaceBrush) {
        // A smooth world's surface bends beyond the brush's own cells.
        let margin = grid.brush_margin(0) + 1;
        let top = brush.k_hi.div_euclid(2) + 1 + margin as i32;
        let reach = brush.extent_cells() + margin;
        let last = i64::from(grid.cells()) - 1;
        let range = [0, 1].map(|axis| {
            let centre = i64::from(brush.center[axis]).div_euclid(2);
            [centre - reach, centre + reach].map(|v| v.clamp(0, last) as i32)
        });
        let widest = (range[0][1] - range[0][0]).max(range[1][1] - range[1][0]);
        let mut level = SQUARE;
        while widest >> level > 2 {
            level += 1;
        }
        self.coarsest = self.coarsest.max(level);
        for j in range[1][0] >> level..=range[1][1] >> level {
            for i in range[0][0] >> level..=range[0][1] >> level {
                let mut square = Square {
                    face: brush.face(),
                    level: level as u8,
                    i,
                    j,
                };
                if !self.raise(square, top, |t| &mut t.own) {
                    continue;
                }
                // Until one that knew of something as high: all over it do.
                while u32::from(square.level) < grid.levels() {
                    square = square.parent();
                    if !self.raise(square, top, |t| &mut t.under) {
                        break;
                    }
                }
            }
        }
    }

    /// One over the highest layer built in level column `(i, j)` of `face`
    /// (`i32::MIN`: none).
    fn over(&self, level: u32, face: u8, i: i32, j: i32) -> i32 {
        if self.coarsest == 0 {
            return i32::MIN;
        }
        let up = SQUARE.saturating_sub(level);
        let mut square = Square {
            face,
            level: (level + up) as u8,
            i: i >> up,
            j: j >> up,
        };
        let mut top = self.get(&square).map_or(i32::MIN, |t| t.own.max(t.under));
        while u32::from(square.level) < self.coarsest {
            square = square.parent();
            top = top.max(self.get(&square).map_or(i32::MIN, |t| t.own));
        }
        top
    }
}

/// The air a ray is in: the layers `[first, end)` of the column of `level`
/// around its cell hold nothing solid (`i32::MAX`: no layer over them does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Open {
    pub level: u32,
    pub layers: [i32; 2],
}

/// Where a ray's walk found air last, to look for the next.
pub(crate) struct Skips {
    level: u32,
    coarsest: u32,
    /// A column of the finest level asked for, with something in it under this
    /// layer: its cells are walked.
    walked: Option<([i32; 4], i32)>,
}

impl Planet {
    /// A layer from which level column `(i, j)` of `face` holds no solid cell
    /// of its ground and what hangs over it, as generated.
    fn open_over_ground(&self, level: u32, face: u8, i: i32, j: i32) -> i64 {
        // A smooth cell's surface is between its own column's samples and
        // the next ones'.
        let beside = i32::from(self.grid().is_smooth());
        let top = (0..=beside)
            .flat_map(|dj| (0..=beside).map(move |di| (i + di, j + dj)))
            .map(|(i, j)| self.column_top_bound(face, i, j, level))
            .max()
            .unwrap_or(i32::MAX);
        let rise = self.volumes().map_or(0, |v| v.rise_cells(level));
        let margin = self.field().bound_margins()[level as usize];
        (i64::from(top) + i64::from(margin) + i64::from(rise) + i64::from(beside)) << level
    }

    /// A layer from which level column `(i, j)` of `face` holds no solid cell
    /// of `matter`, the features that may stand there taken at their highest.
    pub(crate) fn open_from(&self, level: u32, face: u8, i: i32, j: i32, matter: Matter) -> i32 {
        let ground = self
            .open_over_ground(level, face, i, j)
            .max(i64::from(self.additions().over(level, face, i, j)));
        let open = ground + i64::from(self.features_above_of(matter).max(0));
        open.min(i64::from(i32::MAX)) as i32
    }

    pub(crate) fn skips(&self) -> Skips {
        let margins = self.field().bound_margins().len() as u32;
        let coarsest = self.grid().levels().min(margins).saturating_sub(1);
        Skips {
            level: coarsest,
            coarsest,
            walked: None,
        }
    }

    /// The air around `cell`, if a column of level `finest` or a coarser one
    /// shows some.
    pub(crate) fn open_around(
        &self,
        skips: &mut Skips,
        finest: u32,
        cell: Cell,
        matter: Matter,
    ) -> Option<Open> {
        if finest > skips.coarsest {
            return None;
        }
        let Cell { face, i, j, k } = cell;
        let here = [i32::from(face), finest as i32, i >> finest, j >> finest];
        if matches!(skips.walked, Some((walked, floor)) if walked == here && k < floor) {
            return None;
        }
        let mut floor = i32::MAX;
        let from = (skips.level.max(finest) + 1).min(skips.coarsest);
        for level in (finest..=from).rev() {
            floor = self.open_from(level, face, i >> level, j >> level, matter);
            if k >= floor {
                skips.level = level;
                let layers = [floor, i32::MAX];
                return Some(Open { level, layers });
            }
        }
        skips.level = finest;
        skips.walked = Some((here, floor));
        None
    }
}

#[cfg(test)]
mod tests;
