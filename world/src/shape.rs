//! The shape of a block: which of its 2x2x2 half cells it fills. A slab is
//! four of them, stairs six, a cube all eight, so one byte says a block's form
//! and the way it faces, and every reader (the drawn walk in
//! `chunk_tree.wgsl`, [`crate::planet::Planet::walk_cells`], the colliders of
//! [`crate::skin`]) handles any form with one rule.
//!
//! A block's shape comes with its material: [`BlockShapes`] gives one to a
//! material id, as a palette of block states does, so cells, edits and saves
//! stay as they are. A form the size of whole cells only: levels coarser than
//! the base draw a shaped cell as they draw any other.

use crate::terrain::MATERIALS;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Half cells filled: bit `x + 2 y + 4 z` along the grid's `i`, `j` and `k`
/// (up).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BlockShape(pub u8);

impl Default for BlockShape {
    fn default() -> Self {
        Self::CUBE
    }
}

/// Where a segment enters a shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    /// The share of the segment before it.
    pub share: f64,
    /// The axis of the half cell's face it goes in by, and whether it moves up
    /// it: none where the segment starts inside.
    pub face: Option<(usize, bool)>,
}

impl BlockShape {
    pub const CUBE: Self = Self(0xff);
    /// Nothing filled: no material's (a cube to [`BlockShapes`]).
    pub const NONE: Self = Self(0);
    /// The lower half.
    pub const SLAB: Self = Self(0x0f);
    /// A slab with a step up towards `+i`.
    pub const STAIRS: Self = Self(0xaf);
    /// Stairs around an outer corner: the step is the quarter at `+i +j`.
    pub const CORNER_STAIRS: Self = Self(0x8f);
    /// Half a block standing at `+i`.
    pub const PANEL: Self = Self(0xaa);
    /// A quarter of a block standing at `+i +j`.
    pub const POST: Self = Self(0x88);

    pub fn is_cube(self) -> bool {
        self == Self::CUBE
    }

    /// Turned about the vertical by `quarters` from `+i` towards `+j`.
    #[must_use]
    pub fn turned(self, quarters: u32) -> Self {
        (0..quarters % 4).fold(self, |shape, _| {
            // (x, y) goes to (1 - y, x).
            let bit = |from: u32, to: u32| (shape.0 >> from & 1) << to;
            let layer =
                |z: u32| bit(z, z + 1) | bit(z + 1, z + 3) | bit(z + 2, z) | bit(z + 3, z + 2);
            Self(layer(0) | layer(4))
        })
    }

    /// Upside down.
    #[must_use]
    pub fn flipped(self) -> Self {
        Self(self.0.rotate_left(4))
    }

    /// Whether half cell `half` (0 or 1 on each axis) is filled.
    pub fn has(self, half: [usize; 3]) -> bool {
        self.0 >> (half[0] + 2 * half[1] + 4 * half[2]) & 1 == 1
    }

    /// Whether point `at` of the cell (its own [0, 1] coordinates) is in it.
    pub fn holds(self, at: DVec3) -> bool {
        self.has(at.to_array().map(|v| usize::from(v >= 0.5)))
    }

    /// What of the cell's height at `x`, `y` is filled, `[low, high]`, open
    /// space between the halves none: the two are the same where nothing is.
    pub fn run(self, x: f64, y: f64) -> [f64; 2] {
        let half = [usize::from(x >= 0.5), usize::from(y >= 0.5)];
        match [0, 1].map(|z| self.has([half[0], half[1], z])) {
            [true, true] => [0.0, 1.0],
            [true, false] => [0.0, 0.5],
            [false, true] => [0.5, 1.0],
            [false, false] => [0.0, 0.0],
        }
    }

    /// Where the segment from `a` to `b`, both in the cell, enters it.
    /// Mirrored bit for bit by `shape_enter` (chunk_tree.wgsl), in `f32`.
    pub fn enter(self, a: DVec3, b: DVec3) -> Option<Entry> {
        let (a, b) = (a.to_array(), b.to_array());
        // A start on the middle plane is on the side it goes to.
        let mut half: [usize; 3] =
            std::array::from_fn(|n| usize::from(a[n] > 0.5 || (a[n] == 0.5 && b[n] >= 0.5)));
        if self.has(half) {
            return Some(Entry {
                share: 0.0,
                face: None,
            });
        }
        let mut crossings: [f64; 3] = std::array::from_fn(|n| {
            if usize::from(b[n] >= 0.5) == half[n] {
                f64::INFINITY
            } else {
                (0.5 - a[n]) / (b[n] - a[n])
            }
        });
        loop {
            let axis = (0..3).min_by(|&m, &n| crossings[m].total_cmp(&crossings[n]))?;
            let share = crossings[axis];
            if share > 1.0 {
                return None;
            }
            crossings[axis] = f64::INFINITY;
            half[axis] ^= 1;
            if self.has(half) {
                return Some(Entry {
                    share,
                    face: Some((axis, b[axis] > a[axis])),
                });
            }
        }
    }
}

/// The shape of each material's blocks: cubes, but for those given another.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BlockShapes(Option<Arc<[BlockShape; MATERIALS]>>);

impl BlockShapes {
    /// `shapes` by material id. An id out of range is left out, and an empty
    /// shape is a cube: a block that is there fills something.
    pub fn new(shapes: impl IntoIterator<Item = (u32, BlockShape)>) -> Self {
        let mut all = [BlockShape::CUBE; MATERIALS];
        for (material, shape) in shapes {
            if let (Some(slot), true) = (all.get_mut(material as usize), shape.0 != 0) {
                *slot = shape;
            }
        }
        let any = all.iter().any(|shape| !shape.is_cube());
        Self(any.then(|| Arc::new(all)))
    }

    /// Whether every block is a cube.
    pub fn all_cubes(&self) -> bool {
        self.0.is_none()
    }

    pub fn of(&self, material: u32) -> BlockShape {
        let shapes = self.0.as_deref();
        shapes
            .and_then(|all| all.get(material as usize).copied())
            .unwrap_or_default()
    }

    /// The shapes as the GPU has them (`VoxelMaterials::shapes`): a byte a
    /// material, 0 a cube.
    pub fn packed(&self) -> [u32; MATERIALS / 4] {
        std::array::from_fn(|word| {
            (0..4).fold(0, |bits, n| {
                let shape = self.of((word * 4 + n) as u32);
                bits | u32::from(if shape.is_cube() { 0 } else { shape.0 }) << (8 * n)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stairs_turn_and_flip() {
        let stairs = BlockShape::STAIRS;
        // The step is at +i, then +j, -i, -j.
        let steps = [[1, 0], [0, 1], [0, 0], [1, 0]].map(|[x, y]| [x, y, 1]);
        let others = [[1, 1], [1, 1], [0, 1], [0, 0]].map(|[x, y]| [x, y, 1]);
        for quarters in 0..4 {
            let turned = stairs.turned(quarters);
            assert_eq!(turned.0.count_ones(), 6);
            let at = quarters as usize;
            assert!(
                turned.has(steps[at]) && turned.has(others[at]),
                "{quarters}"
            );
            assert_eq!(turned.0 & 0x0f, 0x0f);
        }
        assert_eq!(stairs.turned(4), stairs);
        assert_eq!(BlockShape::SLAB.flipped(), BlockShape(0xf0));
        assert_eq!(stairs.flipped().flipped(), stairs);
    }

    #[test]
    fn a_segment_enters_where_it_first_meets_a_filled_half() {
        let slab = BlockShape::SLAB;
        let down = slab
            .enter(DVec3::new(0.3, 0.3, 1.0), DVec3::new(0.3, 0.3, 0.0))
            .unwrap();
        assert_eq!((down.share, down.face), (0.5, Some((2, false))));
        // Over it, along it, and resting on it.
        let over = |z: f64| slab.enter(DVec3::new(0.0, 0.2, z), DVec3::new(1.0, 0.9, z));
        assert_eq!(over(0.7), None);
        assert_eq!(over(0.5), None);
        assert_eq!(over(0.2).unwrap().face, None);
        // Up a stair's riser.
        let step = BlockShape::STAIRS
            .enter(DVec3::new(0.0, 0.5, 0.75), DVec3::new(1.0, 0.5, 0.75))
            .unwrap();
        assert_eq!((step.share, step.face), (0.5, Some((0, true))));
    }

    /// Against points along the segment, for every shape and many segments.
    #[test]
    fn entries_agree_with_points_along_the_way() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut unit = || {
            seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (seed >> 40) as f64 / f64::from(1 << 24)
        };
        for shape in (1..=255u8).map(BlockShape) {
            for _ in 0..40 {
                let mut point = || DVec3::new(unit(), unit(), unit());
                let (a, b) = (point(), point());
                let along = (0..=2_000).map(|n| f64::from(n) / 2_000.0);
                let first = along.into_iter().find(|&s| shape.holds(a.lerp(b, s)));
                let entry = shape.enter(a, b).map(|entry| entry.share);
                match (first, entry) {
                    (Some(first), Some(entry)) => assert!((first - entry).abs() < 1.1 / 2_000.0),
                    (None, None) => {}
                    // A corner clipped between two of the points.
                    (None, Some(share)) => {
                        assert!(!shape.holds(a.lerp(b, share + 1.0 / 2_000.0)));
                    }
                    (Some(_), None) => panic!("{shape:?} {a} {b}: missed"),
                }
            }
        }
    }

    #[test]
    fn only_shaped_materials_are_packed() {
        assert!(BlockShapes::new([(3, BlockShape::CUBE), (200, BlockShape::SLAB)]).all_cubes());
        let shapes = BlockShapes::new([(5, BlockShape::SLAB), (127, BlockShape::STAIRS)]);
        assert_eq!(shapes.of(5), BlockShape::SLAB);
        assert_eq!(shapes.of(6), BlockShape::CUBE);
        let packed = shapes.packed();
        assert_eq!((packed[1], packed[31]), (0x0f00, 0xaf00_0000));
    }
}
