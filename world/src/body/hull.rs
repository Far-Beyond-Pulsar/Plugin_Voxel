//! A body's hull: how far its voxels reach along 26 directions (across a
//! cube's faces, edges and corners), and the solid those planes enclose. A
//! rock fills some half of what its box covers of a view and nine tenths of
//! what its hull does, so a drawer that starts from the hull walks the rays
//! that meet something.

use super::*;
use glam::Vec3;

/// The directions: a cell's step along each axis.
fn ways() -> impl Iterator<Item = IVec3> {
    boxed(3).map(|c| c - 1).filter(|way| *way != IVec3::ZERO)
}

const WAYS: usize = 26;

/// How far a body reaches along each of [`ways`], in voxels along its steps
/// (`way.dot(corner)`): exact, to the corner of a voxel.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Reach([i32; WAYS]);

/// How far the cube of `size` cells at `lo` reaches along `way`.
fn reach_of(lo: IVec3, size: i32, way: IVec3) -> i32 {
    way.dot(lo) + way.max(IVec3::ZERO).element_sum() * size
}

impl Reach {
    /// Of a level's solid cells; of a smooth one's, `smooth`, the surface may
    /// be up to a cell further than each sample.
    pub fn of(level: &Level, smooth: bool) -> Self {
        let past = i32::from(smooth);
        let reach_of = |lo: IVec3, size: i32, way: IVec3| reach_of(lo - past, size + past, way);
        let ways: Vec<IVec3> = ways().collect();
        let mut reach = [i32::MIN; WAYS];
        // Along which ways a cube could reach further than anything so far.
        let further = |reach: &[i32; WAYS], among: u32, lo: IVec3, size: i32| {
            let mut open = 0;
            for (i, way) in ways.iter().enumerate() {
                if among >> i & 1 == 1 && reach_of(lo, size, *way) > reach[i] {
                    open |= 1 << i;
                }
            }
            open
        };
        let take = |reach: &mut [i32; WAYS], among: u32, lo: IVec3, size: i32| {
            for (i, way) in ways.iter().enumerate() {
                if among >> i & 1 == 1 {
                    reach[i] = reach[i].max(reach_of(lo, size, *way));
                }
            }
        };
        for (key, chunk) in level {
            let corner = *key * CHUNK;
            let open = further(&reach, u32::MAX, corner, CHUNK);
            let blocks = match chunk {
                _ if open == 0 => continue,
                Chunk::Full(_) => {
                    take(&mut reach, open, corner, CHUNK);
                    continue;
                }
                Chunk::Blocks(blocks) => blocks,
            };
            for (i, block) in blocks.iter().enumerate() {
                if *block == Block::Air {
                    continue;
                }
                let lo = corner + block_at(i) * BLOCK;
                let open = further(&reach, open, lo, BLOCK);
                let cells = match block {
                    _ if open == 0 => continue,
                    Block::Cells(cells) if cells.solid == [0; 8] => continue,
                    Block::Cells(cells) => cells,
                    _ => {
                        take(&mut reach, open, lo, BLOCK);
                        continue;
                    }
                };
                for (leaf, &mask) in cells.solid.iter().enumerate() {
                    let open = match mask {
                        0 => 0,
                        _ => further(&reach, open, lo + cell_of(leaf, 0), BLOCK / 2),
                    };
                    let mut bits = if open == 0 { 0 } else { mask };
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        take(&mut reach, open, lo + cell_of(leaf, bit), 1);
                    }
                }
            }
        }
        Self(reach)
    }

    /// The box of the voxels, from the first to one past the last.
    pub fn bounds(&self) -> Option<[IVec3; 2]> {
        let along = |way: IVec3| ways().position(|w| w == way).map(|i| self.0[i]);
        let mut corners = [IVec3::ZERO; 2];
        for (axis, way) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            let (most, least) = (along(way)?, along(-way)?);
            if most == i32::MIN {
                return None;
            }
            corners[0][axis] = -least;
            corners[1][axis] = most;
        }
        Some(corners)
    }

    /// The solid these planes enclose (`None`: of no voxel).
    pub fn hull(&self) -> Option<Hull> {
        let [lo, hi] = self.bounds()?.map(|c| c.as_dvec3());
        let mut solid = Solid::cube(lo, hi);
        for (way, reach) in ways().zip(self.0) {
            if way.abs().element_sum() > 1 {
                solid.cut(way.as_dvec3(), f64::from(reach));
            }
        }
        Some(solid.hull())
    }
}

/// A convex solid around a body, in its voxels from its origin.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hull {
    pub corners: Vec<Vec3>,
    /// Its sides, by corner, counter-clockwise from outside.
    pub triangles: Vec<[u32; 3]>,
}

/// A convex solid being cut: its corners (some no side has any more) and its
/// sides, each a ring of corners counter-clockwise from outside.
struct Solid {
    corners: Vec<DVec3>,
    sides: Vec<Vec<u32>>,
}

impl Solid {
    fn cube(lo: DVec3, hi: DVec3) -> Self {
        let corner = |i: i32| {
            let c = DVec3::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2));
            lo + (hi - lo) * c
        };
        Self {
            corners: (0..8).map(corner).collect(),
            sides: vec![
                vec![0, 4, 6, 2],
                vec![1, 3, 7, 5],
                vec![0, 1, 5, 4],
                vec![2, 6, 7, 3],
                vec![0, 2, 3, 1],
                vec![4, 5, 7, 6],
            ],
        }
    }

    /// Takes off what is further than `reach` along `way`.
    fn cut(&mut self, way: DVec3, reach: f64) {
        // Corners this near the plane are on it.
        const ON: f64 = 1e-6;
        let mut past: Vec<f64> = self.corners.iter().map(|c| way.dot(*c) - reach).collect();
        if past.iter().all(|d| *d <= ON) {
            return;
        }
        // The corner each cut edge gets, the same for the two sides it is of.
        let mut made: FxHashMap<[u32; 2], u32> = FxHashMap::default();
        let mut rim: Vec<u32> = Vec::new();
        let mut sides = Vec::with_capacity(self.sides.len() + 1);
        for side in &self.sides {
            let mut kept: Vec<u32> = Vec::with_capacity(side.len() + 1);
            for (i, &a) in side.iter().enumerate() {
                let b = side[(i + 1) % side.len()];
                let (from, to) = (past[a as usize], past[b as usize]);
                if from <= ON {
                    kept.push(a);
                    if from >= -ON {
                        rim.push(a);
                    }
                }
                if (from < -ON && to > ON) || (from > ON && to < -ON) {
                    let corner = *made.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                        let [a, b] = [a, b].map(|c| self.corners[c as usize]);
                        self.corners.push(a + (b - a) * (from / (from - to)));
                        past.push(0.0);
                        self.corners.len() as u32 - 1
                    });
                    kept.push(corner);
                    rim.push(corner);
                }
            }
            if kept.len() > 2 {
                sides.push(kept);
            }
        }
        rim.sort_unstable();
        rim.dedup();
        // The new side: the cut's corners in the order they lie around it.
        if rim.len() > 2 {
            let at = |c: &u32| self.corners[*c as usize];
            let middle = rim.iter().map(at).sum::<DVec3>() / rim.len() as f64;
            let u = way.normalize().any_orthonormal_vector();
            let v = way.normalize().cross(u);
            let angle = |c: &u32| {
                let d = at(c) - middle;
                d.dot(v).atan2(d.dot(u))
            };
            rim.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
            sides.push(rim);
        }
        self.sides = sides;
    }

    fn hull(self) -> Hull {
        let mut number = vec![u32::MAX; self.corners.len()];
        let mut corners = Vec::new();
        let mut triangles = Vec::new();
        for side in &self.sides {
            for &c in side {
                if number[c as usize] == u32::MAX {
                    number[c as usize] = corners.len() as u32;
                    corners.push(self.corners[c as usize].as_vec3());
                }
            }
            for pair in side[1..].windows(2) {
                triangles.push([side[0], pair[0], pair[1]].map(|c| number[c as usize]));
            }
        }
        Hull { corners, triangles }
    }
}
