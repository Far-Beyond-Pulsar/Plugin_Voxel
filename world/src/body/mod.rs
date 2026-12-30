//! Free-form voxel bodies: an asteroid, a boulder, a piece that broke off
//! the ground. A [`VoxelBody`] is a box of cubic cells with no ground under
//! it and no up: what no cell holds is air on every side.
//!
//! A world ([`crate::planet`]) is a recipe evaluated where it is looked at,
//! as deep as a planet; a body is small and holds what it is made of. It
//! stores chunks of 64 cells a side, the ones the renderer draws
//! ([`tree::ChunkTree`]): a chunk of one material is one word, else 8x8x8
//! blocks of 8x8x8 cells, each air, one material, or its cells. Blocks are
//! shared copy-on-write, so a copy of a body costs its table and a dig
//! copies the blocks it touches: a field of rocks shares a few shapes and one
//! gets its own cells when it is dug.
//!
//! Every coarser level halves the cells: one is solid when half its eight
//! children are, of the material most of those have. A body is drawn whole
//! at one level, by its size on the screen.
//!
//! A smooth body ([`Surface::Smooth`]) is the same cells, each keeping the
//! distance of its lowest corner to the surface as well ([`smooth`]).
//!
//! Cell `c` spans `[c, c + 1)` voxels in the body's own frame; a piece
//! split off a body ([`VoxelBody::split`]) keeps the frame, so it stands
//! where it was.
//!
//! * [`rock`]: irregular rocks from a seed.
//! * [`smooth`]: bodies of a smooth surface.
//! * [`tree`]: a chunk as the renderer's 64-tree.

pub mod hull;
mod pieces;
pub mod rock;
pub mod smooth;
pub mod tree;

use crate::grid::Surface;
use glam::{DMat3, DVec3, IVec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Cells of a chunk's side.
pub const CHUNK: i32 = 64;
/// Cells of a block's side, and blocks of a chunk's.
pub const BLOCK: i32 = 8;
const BLOCKS: usize = 512;
/// The coarsest level is the first at most this many cells across.
const COARSEST: i32 = 8;

/// A block's cells: their occupancy, a mask a leaf (4x4x4 cells, bit `x +
/// 4 y + 16 z`; leaf `x + 2 y + 4 z`), and their materials.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cells {
    solid: [u64; 8],
    material: Materials,
    /// A smooth body's: by leaf, then bit, each cell's distance to the
    /// surface ([`crate::smooth`]).
    distance: Option<Box<[i8; BLOCKS]>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Materials {
    One(u8),
    /// By leaf, then bit (0 where the cell is air).
    Each(Box<[u8; BLOCKS]>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Block {
    Air,
    Full(u8),
    Cells(Arc<Cells>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Chunk {
    Full(u8),
    /// By `x + 8 y + 64 z`.
    Blocks(Arc<[Block; BLOCKS]>),
}

type Level = FxHashMap<IVec3, Chunk>;

/// A cell's place in its block: leaf and bit.
fn leaf_bit(c: IVec3) -> (usize, u32) {
    let c = c & IVec3::splat(BLOCK - 1);
    let leaf = (c.x >> 2) + 2 * (c.y >> 2) + 4 * (c.z >> 2);
    let bit = (c.x & 3) + 4 * (c.y & 3) + 16 * (c.z & 3);
    (leaf as usize, bit as u32)
}

/// The cell of a block at `leaf`, `bit`.
fn cell_of(leaf: usize, bit: u32) -> IVec3 {
    let (l, b) = (leaf as i32, bit as i32);
    IVec3::new(
        (l & 1) * 4 + (b & 3),
        ((l >> 1) & 1) * 4 + ((b >> 2) & 3),
        (l >> 2) * 4 + (b >> 4),
    )
}

fn chunk_of(c: IVec3) -> IVec3 {
    c.div_euclid(IVec3::splat(CHUNK))
}

/// Block `b`'s place in its chunk (block coordinates: cells over 8).
fn block_index(b: IVec3) -> usize {
    let b = b & IVec3::splat(BLOCK - 1);
    (b.x + 8 * b.y + 64 * b.z) as usize
}

fn block_at(index: usize) -> IVec3 {
    let i = index as i32;
    IVec3::new(i & 7, (i >> 3) & 7, i >> 6)
}

/// The cells of a cube of `side` cells, from its corner.
fn boxed(side: i32) -> impl Iterator<Item = IVec3> {
    (0..side)
        .flat_map(move |z| (0..side).flat_map(move |y| (0..side).map(move |x| IVec3::new(x, y, z))))
}

impl Block {
    /// The block whose cell `c` (from its corner) is `f(c)`: 0 is air.
    fn from_fn(mut f: impl FnMut(IVec3) -> u8) -> Self {
        let mut solid = [0u64; 8];
        let mut each = Box::new([0u8; BLOCKS]);
        for (leaf, mask) in solid.iter_mut().enumerate() {
            for bit in 0..64 {
                let m = f(cell_of(leaf, bit));
                if m != 0 {
                    *mask |= 1 << bit;
                    each[leaf * 64 + bit as usize] = m;
                }
            }
        }
        let mut materials = each.iter().copied().filter(|m| *m != 0);
        let Some(first) = materials.next() else {
            return Self::Air;
        };
        let one = materials.all(|m| m == first);
        if one && solid == [u64::MAX; 8] {
            return Self::Full(first);
        }
        Self::Cells(Arc::new(Cells {
            solid,
            material: if one {
                Materials::One(first)
            } else {
                Materials::Each(each)
            },
            distance: None,
        }))
    }

    /// The material of a cell (from the block's corner; 0: air).
    fn cell(&self, c: IVec3) -> u8 {
        match self {
            Self::Air => 0,
            Self::Full(m) => *m,
            Self::Cells(cells) => {
                let (leaf, bit) = leaf_bit(c);
                if cells.solid[leaf] >> bit & 1 == 0 {
                    return 0;
                }
                match &cells.material {
                    Materials::One(m) => *m,
                    Materials::Each(each) => each[leaf * 64 + bit as usize],
                }
            }
        }
    }
}

impl Chunk {
    /// The chunk of these blocks (`None`: all air).
    fn of(blocks: [Block; BLOCKS]) -> Option<Self> {
        match &blocks[0] {
            Block::Air if blocks.iter().all(|b| *b == Block::Air) => None,
            Block::Full(m) if blocks.iter().all(|b| *b == Block::Full(*m)) => Some(Self::Full(*m)),
            _ => Some(Self::Blocks(Arc::new(blocks))),
        }
    }

    fn block(&self, index: usize) -> Block {
        match self {
            Self::Full(m) => Block::Full(*m),
            Self::Blocks(blocks) => blocks[index].clone(),
        }
    }

    /// How many of the 2x2x2 cells at `c` (from its corner, even) are solid.
    fn pair_count(&self, c: IVec3) -> u8 {
        let Self::Blocks(blocks) = self else {
            return 8;
        };
        match &blocks[block_index(c / BLOCK)] {
            Block::Air => 0,
            Block::Full(_) => 8,
            Block::Cells(cells) => {
                let (leaf, bit) = leaf_bit(c);
                (cells.solid[leaf] >> bit & 0x0033_0033).count_ones() as u8
            }
        }
    }

    fn blocks(&self) -> [Block; BLOCKS] {
        match self {
            Self::Full(m) => std::array::from_fn(|_| Block::Full(*m)),
            Self::Blocks(blocks) => (**blocks).clone(),
        }
    }
}

/// What a body is made from: asked for whole boxes first.
pub trait BodyShape: Sync {
    /// The cells that may be solid, from the first to one past the last.
    fn bounds(&self) -> [IVec3; 2];
    /// The material of every cell of the cube of `size` cells at `lo` (0:
    /// air) when it is known to be one.
    fn uniform(&self, lo: IVec3, size: i32) -> Option<u8>;
    /// The material of a cell (0: air). Materials are 1 to 127.
    fn cell(&self, c: IVec3) -> u8;
    /// Of a smooth body: how deep the lowest corner of cell `c` is in the
    /// solid (cells; negative: out of it), right to about two cells, and the
    /// material there where it is in it.
    fn sample(&self, c: IVec3) -> (f64, u8) {
        let material = self.cell(c);
        (if material == 0 { -2.0 } else { 2.0 }, material)
    }
}

/// Where a ray meets a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyHit {
    /// Metres along the ray.
    pub distance: f64,
    pub cell: IVec3,
    pub material: u8,
    /// The way out of the solid there: of the side it met, or of the smooth
    /// surface (zero: it started inside).
    pub normal: DVec3,
}

/// What a body weighs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMass {
    /// Kilograms.
    pub mass: f64,
    /// In the body's frame, metres.
    pub centre: DVec3,
    /// About the centre, in the body's axes.
    pub inertia: DMat3,
}

/// What an edit did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodyEdit {
    /// The chunks it changed, by level.
    pub chunks: Vec<(u32, IVec3)>,
    /// Cells taken and cells put, by material.
    pub taken: Vec<(u8, u64)>,
    pub put: Vec<(u8, u64)>,
}

impl BodyEdit {
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

/// A free-form body (see the module doc).
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelBody {
    voxel: f64,
    surface: Surface,
    levels: Vec<Level>,
    reach: hull::Reach,
    /// Made ahead of who draws it ([`VoxelBody::make_trees`]).
    trees: tree::Trees,
}

impl VoxelBody {
    /// `shape` in cells of `voxel` metres.
    pub fn new(voxel: f64, surface: Surface, shape: &impl BodyShape) -> Self {
        let [mut lo, mut hi] = shape.bounds();
        let smooth = surface == Surface::Smooth;
        if smooth {
            // The air beside it keeps its distances.
            (lo, hi) = (lo - smooth::NEAR, hi + smooth::NEAR);
        }
        let (first, last) = (chunk_of(lo), chunk_of(hi - 1));
        let mut keys = Vec::new();
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    keys.push(IVec3::new(x, y, z));
                }
            }
        }
        let base = keys
            .into_par_iter()
            .filter_map(|key| {
                let chunk = if smooth {
                    smooth::shape_chunk(shape, key)
                } else {
                    shape_chunk(shape, key)
                };
                Some((key, chunk?))
            })
            .collect();
        Self::of_base(voxel, surface, base)
    }

    fn of_base(voxel: f64, surface: Surface, base: Level) -> Self {
        let smooth = surface == Surface::Smooth;
        let mut body = Self {
            voxel,
            surface,
            reach: hull::Reach::of(&base, smooth),
            levels: vec![base],
            trees: Default::default(),
        };
        while body.levels.len() < 32 {
            let level = body.levels.len() - 1;
            let bounds = if smooth {
                hull::Reach::of(&body.levels[level], false).bounds()
            } else {
                body.bounds_at(level)
            };
            let Some([lo, hi]) = bounds else {
                break;
            };
            if (hi - lo).max_element() <= COARSEST {
                break;
            }
            let fine = &body.levels[level];
            let keys: FxHashSet<IVec3> = fine
                .keys()
                .flat_map(|key| {
                    // What is near a smooth surface is near more of the
                    // coarser cells.
                    let around = if smooth { 3 } else { 1 };
                    boxed(around).map(move |c| (*key + c - around / 2).div_euclid(IVec3::splat(2)))
                })
                .collect();
            let coarse = keys
                .into_par_iter()
                .filter_map(|key| {
                    let blocks =
                        std::array::from_fn(|i| body.coarse_block(fine, key * 8 + block_at(i)));
                    Some((key, Chunk::of(blocks)?))
                })
                .collect::<Level>();
            if coarse.is_empty() || (smooth && !coarse.values().any(Chunk::any_solid)) {
                break;
            }
            body.levels.push(coarse);
        }
        body
    }

    /// The side of a cell, metres.
    pub fn voxel(&self) -> f64 {
        self.voxel
    }

    /// How its surface runs through its cells.
    pub fn surface(&self) -> Surface {
        self.surface
    }

    pub fn is_smooth(&self) -> bool {
        self.surface == Surface::Smooth
    }

    pub fn is_empty(&self) -> bool {
        self.reach.bounds().is_none()
    }

    /// Its levels of detail: level `l`'s cells are `2^l` voxels.
    pub fn levels(&self) -> u32 {
        self.levels.len() as u32
    }

    /// The chunks of `level` that hold anything.
    pub fn chunks(&self, level: u32) -> impl Iterator<Item = IVec3> + '_ {
        let level = &self.levels[level as usize];
        level
            .keys()
            .copied()
            .filter(move |key| !self.is_smooth() || smooth::shows(level, *key))
    }

    /// The box of `level`'s solid blocks, in its cells, from the first to one
    /// past the last.
    fn bounds_at(&self, level: usize) -> Option<[IVec3; 2]> {
        self.levels[level]
            .iter()
            .flat_map(|(key, chunk)| {
                let whole = matches!(chunk, Chunk::Full(_));
                (0..if whole { 1 } else { BLOCKS }).filter_map(move |i| {
                    let lo = *key * CHUNK + block_at(i) * BLOCK;
                    let size = IVec3::splat(if whole { CHUNK } else { BLOCK });
                    (chunk.block(i) != Block::Air).then_some([lo, lo + size])
                })
            })
            .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
    }

    /// The box of `level`'s chunks that hold anything, from the first to one
    /// past the last.
    pub fn chunk_box(&self, level: u32) -> Option<[IVec3; 2]> {
        self.chunks(level)
            .map(|key| [key, key + 1])
            .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
    }

    /// The box holding it, metres in its frame.
    pub fn bounds(&self) -> Option<[DVec3; 2]> {
        let bounds = self.reach.bounds()?;
        Some(bounds.map(|corner| corner.as_dvec3() * self.voxel))
    }

    /// The solid around it whose sides face 26 ways ([`hull`]).
    pub fn hull(&self) -> Option<hull::Hull> {
        self.reach.hull()
    }

    /// The material of a voxel, if it is solid.
    pub fn material(&self, c: IVec3) -> Option<u8> {
        let chunk = self.levels[0].get(&chunk_of(c))?;
        let block = c.div_euclid(IVec3::splat(BLOCK));
        Some(
            chunk
                .block(block_index(block))
                .cell(c & IVec3::splat(BLOCK - 1)),
        )
        .filter(|m| *m != 0)
    }

    /// What it is made of at a point of its frame (metres), if that is in it.
    pub fn material_at(&self, p: DVec3) -> Option<u8> {
        let p = p / self.voxel;
        if self.is_smooth() {
            return smooth::material_at(&self.levels[0], p);
        }
        self.material(p.floor().as_ivec3())
    }

    /// Whether a point of its frame (metres) is in it.
    pub fn solid(&self, p: DVec3) -> bool {
        self.material_at(p).is_some()
    }

    /// One of its voxels.
    pub fn any_voxel(&self) -> Option<IVec3> {
        let level = &self.levels[0];
        let key = level
            .iter()
            .filter(|(_, chunk)| chunk.any_solid())
            .map(|(key, _)| *key)
            .min_by_key(|key| key.to_array())?;
        let chunk = &level[&key];
        (0..BLOCKS).find_map(|i| {
            let at = key * CHUNK + block_at(i) * BLOCK;
            match chunk.block(i) {
                Block::Air => None,
                Block::Full(_) => Some(at),
                Block::Cells(cells) => {
                    let leaf = cells.solid.iter().position(|mask| *mask != 0)?;
                    Some(at + cell_of(leaf, cells.solid[leaf].trailing_zeros()))
                }
            }
        })
    }

    /// Block `b` of the level over `fine`.
    fn coarse_block(&self, fine: &Level, b: IVec3) -> Block {
        if self.is_smooth() {
            smooth::coarse_block(fine, b)
        } else {
            coarse_block(fine, b)
        }
    }

    /// Give every voxel of the box from `lo` to one before `hi` the material
    /// `f(voxel, its material)` (0: air), in a body of blocks.
    fn edit(&mut self, lo: IVec3, hi: IVec3, f: impl Fn(IVec3, u8) -> u8) -> BodyEdit {
        self.edit_blocks(lo, hi, |corner, old| {
            Block::from_fn(|c| {
                let (cell, was) = (corner + c, old.cell(c));
                if cell.cmplt(lo).any() || cell.cmpge(hi).any() {
                    return was;
                }
                f(cell, was)
            })
        })
    }

    /// Gives every block that the box from `lo` to one before `hi` meets
    /// what `f(its first voxel, it)` says.
    fn edit_blocks(
        &mut self,
        lo: IVec3,
        hi: IVec3,
        f: impl Fn(IVec3, &Block) -> Block,
    ) -> BodyEdit {
        self.trees = Default::default();
        let mut counts = [[0u64; 256]; 2];
        let mut blocks = FxHashSet::default();
        let (first, last) = (chunk_of(lo), chunk_of(hi - 1));
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    self.edit_chunk(IVec3::new(x, y, z), [lo, hi], &f, &mut counts, &mut blocks);
                }
            }
        }
        let listed = |counts: &[u64; 256]| {
            let used = counts.iter().enumerate().filter(|(_, n)| **n > 0);
            used.map(|(m, n)| (m as u8, *n)).collect::<Vec<_>>()
        };
        let mut edit = BodyEdit {
            taken: listed(&counts[0]),
            put: listed(&counts[1]),
            ..Default::default()
        };
        let whole = self.levels.len();
        for level in 0..whole {
            let mut keys: Vec<IVec3> = blocks
                .iter()
                .map(|b: &IVec3| b.div_euclid(IVec3::splat(8)))
                .collect();
            keys.sort_unstable_by_key(|k| k.to_array());
            keys.dedup();
            edit.chunks
                .extend(keys.into_iter().map(|key| (level as u32, key)));
            if level + 1 == whole {
                break;
            }
            // A smooth surface's distances reach the blocks beside.
            let smooth = self.is_smooth();
            let around = if smooth { 3 } else { 1 };
            let above: FxHashSet<IVec3> = blocks
                .iter()
                .flat_map(|b| {
                    boxed(around).map(move |c| (*b + c - around / 2).div_euclid(IVec3::splat(2)))
                })
                .collect();
            let made: Vec<(IVec3, Block)> = above
                .into_iter()
                .map(|b| (b, self.coarse_block(&self.levels[level], b)))
                .collect();
            let coarse = &mut self.levels[level + 1];
            blocks = made
                .into_iter()
                .filter_map(|(b, block)| set_block(coarse, b, block).then_some(b))
                .collect();
        }
        self.reach = hull::Reach::of(&self.levels[0], self.is_smooth());
        edit
    }

    fn edit_chunk(
        &mut self,
        key: IVec3,
        [lo, hi]: [IVec3; 2],
        f: &impl Fn(IVec3, &Block) -> Block,
        counts: &mut [[u64; 256]; 2],
        changed: &mut FxHashSet<IVec3>,
    ) {
        let corner = key * CHUNK;
        let first = (lo - corner).max(IVec3::ZERO) / BLOCK;
        let last = (hi - 1 - corner).min(IVec3::splat(CHUNK - 1)) / BLOCK;
        let mut blocks = self.levels[0]
            .get(&key)
            .map_or_else(|| std::array::from_fn(|_| Block::Air), Chunk::blocks);
        let mut any = false;
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    let b = IVec3::new(x, y, z);
                    let at = corner + b * BLOCK;
                    let old = &blocks[block_index(b)];
                    let new = f(at, old);
                    for c in boxed(BLOCK) {
                        let (was, now) = (old.cell(c), new.cell(c));
                        if was != now {
                            counts[0][usize::from(was)] += 1;
                            counts[1][usize::from(now)] += 1;
                        }
                    }
                    if new != *old {
                        blocks[block_index(b)] = new;
                        changed.insert(key * 8 + b);
                        any = true;
                    }
                }
            }
        }
        counts[0][0] = 0;
        counts[1][0] = 0;
        if any {
            match Chunk::of(blocks) {
                Some(chunk) => self.levels[0].insert(key, chunk),
                None => self.levels[0].remove(&key),
            };
        }
    }

    /// Dig the ball about `centre` (metres in its frame), or fill it with
    /// `material`.
    pub fn ball(&mut self, centre: DVec3, radius: f64, material: Option<u8>) -> BodyEdit {
        let (at, r) = (centre / self.voxel, radius / self.voxel);
        if self.is_smooth() {
            return self.smooth_ball(at, r, material);
        }
        let inside = |c: IVec3| (c.as_dvec3() + 0.5 - at).length_squared() <= r * r;
        self.edit(
            (at - r).floor().as_ivec3(),
            (at + r).ceil().as_ivec3() + 1,
            |c, was| match material {
                _ if !inside(c) => was,
                None => 0,
                Some(_) if was != 0 => was,
                Some(material) => material,
            },
        )
    }

    /// The first voxel a ray meets within `reach` metres; `dir` is a unit
    /// vector, both in its frame.
    pub fn raycast(&self, origin: DVec3, dir: DVec3, reach: f64) -> Option<BodyHit> {
        let [lo, hi] = self.bounds()?;
        // Along an axis it does not move on, a ray never reaches a side.
        let way = DVec3::select(dir.cmpeq(DVec3::ZERO), DVec3::splat(1e-300), dir);
        let inv = way.recip();
        let (a, b) = ((lo - origin) * inv, (hi - origin) * inv);
        let (near, far) = (a.min(b), a.max(b));
        let (enter, leave) = (near.max_element(), far.min_element().min(reach));
        if enter > leave || leave < 0.0 {
            return None;
        }
        let forward = way.cmpgt(DVec3::ZERO);
        let (o, inv, end) = (origin / self.voxel, inv, leave / self.voxel);
        let mut t = enter.max(0.0) / self.voxel;
        let mut axis = (enter >= 0.0).then(|| {
            near.to_array()
                .iter()
                .position(|v| *v == enter)
                .unwrap_or(0)
        });
        let bounds = [lo, hi].map(|v| (v / self.voxel).round().as_ivec3());
        let mut c = (o + dir * t)
            .floor()
            .as_ivec3()
            .clamp(bounds[0], bounds[1] - 1);
        // Whether the ray has not left the cell it starts in.
        let mut started = axis.is_none();
        loop {
            // The empty cube holding the cell, or the cell.
            let size = match self.levels[0].get(&chunk_of(c)) {
                None => CHUNK,
                Some(chunk) => {
                    let block = chunk.block(block_index(c.div_euclid(IVec3::splat(BLOCK))));
                    let material = block.cell(c & IVec3::splat(BLOCK - 1));
                    if self.is_smooth() {
                        if block != Block::Air {
                            let corner = c.as_dvec3();
                            let side = DVec3::select(forward, corner + 1.0, corner);
                            let leave = ((side - o) * inv).min_element().clamp(t, end.max(t));
                            if let Some(hit) = self.smooth_hit(c, [o, dir], [t, leave], started) {
                                return Some(hit);
                            }
                        }
                    } else if material != 0 {
                        let normal = axis.map_or(DVec3::ZERO, |a: usize| {
                            let mut n = DVec3::ZERO;
                            n[a] = if forward.test(a) { -1.0 } else { 1.0 };
                            n
                        });
                        return Some(BodyHit {
                            distance: t * self.voxel,
                            cell: c,
                            material,
                            normal,
                        });
                    }
                    if block == Block::Air {
                        BLOCK
                    } else {
                        1
                    }
                }
            };
            let corner = c.div_euclid(IVec3::splat(size)) * size;
            let side = DVec3::select(forward, (corner + size).as_dvec3(), corner.as_dvec3());
            let to = (side - o) * inv;
            let next = to.min_element();
            if next >= end {
                return None;
            }
            let a = to.to_array().iter().position(|v| *v == next)?;
            t = next.max(t);
            c = (o + dir * t)
                .floor()
                .as_ivec3()
                .clamp(corner, corner + size - 1);
            c[a] = if forward.test(a) {
                corner[a] + size
            } else {
                corner[a] - 1
            };
            axis = Some(a);
            started = false;
            if c.cmplt(bounds[0]).any() || c.cmpge(bounds[1]).any() {
                return None;
            }
        }
    }

    /// Its cubes of one material: their first voxel, side and material
    /// (whole chunks and blocks, else voxels).
    fn cubes(&self, mut each: impl FnMut(IVec3, i32, u8)) {
        for (key, chunk) in &self.levels[0] {
            let corner = *key * CHUNK;
            let Chunk::Blocks(blocks) = chunk else {
                each(corner, CHUNK, chunk.block(0).cell(IVec3::ZERO));
                continue;
            };
            for (i, block) in blocks.iter().enumerate() {
                let at = corner + block_at(i) * BLOCK;
                match block {
                    Block::Air => {}
                    Block::Full(m) => each(at, BLOCK, *m),
                    Block::Cells(cells) => {
                        for (leaf, &mask) in cells.solid.iter().enumerate() {
                            let mut left = mask;
                            while left != 0 {
                                let c = cell_of(leaf, left.trailing_zeros());
                                left &= left - 1;
                                each(at + c, 1, block.cell(c));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Its solid voxels but those deep inside: every block (8 voxels a side)
    /// that is not full, or touches one that is not. What collides with it
    /// meets no other. A smooth body's are those solid throughout: they lie
    /// under its [`Self::skin`].
    pub fn shell(&self) -> Vec<IVec3> {
        let full = |b: IVec3| {
            let chunk = b.div_euclid(IVec3::splat(BLOCK));
            match self.levels[0].get(&chunk) {
                None => false,
                Some(Chunk::Full(_)) => true,
                Some(Chunk::Blocks(blocks)) => matches!(blocks[block_index(b)], Block::Full(_)),
            }
        };
        let ways = [IVec3::X, IVec3::Y, IVec3::Z];
        let deep = |b: IVec3| ways.iter().all(|&way| full(b + way) && full(b - way));
        let mut cells = Vec::new();
        self.cubes(|lo, size, _| {
            if size == 1 {
                cells.push(lo);
                return;
            }
            // Under a smooth surface the cells near it are enough: they stop
            // what got through it.
            if self.is_smooth() {
                return;
            }
            let first = lo / BLOCK;
            for b in boxed(size / BLOCK) {
                if !deep(first + b) {
                    let corner = (first + b) * BLOCK;
                    cells.extend(boxed(BLOCK).map(|c| corner + c));
                }
            }
        });
        if self.is_smooth() {
            return self.whole_cells(cells);
        }
        cells
    }

    /// Its solid voxels.
    pub fn voxels(&self) -> u64 {
        let mut n = 0;
        self.cubes(|_, size, _| n += (size as u64).pow(3));
        n
    }

    /// What it weighs, a material `m` weighing `density(m)` kg a cubic metre.
    pub fn mass(&self, density: impl Fn(u8) -> f64) -> Option<BodyMass> {
        let mut cubes = Vec::new();
        let (mut mass, mut moment) = (0.0, DVec3::ZERO);
        // A smooth body's voxel is about its sample.
        let shift = if self.is_smooth() { -0.5 } else { 0.0 };
        self.cubes(|lo, size, material| {
            let side = f64::from(size) * self.voxel;
            let m = side.powi(3) * density(material);
            let centre = (lo.as_dvec3() + shift) * self.voxel + side * 0.5;
            mass += m;
            moment += centre * m;
            cubes.push((centre, side, m));
        });
        if mass <= 0.0 {
            return None;
        }
        let centre = moment / mass;
        // A cube's own inertia is m s^2 / 6 about any axis; the rest is where
        // it is (the parallel axis theorem).
        let inertia = cubes.iter().fold(DMat3::ZERO, |sum, &(at, side, m)| {
            let d = at - centre;
            let outer = DMat3::from_cols(d * d.x, d * d.y, d * d.z);
            let own = m * side * side / 6.0 + m * d.length_squared();
            sum + DMat3::from_diagonal(DVec3::splat(own)) - outer * m
        });
        Some(BodyMass {
            mass,
            centre,
            inertia,
        })
    }
}

fn shape_chunk(shape: &impl BodyShape, key: IVec3) -> Option<Chunk> {
    let corner = key * CHUNK;
    if let Some(m) = shape.uniform(corner, CHUNK) {
        return (m != 0).then_some(Chunk::Full(m));
    }
    Chunk::of(std::array::from_fn(|i| {
        let at = corner + block_at(i) * BLOCK;
        match shape.uniform(at, BLOCK) {
            Some(0) => Block::Air,
            Some(m) => Block::Full(m),
            None => {
                let leaves: [Option<u8>; 8] =
                    std::array::from_fn(|leaf| shape.uniform(at + cell_of(leaf, 0), BLOCK / 2));
                Block::from_fn(|c| leaves[leaf_bit(c).0].unwrap_or_else(|| shape.cell(at + c)))
            }
        }
    }))
}

/// Block `b` of a level (block coordinates).
fn block_of(level: &Level, b: IVec3) -> Block {
    level
        .get(&b.div_euclid(IVec3::splat(8)))
        .map_or(Block::Air, |chunk| chunk.block(block_index(b)))
}

/// Puts a block in a level; whether that changed it.
fn set_block(level: &mut Level, b: IVec3, block: Block) -> bool {
    let key = b.div_euclid(IVec3::splat(8));
    if block_of(level, b) == block {
        return false;
    }
    let mut blocks = level
        .get(&key)
        .map_or_else(|| std::array::from_fn(|_| Block::Air), Chunk::blocks);
    blocks[block_index(b)] = block;
    match Chunk::of(blocks) {
        Some(chunk) => level.insert(key, chunk),
        None => level.remove(&key),
    };
    true
}

/// Block `b` of the level over `fine`: each cell solid when half its eight
/// children are, of the material most of those have (the lower on a tie).
fn coarse_block(fine: &Level, b: IVec3) -> Block {
    let children: [Block; 8] = std::array::from_fn(|i| {
        let i = i as i32;
        block_of(fine, b * 2 + IVec3::new(i & 1, (i >> 1) & 1, i >> 2))
    });
    match &children[0] {
        first @ (Block::Air | Block::Full(_)) if children.iter().all(|c| c == first) => {
            first.clone()
        }
        _ => Block::from_fn(|c| {
            let child = &children[((c.x >> 2) + 2 * (c.y >> 2) + 4 * (c.z >> 2)) as usize];
            let at = (c & IVec3::splat(3)) * 2;
            let kinds: [u8; 8] = std::array::from_fn(|i| {
                let i = i as i32;
                child.cell(at + IVec3::new(i & 1, (i >> 1) & 1, i >> 2))
            });
            if kinds.iter().filter(|m| **m != 0).count() < 4 {
                return 0;
            }
            let of = |m: u8| kinds.iter().filter(|k| **k == m).count();
            kinds
                .into_iter()
                .filter(|m| *m != 0)
                .max_by_key(|m| (of(*m), std::cmp::Reverse(*m)))
                .unwrap_or(0)
        }),
    }
}

#[cfg(test)]
mod tests;
