//! Bodies of a smooth surface: what [`crate::smooth`] is to a world.
//!
//! A cell's sample is at its lowest corner and keeps its signed distance to
//! the surface, in 64ths of its level's cell and to about two cells; the
//! surface runs where the trilinear blend of a cell's eight corners is zero.
//! A block of samples all further than that is air or full, as a block body's
//! is, so the air beside the surface is stored and the rest is not. So no
//! corner of a cell in a block of air is solid.
//!
//! A level's samples are every other sample of the finer level, its distances
//! half as many of the larger cells. Those the finer level did not keep (over
//! one coarser cell) are measured from the samples around them that it did.

use super::*;
use crate::smooth::{self, Corners, CELL, FAR};
use glam::Vec3;

/// Cells beside the surface whose samples keep their distances.
pub(super) const NEAR: i32 = 3;

/// A sample: its distance ([`crate::smooth`]) and its material (0: air).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sample {
    pub distance: i32,
    pub material: u8,
}

const AIR: Sample = Sample {
    distance: -FAR,
    material: 0,
};

fn full(material: u8) -> Sample {
    Sample {
        distance: FAR,
        material,
    }
}

/// Corner `i` of a cell, in [`Corners`]' order.
fn corner(i: usize) -> IVec3 {
    let i = i as i32;
    IVec3::new(i & 1, i >> 1 & 1, i >> 2)
}

impl Block {
    /// The block whose cell `c` (from its corner) has the sample `f(c)`.
    pub(super) fn from_samples(mut f: impl FnMut(IVec3) -> Sample) -> Self {
        let mut distance = Box::new([0i8; BLOCKS]);
        let (mut least, mut most) = (FAR, -FAR);
        let block = Self::from_fn(|c| {
            let (leaf, bit) = leaf_bit(c);
            let sample = f(c);
            (least, most) = (least.min(sample.distance), most.max(sample.distance));
            distance[leaf * 64 + bit as usize] = sample.distance as i8;
            if sample.distance > 0 {
                sample.material.max(1)
            } else {
                0
            }
        });
        if most <= -FAR {
            return Self::Air;
        }
        let (solid, material) = match block {
            Self::Full(m) if least >= FAR => return Self::Full(m),
            Self::Full(m) => ([u64::MAX; 8], Materials::One(m)),
            Self::Air => ([0; 8], Materials::One(0)),
            Self::Cells(cells) => {
                let cells = Arc::unwrap_or_clone(cells);
                (cells.solid, cells.material)
            }
        };
        Self::Cells(Arc::new(Cells {
            solid,
            material,
            distance: Some(distance),
        }))
    }

    /// The sample of a cell (from the block's corner).
    pub(super) fn sample(&self, c: IVec3) -> Sample {
        match self {
            Self::Air => AIR,
            Self::Full(m) => full(*m),
            Self::Cells(cells) => {
                let (leaf, bit) = leaf_bit(c);
                let material = self.cell(c);
                let distance = match &cells.distance {
                    Some(each) => each[leaf * 64 + bit as usize].into(),
                    None if material == 0 => -FAR,
                    None => FAR,
                };
                Sample { distance, material }
            }
        }
    }
}

impl Chunk {
    fn sample(&self, c: IVec3) -> Sample {
        match self {
            Self::Full(m) => full(*m),
            Self::Blocks(blocks) => blocks[block_index(c >> 3)].sample(c & IVec3::splat(BLOCK - 1)),
        }
    }

    pub(super) fn any_solid(&self) -> bool {
        match self {
            Self::Full(_) => true,
            Self::Blocks(blocks) => blocks.iter().any(|block| match block {
                Block::Air => false,
                Block::Full(_) => true,
                Block::Cells(cells) => cells.solid != [0; 8],
            }),
        }
    }

    /// Whether any cell is solid that is the first along each axis of `along`
    /// that is not 0.
    fn solid_first(&self, along: IVec3) -> bool {
        let Self::Blocks(blocks) = self else {
            return true;
        };
        // The cells of a leaf that are the first along an axis.
        const FIRST: [u64; 3] = [0x1111_1111_1111_1111, 0x000f_000f_000f_000f, 0xffff];
        let mut cells_of = u64::MAX;
        for (axis, first) in FIRST.into_iter().enumerate() {
            if along[axis] != 0 {
                cells_of &= first;
            }
        }
        let first = |at: IVec3| (at * along) == IVec3::ZERO;
        let mut near = (0..BLOCKS).filter(|&i| first(block_at(i)));
        near.any(|i| match &blocks[i] {
            Block::Air => false,
            Block::Full(_) => true,
            Block::Cells(cells) => {
                (0..8).any(|leaf| first(cell_of(leaf, 0)) && cells.solid[leaf] & cells_of != 0)
            }
        })
    }
}

/// Whether any of the surface or the solid is in the cells of chunk `key`:
/// its cells' corners are its own samples and the first ones of the chunks
/// past it.
pub(super) fn shows(level: &Level, key: IVec3) -> bool {
    level.get(&key).is_some_and(Chunk::any_solid)
        || (1..8).map(corner).any(|to| {
            level
                .get(&(key + to))
                .is_some_and(|chunk| chunk.solid_first(to))
        })
}

/// Reads samples of a level, the next mostly from the chunk of the last.
struct Reader<'a> {
    level: &'a Level,
    key: IVec3,
    chunk: Option<&'a Chunk>,
}

impl<'a> Reader<'a> {
    fn new(level: &'a Level) -> Self {
        let key = IVec3::ZERO;
        Self {
            level,
            key,
            chunk: level.get(&key),
        }
    }

    fn chunk(&mut self, c: IVec3) -> Option<&'a Chunk> {
        let key = chunk_of(c);
        if key != self.key {
            (self.key, self.chunk) = (key, self.level.get(&key));
        }
        self.chunk
    }

    fn sample(&mut self, c: IVec3) -> Sample {
        self.chunk(c)
            .map_or(AIR, |chunk| chunk.sample(c & IVec3::splat(CHUNK - 1)))
    }

    /// The distances of cell `c`'s corners.
    fn corners(&mut self, c: IVec3) -> Corners {
        std::array::from_fn(|i| self.sample(c + corner(i)).distance)
    }

    /// The solid corner of cell `c` that counts for most at `p` of it.
    fn nearest_solid(&mut self, c: IVec3, p: DVec3) -> Option<(IVec3, u8)> {
        let weight = |i: usize| {
            let at = corner(i).as_dvec3();
            (DVec3::ONE - (p - at).abs()).element_product()
        };
        let solid = (0..8).filter_map(|i| {
            let at = c + corner(i);
            Some(self.sample(at).material)
                .filter(|m| *m != 0)
                .map(|m| (weight(i), at, m))
        });
        solid
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, at, m)| (at, m))
    }
}

pub(super) fn shape_chunk(shape: &impl BodyShape, key: IVec3) -> Option<Chunk> {
    // One material, as far out as a sample of it could tell.
    let uniform = |lo: IVec3, size: i32| shape.uniform(lo - NEAR, size + 2 * NEAR);
    let at = key * CHUNK;
    if let Some(m) = uniform(at, CHUNK) {
        return (m != 0).then_some(Chunk::Full(m));
    }
    Chunk::of(std::array::from_fn(|i| {
        let at = at + block_at(i) * BLOCK;
        match uniform(at, BLOCK) {
            Some(0) => Block::Air,
            Some(m) => Block::Full(m),
            None => Block::from_samples(|c| {
                let (depth, material) = shape.sample(at + c);
                Sample {
                    distance: smooth::signed((depth * f64::from(CELL)) as f32, depth > 0.0, FAR),
                    material,
                }
            }),
        }
    }))
}

/// The samples of a block and those around it, whose distances are known up
/// to some way from the surface and past it are only solid or air.
struct Around {
    /// `None`: only its side is known.
    known: Box<[Option<i32>; Self::COUNT]>,
    solid: Box<[bool; Self::COUNT]>,
}

impl Around {
    const SIDE: i32 = BLOCK + 2;
    const COUNT: usize = (Self::SIDE * Self::SIDE * Self::SIDE) as usize;

    fn index(c: IVec3) -> usize {
        let c = c + 1;
        (c.x + Self::SIDE * (c.y + Self::SIDE * c.z)) as usize
    }

    /// `f(c)` for the cells from -1 to 8: the distance, if it is known, and
    /// whether it is solid.
    fn of(mut f: impl FnMut(IVec3) -> (Option<i32>, bool)) -> Self {
        let mut around = Self {
            known: Box::new([None; Self::COUNT]),
            solid: Box::new([false; Self::COUNT]),
        };
        for c in boxed(Self::SIDE) {
            let at = Self::index(c - 1);
            (around.known[at], around.solid[at]) = f(c - 1);
        }
        around
    }

    /// The distance of the block's sample `c`: its own, or as far as the
    /// samples beside it say. `least` is the largest that would be known.
    fn distance(&self, c: IVec3, least: i32) -> i32 {
        let at = Self::index(c);
        if let Some(distance) = self.known[at] {
            return distance;
        }
        let solid = self.solid[at];
        let mut far = FAR as f32;
        for step in boxed(3).map(|step| step - 1) {
            let beside = Self::index(c + step);
            let way = (step.length_squared() as f32).sqrt() * CELL as f32;
            if self.solid[beside] != solid {
                // The surface is on the way there.
                far = far.min(way);
            } else if let Some(distance) = self.known[beside] {
                far = far.min(way + distance.abs() as f32);
            }
        }
        smooth::signed(
            far.max(least as f32) * if solid { 1.0 } else { -1.0 },
            solid,
            FAR,
        )
    }
}

/// Block `b` of the level over `fine`.
pub(super) fn coarse_block(fine: &Level, b: IVec3) -> Block {
    // The finer blocks its samples and those around them are of.
    let first = block_of(fine, b * 2);
    if first == Block::Air || matches!(first, Block::Full(_)) {
        let mut near = boxed(4).map(|c| block_of(fine, b * 2 + c - 1));
        if near.all(|block| block == first) {
            return first;
        }
    }
    let mut fine = Reader::new(fine);
    let mut materials = [0u8; BLOCKS];
    let around = Around::of(|c| {
        let sample = fine.sample((b * BLOCK + c) * 2);
        if c.min_element() >= 0 && c.max_element() < BLOCK {
            materials[block_index(c)] = sample.material;
        }
        let solid = sample.distance > 0;
        let half = smooth::signed(sample.distance as f32 * 0.5, solid, FAR);
        ((sample.distance.abs() < FAR).then_some(half), solid)
    });
    Block::from_samples(|c| Sample {
        distance: around.distance(c, CELL),
        material: materials[block_index(c)],
    })
}

impl VoxelBody {
    /// Brings the ball at `at` of radius `r` (cells) into every sample near
    /// it: dug, or filled with `material`.
    pub(super) fn smooth_ball(&mut self, at: DVec3, r: f64, material: Option<u8>) -> BodyEdit {
        let near = r + f64::from(NEAR);
        let (lo, hi) = (
            (at - near).floor().as_ivec3(),
            (at + near).ceil().as_ivec3() + 1,
        );
        self.edit_blocks(lo, hi, |corner, old| {
            Block::from_samples(|c| {
                let was = old.sample(c);
                let depth = (r - (corner + c).as_dvec3().distance(at)) * f64::from(CELL);
                let inside = smooth::signed(depth as f32, depth >= 0.0, FAR);
                let now = match material {
                    None => was.distance.min(-inside),
                    Some(_) => was.distance.max(inside),
                };
                // A unit is what the distances are rounded by.
                if (now - was.distance).abs() <= 1 && (now > 0) == (was.distance > 0) {
                    return was;
                }
                Sample {
                    distance: now,
                    material: match material {
                        _ if now < 0 => 0,
                        Some(material) if was.material == 0 => material,
                        _ => was.material,
                    },
                }
            })
        })
    }

    /// Its surface in each of the chunks `keys`, facing out of the solid, for
    /// what collides with it: its corners in voxels of its frame, and
    /// triangles of them. The parts of all its chunks ([`Self::chunks`]) close
    /// it; a chunk's is the same while its [`tree::BodyChunk`] is. A block body
    /// has none: its voxels are its surface.
    pub fn skin(&self, keys: &[IVec3]) -> Vec<(Vec<Vec3>, Vec<[u32; 3]>)> {
        if !self.is_smooth() {
            return Vec::new();
        }
        keys.par_iter().map(|key| self.skin_of(*key)).collect()
    }

    fn skin_of(&self, key: IVec3) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut reader = Reader::new(&self.levels[0]);
        let mut numbers = FxHashMap::<IVec3, u32>::default();
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        // Four cells meet at each edge between two samples: where one of those
        // is solid they are joined by two triangles, which are the chunk's
        // that the lowest of them is in.
        for b in boxed(8) {
            let corner = key * CHUNK + b * BLOCK;
            let own = block_of(&self.levels[0], corner >> 3);
            let alike = |to: IVec3| {
                let beside = block_of(&self.levels[0], (corner >> 3) + to);
                matches!(
                    (&own, beside),
                    (Block::Air, Block::Air) | (Block::Full(_), Block::Full(_))
                )
            };
            if boxed(2).all(alike) {
                continue;
            }
            for low in boxed(BLOCK).map(|c| corner + c) {
                for axis in 0..3 {
                    let [n, u, v] = [0, 1, 2].map(|i| IVec3::AXES[(axis + i) % 3]);
                    let edge = low + u + v;
                    let out = reader.sample(edge).distance > 0;
                    if out == (reader.sample(edge + n).distance > 0) {
                        continue;
                    }
                    let [a, b, c, d] = [low, low + u, edge, low + v].map(|cell| {
                        *numbers.entry(cell).or_insert_with(|| {
                            let at = crate::skin::net_vertex(&reader.corners(cell));
                            vertices.push((cell.as_dvec3() + at).as_vec3());
                            vertices.len() as u32 - 1
                        })
                    });
                    triangles.extend(if out {
                        [[a, b, c], [a, c, d]]
                    } else {
                        [[a, c, b], [a, d, c]]
                    });
                }
            }
        }
        (vertices, triangles)
    }

    /// Of `cells`, those that are solid throughout.
    pub(super) fn whole_cells(&self, cells: Vec<IVec3>) -> Vec<IVec3> {
        let whole = |cells: &[IVec3]| {
            let mut reader = Reader::new(&self.levels[0]);
            let mut whole = cells.to_vec();
            whole.retain(|c| (0..8).all(|i| reader.sample(*c + corner(i)).distance > 0));
            whole
        };
        cells.par_chunks(1 << 14).flat_map_iter(whole).collect()
    }

    /// A smooth body's part of its cells for which `holds` says so: the rest
    /// of the solid is air as far from what is left as it was from it.
    pub(super) fn smooth_part(
        &self,
        holds: &(impl Fn(IVec3) -> bool + Sync),
        blocks: &[IVec3],
    ) -> Level {
        let near: FxHashSet<IVec3> = blocks
            .iter()
            .flat_map(|b| boxed(3).map(move |c| *b + c - 1))
            .collect();
        let made: Vec<(IVec3, Block)> = near
            .into_par_iter()
            .map(|b| {
                let block = block_of(&self.levels[0], b);
                let corner = b * BLOCK;
                if matches!(block, Block::Air) || (matches!(block, Block::Full(_)) && holds(corner))
                {
                    return (b, block);
                }
                let mut reader = Reader::new(&self.levels[0]);
                let around = Around::of(|c| {
                    let sample = reader.sample(corner + c);
                    let solid = sample.distance > 0;
                    if solid && !holds(corner + c) {
                        return (None, false);
                    }
                    (Some(sample.distance), solid)
                });
                let part = Block::from_samples(|c| {
                    let distance = around.distance(c, 1);
                    let material = if distance > 0 { block.cell(c) } else { 0 };
                    Sample { distance, material }
                });
                (b, part)
            })
            .collect();
        let mut chunks: FxHashMap<IVec3, [Block; BLOCKS]> = FxHashMap::default();
        for (b, block) in made {
            chunks
                .entry(b.div_euclid(IVec3::splat(8)))
                .or_insert_with(|| std::array::from_fn(|_| Block::Air))[block_index(b)] = block;
        }
        chunks
            .into_iter()
            .filter_map(|(key, blocks)| Some((key, Chunk::of(blocks)?)))
            .collect()
    }

    /// Where the ray meets the surface in cell `c`, which it crosses from `t`
    /// to `end` (voxels along `dir` from `o`); `started`: it starts here.
    pub(super) fn smooth_hit(
        &self,
        c: IVec3,
        [o, dir]: [DVec3; 2],
        [t, end]: [f64; 2],
        started: bool,
    ) -> Option<BodyHit> {
        let mut reader = Reader::new(&self.levels[0]);
        let corners = reader.corners(c);
        let at = |t: f64| (o + dir * t - c.as_dvec3()).clamp(DVec3::ZERO, DVec3::ONE);
        let share = smooth::cross(&corners, at(t), at(end))?;
        let distance = t + (end - t) * share;
        let p = at(distance);
        let normal = if started && share == 0.0 {
            DVec3::ZERO
        } else {
            -smooth::gradient(&corners, p).normalize_or_zero()
        };
        let (cell, material) = reader.nearest_solid(c, p)?;
        Some(BodyHit {
            distance: distance * self.voxel,
            cell,
            material,
            normal,
        })
    }

    /// Chunk `key` of a smooth body's `level` as the renderer's tree.
    pub(super) fn smooth_tree(&self, level: u32, key: IVec3) -> Option<tree::ChunkTree> {
        let level = self.levels.get(level as usize)?;
        let chunks: [Option<&Chunk>; 8] = std::array::from_fn(|i| level.get(&(key + corner(i))));
        let chunk_at = |c: IVec3| {
            let past: IVec3 = c >> 6;
            chunks[(past.x + 2 * past.y + 4 * past.z) as usize]
        };
        let block = |b: IVec3| chunk_at(b * BLOCK).map_or(Block::Air, |c| c.block(block_index(b)));
        let sample =
            |c: IVec3| chunk_at(c).map_or(AIR, |chunk| chunk.sample(c & IVec3::splat(CHUNK - 1)));
        let mut tree = tree::ChunkTree::empty();
        for mid in 0..64 {
            tree.first[mid] = tree.leaves.len() as u32;
            let at = tree::cell_of_64(mid) * 16;
            let mut materials = Vec::new();
            for leaf in 0..64 {
                let at = at + tree::cell_of_64(leaf) * 4;
                // The blocks its samples are of: its own, and past an upper
                // half's side the next.
                let own = block(at >> 3);
                let past = (at >> 2) & 1;
                let alone = |own: &Block| {
                    (1..8)
                        .map(corner)
                        .filter(|to| to.cmple(past).all())
                        .all(|to| {
                            let beside = block((at >> 3) + to);
                            matches!(
                                (own, beside),
                                (Block::Air, Block::Air) | (Block::Full(_), Block::Full(_))
                            )
                        })
                };
                match own {
                    Block::Air if alone(&own) => continue,
                    Block::Full(m) if alone(&own) => {
                        tree.mids[mid][0] |= 1 << leaf;
                        tree.mids[mid][1] |= 1 << leaf;
                        materials.push(m);
                        tree.z = [tree.z[0].min(at.z), tree.z[1].max(at.z + 4)];
                        continue;
                    }
                    _ => {}
                }
                let samples = LeafSamples::of(|c| sample(at + c));
                let [any, all] = samples.cells();
                if any == 0 {
                    continue;
                }
                tree.mids[mid][0] |= 1 << leaf;
                for z in (0..4).filter(|z| any >> (16 * z) & 0xffff != 0) {
                    tree.z = [tree.z[0].min(at.z + z), tree.z[1].max(at.z + z + 1)];
                }
                let [material, _] = samples.materials;
                if all == u64::MAX {
                    tree.mids[mid][1] |= 1 << leaf;
                    materials.push(material);
                    continue;
                }
                tree.leaves.push(tree::Leaf {
                    mask: any,
                    material,
                    cells: None,
                    normal: Vec3::ZERO,
                    samples: Some(samples.packed()),
                });
            }
            let [occupied, solid] = tree.mids[mid];
            tree.mid_material[mid] = tree::most(materials.into_iter());
            if occupied != 0 {
                tree.root_occ |= 1 << mid;
            }
            if solid == u64::MAX {
                tree.root_full |= 1 << mid;
                tree.mids[mid] = [0; 2];
            }
        }
        (tree.root_occ != 0).then_some(tree)
    }
}

/// Samples of a leaf: those of its cells' corners.
const LEAF: usize = 125;

/// A leaf's samples, by `x + 5 y + 25 z`, and the two materials most of them
/// have.
struct LeafSamples {
    samples: [Sample; LEAF],
    materials: [u8; 2],
}

impl LeafSamples {
    fn of(mut f: impl FnMut(IVec3) -> Sample) -> Self {
        let samples: [Sample; LEAF] = std::array::from_fn(|i| {
            let i = i as i32;
            f(IVec3::new(i % 5, i / 5 % 5, i / 25))
        });
        let of = |skip: u8| tree::most(samples.iter().map(|s| s.material).filter(|m| *m != skip));
        let first = of(0);
        let second = of(first);
        Self {
            samples,
            materials: [first, if second == 0 { first } else { second }],
        }
    }

    /// The cells any corner of which is solid, and those all of whose are.
    fn cells(&self) -> [u64; 2] {
        let mut cells = [0, 0];
        for bit in 0..64 {
            let c = tree::cell_of_64(bit);
            let solid = (0..8)
                .filter(|i| {
                    let at = c + corner(*i);
                    self.samples[(at.x + 5 * at.y + 25 * at.z) as usize].distance > 0
                })
                .count();
            cells[0] |= u64::from(solid > 0) << bit;
            cells[1] |= u64::from(solid == 8) << bit;
        }
        cells
    }

    /// As the shaders keep a smooth leaf (`smooth_words` of chunk_tree.wgsl).
    fn packed(&self) -> Box<[u8; 128]> {
        let [first, second] = self.materials;
        let mut bytes = Box::new([0; 128]);
        for (byte, sample) in bytes.iter_mut().zip(&self.samples) {
            let other = sample.material == second && first != second;
            *byte = ((sample.distance + FAR) >> 1) as u8 | u8::from(other) << 7;
        }
        (bytes[125], bytes[126]) = (first, second);
        bytes
    }
}

/// [`VoxelBody::material_at`], `p` in voxels.
pub(super) fn material_at(level: &Level, p: DVec3) -> Option<u8> {
    let c = p.floor();
    let (cell, p) = (c.as_ivec3(), p - c);
    let mut reader = Reader::new(level);
    if smooth::blend(&reader.corners(cell), p) < 0.0 {
        return None;
    }
    reader.nearest_solid(cell, p).map(|(_, material)| material)
}

#[cfg(test)]
mod tests;
