//! A chunk of a body as the renderer's 64-tree (`docs/chunk-octree.md` of
//! `helio-pass-voxel-planet`): a root over 4^3 mid nodes of 16^3 cells, mids
//! over 4^3 leaves of 4^3 cells, a leaf a 64-bit mask. Bit `x + 4 y + 16 z`
//! of a mask is child or cell `(x, y, z)`. A full child stores nothing.

use super::*;
use glam::Vec3;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// One chunk's tree, in the order the shaders read it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkTree {
    pub root_occ: u64,
    pub root_full: u64,
    /// The layers holding anything, from the first to one past the last.
    pub z: [i32; 2],
    /// Each mid's leaves that hold anything, and those that are full.
    pub mids: [[u64; 2]; 64],
    /// Each mid's first stored leaf in `leaves`.
    pub first: [u32; 64],
    /// Each mid's material: what its full leaves are made of.
    pub mid_material: [u8; 64],
    /// The stored leaves (partly solid, or full of what is not their mid's).
    pub leaves: Vec<Leaf>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Leaf {
    pub mask: u64,
    /// What most of its cells are made of.
    pub material: u8,
    /// Each cell's material where they differ.
    pub cells: Option<Box<[u8; 64]>>,
    /// Which way out of the solid it faces, by the cells around it (zero:
    /// no way more than another): what its cells are lit by from afar.
    pub normal: Vec3,
    /// A smooth body's: the samples of its cells' corners and their two
    /// materials, as the shaders keep them (`smooth_words` of
    /// chunk_tree.wgsl).
    pub samples: Option<Box<[u8; 128]>>,
}

/// A chunk of a body's level, by what it holds: bodies made from one another
/// (a rock and its dug copy) share the chunks no edit touched, and equal
/// handles are the same chunk. A smooth body's cells end on the first samples
/// of the chunks past it, which are part of what it holds.
#[derive(Clone, Debug)]
pub struct BodyChunk {
    own: Option<Chunk>,
    past: Option<Box<[Option<Chunk>; 7]>>,
}

fn same(a: &Option<Chunk>, b: &Option<Chunk>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(Chunk::Full(a)), Some(Chunk::Full(b))) => a == b,
        (Some(Chunk::Blocks(a)), Some(Chunk::Blocks(b))) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

impl PartialEq for BodyChunk {
    fn eq(&self, other: &Self) -> bool {
        same(&self.own, &other.own)
            && match (&self.past, &other.past) {
                (None, None) => true,
                (Some(a), Some(b)) => a.iter().zip(b.iter()).all(|(a, b)| same(a, b)),
                _ => false,
            }
    }
}

impl Eq for BodyChunk {}

impl std::hash::Hash for BodyChunk {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let past = self.past.iter().flat_map(|past| past.iter());
        for chunk in std::iter::once(&self.own).chain(past) {
            match chunk {
                None => u64::MAX.hash(state),
                Some(Chunk::Full(m)) => u64::from(*m).hash(state),
                Some(Chunk::Blocks(blocks)) => (Arc::as_ptr(blocks) as usize as u64).hash(state),
            }
        }
    }
}

/// Trees made and not taken yet, by level and chunk: a copy of the body has
/// none of its own.
#[derive(Debug, Default)]
pub(super) struct Trees(Mutex<FxHashMap<(u32, IVec3), ChunkTree>>);

impl Trees {
    fn made(&self) -> MutexGuard<'_, FxHashMap<(u32, IVec3), ChunkTree>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Clone for Trees {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// They say nothing the body does not.
impl PartialEq for Trees {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The most common of `materials` but air (the lower on a tie; 0: none).
pub(super) fn most(materials: impl Iterator<Item = u8>) -> u8 {
    let mut counts = [0u16; 256];
    for m in materials {
        counts[usize::from(m)] += 1;
    }
    (1..=255u8)
        .rev()
        .max_by_key(|m| counts[usize::from(*m)])
        .filter(|m| counts[usize::from(*m)] > 0)
        .unwrap_or(0)
}

impl VoxelBody {
    /// Chunk `key` of `level` (`None`: air).
    pub fn chunk(&self, level: u32, key: IVec3) -> Option<BodyChunk> {
        let chunks = self.levels.get(level as usize)?;
        let own = chunks.get(&key);
        if !self.is_smooth() {
            return own.cloned().map(|chunk| BodyChunk {
                own: Some(chunk),
                past: None,
            });
        }
        smooth::shows(chunks, key).then(|| BodyChunk {
            own: own.cloned(),
            past: Some(Box::new(std::array::from_fn(|i| {
                chunks.get(&(key + cube_of(i as i32 + 1, 2))).cloned()
            }))),
        })
    }

    /// How many cells of each pair cube (2x2x2 cells) of chunk `key` and of
    /// those one past its sides are solid.
    fn pair_counts(&self, level: u32, key: IVec3) -> Vec<u8> {
        let level = &self.levels[level as usize];
        let around: [Option<&Chunk>; 27] =
            std::array::from_fn(|i| level.get(&(key + cube_of(i as i32, 3) - 1)));
        (0..PAIRS.pow(3))
            .map(|i| {
                // Pair cubes from the chunk's corner; -1 and 32 are beside it.
                let pair = cube_of(i, PAIRS) - 1;
                let chunk = pair.div_euclid(IVec3::splat(CHUNK / 2)) + 1;
                let at = pair.rem_euclid(IVec3::splat(CHUNK / 2)) * 2;
                around[(chunk.x + 3 * chunk.y + 9 * chunk.z) as usize]
                    .map_or(0, |chunk| chunk.pair_count(at))
            })
            .collect()
    }

    /// Chunk `key` of `level` as the renderer's tree (`None`: air).
    pub fn tree(&self, level: u32, key: IVec3) -> Option<ChunkTree> {
        self.made_tree(level, key)
            .or_else(|| self.make_tree(level, key))
    }

    /// The same, if it was made ahead ([`Self::make_trees`]) and nobody took
    /// it yet.
    pub fn made_tree(&self, level: u32, key: IVec3) -> Option<ChunkTree> {
        self.trees.made().remove(&(level, key))
    }

    /// Makes every chunk's tree now, for the first who asks for each: off the
    /// frame, for a body that has to be seen whole at once.
    pub fn make_trees(&self) {
        let keys: Vec<_> = (0..self.levels())
            .flat_map(|level| self.chunks(level).map(move |key| (level, key)))
            .collect();
        let trees: Vec<_> = keys
            .into_par_iter()
            .filter_map(|(level, key)| Some(((level, key), self.make_tree(level, key)?)))
            .collect();
        self.trees.made().extend(trees);
    }

    fn make_tree(&self, level: u32, key: IVec3) -> Option<ChunkTree> {
        if self.is_smooth() {
            return self.smooth_tree(level, key);
        }
        let chunk = self.levels.get(level as usize)?.get(&key)?;
        let mut tree = ChunkTree::empty();
        if let Chunk::Full(m) = chunk {
            (tree.root_occ, tree.root_full) = (u64::MAX, u64::MAX);
            tree.z = [0, CHUNK];
            tree.mid_material = [*m; 64];
            return Some(tree);
        }
        let pairs = self.pair_counts(level, key);
        for mid in 0..64 {
            tree.first[mid] = tree.leaves.len() as u32;
            // A mid is 2^3 blocks, a block 2^3 leaves.
            let at = cell_of_64(mid);
            let blocks: [Block; 8] = std::array::from_fn(|i| {
                let i = i as i32;
                chunk.block(block_index(
                    at * 2 + IVec3::new(i & 1, (i >> 1) & 1, i >> 2),
                ))
            });
            if blocks.iter().all(|b| *b == Block::Air) {
                continue;
            }
            tree.root_occ |= 1 << mid;
            if let Block::Full(m) = blocks[0] {
                if blocks.iter().all(|b| *b == blocks[0]) {
                    tree.root_full |= 1 << mid;
                    tree.mid_material[mid] = m;
                    tree.z = [tree.z[0].min(at.z * 16), tree.z[1].max(at.z * 16 + 16)];
                    continue;
                }
            }
            let leaf_of = |leaf: usize| {
                let l = cell_of_64(leaf);
                let block = &blocks[((l.x >> 1) + 2 * (l.y >> 1) + 4 * (l.z >> 1)) as usize];
                let l = l & 1;
                (block, (l.x + 2 * l.y + 4 * l.z) as usize)
            };
            let full = |leaf: usize| match leaf_of(leaf) {
                (Block::Full(m), _) => Some(*m),
                (Block::Cells(cells), i) if cells.solid[i] == u64::MAX => match &cells.material {
                    Materials::One(m) => Some(*m),
                    Materials::Each(each) => {
                        let cells = &each[i * 64..i * 64 + 64];
                        cells.iter().all(|m| *m == cells[0]).then_some(cells[0])
                    }
                },
                _ => None,
            };
            let own = most((0..64).filter_map(full));
            tree.mid_material[mid] = own;
            for leaf in 0..64 {
                let (block, i) = leaf_of(leaf);
                let mask = match block {
                    Block::Air => 0,
                    Block::Full(_) => u64::MAX,
                    Block::Cells(cells) => cells.solid[i],
                };
                if mask == 0 {
                    continue;
                }
                let bottom = at.z * 16 + cell_of_64(leaf).z * 4;
                let layers = (0..4).filter(|z| mask >> (16 * z) & 0xffff != 0);
                for z in layers {
                    tree.z = [tree.z[0].min(bottom + z), tree.z[1].max(bottom + z + 1)];
                }
                tree.mids[mid][0] |= 1 << leaf;
                if full(leaf) == Some(own) {
                    tree.mids[mid][1] |= 1 << leaf;
                    continue;
                }
                let cells: Box<[u8; 64]> = match block {
                    Block::Cells(cells) => match &cells.material {
                        Materials::One(m) => Box::new([*m; 64]),
                        Materials::Each(each) => {
                            Box::new(std::array::from_fn(|bit| each[i * 64 + bit]))
                        }
                    },
                    Block::Air => continue,
                    Block::Full(m) => Box::new([*m; 64]),
                };
                let solid = (0..64).filter(|bit| mask >> bit & 1 != 0);
                let material = most(solid.clone().map(|bit| cells[bit]));
                let one = solid.clone().all(|bit| cells[bit] == material);
                tree.leaves.push(Leaf {
                    mask,
                    material,
                    cells: (!one).then_some(cells),
                    normal: leaf_normal(&pairs, at * 4 + cell_of_64(leaf)),
                    samples: None,
                });
            }
        }
        (tree.root_occ != 0).then_some(tree)
    }
}

/// Pair cubes of [`VoxelBody::pair_counts`]'s side.
const PAIRS: i32 = CHUNK / 2 + 2;

/// Place `i` of a cube of `side` places a side.
fn cube_of(i: i32, side: i32) -> IVec3 {
    IVec3::new(i % side, i / side % side, i / side / side)
}

/// Which way leaf `leaf` of a chunk faces: out of the solid in the 8 cells a
/// side around it, from the chunk's [`VoxelBody::pair_counts`].
fn leaf_normal(pairs: &[u8], leaf: IVec3) -> Vec3 {
    let mut into = IVec3::ZERO;
    for i in 0..64 {
        let near = cube_of(i, 4);
        let at = leaf * 2 + near;
        let count = pairs[(at.x + PAIRS * at.y + PAIRS * PAIRS * at.z) as usize];
        into += (near * 2 - 3) * i32::from(count);
    }
    -into.as_vec3().normalize_or_zero()
}

/// Child or cell `bit` of a node.
pub(super) fn cell_of_64(bit: usize) -> IVec3 {
    let b = bit as i32;
    IVec3::new(b & 3, (b >> 2) & 3, b >> 4)
}

impl ChunkTree {
    /// A chunk of air.
    pub fn empty() -> Self {
        Self {
            root_occ: 0,
            root_full: 0,
            z: [CHUNK, 0],
            mids: [[0; 2]; 64],
            first: [0; 64],
            mid_material: [0; 64],
            leaves: Vec::new(),
        }
    }

    /// The material of cell `c`, as the shaders find it (0: air).
    pub fn cell(&self, c: IVec3) -> u8 {
        let bit = |v: IVec3| (v.x + 4 * v.y + 16 * v.z) as u32;
        let mid = bit(c >> 4);
        if self.root_occ >> mid & 1 == 0 {
            return 0;
        }
        let mid = mid as usize;
        if self.root_full >> mid & 1 != 0 {
            return self.mid_material[mid];
        }
        let [occ, full] = self.mids[mid];
        let leaf = bit((c >> 2) & 3);
        if occ >> leaf & 1 == 0 {
            return 0;
        }
        if full >> leaf & 1 != 0 {
            return self.mid_material[mid];
        }
        let before = (occ & !full) & ((1 << leaf) - 1);
        let leaf = &self.leaves[(self.first[mid] + before.count_ones()) as usize];
        let cell = bit(c & 3);
        if leaf.mask >> cell & 1 == 0 {
            return 0;
        }
        leaf.cells
            .as_ref()
            .map_or(leaf.material, |cells| cells[cell as usize])
    }
}
