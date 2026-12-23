//! A chunk of a body as the renderer's 64-tree (`docs/chunk-octree.md` of
//! `helio-pass-voxel-planet`): a root over 4^3 mid nodes of 16^3 cells, mids
//! over 4^3 leaves of 4^3 cells, a leaf a 64-bit mask. Bit `x + 4 y + 16 z`
//! of a mask is child or cell `(x, y, z)`. A full child stores nothing.

use super::*;

/// One chunk's tree, in the order the shaders read it.
#[derive(Clone, Debug, PartialEq, Eq)]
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub mask: u64,
    /// What most of its cells are made of.
    pub material: u8,
    /// Each cell's material where they differ.
    pub cells: Option<Box<[u8; 64]>>,
}

/// The most common of `materials` but air (the lower on a tie; 0: none).
fn most(materials: impl Iterator<Item = u8>) -> u8 {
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
    /// Chunk `key` of `level` as the renderer's tree (`None`: air).
    pub fn tree(&self, level: u32, key: IVec3) -> Option<ChunkTree> {
        let chunk = self.levels.get(level as usize)?.get(&key)?;
        let mut tree = ChunkTree {
            root_occ: 0,
            root_full: 0,
            z: [CHUNK, 0],
            mids: [[0; 2]; 64],
            first: [0; 64],
            mid_material: [0; 64],
            leaves: Vec::new(),
        };
        if let Chunk::Full(m) = chunk {
            (tree.root_occ, tree.root_full) = (u64::MAX, u64::MAX);
            tree.z = [0, CHUNK];
            tree.mid_material = [*m; 64];
            return Some(tree);
        }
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
                });
            }
        }
        (tree.root_occ != 0).then_some(tree)
    }
}

/// Child or cell `bit` of a node.
fn cell_of_64(bit: usize) -> IVec3 {
    let b = bit as i32;
    IVec3::new(b & 3, (b >> 2) & 3, b >> 4)
}

impl ChunkTree {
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
