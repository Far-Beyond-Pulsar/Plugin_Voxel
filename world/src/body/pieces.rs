//! The parts of a body that no longer touch each other.
//!
//! Cells are one piece when a way through faces joins them. A chunk or block
//! of one material is one node, a block of cells a node for each part its
//! cells make in it; nodes are joined across the faces blocks share. So the
//! search costs by the surface, not by the volume.

use super::*;

/// The nodes of a block or a chunk: one, or one a cell (`NO_NODE`: air).
enum Nodes {
    One(u32),
    Each(Box<[u32; BLOCKS]>),
}

const NO_NODE: u32 = u32::MAX;

impl Nodes {
    fn at(&self, c: IVec3) -> u32 {
        match self {
            Self::One(node) => *node,
            Self::Each(each) => {
                let (leaf, bit) = leaf_bit(c);
                each[leaf * 64 + bit as usize]
            }
        }
    }
}

/// Joined nodes (union by index, paths halved).
#[derive(Default)]
struct Joined(Vec<u32>);

impl Joined {
    fn node(&mut self) -> u32 {
        self.0.push(self.0.len() as u32);
        self.0.len() as u32 - 1
    }
    fn root(&mut self, mut n: u32) -> u32 {
        while self.0[n as usize] != n {
            self.0[n as usize] = self.0[self.0[n as usize] as usize];
            n = self.0[n as usize];
        }
        n
    }
    fn found(&self, mut n: u32) -> u32 {
        while self.0[n as usize] != n {
            n = self.0[n as usize];
        }
        n
    }
    fn join(&mut self, a: u32, b: u32) {
        if a != NO_NODE && b != NO_NODE {
            let (a, b) = (self.root(a), self.root(b));
            self.0[a.max(b) as usize] = a.min(b);
        }
    }
}

const STEPS: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

/// The parts a block's cells make in it.
fn cell_nodes(cells: &Cells, joined: &mut Joined) -> Nodes {
    let mut each = Box::new([NO_NODE; BLOCKS]);
    let solid = |c: IVec3| {
        let (leaf, bit) = leaf_bit(c);
        (cells.solid[leaf] >> bit & 1 != 0).then_some(leaf * 64 + bit as usize)
    };
    let mut left = Vec::new();
    for start in 0..BLOCKS {
        let first = cell_of(start / 64, (start % 64) as u32);
        if each[start] != NO_NODE || solid(first).is_none() {
            continue;
        }
        let node = joined.node();
        each[start] = node;
        left.push(first);
        while let Some(c) = left.pop() {
            for step in STEPS.into_iter().flat_map(|s| [s, -s]) {
                let n = c + step;
                if n.cmplt(IVec3::ZERO).any() || n.cmpge(IVec3::splat(BLOCK)).any() {
                    continue;
                }
                if let Some(at) = solid(n).filter(|at| each[*at] == NO_NODE) {
                    each[at] = node;
                    left.push(n);
                }
            }
        }
    }
    Nodes::Each(each)
}

impl VoxelBody {
    /// The body as its separate pieces, the largest first, each in this
    /// body's frame. One piece: itself, shared.
    pub fn split(&self) -> Vec<Self> {
        let mut joined = Joined::default();
        let mut whole: FxHashMap<IVec3, u32> = FxHashMap::default();
        let mut blocks: FxHashMap<IVec3, Nodes> = FxHashMap::default();
        for (key, chunk) in &self.levels[0] {
            match chunk {
                Chunk::Full(_) => {
                    whole.insert(*key, joined.node());
                }
                Chunk::Blocks(held) => {
                    for (i, block) in held.iter().enumerate() {
                        let nodes = match block {
                            Block::Air => continue,
                            Block::Full(_) => Nodes::One(joined.node()),
                            Block::Cells(cells) => cell_nodes(cells, &mut joined),
                        };
                        blocks.insert(*key * 8 + block_at(i), nodes);
                    }
                }
            }
        }
        for (key, node) in &whole {
            for step in STEPS {
                if let Some(next) = whole.get(&(*key + step)) {
                    joined.join(*node, *next);
                }
            }
        }
        for (b, nodes) in &blocks {
            // Each pair of blocks once; a whole chunk's side from the block
            // beside it.
            for (axis, step) in STEPS.into_iter().enumerate() {
                for forward in [true, false] {
                    let beside = if forward { *b + step } else { *b - step };
                    let chunk = whole.get(&beside.div_euclid(IVec3::splat(8)));
                    let one = chunk.map(|node| Nodes::One(*node));
                    let other = match (&one, forward) {
                        (Some(one), _) => one,
                        (None, true) => match blocks.get(&beside) {
                            Some(other) => other,
                            None => continue,
                        },
                        (None, false) => continue,
                    };
                    let (near, far) = if forward {
                        (BLOCK - 1, 0)
                    } else {
                        (0, BLOCK - 1)
                    };
                    let (u, v) = (STEPS[(axis + 1) % 3], STEPS[(axis + 2) % 3]);
                    for i in 0..BLOCK * BLOCK {
                        let across = u * (i % BLOCK) + v * (i / BLOCK);
                        joined.join(
                            nodes.at(across + step * near),
                            other.at(across + step * far),
                        );
                    }
                }
            }
        }

        // The pieces, by their root nodes.
        let mut sizes: FxHashMap<u32, u64> = FxHashMap::default();
        for node in whole.values() {
            *sizes.entry(joined.root(*node)).or_default() += (CHUNK as u64).pow(3);
        }
        for nodes in blocks.values() {
            match nodes {
                Nodes::One(node) => {
                    *sizes.entry(joined.root(*node)).or_default() += BLOCKS as u64;
                }
                Nodes::Each(each) => {
                    for node in each.iter().filter(|n| **n != NO_NODE) {
                        *sizes.entry(joined.root(*node)).or_default() += 1;
                    }
                }
            }
        }
        if sizes.len() < 2 {
            return vec![self.clone()];
        }
        let mut order: Vec<(u32, u64)> = sizes.into_iter().collect();
        order.sort_unstable_by_key(|(root, size)| (std::cmp::Reverse(*size), *root));
        let of: FxHashMap<u32, usize> = order
            .iter()
            .enumerate()
            .map(|(i, (root, _))| (*root, i))
            .collect();
        if self.is_smooth() {
            let node = |c: IVec3| {
                if let Some(node) = whole.get(&chunk_of(c)) {
                    return *node;
                }
                blocks
                    .get(&c.div_euclid(IVec3::splat(BLOCK)))
                    .map_or(NO_NODE, |nodes| nodes.at(c & IVec3::splat(BLOCK - 1)))
            };
            return self.smooth_pieces(order.len(), &whole, &blocks, |c| {
                let node = node(c);
                (node != NO_NODE).then(|| of[&joined.found(node)])
            });
        }
        let mut pieces: Vec<Level> = vec![Level::default(); order.len()];
        for (key, node) in &whole {
            let piece = of[&joined.root(*node)];
            pieces[piece].insert(*key, self.levels[0][key].clone());
        }
        // A piece's blocks by chunk, then its chunks.
        let mut parts: FxHashMap<(usize, IVec3), Vec<(usize, Block)>> = FxHashMap::default();
        for (b, nodes) in &blocks {
            let block = block_of(&self.levels[0], *b);
            let (key, at) = (b.div_euclid(IVec3::splat(8)), block_index(*b));
            match nodes {
                Nodes::One(node) => {
                    let piece = of[&joined.root(*node)];
                    parts.entry((piece, key)).or_default().push((at, block));
                }
                Nodes::Each(each) => {
                    let mut roots: Vec<u32> =
                        each.iter().copied().filter(|n| *n != NO_NODE).collect();
                    roots.sort_unstable();
                    roots.dedup();
                    let mut held: Vec<usize> = roots.iter().map(|n| of[&joined.root(*n)]).collect();
                    held.sort_unstable();
                    held.dedup();
                    for piece in &held {
                        let part = if held.len() == 1 {
                            block.clone()
                        } else {
                            Block::from_fn(|c| {
                                let node = nodes.at(c);
                                if node != NO_NODE && of[&joined.root(node)] == *piece {
                                    block.cell(c)
                                } else {
                                    0
                                }
                            })
                        };
                        parts.entry((*piece, key)).or_default().push((at, part));
                    }
                }
            }
        }
        for ((piece, key), held) in parts {
            let mut chunk: [Block; BLOCKS] = std::array::from_fn(|_| Block::Air);
            for (at, block) in held {
                chunk[at] = block;
            }
            if let Some(chunk) = Chunk::of(chunk) {
                pieces[piece].insert(key, chunk);
            }
        }
        pieces
            .into_iter()
            .map(|base| Self::of_base(self.voxel, self.surface, base))
            .collect()
    }

    /// The `count` pieces of a smooth body, sample `c` of piece `of(c)`.
    fn smooth_pieces(
        &self,
        count: usize,
        whole: &FxHashMap<IVec3, u32>,
        blocks: &FxHashMap<IVec3, Nodes>,
        of: impl Fn(IVec3) -> Option<usize> + Sync,
    ) -> Vec<Self> {
        let mut held: Vec<Vec<IVec3>> = vec![Vec::new(); count];
        for key in whole.keys() {
            if let Some(piece) = of(*key * CHUNK) {
                held[piece].extend(boxed(8).map(|b| *key * 8 + b));
            }
        }
        for (b, nodes) in blocks {
            let mut pieces: Vec<usize> = match nodes {
                Nodes::One(_) => of(*b * BLOCK).into_iter().collect(),
                Nodes::Each(_) => boxed(BLOCK).filter_map(|c| of(*b * BLOCK + c)).collect(),
            };
            pieces.sort_unstable();
            pieces.dedup();
            for piece in pieces {
                held[piece].push(*b);
            }
        }
        let parts = held.iter().enumerate();
        parts
            .map(|(piece, blocks)| {
                let base = self.smooth_part(&|c| of(c) == Some(piece), blocks);
                Self::of_base(self.voxel, self.surface, base)
            })
            .collect()
    }
}
