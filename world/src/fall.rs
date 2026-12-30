//! What a dig leaves with nothing under it ([`Planet::loose_after`]), as a
//! body ([`Planet::loose_body`]).
//!
//! A column's lowest run of solid cells goes down to the world's core
//! ([`Planet::solid_runs`]). So cells hold when a way through faces joins them
//! to a cell of such a run, and the search ends at the first: in common ground
//! that is where it starts, and only what hangs on little is walked. It walks
//! bricks of 8x8x8 cells, the lowest first, and gives up at a limit: a piece
//! larger than that holds.
//!
//! Taking a piece out of the world is one edit, [`BrushOp::Fell`]: "what hangs
//! on this cell". The cells are found again from the world as the edits before
//! it left it, which is the same everywhere, so the edit is as small as any
//! other in a level, a file or a message, and takes nothing away when an
//! earlier dig is undone and the piece holds again.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use glam::{DMat3, DQuat, DVec3, IVec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::body::{BodyShape, VoxelBody};
use crate::edit_store::{Brick, BrickKey, EditStore, Mask, BRICK_CELLS};
use crate::edits::{Brush, BrushOp, BrushShape};
use crate::grid::{Cell, Grid, Surface, BRICK};
use crate::planet::{Planet, Standing};
use crate::smooth;
use crate::terrain::material;
use crate::volume::VolumeTransform;

/// The most cells a piece may have: what a [`BrushOp::Fell`] looks for.
pub const MAX_LOOSE: u64 = 1 << 22;
/// The widest dig around which is looked, in cells from its centre: past it a
/// dig is landscaping, and looking around it would take seconds.
pub const MAX_DIG: f64 = 256.0;

/// Cells that hold together and to nothing else, by the bricks they are in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loose {
    /// In order.
    pub bricks: Vec<(BrickKey, Mask)>,
    pub cells: u64,
}

impl Loose {
    /// One of its cells: what a [`BrushOp::Fell`] names it by.
    pub fn cell(&self) -> Cell {
        let (key, mask) = self.bricks[0];
        let z = (0..8).find(|&z| mask[z] != 0).expect("a brick has a cell");
        let at = mask[z].trailing_zeros() as i32;
        let [i, j, k] = origin(&key);
        Cell::new(key.face, i + at % 8, j + at / 8, k + z as i32)
    }
}

fn origin(key: &BrickKey) -> [i32; 3] {
    [key.bi * BRICK, key.bj * BRICK, key.bk * BRICK]
}

fn bit(cell: &Cell) -> (usize, u64) {
    let at = Brick::index(cell.i, cell.j, cell.k);
    (at / 64, 1 << (at % 64))
}

fn key_of(cell: &Cell) -> BrickKey {
    BrickKey::of_cell(cell.face, 0, cell.i, cell.j, cell.k)
}

/// The cells of a slice of a brick one step along x or y.
const NOT_FIRST_X: u64 = 0xfefe_fefe_fefe_fefe;
const NOT_LAST_X: u64 = 0x7f7f_7f7f_7f7f_7f7f;

/// `from` and every cell of `solid` a way through faces joins to it.
fn fill(from: &Mask, solid: &Mask) -> Mask {
    let mut full: Mask = std::array::from_fn(|z| from[z] & solid[z]);
    loop {
        let before = full;
        for z in (0..8).chain((0..8).rev()) {
            let mut slice = full[z];
            if z > 0 {
                slice |= full[z - 1];
            }
            if z < 7 {
                slice |= full[z + 1];
            }
            slice &= solid[z];
            loop {
                let grown = slice
                    | (slice << 1 & NOT_FIRST_X)
                    | (slice >> 1 & NOT_LAST_X)
                    | slice << 8
                    | slice >> 8;
                let grown = grown & solid[z];
                if grown == slice {
                    break;
                }
                slice = grown;
            }
            full[z] |= slice;
        }
        if full == before {
            return full;
        }
    }
}

/// The cells of `mask` on one side of its brick, moved to the brick beside it
/// there: axis 0 to 2 (i, j, k), towards larger cells or not.
fn across(mask: &Mask, axis: usize, up: bool) -> Mask {
    match (axis, up) {
        (0, true) => mask.map(|slice| (slice & !NOT_LAST_X) >> 7),
        (0, false) => mask.map(|slice| (slice & !NOT_FIRST_X) << 7),
        (1, true) => mask.map(|slice| slice >> 56),
        (1, false) => mask.map(|slice| slice << 56),
        (_, true) => std::array::from_fn(|z| if z == 0 { mask[7] } else { 0 }),
        (_, false) => std::array::from_fn(|z| if z == 7 { mask[0] } else { 0 }),
    }
}

fn beside(key: &BrickKey, axis: usize, up: bool) -> BrickKey {
    let mut key = *key;
    let step = if up { 1 } else { -1 };
    *[&mut key.bi, &mut key.bj, &mut key.bk][axis] += step;
    key
}

const SIDES: [(usize, bool); 6] = [
    (2, false),
    (0, false),
    (0, true),
    (1, false),
    (1, true),
    (2, true),
];

fn none(mask: &Mask) -> bool {
    *mask == [0; 8]
}

struct Search<'a> {
    planet: &'a Planet,
    solid: FxHashMap<BrickKey, Mask>,
    /// The cells known to hold.
    held: FxHashMap<BrickKey, Mask>,
    standing: FxHashMap<(i32, i32), Standing>,
}

impl<'a> Search<'a> {
    fn new(planet: &'a Planet) -> Self {
        Self {
            planet,
            solid: FxHashMap::default(),
            held: FxHashMap::default(),
            standing: FxHashMap::default(),
        }
    }

    fn solid(&mut self, key: BrickKey) -> Mask {
        let planet = self.planet;
        *self
            .solid
            .entry(key)
            .or_insert_with(|| solid_cells(planet, key))
    }

    /// Whether the ground goes on over the edge of a planet's face there,
    /// where the cells of two faces do not meet one to one.
    fn over_edge(&self, key: &BrickKey) -> bool {
        let grid = self.planet.grid();
        let n = grid.cells();
        let out = |b: i32| b * BRICK < 0 || (b + 1) * BRICK > n;
        !grid.is_plane() && (out(key.bi) || out(key.bj))
    }

    /// Whether one of `cells` of the brick stands on the world's core. Cells
    /// over others of the brick stand if those do: its lowest layer is asked,
    /// the rest is by the bricks under it.
    fn stands(&mut self, key: &BrickKey, cells: &Mask) -> bool {
        if cells[0] == 0 {
            return false;
        }
        let planet = self.planet;
        let [i, j, k] = origin(key);
        let standing = self
            .standing
            .entry((key.bi, key.bj))
            .or_insert_with(|| planet.standing(key.face, [i, i + BRICK], [j, j + BRICK]));
        let mut left = cells[0];
        while left != 0 {
            let at = left.trailing_zeros() as i32;
            left &= left - 1;
            let runs = planet.solid_runs_with(standing, key.face, i + at % 8, j + at / 8);
            if runs
                .first()
                .is_some_and(|(from, to)| from.is_none() && k < *to)
            {
                return true;
            }
        }
        false
    }

    /// The piece `start` is of, if it is loose and of at most `limit` cells.
    fn piece(&mut self, start: Cell, limit: u64) -> Option<Loose> {
        let (slice, one) = bit(&start);
        let first = key_of(&start);
        if self.solid(first)[slice] & one == 0 {
            return None;
        }
        let mut found: FxHashMap<BrickKey, Mask> = FxHashMap::default();
        let mut waiting: FxHashMap<BrickKey, Mask> = FxHashMap::default();
        let mut next = BinaryHeap::new();
        let mut from = [0; 8];
        from[slice] = one;
        waiting.insert(first, from);
        next.push(Reverse((first.bk, first)));
        let mut cells = 0u64;
        let mut holds = false;
        while let Some(Reverse((_, key))) = next.pop() {
            let Some(from) = waiting.remove(&key) else {
                continue;
            };
            let solid = self.solid(key);
            let had = found.get(&key).copied().unwrap_or_default();
            let new: Mask = std::array::from_fn(|z| from[z] & solid[z] & !had[z]);
            if none(&new) {
                continue;
            }
            let full = fill(&new, &solid);
            let added: Mask = std::array::from_fn(|z| full[z] & !had[z]);
            found.insert(key, std::array::from_fn(|z| full[z] | had[z]));
            cells += added.iter().map(|s| u64::from(s.count_ones())).sum::<u64>();
            holds = cells > limit
                || self.over_edge(&key)
                || self
                    .held
                    .get(&key)
                    .is_some_and(|held| (0..8).any(|z| held[z] & added[z] != 0))
                || self.stands(&key, &added);
            if holds {
                break;
            }
            for (axis, up) in SIDES {
                let on = across(&added, axis, up);
                if none(&on) {
                    continue;
                }
                let beside = beside(&key, axis, up);
                let waits = waiting.entry(beside).or_insert_with(|| {
                    next.push(Reverse((beside.bk, beside)));
                    [0; 8]
                });
                for (waits, on) in waits.iter_mut().zip(on) {
                    *waits |= on;
                }
            }
        }
        if holds {
            for (key, cells) in found {
                let held = self.held.entry(key).or_default();
                for (held, cells) in held.iter_mut().zip(cells) {
                    *held |= cells;
                }
            }
            return None;
        }
        let mut bricks: Vec<_> = found.into_iter().collect();
        bricks.sort_unstable();
        Some(Loose { bricks, cells })
    }
}

/// The solid cells of a brick, features and edits included.
fn solid_cells(planet: &Planet, key: BrickKey) -> Mask {
    let sampled = planet.sample_brick(key.face, origin(&key), BRICK, true);
    let mut solid = [0; 8];
    for (n, cell) in sampled.iter().enumerate() {
        if cell.kind() == 1 {
            // `sample_brick` counts k first, then i, then j.
            solid[n % 8] |= 1 << (n / 8);
        }
    }
    solid
}

impl Planet {
    /// The pieces that hang on nothing around what `dig` took, each of at most
    /// `limit` cells, the largest first. The world has the dig already.
    pub fn loose_after(&self, dig: &Brush, limit: u64) -> Vec<Loose> {
        let grid = self.grid();
        if dig.radius.max(dig.height) > MAX_DIG * grid.voxel_size() {
            return Vec::new();
        }
        let Ok(faces) = dig.resolve(grid) else {
            return Vec::new();
        };
        // What the dig holds, and the cells beside it.
        let mut dug: FxHashMap<BrickKey, Mask> = FxHashMap::default();
        for face in &faces {
            for (key, cells) in EditStore::held(grid, face, 0) {
                let all = dug.entry(key).or_default();
                for (all, cells) in all.iter_mut().zip(cells) {
                    *all |= cells;
                }
            }
        }
        let mut around: FxHashMap<BrickKey, Mask> = FxHashMap::default();
        for (key, cells) in &dug {
            let grown = fill_once(cells);
            let mut add = |key: BrickKey, cells: Mask| {
                let own = dug.get(&key).copied().unwrap_or_default();
                let cells: Mask = std::array::from_fn(|z| cells[z] & !own[z]);
                if !none(&cells) {
                    let all = around.entry(key).or_default();
                    for (all, cells) in all.iter_mut().zip(cells) {
                        *all |= cells;
                    }
                }
            };
            add(*key, grown);
            for (axis, up) in SIDES {
                add(beside(key, axis, up), across(cells, axis, up));
            }
        }
        let mut around: Vec<_> = around.into_iter().collect();
        around.sort_unstable();
        let mut search = Search::new(self);
        search.solid = around
            .par_iter()
            .map(|(key, _)| (*key, solid_cells(self, *key)))
            .collect();
        let mut taken: FxHashMap<BrickKey, Mask> = FxHashMap::default();
        let mut pieces = Vec::new();
        for (key, beside) in around {
            let solid = search.solid(key);
            let of = |cells: &FxHashMap<BrickKey, Mask>, z: usize| {
                cells.get(&key).map_or(0, |cells| cells[z])
            };
            for z in 0..8 {
                loop {
                    let left = beside[z] & solid[z] & !of(&search.held, z) & !of(&taken, z);
                    if left == 0 {
                        break;
                    }
                    let at = left.trailing_zeros() as i32;
                    let [i, j, k] = origin(&key);
                    let start = Cell::new(key.face, i + at % 8, j + at / 8, k + z as i32);
                    let Some(piece) = search.piece(start, limit) else {
                        continue;
                    };
                    for (key, cells) in &piece.bricks {
                        let all = taken.entry(*key).or_default();
                        for (all, cells) in all.iter_mut().zip(cells) {
                            *all |= cells;
                        }
                    }
                    pieces.push(piece);
                }
            }
        }
        pieces.sort_by_key(|piece| (Reverse(piece.cells), piece.bricks[0].0));
        pieces
    }

    /// The piece `cell` is of, if it is loose and of at most `limit` cells.
    pub fn loose_at(&self, cell: Cell, limit: u64) -> Option<Loose> {
        Search::new(self).piece(cell, limit)
    }

    /// The edit that takes `piece` away.
    pub fn fell_brush(&self, piece: &Loose) -> Brush {
        let grid = self.grid();
        let centre = grid.cell_center(piece.cell());
        let far = piece.bricks.iter().map(|(key, _)| {
            let middle = origin(key).map(|v| f64::from(v) + f64::from(BRICK) * 0.5);
            grid.position(key.face, middle).distance(centre)
        });
        // From the middle of the farthest brick to its corner.
        let reach = far.fold(0.0, f64::max) + f64::from(BRICK) * 0.87 * grid.voxel_size();
        Brush {
            center: centre.to_array(),
            radius: reach,
            shape: BrushShape::Sphere,
            op: BrushOp::Fell,
            material: 0,
            height: 0.0,
        }
    }

    /// A loose piece as a body, and where its frame is in the world's: its y
    /// is up where the piece is, its cells lie where the world's do (on a
    /// planet as nearly as cells of one size can). To ask before it falls.
    pub fn loose_body(&self, piece: &Loose) -> (VoxelBody, VolumeTransform) {
        let grid = self.grid();
        let materials: FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>> = piece
            .bricks
            .par_iter()
            .map(|(key, cells)| (*key, self.materials(key, cells)))
            .collect();
        let cell = middle(piece);
        let at = |i: i32, j: i32, k: i32| {
            grid.position(cell.face, [f64::from(i), f64::from(j), f64::from(k)])
        };
        let corner = at(cell.i, cell.j, cell.k);
        let up = (at(cell.i, cell.j, cell.k + 1) - corner).normalize();
        let along = at(cell.i + 1, cell.j, cell.k) - corner;
        let x = (along - up * along.dot(up)).normalize();
        let rotation = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up))).normalize();
        let place = VolumeTransform::new(corner, rotation);
        let distances = if grid.is_smooth() {
            self.distances_around(piece)
        } else {
            FxHashMap::default()
        };
        let shape = Shape::new(grid, piece, &materials, &distances, place);
        let surface = if grid.is_smooth() {
            Surface::Smooth
        } else {
            Surface::Blocks
        };
        (VoxelBody::new(grid.voxel_size(), surface, &shape), place)
    }

    /// The samples' distances of a piece's bricks and those around them, by
    /// [`Brick::index`].
    fn distances_around(&self, piece: &Loose) -> FxHashMap<BrickKey, Box<[i8; BRICK_CELLS]>> {
        let mut near: Vec<BrickKey> = piece
            .bricks
            .iter()
            .flat_map(|(key, _)| {
                let [i, j, k] = origin(key);
                (0..27).map(move |n| {
                    let step = [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1].map(|s| s * BRICK);
                    BrickKey::of_cell(key.face, 0, i + step[0], j + step[1], k + step[2])
                })
            })
            .collect();
        near.sort_unstable();
        near.dedup();
        near.into_par_iter()
            .map(|key| {
                let sampled = self.sample_brick(key.face, origin(&key), BRICK, true);
                let of = |at: usize| {
                    let (x, y, z) = (at % 8, at / 8 % 8, at / 64);
                    sampled[(y * 8 + x) * 8 + z].all
                };
                (key, Box::new(std::array::from_fn(of)))
            })
            .collect()
    }

    /// The materials of `cells` of a brick, by [`Brick::index`].
    fn materials(&self, key: &BrickKey, cells: &Mask) -> Box<[u8; BRICK_CELLS]> {
        let [i, j, k] = origin(key);
        let sampled = self.sample_brick(key.face, [i, j, k], BRICK, true);
        let mut out = Box::new([0; BRICK_CELLS]);
        for (at, out) in out.iter_mut().enumerate() {
            if cells[at / 64] >> (at % 64) & 1 == 0 {
                continue;
            }
            let (x, y, z) = (at % 8, at / 8 % 8, at / 64);
            let known = sampled[(y * 8 + x) * 8 + z].material;
            let of = if known == material::AIR {
                self.terrain_material(Cell::new(
                    key.face,
                    i + x as i32,
                    j + y as i32,
                    k + z as i32,
                ))
            } else {
                known
            };
            // A solid cell is never air.
            *out = (of & material::ID).clamp(1, 127) as u8;
        }
        out
    }
}

/// A slice's cells and those beside them in the brick.
fn fill_once(cells: &Mask) -> Mask {
    std::array::from_fn(|z| {
        let slice = cells[z];
        let over = if z < 7 { cells[z + 1] } else { 0 };
        let under = if z > 0 { cells[z - 1] } else { 0 };
        slice
            | (slice << 1 & NOT_FIRST_X)
            | (slice >> 1 & NOT_LAST_X)
            | slice << 8
            | slice >> 8
            | over
            | under
    })
}

/// The cell in the middle of a piece's bricks.
fn middle(piece: &Loose) -> Cell {
    let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
    for (key, _) in &piece.bricks {
        for (axis, from) in origin(key).into_iter().enumerate() {
            lo[axis] = lo[axis].min(from);
            hi[axis] = hi[axis].max(from + BRICK);
        }
    }
    let [i, j, k] = std::array::from_fn(|axis| lo[axis] + (hi[axis] - lo[axis]) / 2);
    Cell::new(piece.bricks[0].0.face, i, j, k)
}

/// A piece in the cells of a body.
struct Shape<'a> {
    grid: &'a Grid,
    face: u8,
    materials: &'a FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>,
    /// A smooth world's samples.
    distances: &'a FxHashMap<BrickKey, Box<[i8; BRICK_CELLS]>>,
    place: VolumeTransform,
    /// The body's blocks of 8 cells that may have any of it.
    blocks: FxHashSet<IVec3>,
    bounds: [IVec3; 2],
}

impl<'a> Shape<'a> {
    fn new(
        grid: &'a Grid,
        piece: &Loose,
        materials: &'a FxHashMap<BrickKey, Box<[u8; BRICK_CELLS]>>,
        distances: &'a FxHashMap<BrickKey, Box<[i8; BRICK_CELLS]>>,
        place: VolumeTransform,
    ) -> Self {
        let mut blocks = FxHashSet::default();
        let mut bounds = [IVec3::MAX, IVec3::MIN];
        for (key, _) in &piece.bricks {
            // The box of the brick's corners in the body, and a cell more.
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for corner in 0..8 {
                let at = std::array::from_fn(|axis| {
                    f64::from(origin(key)[axis] + (corner >> axis & 1) * BRICK)
                });
                let p = place.to_local(grid.position(key.face, at)) / grid.voxel_size();
                (lo, hi) = (lo.min(p), hi.max(p));
            }
            let lo = lo.round().as_ivec3() - 1;
            let hi = hi.round().as_ivec3() + 1;
            bounds = [bounds[0].min(lo), bounds[1].max(hi)];
            let (first, last) = (
                lo.div_euclid(IVec3::splat(8)),
                (hi - 1).div_euclid(IVec3::splat(8)),
            );
            for z in first.z..=last.z {
                for y in first.y..=last.y {
                    for x in first.x..=last.x {
                        blocks.insert(IVec3::new(x, y, z));
                    }
                }
            }
        }
        Self {
            grid,
            face: piece.bricks[0].0.face,
            materials,
            distances,
            place,
            blocks,
            bounds,
        }
    }

    /// The distance of the world's sample (i, j, k) to the piece's surface,
    /// and its material there. What is solid and not the piece's touches it at
    /// an edge at most: air a cell away.
    fn at(&self, [i, j, k]: [i32; 3]) -> (i32, u8) {
        let key = BrickKey::of_cell(self.face, 0, i, j, k);
        let at = Brick::index(i, j, k);
        let material = self.materials.get(&key).map_or(0, |brick| brick[at]);
        let distance = self
            .distances
            .get(&key)
            .map_or(-smooth::FAR, |d| d[at].into());
        if distance > 0 && material == 0 {
            return (-smooth::CELL, 0);
        }
        (distance, material)
    }
}

impl BodyShape for Shape<'_> {
    fn bounds(&self) -> [IVec3; 2] {
        self.bounds
    }

    fn uniform(&self, lo: IVec3, size: i32) -> Option<u8> {
        let (first, last) = (
            lo.div_euclid(IVec3::splat(8)),
            (lo + size - 1).div_euclid(IVec3::splat(8)),
        );
        let any = (first.z..=last.z).any(|z| {
            (first.y..=last.y)
                .any(|y| (first.x..=last.x).any(|x| self.blocks.contains(&IVec3::new(x, y, z))))
        });
        (!any).then_some(0)
    }

    fn cell(&self, c: IVec3) -> u8 {
        let p = self
            .place
            .to_world((c.as_dvec3() + 0.5) * self.grid.voxel_size());
        let Some(at) = self.grid.face_coords(self.face, p) else {
            return 0;
        };
        let [i, j, k] = at.map(|v| v.floor() as i32);
        self.materials
            .get(&BrickKey::of_cell(self.face, 0, i, j, k))
            .map_or(0, |brick| brick[Brick::index(i, j, k)])
    }

    fn sample(&self, c: IVec3) -> (f64, u8) {
        let p = self.place.to_world(c.as_dvec3() * self.grid.voxel_size());
        let Some(at) = self.grid.face_coords(self.face, p) else {
            return (-2.0, 0);
        };
        // The world's own samples, blended where the body's lie between them.
        let low = at.map(f64::floor);
        let within = DVec3::from_array(at) - DVec3::from_array(low);
        let corners: [(i32, u8); 8] = std::array::from_fn(|n| {
            self.at(std::array::from_fn(|a| low[a] as i32 + (n as i32 >> a & 1)))
        });
        let depth = smooth::blend(&corners.map(|(distance, _)| distance), within);
        if depth <= 0.0 {
            return (depth / f64::from(smooth::CELL), 0);
        }
        let weight = |n: usize| {
            let to = DVec3::from_array(std::array::from_fn(|a| (n >> a & 1) as f64));
            (DVec3::ONE - (within - to).abs()).element_product()
        };
        let material = (0..8)
            .filter(|n| corners[*n].1 != 0)
            .max_by(|a, b| weight(*a).total_cmp(&weight(*b)))
            .map_or(1, |n| corners[n].1);
        (depth / f64::from(smooth::CELL), material)
    }
}

#[cfg(test)]
mod tests;
