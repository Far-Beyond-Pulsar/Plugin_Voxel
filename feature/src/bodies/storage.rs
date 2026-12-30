//! The bodies' chunks on the GPU (`chunk_tree.wgsl`'s storage, written here
//! where the terrain's is written by its generation).
//!
//! A chunk is held once however many shapes hold it ([`BodyChunk`]: a rock
//! and its dug copy share all the dig left alone), in a slot of its own and
//! as many pages of leaves as it needs. A shape's chunks come up a few
//! milliseconds a frame, coarsest level first, and a body is drawn at the
//! finest level that is whole ([`Storage::finest`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{IVec3, Vec3};
use helio_voxel_world::body::hull::Hull;
use helio_voxel_world::body::tree::{BodyChunk, ChunkTree};
use helio_voxel_world::body::VoxelBody;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// No slot, page or chunk (`NONE` of chunk_tree.wgsl).
const NONE: u32 = u32::MAX;
/// Leaves of a page, and pages a chunk's leaves may take (`LEAF_PAGES`).
const PAGE: usize = 64;
const PAGES: usize = 64;
/// Smooth leaves whose samples a page of details holds.
const SMOOTH_PAGE: usize = 32;
/// Frames a shape no body shows keeps its chunks.
const KEPT_FRAMES: u64 = 120;
/// How long a frame spends on chunks coming up, at least one batch.
const UPLOAD_TIME: Duration = Duration::from_millis(2);
const BATCH: usize = 16;

/// The storage arrays, in the order of [`BINDINGS`].
const ARRAYS: usize = 11;
/// Each array's binding of group 0 (chunk_tree.wgsl) and bytes an item.
const BINDINGS: [(u32, u64, Unit, &str); ARRAYS] = [
    (2, 48, Unit::Slot, "voxel body chunks"),
    (3, 64 * 16, Unit::Slot, "voxel body mids"),
    (4, 64 * 4, Unit::Slot, "voxel body mid leaves"),
    (8, 64 * 4, Unit::Slot, "voxel body mid materials"),
    (14, PAGES as u64 * 4, Unit::Slot, "voxel body leaf pages"),
    (18, 4, Unit::Slot, "voxel body chunk details"),
    (5, PAGE as u64 * 8, Unit::Page, "voxel body leaves"),
    (6, PAGE as u64 * 2, Unit::Page, "voxel body leaf materials"),
    (15, PAGE as u64 * 2, Unit::Page, "voxel body leaf normals"),
    (16, 8, Unit::Page, "voxel body detail pages"),
    (17, 4096, Unit::Detail, "voxel body details"),
];

/// What an array holds an item of.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    /// A chunk.
    Slot,
    /// 64 leaves.
    Page,
    /// 64 leaves' cells, where they differ, or 32 smooth leaves' samples.
    Detail,
}

/// Numbers handed out and taken back, the lowest free one first used.
#[derive(Default)]
struct Numbers {
    next: u32,
    free: Vec<u32>,
}

impl Numbers {
    fn take(&mut self) -> u32 {
        self.free.pop().unwrap_or_else(|| {
            self.next += 1;
            self.next - 1
        })
    }
}

/// A chunk on the GPU.
struct Held {
    slot: u32,
    pages: Vec<u32>,
    details: Vec<u32>,
    /// The levels of shapes that hold it.
    users: u32,
}

/// A level of a shape: its box of chunks.
struct Level {
    lo: IVec3,
    size: IVec3,
    chunks: Vec<(IVec3, BodyChunk)>,
    /// Those of `chunks` not up yet.
    missing: Vec<usize>,
}

struct Shape {
    body: Arc<VoxelBody>,
    levels: Vec<Level>,
    /// Its first row in the level rows.
    first_level: u32,
    hull: Hull,
    /// Its hull as [`hull_planes`].
    planes: [f32; PLANE_WORDS],
    /// Its hull's first corner in the hull rows.
    first_corner: u32,
    seen: u64,
    /// It was announced before a body showed it.
    announced: bool,
    /// A body shows it.
    shown: bool,
}

impl Shape {
    fn new(body: &Arc<VoxelBody>, seen: u64) -> Self {
        let levels = (0..body.levels())
            .map(|level| {
                let [lo, hi] = body.chunk_box(level).unwrap_or_default();
                let chunks: Vec<_> = body
                    .chunks(level)
                    .filter_map(|key| Some((key, body.chunk(level, key)?)))
                    .collect();
                Level {
                    lo,
                    size: hi - lo,
                    missing: (0..chunks.len()).collect(),
                    chunks,
                }
            })
            .collect();
        let hull = body.hull().unwrap_or_default();
        Self {
            body: body.clone(),
            levels,
            first_level: 0,
            planes: hull_planes(&hull),
            hull,
            first_corner: 0,
            seen,
            announced: false,
            shown: false,
        }
    }

    /// Whether the rest of it comes up now, whatever that takes: it leaves
    /// the ground in this frame, which showed it whole until the last.
    fn due(&self) -> bool {
        self.announced && self.shown
    }

    fn missing(&self) -> usize {
        self.levels.iter().map(|l| l.missing.len()).sum()
    }

    /// The chunks to bring up next, each its level and its number there: the
    /// coarsest level's first, and of each level the last missing first. A
    /// small piece's levels come together, so no frame shows it coarse.
    fn next(&self) -> Vec<(usize, usize)> {
        let levels = self.levels.iter().enumerate().rev();
        levels
            .flat_map(|(level, l)| l.missing.iter().rev().map(move |&i| (level, i)))
            .take(BATCH)
            .collect()
    }

    /// Those chunks' trees. Only what nobody made ahead is made here, which
    /// may have to wait for other work.
    fn trees(&self, batch: &[(usize, usize)]) -> Vec<(BodyChunk, Option<ChunkTree>)> {
        let mut trees: Vec<_> = batch
            .iter()
            .map(|&(level, i)| {
                let (key, chunk) = &self.levels[level].chunks[i];
                let tree = self.body.made_tree(level as u32, *key);
                (chunk.clone(), tree)
            })
            .collect();
        let missing = trees.iter().filter(|(_, tree)| tree.is_none()).count();
        if missing > 0 {
            trees
                .par_iter_mut()
                .zip(batch)
                .filter(|((_, tree), _)| tree.is_none())
                .for_each(|((_, tree), &(level, i))| {
                    *tree = self.body.tree(level as u32, self.levels[level].chunks[i].0);
                });
        }
        trees
    }
}

/// `BodyLevel` of bodies.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuLevel {
    lo: [i32; 3],
    first: u32,
    size: [i32; 3],
    planes: u32,
}

/// The directions of a hull's planes that are not its box's, in the order
/// `hull_span` of bodies.wgsl takes them: across a cube's edges and corners.
const DIRECTIONS: [[f32; 3]; 10] = [
    [1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, 1.0, -1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, 1.0],
    [-1.0, 1.0, 1.0],
];
const PLANE_WORDS: usize = 2 * DIRECTIONS.len();
/// Planes further than any body reaches: they bound nothing.
const OPEN: f32 = 1e7;

/// How far `hull` reaches both ways along each of [`DIRECTIONS`] (voxels):
/// the least and then the most, of the first four directions, the next four
/// and the last two.
fn hull_planes(hull: &Hull) -> [f32; PLANE_WORDS] {
    let mut words = [0.0; PLANE_WORDS];
    let groups = [(0, 0, 4), (4, 8, 4), (8, 16, 2)];
    for (first, at, count) in groups {
        for i in 0..count {
            let way = Vec3::from_array(DIRECTIONS[first + i]);
            let along = hull.corners.iter().map(|corner| way.dot(*corner));
            let [lo, hi] = along.fold([OPEN, -OPEN], |[lo, hi], a| [lo.min(a), hi.max(a)]);
            words[at + i] = lo;
            words[at + count + i] = hi;
        }
    }
    words
}

/// What a shape's bodies are drawn from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Drawn {
    pub first_level: u32,
    pub levels: u32,
    /// Its hull's first row.
    pub first_corner: u32,
    /// The finest level that is whole.
    pub finest: u32,
}

/// The chunks of the shapes bodies show.
pub(super) struct Storage {
    arrays: [wgpu::Buffer; ARRAYS],
    /// Items the arrays hold, by [`Unit`].
    capacity: [u32; 3],
    slots: Numbers,
    pages: Numbers,
    details: Numbers,
    chunks: FxHashMap<BodyChunk, Held>,
    /// By the body's address, which `Shape::body` keeps its own.
    shapes: FxHashMap<usize, Shape>,
    pub levels: Table,
    pub grid: Table,
    /// The shapes' hulls (`body_hulls` of bodies.wgsl), and the corners of the
    /// one with the most triangles.
    pub hulls: Table,
    pub most_corners: u32,
    /// Changes whenever a buffer of it does.
    pub version: u64,
}

/// A buffer written whole, and made larger when what it holds is.
pub(super) struct Table {
    pub buffer: wgpu::Buffer,
    label: &'static str,
}

impl Table {
    pub fn new(device: &wgpu::Device, label: &'static str, size: u64) -> Self {
        Self {
            buffer: storage(device, label, size),
            label,
        }
    }

    /// Writes `bytes`; whether the buffer is another now.
    pub fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
        let grown = self.buffer.size() < bytes.len() as u64;
        if grown {
            let size = (bytes.len() as u64).next_power_of_two();
            self.buffer = storage(device, self.label, size);
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        grown
    }
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// A unit vector in 16 bits (octahedral, a byte an axis; `leaf_out` of
/// bodies.wgsl), 0 for none.
fn pack_normal(n: Vec3) -> u16 {
    let sum = n.abs().element_sum();
    if sum == 0.0 {
        return 0;
    }
    let mut p = [n.x / sum, n.y / sum];
    if n.z < 0.0 {
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        p = [
            (1.0 - p[1].abs()) * sign(p[0]),
            (1.0 - p[0].abs()) * sign(p[1]),
        ];
    }
    let [x, y] = p.map(|v| ((v + 1.0) * 127.5).round() as u16);
    // 0 is no normal: its neighbour is as good a straight down.
    (x | y << 8).max(1)
}

/// The words of a 64-bit mask.
fn words(mask: u64) -> [u32; 2] {
    [mask as u32, (mask >> 32) as u32]
}

/// A material as the shaders' pair of what shows on a chunk's top and below.
fn pair(m: u8) -> u32 {
    u32::from(m) | u32::from(m) << 8
}

impl Storage {
    pub fn new(device: &wgpu::Device) -> Self {
        let capacity = [64, 256, 16];
        Self {
            arrays: BINDINGS.map(|(_, bytes, unit, label)| {
                storage(device, label, bytes * u64::from(capacity[unit as usize]))
            }),
            capacity,
            slots: Numbers::default(),
            pages: Numbers::default(),
            details: Numbers::default(),
            chunks: FxHashMap::default(),
            shapes: FxHashMap::default(),
            levels: Table::new(device, "voxel body levels", 1024),
            grid: Table::new(device, "voxel body chunk grids", 4096),
            hulls: Table::new(device, "voxel body hulls", 4096),
            most_corners: 0,
            version: 0,
        }
    }

    /// The bind group entries of the chunks.
    pub fn entries(&self) -> impl Iterator<Item = wgpu::BindGroupEntry<'_>> {
        BINDINGS
            .iter()
            .zip(&self.arrays)
            .map(|((binding, ..), buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
    }

    /// The bindings of [`Self::entries`].
    pub fn bindings() -> impl Iterator<Item = u32> {
        BINDINGS.iter().map(|(binding, ..)| *binding)
    }

    /// Bytes the chunks take on the GPU, held for or free.
    pub fn bytes(&self) -> u64 {
        self.arrays.iter().map(wgpu::Buffer::size).sum()
    }

    /// Chunks held.
    pub fn held(&self) -> usize {
        self.chunks.len()
    }

    /// Whether every shape is up whole.
    pub fn settled(&self) -> bool {
        self.shapes.values().all(|s| s.missing() == 0)
    }

    /// Takes the shapes the frame's bodies show, and `coming`, those about to
    /// be shown: brings up chunks of those not whole, as many as a frame has
    /// time for (`all`: every one), and lets go of shapes no body has shown
    /// for a while. One that was coming is whole when it is shown.
    pub fn sync<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shapes: impl Iterator<Item = &'a Arc<VoxelBody>>,
        coming: &'a [Arc<VoxelBody>],
        frame: u64,
        all: bool,
    ) {
        let mut changed = false;
        let shapes = shapes.map(|body| (body, true));
        for (body, shown) in shapes.chain(coming.iter().map(|body| (body, false))) {
            let shape = self
                .shapes
                .entry(Arc::as_ptr(body) as usize)
                .or_insert_with(|| {
                    changed = true;
                    Shape::new(body, frame)
                });
            shape.seen = frame;
            shape.shown |= shown;
            shape.announced |= !shown;
        }
        changed |= self.release(frame);
        changed |= self.bring_up(device, queue, all);
        if changed {
            self.write_tables(device, queue);
        }
    }

    /// What bodies of `shape` are drawn from (none: no level of it is whole
    /// yet).
    pub fn drawn(&self, shape: &Arc<VoxelBody>) -> Option<Drawn> {
        let shape = self.shapes.get(&(Arc::as_ptr(shape) as usize))?;
        let whole = shape
            .levels
            .iter()
            .rev()
            .take_while(|l| l.missing.is_empty())
            .count() as u32;
        let levels = shape.levels.len() as u32;
        (whole > 0).then_some(Drawn {
            first_level: shape.first_level,
            levels,
            first_corner: shape.first_corner,
            finest: levels - whole,
        })
    }

    /// The corners of `shape`'s hull, in its voxels.
    pub fn corners(&self, shape: &Arc<VoxelBody>) -> &[Vec3] {
        let shape = self.shapes.get(&(Arc::as_ptr(shape) as usize));
        shape.map_or(&[], |s| &s.hull.corners)
    }

    /// Lets go of shapes not shown for [`KEPT_FRAMES`]; whether any was.
    fn release(&mut self, frame: u64) -> bool {
        let gone: Vec<usize> = self
            .shapes
            .iter()
            .filter(|(_, s)| frame.saturating_sub(s.seen) > KEPT_FRAMES)
            .map(|(k, _)| *k)
            .collect();
        for key in &gone {
            let Some(shape) = self.shapes.remove(key) else {
                continue;
            };
            for level in &shape.levels {
                for (i, (_, chunk)) in level.chunks.iter().enumerate() {
                    if !level.missing.contains(&i) {
                        self.leave(chunk);
                    }
                }
            }
        }
        !gone.is_empty()
    }

    /// One user less of `chunk`.
    fn leave(&mut self, chunk: &BodyChunk) {
        let Some(held) = self.chunks.get_mut(chunk) else {
            return;
        };
        held.users -= 1;
        if held.users == 0 {
            if let Some(held) = self.chunks.remove(chunk) {
                self.slots.free.push(held.slot);
                self.pages.free.extend(held.pages);
                self.details.free.extend(held.details);
            }
        }
    }

    /// Brings up missing chunks; whether any came.
    fn bring_up(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, all: bool) -> bool {
        // What another shape has up already is up for this one.
        let mut came = false;
        for shape in self.shapes.values_mut() {
            for level in &mut shape.levels {
                let chunks = &mut self.chunks;
                level.missing.retain(|&i| {
                    let Some(held) = chunks.get_mut(&level.chunks[i].1) else {
                        return true;
                    };
                    held.users += 1;
                    came = true;
                    false
                });
            }
        }
        // Those due first, then the shapes with the least to do (a dug rock's
        // few chunks), each from its coarsest level.
        let mut waiting: Vec<(bool, usize, usize)> = self
            .shapes
            .iter()
            .map(|(key, s)| (!s.due(), s.missing(), *key))
            .filter(|(_, missing, _)| *missing > 0)
            .collect();
        waiting.sort_unstable();
        let started = Instant::now();
        for (later, _, key) in waiting {
            while let Some(shape) = self.shapes.get(&key) {
                let batch = shape.next();
                if batch.is_empty() {
                    break;
                }
                for (chunk, tree) in shape.trees(&batch) {
                    // A body may hold one chunk in two places.
                    if let Some(held) = self.chunks.get_mut(&chunk) {
                        held.users += 1;
                        continue;
                    }
                    let held = self.upload(device, queue, tree.as_ref());
                    self.chunks.insert(chunk, held);
                }
                if let Some(shape) = self.shapes.get_mut(&key) {
                    for (level, _) in batch {
                        shape.levels[level].missing.pop();
                    }
                }
                came = true;
                if !all && later && started.elapsed() > UPLOAD_TIME {
                    return came;
                }
            }
        }
        came
    }

    /// Writes a chunk to a slot and pages of its own.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tree: Option<&ChunkTree>,
    ) -> Held {
        let empty = ChunkTree::empty();
        let tree = tree.unwrap_or(&empty);
        let slot = self.slots.take();
        let pages: Vec<u32> = tree
            .leaves
            .chunks(PAGE)
            .map(|_| self.pages.take())
            .collect();
        // Each page's cells, where any of its leaves' differ, or its samples.
        let details: Vec<[Option<u32>; 2]> = tree
            .leaves
            .chunks(PAGE)
            .map(|leaves| {
                let smooth = leaves.iter().any(|l| l.samples.is_some());
                let cells = leaves.iter().any(|l| l.cells.is_some());
                [smooth || cells, smooth && leaves.len() > SMOOTH_PAGE]
                    .map(|wanted| wanted.then(|| self.details.take()))
            })
            .collect();
        self.grow(device, queue);
        let put = |array: usize, item: u32, bytes: &[u8]| {
            let (_, size, ..) = BINDINGS[array];
            debug_assert_eq!(bytes.len() as u64, size);
            queue.write_buffer(&self.arrays[array], u64::from(item) * size, bytes);
        };
        let [o, f] = [tree.root_occ, tree.root_full].map(words);
        let meta: [u32; 12] = [
            o[0],
            o[1],
            f[0],
            f[1],
            tree.z[0] as u32,
            tree.z[1] as u32,
            tree.leaves.len() as u32,
            pages.len() as u32,
            0,
            0,
            0,
            0,
        ];
        put(0, slot, bytemuck::cast_slice(&meta));
        let mids: Vec<u32> = tree
            .mids
            .iter()
            .flat_map(|[occ, full]| [words(*occ), words(*full)])
            .flatten()
            .collect();
        put(1, slot, bytemuck::cast_slice(&mids));
        put(2, slot, bytemuck::cast_slice(&tree.first));
        put(3, slot, bytemuck::cast_slice(&tree.mid_material.map(pair)));
        let mut listed = [NONE; PAGES];
        listed[..pages.len()].copy_from_slice(&pages);
        put(4, slot, bytemuck::cast_slice(&listed));
        let smooth = tree.leaves.iter().any(|l| l.samples.is_some());
        let any = u32::from(!smooth && details.iter().any(|d| d[0].is_some()));
        put(5, slot, bytemuck::bytes_of(&any));
        for ((leaves, page), detail) in tree.leaves.chunks(PAGE).zip(&pages).zip(&details) {
            let mut masks = [[0u32; 2]; PAGE];
            let mut materials = [0u16; PAGE];
            let mut normals = [0u16; PAGE];
            for (i, leaf) in leaves.iter().enumerate() {
                masks[i] = words(leaf.mask);
                materials[i] = pair(leaf.material) as u16;
                normals[i] = pack_normal(leaf.normal);
            }
            put(6, *page, bytemuck::cast_slice(&masks));
            put(7, *page, bytemuck::cast_slice(&materials));
            put(8, *page, bytemuck::cast_slice(&normals));
            put(
                9,
                *page,
                bytemuck::cast_slice(&detail.map(|detail| detail.unwrap_or(NONE))),
            );
            if smooth {
                for (leaves, detail) in leaves.chunks(SMOOTH_PAGE).zip(detail) {
                    let mut samples = [0u8; 4096];
                    for (leaf, to) in leaves.iter().zip(samples.chunks_mut(128)) {
                        if let Some(from) = &leaf.samples {
                            to.copy_from_slice(&from[..]);
                        }
                    }
                    if let Some(detail) = detail {
                        put(10, *detail, &samples);
                    }
                }
                continue;
            }
            let Some(detail) = detail[0] else {
                continue;
            };
            // A leaf's 16 columns, a byte a cell up each.
            let mut cells = [0u8; 4096];
            for (i, leaf) in leaves.iter().enumerate() {
                for bit in 0..64 {
                    let m = leaf.cells.as_ref().map_or(leaf.material, |c| c[bit]);
                    cells[i * 64 + (bit & 15) * 4 + (bit >> 4)] = m;
                }
            }
            put(10, detail, &cells);
        }
        Held {
            slot,
            pages,
            details: details.into_iter().flatten().flatten().collect(),
            users: 1,
        }
    }

    /// Makes the arrays as large as what was handed out, twice over, with
    /// what they hold.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let wanted = [self.slots.next, self.pages.next, self.details.next];
        let short: [bool; 3] = std::array::from_fn(|u| wanted[u] > self.capacity[u]);
        if short == [false; 3] {
            return;
        }
        for u in 0..3 {
            if short[u] {
                self.capacity[u] = wanted[u].next_power_of_two();
            }
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("voxel bodies grow"),
        });
        for ((_, bytes, unit, label), buffer) in BINDINGS.iter().zip(&mut self.arrays) {
            if !short[*unit as usize] {
                continue;
            }
            let size = bytes * u64::from(self.capacity[*unit as usize]);
            let larger = storage(device, label, size);
            encoder.copy_buffer_to_buffer(buffer, 0, &larger, 0, buffer.size());
            *buffer = larger;
        }
        // With the writes so far, before those to come.
        queue.submit([encoder.finish()]);
        self.version += 1;
    }

    /// Puts every shape's hull planes out of reach, so walks run from face to
    /// face of the box: what a walk the planes bound must agree with.
    #[cfg(test)]
    pub fn open_hulls(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for shape in self.shapes.values_mut() {
            for (first, count) in [(0, 4), (8, 4), (16, 2)] {
                shape.planes[first..first + count].fill(-OPEN);
                shape.planes[first + count..first + 2 * count].fill(OPEN);
            }
        }
        self.write_tables(device, queue);
    }

    /// Writes every shape's level rows, hull planes, chunk boxes and hull.
    fn write_tables(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut rows: Vec<GpuLevel> = Vec::new();
        let mut grid: Vec<u32> = Vec::new();
        let mut hulls: Vec<[f32; 4]> = Vec::new();
        self.most_corners = 0;
        for shape in self.shapes.values_mut() {
            shape.first_level = rows.len() as u32;
            shape.first_corner = hulls.len() as u32;
            let corners = shape.hull.triangles.len() as u32 * 3;
            self.most_corners = self.most_corners.max(corners);
            hulls.extend(shape.hull.triangles.iter().flatten().map(|&corner| {
                let at = shape.hull.corners[corner as usize];
                at.extend(corners as f32).to_array()
            }));
            let planes = grid.len() as u32;
            grid.extend(shape.planes.map(f32::to_bits));
            for level in &shape.levels {
                let first = grid.len();
                rows.push(GpuLevel {
                    lo: level.lo.to_array(),
                    first: first as u32,
                    size: level.size.to_array(),
                    planes,
                });
                grid.resize(first + level.size.element_product() as usize, NONE);
                for (key, chunk) in &level.chunks {
                    if let Some(held) = self.chunks.get(chunk) {
                        let at = *key - level.lo;
                        let at = at.x + level.size.x * (at.y + level.size.y * at.z);
                        grid[first + at as usize] = held.slot;
                    }
                }
            }
        }
        let grown = self
            .levels
            .write(device, queue, bytemuck::cast_slice(&rows))
            | self.grid.write(device, queue, bytemuck::cast_slice(&grid))
            | self
                .hulls
                .write(device, queue, bytemuck::cast_slice(&hulls));
        self.version += u64::from(grown);
    }
}
