//! The host interface (frames, picks, the gbuffer) and the terrain half of
//! the shaders: the terrain program composed with the world helpers, checked
//! against the CPU field.
use crate::planet::Planet;
use crate::shape::BlockShapes;
use crate::terrain::TerrainProgram;
use bytemuck::{Pod, Zeroable};
use glam::IVec4;
use wgpu::util::DeviceExt;

/// Where scene content publishes its voxel volumes for the voxel feature's
/// pass ([`helio_core::PayloadContract`]).
pub const VOXEL_FRAME: helio_core::PayloadContract<PlanetFrame> =
    helio_core::PayloadContract::new("voxel.frame");

pub use crate::frame::{
    MaterialFace, MaterialTextures, PickHit, PickRequest, PickResult, PlanetFrame, VolumeAnswers,
    VolumeFrame, VolumeRequests, NO_MATERIAL_ROW,
};
pub use crate::terrain::{MaterialAppearance, TerrainAppearance, MATERIALS};

// `NO_MATERIAL_ROW` is a row of the materials' table to the shaders.
const _: () = assert!(NO_MATERIAL_ROW == helio_mats::GpuMaterial::NO_TEXTURE);

/// `VoxelFaces` of chunk_draw.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FacesGpu {
    /// Top, side, bottom: linear colour, material row bits.
    face: [FaceGpu; 3],
    tile_m: f32,
    scatter: u32,
    _pad: [u32; 2],
}

/// `VoxelFace` of chunk_draw.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct FaceGpu {
    colour: [f32; 3],
    row: u32,
}

/// `VoxelMaterials` of chunk_draw.wgsl: a volume's materials
/// ([`material_table`]).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ChunkMaterials {
    rows: [helio_mats::MaterialRow; MATERIALS],
    faces: [FacesGpu; MATERIALS],
    variation: [VariationGpu; MATERIALS],
    detail: [f32; 4],
    /// `BlockShapes::packed`.
    pub(crate) shapes: [u32; MATERIALS / 4],
}

/// `VoxelVariation` of chunk_draw.wgsl: how the voxel terrain varies a
/// material over the land (dry, middle and lush patch tints of its faces'
/// colours; `tints[f][3]` 1: face f varies).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct VariationGpu {
    tints: [[f32; 4]; 3],
}

/// The voxel materials of `appearance`: each id's material as an ordinary
/// material row (the materials' [`helio_mats::MaterialRow`]: linear base
/// colour, roughness, emission as the colour times its strength, and two-
/// sided foliage for a material that lets light through), what its faces
/// show (`textures`), the voxel's own variation of it (patch tints) and its
/// detail weights, and its blocks' `shapes`. sRGB is public, so colours convert once, not per pixel.
pub(crate) fn material_table(
    appearance: &TerrainAppearance,
    textures: &[MaterialTextures],
    shapes: &BlockShapes,
) -> Box<ChunkMaterials> {
    let clean = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let linear = |c: [f32; 3]| {
        [
            clean(c[0]).powf(2.2),
            clean(c[1]).powf(2.2),
            clean(c[2]).powf(2.2),
        ]
    };
    let rows = std::array::from_fn(|id| {
        let m = &appearance.materials[id];
        let base = linear([m.colour[0], m.colour[1], m.colour[2]]);
        let emission = if m.emission.is_finite() {
            m.emission.clamp(0.0, 64.0)
        } else {
            0.0
        };
        let row = helio_mats::MaterialRow::new(
            [base[0], base[1], base[2], 1.0],
            clean(m.colour[3]),
            clean(m.metallic),
            base,
            emission,
        );
        // A leaf's transmission is a multiple of its colour, not a share of
        // the light: keep it up to the row's bound (the frame's surface
        // bounds the light through by energy).
        let transmission = if m.transmission.is_finite() {
            m.transmission.clamp(0.0, helio_mats::TRANSMISSION_MAX)
        } else {
            0.0
        };
        if transmission > 0.0 {
            row.foliage(transmission)
        } else {
            row
        }
    });
    let shown = |id: usize| textures.iter().find(|t| t.material as usize == id);
    let faces = std::array::from_fn(|id| {
        let m = &appearance.materials[id];
        let own = linear([m.colour[0], m.colour[1], m.colour[2]]);
        let shown = shown(id);
        FacesGpu {
            face: std::array::from_fn(|f| match shown.map(|t| t.faces[f]) {
                Some(face) => FaceGpu {
                    colour: face.colour.map_or(own, |c| c.map(clean)),
                    row: face.row,
                },
                None => FaceGpu {
                    colour: own,
                    row: NO_MATERIAL_ROW,
                },
            }),
            tile_m: shown.map_or(0.0, |t| t.tile_m.max(0.0)),
            scatter: shown.is_some_and(|t| t.scatter).into(),
            _pad: [0; 2],
        }
    });
    let variation = std::array::from_fn(|id| {
        let m = &appearance.materials[id];
        let base = linear([m.colour[0], m.colour[1], m.colour[2]]);
        let Some(patches) = m.patches else {
            return VariationGpu::default();
        };
        // A patch colour as a tint of the material's colour (a channel the
        // colour lacks stays black).
        let mut tints = patches.map(|patch| {
            let patch = linear(patch);
            let tint = |c: usize| {
                if base[c] > 0.0 {
                    patch[c] / base[c]
                } else {
                    0.0
                }
            };
            [tint(0), tint(1), tint(2), 0.0]
        });
        for (f, tint) in tints.iter_mut().enumerate() {
            let same = shown(id).is_none_or(|t| t.faces[f].row == t.faces[0].row);
            tint[3] = f32::from(u8::from(same));
        }
        VariationGpu { tints }
    });
    Box::new(ChunkMaterials {
        rows,
        faces,
        variation,
        detail: appearance.detail.map(clean),
        shapes: shapes.packed(),
    })
}

/// `World` of world.wgsl: the grid mapping.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WorldGpu {
    /// reference cells, layer thickness (mm), grid cells, level offset.
    grid: [i32; 4],
    /// domain scale (Q24), pad.
    scale: [u32; 4],
    /// sphere domain constants (`Grid::sphere_constants`).
    sphere: [u32; 4],
}

impl WorldGpu {
    pub(crate) fn new(planet: &Planet) -> Self {
        let g = planet.grid();
        Self {
            grid: [
                g.reference_cells(),
                g.layer_mm() as i32,
                g.cells(),
                g.level_offset() as i32,
            ],
            scale: {
                let (inv, shift, layer_q16) = g.volume_constants();
                [g.domain_scale(), inv, shift, layer_q16]
            },
            sphere: g.sphere_constants(),
        }
    }
}

/// The program's tables as `terrain_tables` (binding 40): at least one
/// `vec4<u32>`, a whole number of them.
pub(crate) fn tables_buffer(device: &wgpu::Device, program: &TerrainProgram) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let mut words = program.tables.to_vec();
    words.resize(words.len().max(4).next_multiple_of(4), 0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain tables"),
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Most probes a region lookup makes (`terrain_region`): the table is at
/// most half full.
const REGION_PROBES: usize = 64;

/// Region bytes a frame admits at most: what [`RegionPool::flush`] uploads.
/// A flight can finish tens of megabytes of regions at once, and writing them
/// in one frame held it for tens of milliseconds.
const REGION_UPLOAD_BYTES: usize = 4 << 20;

/// A region key's hash (`terrain_region_hash` in WGSL).
fn region_hash(key: [u32; 2]) -> u32 {
    let h = key[0].wrapping_mul(0x9e37_79b1) ^ key[1].wrapping_mul(0x85eb_ca77);
    (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d) ^ (h >> 13)
}

/// A program's regions on the GPU (`terrain_regions`, binding 41;
/// [`crate::terrain::TerrainRegions`]): an open-addressed table of the
/// resident keys and the regions' words, which the field makes on the CPU
/// the first time a footprint needs them. Layout (`vec4<u32>`): a head
/// (table mask, capacity, words a region, where regions start in words /
/// 4), the table (key, slot + 1), then the regions.
pub(crate) struct RegionPool {
    source: Option<crate::terrain::Regions>,
    words: usize,
    capacity: usize,
    entries: usize,
    buffer: wgpu::Buffer,
    resident: rustc_hash::FxHashMap<[u32; 2], (u32, u64)>,
    free: Vec<u32>,
    /// The table as the GPU has it after the next flush.
    table: Vec<[u32; 4]>,
    /// Regions made since the last flush, the table's entries written since,
    /// and whether some left it (then all of it is written).
    pending: Vec<(u32, Vec<u32>)>,
    written: Vec<u32>,
    evicted: bool,
    /// What makes the missing ones off the frame, those this frame asked for
    /// so far, and those made that found no room yet.
    wanted: Option<crate::region_makers::Wanted>,
    asks: Vec<[u32; 2]>,
    roomless: rustc_hash::FxHashMap<[u32; 2], Vec<u32>>,
}

impl RegionPool {
    /// Device memory it takes.
    pub(crate) fn bytes(&self) -> u64 {
        self.buffer.size()
    }

    /// A pool of `capacity` regions of `program`'s (none without regions:
    /// a one-word buffer for the binding).
    pub(crate) fn new(device: &wgpu::Device, program: &TerrainProgram, capacity: usize) -> Self {
        let source = program.regions.clone();
        let capacity = if source.is_some() { capacity.max(1) } else { 0 };
        let words = source
            .as_ref()
            .map_or(4, |r| r.0.words().next_multiple_of(4));
        let entries = (2 * capacity).next_power_of_two();
        let size = 16 * (1 + entries as u64) + 4 * (words * capacity) as u64;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain regions"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut head = buffer
                .slice(..16)
                .get_mapped_range_mut()
                .expect("a mapped region head");
            let head_words = [
                (entries - 1) as u32,
                capacity as u32,
                words as u32,
                (1 + entries) as u32,
            ];
            head.copy_from_slice(bytemuck::cast_slice(&head_words));
        }
        buffer.unmap();
        let wanted = source
            .clone()
            .map(|source| crate::region_makers::Wanted::new(source, words));
        Self {
            source,
            words,
            capacity,
            entries,
            buffer,
            resident: Default::default(),
            free: (0..capacity as u32).rev().collect(),
            table: vec![[0; 4]; entries],
            pending: Vec::new(),
            written: Vec::new(),
            evicted: false,
            wanted,
            asks: Vec::new(),
            roomless: Default::default(),
        }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// The regions the program reads over footprint columns `[i0, i1] x
    /// [j0, j1]` of `face` at grid level `level` (none without regions).
    pub(crate) fn keys(
        &self,
        grid: &crate::grid::Grid,
        face: u8,
        level: u32,
        i: [i32; 2],
        j: [i32; 2],
    ) -> Vec<[u32; 2]> {
        let mut out = Vec::new();
        if let Some(r) = &self.source {
            r.0.keys(grid, face, level, i, j, &mut out);
        }
        out
    }

    /// Make room for `n` more regions besides those `frame` keeps,
    /// evicting the longest unused (an eighth of the pool at least:
    /// evictions come in batches, not a table upload a footprint): how many
    /// fit.
    fn room(&mut self, n: usize, frame: u64) -> usize {
        if self.free.len() < n {
            let mut old: Vec<([u32; 2], u32, u64)> = self
                .resident
                .iter()
                .filter(|(_, e)| e.1 < frame)
                .map(|(k, e)| (*k, e.0, e.1))
                .collect();
            old.sort_unstable_by_key(|e| (e.2, e.0));
            for e in old
                .iter()
                .take((n - self.free.len()).max(self.capacity / 8))
            {
                self.resident.remove(&e.0);
                self.free.push(e.1);
            }
            // What is left finds its entries again.
            self.evicted = true;
            self.table.fill([0; 4]);
            let mut keys: Vec<_> = self.resident.iter().map(|(k, e)| (*k, e.0)).collect();
            keys.sort_unstable();
            for (key, slot) in keys {
                self.enter(key, slot);
            }
        }
        n.min(self.free.len())
    }

    /// Region `key` is in `slot`, says the table: its entry.
    fn enter(&mut self, key: [u32; 2], slot: u32) -> u32 {
        let mask = self.entries - 1;
        let first = region_hash(key) as usize;
        let at = (0..REGION_PROBES)
            .map(|probe| (first + probe) & mask)
            .find(|&at| self.table[at][2] == 0)
            .expect("region table clustered");
        self.table[at] = [key[0], key[1], slot + 1, 0];
        at as u32
    }

    /// Region `key`'s words `w` into a free slot, kept through `frame`.
    fn place(&mut self, key: [u32; 2], w: Vec<u32>, frame: u64) {
        let slot = self.free.pop().expect("a free region slot");
        self.resident.insert(key, (slot, frame));
        self.pending.push((slot, w));
        let entry = self.enter(key, slot);
        self.written.push(entry);
    }

    /// Keep regions `keys` resident through `frame`, making the missing
    /// ones now (on the CPU, in parallel): false when the pool cannot hold
    /// them besides those `frame` keeps (then nothing is made).
    pub(crate) fn reserve_now(&mut self, keys: &[[u32; 2]], frame: u64) -> bool {
        use rayon::prelude::*;
        let Some(source) = self.source.clone() else {
            return true;
        };
        let mut missing = Vec::new();
        for k in keys {
            match self.resident.get_mut(k) {
                Some(e) => e.1 = e.1.max(frame),
                None => missing.push(*k),
            }
        }
        if self.room(missing.len(), frame) < missing.len() {
            return false;
        }
        let words = self.words;
        let made: Vec<Vec<u32>> = missing
            .par_iter()
            .map(|k| {
                let mut w = vec![0u32; words];
                source.0.region(*k, &mut w[..source.0.words()]);
                w
            })
            .collect();
        for (k, w) in missing.into_iter().zip(made) {
            self.place(k, w, frame);
        }
        true
    }

    /// Whether regions `keys` are all resident; the missing ones are made off
    /// the frame (all of them, so a footprint's come together).
    pub(crate) fn request(&mut self, keys: &[[u32; 2]]) -> bool {
        let mut resident = true;
        for &k in keys {
            if !self.resident.contains_key(&k) {
                resident = false;
                self.make(k);
            }
        }
        resident
    }

    /// Whether the CPU has `planet`'s ground over base cell `cell` at hand.
    /// Otherwise its regions are being made off the frame. A region this
    /// pool has on the GPU may be one the planet no longer keeps: asking the
    /// planet for its ground then makes it on the spot (26 ms and more), so
    /// it is made off the frame again.
    pub(crate) fn is_made(&mut self, planet: &crate::Planet, cell: crate::grid::Cell) -> bool {
        let column = crate::terrain::Column {
            face: cell.face,
            i: cell.i,
            j: cell.j,
            level: 0,
        };
        if planet.field().is_made(column) {
            return true;
        }
        for key in self.keys(planet.grid(), cell.face, 0, [cell.i; 2], [cell.j; 2]) {
            self.make(key);
        }
        false
    }

    /// Have region `key` made off the frame ([`crate::region_makers`]), after
    /// those asked for before it.
    fn make(&mut self, key: [u32; 2]) {
        if !self.roomless.contains_key(&key) {
            self.asks.push(key);
        }
    }

    /// Whether regions `keys` are all resident, kept through `frame` if
    /// so. Missing ones are made off the frame and enter
    /// the pool on a later call: a footprint waits for its regions instead
    /// of the frame making them.
    pub(crate) fn reserve(&mut self, keys: &[[u32; 2]], frame: u64) -> bool {
        if self.source.is_none() {
            return true;
        }
        self.admit(frame);
        let mut ready = true;
        for &k in keys {
            if let Some(e) = self.resident.get_mut(&k) {
                e.1 = e.1.max(frame);
                continue;
            }
            ready = false;
            self.make(k);
        }
        ready
    }

    /// Regions made off the frame into the pool, as many as fit besides
    /// those `frame` keeps and in one frame's upload (the rest wait). Each
    /// frame admits before it
    /// asks which footprints' regions are resident: a footprint waiting on
    /// its regions is not reserved, so `reserve` alone would never admit
    /// the first ones.
    pub(crate) fn admit(&mut self, frame: u64) {
        let Some(wanted) = &self.wanted else {
            return;
        };
        self.roomless.extend(wanted.made());
        // One made on the frame meanwhile ([`Self::reserve_now`]).
        self.roomless.retain(|k, _| !self.resident.contains_key(k));
        // What this frame's upload still takes (`pending` empties at each
        // flush); the rest wait for a later frame.
        let left = (REGION_UPLOAD_BYTES / (4 * self.words))
            .max(1)
            .saturating_sub(self.pending.len());
        let due = self.roomless.len().min(left);
        if due == 0 {
            return;
        }
        let fit = self.room(due, frame);
        let mut done: Vec<_> = self.roomless.drain().collect();
        self.roomless.extend(done.split_off(fit));
        for (k, w) in done {
            self.place(k, w, frame);
        }
    }

    /// Hand over what was asked for since the last time (once a frame, when
    /// all has been: the threads take the latest first).
    pub(crate) fn send_asks(&mut self) {
        if let Some(wanted) = &self.wanted {
            // (As much room again: a flight asks for as many every frame.)
            let room = Vec::with_capacity(self.asks.len());
            wanted.ask(std::mem::replace(&mut self.asks, room));
        }
    }

    /// Upload the regions made and the table, if it changed (before the
    /// dispatches that read them).
    pub(crate) fn flush(&mut self, queue: &wgpu::Queue) {
        let base = 16 * (1 + self.entries as u64);
        let regions_scope = helio_core::CpuScope::new("VoxelChunks: regions upload: regions");
        for (slot, w) in self.pending.drain(..) {
            queue.write_buffer(
                &self.buffer,
                base + 4 * (u64::from(slot) * self.words as u64),
                bytemuck::cast_slice(&w),
            );
        }
        drop(regions_scope);
        helio_core::cpu_scope!("VoxelChunks: regions upload: table");
        // Written one by one, or whole when that is less to do.
        if self.evicted || self.written.len() > self.entries / 64 {
            queue.write_buffer(&self.buffer, 16, bytemuck::cast_slice(&self.table));
        } else {
            for &at in &self.written {
                let entry = bytemuck::bytes_of(&self.table[at as usize]);
                queue.write_buffer(&self.buffer, 16 * (1 + u64::from(at)), entry);
            }
        }
        self.written.clear();
        self.evicted = false;
    }
}

/// Terrain constants padded to a whole uniform (16-byte multiple).
pub(crate) fn terrain_bytes(program: &TerrainProgram) -> Vec<u8> {
    let mut bytes = program.constants.clone();
    bytes.resize(bytes.len().max(16).next_multiple_of(16), 0);
    bytes
}

/// The chunk shaders ([`crate::chunks::shader_sources`]) for both world
/// forms, with and without 64-bit integers, with the Earth terrain program
/// (shader validation without a device).
pub fn validation_sources() -> Vec<(String, String)> {
    let grid = crate::grid::Grid::new(6_371_000.0, 0.1).expect("Earth grid");
    let field = crate::layers::TerrainLayers::earth()
        .field(&grid, 1)
        .expect("Earth terrain");
    let program = crate::terrain::TerrainField::program(&field);
    let bodies = crate::bodies::draw_source(false, true);
    let textured = crate::chunks::scene::scene_source(&bodies, 64);
    let bodies = [
        ("voxel bodies".to_owned(), bodies),
        ("voxel bodies (scene materials)".to_owned(), textured),
    ];
    Form::ALL
        .into_iter()
        .flat_map(|world| [(world, false), (world, true)])
        .flat_map(|(world, wide64)| {
            let form = format!("{world}{}", if wide64 { ", int64" } else { "" });
            crate::chunks::shader_sources(world, &program, wide64, wide64)
                .into_iter()
                .flat_map(|(label, source)| {
                    // The draw again with the scene materials (and their
                    // texture demand) spliced in, as a device with texture
                    // binding arrays compiles it.
                    let textured = label.starts_with("chunk draw").then(|| {
                        (
                            format!("{label} (scene materials)"),
                            crate::chunks::scene::scene_source(&source, 64),
                        )
                    });
                    [Some((label.to_string(), source)), textured]
                        .into_iter()
                        .flatten()
                })
                .map(move |(label, source)| (format!("{label} ({form})"), source))
        })
        .chain(bodies)
        .collect()
}

/// The worlds whose shaders compile alike: spheres or planes, of blocks or
/// smooth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Form {
    pub plane: bool,
    pub smooth: bool,
    /// Some of its blocks are no cubes (`helio_voxel_world::shape`): only
    /// drawing differs, and only such a world's walks pay for it.
    pub shaped: bool,
}

impl Form {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; Self::COUNT] = [
        Self::new(false, false, false),
        Self::new(true, false, false),
        Self::new(false, true, false),
        Self::new(true, true, false),
        Self::new(false, false, true),
        Self::new(true, false, true),
    ];
    const fn new(plane: bool, smooth: bool, shaped: bool) -> Self {
        Self {
            plane,
            smooth,
            shaped,
        }
    }
    pub fn of(grid: &crate::grid::Grid) -> Self {
        Self::new(grid.is_plane(), grid.is_smooth(), grid.is_shaped())
    }
    /// Columns (and layers) of samples a chunk of 64 cells has a side: a
    /// smooth world's cells have a sample on every corner.
    pub const fn samples(self) -> u64 {
        if self.smooth {
            65
        } else {
            64
        }
    }
    /// Brick columns of 8x8 columns that hold them, a side.
    pub const fn bricks(self) -> u32 {
        self.samples().div_ceil(8) as u32
    }
    /// Columns a footprint keeps: its chunks', and in a smooth world one more
    /// each way, for their slopes.
    pub const fn tile_columns(self) -> u64 {
        let side = self.tile_side();
        side * side
    }
    const fn tile_side(self) -> u64 {
        self.samples() + 2 * self.apron()
    }
    const fn apron(self) -> u64 {
        self.smooth as u64
    }
    /// Words of a detail job's scratch (`cell_materials`): a block world's
    /// cell materials, column tops and leaves with cells left, or a smooth
    /// world's samples (chunk_smooth.wgsl).
    pub const fn job_words(self) -> u64 {
        let columns = if self.smooth { 65 * 65 } else { 64 * 64 };
        columns * self.cell_words()
    }
    const fn cell_words(self) -> u64 {
        if self.smooth {
            3 + 17 + 17
        } else {
            16 + 2
        }
    }
    /// The WGSL constants of these sizes (chunk_generate.wgsl).
    pub(crate) fn generation_constants(self) -> String {
        format!(
            "const SAMPLES: i32 = {};\nconst BRICKS: u32 = {}u;\nconst APRON: i32 = {};\nconst TILE_SIDE: i32 = {};\nconst TILE_COLUMNS: u32 = {}u;\nconst CELL_WORDS: u32 = {}u;\n",
            self.samples(),
            self.bricks(),
            self.apron(),
            self.tile_side(),
            self.tile_columns(),
            self.cell_words(),
        )
    }
    /// Its place in [`Self::ALL`].
    pub const fn index(self) -> usize {
        self.plane as usize + 2 * self.smooth as usize + 4 * self.shaped as usize
    }
}

impl std::fmt::Display for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.smooth { "smooth " } else { "" })?;
        f.write_str(if self.shaped { "shaped " } else { "" })?;
        f.write_str(if self.plane { "plane" } else { "sphere" })
    }
}

/// The noise library with its wide region (`// wide:begin` .. `// wide:end`)
/// replaced by `wide64.wgsl`. The markers are matched without their line
/// ends: checkouts may convert them to CRLF.
fn hardware_wide(noise: &str) -> String {
    let (head, rest) = noise
        .split_once("// wide:begin")
        .expect("noise.wgsl wide region");
    let (_, tail) = rest
        .split_once("// wide:end")
        .expect("noise.wgsl wide region end");
    format!("{head}{}{tail}", include_str!("../shaders/wide64.wgsl"))
}

/// The terrain half of every shader: the noise library, world helpers, the
/// material state and the terrain program with defaults for the parts it
/// leaves out, the column functions ([`column_source`]; `generation`: the
/// generation module's) and the world shape. With `wide64` the
/// noise library's wide products use hardware 64-bit integers
/// (`wide64.wgsl`). The program reads the `world` and `terrain` uniforms
/// and the `terrain_tables` and `terrain_regions` storage, declared here
/// (group 0, bindings 1, 16, 40 and 41); the volume layer reads `volumes`
/// (binding 18).
pub(crate) fn terrain_source(
    form: Form,
    program: &TerrainProgram,
    wide64: bool,
    generation: bool,
) -> String {
    let noise = helio_voxel_world::wgsl::NOISE;
    let mut s = if wide64 {
        hardware_wide(noise)
    } else {
        String::from(noise)
    };
    s.push_str(helio_voxel_world::wgsl::WORLD);
    s.push_str(&program.wgsl);
    if !program.wgsl.contains("fn terrain_climate") {
        // No climate (`TerrainField::climate`).
        s.push_str(&format!(
            "fn terrain_climate(p: vec3<i32>, height: i32) -> vec2<i32> {{ return vec2<i32>({}, {}); }}
",
            crate::terrain::DEFAULT_CLIMATE[0],
            crate::terrain::DEFAULT_CLIMATE[1]
        ));
    }
    if !program.wgsl.contains("fn terrain_drainage") {
        // No drainage (`TerrainField::drainage`).
        s.push_str("fn terrain_drainage(p: vec3<i32>, level: u32) -> vec4<i32> { return vec4<i32>(0, 0, 0x7fffffff, 0); }
");
    }
    if !program.wgsl.contains("fn terrain_cave_gate") {
        // Networks wherever their share allows (`TerrainField::cave_gate`).
        s.push_str("fn terrain_cave_gate(surface: u32, height: i32) -> i32 { return 256; }\n");
    }
    if !program.wgsl.contains("terrain_still") {
        // Nothing moves over the ground (`TerrainField::still`).
        s.push_str("var<private> terrain_still: bool = false;\n");
    }
    if !program.wgsl.contains("fn stamps_keep_off") {
        // No ground stamps (`TerrainField::keeps_spawns_off`).
        s.push_str("fn stamps_keep_off(p: vec3<i32>) -> bool { return false; }\n");
    }
    // The volume layer (`docs/volumes.md`), reading the `volumes` uniform.
    s.push_str(helio_voxel_world::wgsl::SMOOTH);
    s.push_str(helio_voxel_world::wgsl::VOLUMES);
    s.push_str(&column_source(program, generation));
    s.push_str(
        "@group(0) @binding(1) var<uniform> world: World;
@group(0) @binding(16) var<uniform> terrain: TerrainConstants;
@group(0) @binding(40) var<storage, read> terrain_tables: array<vec4<u32>>;
@group(0) @binding(41) var<storage, read> terrain_regions: array<vec4<u32>>;
",
    );
    s.push_str(&format!(
        "// The program's regions (`engine::RegionPool`).
fn terrain_region_hash(key: vec2<u32>) -> u32 {{
    let h = (key.x * 0x9e3779b1u) ^ (key.y * 0x85ebca77u);
    return ((h ^ (h >> 15u)) * 0x2c1b3c6du) ^ (h >> 13u);
}}
fn terrain_region(key: vec2<u32>) -> i32 {{
    let head = terrain_regions[0];
    if head.y == 0u {{ return -1; }}
    var h = terrain_region_hash(key) & head.x;
    for (var probe = 0u; probe < {REGION_PROBES}u; probe++) {{
        let e = terrain_regions[1u + h];
        if e.z == 0u {{ return -1; }}
        if e.x == key.x && e.y == key.y {{ return i32(e.z) - 1; }}
        h = (h + 1u) & head.x;
    }}
    return -1;
}}
fn terrain_region_word(slot: u32, i: u32) -> u32 {{
    let head = terrain_regions[0];
    let at = head.w * 4u + slot * head.z + i;
    return terrain_regions[at >> 2u][at & 3u];
}}
"
    ));
    // World shape: 0 sphere, 1 plane; whether its samples are the cells'
    // corners (`grid::Surface`), and whether some of its blocks are no cubes,
    // which only materials past the built-in ones may be.
    s.push_str(&format!(
        "const SHAPES: bool = {};\nconst OWN_MATERIALS: u32 = {}u;\n",
        form.shaped,
        crate::terrain::material::COUNT
    ));
    s.push_str(&format!("const SHAPE: u32 = {};\nconst PLANE_FACE: u32 = 2u;\nfn is_plane() -> bool {{ return SHAPE == 1u; }}\nconst SMOOTH: bool = {};\n", if form.plane { "1u" } else { "0u" }, form.smooth));
    s
}

/// Words of a node of `program`'s two-rate field (`TERRAIN_NODE_WORDS`;
/// 0 when the program does not define it).
pub(crate) fn node_words(program: &TerrainProgram) -> u32 {
    program
        .wgsl
        .split("const TERRAIN_NODE_WORDS: u32 = ")
        .nth(1)
        .and_then(|r| r.split('u').next())
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or(0)
}

/// Columns between a two-rate field's nodes (`landform::NODE_COLUMNS`), and
/// nodes along a tile's side in the tile node buffer: the tile's 5 and a
/// ring past them (columns within 16 of the tile read them too).
pub(crate) const NODE_COLUMNS: i32 = 16;
pub(crate) const TILE_NODES: u32 = 7;

/// Point-mode scratch nodes after a batch's tile nodes in `tile_nodes`: one
/// per lane of `tile_caves_main`'s `HALO_GROUPS` workgroups.
pub(crate) const HALO_GROUPS: u32 = 128;
pub(crate) const NODE_SCRATCH: u32 = HALO_GROUPS * 64;

/// The column functions, each one call site of the program (compilers
/// inline every call, and each copy of a large program is compile time):
/// `field_height(face, i, j, level)` and `generation_column(face, i, j,
/// level, display)` (height, surface word); with `generation`,
/// `generation_tile_column(tile, ..)` for a column of a batch's tile,
/// `generation_halo_column(tile, .., scratch)` for one near it,
/// `generation_tile_nodes` (`tile_nodes_main`) and node grids
/// (`generation_grid_nodes`, `generation_grid_column`).
///
/// The program (its two-rate column, `docs/two-rate-field.md`) reads its
/// macro octaves through `generation_node_word(slot)`: the bilinear blend
/// of the column's four nodes, `floor(sum w_c v_c / 256)` with the high
/// and low bytes summed apart (`landform::lerp4`). Generation reads a
/// batch's tiles' nodes from `tile_nodes`; a column out of its tile's
/// ring evaluates its four into function arrays and leaves the blend in a
/// scratch node. Module-scope arrays would not do: WGSL clears every
/// private variable an entry point can reach at each invocation, and the
/// hot kernels would clear them for nothing.
fn column_source(program: &TerrainProgram, generation: bool) -> String {
    assert!(
        node_words(program) > 0,
        "terrain programs define TERRAIN_NODE_WORDS (the two-rate column, `terrain`)"
    );
    let mut s = String::new();
    s.push_str(&format!(
        "const NODE_COLUMNS: i32 = {NODE_COLUMNS};
const TILE_NODES: u32 = {TILE_NODES}u;

// Bilinear weights (sum 256) of a column `d` columns past its first node.
fn gen_node_weights(d: vec2<i32>) -> vec4<i32> {{
    let u = vec2<i32>(NODE_COLUMNS) - d;
    return vec4<i32>(u.x * u.y, d.x * u.y, u.x * d.y, d.x * d.y);
}}
"
    ));
    // The four nodes evaluated and summed in `hi`/`lo` (then `blend`).
    let point = "    let first = vec2<i32>(i, j) & vec2<i32>(~(NODE_COLUMNS - 1));
    let w = gen_node_weights(vec2<i32>(i, j) - first);
    var hi: array<i32, TERRAIN_NODE_WORDS>;
    var lo: array<i32, TERRAIN_NODE_WORDS>;
    for (var c = 0u; c < 4u; c++) {
        let node = first + vec2<i32>(i32(c & 1u), i32(c >> 1u)) * NODE_COLUMNS;
        terrain_node(domain_point(face, node.x, node.y, level), level + u32(world.grid.w));
        for (var slot = 0u; slot < TERRAIN_NODE_WORDS; slot++) {
            let v = terrain_node_word(slot);
            hi[slot] += (v >> 8u) * w[c];
            lo[slot] += (v & 255) * w[c];
        }
    }
";
    if !generation {
        s.push_str(&format!(
            "// A column's blended node words (`gen_point_nodes`).
var<private> gen_node: array<i32, TERRAIN_NODE_WORDS>;

fn generation_node_word(slot: u32) -> i32 {{
    return gen_node[slot];
}}

fn gen_point_nodes(face: u32, i: i32, j: i32, level: u32) {{
{point}    for (var slot = 0u; slot < TERRAIN_NODE_WORDS; slot++) {{ gen_node[slot] = hi[slot] + (lo[slot] >> 8u); }}
}}

fn generation_column(face: u32, i: i32, j: i32, level: u32, display: bool) -> vec2<i32> {{
    if terrain_has_nodes(level + u32(world.grid.w)) {{ gen_point_nodes(face, i, j, level); }}
    return terrain_column_nodes(domain_point(face, i, j, level), level + u32(world.grid.w), display);
}}

fn field_height(face: u32, i: i32, j: i32, level: u32) -> i32 {{
    return generation_column(face, i, j, level, false).x;
}}
"
        ));
        return s;
    }
    let batch = crate::chunks::TILE_BATCH as u32 * TILE_NODES * TILE_NODES;
    s.push_str(&format!(
        "@group(0) @binding(25) var<storage, read_write> tile_nodes: array<i32>;
// The first scratch node (`NODE_SCRATCH` of them).
const NODE_SCRATCH_AT: u32 = {batch}u;
// The column's first node's first word in `tile_nodes`, the nodes in a
// row of its grid, and its weights.
var<private> gen_node_at: u32 = 0u;
var<private> gen_node_row: u32 = 0u;
var<private> gen_node_w: vec4<i32> = vec4<i32>(0);

fn generation_node_word(slot: u32) -> i32 {{
    let s = TERRAIN_NODE_WORDS;
    let a = gen_node_at + slot;
    let v = vec4<i32>(tile_nodes[a], tile_nodes[a + s], tile_nodes[a + gen_node_row * s], tile_nodes[a + (gen_node_row + 1u) * s]);
    let hi = (v >> vec4<u32>(8u)) * gen_node_w;
    let lo = (v & vec4<i32>(255)) * gen_node_w;
    return hi.x + hi.y + hi.z + hi.w + ((lo.x + lo.y + lo.z + lo.w) >> 8u);
}}

// The column's nodes from tile `tile`'s, when there: a column of the
// tile's level, its first node within the tile's ring.
fn gen_tile_nodes(tile: u32, i: i32, j: i32, level: u32) -> bool {{
    let job = tile_jobs[tile];
    if job.level != level {{ return false; }}
    let first = vec2<i32>(i, j) & vec2<i32>(~(NODE_COLUMNS - 1));
    let n = (first - vec2<i32>(job.cx, job.cy) * 64) / NODE_COLUMNS + 1;
    if any(n < vec2<i32>(0)) || any(n >= vec2<i32>(i32(TILE_NODES) - 1)) {{ return false; }}
    gen_node_at = (tile * TILE_NODES * TILE_NODES + u32(n.y) * TILE_NODES + u32(n.x)) * TERRAIN_NODE_WORDS;
    gen_node_row = TILE_NODES;
    gen_node_w = gen_node_weights(vec2<i32>(i, j) - first);
    return true;
}}

// The column's four nodes evaluated, their blend in scratch node `scratch`.
fn gen_point_nodes(face: u32, i: i32, j: i32, level: u32, scratch: u32) {{
{point}    let at = (NODE_SCRATCH_AT + scratch) * TERRAIN_NODE_WORDS;
    for (var slot = 0u; slot < TERRAIN_NODE_WORDS; slot++) {{ tile_nodes[at + slot] = hi[slot] + (lo[slot] >> 8u); }}
    gen_node_at = at;
    gen_node_w = vec4<i32>(256, 0, 0, 0);
}}

// A column of tile `tile` (within its ring).
fn generation_tile_column(tile: u32, face: u32, i: i32, j: i32, level: u32, display: bool) -> vec2<i32> {{
    if terrain_has_nodes(level + u32(world.grid.w)) {{ _ = gen_tile_nodes(tile, i, j, level); }}
    return terrain_column_nodes(domain_point(face, i, j, level), level + u32(world.grid.w), display);
}}

// A column near tile `tile` (or of another level: features read level-0
// ground): its nodes from the tile's when there, else its own four
// (scratch node `scratch`, one per lane).
fn generation_halo_column(tile: u32, face: u32, i: i32, j: i32, level: u32, display: bool, scratch: u32) -> vec2<i32> {{
    if terrain_has_nodes(level + u32(world.grid.w)) && !gen_tile_nodes(tile, i, j, level) {{ gen_point_nodes(face, i, j, level, scratch); }}
    return terrain_column_nodes(domain_point(face, i, j, level), level + u32(world.grid.w), display);
}}

// Lane `lane`'s node of tile `tile` (cell `(ci, cj)` of `level`): the
// tile's 7x7, from one node spacing before its first column.
fn generation_tile_nodes(tile: u32, face: u32, ci: i32, cj: i32, level: u32, lane: u32) {{
    if lane >= TILE_NODES * TILE_NODES || !terrain_has_nodes(level + u32(world.grid.w)) {{ return; }}
    let n = vec2<i32>(i32(lane % TILE_NODES), i32(lane / TILE_NODES));
    let at = vec2<i32>(ci, cj) * 64 + (n - 1) * NODE_COLUMNS;
    terrain_node(domain_point(face, at.x, at.y, level), level + u32(world.grid.w));
    let base = (tile * TILE_NODES * TILE_NODES + lane) * TERRAIN_NODE_WORDS;
    for (var slot = 0u; slot < TERRAIN_NODE_WORDS; slot++) {{ tile_nodes[base + slot] = terrain_node_word(slot); }}
}}

// Node grids of a level: `side` x `side` nodes from node-aligned column
// `origin`, node (x, y) at node slot `base + y row + x` of `tile_nodes`:
// the material slopes' rings (`tile_slopes_main`: a ring a footprint of
// the batch after the scratch nodes, at most 5x5 in rows of TILE_NODES)
// and the features' candidate block jobs' level-0 node quads after the
// rings (`feature_block_nodes_main`: 2x2 grids, `BLOCK_READS` a job).
const LATTICE_AT: u32 = NODE_SCRATCH_AT + {scratch}u;
const FEATURE_LATTICE_AT: u32 = LATTICE_AT + {rings}u;

// Node `n` of a grid.
fn generation_grid_nodes(base: u32, row: u32, face: u32, origin: vec2<i32>, side: u32, level: u32, n: u32) {{
    if n >= side * side || !terrain_has_nodes(level + u32(world.grid.w)) {{ return; }}
    let c = vec2<u32>(n % side, n / side);
    let at = origin + vec2<i32>(c) * NODE_COLUMNS;
    terrain_node(domain_point(face, at.x, at.y, level), level + u32(world.grid.w));
    let slot = (base + c.y * row + c.x) * TERRAIN_NODE_WORDS;
    for (var w = 0u; w < TERRAIN_NODE_WORDS; w++) {{ tile_nodes[slot + w] = terrain_node_word(w); }}
}}

// A column of a grid (its first node and the one past it inside the grid).
fn generation_grid_column(base: u32, row: u32, origin: vec2<i32>, face: u32, i: i32, j: i32, level: u32, display: bool) -> vec2<i32> {{
    if terrain_has_nodes(level + u32(world.grid.w)) {{
        let first = vec2<i32>(i, j) & vec2<i32>(~(NODE_COLUMNS - 1));
        let n = vec2<u32>((first - origin) / NODE_COLUMNS);
        gen_node_at = (base + n.y * row + n.x) * TERRAIN_NODE_WORDS;
        gen_node_row = row;
        gen_node_w = gen_node_weights(vec2<i32>(i, j) - first);
    }}
    return terrain_column_nodes(domain_point(face, i, j, level), level + u32(world.grid.w), display);
}}
",
        scratch = NODE_SCRATCH,
        rings = batch
    ));
    s
}

/// Samples of one place of [`verify_field`].
const PER_PLACE: u32 = 512;

/// Places [`verify_field`] draws at once, whatever the number of threads. A
/// place reads some 90 worn tiles and a relief keeps 384: more places at once
/// push out each other's tiles, which are then made again and again.
const PLACES_AT_ONCE: u32 = 4;

/// What `sample` gives for each of `0..samples`, in order, drawn in parallel
/// within [`PLACES_AT_ONCE`] places at a time.
fn drawn_by_places<I>(
    samples: u32,
    sample: impl Fn(u32) -> I + Sync + Send,
) -> (Vec<[i32; 4]>, Vec<[i32; 2]>)
where
    I: IntoIterator<Item = ([i32; 4], [i32; 2])>,
{
    use rayon::prelude::*;
    const AT_ONCE: u32 = PLACES_AT_ONCE * PER_PLACE;
    (0..samples.div_ceil(AT_ONCE))
        .flat_map(|n| {
            let of = n * AT_ONCE..samples.min((n + 1) * AT_ONCE);
            of.into_par_iter()
                .flat_map_iter(&sample)
                .collect::<Vec<_>>()
        })
        .unzip()
}

/// Compare a world's terrain program on the GPU with its CPU field at
/// `samples` pseudo-random columns (every level, face edges included) and
/// ground-material inputs, and its volume layer (`docs/volumes.md`) at
/// cells near the surface, in cave networks and on cliffs. Generator
/// authors run this in their tests; it returns the first disagreement.
pub fn verify_field(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    planet: &Planet,
    samples: u32,
) -> Result<(), String> {
    let grid = *planet.grid();
    let field = planet.field();
    // Each sample draws from a sequence of its own.
    let draws = |of: u64| {
        let mut rng = (of + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng >> 11
        }
    };
    let volumes = planet.volumes();
    // Samples share places, [`PER_PLACE`] each, one place after another: worn
    // ground comes in tiles, which a place of its own for each sample would
    // all make, and which are kept for a while only. A quarter of the places
    // lie on a face's edge.
    let whole = grid.cells().max(1) as u64;
    let place = |n: u32| -> (i32, [i32; 2]) {
        let mut next = draws(u64::from(n) << 32);
        let face = if grid.is_plane() {
            i32::from(crate::grid::PLANE_FACE)
        } else {
            (next() % 6) as i32
        };
        let along = (next() % whole) as i32;
        let across = if n.is_multiple_of(4) {
            (next() % 2) as i32 * (whole as i32 - 1)
        } else {
            (next() % whole) as i32
        };
        (face, [across, along])
    };
    let sample = |s: u32| {
        let mut next = draws(u64::from(s));
        let level = (next() % u64::from(grid.levels())) as u32;
        let last = (grid.cells() >> level).max(1) - 1;
        let (face, at) = place(s / PER_PLACE);
        // As far as a level's chunks go around an eye.
        let reach = (64 << level).min((1_500.0 / grid.voxel_size()) as i64) >> level;
        let [i, j] = at.map(|at| {
            let off = (next() % (2 * reach as u64 + 1)) as i32 - reach as i32;
            ((at >> level) + off).clamp(0, last)
        });
        // A layer near the top, and a slope for the cliff shapes (eighths).
        let column = crate::terrain::Column {
            face: face as u8,
            i,
            j,
            level,
        };
        let top = crate::terrain::top_cells(&grid, field.height(column), level);
        let near = (
            [face, i, j, level as i32],
            [(next() % 64) as i32, top + (next() % 81) as i32 - 40],
        );
        // Every third sample, a cell of a cave primitive about the place as
        // well, at a level that resolves it.
        let cave = volumes.filter(|v| v.caves() && s % 3 == 1).and_then(|v| {
            let last = (grid.cells() >> v.region_shift()).max(1) - 1;
            (0..16).find_map(|_| {
                let [ri, rj] = at
                    .map(|at| ((at >> v.region_shift()) + (next() % 3) as i32 - 1).clamp(0, last));
                let network = planet.cave_network(face as u8, ri, rj);
                let p = network.get((next() % network.len().max(1) as u64) as usize)?;
                let deepest = v
                    .deepest_level(p.flags & crate::volumes::CHAMBER != 0)
                    .max(0) as u64;
                let level = (next() % (deepest + 1)) as u32;
                let t = (next() % 17) as i64;
                let on = |n: usize| p.a[n] + (p.b[n] - p.a[n]) * t / 16;
                let reach = i64::from(p.r) * ((next() % 5) as i64 - 2) / 2;
                let spread = i64::from(p.rv) * ((next() % 7) as i64 - 3) / 2;
                let cell = |v: i64| (v >> 2 >> level) as i32;
                Some((
                    [face, cell(on(0) + reach), cell(on(1) - reach), level as i32],
                    [(next() % 64) as i32, cell(on(2) + spread)],
                ))
            })
        });
        std::iter::once(near).chain(cave)
    };
    let (columns, volume) = drawn_by_places(samples, sample);
    verify_cells(device, queue, planet, &columns, &volume)
}

/// [`verify_field`] at the given columns (`[face, i, j, level]`), each at
/// a cell near its top.
pub fn verify_columns(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    planet: &Planet,
    columns: &[[i32; 4]],
) -> Result<(), String> {
    let grid = *planet.grid();
    let field = planet.field();
    let mut rng = 0x5bd1_e995u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let volume: Vec<[i32; 2]> = columns
        .iter()
        .map(|c| {
            let level = c[3] as u32;
            let column = crate::terrain::Column {
                face: c[0] as u8,
                i: c[1],
                j: c[2],
                level,
            };
            let top = crate::terrain::top_cells(&grid, field.height(column), level);
            [(next() % 64) as i32, top + (next() % 81) as i32 - 40]
        })
        .collect();
    verify_cells(device, queue, planet, columns, &volume)
}

/// Columns `columns` (`[face, i, j, level]`) and a cell of each (`volume`:
/// `[slope, k]`) on the GPU and the CPU, with ground-material inputs drawn
/// here.
fn verify_cells(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    planet: &Planet,
    columns: &[[i32; 4]],
    volume: &[[i32; 2]],
) -> Result<(), String> {
    let grid = *planet.grid();
    let field = planet.field();
    let program = field.program();
    let mut rng = 0x9e37_79b9u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let (lo, hi) = field.height_range();
    let span = (i64::from(hi) - i64::from(lo) + 1).max(1) as u64;
    let inputs: Vec<IVec4> = columns.iter().map(|c| IVec4::from_array(*c)).collect();
    let extra: Vec<IVec4> = columns
        .iter()
        .map(|_| {
            IVec4::new(
                (i64::from(lo) + (next() % span) as i64) as i32,
                (next() % 40) as i32,
                (next() % 40) as i32,
                (next() % 200_000) as i32 - 100_000,
            )
        })
        .collect();
    let volume: Vec<IVec4> = volume
        .iter()
        .map(|v| IVec4::new(v[0], v[1], 0, 0))
        .collect();
    let module = helio_core::shader::module(
        device,
        "terrain verification",
        &verify_source(
            Form::of(&grid),
            &program,
            device.features().contains(wgpu::Features::SHADER_INT64),
        ),
    );
    let pipeline = helio_core::shader::create_compute_pipeline(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some("terrain verification"),
            layout: None,
            module: &module,
            entry_point: Some("verify"),
            compilation_options: Default::default(),
            cache: None,
        },
    );
    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let world = init(
        "verify world",
        bytemuck::bytes_of(&WorldGpu::new(planet)),
        wgpu::BufferUsages::UNIFORM,
    );
    let terrain = init(
        "verify terrain",
        &terrain_bytes(&program),
        wgpu::BufferUsages::UNIFORM,
    );
    let volumes_uniform = init(
        "verify volumes",
        bytemuck::bytes_of(&volume_constants(planet)),
        wgpu::BufferUsages::UNIFORM,
    );
    let tables = tables_buffer(device, &program);
    // A few places' columns at once: the regions of all of them would pass
    // a buffer's limit.
    const BATCH: usize = 2048;
    let batches = columns.len().div_ceil(BATCH);
    (0..batches).try_for_each(|batch| {
        let of = batch * BATCH..columns.len().min((batch + 1) * BATCH);
        let (columns, inputs) = (&columns[of.clone()], &inputs[of.clone()]);
        let (extra, volume) = (&extra[of.clone()], &volume[of]);
        let samples = inputs.len() as u32;
        // Every region the columns read, resident at once: theirs and their
        // cave networks' reference ground.
        let keys: Vec<[u32; 2]> = {
            let probe = RegionPool::new(device, &program, 0);
            let mut keys = Vec::new();
            for c in columns {
                let (face, level) = (c[0] as u8, c[3] as u32);
                keys.extend(probe.keys(&grid, face, level, [c[1], c[1]], [c[2], c[2]]));
                let base = |a: i32| [a << level, ((a + 1) << level) - 1];
                if let Some(v) = planet.volumes() {
                    if let Some((i, j)) = v.ground_columns(level, base(c[1]), base(c[2])) {
                        keys.extend(probe.keys(&grid, face, v.reference_level(), i, j));
                    }
                }
            }
            keys.sort_unstable();
            keys.dedup();
            keys
        };
        let mut regions = RegionPool::new(device, &program, keys.len());
        regions.reserve_now(&keys, 0);
        regions.flush(queue);
        let ins = init(
            "verify inputs",
            bytemuck::cast_slice(inputs),
            wgpu::BufferUsages::STORAGE,
        );
        let ext = init(
            "verify extra",
            bytemuck::cast_slice(extra),
            wgpu::BufferUsages::STORAGE,
        );
        let vol = init(
            "verify volume",
            bytemuck::cast_slice(volume),
            wgpu::BufferUsages::STORAGE,
        );
        let bytes = u64::from(samples) * 16;
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verify out"),
            size: bytes.max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("verify readback"),
            size: bytes.max(8),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        fn binding(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain verification"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding(1, &world),
                binding(16, &terrain),
                binding(18, &volumes_uniform),
                binding(20, &ins),
                binding(21, &ext),
                binding(22, &out),
                binding(23, &vol),
                binding(40, &tables),
                binding(41, regions.buffer()),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(samples.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, bytes.max(8));
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..)
            .map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let data = read
            .slice(..)
            .get_mapped_range()
            .map_err(|e| e.to_string())?;
        let gpu: &[[i32; 4]] = bytemuck::cast_slice(&data[..bytes as usize]);
        let differs = |n: usize| {
            let (a, e, v, g) = (&inputs[n], &extra[n], &volume[n], &gpu[n]);
            let level = a.w as u32;
            let face = a.x as u8;
            let p = grid.domain_point(face, a.y, a.z, level);
            let column = crate::terrain::Column {
                face,
                i: a.y,
                j: a.z,
                level,
            };
            let height = field.height(column);
            let q = grid.volume_point(face, a.y, a.z, v.y, level);
            let surface = field.surface(column, height) & 0xff;
            let cell = verify_cell(planet, face, a.y, a.z, level, v.x, v.y, height);
            let climate = field.climate(q, e.x);
            let drains = field.drainage(q, level + grid.level_offset());
            let cpu = [
                height,
                field.ground_material(p, surface, e.x, e.y, e.z, e.w) as i32,
                cell[0] + cell[1] * 2 + cell[2] * 64,
                (q.x ^ q.y ^ q.z)
                    .wrapping_add(surface as i32 * 7919)
                    .wrapping_add(climate.0.wrapping_mul(524_287))
                    .wrapping_add(climate.1.wrapping_mul(8_191))
                    .wrapping_add(drains[0].wrapping_mul(17))
                    .wrapping_add(drains[1].wrapping_mul(19))
                    .wrapping_add(drains[2].wrapping_mul(23))
                    .wrapping_add(drains[3].wrapping_mul(29)),
            ];
            (*g != cpu)
                .then(|| format!("column {a} with inputs {e}, volume {v}: GPU {g:?}, CPU {cpu:?}"))
        };
        use rayon::prelude::*;
        (0..inputs.len())
            .into_par_iter()
            .find_map_first(differs)
            .map_or(Ok(()), Err)
    })
}

/// The terrain verification shader of [`verify_field`]: the terrain half
/// and a kernel comparing columns, volume cells and the climate and
/// drainage at them.
pub(crate) fn verify_source(form: Form, program: &TerrainProgram, wide64: bool) -> String {
    let kernel = "
@group(0) @binding(20) var<storage, read> verify_in: array<vec4<i32>>;
@group(0) @binding(21) var<storage, read> verify_extra: array<vec4<i32>>;
@group(0) @binding(22) var<storage, read_write> verify_out: array<vec4<i32>>;
@group(0) @binding(23) var<storage, read> verify_volume: array<vec4<i32>>;

// Cell `k` of a column as the volume layer makes it (`Planet::column_kind`
// with the given slope): solid, the primitives over it, the cliff's rise.
fn verify_cell(face: u32, i: i32, j: i32, level: u32, slope: i32, k: i32, height: i32, p: vec3<i32>) -> vec3<i32> {
    let top = top_cells(height, level);
    let cliff = volume_cliff(p, slope, level);
    var solid = k < top;
    if cliff.rise > 0 && k >= top - cliff.cells && k < top + cliff.cells {
        solid = volume_cliff_over(cliff, volume_point(face, i, j, k, level), height, k, level) > 0;
    }
    var covering = 0;
    if volumes_caves() && i32(level) <= cave_deepest_level(true) {
        let half = sample_offset(level) >> 1u;
        let base = vec2<i32>((i << level) + half, (j << level) + half);
        let origin = vec2<i32>(i << level, j << level);
        let x = 2 * sample_offset(level);
        let reference = u32(volumes.head.z);
        let r = base >> vec2<u32>(volume_region_shift());
        for (var o = 0; o < 3; o++) {
            let region = r - vec2<i32>(select(0, 1, o == 1), select(0, 1, o == 2));
            var ground: array<vec2<i32>, 6>;
            for (var s = 0u; s < VOLUME_SITES; s++) {
                let site = volume_site(face, region.x, region.y, s);
                if site.used {
                    terrain_still = true;
                    let g = generation_column(face, site.x >> reference, site.y >> reference, reference, reference >= 1u);
                    terrain_still = false;
                    ground[s] = vec2<i32>(g.x, terrain_cave_gate(u32(g.y) & 0xffu, g.x));
                }
            }
            let net = volume_network(face, region.x, region.y, ground, origin);
            for (var n = 0u; n < net.count; n++) {
                let c = net.prims[n];
                if cave_resolved(c, level) && cave_covers(c, x, x, level) {
                    covering += 1;
                    if solid && volume_carves(c, x, x, origin, k, level, height) { solid = false; }
                }
            }
        }
    }
    return vec3<i32>(i32(solid), covering, cliff.rise);
}

@compute @workgroup_size(64) fn verify(@builtin(global_invocation_id) id: vec3<u32>) {
    // (The tables and regions stay bound for programs that read neither.)
    if id.x >= arrayLength(&verify_in) || arrayLength(&terrain_tables) == 0u || arrayLength(&terrain_regions) == 0u { return; }
    let a = verify_in[id.x];
    let e = verify_extra[id.x];
    let v = verify_volume[id.x];
    let level = u32(a.w);
    let p = domain_point(u32(a.x), a.y, a.z, level);
    let column = generation_column(u32(a.x), a.y, a.z, level, false);
    let height = column.x;
    let q = volume_point(u32(a.x), a.y, a.z, v.y, level);
    let cell = verify_cell(u32(a.x), a.y, a.z, level, v.x, v.y, height, p);
    let surface = u32(column.y) & 0xffu;
    let climate = terrain_climate(q, e.x);
    let drains = terrain_drainage(q, level + u32(world.grid.w));
    verify_out[id.x] = vec4<i32>(height, i32(ground_material(p, surface, e.x, e.y, e.z, e.w)),
        cell.x + cell.y * 2 + cell.z * 64, (q.x ^ q.y ^ q.z) + i32(surface) * 7919
            + climate.x * 524287 + climate.y * 8191
            + drains.x * 17 + drains.y * 19 + drains.z * 23 + drains.w * 29);
}
";
    terrain_source(form, program, wide64, false) + kernel
}

/// [`verify_field`]'s cell: solid, the primitives over it, the cliff's rise.
#[expect(clippy::too_many_arguments)]
fn verify_cell(
    planet: &Planet,
    face: u8,
    i: i32,
    j: i32,
    level: u32,
    slope: i32,
    k: i32,
    height: i32,
) -> [i32; 3] {
    let grid = planet.grid();
    let top = crate::terrain::top_cells(grid, height, level);
    let Some(v) = planet.volumes() else {
        return [i32::from(k < top), 0, 0];
    };
    let cliff = v.cliff(grid.domain_point(face, i, j, level), slope, level);
    let mut solid = k < top;
    if cliff.rise > 0 && k >= top - cliff.cells && k < top + cliff.cells {
        let q = grid.volume_point(face, i, j, k, level);
        solid = v.cliff_over(&cliff, q, height, k, level) > 0;
    }
    let mut covering = 0;
    if v.caves() && level as i32 <= v.deepest_level(true) {
        let (x, y) = (grid.sample_q2(i, level), grid.sample_q2(j, level));
        for (ri, rj) in v.owners(grid.sample_base(i, level), grid.sample_base(j, level)) {
            for p in planet.cave_network(face, ri, rj).iter() {
                if v.resolved(p, level) && p.covers(x, y, v.roughness(), v.margin(level)) {
                    covering += 1;
                    if solid && v.carves(p, x, y, k, level, height) {
                        solid = false;
                    }
                }
            }
        }
    }
    [i32::from(solid), covering, cliff.rise]
}

/// A planet's volume constants (`volumes` uniform; zero without volumes).
pub(crate) fn volume_constants(planet: &Planet) -> crate::volumes::VolumeConstants {
    planet.volumes().map(|v| v.constants()).unwrap_or_default()
}

#[cfg(test)]
mod place_tests {
    use super::{drawn_by_places, PER_PLACE, PLACES_AT_ONCE};
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    /// No place is begun before all of the [`PLACES_AT_ONCE`] before its group
    /// are done, on more threads than that, and the order stays the samples'.
    #[test]
    fn a_few_places_are_drawn_at_once_in_order() {
        let at_once = PLACES_AT_ONCE * PER_PLACE;
        let samples = 5 * at_once + 7;
        let done = AtomicU32::new(0);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(32)
            .build()
            .unwrap();
        let (columns, volume) = pool.install(|| {
            drawn_by_places(samples, |s| {
                assert!(done.load(SeqCst) >= s / at_once * at_once, "sample {s}");
                done.fetch_add(1, SeqCst);
                [([s as i32; 4], [s as i32; 2])]
            })
        });
        assert_eq!(columns.len(), samples as usize);
        assert!(columns
            .iter()
            .zip(&volume)
            .enumerate()
            .all(|(n, (c, v))| c[0] == n as i32 && v[0] == n as i32));
    }
}

#[cfg(test)]
mod wide_tests {
    #[test]
    fn hardware_wide_replaces_the_region_with_either_line_end() {
        let noise = helio_voxel_world::wgsl::NOISE;
        for text in [
            noise.replace("\r\n", "\n"),
            noise.replace("\r\n", "\n").replace('\n', "\r\n"),
        ] {
            let s = super::hardware_wide(&text);
            assert!(s.contains("u64(a) * u64(b)") && !s.contains("mid_carry"));
        }
    }

    #[test]
    fn material_table_keeps_a_leafs_transmission_up_to_the_row_bound() {
        let mut appearance = crate::terrain::TerrainAppearance::default();
        appearance.materials[1].transmission = 2.4;
        appearance.materials[2].transmission = 70.0;
        appearance.materials[3].transmission = f32::NAN;
        let rows = super::material_table(&appearance, &[], &super::BlockShapes::default()).rows;
        assert_eq!(
            rows[0].transmission(),
            0.0,
            "an opaque material stays opaque"
        );
        assert_eq!(rows[1].transmission(), 2.4);
        assert_eq!(rows[2].transmission(), helio_mats::TRANSMISSION_MAX);
        assert_eq!(
            rows[3].transmission(),
            0.0,
            "not a number is no transmission"
        );
    }

    #[test]
    fn material_table_encodes_and_clamps_metallic() {
        let mut appearance = crate::terrain::TerrainAppearance::default();
        appearance.materials[1].metallic = 0.75;
        appearance.materials[2].metallic = 2.5;
        appearance.materials[3].metallic = f32::NAN;
        let rows = super::material_table(&appearance, &[], &super::BlockShapes::default()).rows;
        assert_eq!(rows[0].roughness_metallic[1], 0.0);
        assert_eq!(rows[1].roughness_metallic[1], 0.75);
        assert_eq!(rows[2].roughness_metallic[1], 1.0);
        assert_eq!(rows[3].roughness_metallic[1], 0.0);
    }

    /// A face with a mean colour of its own shows it, one without the
    /// material's; the patches vary the top and the faces of its ground.
    #[test]
    fn faces_take_their_textures_mean_and_vary_with_their_own_ground() {
        use super::{MaterialFace, MaterialTextures, NO_MATERIAL_ROW};
        use crate::terrain::material::{GRASS, SNOW};
        let appearance = crate::terrain::TerrainAppearance::default();
        let turf = MaterialFace {
            row: 7,
            colour: Some([0.1, 0.2, 0.05]),
        };
        let soil = MaterialFace {
            row: 8,
            colour: None,
        };
        let table = super::material_table(
            &appearance,
            &[MaterialTextures {
                material: GRASS,
                faces: [turf, soil, turf],
                tile_m: 2.0,
                scatter: true,
            }],
            &super::BlockShapes::default(),
        );
        let grass = &table.faces[GRASS as usize];
        assert_eq!(grass.face.map(|f| f.row), [7, 8, 7]);
        assert_eq!(grass.face[0].colour, [0.1, 0.2, 0.05]);
        assert_eq!(
            grass.face[1].colour[..],
            table.rows[GRASS as usize].base_color[..3]
        );
        assert_eq!((grass.tile_m, grass.scatter), (2.0, 1));
        assert_eq!(
            table.variation[GRASS as usize].tints.map(|t| t[3]),
            [1.0, 0.0, 1.0]
        );
        let snow = &table.faces[SNOW as usize];
        assert_eq!(snow.face.map(|f| f.row), [NO_MATERIAL_ROW; 3]);
        assert_eq!(table.variation[SNOW as usize].tints[0][3], 0.0);
    }
}

#[cfg(test)]
mod region_pool_tests {
    use super::*;
    use helio_voxel_world::grid::Cell;
    use helio_voxel_world::layers::TerrainLayers;

    /// A region on the GPU whose ground the planet no longer keeps is not
    /// ground at hand: asking for its height would make it on the spot.
    #[test]
    fn a_region_the_planet_does_not_keep_is_not_made() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel regions");
            return;
        };
        let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .unwrap();
        let planet = |seed| {
            crate::Planet::new(crate::PlanetRecipe {
                terrain: TerrainLayers::earth().source(seed),
                ..Default::default()
            })
            .unwrap()
        };
        // The same places in two planets: the pool has them for the first.
        let (kept, other) = (planet(7), planet(8));
        let cell = Cell {
            face: 2,
            i: 1000,
            j: 1000,
            k: 0,
        };
        let program = kept.field().program();
        let mut regions = RegionPool::new(&device, &program, 64);
        let keys = regions.keys(kept.grid(), cell.face, 0, [cell.i; 2], [cell.j; 2]);
        assert!(!keys.is_empty(), "layered ground is made in regions");
        assert!(regions.reserve_now(&keys, 0));
        assert!(regions.is_made(&kept, cell));
        assert!(!regions.is_made(&other, cell));
    }
}
