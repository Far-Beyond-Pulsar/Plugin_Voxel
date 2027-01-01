//! Chunk trees in an octree (`docs/chunk-octree.md`):
//! generation of chunk trees from the terrain contract, residency for a
//! moving eye and primary visibility.
//!
//! A node is a chunk: 64^3 cells of one level, stored as a 64-tree; a
//! footprint is the 64x64 columns of one level under a stack of nodes.
//! [`ChunkWorld::update`] asks the [`residency::Planner`] which nodes to
//! draw and generate, and generates and evicts them on the GPU within a
//! budget; [`ChunkWorld::draw`] rasterizes the chunks' boxes to seed each
//! pixel with the nearest box its ray enters, then traces each pixel's ray
//! through the cut in a compute pass (shaders/chunk_draw.wgsl).

mod blown;
mod brick_cache;
mod candidates;
pub mod classify;
mod cut;
mod drawn;
mod found_empty;
mod generation;
mod idle;
mod kernels;
mod memory;
mod region_keys;
mod roots_over;
mod shown;
mod targets;
mod tops;
mod view_bounds;
mod volumes;
#[cfg(test)]
mod world_tests;
use brick_cache::{BrickCache, BRICK_BYTES};
use helio_light_api::sun_pages;
pub use memory::{MemoryStats, MemoryUse};
pub use sun_pages::SunPageStats;
use targets::{
    params_ring, view, SunOcclusion, TraceTextures, ViewBuffers, DEPTH_FORMAT,
    OCCLUSION_PARAMS_STRIDE, OCCLUSION_VIEW, SEED_FORMAT,
};
pub use targets::{CaptureState, CaptureView, Targets};
pub mod ground;
pub mod pass;
pub mod portals;
pub mod rays;
pub(crate) mod shadow;
pub mod residency;
pub mod scene;

use crate::edit_store::{ColumnKey, EditStore};
use crate::edits::FaceBrush;
use crate::engine::{terrain_bytes, terrain_source, Form, WorldGpu};
use crate::grid::Grid;
use crate::planet::{Edits, Planet};
use bytemuck::{Pod, Zeroable};
use classify::{brick_nodes, brush_meets, span_half, EditView, Ranges};
pub use classify::{Footprint, Kind, NodeKey};
use glam::{DMat3, DVec3, Mat4, Vec2, Vec3};
use helio_scene_join::origin_pair;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
pub use volumes::{VolumeId, MAX_VOLUMES};
use wgpu::util::DeviceExt;

/// Cells along a chunk edge (and columns along a tile edge).
pub const CHUNK: i32 = 64;
/// Columns of a chunk's scratch (`CHUNK_COLUMNS` of chunk_generate.wgsl).
const CHUNK_COLUMNS: u64 = 4096;
/// Tiles generated per dispatch (their columns are scratch until their
/// chunks are built).
pub(crate) const TILE_BATCH: usize = 512;

/// Words of a computed footprint's measured layers (`RANGE_WORDS` of
/// chunk_generate.wgsl): four a quarter, by quarter (each a child footprint's).
const RANGE_WORDS: usize = 16;

/// A footprint's measured ranges by quarter (none past a face's edge):
/// what the planner classifies its nodes by (`residency::Event::Measured`).
type Quarters = [Option<Ranges>; 4];
/// Chunks generated per dispatch (column masks are scratch).
const CHUNK_BATCH: usize = 2048;
/// Bytes of terrain regions a volume keeps on the GPU at most
/// (`engine::RegionPool`; none for a program without regions): the relief's
/// tiles (70 KB each) a view reads, a few dozen a level, twice over.
const REGION_BYTES: usize = 64 << 20;
/// Device memory a world may take by default ([`Capacity::of_memory`]).
const DEFAULT_MEMORY: u64 = 2 << 30;
/// Bytes a chunk slot takes: its 64-tree, table entries and share of the
/// leaves (`LEAVES_PER_SLOT`), rounded up.
const SLOT_BYTES: u64 = 7 << 10;
/// Chunk slots a world starts with (fewer if its capacity is less): the slot
/// pool and the leaf pool each double when short (`ChunkWorld::grow_slots`,
/// `ChunkWorld::grow_leaves`), up to the capacity, so a world holds what its
/// views have needed (a settled Earth view some 30k chunks), not the most.
const CHUNKS_START: usize = 8192;
/// Chunk slots the chunk table is sized for at once (fewer if the world
/// holds fewer): growing it hashes every node again and uploads it whole,
/// 7 ms of a frame on the RTX 4090, and the slot pool passes 64k slots in
/// ordinary flight. 32 MB; past this it grows with the slots.
const TABLE_SLOTS_START: usize = 1 << 17;
/// Detail jobs a batch (`cell_materials` slots, `Form::job_words` each): the
/// chunk jobs of `DETAIL_LEVELS`, and all of a smooth world's.
const DETAIL_JOBS: usize = 128;
/// Drawn nodes in view an edit changed, generated in the frame it is made
/// whatever the budget (a small edit's all).
const EDITED_NOW: usize = 48;
/// Footprints of the plan's requests a frame generates past what edits took
/// of its budget: digging that fills every frame would else keep the ground
/// coarse wherever the eye goes meanwhile.
const PLANNED_NOW: usize = 8;
/// `cell_materials` slots edits leave for them ([`DETAIL_JOBS`]).
const PLANNED_DETAILS: usize = DETAIL_JOBS / 4;
/// Levels whose chunks get per-voxel materials, natural and edited: cells
/// of 0.1-0.2 m at 0.1 m voxels, near the eye. Coarser chunks' leaves keep
/// their pairs (an edit's top materials vote in them): a dug wall's detail
/// pages at every level filled a game's pages after some 80 digs 8 m across.
const DETAIL_LEVELS: u32 = 2;
/// Words a chunk job's column bits take (`FEATURE_JOB_WORDS` of
/// chunk_generate.wgsl).
const FEATURE_JOB_WORDS: u64 = 128;
/// Detail pages a world starts with (fewer if its capacity is less):
/// 4 KiB each, one for each leaf page (of `DETAIL_LEVELS`) holding a leaf
/// whose cells its pair would draw wrong. The pool doubles when a build
/// finds it full: what a view needs scales with the level 0-1 surface it
/// shows (at 1600x900: a voxel_craft-like meadow ~1.3k, the Moon's speckled
/// regolith ~18k, inside an Earth wood ~29k, an Earth mountain's snow and
/// rock ~81k, its pages ~80% full of leaves that need them).
const DETAIL_PAGES_START: u64 = 8192;
/// Words a detail page (`DETAIL_WORDS` of chunk_generate.wgsl).
const DETAIL_WORDS: u64 = 1024;
/// Detail pages a leaf page may have (`detail_pages`): a block world's one,
/// a smooth world's two, its leaves' samples.
const LEAF_DETAILS: u64 = 2;

/// `Cull` of chunk_draw.wgsl: two counts, then 65 bins' counts and cursors.
const CULL_BYTES: u64 = 4 * (2 + 2 * 65);

/// A brush's bytes as words, the key it is counted by.
type BrushWords = [u32; std::mem::size_of::<FaceBrush>() / 4];

/// Metres over the highest possible solid cell where rays may end: far
/// above the f32 error of the ceiling test.
const CEILING_MARGIN: f64 = 16.0;
/// Leaves a chunk slot holds on average (8 bytes each), in pages of 64
/// (`chunk_generate.wgsl`), up to `LEAF_PAGES` a chunk.
const LEAVES_PER_SLOT: u64 = 384;
const LEAF_PAGE: u64 = 64;
const LEAF_PAGES: u64 = 64;
/// A brush buffer's content when there are none.
const NO_BRUSH: [FaceBrush; 1] = [FaceBrush {
    flags: 0,
    radius_half: 0,
    k_lo: 0,
    k_hi: 0,
    center: [0; 4],
    ball: [0; 4],
    axes: [[0; 4]; 3],
}];

/// Chunk table entries a slot: the drawn nodes (Solid ones
/// without slots) and their ancestors.
const TABLE_PER_SLOT: usize = 8;
/// Draws whose timings can be pending at once.
pub const TIMING_RING: u64 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TileJob {
    face: u32,
    level: u32,
    cx: i32,
    cy: i32,
    /// Its slot in the footprint pool.
    slot: u32,
    _pad: [u32; 3],
}

/// Footprints a volume's pool starts with (their columns, cave primitives
/// and material slopes, 75 KB each); it doubles when it would reuse a slot
/// used in the last `FOOTPRINT_RECENT` frames (`Volume::grow_footprints`).
const FOOTPRINT_POOL_START: usize = 128;
const FOOTPRINT_RECENT: u64 = 120;
/// How long a footprint pool that grew goes unused before it is its first size
/// again. Long for a pool up to [`FOOTPRINT_KEEP_BYTES`], because shrinking
/// drops every cached column: the next move doubles the pool back a frame at a
/// time, copying it each time, and generates its columns again. A camera that
/// stops to look around must not pay that.
const FOOTPRINT_IDLE_SHRINK: std::time::Duration = std::time::Duration::from_secs(300);
/// The same for a pool over [`FOOTPRINT_KEEP_BYTES`].
const FOOTPRINT_IDLE_SHRINK_LARGE: std::time::Duration = std::time::Duration::from_secs(30);
/// The most a volume's idle footprint pool may hold for the long wait: all of
/// it at the default 2 GiB of voxel memory (192 MiB), not at 4 GiB and above.
const FOOTPRINT_KEEP_BYTES: u64 = 256 << 20;

/// How long a footprint pool of `bytes` goes unused before it shrinks.
fn idle_shrink_after(bytes: u64) -> std::time::Duration {
    if bytes <= FOOTPRINT_KEEP_BYTES {
        FOOTPRINT_IDLE_SHRINK
    } else {
        FOOTPRINT_IDLE_SHRINK_LARGE
    }
}
/// A footprint's cave primitives' bytes.
const CAVE_SLOT_BYTES: u64 = crate::volumes::CAVE_SLOT_WORDS as u64 * 4;
/// Material slope words a footprint (`SLOPE_STRIDE` of chunk_generate.wgsl:
/// a level-3 footprint's 34x34 level-4 blocks).
const SLOPE_STRIDE: u64 = 1156;
/// Level-4 tops a footprint's slopes read, at most (`SLOPE_LATTICE`: 38x38).
const SLOPE_LATTICE: u64 = 1444;

/// What a [`ChunkWorld`] holds at most, each within what the device binds:
/// chunk slots (`SLOT_BYTES` each), detail pages (4 KiB each), each volume's
/// footprints (75 KB each and the features' placements,
/// `CompiledFeatures::stride` squares of 8 bytes; at least two batches') and
/// its cached baked bricks (2 KiB each, before the least recently used are
/// reused). A host gives one number, [`Capacity::of_memory`]. `counters`
/// builds the draw with trace counters (`take_counts`, `pixel_trace`,
/// `lost_where`: diagnostics, and a fragment shader with side effects,
/// slower).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub chunks: usize,
    pub detail_pages: usize,
    pub footprints: usize,
    /// Baked bricks kept on the GPU (2 KiB each; `BrickCache`).
    pub bricks: usize,
    pub counters: bool,
}

impl Default for Capacity {
    fn default() -> Self {
        Self::of_memory(DEFAULT_MEMORY)
    }
}

impl Capacity {
    /// The capacity a world and one volume keep within `bytes` of device
    /// memory: half for chunks, three eighths for the per-voxel materials of
    /// the finest, the rest for footprints and bricks. The pools start small
    /// and grow to these; the chunks a view wants past them make its cells
    /// larger, everywhere alike (`residency::Scale`).
    pub fn of_memory(bytes: u64) -> Self {
        Self {
            chunks: (bytes / 2 / SLOT_BYTES) as usize,
            detail_pages: (bytes * 3 / 8 / (DETAIL_WORDS * 4)) as usize,
            footprints: (bytes * 3 / 32 / (75 << 10)) as usize,
            bricks: (bytes / 32 / BRICK_BYTES) as usize,
            counters: false,
        }
    }

    /// A host's [`crate::settings::VOXELS`] values.
    pub fn from_settings(settings: &helio_settings::Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &crate::settings::VOXELS));
        Self::of_memory(chosen(settings, "memory_mb") << 20)
    }
}

/// How terrain surfaces sample sky occlusion (`chunk_draw.wgsl`): the sky's
/// occlusion rays and how long their samples accumulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightingConfig {
    /// Rays a sky sample casts a frame.
    pub sky_rays: u32,
    /// How far they reach, in cells of the surface they leave.
    pub sky_range_cells: u32,
    /// Most frames the sky's samples accumulate (8 at least).
    pub sky_history_frames: u32,
    /// How far the sun may turn (microradians) before the sun's occlusion pages are
    /// traced again (`sun_pages::TURN` by default, `sun_pages::MAX_TURN` at
    /// most).
    pub sun_turn_urad: u32,
    /// Levels coarser the sun's occlusion pages are read and asked for while
    /// the sun moves (0: none).
    pub sun_moving_coarseness: u32,
}

/// The number a dropdown of numbers holds (`settings::VOXELS`' choices are
/// all numbers: `every_setting_reaches_the_configuration` reads each).
fn chosen(settings: &helio_settings::Resolved, key: &str) -> u64 {
    settings
        .text(key)
        .parse()
        .unwrap_or_else(|_| panic!("a choice of `{key}` is not a number"))
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            sky_rays: 4,
            sky_range_cells: 48,
            sky_history_frames: 64,
            sun_turn_urad: (sun_pages::TURN * 1e6) as u32,
            sun_moving_coarseness: 0,
        }
    }
}

impl LightingConfig {
    /// A host's [`crate::settings::VOXELS`] values.
    pub fn from_settings(settings: &helio_settings::Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &crate::settings::VOXELS));
        let n = |key| settings.number(key) as u32;
        Self {
            sky_rays: chosen(settings, "sky_rays") as u32,
            sky_range_cells: n("sky_range_cells"),
            sky_history_frames: n("sky_history_frames"),
            sun_turn_urad: (settings.number("sun_turn_mrad") * 1e3) as u32,
            sun_moving_coarseness: n("sun_moving_coarseness"),
        }
    }

    /// `DrawParams::lighting`, the sun's pages `coarser` levels down.
    fn gpu(self, coarser: u32) -> [u32; 4] {
        [
            self.sky_rays.max(1),
            self.sky_range_cells.max(1),
            coarser,
            self.sky_history_frames.max(8),
        ]
    }
}

/// The sun's turn (rad) from where it was last seen that counts as a move:
/// with [`SUN_REST_FRAMES`], a sun under about 0.05 mrad a second rests (its
/// epochs are too far apart to cost anything).
const SUN_MOVE: f64 = 1e-4;
/// Frames after the sun's last move before it rests: longer than the gaps of
/// a sun set in steps (a script or a tool, several times a second).
const SUN_REST_FRAMES: u64 = 120;
/// Frames past that before a view counts as settled: the finer pages a
/// resting sun's rays ask for have to come back and be planned.
const SUN_REST_ASK_FRAMES: u64 = 30;

/// Whether the sun moves, as the pages see it (in the primary volume's
/// frame: a planet's spin is to them a turning sun).
#[derive(Clone, Copy, Debug, Default)]
struct SunRest {
    seen: Option<DVec3>,
    moved: Option<u64>,
}

impl SunRest {
    fn see(&mut self, sun: DVec3, frame: u64) {
        match self.seen {
            None => self.seen = Some(sun),
            Some(seen) if (sun - seen).length() > SUN_MOVE => {
                *self = Self {
                    seen: Some(sun),
                    moved: Some(frame),
                };
            }
            Some(_) => {}
        }
    }

    /// Whether it moved in the `frames` before `frame`.
    fn moved_within(&self, frames: u64, frame: u64) -> bool {
        self.moved.is_some_and(|m| frame < m + frames)
    }
}

#[cfg(test)]
#[test]
fn a_sun_in_steps_moves_until_it_has_stood() {
    let sun = |a: f64| DVec3::new(a.sin(), a.cos(), 0.0);
    let mut rest = SunRest::default();
    rest.see(sun(0.5), 0);
    assert!(!rest.moved_within(SUN_REST_FRAMES, 1));
    // Noise is no move; slow moves add up to one.
    rest.see(sun(0.5 + 0.6 * SUN_MOVE), 1);
    assert!(!rest.moved_within(SUN_REST_FRAMES, 2));
    rest.see(sun(0.5 + 1.2 * SUN_MOVE), 2);
    assert!(rest.moved_within(SUN_REST_FRAMES, 2));
    assert!(rest.moved_within(SUN_REST_FRAMES, 1 + SUN_REST_FRAMES));
    assert!(!rest.moved_within(SUN_REST_FRAMES, 2 + SUN_REST_FRAMES));
}

/// GPU slots of data kept across frames by key: footprints' columns (and
/// cave primitives), so a footprint's columns are computed once while it stays
/// in use, whichever of its nodes are generated when (they were 60-75 % of
/// a chunk's generation), and feature candidate blocks
/// (`candidates::CandidateBlocks`). Both depend only on the terrain, never
/// on edits. Least recently used slots are reused (a clock), never one
/// this frame's batch uses.
struct SlotPool<K> {
    slots: FxHashMap<K, u32>,
    keys: Vec<Option<K>>,
    /// The frame each slot was last used in, and whether it was used since
    /// the clock's hand last passed.
    used: Vec<u64>,
    referenced: Vec<bool>,
    hand: usize,
    /// Frame when a slot was last requested via [`Self::take`].
    last_used: u64,
    /// Whether a slot used in the last `FOOTPRINT_RECENT` frames was reused
    /// (or none was free) since the pool last grew.
    pressed: bool,
}

impl<K: Copy + Eq + std::hash::Hash> SlotPool<K> {
    fn new(size: usize) -> Self {
        Self {
            slots: FxHashMap::default(),
            keys: vec![None; size],
            used: vec![u64::MAX; size],
            referenced: vec![false; size],
            hand: 0,
            last_used: 0,
            pressed: false,
        }
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    /// Frees `key`'s slot, which it is given back, unless `frame` uses it.
    fn forget(&mut self, key: &K, frame: u64) -> Option<u32> {
        let slot = *self.slots.get(key)?;
        if self.used[slot as usize] == frame {
            return None;
        }
        self.slots.remove(key);
        self.keys[slot as usize] = None;
        self.referenced[slot as usize] = false;
        Some(slot)
    }

    /// `size` slots (no fewer than before), the new ones free.
    fn grow(&mut self, size: usize) {
        self.keys.resize(size, None);
        self.used.resize(size, u64::MAX);
        self.referenced.resize(size, false);
        self.pressed = false;
    }

    /// `key`'s slot at `frame`, and whether its data is there already;
    /// none when every slot serves this frame.
    fn take(&mut self, key: K, frame: u64) -> Option<(u32, bool)> {
        self.last_used = frame;
        if let Some(&slot) = self.slots.get(&key) {
            self.used[slot as usize] = frame;
            self.referenced[slot as usize] = true;
            return Some((slot, true));
        }
        let n = self.keys.len();
        for _ in 0..2 * n {
            let h = self.hand;
            self.hand = (self.hand + 1) % n;
            if self.used[h] == frame {
                continue;
            }
            if std::mem::take(&mut self.referenced[h]) {
                continue;
            }
            if let Some(old) = self.keys[h].take() {
                self.slots.remove(&old);
                self.pressed |= self.used[h].saturating_add(FOOTPRINT_RECENT) > frame;
            }
            self.keys[h] = Some(key);
            self.slots.insert(key, h as u32);
            self.used[h] = frame;
            self.referenced[h] = true;
            return Some((h as u32, false));
        }
        self.pressed = true;
        None
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ChunkJob {
    tile: u32,
    cz: i32,
    slot: u32,
    brushes: u32,
    brush_count: u32,
    /// Refs of the large log (first), then the recent log's.
    large: u32,
    /// Its baked bricks' table in `baked_refs`, or NONE.
    baked: u32,
    /// Its `cell_materials` slot at `DETAIL_LEVELS` (its leaves get
    /// per-voxel materials where their pairs would draw cells wrong), or
    /// NONE.
    detail: u32,
}

/// `ChunkStatic` of chunk_draw.wgsl: a chunk's raster box, written when it
/// is generated (its layers when they are read back).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ChunkStatic {
    m: [[f32; 4]; 3],
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    /// Lowest and one past the highest occupied layer, slot (bits), flags
    /// (bits; 1: mirror x; 8..16: level).
    bounds: [f32; 4],
}

/// A chunk record's size in vec4s (`chunk_records.wgsl`):
/// its slot, its `ChunkStatic` (6), its key; and in bytes.
const RECORD_VEC4S: usize = 2 + std::mem::size_of::<ChunkStatic>() / 16;
const RECORD_BYTES: usize = RECORD_VEC4S * 16;

/// `RAY_VOLUME_MOVABLE` of chunk_draw.wgsl: a volume's ray parameters'
/// `volume.w` when it has moved since it was added.
const RAY_VOLUME_MOVABLE: u32 = 16;
/// `RAY_VOLUME_SPACE_SHIFT` of chunk_draw.wgsl: where in `volume.w` a
/// volume's ray parameters hold its coordinate space slot (8 bits).
const RAY_VOLUME_SPACE_SHIFT: u32 = 8;
/// `RAY_VOLUME_FIRST` of chunk_draw.wgsl: the cut's first volume, whose
/// rays' dispatch asks for the pages the pixels' rays read (once a ray; the
/// pages' answer itself is taken once a ray by the row's far bit).
const RAY_VOLUME_FIRST: u32 = 32;
/// `RAY_VOLUME_PAGES_SHIFT` of chunk_draw.wgsl: where in every volume's
/// `volume.w` the coordinate space of every volume the pages hold is (as a
/// ray encodes it), or `RAY_PAGES_MIXED`.
const RAY_VOLUME_PAGES_SHIFT: u32 = 16;
const RAY_PAGES_MIXED: u32 = 0x1ff;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DrawParams {
    view_proj: [[f32; 4]; 4],
    inverse_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    eye_hi: [f32; 4],
    eye_lo: [f32; 4],
    /// Direction to the sun, near plane.
    sun: [f32; 4],
    /// x: the renderer's debug mode in the low byte (1 UV grid, 32 trace
    /// cost, 34 levels, 35 levels over the left half), the plain colour
    /// flag (bit 8); y: a counting build; z, w: the debug pixel
    /// (`set_debug_pixel`).
    debug: [u32; 4],
    /// Chunk table slots - 1, base cells per face edge, boxes holding the
    /// eye, frame.
    table: [u32; 4],
    /// The eye in noise-domain units: integer part (its w: the fades'
    /// clock, `drawn::fade_ticks`), fraction.
    eye_domain: [i32; 4],
    eye_domain_frac: [f32; 4],
    /// Up at the eye (xyz) and the eye's distance from the planet's
    /// centre (w); a plane's up is +y.
    up: [f32; 4],
    /// x: the eye's squared radius less the ceiling's (a plane: its height
    /// over the ceiling), from f64; z: a plane's eye height over its band's
    /// bottom (its world's lowest solid).
    ceiling: [f32; 4],
    /// How high the drawn cells stand about the eye, ring by ring
    /// ([`tops`]).
    tops: [[f32; 4]; tops::TOPS / 4],
    /// The planet's radius and voxel (m); by how many of its cells a ray's
    /// way across a base chunk bends ([`bend`]); a base cell's angle.
    planet: [f32; 4],
    /// x: the octree's coarsest level; y: nodes fading; z: the chunk over
    /// an eye under the ground; w: how many pixels the cut lets a cell cover
    /// (f32 bits).
    cut: [u32; 4],
    /// x: the sky rays' reach (m) with GI probes, else 0; y: the sun's
    /// angular radius (radians); z: the cosine of the atmosphere's
    /// (`set_atmosphere_frame`: copied from its frame on the GPU).
    sky: [f32; 4],
    /// An orthographic view's ray direction (xyz; zero: the camera's
    /// perspective) and its near plane's offset along it (w).
    ortho: [f32; 4],
    /// xy: this frame's projection jitter less the last frame's; zw: this
    /// frame's (NDC): the denoiser's history is of pixels, not of their
    /// jittered points, and its output of those points again.
    history: [f32; 4],
    /// The pixels' rays as points a view depth unit beyond the eye's
    /// (`ray_plane`): pixel (0, 0)'s and the eye's view depth, a pixel's
    /// step along x, along y; [1][3] 1 when the camera holds still.
    rays: [[f32; 4]; 3],
    /// The volume's axes in the world (its rotation's columns; w unused):
    /// rays, the sun and lights come into its frame by them, normals go
    /// out. Identity for the camera's own parameters.
    rotation: [[f32; 4]; 3],
    /// x: the volume's index (its chunk keys' high bits); y: its pass in
    /// this view (0: the first traced, which also writes the pixels no
    /// volume hits); z: the volumes traced; w: flags (1: a volume moved
    /// since the last frame: the denoiser reprojects by `motions`; 2: this
    /// volume moved: its hits write their own motion).
    volume: [u32; 4],
    /// The pass's pixels (x0, y0, x1, y1; x0, y0 multiples of
    /// `RECT_ALIGN`): its volume's bounds on the screen, the whole view for
    /// the first pass, which also writes the pixels no volume hits.
    rect: [u32; 4],
    /// [`LightingConfig`]: sky rays a sample, their reach (cells), reserved,
    /// the sky's most history frames.
    lighting: [u32; 4],
    /// This volume's slice of `drawn_slots`: start offset (x) and chunk
    /// count (y).
    cull: [u32; 4],
    /// Optional camera clip plane in this volume's eye-relative frame.
    clip_plane: [f32; 4],
    /// The eye on each face's grid.
    faces: [FaceEye; 6],
}

/// A pass rectangle's origin's alignment (pixels): whole workgroups of
/// every kernel's scale (a 32x32 tile of `feedback`, 4x4 blocks of
/// `sky_sample` in 8x8 groups).
const RECT_ALIGN: u32 = 32;

/// Workgroups over `rect` (`DrawParams::rect`) of a kernel taking `per`
/// pixels a workgroup along each side.
fn rect_groups(rect: [u32; 4], per: u32) -> (u32, u32) {
    (
        (rect[2] - rect[0]).div_ceil(per),
        (rect[3] - rect[1]).div_ceil(per),
    )
}

/// The pixels of view `v` volume `vol`'s bounds may cover: the corners of
/// the box around its bounding ball projected, a pixel more each way, the
/// origin rounded down to `RECT_ALIGN`; the whole view when the box reaches
/// behind the eye's near plane or the volume has no bounds.
fn screen_rect(v: &ViewInput, vol: &volumes::Volume) -> [u32; 4] {
    let whole = [0, 0, v.size[0], v.size[1]];
    let Some(radius) = vol.bounds else {
        return whole;
    };
    let centre = vol.transform.position - v.eye;
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for n in 0..8 {
        let corner = centre
            + DVec3::new(
                if n & 1 == 0 { -radius } else { radius },
                if n & 2 == 0 { -radius } else { radius },
                if n & 4 == 0 { -radius } else { radius },
            );
        let clip = v.view_proj * corner.as_vec3().extend(1.0);
        if clip.w <= v.near.max(1e-6) {
            return whole;
        }
        let ndc = clip.truncate().truncate() / clip.w;
        lo = lo.min(ndc);
        hi = hi.max(ndc);
    }
    let size = Vec2::new(v.size[0] as f32, v.size[1] as f32);
    // NDC y up, pixels y down.
    let x = ((Vec2::new(lo.x, hi.x) * 0.5 + 0.5) * size.x).to_array();
    let y = ((Vec2::new(-hi.y, -lo.y) * 0.5 + 0.5) * size.y).to_array();
    let clamp = |p: f32, most: u32| (p.max(0.0) as u32).min(most);
    let x0 = clamp(x[0] - 1.0, v.size[0]) / RECT_ALIGN * RECT_ALIGN;
    let y0 = clamp(y[0] - 1.0, v.size[1]) / RECT_ALIGN * RECT_ALIGN;
    let x1 = clamp(x[1] + 2.0, v.size[0]).max(x0);
    let y1 = clamp(y[1] + 2.0, v.size[1]).max(y0);
    [x0, y0, x1, y1]
}

/// A view of the volumes in the world frame (`ChunkWorld::draw_params`):
/// its frame number, eye, camera-relative view-projection and the last
/// frame's (rebased to this frame's eye), projection jitter (this frame's,
/// the last's), size (pixels), near plane, the sun's direction, the drawn
/// chunks, and an orthographic view's axis and near offset.
struct ViewInput {
    frame: u64,
    eye: DVec3,
    view_proj: Mat4,
    prev_view_proj: Mat4,
    jitter: [Vec2; 2],
    size: [u32; 2],
    near: f32,
    sun: Vec3,
    drawn: u32,
    ortho: Option<(Vec3, f32)>,
    mirrored: bool,
    /// Eye-relative world clip plane `[nx, ny, nz, d_eye]`; zero `xyz` disables clipping.
    clip_plane: [f32; 4],
    space: Option<u32>,
    /// The pixels the view draws (`[x0, y0, x1, y1]`), when not all of them:
    /// a portal chain's opening on screen.
    limit: Option<[u32; 4]>,
    /// The sky rays a camera's pixels cast, in `DrawParams::sky`'s x: how
    /// far (metres; 0: the lighting's own reach), or [`NO_SKY_RAYS`].
    sky_reach: f32,
}

/// `DrawParams::sky`'s x for a view that casts no sky rays: an orthographic
/// one, or one whose frame's indirect diffuse resolves occlusion at the
/// pixel ([`ChunkWorld::own_sky_reach`]).
const NO_SKY_RAYS: f32 = -1.0;

impl ViewInput {
    /// Whether the view's pixels cast sky rays of their own, denoised.
    fn own_sky(&self) -> bool {
        self.sky_reach >= 0.0
    }
}

/// Convert a frame-space clip plane `(n_world, d_frame)` (`dot(n, p) + d >= 0`
/// kept) to an eye-relative world unit-normal clip plane, or `[0.0; 4]`.
fn eye_relative_clip_plane(clip_frame: [f32; 4], eye_frame: Vec3) -> [f32; 4] {
    let n = Vec3::from_slice(&clip_frame[..3]);
    let len = n.length();
    if !len.is_finite() || len <= 1e-12 {
        return [0.0; 4];
    }
    let unit = n / len;
    let d = clip_frame[3] / len;
    [unit.x, unit.y, unit.z, unit.dot(eye_frame) + d]
}

/// Transform a frame-space clip plane into a volume's local eye-relative frame.
#[cfg_attr(not(test), expect(dead_code))]
fn local_clip_plane(clip_frame: [f32; 4], eye_frame: Vec3, rotation: glam::DQuat) -> [f32; 4] {
    let eye_rel = eye_relative_clip_plane(clip_frame, eye_frame);
    let n = Vec3::from_slice(&eye_rel[..3]);
    if n == Vec3::ZERO {
        return [0.0; 4];
    }
    let local_n = (rotation.inverse() * n.as_dvec3()).as_vec3();
    [local_n.x, local_n.y, local_n.z, eye_rel[3]]
}

/// Where a volume's points were at the last frame, as a matrix of their
/// position relative to the eye in its frame (the eye `local_eye` there,
/// `eye` in the world): their world position when it was placed by `prev`,
/// relative to the eye now. Its f64 parts meet before f32: a still volume's
/// translation is zero.
fn moved_from(prev: &crate::volume::VolumeTransform, local_eye: DVec3, eye: DVec3) -> Mat4 {
    let shift = (prev.position - eye + prev.rotation * local_eye).as_vec3();
    Mat4::from_translation(shift) * Mat4::from_mat3(prev.matrix().as_mat3())
}

/// [`moved_from`] of points given relative to the eye in the world (the
/// volume placed by `now`).
fn world_moved_from(
    now: &crate::volume::VolumeTransform,
    prev: &crate::volume::VolumeTransform,
    eye: DVec3,
) -> Mat4 {
    moved_from(prev, now.to_local(eye), eye) * Mat4::from_mat3(now.matrix().transpose().as_mat3())
}

/// `rect` within `limit`, never inverted.
fn limited(rect: [u32; 4], limit: Option<[u32; 4]>) -> [u32; 4] {
    let Some(limit) = limit else {
        return rect;
    };
    let x0 = rect[0].max(limit[0]);
    let y0 = rect[1].max(limit[1]);
    [
        x0,
        y0,
        rect[2].min(limit[2]).max(x0),
        rect[3].min(limit[3]).max(y0),
    ]
}

/// The chain a [`ChunkWorld::publish_portal`] publishes: the portals' rows
/// and aperture mask (`helio_portal_api`), and which row.
pub(super) struct PortalPublish<'a> {
    pub chains: &'a wgpu::Buffer,
    pub stages: &'a wgpu::Buffer,
    pub mask: &'a wgpu::TextureView,
    pub chain: u32,
}

/// The sun's angular radius as seen from Earth (radians).
pub const EARTH_SUN_ANGULAR_RADIUS: f32 = 0.004675;

/// Where helio-pass-sky's atmosphere frame keeps the cosine of the sun
/// disk's angular radius (`SkyFrame::sun.w`).
const ATMOSPHERE_SUN_DISK: u64 = 28;

/// `DrawParams::rays` for `view_proj` (eye-relative) at `size` pixels: the
/// pixels' rays as `pixel_ray` makes them, scaled to a view depth unit. In
/// f64: a step is the difference of two pixels' rays, and what it rounds off
/// grows with every pixel across the picture.
fn ray_plane(view_proj: Mat4, size: [u32; 2]) -> [[f32; 4]; 3] {
    let view_proj = view_proj.as_dmat4();
    let inverse = view_proj.inverse();
    let ray = |x: f64, y: f64| {
        let ndc = glam::DVec4::new(
            (x + 0.5) / f64::from(size[0]) * 2.0 - 1.0,
            1.0 - (y + 0.5) / f64::from(size[1]) * 2.0,
            0.5,
            1.0,
        );
        let far = inverse * ndc;
        let r = (far.truncate() / far.w).normalize();
        r / (view_proj * r.extend(0.0)).w
    };
    let (origin, x, y) = (ray(0.0, 0.0), ray(1.0, 0.0), ray(0.0, 1.0));
    [
        origin
            .extend((view_proj * glam::DVec4::W).w)
            .as_vec4()
            .to_array(),
        (x - origin).extend(0.0).as_vec4().to_array(),
        (y - origin).extend(0.0).as_vec4().to_array(),
    ]
}

/// Frames the sun's occlusion pages may take to converge after the
/// residency settles before `ChunkWorld::settled` stops waiting for them.
const PAGES_SETTLE_FRAMES: u64 = 180;

/// One pixel's sun ray in so many asks for a page a frame (`ask_ray_pages`
/// in chunk_draw.wgsl), a power of two.
const ASK_SHARE: u64 = 4;
/// The stretches a narrow ray reads the sun's pages in (`banded_occlusion`
/// in chunk_draw.wgsl): it asks for one of them a turn. A power of two.
const SUN_BANDS: u64 = 4;
/// Frames in which the pixels' sun rays ask for the pages they read: as many
/// as one ray takes to have each of its turns, if it keeps its row of the
/// stream. (Rows are dealt anew a frame, so a ray may miss a turn; a page
/// that many read is asked for all the same, and a ray without its page
/// walks.)
const ASK_ROUND: u64 = ASK_SHARE * SUN_BANDS;

/// `FaceEye` of chunk_grid.wgsl: an eye on one face's grid.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct FaceEye {
    /// For each index, in the plane of its axis and the face's normal: the
    /// cosine and the sine of the eye's angle from the normal, its distance
    /// from the centre line (from behind the face, its negative at the
    /// angle through that line), and where in its cell it is.
    index: [[f32; 4]; 2],
    /// Its cell; where in its layer (f32 bits).
    cell: [i32; 4],
}

impl FaceEye {
    /// The eye at `eye` (the volume's frame) on `face` of `grid`. The whole
    /// parts are exact and the fractions from f64: the shader places cells
    /// by their difference, to the precision of their distance.
    fn new(grid: &Grid, face: u8, eye: DVec3) -> Self {
        let [n, a, b] = crate::grid::face_axes(face);
        let layer = grid.height(eye) / grid.voxel_size();
        // An eye very high: the rest in the fraction.
        let k = layer.floor().clamp(-1e9, 1e9);
        let mut out = Self {
            cell: [0, 0, k as i32, ((layer - k) as f32).to_bits() as i32],
            ..Self::default()
        };
        for (axis, along) in [a, b].into_iter().enumerate() {
            let (across, normal) = (eye.dot(along), eye.dot(n));
            let (at, [c, s, r]) = if grid.is_plane() {
                (
                    across / grid.voxel_size() + f64::from(grid.origin_index()),
                    [1.0, 0.0, 0.0],
                )
            } else {
                // Behind the face, from the direction through the centre
                // line: its cells are then within three eighths of a turn
                // of the eye's, never half a turn off on either side, where
                // the shader's angle from it would jump by a whole one.
                let side = if normal < 0.0 { -1.0 } else { 1.0 };
                let angle = (side * across).atan2(side * normal);
                (
                    grid.index_of_angle(angle),
                    [angle.cos(), angle.sin(), side * across.hypot(normal)],
                )
            };
            out.cell[axis] = at.floor() as i32;
            out.index[axis] = [c, s, r, at - at.floor()].map(|v| v as f32);
        }
        out
    }
}

/// By how many cells a straight way across a chunk of `level` bends from a
/// line in the grid's cells: a chunk's chord over the sphere. Half a cell at
/// an Earth's coarsest level, whose tiles span 600 km. None on a plane.
fn bend(grid: &Grid, level: u32) -> f64 {
    if grid.is_plane() {
        return 0.0;
    }
    let chunk = f64::from(CHUNK);
    chunk * chunk / 8.0 * grid.level_size(level) / grid.radius()
}

/// The raster box of chunk `cz` over `tile` (`ChunkStatic`), in `slot`, with
/// occupied layers `z`: the grid mapping's central differences across the
/// chunk, about its middle column at height `about` (cells in the chunk: its
/// columns' mean top, its ground), as one affine map. Columns meet at the
/// planet's centre and lean from it: about the ground it holds the cells it
/// is drawn for, and where they bend from it by more than `SEED_REACH`
/// allows for it says how far they reach past it (m.x_axis.w).
fn chunk_static(
    grid: &Grid,
    tile: Footprint,
    cz: i32,
    slot: u32,
    z: (f32, f32),
    about: f32,
) -> ChunkStatic {
    let s = f64::from(1u32 << tile.level);
    let n = f64::from(CHUNK);
    // A point of the chunk's cells.
    let point = |p: DVec3| {
        grid.position(
            tile.face,
            [
                (f64::from(tile.cx) * n + p.x) * s,
                (f64::from(tile.cy) * n + p.y) * s,
                (f64::from(cz) * n + p.z) * s,
            ],
        )
    };
    let centre = DVec3::new(n / 2.0, n / 2.0, f64::from(about));
    let across =
        |axis: DVec3| (point(centre + axis * n / 2.0) - point(centre - axis * n / 2.0)) / n;
    let m = DMat3::from_cols(across(DVec3::X), across(DVec3::Y), across(DVec3::Z));
    let origin = point(centre) - m * centre;
    let reach = if bend(grid, tile.level) < 0.05 {
        0.0
    } else {
        // The grid's points over its occupied layers in the box's cells,
        // beyond them, and half a cell.
        let inverse = m.inverse();
        let mut past = 0.0f64;
        for a in 0..=8 {
            for b in 0..=8 {
                for k in [z.0, z.1] {
                    let cell = DVec3::new(f64::from(a * 8), f64::from(b * 8), f64::from(k));
                    let at = inverse * (point(cell) - origin);
                    let lo = DVec3::new(0.0, 0.0, f64::from(z.0));
                    let hi = DVec3::new(n, n, f64::from(z.1));
                    past = past
                        .max((lo - at).max_element())
                        .max((at - hi).max_element());
                }
            }
        }
        (past + 0.5) as f32
    };
    let columns = m.as_mat3();
    let (origin_hi, origin_lo) = origin_pair(origin);
    let flags = u32::from(m.determinant() < 0.0) | (tile.level << 8);
    ChunkStatic {
        m: [
            columns.x_axis.extend(reach).to_array(),
            columns.y_axis.extend(0.0).to_array(),
            columns.z_axis.extend(0.0).to_array(),
        ],
        origin_hi,
        origin_lo,
        bounds: [z.0, z.1, f32::from_bits(slot), f32::from_bits(flags)],
    }
}

/// An eye and, on each face over whose half-space it is, its continuous
/// index coordinates and the grid's axes there (metres per index step):
/// planning measures tiles near it in that linear frame (the inverse
/// mapping costs two arctangents a call; LOD needs no more than the frame's
/// accuracy), farther ones from their centres.
pub struct Eye {
    pub position: DVec3,
    faces: [Option<([f64; 3], [DVec3; 3])>; 6],
    /// Metres across the face the linear frame holds (a sphere curves
    /// d^2 / 2R from it: 1 % at R / 64; seen from orbit a face spans
    /// thousands of kilometres).
    reach: f64,
}

impl Eye {
    pub fn new(grid: &Grid, position: DVec3) -> Self {
        let mut faces = [None; 6];
        let cells = f64::from(grid.cells());
        for &face in grid.faces() {
            if let Some(c) = grid.face_coords(face, position) {
                let at = [c[0].clamp(0.0, cells), c[1].clamp(0.0, cells), c[2]];
                let p0 = grid.position(face, at);
                let axis = |a: usize| {
                    let mut q = at;
                    q[a] += 1.0;
                    grid.position(face, q) - p0
                };
                faces[face as usize] = Some((c, [axis(0), axis(1), axis(2)]));
            }
        }
        Self {
            position,
            faces,
            reach: if grid.is_plane() {
                f64::INFINITY
            } else {
                grid.radius() / 64.0
            },
        }
    }

    /// From the eye to the nearest point of the tile's columns between
    /// layers `range` (level cells), in the eye's linear frame of the
    /// tile's face; `None` when the eye is not over that face or the tile
    /// lies beyond the frame's reach.
    fn offset(&self, tile: Footprint, range: (i32, i32)) -> Option<DVec3> {
        let (e, axes) = self.faces[tile.face as usize]?;
        let s = f64::from(1u32 << tile.level);
        let (i0, j0) = (
            f64::from(tile.cx * CHUNK) * s,
            f64::from(tile.cy * CHUNK) * s,
        );
        let w = f64::from(CHUNK) * s;
        let d = [
            e[0].clamp(i0, i0 + w) - e[0],
            e[1].clamp(j0, j0 + w) - e[1],
            e[2].clamp(f64::from(range.0) * s, f64::from(range.1) * s) - e[2],
        ];
        let across = axes[0] * d[0] + axes[1] * d[1];
        (across.length() <= self.reach).then(|| across + axes[2] * d[2])
    }

    /// From the eye towards the tile's columns between layers `range`:
    /// [`Self::offset`] near it, else to their centre.
    fn toward(&self, grid: &Grid, tile: Footprint, range: (i32, i32)) -> DVec3 {
        self.offset(tile, range).unwrap_or_else(|| {
            let s = f64::from(1u32 << tile.level);
            let middle = (f64::from(tile.cx * CHUNK) + f64::from(CHUNK) / 2.0) * s;
            let across = (f64::from(tile.cy * CHUNK) + f64::from(CHUNK) / 2.0) * s;
            grid.position(
                tile.face,
                [middle, across, f64::from(range.0 + range.1) * s / 2.0],
            ) - self.position
        })
    }
}

/// Distance from `eye` to the tile's columns between layers `range` (level
/// cells): to the nearest point when the eye is over the tile's face and
/// near it ([`Eye::offset`]), else to its centre less the farthest of its
/// corners: a bound never past its nearest point. A face's tiles are skewed,
/// so their diagonals differ, up to by 1.7 times beside a cube corner.
fn tile_distance(grid: &Grid, tile: Footprint, range: (i32, i32), eye: &Eye) -> f64 {
    if let Some(offset) = eye.offset(tile, range) {
        return offset.length();
    }
    let s = f64::from(1u32 << tile.level);
    let (i0, j0) = (
        f64::from(tile.cx * CHUNK) * s,
        f64::from(tile.cy * CHUNK) * s,
    );
    let w = f64::from(CHUNK) * s;
    let (k0, k1) = (f64::from(range.0) * s, f64::from(range.1) * s);
    let c = grid.position(tile.face, [i0 + w / 2.0, j0 + w / 2.0, (k0 + k1) / 2.0]);
    // Outward ones: the layers' lower corners lie nearer the middle.
    let corners = [[i0, j0], [i0 + w, j0], [i0, j0 + w], [i0 + w, j0 + w]];
    let half = corners
        .map(|[i, j]| (grid.position(tile.face, [i, j, k1]) - c).length())
        .into_iter()
        .fold(0.0, f64::max);
    ((c - eye.position).length() - half).max(0.0)
}

fn loaded(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        },
    })
}

/// The footprints of volume `volume` whose chunks read bricks `bricks`
/// (lowest and highest) of a baked column, and their nodes' layers.
fn column_footprints(
    grid: &Grid,
    volume: u16,
    column: ColumnKey,
    bricks: [i32; 2],
) -> impl Iterator<Item = (Footprint, [i32; 2])> {
    let level = u32::from(column.level);
    let lo = brick_nodes(grid, [column.ci, column.cj, bricks[0]]);
    let mut spans: Vec<(Footprint, [i32; 2])> = Vec::new();
    for [cx, cy, cz] in lo {
        let fp = Footprint {
            volume,
            face: column.face,
            level,
            cx,
            cy,
        };
        match spans.iter_mut().find(|(f, _)| *f == fp) {
            Some((_, span)) => span[0] = span[0].min(cz),
            None => spans.push((fp, [cz, bricks[1] >> 3])),
        }
    }
    spans.into_iter()
}

/// The analytic brushes of `edits` resolved per face: the large log's,
/// then the recent log's; the count of large ones, and each recent brush's
/// face count.
/// Which edits a world shows: brushes applied, the history's hash, the
/// baked state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EditState {
    len: usize,
    hash: u64,
    sealed: crate::planet::BakedState,
}

impl EditState {
    fn of(edits: &Edits) -> Self {
        Self {
            len: edits.len(),
            hash: edits.hash(),
            sealed: edits.baked_state(),
        }
    }
}

/// Slots a workgroup of `evict` takes (`chunk_generate.wgsl`).
const EVICT_GROUP: usize = 64;

/// `buffer`, or a larger one in its place, holds `bytes` a frame writes anew.
fn make_room(device: &wgpu::Device, buffer: &mut wgpu::Buffer, label: &str, bytes: u64) {
    if bytes > buffer.size() {
        *buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }
}

/// A frame's generation jobs and what they upload.
#[derive(Default)]
struct GenBatch {
    /// Footprints whose columns the batch computes, then those it reads from
    /// the pool; a chunk job's `tile` is an index in the first, or with
    /// `CACHED` in the second (resolved at upload).
    computed: Vec<TileJob>,
    cached: Vec<TileJob>,
    chunk_jobs: Vec<ChunkJob>,
    refs: Vec<u32>,
    /// Baked brick tables (`BrickCache` slots, `Form::bricks` cubed a job).
    baked_refs: Vec<u32>,
    /// `cell_materials` slots taken.
    details: u32,
    /// How many of them are kept for the plan's requests, while edits take
    /// theirs ([`PLANNED_DETAILS`]).
    details_kept: usize,
}

/// Foliage tiles one ground probe answers at most (`ChunkWorld::probe_ground`): a frame's
/// placement budget, with room.
const PROBE_TILES: usize = 1024;

/// Time one frame's probe may spend working out column heights it does not
/// know yet.
const PROBE_BUDGET: Duration = Duration::from_millis(2);
/// Columns from which working them out on the compute pool gains more than
/// waiting for its threads costs (the render thread is none of them, and
/// handing them work and waiting took about 2 ms a frame).
const PROBE_PARALLEL_COLUMNS: usize = 1024;

/// Run `work` over `columns` until `deadline`: at least one a lane, so that
/// asking again always gets further. Whether all were done.
fn columns_before<T: Copy + Sync>(
    columns: &[T],
    deadline: Instant,
    work: impl Fn(T) + Sync,
) -> bool {
    let done = AtomicUsize::new(0);
    let lanes = if columns.len() < PROBE_PARALLEL_COLUMNS {
        1
    } else {
        helio_tasks::parallelism().max(1)
    };
    let lane = |lane: usize| {
        for &column in columns.iter().skip(lane).step_by(lanes) {
            work(column);
            done.fetch_add(1, Ordering::Relaxed);
            if Instant::now() >= deadline {
                break;
            }
        }
    };
    if lanes == 1 {
        lane(0);
    } else {
        helio_tasks::parallel(lanes, &lane);
    }
    done.load(Ordering::Relaxed) == columns.len()
}

#[cfg(test)]
mod probe_budget_tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn columns_past_the_deadline_wait_for_the_next_frame() {
        for count in [3, 2 * PROBE_PARALLEL_COLUMNS] {
            let columns: Vec<usize> = (0..count).collect();
            let seen = Mutex::new(Vec::new());
            let late = Instant::now() - Duration::from_millis(1);
            let work = |c| seen.lock().unwrap().push(c);
            assert!(!columns_before(&columns, late, work));
            let some = seen.lock().unwrap().len();
            assert!(some >= 1 && some < count, "{some} of {count}");
            let far = Instant::now() + Duration::from_secs(60);
            assert!(columns_before(&columns, far, work));
            assert_eq!(seen.lock().unwrap().len(), some + count);
        }
    }
}

/// Metres over a tile's highest terrain top its ground probes start their walks.
const PROBE_MARGIN_M: f64 = 4.0;

/// Ground changes kept for foliage between takes (`ChunkWorld::take_ground_changes`).
const GROUND_CHANGES: usize = 16_384;
/// Bound on queued sun-occlusion invalidation boxes per update (separate from
/// foliage's [`GROUND_CHANGES`] so steep descents do not silently drop coarse
/// page invalidations).
const OCCLUDER_CHANGES: usize = 65_536;

/// Node `key`'s box in world (planet) coordinates: its eight corners' bounds.
fn node_box(grid: &Grid, key: NodeKey) -> [DVec3; 2] {
    let side = f64::from(CHUNK) * f64::from(1u32 << key.level.min(31));
    let lo = f64::from(key.cz) * side;
    footprint_corners(grid, key.footprint(), [lo, lo + side])
        .into_iter()
        .fold(
            [DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)],
            |b, p| [b[0].min(p), b[1].max(p)],
        )
}

/// The corners, in planet coordinates, of footprint `fp` between two heights
/// (base layers).
fn footprint_corners(grid: &Grid, fp: Footprint, heights: [f64; 2]) -> [DVec3; 8] {
    let side = f64::from(CHUNK) * f64::from(1u32 << fp.level.min(31));
    std::array::from_fn(|corner| {
        grid.position(
            fp.face,
            [
                f64::from(fp.cx + (corner & 1) as i32) * side,
                f64::from(fp.cy + (corner >> 1 & 1) as i32) * side,
                heights[corner >> 2],
            ],
        )
    })
}

/// A volume's placement as the sun pages' planner takes it.
fn page_pose(t: &crate::volume::VolumeTransform) -> sun_pages::PagePose {
    sun_pages::PagePose::new(t.position, t.rotation)
}

/// The world box (axis-aligned) holding box `b` of a volume placed by
/// `transform`.
fn world_box(b: [DVec3; 2], transform: &crate::volume::VolumeTransform) -> [DVec3; 2] {
    if transform.is_identity() {
        return b;
    }
    let mut out = [DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)];
    for corner in 0..8 {
        let p = DVec3::new(
            if corner & 1 == 0 { b[0].x } else { b[1].x },
            if corner & 2 == 0 { b[0].y } else { b[1].y },
            if corner & 4 == 0 { b[0].z } else { b[1].z },
        );
        let w = transform.to_world(p);
        out = [out[0].min(w), out[1].max(w)];
    }
    out
}

/// `ChunkJob::tile` of a footprint the batch reads from the pool.
const CACHED: u32 = 1 << 31;

impl GenBatch {
    fn footprints(&self) -> usize {
        self.computed.len() + self.cached.len()
    }

    /// The table of `store`'s bricks under chunk `cz` of `tile` (their
    /// `cache` slots for `frame`), or NONE.
    fn baked_table(
        &mut self,
        cache: &mut BrickCache,
        frame: u64,
        store: &EditStore,
        tile: Footprint,
        cz: i32,
        bricks: i32,
    ) -> u32 {
        let mut table = vec![u32::MAX; bricks.pow(3) as usize];
        let mut any = false;
        for by in 0..bricks {
            for bx in 0..bricks {
                let key = ColumnKey {
                    face: tile.face,
                    level: tile.level as u8,
                    ci: tile.cx * 8 + bx,
                    cj: tile.cy * 8 + by,
                };
                let Some(column) = store.column(&key) else {
                    continue;
                };
                for (bk, brick) in column.iter() {
                    let bz = bk - cz * 8;
                    if !(0..bricks).contains(&bz) {
                        continue;
                    }
                    table[((by * bricks + bx) * bricks + bz) as usize] = cache.entry(brick, frame);
                    any = true;
                }
            }
        }
        if !any {
            return u32::MAX;
        }
        let n = self.baked_refs.len() as u32;
        self.baked_refs.extend_from_slice(&table);
        n
    }
}

/// The edits of `planet` as classification and generation read them;
/// `bricks`, the index of its baked store when that is unchanged.
/// The analytic brushes `planet` shows and where they are (`EditView`):
/// the large layer's faces, then the recent brushes'. From an earlier view
/// (`from`), its large faces (shared runs) and their index are extended
/// while the large layer only extends them (seals append; an unseal or
/// another history starts again), so an edit costs the recent brushes, and
/// a seal its own large faces. Whether it extended `from`.
fn edit_view(
    planet: &Planet,
    version: u64,
    from: Option<&EditView>,
    bricks: std::sync::Arc<classify::BrickIndex>,
) -> (EditView, bool) {
    let edits = planet.edits();
    let large = &edits.large;
    let n = large.len();
    let prefix = |count: usize| {
        if count == 0 {
            0
        } else {
            large.prefix_hash(count as u32 - 1)
        }
    };
    let faces_of = |ids: std::ops::Range<usize>| {
        ids.flat_map(|id| large.resolved(id as u32).faces.iter().copied())
            .collect::<Vec<FaceBrush>>()
    };
    let from = from.filter(|v| v.large_brushes <= n && prefix(v.large_brushes) == v.large_prefix);
    let (mut faces, mut index, large_reach, extended) = match from {
        Some(v) => (v.faces.clone(), v.index.clone(), v.large_reach, true),
        None => Default::default(),
    };
    let new_large = faces_of(from.map_or(0, |v| v.large_brushes)..n);
    let large_reach = classify::faces_reach(large_reach, &new_large);
    let indexed = faces.large_len();
    faces.extend_large(new_large);
    index.extend(&faces, indexed);
    let large_faces = faces.large_len();
    let mut recent = Vec::new();
    let mut recent_counts = Vec::new();
    for id in 0..edits.recent.len() as u32 {
        let resolved = &edits.recent.resolved(id).faces;
        recent.extend(resolved.iter().copied());
        recent_counts.push(resolved.len());
    }
    let recent_index = classify::BrushIndex::new(&recent, large_faces as u32, false);
    let reach = classify::faces_reach(large_reach, &recent);
    faces.set_recent(recent);
    let view = EditView {
        grid: *planet.grid(),
        faces,
        index,
        recent_index,
        reach,
        large_reach,
        large_faces,
        large_brushes: n,
        large_prefix: prefix(n),
        recent_counts,
        baked: edits.baked.clone(),
        bricks,
        version,
    };
    (view, extended)
}

/// A brush buffer for `faces` with room for twice as many (at least 64):
/// edits write their tail into it (`ChunkWorld::write_brushes`).
fn brush_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    faces: &classify::Faces,
) -> (wgpu::Buffer, usize) {
    let capacity = (faces.len() * 2).max(64);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk brushes"),
        size: (capacity * std::mem::size_of::<FaceBrush>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if faces.is_empty() {
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&NO_BRUSH[..]));
    }
    write_faces(queue, &buffer, faces, 0);
    (buffer, capacity)
}

/// `faces` from `from` on written into the brush buffer.
fn write_faces(queue: &wgpu::Queue, buffer: &wgpu::Buffer, faces: &classify::Faces, from: usize) {
    for (at, run) in faces.slices_from(from) {
        queue.write_buffer(
            buffer,
            (at * std::mem::size_of::<FaceBrush>()) as u64,
            bytemuck::cast_slice(run),
        );
    }
}

/// A generated node's chunk.
struct Resident {
    slot: u32,
    /// Generation it belongs to (matches its readback).
    serial: u64,
    /// Occupied layers, once read back.
    z: Option<(i32, i32)>,
    /// Whether it was ever drawn (diagnostics: nodes evicted unseen were
    /// generated for nothing).
    shown: bool,
    /// Its last job result's flags.
    flags: i32,
}

/// What the traces did (counting builds).
#[derive(Clone, Copy, Debug)]
pub struct TraceCounts {
    /// Pixels traced, tree steps, hits, boxes crossed.
    pub seeded: u32,
    pub steps: u32,
    pub hits: u32,
    pub boxes: u32,
    /// Rays that ended without a hit, the boxes they crossed, and those
    /// that left the drawn cut.
    pub missed: u32,
    pub missed_boxes: u32,
    pub lost: u32,
    /// A lost ray's pixel, the last one (none: 0, 0 never written).
    pub lost_pixel: (u32, u32),
    /// Places found lost (any walk, shadows' too), by `lost_at`'s reason.
    pub lost_sites: [u32; 7],
    /// Walks that ended on the box of a Solid node, the last one's pixel and
    /// node (table key: face | level << 8, cx, cy, cz).
    pub rock_ends: u32,
    pub rock_pixel: (u32, u32),
    pub rock_node: [i32; 4],
    /// Occlusion rays of the pixels' visibility found on the terrain's own
    /// face (`stream_enter`, a volume's dispatch each).
    pub surface_faces: u32,
    /// Where the first 32 rays of the last occlusion stream started their
    /// walk past their steps (m; -1: not found on the terrain's face; 0
    /// where no stream ran).
    pub ray_skips: [f32; 32],
}

/// A frame's GPU time (milliseconds).
#[derive(Clone, Copy, Debug)]
pub struct FrameTimings {
    pub frame: u64,
    /// The draw in all (seeds, traces), its first seed; then sky samples and
    /// shading normals.
    pub draw: f64,
    pub seed: f64,
    pub shade: f64,
    /// The sun's occlusion clipmap's level drawn this frame.
    pub occlusion: f64,
    /// The sky denoiser (from `shade`'s end: a pass's start timestamp may come
    /// before the work ahead of it is done).
    pub denoise: f64,
    /// The update's eviction and generation, and the tiles and chunks it
    /// generated.
    pub generate: f64,
    pub tiles: usize,
    pub chunks: usize,
    /// Generation by kernel: eviction and tile columns, chunk columns,
    /// chunk builds.
    pub stages: [f64; 3],
    /// The first stage's parts: eviction and the tiles' nodes, their
    /// columns, their volumes (caves, extents), their features' placements.
    pub tile_stages: [f64; 4],
}

/// Timestamps a frame writes: generation start (0), tile volumes end (1), seed
/// start (2) and end (3), trace end (4), chunk columns end (5), chunk builds
/// end (6), sky samples and shading normals end (7), tile nodes end (8), tile
/// columns end (9), tile features end (10), sky denoiser end (11), sun
/// occlusion start (12) and end (13).
const QUERIES: u32 = 14;

/// Times a world starts its planner again after its thread ended: a plan
/// that panics on what the world holds would panic again each time, so past
/// these the world keeps its cut and says the planner stopped.
const MAX_PLANNER_RESTARTS: u32 = 3;

/// Picks a frame answers (more wait a frame).
const MAX_PICKS: usize = 8;

/// A frame's pick hits on their way back: per pick 256 bytes, its
/// visibility (8) then distance (at 16).
struct PickSlot {
    buffer: wgpu::Buffer,
    /// Request ids, the inbox they are answered into, snapshots of the chunk
    /// slots/volumes taken at copy time, and its state.
    requests: Vec<u64>,
    slot_keys: Vec<[i32; 4]>,
    volume_tags: Vec<Option<u64>>,
    sink: Option<std::sync::Arc<crate::engine::VolumeAnswers>>,
    state: CopyState,
}

/// Where a buffer a frame's results are copied into is on its way back.
enum CopyState {
    Free,
    /// Copied in a frame not yet submitted.
    Copied,
    Mapping(std::sync::Arc<std::sync::atomic::AtomicBool>),
}

/// A frame's timestamps on their way back.
struct TimingSlot {
    buffer: wgpu::Buffer,
    /// Frame, tiles and chunks written, once resolved; mapping when
    /// `ready` is set.
    frame: Option<(u64, usize, usize)>,
    ready: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

/// Chunks a measure of the pages a chunk takes is made of, at least.
const MEASURED_SLOTS: usize = 256;

/// One frame's generation results on their way back from the GPU.
struct Readback {
    buffer: helio_core::gpu_cache::PooledBuffer,
    ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    footprints: Vec<Footprint>,
    /// Chunk jobs in order: node, slot, serial.
    chunks: Vec<(NodeKey, u32, u64)>,
    /// Leaf pool growths when recorded.
    leaf_growths: u32,
    /// Slots chunks hold once it is done.
    slots: usize,
}

/// What [`ChunkWorld::update`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateStats {
    /// Nodes waiting to be generated.
    pub requests: usize,
    /// Footprints whose columns were computed, footprints read from the
    /// pool, and chunks generated.
    pub generated_footprints: usize,
    pub cached_footprints: usize,
    pub generated_chunks: usize,
    /// Footprints made again as the wind moved their dunes.
    pub blown_footprints: usize,
    pub evicted_chunks: usize,
    /// Evicted chunks that were never drawn, and generated chunks drawn for
    /// the first time (diagnostics: what generation was for).
    pub evicted_unseen: usize,
    pub shown_chunks: usize,
    /// Generated chunks that held nothing to draw (what classification
    /// could not rule out).
    pub emptied_chunks: usize,
    /// Drawn nodes (Solid ones too), those fading in or out of
    /// a switch between levels, and drawn chunks.
    pub drawn_nodes: usize,
    pub fading_nodes: usize,
    pub drawn_chunks: usize,
    pub resident_chunks: usize,
    /// Drawn Mixed nodes in view coarser than wanted, as a share of them.
    pub coarse_share: f64,
    /// Footprints the last count of what the view shows found, when one came
    /// back this frame, and the share of the view they cover (`shown.rs`).
    pub shown: Option<(usize, f32)>,
    /// Frames since the eye the plan in use was made for, and the worker's
    /// milliseconds on it; whether it arrived this frame.
    pub plan_age: u64,
    pub plan_ms: f64,
    pub planned: bool,
    /// How many times `lod_pixels` the chunk budget lets cells cover
    /// (`residency::Plans::scale`; 1: everything wanted fits).
    pub scale: f64,
    /// The chunks the volumes may hold in all, and those their roots take
    /// whatever the scale (`residency::Plans::roots`).
    pub chunk_budget: usize,
    pub root_chunks: usize,
    /// [`residency::Plan::worst_px`] of the latest plan, and its footprint.
    pub worst_px: f64,
    pub worst: Option<Footprint>,
    /// Chunks this frame could generate.
    pub budget: usize,
    /// CPU milliseconds: results, plan, eviction, generation, drawn set,
    /// table.
    pub cpu_ms: [f64; 6],
    pub out_of_slots: bool,
    pub out_of_leaves: bool,
    /// A chunk kept its leaves' material pairs for want of detail pages.
    pub out_of_details: bool,
    /// Detail pages in use when last read back, of the capacity.
    pub detail_pages: (u64, u64),
    /// The pools' sizes now (they grow on demand): chunk slots, and leaf
    /// pages in use when last read back of the leaf pool's.
    pub chunk_slots: usize,
    pub leaf_pages: (u64, u64),
    /// CPU milliseconds the pools' growth took this frame (buffers made
    /// and their copies submitted).
    pub grow_ms: f64,
    /// Edited chunks generated this frame (from the field and the edits
    /// over them).
    pub generated_edited: usize,
}

/// How [`ChunkWorld::update`] plans and how much it generates a frame.
#[derive(Clone, Copy, Debug)]
pub struct ResidencyConfig {
    pub plan: residency::PlanConfig,
    /// Footprints generated per frame at most.
    pub footprints_per_frame: usize,
    /// GPU milliseconds of generation a frame at 60 frames a second
    /// (against the measured cost of tiles and chunks); `ChunkPass` gives a
    /// slower frame proportionally more, up to twice, and a coarse view up to
    /// twice that (`generation_share`).
    pub generate_ms: Option<f64>,
    /// Milliseconds a frame may take: `ChunkPass` lets generation grow into
    /// what the last measured frame left of them on the GPU and the CPU, by
    /// half a millisecond a frame at most, up to three times `generate_ms`
    /// (nodes wait only while the frame is full). `None`: the host's pace
    /// (`PassContext::frame_budget_ms`, its display's refresh); with neither,
    /// no growth.
    pub frame_ms: Option<f64>,
}

impl Default for ResidencyConfig {
    /// Cells of a pixel or less (two out of view; a 45 degree view 1080
    /// pixels tall), 400 km out, half a second of prefetch; up to 256
    /// footprints and 3 ms of generation a 60th of a second, in frames the
    /// host's pace long.
    fn default() -> Self {
        Self {
            plan: residency::PlanConfig {
                pixel_angle: 2.0 * std::f64::consts::FRAC_PI_8.tan() / 1080.0,
                lod_pixels: 1.0,
                max_distance: 400_000.0,
                prefetch_seconds: 0.5,
            },
            footprints_per_frame: 256,
            generate_ms: Some(3.0),
            frame_ms: None,
        }
    }
}

impl ResidencyConfig {
    /// A host's [`crate::settings::VOXELS`] values (the pixel angle is the
    /// pass's: it follows the view).
    pub fn from_settings(settings: &helio_settings::Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &crate::settings::VOXELS));
        let n = |key| settings.number(key);
        let defaults = Self::default();
        Self {
            plan: residency::PlanConfig {
                pixel_angle: defaults.plan.pixel_angle,
                lod_pixels: n("lod_pixels"),
                max_distance: n("view_distance_km") * 1000.0,
                prefetch_seconds: n("prefetch_seconds"),
            },
            footprints_per_frame: n("footprints_per_frame") as usize,
            generate_ms: settings.optional("generate_ms"),
            frame_ms: settings.optional("frame_ms"),
        }
    }
}

#[cfg(test)]
#[test]
fn default_settings_are_the_default_residency() {
    let defaults = crate::settings::VOXELS.defaults();
    assert_eq!(
        format!("{:?}", ResidencyConfig::from_settings(&defaults)),
        format!("{:?}", ResidencyConfig::default())
    );
    assert_eq!(Capacity::from_settings(&defaults), Capacity::default());
    assert_eq!(
        LightingConfig::from_settings(&defaults),
        LightingConfig::default()
    );
}

/// Every setting reaches the configuration a host builds: changing any one
/// changes it.
#[cfg(test)]
#[test]
fn every_setting_reaches_the_configuration() {
    use helio_settings::{Kind, Value};
    let group = &crate::settings::VOXELS;
    let read = |settings: &helio_settings::Resolved| {
        format!("{:?}", crate::VoxelSettings::from_settings(settings))
    };
    let defaults = read(&group.defaults());
    for setting in group.settings {
        // Every other value the host's control offers (a range's ends).
        let others: Vec<Value> = match (setting.kind, &setting.default) {
            (Kind::Toggle, Value::Bool(on)) => vec![Value::Bool(!on)],
            (Kind::Number { min, max, .. }, Value::Number(default)) => {
                assert!((min..=max).contains(default), "`{}`", setting.key);
                [min, max]
                    .into_iter()
                    .filter(|n| n != default)
                    .map(Value::Number)
                    .collect()
            }
            (Kind::Integer { min, max }, Value::Number(default)) => {
                let (min, max) = (min as f64, max as f64);
                assert!((min..=max).contains(default), "`{}`", setting.key);
                [min, max]
                    .into_iter()
                    .filter(|n| n != default)
                    .map(Value::Number)
                    .collect()
            }
            (Kind::Choice(options), Value::Text(default)) => {
                assert!(
                    options.iter().any(|o| o.value == default),
                    "`{}`'s default is not a choice",
                    setting.key
                );
                options
                    .iter()
                    .filter(|o| o.value != default)
                    .map(|o| Value::Text(o.value.into()))
                    .collect()
            }
            _ => panic!("`{}`: a kind this test does not vary", setting.key),
        };
        assert!(!others.is_empty(), "`{}` offers one value", setting.key);
        for other in others {
            let changed = group.resolve(|key| (key == setting.key).then(|| other.clone()));
            assert_ne!(
                read(&changed),
                defaults,
                "`{}` = {other:?} reaches nothing",
                setting.key
            );
        }
    }
}

/// What [`ChunkWorld::sync_edits`] did with a volume's edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditSync {
    /// Followed from the edits it had (or unchanged).
    Followed,
    /// Another history: every resident node generated again in place.
    Resynced,
}

/// Shared GPU buffer for a world's static `terrain_tables` (`Arc<Vec<u32>>`),
/// reused across volumes built from the same baked maps.
struct SharedTable {
    source: std::sync::Weak<[u32]>,
    buffer: std::sync::Weak<wgpu::Buffer>,
}

/// Frames in a row the primary volume takes generation priority while other
/// volumes also have queued work (`pick_generating_volume`).
const PRIMARY_GEN_QUOTA: u8 = 2;

/// Frames in a row that go to volumes with edits to show while one without
/// any waits for its ground (`pick_generating_volume`).
const URGENT_GEN_QUOTA: u8 = 3;

/// Whose turn it is to generate (`pick_generating_volume`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GenTurns {
    /// Where the round through the other volumes goes on.
    next: usize,
    /// Turns in a row the primary volume had while others waited.
    primary: u8,
    /// Turns in a row edits had while a volume without any waited.
    urgent: u8,
}

/// Pick the next volume to generate this frame: one with edits to show
/// (`has_urgent`) before the others, up to `URGENT_GEN_QUOTA` times in a row,
/// and of those `primary` up to `PRIMARY_GEN_QUOTA` consecutive turns before
/// stepping round-robin through the remaining volumes. So neither background
/// planets nor the ground of one volume while another is dug starve.
fn pick_generating_volume(
    indices: &[u16],
    primary: Option<u16>,
    turns: GenTurns,
    has_urgent: impl Fn(u16) -> bool,
    wants_gen: impl Fn(u16) -> bool,
) -> Option<(u16, GenTurns)> {
    if indices.is_empty() {
        return None;
    }
    let start = turns.next % indices.len();
    let rotation: Vec<u16> = (0..indices.len())
        .map(|n| indices[(start + n) % indices.len()])
        .collect();
    let next_after = |v: u16| {
        indices
            .iter()
            .position(|&i| i == v)
            .map_or(0, |pos| pos + 1)
    };
    let pick_tier = |pred: &dyn Fn(u16) -> bool| -> Option<(u16, usize, u8)> {
        let (gen_turn, primary_streak) = (turns.next, turns.primary);
        let primary_wants = primary.filter(|&p| indices.contains(&p) && pred(p));
        let other = rotation
            .iter()
            .copied()
            .find(|&i| Some(i) != primary && pred(i));
        if let Some(p) = primary_wants {
            if primary_streak < PRIMARY_GEN_QUOTA || other.is_none() {
                let next_streak = if other.is_some() {
                    primary_streak + 1
                } else {
                    0
                };
                return Some((p, gen_turn, next_streak));
            }
        }
        other.map(|v| (v, next_after(v), 0))
    };

    let waits = |i: u16| wants_gen(i) && !has_urgent(i);
    let others_wait = indices.iter().any(|&i| waits(i));
    let urgent = (!others_wait || turns.urgent < URGENT_GEN_QUOTA)
        .then(|| pick_tier(&has_urgent))
        .flatten();
    let streak = if urgent.is_some() && others_wait {
        turns.urgent + 1
    } else {
        0
    };
    let fallback = || (rotation[0], next_after(rotation[0]), 0);
    let (volume, next, primary) = urgent
        .or_else(|| pick_tier(&waits))
        .unwrap_or_else(fallback);
    let urgent = streak;
    Some((
        volume,
        GenTurns {
            next,
            primary,
            urgent,
        },
    ))
}

/// Chunk trees of a scene's voxel volumes (`volumes`): one chunk pool, one
/// planner and one tracer for every placed world, each volume's chunks
/// keyed by it, generated by its own terrain program and drawn in its own
/// frame.
pub struct ChunkWorld {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// What the world holds (volumes' footprint pools are sized from it).
    capacity: Capacity,
    /// The device has 64-bit integers (generation's wide products).
    wide64: bool,
    gen_layouts: generation::Layouts,
    layouts: volumes::DrawLayouts,
    /// Drawing's pipelines by world form ([`Form`]), compiled off the frame
    /// from when a volume of that form comes. These and the ones below are
    /// shared with the device's other renderers (`Compiling::shared`).
    pipelines: [Option<std::sync::Arc<helio_core::compile::Compiling<volumes::DrawPipelines>>>;
        Form::COUNT],
    /// Each form's passes lighting other volumes' points, compiled once the
    /// world holds more than one volume ([`Self::pipelines_ready`]).
    cross: [Option<std::sync::Arc<helio_core::compile::Compiling<volumes::CrossPipelines>>>;
        Form::COUNT],
    /// Each form's ray stream kernels, each compiled once a scheduled
    /// stream needs it ([`Self::want_rays`], in the order the streams need
    /// them: `rays::RayKernel::order`); the eye of the last camera draw
    /// (world, high and low parts) and the cut it left for ray streams
    /// (`rays`).
    ray_pipelines: [rays::FormRayKernels; Form::COUNT],
    rays_wanted: rays::RayKernels,
    ray_eye: wgpu::Buffer,
    ray_cut: Option<std::sync::Arc<rays::RayCut>>,
    /// The world's own pipelines (chunk table, records, leaf pool).
    base: std::sync::Arc<helio_core::compile::Compiling<BasePipelines>>,
    /// Whether every pipeline the volumes held need is ready: the world
    /// generates and draws only then ([`Self::update`]).
    drawable: bool,
    /// The UV reference image of debug mode 1 (trace and publish).
    uv_grid_view: wgpu::TextureView,
    uv_grid_sampler: wgpu::Sampler,
    /// The scene depth of a draw given none: no meshes (1x1, cleared).
    no_scene_depth: wgpu::TextureView,
    /// Bound where a view casts no sky rays (never read there).
    no_sky: wgpu::TextureView,
    /// Foliage ground probes (`chunks::ground`): the probe frame and the
    /// asked tiles' places.
    probe_frame: wgpu::Buffer,
    probe_tiles: wgpu::Buffer,
    /// World boxes whose drawn ground changed since the last
    /// [`ChunkWorld::take_ground_changes`], and nodes whose ground changes again
    /// when their switch's fade ends (at that frame).
    ground_changes: Vec<[DVec3; 2]>,
    /// World boxes of drawn chunks generated or dug in place, and of chunks
    /// drawn finer, since the last [`ChunkWorld::draw_sun_occlusion`]: the
    /// sun's occlusion pages whose rays cross them are traced again (at
    /// once; in the background).
    occluder_changes: Vec<sun_pages::ChangedBox>,
    occluder_refined: Vec<sun_pages::ChangedBox>,
    /// CPU time of the last update's occluder boxes (ms; `SunPageStats`).
    occluder_ms: f64,
    ground_later: Vec<(u64, NodeKey)>,
    /// The corners (world) of what changed in the drawn ground, for the
    /// lamps' shadows ([`Self::take_lamp_changes`]): the sun pages'
    /// occluders, gathered while a lamp's faces are traced.
    lamp_changes: Vec<[DVec3; 8]>,
    /// The publish with the host's scene materials (devices with texture
    /// binding arrays).
    scene: Option<scene::SceneState>,
    /// How far each pixel's sky rays walk (metres; `set_sky_reach`).
    sky_reach: Option<f32>,
    /// How surfaces are lit (`set_lighting`).
    lighting: LightingConfig,
    /// Whether the sun moves (`draw_sun_occlusion`).
    sun_rest: SunRest,
    /// The frame drawn last (`draw_sun_occlusion`).
    sun_frame: u64,
    /// The sun's angular radius (radians), and the host's atmosphere frame
    /// (helio-pass-sky's `atmosphere_frame`) whose sun disk wins when given.
    sun_angular_radius: f32,
    atmosphere_frame: Option<wgpu::Buffer>,
    /// The last draw's bind groups: each traced volume's, nearest first.
    last_groups: Option<DrawGroups>,
    /// The sun's occlusion by the terrain, once drawn (`draw_sun_occlusion`).
    sun_occlusion: Option<SunOcclusion>,
    /// Where its graph's pages are found ([`ChunkWorld::share_sun_pages`];
    /// its own for a world no graph holds).
    sun_pages: helio_light_api::SunPagesSlot,
    targets: Option<Targets>,
    /// The primary trace's repeats a draw (`set_trace_rounds`: timing it).
    rounds: u32,
    /// The pixel whose boxes counting builds record (`set_debug_pixel`).
    debug_pixel: Option<[u32; 2]>,
    /// A batch's jobs and scratch, shared by the volumes (one generates a
    /// frame).
    tile_jobs: wgpu::Buffer,
    /// The batch's two-rate nodes (`tile_nodes` of the generation shaders),
    /// for the largest program of the volumes.
    tile_node_data: wgpu::Buffer,
    slope_lattice: wgpu::Buffer,
    // The batch's chunk jobs' columns features changed (a bit each).
    job_features: wgpu::Buffer,
    tile_ranges: wgpu::Buffer,
    chunk_jobs: wgpu::Buffer,
    column_masks: wgpu::Buffer,
    chunk_meta: wgpu::Buffer,
    mids: wgpu::Buffer,
    mid_leaves: wgpu::Buffer,
    leaves: wgpu::Buffer,
    leaf_alloc: wgpu::Buffer,
    column_materials: wgpu::Buffer,
    leaf_materials: wgpu::Buffer,
    // Each stored leaf's ground normal (two bytes, as `leaf_materials`).
    leaf_normals: wgpu::Buffer,
    mid_materials: wgpu::Buffer,
    /// The camera's parameters in the world frame (the denoiser's).
    params: wgpu::Buffer,
    /// Chunk keys by slot, and the chunk table of the drawn chunks.
    chunk_keys: wgpu::Buffer,
    chunk_table: wgpu::Buffer,
    statics: wgpu::Buffer,
    draw_list: wgpu::Buffer,
    /// The drawn chunks' slots (uploaded when they change), the cull's
    /// counts (`Cull`), each drawn chunk's bin, and the seed's indirect draws.
    drawn_slots: wgpu::Buffer,
    cull_state: wgpu::Buffer,
    cull_bins: wgpu::Buffer,
    seed_args: wgpu::Buffer,
    /// Each volume's motion since the last draw, as the last frame's
    /// projection of its points (`motions` of chunk_draw.wgsl: the
    /// denoiser's reprojection), by volume index.
    motions: wgpu::Buffer,
    /// GPU timestamps of the frames, read back without waiting.
    queries: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    timing_slots: Vec<TimingSlot>,
    /// This frame's slot, when one is free.
    timing_now: Option<usize>,
    timings: Vec<FrameTimings>,
    /// Fragment, step and hit counts (`HELIO_VOXEL_CHUNKS_COUNT`).
    counters: wgpu::Buffer,
    /// Whether draws write the plain colour target (a world drawn alone:
    /// tests, harnesses); a host's gbuffer takes the published surface.
    plain_colour: bool,
    /// The renderer-wide debug mode, for the voxel debug shading.
    debug_mode: u32,
    /// Built with trace counters (`Capacity::counters`).
    counting: bool,
    pick_slots: Vec<PickSlot>,
    /// Each slot's chunk key (`chunk_keys`, mirrored).
    slot_keys: Vec<[i32; 4]>,
    /// Chunk table changes scattered (`chunk_table.wgsl`), uploaded into
    /// their own buffer (a count, then the changes).
    table_layout: wgpu::BindGroupLayout,
    table_changes: wgpu::Buffer,
    /// The frame's small writes as one upload (`FrameUploads`: a copy each
    /// where it is written, one queue write a call that records).
    uploads: helio_core::upload::FrameUploads,
    /// Chunks' frames and keys written this frame (generated, read
    /// back), by slot (the last write of a slot wins): uploaded at once
    /// into `records_buffer` and scattered into `statics` and `chunk_keys`
    /// (`chunk_records.wgsl`).
    records: Vec<[[i32; 4]; RECORD_VEC4S]>,
    record_at: FxHashMap<u32, usize>,
    records_layout: wgpu::BindGroupLayout,
    records_buffer: wgpu::Buffer,
    /// The batch's brush references, evicted slots and baked bricks, each
    /// grown to the most a batch had.
    refs_buffer: wgpu::Buffer,
    evictions_buffer: wgpu::Buffer,
    baked_refs_buffer: wgpu::Buffer,
    /// The free leaf pages (a stack, `leaf_alloc` its count) and each
    /// slot's pages.
    free_pages: wgpu::Buffer,
    leaf_pages: wgpu::Buffer,
    job_results: wgpu::Buffer,
    /// Chunk slots and leaves the pools hold now, and at most
    /// (`Capacity::chunks`); leaf pool growths so far (free pages read back
    /// from before the latest are stale).
    slot_capacity: usize,
    max_chunks: usize,
    leaf_capacity: u64,
    leaf_max: u64,
    leaf_growths: u32,
    /// The leaf pool's free count raised when it grows (`chunk_pool.wgsl`).
    pool_layout: wgpu::BindGroupLayout,
    /// Per-voxel materials (`chunk_generate.wgsl`): a batch's edited cell
    /// materials, each leaf page's detail page, the pages, the stack of
    /// those given back, and the allocator (the stack's count, the
    /// overflow flag, pages ever taken, the capacity).
    cell_materials: wgpu::Buffer,
    detail_pages: wgpu::Buffer,
    detail_cells: wgpu::Buffer,
    detail_alloc: wgpu::Buffer,
    detail_free: wgpu::Buffer,
    /// Per slot: whether any of its leaf pages has a detail page.
    slot_details: wgpu::Buffer,
    /// Detail pages the pool holds now, and at most (`Capacity`).
    detail_capacity: u64,
    detail_max: u64,
    /// Pages in use when last read back, and whether a build found the
    /// pool (of that capacity) full since.
    detail_used_seen: u64,
    detail_overflow_seen: Option<u64>,
    /// Chunks built without some detail pages (their leaves draw their
    /// pairs): generated again once the pool grows.
    detail_starved: FxHashSet<NodeKey>,
    /// Free leaf pages when last read back, and the pages a chunk took of
    /// at least `MEASURED_SLOTS` (0: not measured yet).
    free_pages_seen: u64,
    chunk_pages: f64,
    /// The volumes, by index (`VolumeId`); the primary one (foliage's
    /// ground, GI probes); those its planner does not know yet; nodes of
    /// removed ones still drawn.
    volumes: Vec<Option<volumes::Volume>>,
    primary: Option<u16>,
    /// Where each volume but the primary was at the last update (foliage's
    /// ground changes where one near the eye moves).
    ground_placed: FxHashMap<u16, crate::volume::VolumeTransform>,
    unplanned: Vec<u16>,
    /// The planning settings the planners last got (the pixel angle follows
    /// the viewport, and the settings change at any frame).
    plan_sent: Option<residency::PlanConfig>,
    removed_drawn: Vec<NodeKey>,
    /// Every volume's planner, on its thread.
    worker: residency::Worker,
    /// Times the planner was started again after its thread ended.
    planner_restarts: u32,
    /// Shared static terrain tables reused across volumes of the same maps.
    terrain_tables: Vec<SharedTable>,
    /// The volume generating next: edits and the primary get priority turns
    /// with fair rotation through background volumes.
    gen_turns: GenTurns,
    /// Bumped whenever per-volume footprint pools grow or shrink so secondary
    /// captures drop cached bind groups over old buffers.
    footprint_epoch: u64,
    /// Events the latest plans saw, the frame they were made for, the
    /// worker's milliseconds on them and their scale.
    planned: Option<u64>,
    plan_made: (u64, f64, f64),
    /// The chunks its volumes' roots take, and whether that is too many.
    root_chunks: usize,
    roots_over: roots_over::RootsOver,
    /// Whether that scale is where the budget leaves it.
    steady: bool,
    /// Footprints whose columns are on the GPU, and this update's frame.
    frame_now: u64,
    /// The clock switches between levels fade by (`drawn::fade_ticks`), and
    /// the last frame's length ([`Self::set_frame_seconds`]).
    fade_clock: u64,
    frame_seconds: f64,
    /// Generated nodes with a chunk, and their layers by footprint.
    nodes: FxHashMap<NodeKey, Resident>,
    footprint_nodes: FxHashMap<Footprint, Vec<i32>>,
    /// Resident nodes by volume index.
    held: FxHashMap<u16, usize>,
    /// Slots of chunks dropped between updates (edits), freed by the next.
    dropped: Vec<u32>,
    free_slots: Vec<u32>,
    serial: u64,
    readbacks: std::collections::VecDeque<Readback>,
    /// The results' and packs' `MAP_READ` buffers, reused.
    readback_pool: helio_core::gpu_cache::ReadbackPool,
    /// The bind groups, views and placeholder buffers the world's passes
    /// bind, kept across its frames (`submitted` ends one).
    gpu_cache: helio_core::gpu_cache::GpuCache,
    /// What the view shows of each footprint: the counts on their way, and
    /// the last one the planner has not been given yet.
    shown: shown::ShownCounts,
    shown_unsent: Option<shown::Shares>,
    /// This frame's drawn nodes.
    drawn_set: drawn::DrawnSet,
    /// What the pools take now, and the most they took.
    memory: memory::MemoryStats,
    /// Nodes whose chunks changed since the drawn set last saw them.
    changed_nodes: FxHashSet<NodeKey>,
    /// The drawn set's version whose slots `drawn_slots` holds.
    slots_version: Option<u64>,
    /// Each volume's `(offset, count)` slice in `drawn_slots` for `slots_version`.
    volume_slot_ranges: Vec<(u32, u32)>,
    /// Results recorded by the last update, mapped once submitted.
    pending: Option<Readback>,
    /// GPU cost of generation: measured (moving averages) from
    /// [`GenCost::PRIOR`].
    cost: GenCost,
    /// Footprints and chunks the last update generated.
    last_generated: (usize, usize),
    /// Bumped whenever a volume moves or is added or removed (the sun's
    /// occlusion maps go stale), and the planner configuration volumes are
    /// planned with (the last update's).
    motion_version: u64,
}

/// A draw's bind groups (`ChunkWorld::last_groups`): each traced volume's,
/// nearest first, with its index; the volumes foliage's probes walk past
/// the primary (`probe_ground`), their groups for it.
#[derive(Clone)]
struct DrawGroups {
    volumes: Vec<(u16, wgpu::BindGroup, [u32; 4])>,
    ground: Vec<(u16, wgpu::BindGroup)>,
}

/// How far from the eye (m) foliage's probes may meet a volume besides the
/// primary: its bands' reach (`helio_pass_foliage_place`, 320 m) and a
/// largest tile.
const FOLIAGE_REACH: f64 = 512.0;

/// What generation costs on the GPU: milliseconds of a tile's columns and
/// of a chunk's columns and tree on average, chunks a tile, and the lines
/// through each frame's batch (a batch costs a fixed part, then each tile
/// and chunk: the averages of the small batches a flight makes hold mostly
/// that fixed part, and would budget a few times too few tiles).
#[derive(Clone, Copy, Debug)]
struct GenCost {
    tile: f64,
    chunk: f64,
    chunks_per_tile: f64,
    tiles: CostLine,
    chunks: CostLine,
}

impl GenCost {
    /// Before the first measured frame: an RTX 3060's (a 300 m/s cruise and
    /// a 50 m blast).
    const PRIOR: Self = Self {
        tile: 0.035,
        chunk: 0.007,
        chunks_per_tile: 1.7,
        tiles: CostLine::EMPTY,
        chunks: CostLine::EMPTY,
    };

    /// A batch's fixed milliseconds, then a tile's and a chunk's: the lines'
    /// once their batches spread enough, else the averages.
    fn model(&self) -> (f64, f64, f64) {
        let (fixed_t, tile) = self.tiles.fit().unwrap_or((0.0, self.tile));
        let (fixed_c, chunk) = self.chunks.fit().unwrap_or((0.0, self.chunk));
        (fixed_t + fixed_c, tile, chunk)
    }
}

/// A least-squares line through (items, milliseconds) samples, recent ones
/// weighing more: what a batch costs, fixed and per item.
#[derive(Clone, Copy, Debug)]
struct CostLine {
    w: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}

impl CostLine {
    const EMPTY: Self = Self {
        w: 0.0,
        x: 0.0,
        y: 0.0,
        xx: 0.0,
        xy: 0.0,
    };

    fn add(&mut self, x: f64, y: f64) {
        const KEEP: f64 = 0.98;
        *self = Self {
            w: self.w * KEEP + 1.0,
            x: self.x * KEEP + x,
            y: self.y * KEEP + y,
            xx: self.xx * KEEP + x * x,
            xy: self.xy * KEEP + x * y,
        };
    }

    /// Fixed and per-item milliseconds, once enough batches of spread
    /// sizes were seen (a line through a size alone is anything).
    fn fit(&self) -> Option<(f64, f64)> {
        if self.w < 8.0 {
            return None;
        }
        let (mx, my) = (self.x / self.w, self.y / self.w);
        let var = self.xx / self.w - mx * mx;
        if var < (0.25 * mx).powi(2).max(4.0) {
            return None;
        }
        let per = (self.xy / self.w - mx * my) / var;
        let fixed = my - per * mx;
        // A fixed part under zero: the plain average, per item.
        if per <= 0.0 || fixed < 0.0 {
            return (mx > 0.0).then(|| (0.0, my / mx));
        }
        Some((fixed, per))
    }
}

/// The entries of a chunk table for `slots` chunk slots: a power of two,
/// within what the device binds (`binding` bytes).
fn table_entries(slots: usize, binding: u64) -> usize {
    (slots * TABLE_PER_SLOT)
        .next_power_of_two()
        .min((binding / 32).next_power_of_two() as usize / 2)
}

/// `buffer` in a new one of `size` bytes (its usage, `label`), its contents
/// copied by `encoder`.
fn regrown(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    label: &str,
    size: u64,
) -> wgpu::Buffer {
    let next = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: buffer.usage(),
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &next, 0, buffer.size());
    next
}

fn storage(
    binding: u32,
    read_only: bool,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

fn view_entry(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(v),
    }
}

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// The sun's occlusion atlas (`helio_light_api::sun_occlusion`).
fn sun_occlusion_maps_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// The UV reference image (debug mode 1: faces shaded by their UVs), a
/// repeating, filtered texture.
fn create_uv_grid(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::TextureView, wgpu::Sampler) {
    const UV_GRID_BYTES: &[u8] = include_bytes!("../../assets/UV_Grid_Sm.jpg");
    let decoded = image::load_from_memory(UV_GRID_BYTES)
        .expect("embedded UV reference image is valid")
        .to_rgba8();
    let (width, height) = decoded.dimensions();
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("voxel UV reference image"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        decoded.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        size,
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("voxel UV reference sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    (texture.create_view(&Default::default()), sampler)
}

fn storage_texture(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The chunk shaders as compiled for a world form and terrain program:
/// generation, then drawing (with diagnostic counters when `counting`).
pub fn shader_sources(
    form: Form,
    program: &crate::terrain::TerrainProgram,
    wide64: bool,
    counting: bool,
) -> [(&'static str, String); 2] {
    [
        ("chunk generation", generation_source(form, program, wide64)),
        ("chunk draw", draw_source(form, counting)),
    ]
}

/// The generation shader of a world form and terrain program.
fn generation_source(form: Form, program: &crate::terrain::TerrainProgram, wide64: bool) -> String {
    terrain_source(form, program, wide64, true)
        + &format!(
            "const HALO_GROUPS: u32 = {}u;
",
            crate::engine::HALO_GROUPS
        )
        + &candidates::wgsl_constants()
        + &form.generation_constants()
        + include_str!("../../shaders/chunk_generate.wgsl")
        + include_str!("../../shaders/chunk_smooth.wgsl")
}

/// The draw shader of a world form (with diagnostic counters when
/// `counting`): it reads no terrain program, so every volume of the form
/// shares it.
fn draw_source(form: Form, counting: bool) -> String {
    // Counters only in a counting build: side effects in a fragment shader
    // can turn early depth tests off.
    // Primary rays count in the trace (`COUNT`), in their walks when
    // `counted` (`WCOUNT`; shadow walks do not).
    let count = |n: u32| {
        if counting {
            format!("atomicAdd(&counters[{n}], 1u);")
        } else {
            String::new()
        }
    };
    // The primary steps' heat (debug mode 32) counts in every build, in the
    // pipeline of that view (`STEP_HEAT`).
    let wcount = |n: u32| {
        let heat = format!("if STEP_HEAT && counted {{ heat += u32({n} == 1); }}");
        if counting {
            format!("if counted {{ atomicAdd(&counters[{n}], 1u); }} {heat}")
        } else {
            heat
        }
    };
    // The frame's prelude (its G-buffer tags), the noise library (materials'
    // patches), then the draw (from disk with `HELIO_SHADER_FROM_DISK`).
    let source = |rel: &str, embedded: &'static str| {
        helio_core::shader::hot::source_text(helio_core::source_dir!(), rel, embedded)
    };
    helio_core::shader::resolve(&(format!("const DOMAIN_UNIT: f32 = {};\nconst SMOOTH: bool = {};\nconst SHAPES: bool = {};\n", crate::grid::DOMAIN_UNIT, form.smooth, form.shaped) + &helio_core::shader::hot::source_text(helio_voxel_world::wgsl::DIR, helio_voxel_world::wgsl::NOISE_PATH, helio_voxel_world::wgsl::NOISE) + helio_voxel_world::wgsl::SMOOTH + helio_scene_join::SCENE_JOIN_COMMON_SNIPPET.source + helio_light_api::SUN_OCCLUSION_SNIPPET.source + helio_light_api::SUN_OCCLUSION_REQUESTS_SNIPPET.source + helio_frame_api::rays::stream::SNIPPET.source + helio_frame_api::rays::stream::SURFACE_SNIPPET.source + helio_frame_api::gbuffer::SURFACE_SNIPPET.source + helio_mats::MATERIAL_ROW_SNIPPET.source + helio_foliage_api::GROUND_SNIPPET.source + helio_frame_api::gbuffer::OUTPUT_SNIPPET.source + helio_portal_api::PORTAL_CHAIN_SNIPPET.source + &source("shaders/chunk_grid.wgsl", include_str!("../../shaders/chunk_grid.wgsl")) + &source("shaders/chunk_tree.wgsl", include_str!("../../shaders/chunk_tree.wgsl")) + &source("shaders/chunk_look.wgsl", include_str!("../../shaders/chunk_look.wgsl")) + &source("shaders/chunk_draw.wgsl", include_str!("../../shaders/chunk_draw.wgsl"))))
        .replace("PROBES_VALUE", &format!("{}u", drawn::PROBES))
        .replace("PAGE_TURN_VALUE", &format!("{:?}", sun_pages::MAX_TURN as f32))
        .replace("ASK_SHARE_VALUE", &format!("{ASK_SHARE}u"))
        .replace("SUN_BANDS_VALUE", &format!("{SUN_BANDS}u"))
        .replace("COUNTERS", if counting { "@group(0) @binding(9) var<storage, read_write> counters: array<atomic<u32>, 256>;" } else { "" })
        .replace("WCOUNT(1)", &wcount(1))
        .replace("WCOUNT(3)", &wcount(3))
        .replace("WCOUNT(8)", &wcount(8))
        .replace("WCOUNT(10)", &wcount(10))
        // Lost places by reason (`lost_at`: counters 5, 6, 7, 11, 12, 13, 15).
        .replace("LOST_SITE", if counting { "atomicAdd(&counters[array<u32, 7>(5u, 6u, 7u, 11u, 12u, 13u, 15u)[site]], 1u);" } else { "" })
        // The last lost ray's pixel (counters[14]).
        .replace("LOST_PIXEL", if counting { "if counted { atomicStore(&counters[14], pixel.x | (pixel.y << 16u)); }" } else { "" })
        // Walks ending on a Solid node's box, the last one's pixel and node
        // (counters[240..246]).
        .replace("ROCK_END", if counting { "if counted { atomicAdd(&counters[240], 1u); atomicStore(&counters[241], pixel.x | (pixel.y << 16u)); atomicStore(&counters[242], u32(key_x(spot.face, 0))); atomicStore(&counters[243], bitcast<u32>(spot.cell.x)); atomicStore(&counters[244], bitcast<u32>(spot.cell.y)); atomicStore(&counters[245], bitcast<u32>(spot.cell.z)); }" } else { "" })
        .replace("WCOUNT_BOXES", if counting { "if counted { atomicAdd(&counters[9], chunk); }" } else { "" })
        // Rays found on the terrain's own face (`stream_enter`, counters[252]).
        .replace("COUNT(252)", &count(252))
        // The first 32 occlusion rays' walk starts past their steps
        // (`steps_start`; -1: not on the terrain's face), counters[160..192].
        .replace(
            "SKIP_PROBE",
            if counting {
                "if id.x < 32u { atomicStore(&counters[160u + id.x], bitcast<u32>(skip)); }"
            } else {
                ""
            },
        )
        .replace("COUNT(0)", &count(0))
        .replace("COUNT(2)", &count(2))
        // Diagnostics (counting builds): the chunks one pixel's ray visits
        // (`HELIO_VOXEL_CHUNKS_DEBUG_PIXEL=x,y`), from counters[16].
        .replace(
            "TRACE_PIXEL",
            if counting {
                "if counted && all(pixel == params.debug.zw) && chunk < 24u { atomicStore(&counters[16u + chunk * 5u], box.slot); atomicStore(&counters[17u + chunk * 5u], bitcast<u32>(box.lo.x)); atomicStore(&counters[18u + chunk * 5u], bitcast<u32>(box.lo.y)); atomicStore(&counters[19u + chunk * 5u], bitcast<u32>(box.lo.z)); atomicStore(&counters[20u + chunk * 5u], u32(box.slot != NONE) + 2u * u32(box.level)); atomicStore(&counters[4], chunk + 1u); }"
            } else {
                ""
            },
        )
        .replace("FIRST_TOP", &format!("{:?}", tops::FIRST_TOP))
        .replace("FADE_TICKS", &drawn::FADE_TICKS.to_string())
        .replace("PLANE_WORLD", if form.plane { "true" } else { "false" })
        .replace("SCENE_MATERIALS", scene::STUB)
}

/// Where the time of a draw's stages on the GPU goes: a frame's profile, which
/// names each beside its pass (`helio_core::PassContext::begin_gpu_scope`), or
/// nowhere (`()`).
pub(crate) trait StageScopes {
    fn begin(&mut self, encoder: &mut helio_core::CommandRecorder<'_>, stage: &'static str);
    fn end(&mut self, encoder: &mut helio_core::CommandRecorder<'_>, stage: &'static str);
}

impl StageScopes for () {
    fn begin(&mut self, _: &mut helio_core::CommandRecorder<'_>, _: &'static str) {}
    fn end(&mut self, _: &mut helio_core::CommandRecorder<'_>, _: &'static str) {}
}

impl StageScopes for helio_core::PassContext<'_> {
    fn begin(&mut self, encoder: &mut helio_core::CommandRecorder<'_>, stage: &'static str) {
        self.begin_gpu_scope(encoder, stage);
    }
    fn end(&mut self, encoder: &mut helio_core::CommandRecorder<'_>, stage: &'static str) {
        self.end_gpu_scope(encoder, stage);
    }
}

/// A world's own pipelines: the chunk table's scatter (`chunk_table.wgsl`),
/// the records' (`chunk_records.wgsl`) and the leaf pool's growth
/// (`chunk_pool.wgsl`), and the count of what the view shows
/// (`chunk_shown.wgsl`), compiled off the frame like the volumes' (layouts:
/// table, records, pool, shown).
struct BasePipelines {
    table: wgpu::ComputePipeline,
    records: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    shown: wgpu::ComputePipeline,
}

impl BasePipelines {
    fn new(device: &wgpu::Device, layouts: &[wgpu::BindGroupLayout; 4]) -> Self {
        let compute = |label: &str, source: &str, layout: &wgpu::BindGroupLayout, entry: &str| {
            let module = helio_core::shader::module(device, label, source);
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(
                        &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: None,
                            bind_group_layouts: &[Some(layout)],
                            immediate_size: 0,
                        }),
                    ),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        Self {
            table: compute(
                "chunk table",
                include_str!("../../shaders/chunk_table.wgsl"),
                &layouts[0],
                "table_update",
            ),
            records: compute(
                "chunk records",
                include_str!("../../shaders/chunk_records.wgsl"),
                &layouts[1],
                "records_update",
            ),
            pool: compute(
                "chunk pool",
                include_str!("../../shaders/chunk_pool.wgsl"),
                &layouts[2],
                "pool_grow",
            ),
            shown: compute("chunks shown", shown::SOURCE, &layouts[3], "chunks_shown"),
        }
    }
}

impl ChunkWorld {
    /// A world of the default [`Capacity`], without volumes yet
    /// ([`Self::add_volume`]).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::with_capacity(device, queue, Capacity::default())
    }

    /// A world of one volume: `planet` in its own frame (the world's).
    pub fn of_planet(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planet: &Planet,
        capacity: Capacity,
    ) -> Self {
        let mut world = Self::with_capacity(device, queue, capacity);
        world.add_volume(0, planet, crate::volume::VolumeTransform::IDENTITY);
        // A world made outside any frame (tests, offline tools) is handed
        // over ready to draw.
        if let Err(reason) = world.wait_for_pipelines() {
            panic!("the voxel world's pipelines did not compile: {reason}");
        }
        world
    }

    pub fn with_capacity(device: &wgpu::Device, queue: &wgpu::Queue, capacity: Capacity) -> Self {
        let wide64 = device.features().contains(wgpu::Features::SHADER_INT64);
        let c = wgpu::ShaderStages::COMPUTE;
        let gen_layouts = generation::Layouts::new(device);
        let table_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk table"),
            entries: &[storage(0, true, c), storage(1, false, c)],
        });
        let records_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk records"),
            entries: &[
                storage(0, true, c),
                storage(1, false, c),
                storage(2, false, c),
            ],
        });
        let layouts = volumes::DrawLayouts::new(device);
        let (uv_grid_view, uv_grid_sampler) = create_uv_grid(device, queue);
        let texel = |label: &str, format: wgpu::TextureFormat| {
            view(&device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }))
        };
        // Zeroed: the reversed depth's far, no mesh anywhere.
        let no_scene_depth = texel("chunk no scene depth", DEPTH_FORMAT);
        let no_sky = texel("chunk no sky", wgpu::TextureFormat::R32Float);
        let probe_frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk probe frame"),
            size: std::mem::size_of::<ground::ProbeFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let probe_tiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk probe tiles"),
            size: (PROBE_TILES * std::mem::size_of::<[f32; 2]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The publish textured by the host's scene materials, where the
        // device has texture binding arrays (its pipelines are a form's).
        let scene = scene::SceneState::new(device);

        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        // The capacity within what the device binds: the largest per-slot
        // buffer is its mids (1 KiB), and the leaves are 8 bytes each.
        let limits = device.limits();
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_chunks = capacity
            .chunks
            .min((binding / 1024) as usize)
            .min((binding / (LEAVES_PER_SLOT * 8)) as usize)
            .max(1024);
        let slots = max_chunks.min(CHUNKS_START);
        let leaf_capacity = slots as u64 * LEAVES_PER_SLOT;
        let detail_max = capacity
            .detail_pages
            .min((binding / (DETAIL_WORDS * 4)) as usize)
            .max(64) as u64;
        let detail_capacity = detail_max.min(DETAIL_PAGES_START);
        let table_slots = table_entries(max_chunks.min(TABLE_SLOTS_START), binding);
        let queries = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| {
                (
                    device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("chunk draw"),
                        ty: wgpu::QueryType::Timestamp,
                        count: QUERIES * TIMING_RING as u32,
                    }),
                    buffer(
                        "chunk timestamps",
                        wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT * TIMING_RING,
                        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    ),
                )
            });
        let timing_slots = (0..if queries.is_some() { TIMING_RING } else { 0 })
            .map(|_| TimingSlot {
                buffer: buffer(
                    "chunk timestamps read",
                    u64::from(QUERIES) * 8,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
                frame: None,
                ready: None,
            })
            .collect();
        let mut drawn_set = drawn::DrawnSet::new(slots, table_slots);
        drawn_set.set_max_table_entries(
            ((binding / 32).next_power_of_two() as usize / 2).max(table_slots),
        );
        let chunk_table = buffer("chunk table", (table_slots * 32) as u64, s);
        let pool_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk pool"),
            entries: &[storage(0, false, c), storage(1, true, c)],
        });
        let shown = shown::ShownCounts::new(device);
        let base = {
            let layouts = [
                table_layout.clone(),
                records_layout.clone(),
                pool_layout.clone(),
                shown.layout().clone(),
            ];
            helio_core::compile::Compiling::shared(
                device,
                (),
                "voxel world pipelines",
                move |device| BasePipelines::new(device, &layouts),
            )
        };
        // The pools' buffers are copied into larger ones when they grow.
        let g = s | wgpu::BufferUsages::COPY_SRC;
        queue.write_buffer(&chunk_table, 0, bytemuck::cast_slice(drawn_set.table()));
        Self {
            device: device.clone(),
            queue: queue.clone(),
            capacity,
            wide64,
            gen_layouts,
            layouts,
            pipelines: [const { None }; Form::COUNT],
            cross: [const { None }; Form::COUNT],
            ray_pipelines: Default::default(),
            rays_wanted: rays::RayKernels::NONE,
            ray_eye: buffer(
                "chunk ray eye",
                32,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            ray_cut: None,
            base,
            drawable: false,
            uv_grid_view,
            uv_grid_sampler,
            no_scene_depth,
            no_sky,
            probe_frame,
            probe_tiles,
            ground_changes: Vec::new(),
            occluder_changes: Vec::new(),
            occluder_refined: Vec::new(),
            lamp_changes: Vec::new(),
            occluder_ms: 0.0,
            ground_later: Vec::new(),
            sky_reach: None,
            lighting: LightingConfig::default(),
            sun_rest: SunRest::default(),
            sun_frame: 0,
            scene,
            sun_angular_radius: EARTH_SUN_ANGULAR_RADIUS,
            atmosphere_frame: None,
            last_groups: None,
            sun_occlusion: None,
            sun_pages: Default::default(),
            targets: None,
            rounds: 1,
            debug_pixel: None,
            tile_jobs: buffer(
                "chunk tile jobs",
                (TILE_BATCH * std::mem::size_of::<TileJob>()) as u64,
                s,
            ),
            tile_node_data: buffer("chunk tile nodes", 16, wgpu::BufferUsages::STORAGE),
            slope_lattice: buffer(
                "chunk slope lattices",
                TILE_BATCH as u64 * SLOPE_LATTICE * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            job_features: buffer(
                "chunk job features",
                CHUNK_BATCH as u64 * FEATURE_JOB_WORDS * 4,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            // Four words a tile, then the batch's tile count.
            tile_ranges: buffer(
                "chunk tile ranges",
                (TILE_BATCH * RANGE_WORDS * 4 + 4) as u64,
                s | wgpu::BufferUsages::COPY_SRC,
            ),
            chunk_jobs: buffer("chunk jobs", (CHUNK_BATCH * 32) as u64, s),
            column_masks: buffer(
                "chunk column masks",
                CHUNK_BATCH as u64 * CHUNK_COLUMNS * 8,
                wgpu::BufferUsages::STORAGE,
            ),
            chunk_meta: buffer("chunk meta", (slots * 48) as u64, g),
            mids: buffer("chunk mids", (slots * 64 * 16) as u64, g),
            mid_leaves: buffer("chunk mid leaves", (slots * 64 * 4) as u64, g),
            leaves: buffer("chunk leaves", leaf_capacity * 8, g),
            // Every page free: the stack's count, no overflow.
            leaf_alloc: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk leaf allocator"),
                contents: bytemuck::cast_slice(&[(leaf_capacity / LEAF_PAGE) as i32, 0]),
                usage: s | wgpu::BufferUsages::COPY_SRC,
            }),
            column_materials: buffer(
                "chunk column materials",
                CHUNK_BATCH as u64 * CHUNK_COLUMNS * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            leaf_materials: buffer("chunk leaf materials", leaf_capacity * 2, g),
            leaf_normals: buffer("chunk leaf normals", leaf_capacity * 2, g),
            mid_materials: buffer("chunk mid materials", (slots * 64 * 4) as u64, g),
            params: buffer(
                "chunk draw params",
                std::mem::size_of::<DrawParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            chunk_keys: buffer("chunk keys", (slots * 16) as u64, g),
            chunk_table,
            statics: buffer(
                "chunk statics",
                (slots * std::mem::size_of::<ChunkStatic>()) as u64,
                g,
            ),
            draw_list: buffer("chunk draw list", (slots * 4) as u64, g),
            drawn_slots: buffer("chunk drawn slots", (slots * 4) as u64, g),
            cull_state: buffer("chunk cull", CULL_BYTES, s | wgpu::BufferUsages::COPY_SRC),
            cull_bins: buffer("chunk cull bins", (slots * 4) as u64, g),
            seed_args: buffer("chunk seed draws", 32, s | wgpu::BufferUsages::INDIRECT),
            motions: buffer(
                "chunk volume motions",
                (volumes::MAX_VOLUMES * 64) as u64,
                s,
            ),
            queries,
            timing_slots,
            timing_now: None,
            timings: Vec::new(),
            counters: buffer("chunk counters", 1024, s | wgpu::BufferUsages::COPY_SRC),
            plain_colour: true,
            debug_mode: 0,
            counting: capacity.counters,
            pick_slots: (0..3)
                .map(|_| PickSlot {
                    buffer: buffer(
                        "chunk picks",
                        256 * MAX_PICKS as u64,
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    ),
                    requests: Vec::new(),
                    slot_keys: Vec::new(),
                    volume_tags: Vec::new(),
                    sink: None,
                    state: CopyState::Free,
                })
                .collect(),
            slot_keys: vec![[-1, 0, 0, 0]; slots],
            table_layout,
            table_changes: buffer("chunk table changes", 16 + 1024 * 48, s),
            uploads: helio_core::upload::FrameUploads::new(device, queue, "chunk uploads"),
            records: Vec::new(),
            record_at: FxHashMap::default(),
            records_layout,
            records_buffer: buffer("chunk records", (16 + 256 * RECORD_BYTES) as u64, s),
            refs_buffer: buffer("chunk brush refs", 4096, s),
            evictions_buffer: buffer("chunk evictions", 4096, s),
            baked_refs_buffer: buffer("chunk baked refs", 4096, s),
            free_pages: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk free pages"),
                contents: bytemuck::cast_slice(
                    &(0..(leaf_capacity / LEAF_PAGE) as u32).collect::<Vec<u32>>(),
                ),
                usage: g,
            }),
            leaf_pages: buffer("chunk leaf pages", slots as u64 * LEAF_PAGES * 4, g),
            job_results: buffer(
                "chunk job results",
                (CHUNK_BATCH * 16) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            slot_capacity: slots,
            max_chunks,
            leaf_capacity,
            leaf_max: max_chunks as u64 * LEAVES_PER_SLOT,
            leaf_growths: 0,
            pool_layout,
            // Made for the volumes' forms as they come.
            cell_materials: buffer("chunk cell materials", 16, wgpu::BufferUsages::STORAGE),
            // No leaf page has a detail page yet.
            detail_pages: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk detail pages"),
                contents: bytemuck::cast_slice(&vec![
                    u32::MAX;
                    (leaf_capacity / LEAF_PAGE * LEAF_DETAILS)
                        as usize
                ]),
                usage: g,
            }),
            detail_cells: buffer(
                "chunk detail cells",
                detail_capacity * DETAIL_WORDS * 4,
                s | wgpu::BufferUsages::COPY_SRC,
            ),
            detail_alloc: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk detail allocator"),
                contents: bytemuck::cast_slice(&[0, 0, 0, detail_capacity as i32]),
                usage: s | wgpu::BufferUsages::COPY_SRC,
            }),
            detail_free: buffer(
                "chunk detail free pages",
                detail_capacity * 4,
                s | wgpu::BufferUsages::COPY_SRC,
            ),
            slot_details: buffer("chunk slot details", slots as u64 * 4, g),
            detail_capacity,
            detail_max,
            detail_used_seen: 0,
            detail_overflow_seen: None,
            detail_starved: FxHashSet::default(),
            free_pages_seen: leaf_capacity / LEAF_PAGE,
            chunk_pages: 0.0,
            volumes: Vec::new(),
            primary: None,
            ground_placed: FxHashMap::default(),
            unplanned: Vec::new(),
            plan_sent: None,
            removed_drawn: Vec::new(),
            worker: residency::Worker::spawn(),
            planner_restarts: 0,
            terrain_tables: Vec::new(),
            gen_turns: GenTurns::default(),
            footprint_epoch: 0,
            planned: None,
            plan_made: (0, 0.0, 1.0),
            root_chunks: 0,
            roots_over: Default::default(),
            steady: true,
            frame_now: 0,
            fade_clock: 0,
            frame_seconds: drawn::FADE_SECONDS / 16.0,
            nodes: Default::default(),
            footprint_nodes: Default::default(),
            held: Default::default(),
            dropped: Vec::new(),
            free_slots: (0..slots as u32).rev().collect(),
            serial: 0,
            readbacks: std::collections::VecDeque::new(),
            readback_pool: helio_core::gpu_cache::ReadbackPool::new("chunk results"),
            gpu_cache: helio_core::gpu_cache::GpuCache::new(),
            shown,
            shown_unsent: None,
            drawn_set,
            memory: Default::default(),
            changed_nodes: Default::default(),
            slots_version: None,
            volume_slot_ranges: Vec::new(),
            pending: None,
            cost: GenCost::PRIOR,
            last_generated: (0, 0),
            motion_version: 0,
        }
    }

    fn read<T: Pod + Default>(&self, source: &wgpu::Buffer, count: usize) -> Vec<T> {
        let size = (count * std::mem::size_of::<T>()) as u64;
        if size == 0 {
            return Vec::new();
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        out
    }

    /// The slot pool doubled (up to its most): every per-slot buffer copied
    /// into one twice the size, the new slots free, the chunk table larger
    /// with it (rebuilt from its mirror). The copies are submitted at once,
    /// before the update records anything: writes queued since land in the
    /// new buffers, after them.
    fn grow_slots(&mut self) {
        // The pools are replaced: nothing bound over the old ones stays.
        self.gpu_cache.clear();
        let old = self.slot_capacity;
        let slots = (old * 2).min(self.max_chunks);
        let device = self.device.clone();
        let mut encoder = device.create_command_encoder(&Default::default());
        let per = |bytes: usize| (slots * bytes) as u64;
        let e = &mut encoder;
        self.chunk_meta = regrown(&device, e, &self.chunk_meta, "chunk meta", per(48));
        self.mids = regrown(&device, e, &self.mids, "chunk mids", per(64 * 16));
        self.mid_leaves = regrown(
            &device,
            e,
            &self.mid_leaves,
            "chunk mid leaves",
            per(64 * 4),
        );
        self.mid_materials = regrown(
            &device,
            e,
            &self.mid_materials,
            "chunk mid materials",
            per(64 * 4),
        );
        self.chunk_keys = regrown(&device, e, &self.chunk_keys, "chunk keys", per(16));
        self.statics = regrown(
            &device,
            e,
            &self.statics,
            "chunk statics",
            per(std::mem::size_of::<ChunkStatic>()),
        );
        self.draw_list = regrown(&device, e, &self.draw_list, "chunk draw list", per(4));
        self.drawn_slots = regrown(&device, e, &self.drawn_slots, "chunk drawn slots", per(4));
        self.cull_bins = regrown(&device, e, &self.cull_bins, "chunk cull bins", per(4));
        self.leaf_pages = regrown(
            &device,
            e,
            &self.leaf_pages,
            "chunk leaf pages",
            per(LEAF_PAGES as usize * 4),
        );
        self.slot_details = regrown(&device, e, &self.slot_details, "chunk slot details", per(4));
        self.queue.submit([encoder.finish()]);
        let limits = device.limits();
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        helio_core::cpu_scope!("VoxelChunks: grow chunk table");
        if self.drawn_set.grow(slots, table_entries(slots, binding)) {
            self.drawn_set.take_table_rebuilt();
            self.upload_chunk_table();
        }
        // The old free slots taken first.
        let mut free: Vec<u32> = (old as u32..slots as u32).rev().collect();
        free.append(&mut self.free_slots);
        self.free_slots = free;
        self.slot_keys.resize(slots, [-1, 0, 0, 0]);
        self.slots_version = None;
        self.slot_capacity = slots;
    }

    /// The leaf pool doubled (up to its most): leaves, their materials and
    /// normals and each page's detail page copied into buffers twice the
    /// size; the new pages go on the free stack under the old ones, and its
    /// count rises by them on the GPU (`chunk_pool.wgsl`: the GPU's count is
    /// ahead of any read back). Submitted at once, as `grow_slots`.
    fn grow_leaves(&mut self) {
        // The pools are replaced: nothing bound over the old ones stays.
        self.gpu_cache.clear();
        let old_pages = self.leaf_capacity / LEAF_PAGE;
        let leaves = (self.leaf_capacity * 2).min(self.leaf_max);
        let pages = leaves / LEAF_PAGE;
        let added = pages - old_pages;
        let device = self.device.clone();
        let mut encoder = device.create_command_encoder(&Default::default());
        let e = &mut encoder;
        self.leaves = regrown(&device, e, &self.leaves, "chunk leaves", leaves * 8);
        self.leaf_materials = regrown(
            &device,
            e,
            &self.leaf_materials,
            "chunk leaf materials",
            leaves * 2,
        );
        self.leaf_normals = regrown(
            &device,
            e,
            &self.leaf_normals,
            "chunk leaf normals",
            leaves * 2,
        );
        self.detail_pages = regrown(
            &device,
            e,
            &self.detail_pages,
            "chunk detail pages",
            pages * LEAF_DETAILS * 4,
        );
        self.queue.write_buffer(
            &self.detail_pages,
            old_pages * LEAF_DETAILS * 4,
            bytemuck::cast_slice(&vec![u32::MAX; (added * LEAF_DETAILS) as usize]),
        );
        // The stack: the new pages, then the old stack (its count's worth
        // valid) over them.
        let free = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk free pages"),
            size: pages * 4,
            usage: self.free_pages.usage(),
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &free,
            0,
            bytemuck::cast_slice(&(old_pages as u32..pages as u32).collect::<Vec<u32>>()),
        );
        encoder.copy_buffer_to_buffer(&self.free_pages, 0, &free, added * 4, old_pages * 4);
        let added_words = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chunk pool growth"),
            contents: bytemuck::bytes_of(&(added as i32)),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let group = self.gpu_cache.bind_group(
            &device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk pool"),
                layout: &self.pool_layout,
                entries: &[entry(0, &self.leaf_alloc), entry(1, &added_words)],
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.base().pool);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        self.free_pages = free;
        self.free_pages_seen += added;
        self.leaf_capacity = leaves;
        self.leaf_growths += 1;
    }

    /// The detail pool doubled (up to its most): its pages and the stack
    /// of those given back copied into buffers twice the size, the
    /// capacity raised and the overflow flag cleared before the frame's
    /// builds (`take_detail` in chunk_generate.wgsl).
    fn grow_details(&mut self, encoder: &mut helio_core::CommandRecorder<'_>) {
        // The pools are replaced: nothing bound over the old ones stays.
        self.gpu_cache.clear();
        let capacity = (self.detail_capacity * 2).min(self.detail_max);
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label: &str, size: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let cells = buffer("chunk detail cells", capacity * DETAIL_WORDS * 4);
        let free = buffer("chunk detail free pages", capacity * 4);
        encoder.copy_buffer_to_buffer(
            &self.detail_cells,
            0,
            &cells,
            0,
            self.detail_capacity * DETAIL_WORDS * 4,
        );
        encoder.copy_buffer_to_buffer(&self.detail_free, 0, &free, 0, self.detail_capacity * 4);
        self.uploads
            .write(encoder, &self.detail_alloc, 4, bytemuck::bytes_of(&0i32));
        self.uploads.write(
            encoder,
            &self.detail_alloc,
            12,
            bytemuck::bytes_of(&(capacity as i32)),
        );
        self.detail_cells = cells;
        self.detail_free = free;
        self.detail_capacity = capacity;
    }

    fn upload_chunk_table(&mut self) {
        self.gpu_cache.clear();
        self.chunk_table = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk table"),
            size: (self.drawn_set.table().len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &self.chunk_table,
            0,
            bytemuck::cast_slice(self.drawn_set.table()),
        );
    }

    fn sync_chunk_table_capacity(&mut self) {
        if self.drawn_set.take_table_rebuilt() {
            self.upload_chunk_table();
        } else if self.drawn_set.needs_table_growth() {
            let limits = self.device.limits();
            let binding = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            let max_entries = ((binding / 32).next_power_of_two() as usize / 2).max(1);
            if self.drawn_set.grow_table(max_entries) {
                self.drawn_set.take_table_rebuilt();
                self.upload_chunk_table();
            }
        }
    }

    /// A generated node's chunk is resident in `slot`.
    fn insert_resident(&mut self, key: NodeKey, resident: Resident) -> Option<Resident> {
        let old = self.nodes.insert(key, resident);
        if old.is_none() {
            *self.held.entry(key.volume).or_default() += 1;
            self.footprint_nodes
                .entry(key.footprint())
                .or_default()
                .push(key.cz);
        }
        old
    }

    fn remove_resident(&mut self, key: NodeKey) -> Option<Resident> {
        let old = self.nodes.remove(&key)?;
        if let Some(n) = self.held.get_mut(&key.volume) {
            *n -= 1;
        }
        if let Some(list) = self.footprint_nodes.get_mut(&key.footprint()) {
            list.retain(|&cz| cz != key.cz);
            if list.is_empty() {
                self.footprint_nodes.remove(&key.footprint());
            }
        }
        Some(old)
    }

    /// Jobs generating nodes `czs` of `fp` into `batch` (one footprint job,
    /// a chunk job each); their old chunks to `evictions`. How many fit.
    #[expect(clippy::too_many_arguments)]
    fn queue_footprint(
        &mut self,
        vol: &mut volumes::Volume,
        fp: Footprint,
        czs: &[i32],
        regions: &region_keys::RegionKeys,
        batch: &mut GenBatch,
        readback: &mut Readback,
        evictions: &mut Vec<u32>,
        stats: &mut UpdateStats,
    ) -> usize {
        if batch.footprints() >= TILE_BATCH || czs.is_empty() {
            return 0;
        }
        let room = CHUNK_BATCH
            .saturating_sub(batch.chunk_jobs.len())
            .min(czs.len());
        if self.free_slots.len() < room {
            stats.out_of_slots = true;
        }
        let n = room.min(self.free_slots.len());
        if n == 0 {
            return 0;
        }
        let grid = vol.grid;
        let (i, j) = fp.span_half(&grid);
        let edits = vol.edits.clone();
        let baked = edits.bricks.holds(&fp);
        // Each chunk's brushes (from those over the footprint:
        // `BrushIndex`); at `DETAIL_LEVELS` each takes a `cell_materials`
        // slot of the batch's (its leaves get per-voxel materials): the
        // chunks up to the first the batch has no slot for.
        let near = edits.brushes_near(fp.face, i, j, fp.level);
        let mut details = batch.details as usize;
        let mut chunks = Vec::with_capacity(n);
        for &cz in &czs[..n] {
            // Large brushes apply below their bake level (baked cells hold
            // them from it up: `planet::bake_level`).
            let refs: Vec<u32> = near
                .iter()
                .copied()
                .filter(|&b| {
                    let fb = &edits.faces[b as usize];
                    brush_meets(fb, fp.face, fp.level, i, j, span_half(&grid, fp.level, cz))
                        && ((b as usize) >= edits.large_faces
                            || fp.level < crate::planet::bake_level(fb))
                })
                .collect();
            let detailed = grid.is_smooth() || fp.level < DETAIL_LEVELS;
            if detailed && details + batch.details_kept >= DETAIL_JOBS {
                break;
            }
            details += usize::from(detailed);
            chunks.push((cz, refs, detailed));
        }
        if chunks.is_empty() {
            return 0;
        }
        // The terrain's regions over the footprint (its streams), resident
        // while its tiles and chunks generate (made off the frame: the
        // footprint waits for them).
        if !vol.regions.reserve(regions, self.frame_now) {
            return 0;
        }
        // A footprint to compute keeps its candidate blocks this frame.
        if vol.has_features
            && !vol.pool.slots.contains_key(&fp)
            && !vol.blocks.reserve(&vol.features, fp, self.frame_now)
        {
            return 0;
        }
        let Some((pool_slot, cached)) = vol.pool.take(fp, self.frame_now) else {
            return 0;
        };
        if !cached {
            vol.pool_measured[pool_slot as usize] = None;
        }
        let job = TileJob {
            face: u32::from(fp.face),
            level: fp.level,
            cx: fp.cx,
            cy: fp.cy,
            slot: pool_slot,
            _pad: [0; 3],
        };
        // A footprint already in this batch is in the pool by now (its
        // columns are computed before any chunk reads them).
        if cached {
            // Measured when it was computed; the planner may not know it.
            if let Some(quarters) = vol.pool_measured[pool_slot as usize] {
                vol.events.push(residency::Event::Measured(fp, quarters));
            }
        }
        let index = match batch
            .computed
            .iter()
            .position(|t| t.slot == pool_slot)
            .map(|n| n as u32)
            .or_else(|| {
                batch
                    .cached
                    .iter()
                    .position(|t| t.slot == pool_slot)
                    .map(|n| n as u32 | CACHED)
            }) {
            Some(index) => index,
            None if cached => {
                batch.cached.push(job);
                stats.cached_footprints += 1;
                (batch.cached.len() as u32 - 1) | CACHED
            }
            None => {
                batch.computed.push(job);
                readback.footprints.push(fp);
                stats.generated_footprints += 1;
                batch.computed.len() as u32 - 1
            }
        };
        let queued = chunks.len();
        for (cz, refs, detailed) in chunks {
            let detail = if detailed {
                batch.details += 1;
                batch.details - 1
            } else {
                u32::MAX
            };
            let key = fp.node(cz);
            let slot = self.free_slots.pop().unwrap();
            self.serial += 1;
            let first = batch.refs.len() as u32;
            let large = refs
                .iter()
                .filter(|&&b| (b as usize) < edits.large_faces)
                .count() as u32;
            batch.refs.extend_from_slice(&refs);
            let baked = if baked {
                let bricks = Form::of(&grid).bricks() as i32;
                batch.baked_table(
                    &mut vol.brick_cache,
                    self.frame_now,
                    &edits.baked,
                    fp,
                    cz,
                    bricks,
                )
            } else {
                u32::MAX
            };
            let under_edits = !refs.is_empty() || baked != u32::MAX;
            stats.generated_edited += usize::from(under_edits);
            batch.chunk_jobs.push(ChunkJob {
                tile: index,
                cz,
                slot,
                brushes: first,
                brush_count: batch.refs.len() as u32 - first,
                large,
                baked,
                detail,
            });
            // Layers not read back yet: the whole chunk.
            let record = chunk_static(&grid, fp, cz, slot, (0.0, 64.0), 32.0);
            self.write_record(slot, &record, key.table_key());
            self.slot_keys[slot as usize] = key.table_key();
            readback.chunks.push((key, slot, self.serial));
            let shown = self.drawn_set.holds(key);
            if let Some(old) = self.insert_resident(
                key,
                Resident {
                    slot,
                    serial: self.serial,
                    z: None,
                    shown,
                    flags: 0,
                },
            ) {
                evictions.push(old.slot);
            }
            stats.shown_chunks += usize::from(shown);
            self.changed_nodes.insert(key);
            vol.events.push(residency::Event::Generated(key));
        }
        stats.generated_chunks += queued;
        queued
    }

    /// Follow `planet`'s edits in volume `id` (its recipe unchanged):
    /// resident nodes under brushes that came or went are generated again
    /// in the next update; under baked edits that changed (a seal's coarser
    /// levels), within the budget. Edits the change log cannot bridge
    /// (another history, or one past the changes it keeps) regenerate the
    /// volume's resident nodes in place ([`Self::resync_edits`]):
    /// [`EditSync::Resynced`]. None when there is no such volume, or its
    /// blocks took their first shape that is no cube, or lost the last
    /// (another form's pipelines draw it: to be added again).
    pub fn sync_edits(&mut self, id: VolumeId, planet: &Planet) -> Option<EditSync> {
        let mut vol = self.take_volume(id.0)?;
        if vol.grid.is_shaped() != planet.grid().is_shaped() {
            self.put_volume(vol);
            return None;
        }
        if vol.shapes != *planet.shapes() {
            vol.shapes = planet.shapes().clone();
            let at = std::mem::offset_of!(crate::engine::ChunkMaterials, shapes);
            let shapes = vol.shapes.packed();
            self.queue
                .write_buffer(&vol.materials, at as u64, bytemuck::bytes_of(&shapes));
        }
        self.follow_dunes(&mut vol, planet);
        let sync = self.sync_volume_edits(&mut vol, planet);
        self.put_volume(vol);
        Some(sync)
    }

    fn sync_volume_edits(&mut self, vol: &mut volumes::Volume, planet: &Planet) -> EditSync {
        let edits = planet.edits();
        let state = EditState::of(edits);
        if state == vol.edit_state {
            return EditSync::Followed;
        }
        let Some(changes) = edits.baked_changes_since(vol.edit_state.sealed) else {
            self.resync_edits(vol, planet, state);
            return EditSync::Resynced;
        };
        let columns: Vec<ColumnKey> = changes
            .restated
            .iter()
            .chain(&changes.world)
            .map(|c| c.key)
            .collect();
        // Where the bricks are: unchanged without seals, extended by a
        // seal's columns (bricks are only added), built again after an
        // unseal.
        let bricks = if state.sealed == vol.edit_state.sealed {
            vol.edits.bricks.clone()
        } else if state.sealed.sealed > vol.edit_state.sealed.sealed {
            std::sync::Arc::new(vol.edits.bricks.extended(
                planet.grid(),
                &edits.baked,
                columns.iter().copied(),
            ))
        } else {
            std::sync::Arc::new(classify::BrickIndex::new(
                planet.grid(),
                &edits.baked,
                vol.index,
            ))
        };
        let (view, extended) = edit_view(planet, vol.edits.version + 1, Some(&vol.edits), bricks);
        // Brushes in one list and not the other: past the lists' common
        // start (the old view's large faces, when the new one extends
        // them; a seal's own may match further).
        let start = if extended { vol.edits.large_faces } else { 0 };
        let same = start
            + vol
                .edits
                .faces
                .iter_from(start)
                .zip(view.faces.iter_from(start))
                .take_while(|(a, b)| a == b)
                .count();
        let mut count: FxHashMap<BrushWords, i32> = FxHashMap::default();
        for fb in vol.edits.faces.iter_from(same) {
            *count.entry(bytemuck::cast(*fb)).or_default() -= 1;
        }
        for fb in view.faces.iter_from(same) {
            *count.entry(bytemuck::cast(*fb)).or_default() += 1;
        }
        // Recent brushes sealed into the baked store left the list, not the
        // world (its coarser levels follow from the baked changes).
        let sealed = state
            .sealed
            .sealed
            .saturating_sub(vol.edit_state.sealed.sealed);
        let sealed_faces: usize = vol.edits.recent_counts.iter().take(sealed).sum();
        let large = vol.edits.large_faces;
        for fb in vol.edits.faces.iter_from(large).take(sealed_faces) {
            if let Some(n) = count.get_mut(&bytemuck::cast::<FaceBrush, BrushWords>(*fb)) {
                if *n < 0 {
                    *n += 1;
                }
            }
        }
        // Classify against the new edits (drawn uniform nodes a brush's
        // surface crosses).
        let old = std::mem::replace(&mut vol.edits, std::sync::Arc::new(view));
        for (words, n) in count {
            if n != 0 {
                self.mark_brush(vol, &bytemuck::cast(words));
            }
        }
        drop(old);
        // Restated bricks (a seal's, an undone seal's: the world is the
        // same): their nodes are generated again when the budget allows.
        // Changes of the world (a batch sealed at once, features) are marked
        // as brushes are.
        self.mark_columns(vol, &changes.world);
        let restated = changes
            .restated
            .iter()
            .flat_map(|c| column_footprints(&vol.grid, vol.index, c.key, c.bricks));
        for (fp, _) in restated {
            for cz in self.footprint_nodes.get(&fp).cloned().unwrap_or_default() {
                let key = fp.node(cz);
                if !vol.urgent.contains(&key) {
                    vol.stale.insert(key);
                }
            }
        }
        self.write_brushes(vol, same);
        vol.edits_unsent = Some(vol.edits.clone());
        vol.edit_state = state;
        vol.ceiling = planet.outer_radius() - planet.grid().radius() + CEILING_MARGIN;
        vol.floor = planet.inner_radius() - planet.grid().radius() - CEILING_MARGIN;
        vol.bounds = crate::volume::bounding_radius(planet);
        self.motion_version += 1;
        EditSync::Followed
    }

    /// Edits unrelated to the ones volume `vol` followed: what changed is
    /// unknown, so its every resident node is generated again in place
    /// (drawn ones keep showing their chunks until their new ones come, the
    /// others go), and its planner classifies
    /// every node again, drawing those edits made Mixed as they were until
    /// generated. The pools, residency and measured footprints stay.
    fn resync_edits(&mut self, vol: &mut volumes::Volume, planet: &Planet, state: EditState) {
        let grid = vol.grid;
        let volume = vol.index;
        let bricks = std::sync::Arc::new(classify::BrickIndex::new(
            &grid,
            &planet.edits().baked,
            volume,
        ));
        vol.edits = std::sync::Arc::new(edit_view(planet, vol.edits.version + 1, None, bricks).0);
        let resident: Vec<NodeKey> = self
            .nodes
            .keys()
            .filter(|k| k.volume == volume)
            .copied()
            .collect();
        self.mark_resident(vol, resident);
        // Every node of every level, as an edit marks those under it.
        let everywhere: std::sync::Arc<[residency::NodeBox]> = (0..grid.levels())
            .map(|level| residency::NodeBox {
                level,
                x: [i32::MIN, i32::MAX],
                y: [i32::MIN, i32::MAX],
                z: [i32::MIN, i32::MAX],
            })
            .collect();
        for &face in grid.faces() {
            vol.events
                .push(residency::Event::Edited(face, everywhere.clone()));
        }
        self.write_brushes(vol, 0);
        vol.edits_unsent = Some(vol.edits.clone());
        vol.edit_state = state;
        vol.ceiling = planet.outer_radius() - grid.radius() + CEILING_MARGIN;
        vol.floor = planet.inner_radius() - grid.radius() - CEILING_MARGIN;
        vol.bounds = crate::volume::bounding_radius(planet);
        self.motion_version += 1;
    }

    /// The brush buffer for `self.edits`: its faces from `from` on written
    /// in place, or a larger buffer when they outgrow it.
    fn write_brushes(&mut self, vol: &mut volumes::Volume, from: usize) {
        let faces = &vol.edits.faces;
        if faces.len() > vol.brush_capacity {
            (vol.brushes, vol.brush_capacity) = brush_buffer(&self.device, &self.queue, faces);
        } else {
            write_faces(&self.queue, &vol.brushes, faces, from);
        }
    }

    /// Nodes brush `fb` can change, at every level it applies at: resident
    /// ones in the cut are generated again (urgent), resident ones out of
    /// it are dropped (generated again if wanted). The planner finds the
    /// nodes it makes Mixed.
    fn mark_brush(&mut self, vol: &mut volumes::Volume, fb: &FaceBrush) {
        let (ci, cj, w) = (
            i64::from(fb.center[0]),
            i64::from(fb.center[1]),
            i64::from(fb.center[3]),
        );
        // Half base cells to footprints and node layers of a level, those
        // whose samples read the brush.
        let to = |half: i64, level: u32| {
            (half.div_euclid(2) >> level).div_euclid(i64::from(CHUNK)) as i32
        };
        let grid = vol.grid;
        let across = |lo: i64, hi: i64, level: u32| {
            let margin = 2 * grid.brush_margin(level);
            to(lo - margin, level)..=to(hi + margin, level)
        };
        let span = |level: u32| {
            (
                across(ci - w, ci + w, level),
                across(cj - w, cj + w, level),
                across(i64::from(fb.k_lo), i64::from(fb.k_hi), level),
            )
        };
        let levels = (0..vol.grid.levels()).take_while(|&l| fb.active(l)).count() as u32;
        let volume = vol.index;
        let inside = |k: &NodeKey| {
            let (x, y, z) = span(k.level);
            k.volume == volume
                && k.face == fb.face()
                && k.level < levels
                && x.contains(&k.cx)
                && y.contains(&k.cy)
                && z.contains(&k.cz)
        };
        let footprints: u64 = (0..levels)
            .map(|l| {
                let (x, y, _) = span(l);
                (x.end() - x.start() + 1) as u64 * (y.end() - y.start() + 1) as u64
            })
            .sum();
        // Nodes generated empty under it are the planner's to generate again.
        let boxes: std::sync::Arc<[residency::NodeBox]> = (0..levels)
            .map(|l| {
                let (x, y, z) = span(l);
                residency::NodeBox {
                    level: l,
                    x: [*x.start(), *x.end()],
                    y: [*y.start(), *y.end()],
                    z: [*z.start(), *z.end()],
                }
            })
            .collect();
        vol.events.push(residency::Event::Edited(fb.face(), boxes));
        let mut marked: Vec<NodeKey> = Vec::new();
        if footprints > self.footprint_nodes.len() as u64 {
            marked.extend(self.nodes.keys().filter(|k| inside(k)));
        } else {
            for level in 0..levels {
                let (xs, ys, zs) = span(level);
                for cx in xs {
                    for cy in ys.clone() {
                        let fp = Footprint {
                            volume,
                            face: fb.face(),
                            level,
                            cx,
                            cy,
                        };
                        for &cz in self.footprint_nodes.get(&fp).into_iter().flatten() {
                            if zs.contains(&cz) {
                                marked.push(fp.node(cz));
                            }
                        }
                    }
                }
            }
        }
        self.mark_resident(vol, marked);
    }

    /// Nodes a change of the world in the baked store touched (`columns`,
    /// with their bricks' heights), marked as [`Self::mark_brush`] marks a
    /// brush's: resident ones in the cut are
    /// generated again (urgent) and the rest dropped, and drawn uniform ones
    /// over the changed bricks become Mixed.
    fn mark_columns(
        &mut self,
        vol: &mut volumes::Volume,
        columns: &[crate::planet::ChangedColumn],
    ) {
        if columns.is_empty() {
            return;
        }
        // Each footprint's node layers holding changed bricks (a node's
        // layer is eight bricks).
        let mut spans: FxHashMap<Footprint, [i32; 2]> = FxHashMap::default();
        for c in columns {
            for (fp, [lo, hi]) in column_footprints(&vol.grid, vol.index, c.key, c.bricks) {
                let span = spans.entry(fp).or_insert([lo, hi]);
                *span = [span[0].min(lo), span[1].max(hi)];
            }
        }
        // Nodes generated empty there are the planner's to generate again.
        let mut faces: FxHashMap<u8, Vec<residency::NodeBox>> = FxHashMap::default();
        for (fp, &[lo, hi]) in &spans {
            faces.entry(fp.face).or_default().push(residency::NodeBox {
                level: fp.level,
                x: [fp.cx, fp.cx],
                y: [fp.cy, fp.cy],
                z: [lo, hi],
            });
        }
        for (face, boxes) in faces {
            vol.events
                .push(residency::Event::Edited(face, boxes.into()));
        }
        let marked: Vec<NodeKey> = spans
            .iter()
            .flat_map(|(fp, &[lo, hi])| {
                self.footprint_nodes
                    .get(fp)
                    .into_iter()
                    .flatten()
                    .filter(move |&&cz| (lo..=hi).contains(&cz))
                    .map(move |&cz| fp.node(cz))
            })
            .collect();
        self.mark_resident(vol, marked);
    }

    /// Resident nodes something changed under: generated again now when the
    /// cut draws them, else dropped (generated again if wanted).
    fn mark_resident(&mut self, vol: &mut volumes::Volume, nodes: Vec<NodeKey>) {
        for key in nodes {
            vol.stale.remove(&key);
            if self.drawn_set.in_cut(key) {
                vol.urgent.insert(key);
            } else if let Some(old) = self.remove_resident(key) {
                self.dropped.push(old.slot);
                vol.events.push(residency::Event::Stale(key));
            }
        }
    }

    /// A new planner after the last one's thread ended (it panicked), and
    /// every volume handed to it as new: its chunks go back to the pool, its
    /// nodes leave the cut and its footprints are measured again, as when a
    /// volume is removed and added (what the lost planner knew of them
    /// cannot be told to the new one event by event). The terrain streams in again from the
    /// eye; without this it kept the cut it had and never streamed again.
    fn restart_planner(&mut self) {
        self.planner_restarts += 1;
        log::warn!(
            "VOXEL warning: the residency planner is started again ({} of {MAX_PLANNER_RESTARTS}); the terrain streams in anew",
            self.planner_restarts
        );
        self.worker = residency::Worker::spawn();
        self.planned = None;
        self.plan_made = (0, 0.0, 1.0);
        self.root_chunks = 0;
        let volumes: Vec<u16> = self.volumes.iter().flatten().map(|v| v.index).collect();
        for index in volumes {
            let keys: Vec<NodeKey> = self
                .nodes
                .keys()
                .filter(|k| k.volume == index)
                .copied()
                .collect();
            for key in keys {
                if let Some(old) = self.remove_resident(key) {
                    self.dropped.push(old.slot);
                }
                self.changed_nodes.insert(key);
                self.detail_starved.remove(&key);
            }
            let drawn: Vec<NodeKey> = self.drawn_set.nodes_of(index);
            self.removed_drawn.extend(drawn);
            if let Some(vol) = self.volumes[usize::from(index)].as_mut() {
                vol.events.clear();
                vol.found_empty.clear();
                vol.plan = Default::default();
                vol.planned_for = None;
                vol.urgent.clear();
                vol.urgent_distance.clear();
                vol.stale.clear();
                vol.blown.clear();
                vol.edits_unsent = None;
                vol.pool = SlotPool::new(vol.pool.len());
                vol.pool_measured.iter_mut().for_each(|m| *m = None);
            }
            if !self.unplanned.contains(&index) {
                self.unplanned.push(index);
            }
        }
        self.motion_version += 1;
    }

    /// End the residency planner's thread as a panic in it would (tests of
    /// the world's recovery).
    #[doc(hidden)]
    pub fn fail_planner(&mut self) {
        self.worker = residency::Worker::gone();
    }

    /// How many times the planner was started again
    /// ([`Self::planner_stopped`] once it no longer is).
    pub fn planner_restarts(&self) -> u32 {
        self.planner_restarts
    }

    /// The next updates' frames are `seconds` long (a 64th of a second until
    /// said): what switches between levels fade by.
    pub fn set_frame_seconds(&mut self, seconds: f64) {
        self.frame_seconds = seconds;
    }

    /// One frame of residency for an eye at world point `eye` moving at
    /// `velocity` (world) and looking along `view`, recorded into `encoder`
    /// (submit it before the next update): take back finished generation
    /// results, plan every volume (each in its own frame,
    /// the eye's motion relative to it), evict, and generate a volume's
    /// most wanted nodes within the budget (volumes with work take turns,
    /// edits first). [`Self::draw`] then shows the plans' nodes.
    pub fn update(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        eye: DVec3,
        velocity: DVec3,
        view: Option<residency::View>,
        frame: u64,
        config: &ResidencyConfig,
    ) -> UpdateStats {
        // Nothing generates or draws until the volumes' pipelines are
        // compiled (they compile off the frame from when a volume comes).
        self.drawable = self.pipelines_ready();
        if !self.drawable {
            return UpdateStats::default();
        }
        self.claim_timing(frame);
        self.frame_now = frame;
        self.fade_clock += drawn::fade_ticks(self.frame_seconds);
        if self.worker.stopped() && self.planner_restarts < MAX_PLANNER_RESTARTS {
            self.restart_planner();
        }
        let mut stats = UpdateStats::default();
        // The primary volume follows the eye (`follow_eye`): in a new one,
        // foliage near the eye is placed again.
        let before = self.primary;
        self.follow_eye(eye);
        if before.is_some() && self.primary != before {
            let near = DVec3::splat(FOLIAGE_REACH);
            self.ground_changes.push([eye - near, eye + near]);
        }
        // The other volumes near the eye that moved change foliage's ground
        // where they were and are (`ground_probe_cross`).
        for vol in self.volumes.iter().flatten() {
            if Some(vol.index) == self.primary {
                continue;
            }
            let last = self.ground_placed.insert(vol.index, vol.transform);
            let Some(last) = last.filter(|t| *t != vol.transform) else {
                continue;
            };
            if let Some(r) = vol.bounds {
                if (vol.transform.position - eye).length() - r < FOLIAGE_REACH {
                    for t in [last, vol.transform] {
                        self.ground_changes
                            .push([t.position - DVec3::splat(r), t.position + DVec3::splat(r)]);
                    }
                }
            }
        }
        // Volumes the planner knows get changed settings and pixel angle.
        if self.plan_sent.is_some_and(|sent| sent != config.plan) {
            for (index, vol) in self.volumes.iter().enumerate() {
                let index = index as u16;
                if vol.is_some() && !self.unplanned.contains(&index) {
                    self.worker.set_config(index, config.plan);
                }
            }
        }
        self.plan_sent = Some(config.plan);
        // Volumes the planner does not know yet, with this update's settings.
        for index in std::mem::take(&mut self.unplanned) {
            if let Some(vol) = self.volumes[usize::from(index)].as_mut() {
                self.worker.add_volume(
                    index,
                    vol.grid,
                    vol.height_layers,
                    config.plan,
                    vol.edits.clone(),
                    vol.footprint_regions.clone(),
                );
                vol.edits_unsent = None;
            }
        }
        let mut evictions: Vec<u32> = std::mem::take(&mut self.dropped);

        let mut clock = std::time::Instant::now();
        let mut lap = |stats: &mut UpdateStats, i: usize| {
            stats.cpu_ms[i] = clock.elapsed().as_secs_f64() * 1e3;
            clock = std::time::Instant::now();
        };
        // 1. Finished generation results: measured footprints, occupancy.
        let results_scope = helio_core::CpuScope::new("VoxelChunks: results");
        while self
            .readbacks
            .front()
            .is_some_and(|r| r.ready.load(std::sync::atomic::Ordering::Acquire))
        {
            let r = self.readbacks.pop_front().unwrap();
            {
                let data = r.buffer.slice(..).get_mapped_range().unwrap();
                let words: &[i32] = bytemuck::cast_slice(&data);
                for (n, fp) in r.footprints.iter().enumerate() {
                    // By quarter: a quarter past a face's edge measured nothing.
                    let quarters: [Option<Ranges>; 4] = std::array::from_fn(|q| {
                        let w = &words[n * RANGE_WORDS + q * 4..n * RANGE_WORDS + q * 4 + 4];
                        (w[0] <= w[1]).then_some(Ranges(w[0], w[1]))
                    });
                    let Some(vol) = self.volumes[usize::from(fp.volume)].as_mut() else {
                        continue;
                    };
                    if quarters.iter().any(Option::is_some) {
                        vol.events.push(residency::Event::Measured(*fp, quarters));
                        if let Some(&slot) = vol.pool.slots.get(fp) {
                            vol.pool_measured[slot as usize] = Some(quarters);
                        }
                    }
                }
                let base = r.footprints.len() * RANGE_WORDS;
                for (n, &(key, _, serial)) in r.chunks.iter().enumerate() {
                    let w = &words[base + n * 4..base + n * 4 + 4];
                    if self.nodes.get(&key).is_none_or(|c| c.serial != serial) {
                        continue;
                    }
                    let Some(mut vol) = self.take_volume(key.volume) else {
                        continue;
                    };
                    self.changed_nodes.insert(key);
                    if w[3] & 16 != 0 {
                        stats.out_of_details = true;
                    }
                    // A smooth chunk is nothing without its leaves' samples.
                    if w[3] & 8 != 0 || vol.grid.is_smooth() && w[3] & 16 != 0 {
                        // Not stored: wanted again once pages free up.
                        stats.out_of_leaves |= w[3] & 8 != 0;
                        evictions.push(self.remove_resident(key).unwrap().slot);
                        vol.events.push(residency::Event::Stale(key));
                    } else if w[3] & 2 != 0 {
                        // Nothing to draw. (A chunk solid throughout stays:
                        // its faces are the surface where it lies on a
                        // chunk boundary.)
                        let old = self.remove_resident(key).unwrap();
                        evictions.push(old.slot);
                        vol.events.push(residency::Event::Emptied(key));
                        vol.found_empty.insert(key);
                        stats.emptied_chunks += 1;
                    } else {
                        // Out of detail pages: its leaves' pairs show until
                        // the pool grows and it is built again.
                        if w[3] & 16 != 0 {
                            self.detail_starved.insert(key);
                        }
                        let c = self.nodes.get_mut(&key).unwrap();
                        c.z = Some((w[1], w[2]));
                        c.flags = w[3];
                        // Its box about its columns' mean top (its ground),
                        // else its occupied layers.
                        let surface = (w[3] as u32) >> 16;
                        let about = if surface == 0xffff {
                            (w[1] + w[2]) as f32 * 0.5
                        } else {
                            surface as f32 / 4.0
                        };
                        let record = chunk_static(
                            &vol.grid,
                            key.footprint(),
                            key.cz,
                            c.slot,
                            (w[1] as f32, w[2] as f32),
                            about,
                        );
                        let slot = c.slot;
                        self.write_record(slot, &record, self.slot_keys[slot as usize]);
                    }
                    self.put_volume(vol);
                }
                let at = base + r.chunks.len() * 4;
                if let Some(&free) = words
                    .get(at)
                    .filter(|_| r.leaf_growths == self.leaf_growths)
                {
                    self.free_pages_seen = free.max(0) as u64;
                    if r.slots >= MEASURED_SLOTS {
                        let pages = self.leaf_capacity / LEAF_PAGE;
                        let used = pages.saturating_sub(self.free_pages_seen);
                        self.chunk_pages = used as f64 / r.slots as f64;
                    }
                }
                if let [given, overflow, taken, capacity] =
                    words.get(at + 2..at + 6).unwrap_or_default()
                {
                    self.detail_used_seen = (*taken - *given).max(0) as u64;
                    if *overflow != 0 {
                        self.detail_overflow_seen = Some(*capacity as u64);
                    }
                }
            }
            r.buffer.unmap();
        }
        drop(results_scope);
        lap(&mut stats, 0);
        // 2. The latest plans (made on the worker from an eye a frame or two
        // old) and their evictions; then the next plans, with what slots
        // need freeing.
        let plans_scope = helio_core::CpuScope::new("VoxelChunks: plans and evictions");
        let (mut added, mut removed) = (Vec::new(), Vec::new());
        let mut evicted = Vec::new();
        if let Some(plans) = self.worker.poll() {
            self.planned = Some(plans.events_seen);
            self.plan_made = (plans.frame, plans.ms, plans.scale);
            self.root_chunks = plans.roots;
            self.steady = plans.steady;
            stats.planned = true;
            for planned in plans.volumes {
                // A volume removed since its plan was made: nothing of it.
                let Some(vol) = self.volumes[usize::from(planned.volume)].as_mut() else {
                    continue;
                };
                vol.plan = planned.plan;
                vol.found_empty.plan_came();
                vol.planned_for = Some(planned.made_for);
                evicted.extend(planned.evicted);
                added.append(&mut vol.plan.added);
                removed.append(&mut vol.plan.removed);
            }
        }
        // Removed volumes' nodes leave the cut.
        removed.append(&mut self.removed_drawn);
        stats.plan_age = frame.saturating_sub(self.plan_made.0);
        stats.plan_ms = self.plan_made.1;
        stats.scale = self.plan_made.2;
        for key in evicted {
            let Some(mut vol) = self.take_volume(key.volume) else {
                continue;
            };
            if let Some(old) = self.remove_resident(key) {
                evictions.push(old.slot);
                stats.evicted_unseen += usize::from(!old.shown);
                stats.evicted_chunks += 1;
            }
            vol.urgent.remove(&key);
            vol.stale.remove(&key);
            self.changed_nodes.insert(key);
            self.put_volume(vol);
        }
        // Slots and leaf pages kept free for a frame's generation and
        // more: short of either, its pool grows (doubling, up to its most);
        // at its most, the least recently visited nodes go.
        // Pages: an eighth of the pool, and two batches' at their average
        // (no more than half the pool).
        let reserve = |slots: usize| (slots / 8).max(2 * CHUNK_BATCH);
        let page_reserve = |leaves: u64| {
            let pages = leaves / LEAF_PAGE;
            (pages / 8)
                .max(2 * CHUNK_BATCH as u64 * LEAVES_PER_SLOT / LEAF_PAGE)
                .min(pages / 2)
        };
        drop(plans_scope);
        let grow_scope = helio_core::CpuScope::new("VoxelChunks: grow pools");
        let grow_clock = std::time::Instant::now();
        // At most one pool grows a frame: each allocates and submits, and
        // two in one frame make it a long one. What is kept free covers
        // the frame the other waits.
        let mut grew = false;
        if self.free_slots.len() + evictions.len() < reserve(self.slot_capacity)
            && self.slot_capacity < self.max_chunks
        {
            helio_core::cpu_scope!("VoxelChunks: grow slots");
            self.grow_slots();
            grew = true;
        }
        if !grew
            && self.free_pages_seen < page_reserve(self.leaf_capacity)
            && self.leaf_capacity < self.leaf_max
        {
            helio_core::cpu_scope!("VoxelChunks: grow leaves");
            self.grow_leaves();
            grew = true;
        }
        let mut changed_footprint_pool = false;
        for vol in self.volumes.iter_mut().flatten() {
            if vol.pool.pressed && vol.pool.len() < vol.pool_max {
                if !grew {
                    helio_core::cpu_scope!("VoxelChunks: grow footprints");
                    vol.grow_footprints(&self.device, &self.queue);
                    changed_footprint_pool = true;
                    grew = true;
                }
            } else if vol.pool.len() > vol.pool_max.min(FOOTPRINT_POOL_START)
                && !vol.wants_generation()
                && vol.urgent.is_empty()
                && vol.pool_idle.idle_for(vol.pool.last_used, grow_clock)
                    >= idle_shrink_after(vol.pool_bytes())
            {
                vol.shrink_footprints(&self.device);
                changed_footprint_pool = true;
            }
        }
        if changed_footprint_pool {
            self.gpu_cache.clear();
            self.footprint_epoch += 1;
        }
        stats.grow_ms = grow_clock.elapsed().as_secs_f64() * 1e3;
        drop(grow_scope);
        let jobs_scope = helio_core::CpuScope::new("VoxelChunks: plan jobs");
        // The chunks the volumes may hold in all: the pool's most, less what
        // a frame generates before the last one's evictions are back; and
        // what the most leaf pages hold at the pages chunks take.
        let mut budget = self.max_chunks - 2 * CHUNK_BATCH.min(self.max_chunks / 4);
        let most = (self.leaf_max / LEAF_PAGE) as f64 * 0.9;
        budget = budget.min((most / self.chunk_pages) as usize);
        // A smooth world's leaf pages each hold their samples' detail pages.
        let smooth = self.volumes.iter().flatten().any(|v| v.grid.is_smooth());
        if smooth {
            let most = self.detail_max as f64 * 0.9 / LEAF_DETAILS as f64;
            budget = budget.min((most / self.chunk_pages) as usize);
        }
        let now = std::time::Instant::now();
        (stats.chunk_budget, stats.root_chunks) = (budget, self.root_chunks);
        self.roots_over.check(self.root_chunks, budget, now);
        // The eye in each volume's frame, its view and its motion relative
        // to it.
        let mut unseen = self.volumes.iter().flatten().any(|v| !v.events.is_empty())
            || self.planned != Some(self.worker.events_sent())
            || !self.steady;
        let slot_keys = &self.slot_keys;
        let counted = self.shown.take(|slot| {
            let key = *slot_keys.get(slot)?;
            (key[0] >= 0).then(|| NodeKey::from_table_key(key).footprint())
        });
        stats.shown = counted
            .as_ref()
            .map(|c| (c.len(), c.iter().map(|(_, share)| share).sum()));
        self.shown_unsent = counted.or(self.shown_unsent.take());
        let shown = (!self.worker.busy())
            .then(|| self.shown_unsent.take())
            .flatten();
        let mut jobs = Vec::new();
        for vol in self.volumes.iter_mut().flatten() {
            let local_eye = vol.local_eye(eye);
            let local_view = view.map(|v| residency::View {
                forward: vol.transform.dir_to_local(v.forward),
                cos_half: v.cos_half,
            });
            // The eye's own velocity in the volume's frame, and the volume's
            // motion under it since the last update.
            let mut local_velocity = vol.transform.dir_to_local(velocity);
            if let Some((_, last, at)) = vol.last_local_eye {
                let dt = now.duration_since(at).as_secs_f64();
                if last != vol.transform && dt > 1e-4 {
                    local_velocity += (local_eye - last.to_local(eye)) / dt;
                }
            }
            vol.last_local_eye = Some((local_eye, vol.transform, now));
            unseen |= vol
                .planned_for
                .is_none_or(|p| p.eye != local_eye || p.view != local_view);
            // A planner that stopped for good (`restart_planner` gave up)
            // takes no more events: none are kept for it.
            if self.worker.stopped() {
                vol.events.clear();
            }
            if !self.worker.busy() {
                vol.found_empty.job_sent();
                jobs.push(residency::VolumeJob {
                    volume: vol.index,
                    eye: local_eye,
                    velocity: local_velocity,
                    view: local_view,
                    events: std::mem::take(&mut vol.events),
                    edits: vol.edits_unsent.take(),
                    shown: shown.as_ref().map(|shares| {
                        let ours = shares.iter().filter(|(fp, _)| fp.volume == vol.index);
                        ours.map(|(fp, _)| *fp).collect()
                    }),
                });
            }
        }
        if !jobs.is_empty() {
            self.worker.submit(frame, budget, jobs);
        }
        drop(jobs_scope);
        lap(&mut stats, 1);
        for vol in self.volumes.iter().flatten() {
            let plan = &vol.plan;
            stats.requests += plan.waiting;
            stats.coarse_share = stats.coarse_share.max(plan.coarse_share);
            if plan.worst_px > stats.worst_px {
                stats.worst_px = plan.worst_px;
                stats.worst = plan.worst;
            }
        }
        lap(&mut stats, 2);

        // A build found the detail pool full: at its present size it
        // doubles (up to its most); once it has grown since, the chunks
        // built short of pages are built again; full at its most, they
        // keep their leaves' pairs.
        // A smooth world's chunks all need theirs: it grows before it is full.
        if smooth
            && self.detail_overflow_seen.is_none()
            && self.detail_used_seen * 4 > self.detail_capacity * 3
            && self.detail_capacity < self.detail_max
        {
            self.detail_overflow_seen = Some(self.detail_capacity);
        }
        if let Some(full_at) = self.detail_overflow_seen.take() {
            helio_core::cpu_scope!("VoxelChunks: grow details");
            if full_at == self.detail_capacity && self.detail_capacity < self.detail_max {
                self.grow_details(encoder);
            }
            if full_at < self.detail_capacity {
                let starved: Vec<NodeKey> = self.detail_starved.drain().collect();
                for key in starved {
                    if let Some(vol) = self.volumes[usize::from(key.volume)].as_mut() {
                        if self.nodes.contains_key(&key) && !vol.urgent.contains(&key) {
                            vol.stale.insert(key);
                        }
                    }
                }
            } else {
                self.detail_starved.clear();
            }
        }

        // 3. Generate a volume's nodes: urgent edits first, then planned
        // work, prioritizing the primary volume while cycling fairly through
        // background volumes; a frame without work still runs evictions/packs
        // (with any volume's pipelines: they touch the shared pool only).
        let indices = self.volume_indices();
        let Some((generating, turns)) = pick_generating_volume(
            &indices,
            self.primary,
            self.gen_turns,
            |i| {
                self.volumes[usize::from(i)]
                    .as_ref()
                    .is_some_and(|v| !v.urgent.is_empty())
            },
            |i| {
                self.volumes[usize::from(i)]
                    .as_ref()
                    .is_some_and(volumes::Volume::wants_generation)
            },
        ) else {
            // No volume: evictions wait for one.
            self.dropped = evictions;
            lap(&mut stats, 3);
            return self.finish_update(encoder, stats, added, removed, unseen);
        };
        self.gen_turns = turns;
        let mut vol = self.take_volume(generating).unwrap();
        let grid = vol.grid;
        let local_eye = Eye::new(&grid, vol.local_eye(eye));
        let mut batch = GenBatch::default();
        let queue_scope = helio_core::CpuScope::new("VoxelChunks: generate: queue");
        let mut readback = Readback {
            buffer: self.readback_pool.get(&self.device, 16),
            ready: Default::default(),
            footprints: Vec::new(),
            chunks: Vec::new(),
            leaf_growths: self.leaf_growths,
            slots: 0,
        };
        // The frame's generation: `footprints_per_frame` footprints at most
        // and, with a time budget, the measured cost of their columns and
        // chunks within it (eight footprints at least).
        let cpt = self.cost.chunks_per_tile;
        let cost = config.generate_ms.map(|ms| (ms, self.cost.model()));
        let most = config.footprints_per_frame.min(TILE_BATCH);
        stats.budget = cost.map_or(most * 2, |(ms, (fixed, tile, chunk))| {
            (((ms - fixed).max(0.0) / (tile / cpt.max(1.0) + chunk)) as usize).max(8)
        });
        let full = |batch: &GenBatch| {
            let tiles = batch.computed.len();
            tiles >= most
                || batch.footprints() >= TILE_BATCH
                || batch.chunk_jobs.len() >= CHUNK_BATCH
                || cost.is_some_and(|(ms, (fixed, tile, chunk))| {
                    (tiles >= 8 || batch.chunk_jobs.len() >= 8)
                        && fixed + tiles as f64 * tile + batch.chunk_jobs.len() as f64 * chunk >= ms
                })
        };
        // Nodes edits changed: those drawn in view first, nearest first,
        // then the rest drawn, then the cut's ancestors. Each keeps showing
        // its old chunk until its new one is generated (never a coarse
        // ancestor in its place); drawn ones in view are generated this
        // frame past the budget, up to `EDITED_NOW`, so a small edit shows
        // the frame it is made. Then stale nodes.
        let local_view = view.map(|v| (vol.transform.dir_to_local(v.forward), v.cos_half));
        let in_view = |k: &NodeKey| {
            local_view.is_none_or(|(forward, cos_half)| {
                let offset = local_eye.toward(&grid, k.footprint(), k.layers());
                let length = offset.length();
                let size = grid.level_size(k.level) * f64::from(CHUNK) * 1.5;
                length < size || offset.dot(forward) > cos_half * length - size
            })
        };
        let mut edited: Vec<(NodeKey, u8, f64)> = Vec::with_capacity(vol.urgent.len());
        for k in vol.urgent.drain() {
            let distance = *vol
                .urgent_distance
                .entry(k)
                .or_insert_with(|| tile_distance(&grid, k.footprint(), k.layers(), &local_eye));
            let rank = if !self.drawn_set.holds(k) {
                2
            } else if in_view(&k) {
                0
            } else {
                1
            };
            edited.push((k, rank, distance));
        }
        edited.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)));
        let edited: Vec<(NodeKey, Option<u8>)> = edited
            .into_iter()
            .map(|(k, rank, _)| (k, Some(rank)))
            .chain(vol.stale.iter().map(|k| (*k, None)))
            .collect();
        let mut now = 0;
        let planned = if vol.plan.requests.is_empty() {
            0
        } else {
            PLANNED_NOW
        };
        batch.details_kept = PLANNED_DETAILS * usize::from(planned > 0);
        for (key, urgent) in edited {
            let forced = urgent == Some(0) && now < EDITED_NOW;
            let hard_full = batch.footprints() + planned >= TILE_BATCH
                || batch.chunk_jobs.len() + planned >= CHUNK_BATCH
                || stats.out_of_slots;
            if hard_full || (!forced && full(&batch)) {
                if urgent.is_some() {
                    vol.urgent.insert(key);
                    continue;
                }
                break;
            }
            vol.stale.remove(&key);
            let regions = vol.footprint_regions.keys(key.footprint());
            if self.queue_footprint(
                &mut vol,
                key.footprint(),
                &[key.cz],
                &regions,
                &mut batch,
                &mut readback,
                &mut evictions,
                &mut stats,
            ) == 0
            {
                if urgent.is_some() {
                    vol.urgent.insert(key);
                } else {
                    vol.stale.insert(key);
                }
            } else {
                now += usize::from(forced);
            }
        }
        batch.details_kept = 0;
        let for_edits = batch.footprints();
        let urgent = &vol.urgent;
        vol.urgent_distance.retain(|k, _| urgent.contains(k));
        // The plan's requests, a footprint's nodes together.
        let requests_scope = helio_core::CpuScope::new("VoxelChunks: generate: plan requests");
        let requests = std::mem::take(&mut vol.plan.requests);
        // The frame generates what it has room for (`PLANNED_NOW` of them at
        // least, whatever edits took) of those whose terrain regions are
        // resident. The regions of the others, and of the
        // footprints the next frames may reach, are asked for in the same
        // order (they are made off the frame).
        vol.regions.admit(self.frame_now);
        let regions = std::mem::take(&mut vol.plan.regions);
        let footprints = requests.chunk_by(residency::same_footprint);
        let mut room = true;
        for (wanted, keys) in footprints.zip(&regions).take(4 * most) {
            // Not those generated since that plan, found empty among them.
            let czs: Vec<i32> = wanted
                .iter()
                .filter(|k| !self.nodes.contains_key(k) && !vol.found_empty.contains(k))
                .map(|k| k.cz)
                .collect();
            if czs.is_empty() {
                continue;
            }
            let fp = wanted[0].footprint();
            room &= !full(&batch) || batch.footprints() < for_edits + planned;
            if !vol.regions.request(keys) || !room {
                continue;
            }
            // One that has to wait (for its candidate blocks) lets the next
            // ones go on.
            self.queue_footprint(
                &mut vol,
                fp,
                &czs,
                keys,
                &mut batch,
                &mut readback,
                &mut evictions,
                &mut stats,
            );
            // (Past the frame's candidate blocks, those that need none more.)
            room = !stats.out_of_slots;
        }
        (vol.plan.requests, vol.plan.regions) = (requests, regions);
        drop(requests_scope);
        self.queue_blown(
            &mut vol,
            full,
            &mut batch,
            &mut readback,
            &mut evictions,
            &mut stats,
        );
        let GenBatch {
            computed,
            cached,
            mut chunk_jobs,
            refs,
            baked_refs,
            ..
        } = batch;
        drop(queue_scope);
        let record_scope = helio_core::CpuScope::new("VoxelChunks: generate: record");
        // The batch's footprints: those it computes first (the kernels run
        // over them), then those it reads from the pool.
        let computed_count = computed.len();
        for job in &mut chunk_jobs {
            if job.tile & CACHED != 0 {
                job.tile = computed_count as u32 + (job.tile & !CACHED);
            }
        }
        let tile_jobs: Vec<TileJob> = computed.into_iter().chain(cached).collect();

        // GPU: blocks of evicted chunks back to their free lists, then the
        // tiles' columns, the chunks' columns and trees.
        let buffers_scope = helio_core::CpuScope::new("VoxelChunks: generate: job buffers");
        // Kept buffers, so that the generation's bind group is the last
        // frame's. The eviction's groups are whole: what is past the last
        // slot names none.
        let mut evicted = evictions.clone();
        evicted.resize(evicted.len().next_multiple_of(EVICT_GROUP), u32::MAX);
        for (buffer, label, words) in [
            (&mut self.refs_buffer, "chunk brush refs", &refs),
            (&mut self.evictions_buffer, "chunk evictions", &evicted),
            (&mut self.baked_refs_buffer, "chunk baked refs", &baked_refs),
        ] {
            if !words.is_empty() {
                make_room(&self.device, buffer, label, words.len() as u64 * 4);
                self.uploads
                    .write(encoder, buffer, 0, bytemuck::cast_slice(words));
            }
        }
        drop(buffers_scope);
        {
            helio_core::cpu_scope!("VoxelChunks: generate: brick cache upload");
            vol.brick_cache.upload(&self.device, &self.queue, encoder);
        }
        {
            helio_core::cpu_scope!("VoxelChunks: generate: regions flush");
            vol.regions.flush(&self.queue);
            vol.regions.send_asks();
        }
        let [footprints, columns, build] =
            generation::Stage::ALL.map(|stage| self.gen_group(&vol, stage));
        if !tile_jobs.is_empty() {
            self.uploads.write(
                encoder,
                &self.tile_jobs,
                0,
                bytemuck::cast_slice(&tile_jobs),
            );
            let empty: Vec<[i32; 4]> =
                vec![[i32::MAX, i32::MIN + 1, i32::MAX, i32::MIN + 1]; computed_count.max(1) * 4];
            self.uploads
                .write(encoder, &self.tile_ranges, 0, bytemuck::cast_slice(&empty));
            self.uploads.write(
                encoder,
                &self.tile_ranges,
                (TILE_BATCH * RANGE_WORDS * 4) as u64,
                bytemuck::bytes_of(&(computed_count as i32)),
            );
        }
        // The frame's candidate block jobs and its computed footprints'
        // block tables.
        let block_jobs = if vol.has_features {
            helio_core::cpu_scope!("VoxelChunks: generate: feature blocks");
            let computed = tile_jobs[..computed_count].iter().map(|t| Footprint {
                volume: vol.index,
                face: t.face as u8,
                level: t.level,
                cx: t.cx,
                cy: t.cy,
            });
            let (jobs, tiles, slots) = vol.blocks.take_batch(&vol.features, computed);
            let words = |at: usize| at as u64 * 4;
            if !jobs.is_empty() {
                self.uploads.write(
                    encoder,
                    &vol.feature_blocks,
                    words(candidates::JOBS_AT),
                    bytemuck::cast_slice(&jobs),
                );
            }
            if !tiles.is_empty() {
                self.uploads.write(
                    encoder,
                    &vol.feature_blocks,
                    words(candidates::TILES_AT),
                    bytemuck::cast_slice(&tiles),
                );
            }
            if !slots.is_empty() {
                self.uploads.write(
                    encoder,
                    &vol.feature_blocks,
                    words(candidates::SLOTS_AT),
                    bytemuck::cast_slice(&slots),
                );
            }
            jobs.len() as u32
        } else {
            0
        };
        if !chunk_jobs.is_empty() {
            self.uploads.write(
                encoder,
                &self.chunk_jobs,
                0,
                bytemuck::cast_slice(&chunk_jobs),
            );
            if vol.has_features {
                encoder.clear_buffer(
                    &self.job_features,
                    0,
                    Some(chunk_jobs.len() as u64 * FEATURE_JOB_WORDS * 4),
                );
            }
        }
        let brick_columns = Form::of(&vol.grid).bricks().pow(2);
        // A pass per kernel, each timed (`QUERIES`).
        let stamp = |begin: Option<u32>, end: u32| {
            self.queries
                .as_ref()
                .zip(self.timing_now)
                .map(|((set, _), ring)| {
                    let ring = ring as u32;
                    wgpu::ComputePassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: begin.map(|b| QUERIES * ring + b),
                        end_of_pass_write_index: Some(QUERIES * ring + end),
                    }
                })
        };
        let gen = vol.gen.clone();
        let gen = gen
            .ready()
            .expect("generation runs with its pipelines ready");
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk tile nodes"),
                timestamp_writes: stamp(Some(0), 8),
            });
            if !evicted.is_empty() {
                pass.set_bind_group(0, &build, &[]);
                pass.set_pipeline(&gen.evict);
                pass.dispatch_workgroups((evicted.len() / EVICT_GROUP) as u32, 1, 1);
            }
            if computed_count > 0 {
                pass.set_bind_group(0, &footprints, &[]);
                pass.set_pipeline(&gen.tile_nodes);
                pass.dispatch_workgroups(computed_count as u32, 1, 1);
                pass.set_pipeline(&gen.tile_slope_nodes);
                pass.dispatch_workgroups(computed_count as u32, 1, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk tile columns"),
                timestamp_writes: stamp(None, 9),
            });
            pass.set_bind_group(0, &footprints, &[]);
            if computed_count > 0 {
                pass.set_pipeline(&gen.tile_columns);
                pass.dispatch_workgroups(brick_columns, computed_count as u32, 1);
                pass.set_pipeline(&gen.tile_slope_heights);
                pass.dispatch_workgroups(
                    (SLOPE_LATTICE as u32).div_ceil(64),
                    computed_count as u32,
                    1,
                );
                pass.set_pipeline(&gen.tile_slopes);
                pass.dispatch_workgroups(
                    (SLOPE_STRIDE as u32).div_ceil(64),
                    computed_count as u32,
                    1,
                );
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk tile volumes"),
                timestamp_writes: stamp(None, 1),
            });
            pass.set_bind_group(0, &footprints, &[]);
            if computed_count > 0 {
                // The footprints' cave primitives, then each column's
                // volume extent (`docs/volumes.md`).
                pass.set_pipeline(&gen.tile_caves);
                pass.dispatch_workgroups(
                    (computed_count as u32).min(crate::engine::HALO_GROUPS),
                    1,
                    1,
                );
                pass.set_pipeline(&gen.tile_volumes);
                pass.dispatch_workgroups(brick_columns, computed_count as u32, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk tile features"),
                timestamp_writes: stamp(None, 10),
            });
            pass.set_bind_group(0, &footprints, &[]);
            if block_jobs > 0 {
                pass.set_pipeline(&gen.feature_block_quads);
                pass.dispatch_workgroups(block_jobs, 1, 1);
                pass.set_pipeline(&gen.feature_block_nodes);
                pass.dispatch_workgroups(
                    (4 * candidates::BLOCK_READS as u32).div_ceil(64),
                    block_jobs,
                    1,
                );
                pass.set_pipeline(&gen.feature_block_grounds);
                pass.dispatch_workgroups(block_jobs, 5, 1);
                pass.set_pipeline(&gen.feature_block_candidates);
                pass.dispatch_workgroups(block_jobs, 1, 1);
            }
            if computed_count > 0 && vol.has_features {
                pass.set_pipeline(&gen.tile_features);
                pass.dispatch_workgroups(
                    (vol.features.stride as u32).div_ceil(64).max(1),
                    computed_count as u32,
                    1,
                );
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk columns"),
                timestamp_writes: stamp(None, 5),
            });
            pass.set_bind_group(0, &columns, &[]);
            if !chunk_jobs.is_empty() {
                pass.set_pipeline(&gen.chunk_columns);
                pass.dispatch_workgroups(brick_columns, chunk_jobs.len() as u32, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk build"),
                timestamp_writes: stamp(None, 6),
            });
            // Detail jobs' leaf cells first (`chunk_cells_main`).
            if let Some(cells) = gen
                .chunk_cells
                .as_ref()
                .filter(|_| chunk_jobs.iter().any(|j| j.detail != u32::MAX))
            {
                pass.set_bind_group(0, &columns, &[]);
                pass.set_pipeline(cells);
                pass.dispatch_workgroups(64, chunk_jobs.len() as u32, 1);
            }
            if !chunk_jobs.is_empty() {
                pass.set_bind_group(0, &build, &[]);
                pass.set_pipeline(&gen.chunk_build);
                pass.dispatch_workgroups(chunk_jobs.len() as u32, 1, 1);
            }
        }
        self.put_volume(vol);
        // Results back: footprints' layers, each chunk's job result, the
        // free leaf pages.
        if !tile_jobs.is_empty() {
            let tiles = (computed_count * RANGE_WORDS * 4) as u64;
            let chunks = (chunk_jobs.len() * 16) as u64;
            readback.buffer = self.readback_pool.get(&self.device, tiles + chunks + 24);
            if tiles > 0 {
                encoder.copy_buffer_to_buffer(&self.tile_ranges, 0, &readback.buffer, 0, tiles);
            }
            if chunks > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.job_results,
                    0,
                    &readback.buffer,
                    tiles,
                    chunks,
                );
            }
            encoder.copy_buffer_to_buffer(&self.leaf_alloc, 0, &readback.buffer, tiles + chunks, 8);
            encoder.copy_buffer_to_buffer(
                &self.detail_alloc,
                0,
                &readback.buffer,
                tiles + chunks + 8,
                16,
            );
            readback.slots = self.slot_capacity - self.free_slots.len() - evictions.len();
            self.pending = Some(readback);
        }
        // Slots evicted now are reused from the next frame.
        self.free_slots.extend(evictions);
        drop(record_scope);
        lap(&mut stats, 3);
        self.finish_update(encoder, stats, added, removed, unseen)
    }

    /// The end of [`Self::update`]: this frame's drawn
    /// nodes and the table entries that changed, the ground changes, and
    /// what settling waits for.
    fn finish_update(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        mut stats: UpdateStats,
        added: Vec<(NodeKey, Kind)>,
        removed: Vec<NodeKey>,
        unseen: bool,
    ) -> UpdateStats {
        helio_core::cpu_scope!("VoxelChunks: finish update");
        let mut clock = std::time::Instant::now();
        let mut lap = |stats: &mut UpdateStats, i: usize| {
            stats.cpu_ms[i] = clock.elapsed().as_secs_f64() * 1e3;
            clock = std::time::Instant::now();
        };
        let now = self.fade_clock;
        // The nodes over those no longer drawn: a new node that is none of
        // them is finer than what was drawn there.
        let mut over_removed = FxHashSet::default();
        for &r in &removed {
            let Some(vol) = self.volumes[usize::from(r.volume)].as_ref() else {
                continue;
            };
            let mut k = r;
            while k.level + 1 < vol.grid.levels() {
                k = k.parent();
                if !over_removed.insert(k) {
                    break;
                }
            }
        }
        // 4. This frame's drawn nodes and the table entries that changed. The ground
        // under drawn nodes whose chunk changed (generated, dug) changes for foliage now
        // and again once a switch's fade ends; under nodes drawn finer than before, once
        // the fade ends (while it lasts the probe may meet either level). A node drawn
        // coarser in place of finer ones, or no longer drawn, does not change it: the
        // finer ground placed the foliage there, and placing it again against the coarser
        // would only make it flicker as a still view's cut breathes. Foliage is tiled on
        // the primary volume (the others near the eye change its ground where they move:
        // `update`).
        if let Some(primary) = self
            .primary
            .and_then(|p| self.volumes[usize::from(p)].as_ref())
        {
            let (grid, transform, volume) = (primary.grid, primary.transform, primary.index);
            let finer: FxHashSet<NodeKey> = added
                .iter()
                .map(|a| a.0)
                .filter(|k| k.volume == volume && !over_removed.contains(k))
                .collect();
            let drawn_set = &self.drawn_set;
            let changed: Vec<NodeKey> = self
                .changed_nodes
                .iter()
                .copied()
                .filter(|k| k.volume == volume && drawn_set.holds(*k) && !finer.contains(k))
                .collect();
            let due: Vec<NodeKey> = self
                .ground_later
                .iter()
                .filter(|(at, k)| *at <= now && k.volume == volume)
                .map(|(_, k)| *k)
                .collect();
            self.ground_later.retain(|(at, _)| *at > now);
            for key in changed.iter().chain(&due) {
                self.ground_changes
                    .push(world_box(node_box(&grid, *key), &transform));
            }
            self.ground_later.extend(
                changed
                    .iter()
                    .chain(&finer)
                    .map(|k| (now + drawn::FADE_TICKS + 1, *k)),
            );
            // A world nothing asks to draw keeps few: past a bound, the oldest go.
            if self.ground_changes.len() > GROUND_CHANGES {
                self.ground_changes
                    .drain(..self.ground_changes.len() - GROUND_CHANGES);
            }
        } else {
            self.ground_later.clear();
        }
        // The occluders: chunks generated or dug in place where drawn, and
        // chunks drawn finer than before (the cut refining: what the sun's
        // pages and the lamps' faces were traced through changed), of every
        // volume. A node drawn coarser in place of finer ones changes nothing
        // worth tracing again (a still view's cut breathes; the finer pages
        // stand).
        let occluders = std::time::Instant::now();
        let lamps = self.rays_wanted.contains(rays::RayKernel::ShadowFace);
        if self.sun_occlusion.is_some() || lamps {
            let (mut in_place, mut refined) = (Vec::new(), Vec::new());
            let added_keys: FxHashSet<NodeKey> = added.iter().map(|a| a.0).collect();
            let changed = self
                .changed_nodes
                .iter()
                .filter(|k| self.drawn_set.holds(**k) && !added_keys.contains(*k));
            for key in changed {
                if let Some(vol) = self.volumes[usize::from(key.volume)].as_ref() {
                    let side = f64::from(CHUNK) * f64::from(key.level).exp2();
                    let lo = f64::from(key.cz) * side;
                    in_place.push(sun_pages::ChangedBox {
                        volume: Some(key.volume),
                        corners: footprint_corners(&vol.grid, key.footprint(), [lo, lo + side]),
                        off: f64::INFINITY,
                    });
                }
            }
            // A refinement draws a footprint's children: the footprint once,
            // between the heights (base layers) they hold anything at.
            let mut finer: FxHashMap<Footprint, [f64; 2]> = FxHashMap::default();
            for k in added_keys.iter().filter(|k| !over_removed.contains(*k)) {
                let levels = self.volumes[usize::from(k.volume)]
                    .as_ref()
                    .map_or(0, |v| v.grid.levels());
                let (lo, hi) = self.nodes.get(k).and_then(|c| c.z).unwrap_or((0, CHUNK));
                let layer = f64::from(k.level).exp2();
                let z = [lo, hi].map(|z| f64::from(k.cz * CHUNK + z) * layer);
                let up = if k.level + 1 < levels {
                    k.parent().footprint()
                } else {
                    k.footprint()
                };
                let held = finer.entry(up).or_insert(z);
                *held = [held[0].min(z[0]), held[1].max(z[1])];
            }
            for (fp, [lo, hi]) in finer {
                if let Some(vol) = self.volumes[usize::from(fp.volume)].as_ref() {
                    // A face moves by its cell at most, but where a forest's
                    // canopy becomes its trees: what was drawn before lies
                    // as far past those heights.
                    let canopy = vol.features.canopy_refined(fp.level);
                    let cells = f64::from(fp.level).exp2();
                    let off = cells.max(f64::from(canopy));
                    let (lo, hi) = (lo - off, hi + off);
                    refined.push(sun_pages::ChangedBox {
                        volume: Some(fp.volume),
                        corners: footprint_corners(&vol.grid, fp, [lo, hi]),
                        off: off * vol.grid.voxel_size(),
                    });
                }
            }
            if lamps {
                for b in in_place.iter().chain(&refined) {
                    let volume = b.volume.and_then(|v| self.volumes[usize::from(v)].as_ref());
                    if let Some(vol) = volume {
                        self.lamp_changes
                            .push(b.corners.map(|p| vol.transform.to_world(p)));
                    }
                }
            }
            if self.sun_occlusion.is_some() {
                self.occluder_changes.append(&mut in_place);
                self.occluder_refined.append(&mut refined);
                for list in [&mut self.occluder_changes, &mut self.occluder_refined] {
                    if list.len() > OCCLUDER_CHANGES {
                        list.drain(..list.len() - OCCLUDER_CHANGES);
                    }
                }
            }
        }
        self.occluder_ms = occluders.elapsed().as_secs_f64() * 1e3;
        let nodes = &self.nodes;
        let chunk_of = |key: NodeKey| {
            nodes.get(&key).map(|c| drawn::NodeChunk {
                slot: c.slot,
                z: c.z
                    .map_or((0.0, 64.0), |(a, b)| (f64::from(a), f64::from(b))),
            })
        };
        // Uniform nodes show their volume's rock, or the material of the
        // brush that added them.
        for &(key, kind) in &added {
            if kind != Kind::Mixed {
                if let Some(vol) = self.volumes[usize::from(key.volume)].as_ref() {
                    let own = vol.rock.ready().expect("drawn once it is known").0;
                    let rock = vol.edits.added_material(key).map_or(own, |m| m as u8);
                    self.drawn_set.set_rock(key, rock);
                }
            }
        }
        self.drawn_set
            .update(&added, &removed, &self.changed_nodes, now, chunk_of);
        self.sync_chunk_table_capacity();
        for (key, _) in &added {
            if let Some(c) = self.nodes.get_mut(key) {
                stats.shown_chunks += usize::from(!c.shown);
                c.shown = true;
            }
        }
        self.changed_nodes.clear();
        lap(&mut stats, 4);
        // One upload of the changed entries, scattered on the GPU.
        let changes = self.drawn_set.take_changes();
        if !changes.is_empty() {
            let bytes = 16 + std::mem::size_of_val(&changes[..]) as u64;
            make_room(
                &self.device,
                &mut self.table_changes,
                "chunk table changes",
                bytes,
            );
            let head = [(changes.len() / 3) as i32, 0, 0, 0];
            self.uploads
                .write(encoder, &self.table_changes, 0, bytemuck::cast_slice(&head));
            self.uploads.write(
                encoder,
                &self.table_changes,
                16,
                bytemuck::cast_slice(&changes),
            );
            let group = self.gpu_cache.bind_group(
                &self.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk table"),
                    layout: &self.table_layout,
                    entries: &[entry(0, &self.table_changes), entry(1, &self.chunk_table)],
                },
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk table"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.base().table);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((changes.len() as u32 / 3).div_ceil(64), 1, 1);
        }
        lap(&mut stats, 5);
        stats.drawn_nodes = self.drawn_set.node_count();
        stats.fading_nodes = self.drawn_set.fading();
        self.last_generated = (stats.generated_footprints, stats.generated_chunks);
        // Settled: plans that saw every event want nothing more.
        let generated = stats.generated_chunks > 0;
        for vol in self.volumes.iter_mut().flatten() {
            let nodes = &self.nodes;
            vol.last_requests = vol
                .plan
                .requests
                .iter()
                .filter(|k| !nodes.contains_key(k))
                .count()
                + usize::from(unseen || !vol.events.is_empty() || generated);
        }
        stats.drawn_chunks = self.drawn_set.list.len();
        stats.detail_pages = (self.detail_used_seen, self.detail_capacity);
        let pages = self.leaf_capacity / LEAF_PAGE;
        stats.chunk_slots = self.slot_capacity;
        stats.leaf_pages = (pages.saturating_sub(self.free_pages_seen), pages);
        stats.resident_chunks = self.nodes.len();
        self.memory.saw(self.measure_memory());
        self.flush_records(encoder);
        self.uploads.flush();
        stats
    }

    /// Chunk `slot`'s frame `record` and key `key`, written with the
    /// frame's others ([`Self::flush_records`]; the last write of a slot
    /// wins).
    fn write_record(&mut self, slot: u32, record: &ChunkStatic, key: [i32; 4]) {
        let mut r = [[0i32; 4]; RECORD_VEC4S];
        r[0][0] = slot as i32;
        r[1..RECORD_VEC4S - 1].copy_from_slice(bytemuck::cast_slice(bytemuck::bytes_of(record)));
        r[RECORD_VEC4S - 1] = key;
        match self.record_at.entry(slot) {
            std::collections::hash_map::Entry::Occupied(at) => self.records[*at.get()] = r,
            std::collections::hash_map::Entry::Vacant(at) => {
                at.insert(self.records.len());
                self.records.push(r);
            }
        }
    }

    /// The frame's chunk records in one upload, scattered into `statics`
    /// and `chunk_keys` by one dispatch, as another engine's scatter uploads do (a
    /// write a chunk was a wgpu staging buffer a chunk: hundreds a frame
    /// while loading).
    fn flush_records(&mut self, encoder: &mut helio_core::CommandRecorder<'_>) {
        if self.records.is_empty() {
            return;
        }
        let count = self.records.len();
        let bytes = 16 + (count * RECORD_BYTES) as u64;
        make_room(
            &self.device,
            &mut self.records_buffer,
            "chunk records",
            bytes,
        );
        let head = [count as i32, 0, 0, 0];
        self.uploads.write(
            encoder,
            &self.records_buffer,
            0,
            bytemuck::cast_slice(&head),
        );
        self.uploads.write(
            encoder,
            &self.records_buffer,
            16,
            bytemuck::cast_slice(&self.records),
        );
        let group = self.gpu_cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk records"),
                layout: &self.records_layout,
                entries: &[
                    entry(0, &self.records_buffer),
                    entry(1, &self.statics),
                    entry(2, &self.chunk_keys),
                ],
            },
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chunk records"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.base().records);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(((count * (RECORD_VEC4S - 1)) as u32).div_ceil(64), 1, 1);
        drop(pass);
        self.records.clear();
        self.record_at.clear();
    }

    /// Copy the last draw's hits under `picks` (request id, view point
    /// 0..1 from the top left) for readback, at most [`Self::pick_room`] a
    /// frame; [`Self::submitted`] answers them into `answers`. Returns how
    /// many it took (the rest wait a frame).
    pub fn copy_picks(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        picks: &[(u64, [f32; 2])],
        answers: &std::sync::Arc<crate::engine::VolumeAnswers>,
    ) -> usize {
        if !self.drawable {
            return 0;
        }
        let Some(targets) = &self.targets else {
            return 0;
        };
        let size = targets.size;
        let volume_tags = self.volume_tags();
        let Some(slot) = self
            .pick_slots
            .iter_mut()
            .find(|s| matches!(s.state, CopyState::Free))
        else {
            return 0;
        };
        let requests = &picks[..picks.len().min(MAX_PICKS)];
        if requests.is_empty() {
            return 0;
        }
        for (n, (_, uv)) in requests.iter().enumerate() {
            let x = ((uv[0].clamp(0.0, 1.0) * size[0] as f32) as u32).min(size[0].max(1) - 1);
            let y = ((uv[1].clamp(0.0, 1.0) * size[1] as f32) as u32).min(size[1].max(1) - 1);
            for (texture, at) in [(&targets.visibility, 0), (&targets.distance, 16)] {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &slot.buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 256 * n as u64 + at,
                            // Metal copies nothing without one.
                            bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        slot.requests = requests.iter().map(|(id, _)| *id).collect();
        slot.slot_keys = self.slot_keys.clone();
        slot.volume_tags = volume_tags;
        slot.sink = Some(answers.clone());
        slot.state = CopyState::Copied;
        requests.len()
    }

    fn volume_tags(&self) -> Vec<Option<u64>> {
        self.volumes
            .iter()
            .map(|v| v.as_ref().map(|v| v.tag))
            .collect()
    }

    /// Whether picks are on their way back.
    pub fn picks_in_flight(&self) -> bool {
        self.pick_slots
            .iter()
            .any(|s| !matches!(s.state, CopyState::Free))
    }

    /// The hit of a pixel's visibility `(slot, cell)` and distance against
    /// snapshots of `slot_keys` and `volume_tags` captured when the readback
    /// was copied.
    fn resolve_pick_hit(
        slot_keys: &[[i32; 4]],
        volume_tags: &[Option<u64>],
        [slot, cell]: [u32; 2],
        t: f32,
    ) -> Option<crate::engine::PickHit> {
        let key = *slot_keys.get(slot as usize)?;
        if key[0] < 0 || !(t > 0.0) {
            return None;
        }
        let node = NodeKey::from_table_key(key);
        let volume = volume_tags
            .get(usize::from(node.volume))
            .copied()
            .flatten()?;
        let local = [cell & 63, (cell >> 6) & 63, (cell >> 12) & 63].map(|c| c as i32);
        let axis = (cell >> 18) & 3;
        // Visibility's side: 1 when the ray stepped down the axis.
        let down = (cell >> 20) & 1 == 1;
        Some(crate::engine::PickHit {
            volume,
            distance: f64::from(t),
            cell: crate::grid::Cell::new(
                node.face,
                key[1] * CHUNK + local[0],
                key[2] * CHUNK + local[1],
                key[3] * CHUNK + local[2],
            ),
            level: node.level,
            entered: Some(2 * axis + u32::from(!down)),
            material: (cell >> 21) & 127,
        })
    }

    pub fn submitted(&mut self) {
        // The sun's occlusion requests just copied: mapped.
        if let Some(o) = &mut self.sun_occlusion {
            o.pages.submitted();
        }
        self.gpu_cache.end_frame();
        self.uploads.end_frame();
        self.shown.submitted();
        // Picks: answer those mapped, map those just copied.
        for n in 0..self.pick_slots.len() {
            match &self.pick_slots[n].state {
                CopyState::Copied => {
                    let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let flag = ready.clone();
                    self.pick_slots[n]
                        .buffer
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |r| {
                            if r.is_ok() {
                                flag.store(true, std::sync::atomic::Ordering::Release);
                            }
                        });
                    self.pick_slots[n].state = CopyState::Mapping(ready);
                }
                CopyState::Mapping(ready) if ready.load(std::sync::atomic::Ordering::Acquire) => {
                    let results: Vec<crate::engine::PickResult> = {
                        let pick_slot = &self.pick_slots[n];
                        let data = pick_slot.buffer.slice(..).get_mapped_range().unwrap();
                        let words: &[u32] = bytemuck::cast_slice(&data);
                        pick_slot
                            .requests
                            .iter()
                            .enumerate()
                            .map(|(i, &id)| crate::engine::PickResult {
                                id,
                                hit: Self::resolve_pick_hit(
                                    &pick_slot.slot_keys,
                                    &pick_slot.volume_tags,
                                    [words[i * 64], words[i * 64 + 1]],
                                    f32::from_bits(words[i * 64 + 4]),
                                ),
                            })
                            .collect()
                    };
                    let slot = &mut self.pick_slots[n];
                    slot.buffer.unmap();
                    if let Some(sink) = slot.sink.take() {
                        for result in results {
                            sink.push(result);
                        }
                    }
                    slot.requests.clear();
                    slot.slot_keys.clear();
                    slot.volume_tags.clear();
                    slot.state = CopyState::Free;
                }
                _ => {}
            }
        }
        // Timestamps: map those just submitted, read those mapped.
        helio_core::cpu_scope!("VoxelChunks: timestamps and results");
        let period = f64::from(self.queue.get_timestamp_period()) / 1.0e6;
        for slot in &mut self.timing_slots {
            if let Some(ready) = &slot.ready {
                if !ready.load(std::sync::atomic::Ordering::Acquire) {
                    continue;
                }
                let (frame, tiles, chunks) = slot.frame.take().unwrap();
                {
                    let data = slot.buffer.slice(..).get_mapped_range().unwrap();
                    let t: &[u64] = bytemuck::cast_slice(&data);
                    let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * period;
                    let stages = [ms(t[0], t[10]), ms(t[10], t[5]), ms(t[5], t[6])];
                    let tile_stages = [
                        ms(t[0], t[8]),
                        ms(t[8], t[9]),
                        ms(t[9], t[1]),
                        ms(t[1], t[10]),
                    ];
                    let timing = FrameTimings {
                        frame,
                        draw: ms(t[2], t[4]),
                        seed: ms(t[2], t[3]),
                        shade: ms(t[4], t[7]),
                        occlusion: ms(t[12], t[13]),
                        denoise: ms(t[7], t[11]),
                        generate: ms(t[0], t[6]),
                        tiles,
                        chunks,
                        stages,
                        tile_stages,
                    };
                    // Footprints computed and chunks generated are measured
                    // apart: with the footprint pool a frame may generate
                    // chunks of footprints it does not compute.
                    let mix = |old: f64, new: f64| old * 0.9 + new * 0.1;
                    if tiles > 0 {
                        self.cost.tiles.add(tiles as f64, stages[0]);
                    }
                    if chunks > 0 {
                        self.cost.chunks.add(chunks as f64, stages[1] + stages[2]);
                    }
                    if tiles >= 8 {
                        self.cost.tile = mix(self.cost.tile, stages[0] / tiles as f64);
                        self.cost.chunks_per_tile =
                            mix(self.cost.chunks_per_tile, chunks as f64 / tiles as f64);
                    }
                    if chunks >= 8 {
                        self.cost.chunk =
                            mix(self.cost.chunk, (stages[1] + stages[2]) / chunks as f64);
                    }
                    self.timings.push(timing);
                }
                slot.buffer.unmap();
                slot.ready = None;
            } else if slot.frame.is_some() {
                let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let flag = ready.clone();
                slot.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        if r.is_ok() {
                            flag.store(true, std::sync::atomic::Ordering::Release);
                        }
                    });
                slot.ready = Some(ready);
            }
        }
        if let Some(r) = self.pending.take() {
            r.buffer.map_read(r.ready.clone());
            self.readbacks.push_back(r);
        }
    }

    /// Whether the residency has settled ([`Self::residency_settled`]) and
    /// the sun's occlusion pages with it: a whole round of the pixels'
    /// requests heard since then ([`ASK_ROUND`]), and none asked for left to
    /// trace (missing, over changed terrain, or traced through a coarser cut;
    /// [`SunPageStats::left`]) after the last frame's. Or the atlas is full,
    /// or [`PAGES_SETTLE_FRAMES`] went by since the residency settled: what
    /// it cannot finish never holds a host's wait. Shots and tests that wait
    /// for this see converged shadows.
    pub fn settled(&self) -> bool {
        self.drawable
            && self.residency_settled()
            && (self.lighting.sun_moving_coarseness == 0
                || !self
                    .sun_rest
                    .moved_within(SUN_REST_FRAMES + SUN_REST_ASK_FRAMES, self.sun_frame))
            && self.sun_occlusion.as_ref().is_none_or(|o| {
                // No pages drawn last frame: none to wait for.
                let Some(from) = o.round_from else {
                    return true;
                };
                let pages = o.pages.lock();
                let s = pages.stats();
                // The stats of a plan made for the settled residency (the
                // planner runs a frame or more behind): an earlier plan's
                // have not queued the coarse pages a settled cut retraces.
                (pages.stats_current() && s.left == 0 && pages.heard(from, ASK_ROUND))
                    || s.out_of_pages
                    || o.settled_since
                        .is_some_and(|f| o.drawn_frame + 1 >= f + PAGES_SETTLE_FRAMES)
            })
    }

    /// Whether the residency planner's thread ended (it panicked) and was
    /// not started again (`MAX_PLANNER_RESTARTS` times already): the cut
    /// drawn stays as it is and nothing streams any more, said once on
    /// stderr. A host shows it, or drops this world and makes another.
    pub fn planner_stopped(&self) -> bool {
        self.worker.stopped()
    }

    /// Whether nothing waits to be generated or read back, and no
    /// switch between levels is fading (fades move with drawn frames) or
    /// still to change foliage's ground.
    pub fn residency_settled(&self) -> bool {
        // Each volume's plan shown was made for its edits: what they changed
        // where the cut draws air (no node to mark) is planned.
        let volumes = self.volumes.iter().flatten().all(|v| {
            v.planned_for.is_some_and(|p| p.edits == v.edits.version)
                && v.last_requests == 0
                && v.urgent.is_empty()
                && v.stale.is_empty()
                && v.blown.is_empty()
        });
        volumes
            && self.unplanned.is_empty()
            && self.pending.is_none()
            && self.readbacks.is_empty()
            && self.drawn_set.fading() == 0
            && self.ground_later.is_empty()
    }

    /// Whether the last draw had the ground of volume `id` that is in view, if
    /// only at its coarsest.
    pub fn has_ground(&self, id: VolumeId) -> bool {
        self.drawable
            && self.volumes[usize::from(id.0)]
                .as_ref()
                .is_some_and(|v| v.plan.has_ground)
    }

    /// What keeps the world from settling ([`Self::settled`]'s terms), for
    /// diagnostics.
    pub fn settle_report(&self) -> String {
        let volumes: Vec<String> = self
            .volumes
            .iter()
            .flatten()
            .map(|v| {
                format!(
                    "volume {}: current {} requests {} (asked {} waiting {} held back {} events {}) urgent {} stale {} blown {}",
                    v.tag,
                    v.planned_for.is_some_and(|p| p.edits == v.edits.version),
                    v.last_requests,
                    v.plan.requests.len(),
                    v.plan.waiting,
                    v.plan.held_back,
                    v.events.len(),
                    v.urgent.len(),
                    v.stale.len(),
                    !v.blown.is_empty(),
                )
            })
            .collect();
        let pages = self.sun_occlusion.as_ref().map_or_else(
            || "none".to_owned(),
            |o| {
                let pages = o.pages.lock();
                format!(
                    "left {} round heard {}",
                    pages.stats().left,
                    o.round_from.is_none_or(|f| pages.heard(f, ASK_ROUND)),
                )
            },
        );
        format!(
            "drawable {}; steady {} scale {:?} planned {}; {}; unplanned {} pending {} readbacks {} fading {} ground {}; sun pages {pages}",
            self.drawable,
            self.steady,
            self.plan_made.2,
            self.planned == Some(self.worker.events_sent()),
            volumes.join("; "),
            self.unplanned.len(),
            self.pending.is_some(),
            self.readbacks.len(),
            self.drawn_set.fading(),
            self.ground_later.len(),
        )
    }

    /// Node and occupied layers of the chunk in `slot`.
    pub fn chunk_at(&self, slot: u32) -> Option<(NodeKey, Option<(i32, i32)>)> {
        self.nodes
            .iter()
            .find(|(_, c)| c.slot == slot)
            .map(|(k, c)| (*k, c.z))
    }

    /// Resident chunks of volume `volume` over base column (`face`, `i`,
    /// `j`): node, occupied layers, drawn.
    pub fn chunks_over(
        &self,
        volume: VolumeId,
        face: u8,
        i: i32,
        j: i32,
    ) -> Vec<(NodeKey, Option<(i32, i32)>, bool)> {
        let mut out: Vec<_> = self
            .nodes
            .iter()
            .filter(|(k, _)| {
                k.volume == volume.0
                    && k.face == face
                    && (i >> k.level).div_euclid(CHUNK) == k.cx
                    && (j >> k.level).div_euclid(CHUNK) == k.cy
            })
            .map(|(k, c)| (*k, c.z, self.drawn_set.contains(c.slot)))
            .collect();
        out.sort_by_key(|c| (c.0.level, c.0.cz));
        out
    }

    /// `node`'s drawn state (diagnostics, `DrawnSet::describe`).
    pub fn describe_drawn(&self, node: NodeKey) -> (bool, Option<i32>, Option<(u64, bool, bool)>) {
        self.drawn_set.describe(node)
    }

    /// Whether draws write the plain colour target ([`Targets::colour`]).
    pub fn set_plain_colour(&mut self, on: bool) {
        self.plain_colour = on;
    }

    /// The renderer-wide debug mode for this voxel world.
    pub fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode & 0xff;
    }

    /// Repeats of the primary trace a draw (1: none; timing the trace).
    pub fn set_trace_rounds(&mut self, rounds: u32) {
        self.rounds = rounds.max(1);
    }

    /// The pixel whose boxes a counting build records (`pixel_trace`).
    pub fn set_debug_pixel(&mut self, pixel: Option<[u32; 2]>) {
        self.debug_pixel = pixel;
    }

    /// Chunks drawn by the last [`Self::update`].
    pub fn chunk_count(&self) -> usize {
        self.drawn_set.list.len()
    }

    /// Bytes of the resident trees: leaves with their two material bytes, and
    /// per resident chunk its mid nodes (masks, first leaf, material) and
    /// root (reads the leaf allocator back).
    pub fn resident_bytes(&self) -> u64 {
        let alloc: Vec<[i32; 2]> = self.read(&self.leaf_alloc, 1);
        let chunks = self.nodes.len();
        let leaves =
            (self.leaf_capacity / LEAF_PAGE).saturating_sub(alloc[0][0].max(0) as u64) * LEAF_PAGE;
        leaves * 10 + chunks as u64 * (64 * 24 + 48 + LEAF_PAGES * 4)
    }

    /// Every pixel's hit in the last [`Self::draw`], row by row (waits for
    /// the GPU: tests and diagnostics).
    pub fn read_hits(&self) -> Vec<Option<crate::engine::PickHit>> {
        let Some(targets) = &self.targets else {
            return Vec::new();
        };
        let [w, h] = targets.size;
        let rows = |bytes: u32| (w * bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let visibility = self.read_target(&targets.visibility, 8);
        let distance = self.read_target(&targets.distance, 4);
        let volume_tags = self.volume_tags();
        let word =
            |data: &[u8], at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let v = (y * rows(8) + x * 8) as usize;
                Self::resolve_pick_hit(
                    &self.slot_keys,
                    &volume_tags,
                    [word(&visibility, v), word(&visibility, v + 4)],
                    f32::from_bits(word(&distance, (y * rows(4) + x * 4) as usize)),
                )
            })
            .collect()
    }

    /// A target's texels of `bytes` each, its rows padded as copies are.
    fn read_target(&self, texture: &wgpu::Texture, bytes: u32) -> Vec<u8> {
        let row = (texture.width() * bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * texture.height()),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = staging.slice(..).get_mapped_range().unwrap().to_vec();
        out
    }

    /// The pixels whose rays the last [`Self::draw`] left unfinished (out of
    /// `walk`'s boxes, neither at a hit nor at the sky): they show the sky,
    /// whatever lies past where they stopped (m). Waits for the GPU: tests
    /// and diagnostics.
    pub fn unfinished_rays(&self) -> Vec<([u32; 2], f32)> {
        let Some(targets) = &self.targets else {
            return Vec::new();
        };
        let [w, h] = targets.size;
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let exits = self.read_target(&targets.exits, 4);
        (0..h)
            .flat_map(|y| (0..w).map(move |x| [x, y]))
            .filter_map(|[x, y]| {
                let at = (y * row + x * 4) as usize;
                let exit = f32::from_le_bytes(exits[at..at + 4].try_into().unwrap());
                (exit >= 0.0).then_some(([x, y], exit))
            })
            .collect()
    }

    /// The targets of the last [`Self::draw`].
    pub fn targets(&self) -> Option<&Targets> {
        self.targets.as_ref()
    }

    /// The chunk an eye at `eye` in volume `vol`'s frame walks from
    /// (`DrawParams::cut.z`, `NONE` over the ground): the finest drawn chunk
    /// of the volume over the eye's column whose occupied layers reach above
    /// the eye. In a cave the chunks around the eye may be air (freed) or
    /// hold the eye under their occupied layers (out of their raster boxes),
    /// and the rock beside them (Solid nodes) has no box: a ray seeded by
    /// the boxes would start far away. An eye off a plane's face (beside a
    /// placed block: `locate` clamps it onto the edge) is over no chunk.
    fn eye_chunk(&self, vol: &volumes::Volume, eye: DVec3) -> u32 {
        let (cell, c) = vol.grid.locate(eye);
        let n = f64::from(vol.grid.cells());
        if !(0.0..n).contains(&c[0]) || !(0.0..n).contains(&c[1]) {
            return u32::MAX;
        }
        // The eye's column at each level, finest first, through the column
        // index (`footprint_nodes`): a few lookups a level, never a walk of
        // every resident node (that walk was most of the draw's CPU time on
        // a planet). At the finest level with one, the drawn chunk whose top
        // is above the eye, the lowest (the one holding the eye when drawn).
        for level in 0..vol.grid.levels() {
            let column = Footprint {
                volume: vol.index,
                face: cell.face,
                level,
                cx: (cell.i >> level).div_euclid(CHUNK),
                cy: (cell.j >> level).div_euclid(CHUNK),
            };
            let Some(czs) = self.footprint_nodes.get(&column) else {
                continue;
            };
            let holding = czs
                .iter()
                .filter_map(|&cz| {
                    let resident = self.nodes.get(&column.node(cz))?;
                    let above = resident.z.is_some_and(|(_, hi)| {
                        (i64::from(cz * CHUNK + hi) << level) > i64::from(cell.k)
                    });
                    (above && self.drawn_set.contains(resident.slot)).then_some((cz, resident.slot))
                })
                .min_by_key(|&(cz, _)| cz);
            if let Some((_, slot)) = holding {
                return slot;
            }
        }
        u32::MAX
    }

    /// How many pixels the drawn cut lets a cell cover: what the settings ask
    /// for (`PlanConfig::lod_pixels`), times what the chunk budget makes of it.
    fn cell_pixels(&self) -> f64 {
        let asked = self.plan_sent.map_or(1.0, |plan| plan.lod_pixels);
        (asked * self.plan_made.2).max(1.0)
    }

    /// The draw parameters of view `v` (in the world frame), in volume
    /// `vol`'s frame when given (placed by its transform now, and by `prev`
    /// at the view's last frame: its points' motion), else in the world's
    /// (the camera's: the denoiser's, which reads no grid). The volume's
    /// pass this view is `pass` of `traced`; `flags` as `DrawParams::volume`.
    fn draw_params(
        &self,
        v: &ViewInput,
        vol: Option<(&volumes::Volume, crate::volume::VolumeTransform)>,
        pass: u32,
        traced: u32,
        flags: u32,
    ) -> DrawParams {
        // The view in the volume's frame: its eye there, the projections of
        // its points (rotated to the world, then projected; the last
        // frame's from where they were then), the sun and an orthographic
        // view's axis turned into it.
        let (eye, view_proj, prev_view_proj, sun, ortho, rotation) = match vol {
            None => (
                v.eye,
                v.view_proj,
                v.prev_view_proj,
                v.sun,
                v.ortho,
                Mat4::IDENTITY,
            ),
            Some((vol, prev)) => {
                let t = vol.transform;
                let local_eye = t.to_local(v.eye);
                let turned = t.rotation != glam::DQuat::IDENTITY;
                let r = Mat4::from_mat3(t.matrix().as_mat3());
                let view_proj = if turned { v.view_proj * r } else { v.view_proj };
                let prev_view_proj = if prev == t && !turned {
                    v.prev_view_proj
                } else {
                    v.prev_view_proj * moved_from(&prev, local_eye, v.eye)
                };
                (
                    local_eye,
                    view_proj,
                    prev_view_proj,
                    t.dir_to_local(v.sun.as_dvec3()).as_vec3(),
                    v.ortho
                        .map(|(dir, offset)| (t.dir_to_local(dir.as_dvec3()).as_vec3(), offset)),
                    r,
                )
            }
        };
        let grid = vol.map(|(vol, _)| vol);
        let (eye_hi, eye_lo) = origin_pair(eye);
        let near = if v.ortho.is_some() { 0.0 } else { v.near };
        DrawParams {
            view_proj: view_proj.to_cols_array_2d(),
            inverse_view_proj: view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            eye_hi,
            eye_lo,
            sun: sun.normalize().extend(near).to_array(),
            debug: [
                self.debug_mode
                    | (u32::from(
                        self.plain_colour
                            && v.ortho.is_none()
                            && !v.mirrored
                            && v.clip_plane[..3] == [0.0; 3],
                    ) << 8)
                    | (u32::from(v.mirrored && v.ortho.is_none()) << 13),
                u32::from(self.counting),
                self.debug_pixel.map_or(u32::MAX, |p| p[0]),
                self.debug_pixel.map_or(u32::MAX, |p| p[1]),
            ],
            table: [
                self.drawn_set.mask(),
                grid.map_or(0, |g| g.face_cells),
                v.drawn,
                v.frame as u32,
            ],
            eye_domain: {
                let d = (eye / crate::grid::DOMAIN_UNIT).floor();
                [d.x as i32, d.y as i32, d.z as i32, self.fade_clock as i32]
            },
            eye_domain_frac: {
                let d = eye / crate::grid::DOMAIN_UNIT;
                (d - d.floor()).as_vec3().extend(0.0).to_array()
            },
            up: match grid {
                Some(g) if !g.grid.is_plane() => eye
                    .normalize_or_zero()
                    .as_vec3()
                    .extend(eye.length() as f32)
                    .to_array(),
                _ => [0.0, 1.0, 0.0, 0.0],
            },
            ceiling: match grid {
                Some(g) if g.grid.is_plane() => {
                    // Its band's bottom, the world's lowest solid (the
                    // nodes under it are rock no ray from the camera
                    // reaches: a plane's underside is no world's).
                    let bottom = g.floor + CEILING_MARGIN;
                    [
                        (eye.y - g.ceiling) as f32,
                        0.0,
                        (eye.y - bottom) as f32,
                        0.0,
                    ]
                }
                Some(g) => {
                    let c = g.grid.radius() + g.ceiling;
                    [(eye.length_squared() - c * c) as f32, 0.0, 0.0, 0.0]
                }
                None => [0.0; 4],
            },
            tops: match vol {
                Some((vol, _)) if v.ortho.is_none() => {
                    let tops = self.drawn_set.tops(vol.index, eye);
                    std::array::from_fn(|n| std::array::from_fn(|c| tops[n * 4 + c]))
                }
                // The sun's pages are drawn by rays that fall.
                _ => [[f32::MAX; 4]; tops::TOPS / 4],
            },
            planet: grid.map_or([0.0; 4], |g| {
                [
                    g.grid.radius() as f32,
                    g.grid.voxel_size() as f32,
                    bend(&g.grid, 0) as f32,
                    g.grid.delta() as f32,
                ]
            }),
            cut: [
                grid.map_or(0, |g| g.grid.levels() - 1),
                self.drawn_set.fading() as u32,
                match grid {
                    Some(g) if v.ortho.is_none() => self.eye_chunk(g, eye),
                    _ => u32::MAX,
                },
                (self.cell_pixels() as f32).to_bits(),
            ],
            sky: [v.sky_reach, self.sun_angular_radius, 0.0, 0.0],
            ortho: ortho.map_or([0.0; 4], |(dir, offset)| dir.extend(offset).to_array()),
            history: [
                v.jitter[0].x - v.jitter[1].x,
                v.jitter[0].y - v.jitter[1].y,
                v.jitter[0].x,
                v.jitter[0].y,
            ],
            // The camera's (an orthographic view's rays all run one way).
            rays: if near <= 0.0 {
                [[0.0; 4]; 3]
            } else {
                let mut rays = ray_plane(view_proj, v.size);
                // Still: the projections less their jitter agree (to their
                // rounding).
                let unjittered = |m: Mat4, j: Vec2| Mat4::from_translation(-j.extend(0.0)) * m;
                let (now, last) = (
                    unjittered(view_proj, v.jitter[0]),
                    unjittered(prev_view_proj, v.jitter[1]),
                );
                let scale = now
                    .to_cols_array()
                    .iter()
                    .fold(0.0f32, |a, v| a.max(v.abs()));
                let still = now
                    .to_cols_array()
                    .iter()
                    .zip(last.to_cols_array())
                    .all(|(a, b)| (a - b).abs() <= 1e-4 * scale);
                rays[1][3] = f32::from(u8::from(still));
                rays
            },
            rotation: [
                rotation.x_axis.to_array(),
                rotation.y_axis.to_array(),
                rotation.z_axis.to_array(),
            ],
            volume: [
                vol.map_or(0, |(v, _)| u32::from(v.index)),
                pass,
                traced,
                flags,
            ],
            rect: limited(
                match vol {
                    Some((vol, _)) if pass > 0 && v.ortho.is_none() => screen_rect(v, vol),
                    _ => [0, 0, v.size[0], v.size[1]],
                },
                v.limit,
            ),
            lighting: self.lighting.gpu(
                if self.sun_rest.moved_within(SUN_REST_FRAMES, self.sun_frame) {
                    self.lighting.sun_moving_coarseness
                } else {
                    0
                },
            ),
            cull: match vol {
                Some((vol, _)) => {
                    let (offset, count) = self
                        .volume_slot_ranges
                        .get(usize::from(vol.index))
                        .copied()
                        .unwrap_or((0, 0));
                    [offset, count, 0, 0]
                }
                None => [0; 4],
            },
            clip_plane: if v.ortho.is_some() {
                [0.0; 4]
            } else {
                let n = Vec3::from_slice(&v.clip_plane[..3]);
                if n == Vec3::ZERO {
                    [0.0; 4]
                } else {
                    let local_n = match vol {
                        Some((vol, _)) => vol.transform.dir_to_local(n.as_dvec3()).as_vec3(),
                        None => n,
                    };
                    [local_n.x, local_n.y, local_n.z, v.clip_plane[3]]
                }
            },
            faces: std::array::from_fn(|face| match grid {
                Some(g) if g.grid.faces().contains(&(face as u8)) => {
                    FaceEye::new(&g.grid, face as u8, eye)
                }
                _ => FaceEye::default(),
            }),
        }
    }

    /// The volumes a view traces, nearest first (by their bounds; those
    /// holding the eye first): those with drawn chunks whose bounds the view
    /// can see (`view_proj`, eye-relative in the world; an orthographic view
    /// sees along `ortho`), restricted to coordinate slot `space` when set,
    /// and the primary one always when in `space`.
    fn traced_volumes(
        &self,
        eye: DVec3,
        view_proj: Mat4,
        drawn_in: &FxHashSet<u16>,
        space: Option<u32>,
    ) -> Vec<u16> {
        let planes = helio_core::depth::frustum_planes(view_proj.to_cols_array());
        let mut out: Vec<(f64, u16)> = self
            .volumes
            .iter()
            .flatten()
            .filter(|vol| {
                if space.is_some_and(|s| vol.space != s) {
                    return false;
                }
                if Some(vol.index) == self.primary {
                    return true;
                }
                if !drawn_in.contains(&vol.index) {
                    return false;
                }
                let Some(radius) = vol.bounds else {
                    return true;
                };
                let centre = (vol.transform.position - eye).as_vec3();
                view_bounds::sees_ball(&planes, centre, radius as f32)
            })
            .map(|vol| {
                let gap = vol.bounds.map_or(0.0, |r| {
                    ((vol.transform.position - eye).length() - r).max(0.0)
                });
                (gap, vol.index)
            })
            .collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.into_iter().map(|(_, i)| i).collect()
    }

    /// The world's own pipelines (ready while drawable).
    fn base(&self) -> &BasePipelines {
        self.base
            .ready()
            .expect("the world records with its pipelines ready")
    }

    /// The drawing pipelines of `form` (ready while drawable).
    fn form_pipelines(&self, form: Form) -> &volumes::DrawPipelines {
        self.pipelines[form.index()]
            .as_ref()
            .and_then(|c| c.ready())
            .expect("a held volume's form has its pipelines ready")
    }

    /// The drawing pipelines of volume `index`'s form.
    fn pipelines_of(&self, index: u16) -> &volumes::DrawPipelines {
        let volume = self.volumes[usize::from(index)].as_ref();
        self.form_pipelines(Form::of(&volume.expect("a held volume").grid))
    }

    /// The passes of volume `index`'s form lighting other volumes' points
    /// (ready once the world holds more than one volume: `cross_volumes`
    /// lists none before).
    fn cross_pipelines(&self, index: u16) -> &volumes::CrossPipelines {
        let volume = self.volumes[usize::from(index)].as_ref();
        self.cross[Form::of(&volume.expect("a held volume").grid).index()]
            .as_ref()
            .and_then(|c| c.ready())
            .expect("a world of more than one volume has its cross pipelines")
    }

    /// The forms of the volumes held, and whether the world holds more than
    /// one volume (so lights across them).
    fn forms_held(&self) -> ([bool; Form::COUNT], bool) {
        let mut forms = [false; Form::COUNT];
        let mut count = 0;
        for v in self.volumes.iter().flatten() {
            forms[Form::of(&v.grid).index()] = true;
            count += 1;
        }
        (forms, count > 1)
    }

    /// Whether every pipeline the volumes held need is compiled: the
    /// world's own, each volume's generation, each form's drawing and, with
    /// more than one volume, the passes lighting across them (whose compile
    /// starts here once their form's draw source is built). Until then the
    /// world neither generates nor draws and is not settled; a pipeline that
    /// failed to compile keeps it so (`helio_core::compile` logs why). Never
    /// waits.
    pub fn pipelines_ready(&mut self) -> bool {
        let (forms, across) = self.forms_held();
        if across {
            for form in 0..Form::COUNT {
                if !forms[form] || self.cross[form].is_some() {
                    continue;
                }
                let Some(draw) = self.pipelines[form].as_ref().and_then(|c| c.ready()) else {
                    continue;
                };
                let (layouts, module) = (self.layouts.clone(), draw.module.clone());
                self.cross[form] = Some(helio_core::compile::Compiling::shared(
                    &self.device,
                    draw.key,
                    "voxel cross-volume pipelines",
                    move |device| volumes::CrossPipelines::new(device, &layouts, &module),
                ));
            }
        }
        if !self.rays_wanted.is_empty() {
            for form in 0..Form::COUNT {
                if !forms[form] {
                    continue;
                }
                let Some(draw) = self.pipelines[form].as_ref().and_then(|c| c.ready()) else {
                    continue;
                };
                let scene = draw
                    .scene_module
                    .as_ref()
                    .zip(self.scene.as_ref())
                    .map(|(module, state)| (module, &state.layout, &state.shore_params_layout));
                self.ray_pipelines[form].start(
                    &self.device,
                    &self.layouts,
                    draw,
                    self.rays_wanted,
                    scene,
                );
            }
        }
        fn built<T: Send + Sync + 'static>(
            c: &Option<std::sync::Arc<helio_core::compile::Compiling<T>>>,
        ) -> bool {
            c.as_ref().is_some_and(|c| c.ready().is_some())
        }
        self.base.ready().is_some()
            && self
                .volumes
                .iter()
                .flatten()
                .all(|v| v.gen.ready().is_some() && v.rock.ready().is_some())
            && (0..Form::COUNT).all(|form| {
                !forms[form]
                    || (built(&self.pipelines[form]) && (!across || built(&self.cross[form])))
            })
    }

    /// Blocks until every pipeline the volumes held need is compiled
    /// ([`Self::pipelines_ready`]), or one fails: for tests and offline tools
    /// with no frame to keep drawing.
    pub fn wait_for_pipelines(&mut self) -> Result<(), String> {
        loop {
            self.base.wait()?;
            for v in self.volumes.iter().flatten() {
                v.gen.wait()?;
                v.rock.wait()?;
            }
            for c in self.pipelines.iter().flatten() {
                c.wait()?;
            }
            // Starts the passes lighting across volumes and the ray
            // streams' kernels, once.
            if self.pipelines_ready() && self.ray_pipelines_ready() {
                return Ok(());
            }
            for c in self.cross.iter().flatten() {
                c.wait()?;
            }
            for kernels in &self.ray_pipelines {
                kernels.wait()?;
            }
            if self.pipelines_ready() && self.ray_pipelines_ready() {
                return Ok(());
            }
        }
    }

    /// Whether every held form has compiled every ray kernel the scheduled
    /// streams need (drawing never waits for them). A host drawing on demand
    /// keeps drawing until it has (`ChunkPass::needs_frame`): the streams'
    /// consumers hold what they have while the terrain answers short.
    pub fn ray_pipelines_ready(&self) -> bool {
        let (forms, _) = self.forms_held();
        (0..Form::COUNT)
            .all(|form| !forms[form] || self.ray_pipelines[form].all_ready(self.rays_wanted))
    }

    /// Groups `drawn_set`'s chunk slots by volume into `drawn_slots` and
    /// caches each volume's `(offset, count)` slice when the drawn set
    /// changes.
    fn sync_drawn_slots(&mut self, encoder: &mut helio_core::CommandRecorder<'_>) {
        if self.slots_version == Some(self.drawn_set.version()) {
            return;
        }
        let (slots, ranges) = bucket_drawn_slots(
            self.drawn_set.list.iter().map(|c| c.slot),
            &self.slot_keys,
            self.volumes.len(),
        );
        self.volume_slot_ranges = ranges;
        if !slots.is_empty() {
            self.uploads
                .write(encoder, &self.drawn_slots, 0, bytemuck::cast_slice(&slots));
        }
        self.slots_version = Some(self.drawn_set.version());
    }

    /// The volumes with chunks in the drawn cut.
    fn volumes_drawn(&self) -> FxHashSet<u16> {
        let mut out = FxHashSet::default();
        if self.volumes.iter().flatten().count() <= 1 {
            out.extend(self.volumes.iter().flatten().map(|v| v.index));
            return out;
        }
        if self.slots_version == Some(self.drawn_set.version()) {
            for (vol, &(_, count)) in self.volume_slot_ranges.iter().enumerate() {
                if count > 0 {
                    out.insert(vol as u16);
                }
            }
            return out;
        }
        for c in &self.drawn_set.list {
            out.insert((self.slot_keys[c.slot as usize][0] >> 16) as u16);
        }
        out
    }

    /// Ray streams needing `kernels` will be traced through this world
    /// (`chunks::rays`; `rays::RayKernels::of` a stream): its draws keep a
    /// cut for them ([`Self::ray_cut`]) and its forms compile those kernels
    /// off the frame, in the order the streams need them.
    pub fn want_rays(&mut self, kernels: rays::RayKernels) {
        self.rays_wanted = self.rays_wanted.union(kernels);
    }

    /// The cut the last camera draw left for ray streams (none before one,
    /// or with no stream wanted).
    pub fn ray_cut(&self) -> Option<std::sync::Arc<rays::RayCut>> {
        self.ray_cut.clone()
    }

    /// The cut of camera view `v` for ray streams, after its draw: the eye
    /// and each volume with drawn chunks' parameters (its pass for the
    /// camera, `prev` its last transforms; no seed chunk at the eye;
    /// movable volumes flagged), written in command order, and their bind
    /// groups.
    fn keep_ray_cut(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        v: &ViewInput,
        prev: &[(u16, crate::volume::VolumeTransform)],
        drawn_in: &FxHashSet<u16>,
    ) {
        if self.rays_wanted.is_empty() {
            self.ray_cut = None;
            return;
        }
        let (hi, lo) = origin_pair(v.eye);
        self.uploads
            .write(encoder, &self.ray_eye, 0, bytemuck::cast_slice(&[hi, lo]));
        let count = self.volumes.iter().flatten().count() as u32;
        // The space every volume is in (the pages hold them all), as a ray
        // encodes it, or mixed.
        let mut spaces = self.volumes.iter().flatten().map(|v| v.space);
        let first_space = spaces.next().unwrap_or(0);
        let pages_space = if spaces.all(|s| s == first_space) {
            helio_frame_api::rays::stream::space_of_slot(first_space)
        } else {
            RAY_PAGES_MIXED
        };
        let mut ordered: Vec<(f64, u16)> = self
            .volumes
            .iter()
            .flatten()
            .filter(|w| drawn_in.contains(&w.index))
            .map(|w| {
                let gap = w.bounds.map_or(0.0, |r| {
                    ((w.transform.position - v.eye).length() - r).max(0.0)
                });
                (gap, w.index)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut volumes = Vec::with_capacity(ordered.len());
        for (_, index) in ordered {
            let vol = self.volumes[usize::from(index)].as_ref().unwrap();
            let last = prev
                .iter()
                .find(|(i, _)| *i == vol.index)
                .map_or(vol.transform, |(_, t)| *t);
            let mut params = self.draw_params(v, Some((vol, last)), 0, count.max(1), 0);
            params.cut[2] = u32::MAX;
            params.volume[3] = if vol.movable { RAY_VOLUME_MOVABLE } else { 0 }
                | ((vol.space & 0xff) << RAY_VOLUME_SPACE_SHIFT)
                | (pages_space << RAY_VOLUME_PAGES_SHIFT)
                | if volumes.is_empty() {
                    RAY_VOLUME_FIRST
                } else {
                    0
                };
            self.uploads
                .write(encoder, &vol.views.rays, 0, bytemuck::bytes_of(&params));
            volumes.push(rays::RayVolume {
                form: Form::of(&vol.grid),
                group: self.draw_group(
                    &self.gpu_cache,
                    &vol.views.rays,
                    vol,
                    self.camera_view(vol),
                ),
            });
        }
        // The sun's occlusion pages: occlusion rays along the sun read them
        // past their first texels.
        let o = self
            .sun_occlusion
            .as_ref()
            .expect("a camera draw has the sun's occlusion pages");
        let targets = self.targets.as_ref().expect("a camera draw has targets");
        self.ray_cut = Some(std::sync::Arc::new(rays::RayCut {
            volumes,
            pipelines: self.ray_pipelines.clone(),
            layouts: [
                self.layouts.rays.clone(),
                self.layouts.ray_occlusion.clone(),
                self.layouts.ray_surfaces.clone(),
            ],
            shadow_layout: self.layouts.shadow_face.clone(),
            eye: self.ray_eye.clone(),
            picture: self.gpu_cache.view(&targets.visibility),
            sun: rays::SunPages {
                frame: o.pages.frame_buffer().clone(),
                atlas: o.pages.atlas_view().clone(),
                pages: o.pages.pages_buffer().clone(),
                requests: o.pages.requests_buffer().clone(),
            },
            scene: None,
        }));
    }

    /// The volumes besides the primary that foliage's probes may meet in view
    /// `v` (those with drawn chunks, `drawn_in`, when more than one is held):
    /// with their parameters for it (the camera's, placed by `prev` a frame
    /// ago) and bind group.
    #[expect(clippy::too_many_arguments)]
    fn cross_volumes<'a>(
        &'a self,
        cache: &helio_core::gpu_cache::GpuCache,
        encoder: &mut helio_core::CommandRecorder<'_>,
        v: &ViewInput,
        order: &[u16],
        drawn_in: &FxHashSet<u16>,
        prev: &[(u16, crate::volume::VolumeTransform)],
        cross_param: impl Fn(usize, &'a volumes::Volume) -> &'a wgpu::Buffer,
        vb_for: impl Fn(usize, &'a volumes::Volume) -> ViewBuffers<'a>,
    ) -> Vec<(u16, wgpu::BindGroup)> {
        let mut out = Vec::new();
        if self.volumes.iter().flatten().count() < 2 {
            return out;
        }
        let mut pending = Vec::new();
        for vol in self
            .volumes
            .iter()
            .flatten()
            .filter(|w| drawn_in.contains(&w.index) && v.space.is_none_or(|s| w.space == s))
        {
            let within = |reach: f64| {
                vol.bounds
                    .is_none_or(|b| (vol.transform.position - v.eye).length() - b < reach)
            };
            let ground = Some(vol.index) != self.primary && within(FOLIAGE_REACH);
            if !ground {
                continue;
            }
            let pass = order
                .iter()
                .position(|&i| i == vol.index)
                .unwrap_or(order.len());
            let traced = (order.len() + usize::from(pass == order.len())).max(2);
            let last = prev
                .iter()
                .find(|(i, _)| *i == vol.index)
                .map_or(vol.transform, |(_, t)| *t);
            let params = self.draw_params(v, Some((vol, last)), pass as u32, traced as u32, 0);
            pending.push((vol.index, params));
        }
        for (index, params) in pending {
            let slot_idx = usize::from(index);
            let vol = self.volumes[slot_idx].as_ref().unwrap();
            let param_buf = cross_param(slot_idx, vol);
            self.uploads
                .write(encoder, param_buf, 0, bytemuck::bytes_of(&params));
            out.push((
                index,
                self.draw_group(cache, param_buf, vol, vb_for(slot_idx, vol)),
            ));
        }
        out
    }

    /// Each traced volume's motion since its last draw for the denoiser
    /// (`motions`: the last frame's projection of this frame's eye-relative
    /// world points); whether any moved. Its transform as drawn now is kept
    /// for the next draw of eye `eye_index`.
    fn volume_motions(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        v: &ViewInput,
        eye_index: usize,
    ) -> (bool, Vec<(u16, crate::volume::VolumeTransform)>) {
        let mut prev = Vec::new();
        let mut moved = false;
        for vol in self.volumes.iter_mut().flatten() {
            let last = vol.drawn_transform[eye_index].unwrap_or(vol.transform);
            moved |= last != vol.transform;
            prev.push((vol.index, last));
            vol.drawn_transform[eye_index] = Some(vol.transform);
        }
        if moved {
            // Prev clip of a world point p (eye-relative): the volume's
            // point there, where the last frame's transform had it.
            for &(index, last) in &prev {
                let vol = self.volumes[usize::from(index)].as_ref().unwrap();
                let motion = v.prev_view_proj * world_moved_from(&vol.transform, &last, v.eye);
                self.uploads.write(
                    encoder,
                    &self.motions,
                    u64::from(index) * 64,
                    bytemuck::cast_slice(&motion.to_cols_array()),
                );
            }
        }
        (moved, prev)
    }

    /// The sun's occlusion by the terrain (`helio_light_api::sun_occlusion`):
    /// the pages the shadow passes and the pixels' rays asked for
    /// (read back), those the terrain changed under (chunks generated or
    /// dug, volumes moved), the epochs for the sun toward `sun`; then the
    /// pages planned, traced as orthographic views along their epoch's sun
    /// through every volume (`trace_view`, their pages' pixels only) and
    /// copied into their physical pages; the tables, near planes and frame
    /// for the eye at `eye` (world).
    pub fn draw_sun_occlusion(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        frame: u64,
        eye: DVec3,
        sun: Vec3,
    ) {
        // Until the pages are drawn below, nothing waits for them.
        let round_from = self
            .sun_occlusion
            .as_mut()
            .and_then(|o| o.round_from.take());
        if !self.drawable {
            return;
        }
        let toward = sun.as_dvec3().normalize();
        let Some((primary, voxel)) = self
            .primary
            .and_then(|p| self.volumes[usize::from(p)].as_ref())
            .map(|v| (v.index, v.grid.voxel_size()))
        else {
            return;
        };
        if !toward.is_finite() {
            return;
        }
        let local = self.volumes[usize::from(primary)]
            .as_ref()
            .map_or(toward, |v| v.transform.dir_to_local(toward));
        self.sun_rest.see(local, frame);
        self.sun_frame = frame;
        if self.timing_now.is_none() {
            self.claim_timing(frame);
        }
        let ring = self
            .timing_now
            .filter(|&r| r == (frame % TIMING_RING) as usize)
            .map(|r| r as u32);
        let stamp = |world: &Self, encoder: &mut helio_core::CommandRecorder<'_>, index: u32| {
            if let (Some((set, _)), Some(ring)) = (world.queries.as_ref(), ring) {
                drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("chunk sun occlusion time"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(QUERIES * ring + index),
                    }),
                }));
            }
        };
        stamp(self, encoder, 12);
        let clock = std::time::Instant::now();
        let changes = std::mem::take(&mut self.occluder_changes);
        let refined = std::mem::take(&mut self.occluder_refined);
        let settled = self.residency_settled();
        let rays_ask = settled && self.ray_pipelines_ready();
        let o = self
            .sun_occlusion
            .get_or_insert_with(|| SunOcclusion::new(&self.device, voxel, &self.sun_pages));
        let mut job = sun_pages::PlanJob {
            frame,
            eye,
            sun: toward,
            turn: f64::from(self.lighting.sun_turn_urad) * 1e-6,
            volumes: self
                .volumes
                .iter()
                .flatten()
                .map(|v| sun_pages::Placed {
                    volume: v.index,
                    transform: page_pose(&v.transform),
                    radius: v.bounds,
                })
                .collect(),
            primary,
            settled,
            asked: Vec::new(),
            changes,
            refined,
        };
        o.drawn_frame = frame;
        o.settled_since = settled.then(|| o.settled_since.unwrap_or(frame));
        o.round_from = Some(match round_from {
            Some(from) if rays_ask => from,
            _ if rays_ask => frame,
            _ => frame + 1,
        });
        // This frame's inputs go to the planner's thread for the next frame
        // (at once when it is free, else with the next frames'); the plan it
        // made from earlier frames' is traced if it is done (made while the
        // last frame recorded: the frame never waits for it).
        job.frame = frame + 1;
        // Run once a frame for everyone who fills the pages: the terrain runs
        // it (see `helio_light_api::SunPageManager`), and is given its draws.
        let filler = o.pages.clone();
        let mut laps = [self.occluder_ms, 0.0, 0.0, 0.0, 0.0];
        let handover = clock.elapsed().as_secs_f64() * 1e3;
        let volumes = &self.volumes;
        let planned = filler.begin_frame(
            frame,
            encoder,
            job,
            |v| Some(page_pose(&volumes[usize::from(v)].as_ref()?.transform)),
            |e, lo, hi| self.occlusion_reach(e, lo, hi),
        );
        let planned = planned.unwrap_or_default();
        laps[1] = handover + planned.readback_ms;
        laps[2] = clock.elapsed().as_secs_f64() * 1e3;
        // Room in the ring for every view's every volume.
        let passes = (planned.draws.len() * self.volumes.iter().flatten().count()) as u64;
        let o = self.sun_occlusion.as_mut().unwrap();
        if passes > o.ring_passes {
            o.ring_passes = passes.next_power_of_two();
            o.params_ring = params_ring(&self.device, o.ring_passes);
        }
        self.sync_drawn_slots(encoder);
        let drawn_in = self.volumes_drawn();
        let mut at = 0;
        if let Some(epoch) = &planned.epoch {
            for draw in &planned.draws {
                self.trace_occlusion_view(encoder, frame, eye, epoch, draw, &drawn_in, &mut at);
            }
        }
        laps[3] = clock.elapsed().as_secs_f64() * 1e3;
        // The pages' tables, near planes, frame and request buffer.
        filler.end_frame(encoder, &self.uploads, eye, frame);
        self.uploads.flush();
        // The render thread's CPU time, by part (the update's occluder
        // boxes; readback; handing over and taking plans; recording;
        // uploads), and
        // the planner's on its thread; with HELIO_SUN_PAGES_LOG, the frames
        // that traced pages.
        laps[4] = clock.elapsed().as_secs_f64() * 1e3;
        let mut pages = filler.lock();
        let stats = pages.stats_mut();
        stats.cpu_ms = laps[4] + laps[0];
        stats.cpu_parts = [
            laps[0],
            laps[1],
            laps[2] - laps[1],
            laps[3] - laps[2],
            laps[4] - laps[3],
        ];
        if let Some(parts) = planned.planner_parts {
            stats.planner_ms = parts.iter().sum();
        }
        let stats = pages.stats();
        let parts = planned.planner_parts;
        if std::env::var_os("HELIO_SUN_PAGES_LOG").is_some() && parts.is_some() && stats.traced > 0
        {
            let line = format!(
                "SUNPAGES frame {frame}: {stats:?}, lod_bias {}, planner parts {parts:?}",
                pages.lod_bias()
            );
            // Asked for by hand: shown also where no logger takes it (tests,
            // examples).
            if log::log_enabled!(log::Level::Info) {
                log::info!("{line}");
            } else {
                #[expect(clippy::print_stderr)]
                {
                    eprintln!("{line}");
                }
            }
        }
        drop(pages);
        stamp(self, encoder, 13);
    }

    /// The world distances along the current epoch's sun of the near plane
    /// of a trace view over `lo`..`hi` (m along its right and down from its
    /// anchor) and of the farthest a receiver lies: over the highest of the
    /// volumes' ceilings above the view, under the lowest of their floors
    /// within it. None where no volume lies under the view.
    fn occlusion_depths(
        &self,
        e: &sun_pages::EpochGrid,
        lo: [f64; 2],
        hi: [f64; 2],
    ) -> Option<(f64, f64)> {
        let sun = e.sun;
        let corners = [lo, [hi[0], lo[1]], [lo[0], hi[1]], hi].map(|c| e.point(c));
        let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
        for vol in self.volumes.iter().flatten() {
            let margin = 2.0 + 4.0 * vol.grid.voxel_size();
            let t = vol.transform;
            if vol.grid.is_plane() {
                // The ceiling's and the floor's planes along the sun, in
                // the volume's frame.
                let s = t.dir_to_local(sun);
                if s.y < 0.02 {
                    continue;
                }
                let at = |q: DVec3, y: f64| q.dot(sun) + (y - t.to_local(q).y) / s.y;
                near = corners
                    .iter()
                    .map(|&q| at(q, vol.ceiling) + margin)
                    .fold(near, f64::max);
                far = corners
                    .iter()
                    .map(|&q| at(q, vol.floor) - margin)
                    .fold(far, f64::min);
                continue;
            }
            // The volume's centre across the sun, and the view's nearest
            // and farthest points from it.
            let c = e.across(t.position);
            let nearest = [c[0].clamp(lo[0], hi[0]), c[1].clamp(lo[1], hi[1])];
            let rho_min = ((c[0] - nearest[0]).powi(2) + (c[1] - nearest[1]).powi(2)).sqrt();
            let rho_max = ((c[0] - lo[0]).abs().max((c[0] - hi[0]).abs()).powi(2)
                + (c[1] - lo[1]).abs().max((c[1] - hi[1]).abs()).powi(2))
            .sqrt();
            let outer = vol
                .bounds
                .unwrap_or(f64::INFINITY)
                .min(vol.grid.radius() + vol.ceiling);
            let inner = vol.grid.radius() + vol.floor;
            if rho_min >= outer {
                continue;
            }
            let base = t.position.dot(sun);
            let top = (outer * outer - rho_min * rho_min).sqrt();
            let bottom = if rho_max < inner {
                (inner * inner - rho_max * rho_max).sqrt()
            } else {
                -top
            };
            near = near.max(base + top + margin);
            far = far.min(base + bottom - margin);
        }
        (near > far).then_some((near, far))
    }

    /// How far the terrain reaches along `e`'s sun over `lo`..`hi`, in the
    /// epoch's depth: from the near plane [`Self::occlusion_depths`] gives,
    /// over the view's centre.
    fn occlusion_reach(
        &self,
        e: &sun_pages::EpochGrid,
        lo: [f64; 2],
        hi: [f64; 2],
    ) -> Option<helio_light_api::DepthRange> {
        let (near, far) = self.occlusion_depths(e, lo, hi)?;
        let centre = e.point([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5]);
        let top = e.depth(centre + e.sun * (near - centre.dot(e.sun)));
        Some(helio_light_api::DepthRange {
            near: top,
            far: top - (near - far),
        })
    }

    /// Traces the terrain's pages of `draw` as an orthographic view along
    /// epoch `e`'s sun from the draw's near plane, through each volume over
    /// those pages a pass (their parameters from the ring's pass `at` on), and
    /// copies them into their physical pages of the terrain's atlas. The
    /// other pages of the view are another filler's: left as they are.
    #[expect(clippy::too_many_arguments)]
    fn trace_occlusion_view(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        frame: u64,
        eye: DVec3,
        e: &sun_pages::EpochGrid,
        draw: &helio_light_api::SunDraw,
        drawn_in: &FxHashSet<u16>,
        at: &mut u64,
    ) {
        use helio_light_api::{SUN_OCCLUSION_ATLAS_PAGES, SUN_OCCLUSION_PAGE};
        let window = &draw.window;
        let terrain: Vec<_> = window
            .pages_for(helio_light_api::SunLayer::Terrain)
            .collect();
        if terrain.is_empty() {
            return;
        }
        let o = self.sun_occlusion.as_ref().unwrap();
        let texel = o.pages.lock().texel(usize::from(window.level));
        let [_, down, forward] = e.axes;
        let page_m = f64::from(SUN_OCCLUSION_PAGE) * texel;
        let side = f64::from(OCCLUSION_VIEW) * texel;
        let lo = window.origin.map(|p| f64::from(p) * page_m);
        let hi = [lo[0] + side, lo[1] + side];
        let page_texel = |key: &sun_pages::PageKey| {
            [
                (key.page[0] - window.origin[0]) as u32 * SUN_OCCLUSION_PAGE,
                (key.page[1] - window.origin[1]) as u32 * SUN_OCCLUSION_PAGE,
            ]
        };
        let atlas = o.pages.atlas();
        let atlas_at = |physical: u16| wgpu::TexelCopyTextureInfo {
            texture: atlas,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: u32::from(physical) % SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                y: u32::from(physical) / SUN_OCCLUSION_ATLAS_PAGES * SUN_OCCLUSION_PAGE,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let page_extent = wgpu::Extent3d {
            width: SUN_OCCLUSION_PAGE,
            height: SUN_OCCLUSION_PAGE,
            depth_or_array_layers: 1,
        };
        let Some((near, far)) = self.occlusion_depths(e, lo, hi) else {
            // Nothing under it: pages of no occluder.
            for &(_, physical) in &terrain {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &o.empty,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(SUN_OCCLUSION_PAGE * 4),
                            rows_per_image: None,
                        },
                    },
                    atlas_at(physical),
                    page_extent,
                );
            }
            return;
        };
        // The view's near plane over its centre, its rays along the sun: the
        // draw's, which lies above the terrain's own where another filler
        // reaches higher.
        let centre = e.point([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5]);
        let origin = centre + e.sun * (near - centre.dot(e.sun));
        let own = e.depth(origin);
        let origin = origin + e.sun * (draw.near - own);
        // From there down to the draw's far plane (both exactly the
        // terrain's where it alone fills).
        let span = (near - far) + (draw.near - own) + ((own - (near - far)) - draw.far);
        let rel = (origin - eye).as_vec3();
        let look = glam::camera::rh::view::look_to_mat4(rel, forward.as_vec3(), (-down).as_vec3());
        let half = (side * 0.5) as f32;
        // Reversed depth: the near plane at 1.
        let proj = glam::camera::rh::proj::directx::orthographic(
            -half,
            half,
            -half,
            half,
            span as f32,
            0.0,
        );
        let view_proj = proj * look;
        let drawn = self.drawn_set.list.len() as u32;
        let input = ViewInput {
            limit: None,
            frame,
            eye,
            view_proj,
            prev_view_proj: view_proj,
            jitter: [Vec2::ZERO; 2],
            size: [OCCLUSION_VIEW; 2],
            near: 0.0,
            sun: e.sun.as_vec3(),
            drawn,
            ortho: Some((forward.as_vec3(), rel.dot(forward.as_vec3()))),
            mirrored: false,
            clip_plane: [0.0; 4],
            space: None,
            sky_reach: NO_SKY_RAYS,
        };
        let rects: Vec<[u32; 4]> = terrain
            .iter()
            .map(|(key, _)| {
                let [x, y] = page_texel(key);
                [x, y, SUN_OCCLUSION_PAGE, SUN_OCCLUSION_PAGE]
            })
            .collect();
        // Only the pages' bounding rect is seeded and traced.
        let rect = rects
            .iter()
            .fold([u32::MAX, u32::MAX, 0, 0], |r, &[x, y, w, h]| {
                [r[0].min(x), r[1].min(y), r[2].max(x + w), r[3].max(y + h)]
            });
        // And only the volumes over it: each is a set of passes, and a view is
        // much wider than the pages a frame asks of it.
        let traced = view_bounds::narrowed(view_proj, rect, OCCLUSION_VIEW);
        let order = self.traced_volumes(eye, traced, drawn_in, None);
        for (pass, &index) in order.iter().enumerate() {
            let vol = self.volumes[usize::from(index)].as_ref().unwrap();
            let mut params = self.draw_params(
                &input,
                Some((vol, vol.transform)),
                pass as u32,
                order.len() as u32,
                0,
            );
            params.rect = rect;
            let offset = *at * OCCLUSION_PARAMS_STRIDE;
            *at += 1;
            self.uploads
                .write(encoder, &o.params_ring, offset, bytemuck::bytes_of(&params));
            self.trace_view(
                &self.gpu_cache,
                encoder,
                ViewBuffers {
                    params: &vol.views.sun,
                    cull_state: &o.cull_state,
                    cull_bins: &o.cull_bins,
                    draw_list: &o.draw_list,
                    seed_args: &o.seed_args,
                    counters: &o.counters,
                    motions: &self.motions,
                },
                vol,
                &params,
                Some((&o.params_ring, offset)),
                o.targets.trace(),
                self.rounds,
                &self.no_scene_depth,
                None,
                Some(&rects),
                false,
            );
        }
        for (key, physical) in &terrain {
            let [x, y] = page_texel(key);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &o.targets.distance,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                atlas_at(*physical),
                page_extent,
            );
        }
    }

    /// The sun's occlusion as published (`draw_sun_occlusion`): the atlas,
    /// the page tables and near planes, the frame.
    pub fn sun_occlusion(&self) -> Option<(&wgpu::TextureView, &wgpu::Buffer, &wgpu::Buffer)> {
        self.sun_occlusion.as_ref().map(|o| {
            let p = &o.pages;
            (p.atlas_view(), p.pages_buffer(), p.frame_buffer())
        })
    }

    /// What the sun's occlusion pages did in the last
    /// [`Self::draw_sun_occlusion`].
    pub fn sun_page_stats(&self) -> Option<SunPageStats> {
        self.sun_occlusion.as_ref().map(|o| o.pages.lock().stats())
    }

    /// Takes the sun's pages from `slot`, the graph's, so whatever else
    /// fills pages there fills the same ones. Pages the world already holds
    /// go with it (a rebuilt graph).
    pub fn share_sun_pages(&mut self, slot: &helio_light_api::SunPagesSlot) {
        self.sun_pages = slot.clone();
        if let Some(o) = &self.sun_occlusion {
            slot.adopt(&o.pages);
        }
    }

    /// The sun's occlusion as published, read back (diagnostics and tests;
    /// waits on the device).
    pub fn read_sun_occlusion(&self) -> Option<helio_light_api::SunOcclusionSnapshot> {
        use helio_light_api::{SUN_OCCLUSION_ATLAS_SIDE, SUN_OCCLUSION_PAGES_BYTES};
        let o = self.sun_occlusion.as_ref()?;
        let side = SUN_OCCLUSION_ATLAS_SIDE;
        let bytes = u64::from(side * side * 4);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: o.pages.atlas(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: Some(side),
                },
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let atlas = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        let frame: Vec<helio_light_api::SunOcclusionFrame> = self.read(o.pages.frame_buffer(), 1);
        let pages: Vec<u32> = self.read(
            o.pages.pages_buffer(),
            (SUN_OCCLUSION_PAGES_BYTES / 4) as usize,
        );
        Some(helio_light_api::SunOcclusionSnapshot {
            frame: frame[0],
            pages,
            atlas,
        })
    }

    /// The sun's occlusion request buffer's header and bitset (a bit a page of
    /// each level's window, `sun_occlusion_request`), read back (tests; waits on
    /// the device).
    pub fn read_sun_requests(
        &self,
    ) -> Option<(helio_light_api::SunOcclusionRequestHeader, Vec<u32>)> {
        use helio_light_api::{
            SunOcclusionRequestHeader, SUN_OCCLUSION_REQUEST_BYTES,
            SUN_OCCLUSION_REQUEST_HEADER_WORDS,
        };
        let o = self.sun_occlusion.as_ref()?;
        let words: Vec<u32> = self.read(
            o.pages.requests_buffer(),
            (SUN_OCCLUSION_REQUEST_BYTES / 4) as usize,
        );
        let hdr_words = SUN_OCCLUSION_REQUEST_HEADER_WORDS;
        let header: SunOcclusionRequestHeader =
            *bytemuck::from_bytes(bytemuck::cast_slice(&words[..hdr_words]));
        Some((header, words[hdr_words..].to_vec()))
    }

    /// The camera's view buffers (`trace_view`), its parameters volume
    /// `vol`'s.
    fn camera_view<'a>(&'a self, vol: &'a volumes::Volume) -> ViewBuffers<'a> {
        ViewBuffers {
            params: &vol.views.camera,
            cull_state: &self.cull_state,
            cull_bins: &self.cull_bins,
            draw_list: &self.draw_list,
            seed_args: &self.seed_args,
            counters: &self.counters,
            motions: &self.motions,
        }
    }

    /// The draw bind group of parameters `params` with volume `vol`'s
    /// materials (the chunk storage, table and motions shared).
    fn draw_group(
        &self,
        cache: &helio_core::gpu_cache::GpuCache,
        params: &wgpu::Buffer,
        vol: &volumes::Volume,
        vb: ViewBuffers<'_>,
    ) -> wgpu::BindGroup {
        cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk draw"),
                layout: &self.layouts.draw,
                entries: &[
                    entry(0, params),
                    entry(1, &self.statics),
                    entry(2, &self.chunk_meta),
                    entry(3, &self.mids),
                    entry(4, &self.mid_leaves),
                    entry(5, &self.leaves),
                    entry(6, &self.leaf_materials),
                    entry(7, &vol.materials),
                    entry(8, &self.mid_materials),
                    entry(9, vb.counters),
                    entry(10, &self.chunk_table),
                    entry(11, &self.chunk_keys),
                    entry(12, vb.draw_list),
                    entry(14, &self.leaf_pages),
                    entry(15, &self.leaf_normals),
                    entry(16, &self.detail_pages),
                    entry(17, &self.detail_cells),
                    entry(18, &self.slot_details),
                    entry(19, vb.motions),
                ],
            },
        )
    }

    /// Records volume `vol`'s pass of one view's primary visibility
    /// (`params`: its parameters, uploaded into `view`'s, or copied there in
    /// order from `params_from`'s buffer and offset holding them): its
    /// drawn chunks culled and binned (from `params.cull`), then `rounds`
    /// of seed and trace into `targets` (over `DrawParams::rect`), timed
    /// as `timing` says; with `open`, only the pixels in those rects (x, y,
    /// width, height). Its pass (`DrawParams::volume`) keeps the hits of the
    /// volumes traced before it that are nearer than its own; the rays end
    /// at the meshes' `scene_depth`. Its draw bind group, for the stages
    /// that shade its hits.
    #[expect(clippy::too_many_arguments)]
    fn trace_view(
        &self,
        cache: &helio_core::gpu_cache::GpuCache,
        encoder: &mut helio_core::CommandRecorder<'_>,
        vb: ViewBuffers<'_>,
        vol: &volumes::Volume,
        params: &DrawParams,
        params_from: Option<(&wgpu::Buffer, u64)>,
        targets: TraceTextures<'_>,
        rounds: u32,
        scene_depth: &wgpu::TextureView,
        timing: Option<(&wgpu::QuerySet, u32)>,
        open: Option<&[[u32; 4]]>,
        limited: bool,
    ) -> wgpu::BindGroup {
        let pipelines = self.form_pipelines(Form::of(&vol.grid));
        let (pass_index, passes) = (params.volume[1], params.volume[2]);
        match params_from {
            Some((from, at)) => encoder.copy_buffer_to_buffer(
                from,
                at,
                vb.params,
                0,
                std::mem::size_of::<DrawParams>() as u64,
            ),
            None => self
                .uploads
                .write(encoder, vb.params, 0, bytemuck::bytes_of(params)),
        }
        // The atmosphere's sun disk (its frame's `sun.w`, the cosine of its
        // angular radius) into `sky.z`.
        if let Some(frame) = &self.atmosphere_frame {
            encoder.copy_buffer_to_buffer(
                frame,
                ATMOSPHERE_SUN_DISK,
                vb.params,
                std::mem::offset_of!(DrawParams, sky) as u64 + 8,
                4,
            );
        }
        encoder.clear_buffer(vb.cull_state, 0, Some(CULL_BYTES));

        let group = self.draw_group(cache, vb.params, vol, vb);
        let (depth, seed, exits, distance) = (
            cache.view(targets.depth),
            cache.view(targets.seed),
            cache.view(targets.exits),
            cache.view(targets.distance),
        );
        // Every ray starts unresolved (0); with `open`, those outside its
        // rects resolved (-1).
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("chunk exits clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &exits,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if open.is_some() {
                        wgpu::Color {
                            r: -1.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }
                    } else {
                        wgpu::Color::TRANSPARENT
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(rects) = open {
            pass.set_pipeline(&pipelines.exits_open);
            for &[x, y, w, h] in rects {
                pass.set_scissor_rect(x, y, w, h);
                pass.draw(0..3, 0..1);
            }
        }
        drop(pass);
        let seed_group = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk seed exits"),
                layout: &self.layouts.seed,
                entries: &[
                    view_entry(5, &exits),
                    view_entry(4, &distance),
                    entry(22, vb.cull_state),
                    view_entry(27, scene_depth),
                ],
            },
        );
        {
            // 0. The draw list: the volume's drawn chunks in view, binned,
            // ordered.
            let frames = cache.bind_group(
                &self.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk cull frames"),
                    layout: &self.layouts.cull[0],
                    entries: &[
                        entry(0, vb.params),
                        entry(1, &self.statics),
                        entry(2, &self.chunk_meta),
                        entry(11, &self.chunk_keys),
                    ],
                },
            );
            let lists = cache.bind_group(
                &self.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk cull"),
                    layout: &self.layouts.cull[1],
                    entries: &[
                        entry(17, &self.drawn_slots),
                        entry(18, vb.cull_state),
                        entry(19, vb.cull_bins),
                        entry(20, vb.draw_list),
                        entry(21, vb.seed_args),
                    ],
                },
            );
            let vol_drawn = params.cull[1];
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk cull"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &frames, &[]);
            pass.set_bind_group(1, &lists, &[]);
            if vol_drawn > 0 {
                pass.set_pipeline(&pipelines.cull_bin);
                pass.dispatch_workgroups(vol_drawn.div_ceil(64), 1, 1);
            }
            pass.set_pipeline(&pipelines.cull_offsets);
            pass.dispatch_workgroups(1, 1, 1);
            if vol_drawn > 0 {
                pass.set_pipeline(&pipelines.cull_scatter);
                pass.dispatch_workgroups(vol_drawn.div_ceil(64), 1, 1);
            }
        }
        let trace_group = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk trace"),
                layout: &self.layouts.trace,
                entries: &[
                    view_entry(0, &seed),
                    view_entry(1, &cache.view(targets.visibility)),
                    view_entry(2, &cache.view(targets.colour)),
                    view_entry(3, &distance),
                    view_entry(6, &exits),
                    view_entry(25, &self.uv_grid_view),
                    wgpu::BindGroupEntry {
                        binding: 26,
                        resource: wgpu::BindingResource::Sampler(&self.uv_grid_sampler),
                    },
                    view_entry(27, scene_depth),
                ],
            },
        );
        // Rounds of seed and trace: each resolves the rays that hit in
        // their box; the rest are seeded beyond it.
        // An orthographic view's rays start on its near plane (`ortho_view`).
        let ortho = params.ortho[..3].iter().any(|&v| v != 0.0);
        for round in 0..rounds {
            let first = round == 0 && pass_index == 0;
            let last = round + 1 == rounds && pass_index + 1 == passes;
            {
                // 1. Seed: each pixel's nearest box (beyond its last exit).
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("chunk seed"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &seed,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: f64::from(u32::MAX),
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timing.filter(|_| first).map(|(set, ring)| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: set,
                            beginning_of_pass_write_index: Some(QUERIES * ring + 2),
                            end_of_pass_write_index: Some(QUERIES * ring + 3),
                        }
                    }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &group, &[]);
                pass.set_bind_group(1, &seed_group, &[]);
                // An orthographic view of pages seeds their rect alone.
                if open.is_some() || limited {
                    let [x0, y0, x1, y1] = params.rect;
                    pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
                }
                // Boxes holding the eye only in the first round.
                if round == 0 {
                    pass.set_pipeline(&pipelines.seed_inside);
                    pass.draw_indirect(vb.seed_args, 0);
                }
                pass.set_pipeline(&pipelines.seed_outside);
                pass.draw_indirect(vb.seed_args, 16);
            }
            // 2. Trace each pixel's ray through its seed chunk.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk trace"),
                timestamp_writes: timing.filter(|_| last).map(|(set, ring)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(QUERIES * ring + 4),
                    }
                }),
            });
            pass.set_pipeline(if ortho {
                &pipelines.trace_ortho
            } else if self.debug_mode == 32 {
                &pipelines.trace_heat
            } else {
                &pipelines.trace
            });
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &trace_group, &[]);
            let (x, y) = rect_groups(params.rect, 8);
            pass.dispatch_workgroups(x, y, 1);
        }
        group
    }

    /// Draw the volumes seen from world point `eye` (`view_proj`: the
    /// camera's, eye-relative in the world's axes; the last frame's
    /// `prev_view_proj`; `jitter` this frame's projection jitter and the
    /// last frame's, in NDC) at `size` pixels into [`Self::targets`],
    /// timing it as draw number `frame` ([`Self::draw_ms`]).
    #[expect(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        frame: u64,
        eye: DVec3,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        jitter: [Vec2; 2],
        near: f32,
        sun: Vec3,
        size: [u32; 2],
        scene_depth: Option<&wgpu::TextureView>,
    ) {
        self.draw_for_eye(
            encoder,
            frame,
            eye,
            view_proj,
            prev_view_proj,
            jitter,
            near,
            sun,
            size,
            scene_depth,
            0,
            None,
            &mut (),
        );
    }

    /// Render a secondary capture view (planar reflection, clipped mirror, or
    /// coordinate-space view) against this shared `ChunkWorld`'s chunk cut
    /// without mutating primary draw targets, history, ray cut, or stats.
    pub fn draw_capture(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        capture: &mut CaptureState,
        view: &CaptureView<'_>,
    ) {
        self.draw_secondary(encoder, capture, view, None);
        self.settle_capture(capture);
    }

    /// The volumes' transforms `capture` drew them at, kept for its next
    /// frame's motion: once a frame, after the frame's draws into it.
    pub(super) fn settle_capture(&self, capture: &mut CaptureState) {
        for vol in self.volumes.iter().flatten() {
            if let Some(drawn) = capture.drawn_transform.get_mut(usize::from(vol.index)) {
                *drawn = Some(vol.transform);
            }
        }
    }

    /// [`Self::draw_capture`] of the pixels in `limit` alone, when given,
    /// without settling: several views may share one [`CaptureState`] in a
    /// frame (the portal chains, each traced and published in turn).
    pub(super) fn draw_secondary(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        capture: &mut CaptureState,
        view: &CaptureView<'_>,
        limit: Option<[u32; 4]>,
    ) {
        if !self.drawable || self.sun_occlusion.is_none() || self.primary.is_none() {
            capture.last_groups.clear();
            return;
        }
        let size = [view.size[0].max(1), view.size[1].max(1)];
        capture.resize(&self.device, size);
        capture.ensure_buffers(
            &self.device,
            self.slot_capacity,
            (
                self.slot_capacity,
                self.leaf_growths,
                self.detail_capacity,
                self.footprint_epoch,
            ),
            self.volumes.len(),
        );
        let drawn_in = self.volumes_drawn();
        let order = self.traced_volumes(view.eye, view.view_proj, &drawn_in, view.space);
        if order.is_empty() {
            capture.last_groups.clear();
            return;
        }
        let drawn = self.drawn_set.list.len() as u32;
        let input = ViewInput {
            limit,
            frame: view.frame,
            eye: view.eye,
            view_proj: view.view_proj,
            prev_view_proj: view.prev_view_proj,
            jitter: view.jitter,
            size,
            near: view.near,
            sun: view.sun,
            drawn,
            ortho: None,
            mirrored: view.mirrored,
            clip_plane: eye_relative_clip_plane(view.clip_plane, view.eye_frame),
            space: view.space,
            sky_reach: self.own_sky_reach(view.sky_reach),
        };
        if capture.targets.sync_sky(&self.device, input.own_sky(), 0) {
            capture.gpu_cache.clear();
        }

        let mut prev = Vec::with_capacity(self.volumes.len());
        let mut moved = false;
        for vol in self.volumes.iter().flatten() {
            let idx = usize::from(vol.index);
            let last = capture.drawn_transform[idx].unwrap_or(vol.transform);
            moved |= last != vol.transform;
            prev.push((vol.index, last));
        }
        if moved {
            for &(index, last) in &prev {
                let vol = self.volumes[usize::from(index)].as_ref().unwrap();
                let motion =
                    view.prev_view_proj * world_moved_from(&vol.transform, &last, view.eye);
                self.uploads.write(
                    encoder,
                    &capture.motions,
                    u64::from(index) * 64,
                    bytemuck::cast_slice(&motion.to_cols_array()),
                );
            }
        }
        let traced = order.len() as u32;
        let prev_of = |index: u16| {
            prev.iter()
                .find(|(i, _)| *i == index)
                .map(|(_, t)| *t)
                .unwrap()
        };

        let camera = self.draw_params(&input, None, 0, traced, u32::from(moved));
        self.uploads
            .write(encoder, &capture.params, 0, bytemuck::bytes_of(&camera));
        if let Some(frame) = &self.atmosphere_frame {
            encoder.copy_buffer_to_buffer(
                frame,
                ATMOSPHERE_SUN_DISK,
                &capture.params,
                std::mem::offset_of!(DrawParams, sky) as u64 + 8,
                4,
            );
        }

        let form_index = order[0];
        let form_vol = self.volumes[usize::from(form_index)].as_ref().unwrap();
        fn make_vb<'a>(
            capture: &'a CaptureState,
            counters: &'a wgpu::Buffer,
            params: &'a wgpu::Buffer,
        ) -> ViewBuffers<'a> {
            ViewBuffers {
                params,
                cull_state: &capture.cull_state,
                cull_bins: &capture.cull_bins,
                draw_list: &capture.draw_list,
                seed_args: &capture.seed_args,
                counters,
                motions: &capture.motions,
            }
        }
        let camera_group = self.draw_group(
            &capture.gpu_cache,
            &capture.params,
            form_vol,
            make_vb(capture, &self.counters, &capture.params),
        );
        let scene_depth = view.scene_depth.unwrap_or(&self.no_scene_depth);
        let mut groups = Vec::with_capacity(order.len());
        for (pass, &index) in order.iter().enumerate() {
            let slot_idx = usize::from(index);
            let vol = self.volumes[slot_idx].as_ref().unwrap();
            let last = prev_of(index);
            let flags = u32::from(moved) | (u32::from(last != vol.transform) << 1);
            let params = self.draw_params(&input, Some((vol, last)), pass as u32, traced, flags);
            let vb = make_vb(capture, &self.counters, &capture.vol_params[slot_idx]);
            let group = self.trace_view(
                &capture.gpu_cache,
                encoder,
                vb,
                vol,
                &params,
                None,
                capture.targets.trace(),
                self.rounds,
                scene_depth,
                None,
                None,
                limit.is_some(),
            );
            groups.push((index, group, params.rect));
        }
        self.shade_and_denoise(
            encoder,
            &capture.gpu_cache,
            &capture.targets,
            &camera_group,
            &groups,
            form_index,
            size,
            scene_depth,
            0,
            None,
            &mut (),
        );
        capture.last_groups = groups;
        self.uploads.flush();
    }

    /// Publish a secondary view's traced hits into its G-buffer attachments.
    pub fn publish_capture(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        capture: &CaptureState,
        gbuffer: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
    ) {
        if !self.drawable || capture.last_groups.is_empty() {
            return;
        }
        self.publish_with_targets(
            encoder,
            &capture.gpu_cache,
            &capture.targets,
            &capture.last_groups,
            gbuffer,
            depth,
            inputs,
            None,
        );
    }

    /// [`Self::publish_capture`] of a portal chain's view into the frame's
    /// G-buffer, where the chain shows it.
    pub(super) fn publish_portal(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        capture: &CaptureState,
        gbuffer: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
        portal: &PortalPublish<'_>,
    ) {
        if !self.drawable || capture.last_groups.is_empty() {
            return;
        }
        self.publish_with_targets(
            encoder,
            &capture.gpu_cache,
            &capture.targets,
            &capture.last_groups,
            gbuffer,
            depth,
            inputs,
            Some(portal),
        );
    }

    #[expect(clippy::too_many_arguments)]
    fn shade_and_denoise(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        cache: &helio_core::gpu_cache::GpuCache,
        targets: &Targets,
        camera_group: &wgpu::BindGroup,
        groups: &[(u16, wgpu::BindGroup, [u32; 4])],
        form_index: u16,
        size: [u32; 2],
        scene_depth: &wgpu::TextureView,
        eye_index: usize,
        timing: Option<(&wgpu::QuerySet, &wgpu::Buffer, u32)>,
        stages: &mut dyn StageScopes,
    ) {
        let lighting_scope = helio_core::CpuScope::new("VoxelChunks: draw: sky & normals");
        stages.begin(encoder, "VoxelChunks: shade");
        let (distance, visibility, normal) = (
            cache.view(&targets.distance),
            cache.view(&targets.visibility),
            cache.view(&targets.normal),
        );
        let sky = targets
            .sky
            .as_ref()
            .map_or_else(|| self.no_sky.clone(), |sky| cache.view(&sky.samples));
        let shade_normals_group = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk shade normals"),
                layout: &self.layouts.shade_normals,
                entries: &[
                    view_entry(4, &distance),
                    view_entry(7, &visibility),
                    view_entry(13, &normal),
                    view_entry(16, &sky),
                    view_entry(27, scene_depth),
                ],
            },
        );
        let end = |index: u32| {
            timing.map(|(set, _, ring)| wgpu::ComputePassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(QUERIES * ring + index),
            })
        };
        if targets.sky.is_some() {
            let sky_group = cache.bind_group(
                &self.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk sky samples"),
                    layout: &self.layouts.sky_sample,
                    entries: &[
                        view_entry(4, &distance),
                        view_entry(7, &visibility),
                        view_entry(15, &sky),
                    ],
                },
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk sky samples"),
                timestamp_writes: None,
            });
            pass.set_bind_group(1, &sky_group, &[]);
            for (index, group, rect) in groups {
                let p = self.pipelines_of(*index);
                pass.set_bind_group(0, group, &[]);
                pass.set_pipeline(&p.sky_sample);
                let (x, y) = rect_groups(*rect, 32);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("chunk shade normals"),
                timestamp_writes: end(7),
            });
            pass.set_bind_group(1, &shade_normals_group, &[]);
            for (index, group, rect) in groups {
                pass.set_pipeline(&self.pipelines_of(*index).shade_normals);
                pass.set_bind_group(0, group, &[]);
                let (x, y) = rect_groups(*rect, 8);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        stages.end(encoder, "VoxelChunks: shade");
        drop(lighting_scope);
        helio_core::cpu_scope!("VoxelChunks: draw: denoise");
        stages.begin(encoder, "VoxelChunks: denoise");
        self.denoise(
            cache,
            targets,
            encoder,
            camera_group,
            self.pipelines_of(form_index),
            size,
            eye_index,
            timing,
        );
        stages.end(encoder, "VoxelChunks: denoise");
    }

    /// [`Self::draw`] for eye `eye_index` (0 the camera's, 1 a stereo
    /// pair's right), its writes uploaded.
    #[expect(clippy::too_many_arguments)]
    fn draw_for_eye(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        frame: u64,
        eye: DVec3,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        jitter: [Vec2; 2],
        near: f32,
        sun: Vec3,
        size: [u32; 2],
        scene_depth: Option<&wgpu::TextureView>,
        eye_index: usize,
        space: Option<u32>,
        stages: &mut dyn StageScopes,
    ) {
        if !self.drawable {
            return;
        }
        self.record_eye(
            encoder,
            frame,
            eye,
            view_proj,
            prev_view_proj,
            jitter,
            near,
            sun,
            size,
            scene_depth,
            eye_index,
            space,
            stages,
        );
        helio_core::cpu_scope!("VoxelChunks: draw: upload flush");
        self.uploads.flush();
    }

    #[expect(clippy::too_many_arguments)]
    fn record_eye(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        frame: u64,
        eye: DVec3,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        jitter: [Vec2; 2],
        near: f32,
        sun: Vec3,
        size: [u32; 2],
        scene_depth: Option<&wgpu::TextureView>,
        eye_index: usize,
        space: Option<u32>,
        stages: &mut dyn StageScopes,
    ) {
        let Some(primary) = self.primary else {
            self.last_groups = None;
            return;
        };
        // The stages' CPU cost (recording, not GPU time), so a profile names
        // the part of the draw that costs.
        let setup_scope = helio_core::CpuScope::new("VoxelChunks: draw: setup");
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(Targets::new(&self.device, size, self.plain_colour));
            // What was bound over the old targets goes with them.
            self.gpu_cache.clear();
        }
        // GI hits, meshes and fine cells see the sun by its occlusion pages
        // (`draw_sun_occlusion`; none drawn yet: lit, and meshes walk).
        if self.sun_occlusion.is_none() {
            let voxel = self.volumes[usize::from(primary)]
                .as_ref()
                .map_or(1.0, |v| v.grid.voxel_size());
            self.sun_occlusion = Some(SunOcclusion::new(&self.device, voxel, &self.sun_pages));
        }
        let eye_index = eye_index.min(1);
        let sky_reach = self.own_sky_reach(self.sky_reach);
        let targets = self.targets.as_mut().unwrap();
        let recoloured = targets.sync_plain_colour(&self.device, self.plain_colour);
        if targets.sync_sky(&self.device, sky_reach >= 0.0, eye_index) || recoloured {
            self.gpu_cache.clear();
        }
        if self.timing_now.is_none() {
            self.claim_timing(frame);
        }
        // The drawn chunks' slots, bucketed by volume when they changed; the GPU
        // culls each volume's slice (`cull_bin`) into its seed draw list.
        let drawn = self.drawn_set.list.len() as u32;
        self.sync_drawn_slots(encoder);
        let input = ViewInput {
            limit: None,
            frame,
            eye,
            view_proj,
            prev_view_proj,
            jitter,
            size,
            near,
            sun,
            drawn,
            ortho: None,
            mirrored: false,
            clip_plane: [0.0; 4],
            space,
            sky_reach,
        };
        let (moved, prev) = self.volume_motions(encoder, &input, eye_index);
        let timing_ring = self
            .timing_now
            .filter(|&r| r == (frame % TIMING_RING) as usize)
            .map(|r| r as u32);
        // The volumes in view, nearest first; their motion since the last
        // draw (the denoiser reprojects by it).
        let drawn_in = self.volumes_drawn();
        let order = self.traced_volumes(eye, view_proj, &drawn_in, space);
        if order.is_empty() {
            self.last_groups = None;
            return;
        }
        let traced = order.len() as u32;
        let prev_of = |index: u16| {
            prev.iter()
                .find(|(i, _)| *i == index)
                .map(|(_, t)| *t)
                .unwrap()
        };
        // The camera's own parameters (the world frame), for the denoiser.
        let camera = self.draw_params(&input, None, 0, traced, u32::from(moved));
        self.uploads
            .write(encoder, &self.params, 0, bytemuck::bytes_of(&camera));
        if let Some(frame) = &self.atmosphere_frame {
            encoder.copy_buffer_to_buffer(
                frame,
                ATMOSPHERE_SUN_DISK,
                &self.params,
                std::mem::offset_of!(DrawParams, sky) as u64 + 8,
                4,
            );
        }
        // The meshes' depth (the frame's size): the rays end there.
        let scene_depth_in = scene_depth;
        let form_index = order[0];
        let form_vol = self.volumes[usize::from(form_index)].as_ref().unwrap();
        let camera_group = self.draw_group(
            &self.gpu_cache,
            &self.params,
            form_vol,
            self.camera_view(form_vol),
        );
        drop(setup_scope);
        let trace_scope = helio_core::CpuScope::new("VoxelChunks: draw: trace");
        let mut groups: Vec<(u16, wgpu::BindGroup, [u32; 4])> = Vec::with_capacity(order.len());
        stages.begin(encoder, "VoxelChunks: trace");
        for (pass, &index) in order.iter().enumerate() {
            let vol = self.volumes[usize::from(index)].as_ref().unwrap();
            let last = prev_of(index);
            let flags = u32::from(moved) | (u32::from(last != vol.transform) << 1);
            let params = {
                helio_core::cpu_scope!("VoxelChunks: draw: trace: params");
                self.draw_params(&input, Some((vol, last)), pass as u32, traced, flags)
            };
            helio_core::cpu_scope!("VoxelChunks: draw: trace: record");
            let group = self.trace_view(
                &self.gpu_cache,
                encoder,
                self.camera_view(vol),
                vol,
                &params,
                None,
                self.targets.as_ref().unwrap().trace(),
                self.rounds,
                scene_depth_in.unwrap_or(&self.no_scene_depth),
                self.queries
                    .as_ref()
                    .zip(timing_ring)
                    .map(|((set, _), ring)| (set, ring)),
                None,
                false,
            );
            groups.push((index, group, params.rect));
        }
        // What these hits show orders the ground still wanted.
        let wanting = |v: &volumes::Volume| v.plan.waiting > 0;
        if eye_index == 0 && self.volumes.iter().flatten().any(wanting) {
            self.shown.record(
                &self.device,
                &self.gpu_cache,
                &self.uploads,
                encoder,
                &self
                    .base
                    .ready()
                    .expect("the world records with its pipelines ready")
                    .shown,
                &self
                    .gpu_cache
                    .view(&self.targets.as_ref().unwrap().visibility),
                size,
                frame,
            );
        }
        stages.end(encoder, "VoxelChunks: trace");
        drop(trace_scope);
        let ground = {
            helio_core::cpu_scope!("VoxelChunks: draw: cross volumes");
            self.cross_volumes(
                &self.gpu_cache,
                encoder,
                &input,
                &order,
                &drawn_in,
                &prev,
                |_, vol| &vol.views.cross,
                |_, vol| self.camera_view(vol),
            )
        };
        let scene_depth = scene_depth_in.unwrap_or(&self.no_scene_depth);
        let timing = self
            .queries
            .as_ref()
            .zip(timing_ring)
            .map(|((set, resolve), ring)| (set, resolve, ring));
        let targets = self.targets.as_ref().unwrap();
        self.shade_and_denoise(
            encoder,
            &self.gpu_cache,
            targets,
            &camera_group,
            &groups,
            form_index,
            size,
            scene_depth,
            eye_index,
            timing,
            stages,
        );
        if let Some((set, resolve, ring)) = timing {
            // Resolve offsets are 256-byte aligned.
            let at = u64::from(ring) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
            encoder.resolve_query_set(set, QUERIES * ring..QUERIES * ring + QUERIES, resolve, at);
            let slot = &mut self.timing_slots[ring as usize];
            encoder.copy_buffer_to_buffer(resolve, at, &slot.buffer, 0, u64::from(QUERIES) * 8);
            slot.frame = Some((frame, self.last_generated.0, self.last_generated.1));
            self.timing_now = None;
        }
        self.last_groups = Some(DrawGroups {
            volumes: groups,
            ground,
        });
        // The cut ray streams walk until the next draw: the camera's
        // (a stereo pair's left eye).
        if eye_index == 0 {
            helio_core::cpu_scope!("VoxelChunks: draw: ray cut");
            self.keep_ray_cut(encoder, &input, &prev, &drawn_in);
        }
    }

    /// The traces' counts since the last call (with
    /// `HELIO_VOXEL_CHUNKS_COUNT`).
    pub fn take_counts(&self) -> TraceCounts {
        let words: Vec<[u32; 4]> = self.read(&self.counters, 64);
        self.queue.write_buffer(&self.counters, 0, &[0u8; 1024]);
        TraceCounts {
            seeded: words[0][0],
            steps: words[0][1],
            hits: words[0][2],
            boxes: words[0][3],
            missed: words[2][0],
            missed_boxes: words[2][1],
            lost: words[2][2],
            lost_pixel: (words[3][2] & 0xffff, words[3][2] >> 16),
            lost_sites: [
                words[1][1],
                words[1][2],
                words[1][3],
                words[2][3],
                words[3][0],
                words[3][1],
                words[3][3],
            ],
            rock_ends: words[60][0],
            rock_pixel: (words[60][1] & 0xffff, words[60][1] >> 16),
            rock_node: [words[60][2], words[60][3], words[61][0], words[61][1]].map(|w| w as i32),
            surface_faces: words[63][0],
            ray_skips: std::array::from_fn(|k| f32::from_bits(words[40 + k / 4][k % 4])),
        }
    }

    /// The boxes the debug pixel's ray crossed (counting builds): the frame
    /// chunk's slot, the box's low corner in its cells, whether it is that
    /// chunk, its level; and its key and layer.
    pub fn pixel_trace(&self) -> Vec<(u32, [i32; 3], bool, u32, Option<NodeKey>)> {
        let words: Vec<[u32; 4]> = self.read(&self.counters, 64);
        let flat: Vec<u32> = words.iter().flatten().copied().collect();
        let n = flat[4] as usize;
        (0..n.min(24))
            .map(|c| {
                let w = &flat[16 + c * 5..21 + c * 5];
                let slot = w[0];
                let owner = self
                    .nodes
                    .iter()
                    .find(|(_, c)| c.slot == slot)
                    .map(|(k, _)| *k);
                (
                    slot,
                    [w[1] as i32, w[2] as i32, w[3] as i32],
                    w[4] & 1 != 0,
                    w[4] >> 1,
                    owner,
                )
            })
            .collect()
    }

    /// Where the last search past the top began (counting builds): face,
    /// level and cell. Read before `take_counts` (which clears it).
    pub fn lost_where(&self) -> (u8, u32, [i32; 3]) {
        let words: Vec<[u32; 4]> = self.read(&self.counters, 64);
        let w = words[50];
        (
            (w[0] & 0xff) as u8,
            w[0] >> 8,
            [w[1] as i32, w[2] as i32, w[3] as i32],
        )
    }

    /// World boxes (planet coordinates) whose drawn ground changed since the last
    /// call: where foliage is placed again (`chunks::ground`).
    pub fn take_ground_changes(&mut self) -> Vec<[DVec3; 2]> {
        std::mem::take(&mut self.ground_changes)
    }

    /// Answer foliage's ground queries (`chunks::ground`): `queries` (render space,
    /// `tiles.len()` tiles of `per_tile` each) walked down the drawn cut into `hits`, for
    /// the drawn eye at render-space `camera`. After [`Self::draw`] (its cut and
    /// bind group); recorded on `encoder`.
    ///
    /// Each tile's queries are walked from a little over the highest terrain `planet` has at the tile's corners and
    /// centre (overhangs included), the same segments below that. Features taller than
    /// that start the walk in them: no ground under a tree's trunk or in a building.
    ///
    /// Whether the queries were answered: not while the pipelines compile, before
    /// the primary volume's cut is drawn, or while the terrain under a tile is being
    /// made (a frame does not make it), when `hits` is left as it was and the asker
    /// asks again (`helio_foliage_api::GroundLink::answer` is for answered batches).
    #[must_use]
    pub fn probe_ground(
        &mut self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        queries: &wgpu::Buffer,
        hits: &wgpu::Buffer,
        tiles: &[helio_foliage_api::AskedTile],
        planet: &Planet,
        camera: Vec3,
    ) -> bool {
        if !self.drawable {
            return false;
        }
        // Foliage is tiled on the primary volume: its walks in its frame.
        let Some(primary) = self.primary else {
            return false;
        };
        let Some((_, group, _)) = self
            .last_groups
            .as_ref()
            .and_then(|g| g.volumes.iter().find(|(i, ..)| *i == primary).cloned())
        else {
            return false;
        };
        let vol = self.volumes[usize::from(primary)].as_mut().unwrap();
        let (grid, transform) = (vol.grid, vol.transform);
        let queries_in_all = tiles
            .iter()
            .take(PROBE_TILES)
            .map(|t| t.first + t.count)
            .max()
            .unwrap_or(0);
        let margin = planet.overhang_height() + PROBE_MARGIN_M;
        let mut waiting = false;
        // Each tile's corners and centre, as base columns `(face, i, j)`.
        let corners: Vec<[(u8, i32, i32); 5]> = tiles
            .iter()
            .take(PROBE_TILES)
            .map(|t| {
                // The tile's frame in the volume's.
                let f = &helio_foliage_api::TileFrame {
                    origin: transform.to_local(t.frame.origin),
                    axis_u: transform.dir_to_local(t.frame.axis_u),
                    axis_v: transform.dir_to_local(t.frame.axis_v),
                    up: transform.dir_to_local(t.frame.up),
                };
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)].map(|(u, v)| {
                    let (cell, _) = grid.locate(f.origin + f.axis_u * u + f.axis_v * v);
                    if !planet.has_column_height(cell.face, cell.i, cell.j, 0)
                        && !vol.regions.is_made(planet, cell)
                    {
                        waiting = true;
                    }
                    (cell.face, cell.i, cell.j)
                })
            })
            .collect();
        if waiting {
            // No plan may be asking: nothing else sends these.
            vol.regions.send_asks();
            return false;
        }
        if corners.is_empty() || queries_in_all == 0 {
            return true;
        }
        // A column's height is a walk of the terrain's noise, and a camera
        // crossing new ground asks for thousands in one frame: a frame works
        // out what its time allows, and the batch is asked again for the rest.
        let mut columns: Vec<(u8, i32, i32)> = corners.iter().flatten().copied().collect();
        columns.sort_unstable();
        columns.dedup();
        columns.retain(|&(face, i, j)| !planet.has_column_height(face, i, j, 0));
        if !columns.is_empty() {
            helio_core::cpu_scope!("VoxelChunks: ground columns");
            if !columns_before(&columns, Instant::now() + PROBE_BUDGET, |(face, i, j)| {
                planet.column_height(face, i, j, 0);
            }) {
                return false;
            }
        }
        let places: Vec<[f32; 2]> = tiles
            .iter()
            .zip(&corners)
            .map(|(t, corners)| {
                // The natural column's top, not `column_top_bound`: the probe
                // walks from the first drawn chunk under its start, and a
                // bound tens of metres over the ground (the field's cheap
                // estimate) starts it in air no chunk covers, where the
                // few steps down never reach one: no ground near the eye.
                // The margin over it holds the overhangs.
                let top = corners
                    .iter()
                    .map(|&(face, i, j)| {
                        grid.layer_radius(f64::from(planet.column_top(face, i, j, 0)))
                            - grid.radius()
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                [
                    f32::from_bits(t.first),
                    (t.start_height - (top + margin)).max(0.0) as f32,
                ]
            })
            .collect();
        self.queue
            .write_buffer(&self.probe_tiles, 0, bytemuck::cast_slice(&places));
        let frame = ground::ProbeFrame {
            eye: [camera.x, camera.y, camera.z, 0.0],
            counts: [queries_in_all, places.len() as u32, 0, 0],
        };
        self.queue
            .write_buffer(&self.probe_frame, 0, bytemuck::bytes_of(&frame));
        let probe_group = self.gpu_cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk ground probes"),
                layout: &self.layouts.ground,
                entries: &[
                    entry(58, &self.probe_frame),
                    entry(59, queries),
                    entry(60, hits),
                    entry(61, &self.probe_tiles),
                ],
            },
        );
        let count = queries_in_all;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chunk ground probes"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &group, &[]);
        pass.set_bind_group(1, &probe_group, &[]);
        pass.set_pipeline(&self.form_pipelines(Form::of(&grid)).ground_probe);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        // The other volumes near the eye, where they stand on that ground or
        // hold it (`ground_probe_cross`).
        for (index, group) in self.last_groups.iter().flat_map(|g| &g.ground) {
            pass.set_bind_group(0, group, &[]);
            pass.set_pipeline(&self.cross_pipelines(*index).ground_probe);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        true
    }

    /// Boxes the last volume traced drew: from outside, from inside (reads
    /// the cull back: diagnostics).
    pub fn drawn(&self) -> (u32, u32) {
        let counts: Vec<u32> = self.read(&self.cull_state, 2);
        (counts[1] - counts[0], counts[0])
    }

    /// This frame's timestamp slot, when it is free again (its last
    /// frame's times were read).
    fn claim_timing(&mut self, frame: u64) {
        let ring = (frame % TIMING_RING) as usize;
        self.timing_now = self
            .timing_slots
            .get(ring)
            .filter(|t| t.frame.is_none() && t.ready.is_none())
            .map(|_| ring);
    }

    /// Shade volume `id` with `appearance` (the terrain's materials and
    /// detail) and the scene materials `textures` names.
    pub fn set_appearance(
        &mut self,
        id: VolumeId,
        appearance: &crate::engine::TerrainAppearance,
        textures: &[crate::engine::MaterialTextures],
    ) {
        let Some(vol) = self
            .volumes
            .get_mut(usize::from(id.0))
            .and_then(Option::as_mut)
        else {
            return;
        };
        vol.textured = !textures.is_empty();
        self.queue.write_buffer(
            &vol.materials,
            0,
            bytemuck::bytes_of(&*crate::engine::material_table(
                appearance,
                textures,
                &vol.shapes,
            )),
        );
    }

    /// Whether volume `index`'s materials show any of the scene's.
    fn shows_textures(&self, index: u16) -> bool {
        self.volumes[usize::from(index)]
            .as_ref()
            .is_some_and(|v| v.textured)
    }

    /// The last draw's hits into Helio's gbuffer (`helio_frame_api::gbuffer::TARGET_FORMATS`)
    /// and depth (Depth32Float, tested against what is there).
    pub fn publish(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        gbuffer: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
    ) {
        self.publish_scene(encoder, gbuffer, depth, None);
    }

    /// 4c. The sky denoiser (`chunk_draw.wgsl`): the sky's history and two
    /// filter passes into the gbuffer's sky visibility target.
    #[expect(clippy::too_many_arguments)]
    fn denoise(
        &self,
        cache: &helio_core::gpu_cache::GpuCache,
        targets: &Targets,
        encoder: &mut helio_core::CommandRecorder<'_>,
        group: &wgpu::BindGroup,
        pipelines: &volumes::DrawPipelines,
        size: [u32; 2],
        eye_index: usize,
        timing: Option<(&wgpu::QuerySet, &wgpu::Buffer, u32)>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chunk sky denoise"),
            timestamp_writes: timing.map(|(set, _, ring)| wgpu::ComputePassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(QUERIES * ring + 11),
            }),
        });
        // No sky rays, nothing to denoise (the pass still writes its time:
        // every query of a frame is resolved).
        let Some(sky) = &targets.sky else {
            return;
        };
        let kept = sky.eyes[eye_index.min(1)]
            .as_ref()
            .expect("the drawn eye's history (Targets::sync_sky)");
        let now = (kept.frames & 1) as usize;
        let last = 1 - now;
        let (distance, visibility, normal) = (
            cache.view(&targets.distance),
            cache.view(&targets.visibility),
            cache.view(&targets.normal),
        );
        let (history, history_last, geometry, geometry_last) = (
            &kept.terms[now],
            &kept.terms[last],
            &kept.geometry[now],
            &kept.geometry[last],
        );
        let filtered = &sky.filtered;
        let temporal = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk sky history"),
                layout: &self.layouts.temporal,
                entries: &[
                    view_entry(4, &distance),
                    view_entry(7, &visibility),
                    view_entry(29, &normal),
                    entry(42, history_last),
                    entry(43, geometry_last),
                    entry(44, history),
                    entry(45, geometry),
                    entry(48, &filtered[0]),
                ],
            },
        );
        let first = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk sky filter"),
                layout: &self.layouts.filter,
                entries: &[
                    view_entry(4, &distance),
                    entry(46, &filtered[0]),
                    entry(47, geometry),
                    entry(48, &filtered[1]),
                ],
            },
        );
        let second = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk sky filter"),
                layout: &self.layouts.filter,
                entries: &[
                    view_entry(4, &distance),
                    entry(46, &filtered[1]),
                    entry(47, geometry),
                    entry(48, &filtered[0]),
                ],
            },
        );
        let resolve = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk sky resolve"),
                layout: &self.layouts.resolve_sky,
                entries: &[
                    view_entry(4, &distance),
                    view_entry(7, &visibility),
                    view_entry(29, &normal),
                    entry(46, &filtered[0]),
                    entry(47, geometry),
                    view_entry(2, &cache.view(&targets.colour)),
                    view_entry(49, &cache.view(&sky.visibility)),
                ],
            },
        );
        // 16x16 pixels a workgroup.
        pass.set_bind_group(0, group, &[]);
        for (pipeline, bind) in [
            (&pipelines.temporal, &temporal),
            (&pipelines.filter[0], &first),
            (&pipelines.filter[1], &second),
            (&pipelines.resolve_sky, &resolve),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, bind, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(16), size[1].div_ceil(16), 1);
        }
    }

    /// The sun's angular radius (radians; Earth's by default) where no
    /// atmosphere frame gives one: its shadows' penumbrae.
    pub fn set_sun_angular_radius(&mut self, radians: f32) {
        self.sun_angular_radius = radians;
    }

    /// The host's atmosphere frame (helio-pass-sky's `atmosphere_frame`):
    /// its sun disk's angular radius, read on the GPU, sizes the shadows'
    /// penumbrae.
    pub fn set_atmosphere_frame(&mut self, frame: Option<wgpu::Buffer>) {
        self.atmosphere_frame = frame;
    }

    /// How far each pixel's sky rays walk (metres: where the frame's
    /// indirect diffuse resolves occlusion, `ChunkPass::set_sky_reach`;
    /// none: [`LightingConfig::sky_range_cells`]).
    pub fn set_sky_reach(&mut self, reach: Option<f32>) {
        self.sky_reach = reach;
    }

    /// The sky rays a view's pixels cast (`ViewInput::sky_reach`) in a frame
    /// whose indirect diffuse resolves occlusion from `reach` metres. One
    /// that resolves it nearer than half the smallest voxel (GI's rays from
    /// the pixels themselves) leaves nothing a cube could add, so the
    /// terrain casts none and denoises none: what is nearest to a face, its
    /// corners, `voxel_surface` holds without noise. The plain-colour
    /// preview is lit by nothing else and keeps them.
    fn own_sky_reach(&self, reach: Option<f32>) -> f32 {
        let voxel = self
            .volumes
            .iter()
            .flatten()
            .map(|v| v.grid.voxel_size() as f32)
            .fold(f32::INFINITY, f32::min);
        match reach {
            Some(reach) if !self.plain_colour && reach < 0.5 * voxel => NO_SKY_RAYS,
            reach => reach.unwrap_or(0.0),
        }
    }

    /// How surfaces are lit from the next draw on.
    pub fn set_lighting(&mut self, lighting: LightingConfig) {
        self.lighting = lighting;
    }

    /// Where the drawn ground changed since the last take, for the lamps'
    /// shadows ([`rays::RayLink::push_ground`]).
    pub(super) fn take_lamp_changes(&mut self) -> Vec<[DVec3; 8]> {
        std::mem::take(&mut self.lamp_changes)
    }

    /// The cut drawn last, enriched with the host's cached scene material
    /// bind groups.
    pub fn ray_cut_with_scene(
        &self,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
    ) -> Option<std::sync::Arc<rays::RayCut>> {
        let cut = self.ray_cut.as_ref()?;
        let scene = self.scene_bind_groups(inputs);
        Some(match scene {
            Some(groups) => std::sync::Arc::new(rays::RayCut {
                scene: Some(groups),
                ..(**cut).clone()
            }),
            None => cut.clone(),
        })
    }

    /// Resolves and caches the scene-material and water-shore bind groups for
    /// `inputs` when the texture table fits.
    fn scene_bind_groups(
        &self,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
    ) -> Option<(wgpu::BindGroup, wgpu::BindGroup)> {
        self.scene
            .as_ref()?
            .bind(&self.device, &self.gpu_cache, inputs?)
    }

    /// [`Self::publish`], textured by the host's scene materials where
    /// `inputs` are given, a map is set and the device supports them.
    pub fn publish_scene(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        gbuffer: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
    ) {
        if !self.drawable {
            return;
        }
        let Some(targets) = &self.targets else { return };
        let Some(groups) = &self.last_groups else {
            return;
        };
        self.publish_with_targets(
            encoder,
            &self.gpu_cache,
            targets,
            &groups.volumes,
            gbuffer,
            depth,
            inputs,
            None,
        );
    }

    /// Notes in `demand` (the materials' texture-demand buffer, one word a table
    /// slot) which mip of each scene texture the hits the last
    /// [`Self::publish_scene`] showed are read at: one pixel of each `divisor` by
    /// `divisor` block (`feedback` is the table's `helio_mats::feedback::TextureFeedbackParams`, whose
    /// block side the kernel reads), `scene_demand`, so what it costs follows the
    /// pixels the terrain covers
    /// and nothing that exists beyond them (not the chunks, not the volumes'
    /// extent). Returns whether it recorded anything: no (nothing is drawn,
    /// the form has no scene materials, or no material map is written yet)
    /// is not a measurement, and the host must not read it as "nothing is
    /// needed" (`helio_mats::feedback::note_drawn_at`).
    pub fn record_scene_demand(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        demand: &wgpu::Buffer,
        feedback: &wgpu::Buffer,
        divisor: u32,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
    ) -> bool {
        if !self.drawable {
            return false;
        }
        let (Some(targets), Some(groups)) = (&self.targets, &self.last_groups) else {
            return false;
        };
        let Some((textures, _)) = self.scene_bind_groups(inputs) else {
            return false;
        };
        let cache = &self.gpu_cache;
        let hits = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk texture demand hits"),
                layout: &self.layouts.demand_hits,
                entries: &[
                    view_entry(4, &cache.view(&targets.distance)),
                    view_entry(7, &cache.view(&targets.visibility)),
                    view_entry(14, &cache.view(&targets.normal)),
                ],
            },
        );
        let noted = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk texture demand"),
                layout: &self.layouts.demand,
                entries: &[entry(1, demand), entry(2, feedback)],
            },
        );
        let mut recorded = false;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chunk texture demand"),
            timestamp_writes: None,
        });
        pass.set_bind_group(1, &hits, &[]);
        pass.set_bind_group(2, &textures, &[]);
        pass.set_bind_group(3, &noted, &[]);
        for (index, group, rect) in &groups.volumes {
            let Some(pipeline) = &self.pipelines_of(*index).scene_demand else {
                continue;
            };
            if rect[2] <= rect[0] || rect[3] <= rect[1] || !self.shows_textures(*index) {
                continue;
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            // One thread a block of `divisor` pixels a side, eight threads a workgroup.
            let (x, y) = rect_groups(*rect, 8 * divisor.max(1));
            pass.dispatch_workgroups(x, y, 1);
            recorded = true;
        }
        recorded
    }

    #[expect(clippy::too_many_arguments)]
    fn publish_with_targets(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        cache: &helio_core::gpu_cache::GpuCache,
        targets: &Targets,
        volumes: &[(u16, wgpu::BindGroup, [u32; 4])],
        gbuffer: [&wgpu::TextureView; 8],
        depth: &wgpu::TextureView,
        inputs: Option<scene::SceneMaterialInputs<'_>>,
        portal: Option<&PortalPublish<'_>>,
    ) {
        let sky = targets
            .sky
            .as_ref()
            .map_or_else(|| self.no_sky.clone(), |sky| cache.view(&sky.visibility));
        let distance = cache.view(&targets.distance);
        let visibility = cache.view(&targets.visibility);
        let normal = cache.view(&targets.normal);
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&distance),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&visibility),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&normal),
            },
            view_entry(28, &sky),
            view_entry(25, &self.uv_grid_view),
            wgpu::BindGroupEntry {
                binding: 26,
                resource: wgpu::BindingResource::Sampler(&self.uv_grid_sampler),
            },
        ];
        if let Some(portal) = portal {
            entries.push(wgpu::BindGroupEntry {
                binding: 50,
                resource: portal.chains.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 51,
                resource: portal.stages.as_entire_binding(),
            });
            entries.push(view_entry(52, portal.mask));
        }
        let resolve_group = cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunk gbuffer"),
                layout: match portal {
                    Some(_) => &self.layouts.resolve_portal,
                    None => &self.layouts.resolve,
                },
                entries: &entries,
            },
        );

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("chunk gbuffer"),
            color_attachments: &gbuffer.map(loaded),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let shore = inputs.is_some_and(|i| i.water_shore_fields.is_some());
        let scene_group = self.scene_bind_groups(inputs);
        if let Some((textures, shore_params)) = &scene_group {
            pass.set_bind_group(2, textures, &[]);
            pass.set_bind_group(3, shore_params, &[]);
        }
        pass.set_bind_group(1, &resolve_group, &[]);
        // Each volume's hits by its own draw (its frame, its materials).
        for (index, group, rect) in volumes {
            let pipelines = self.pipelines_of(*index);
            // Only a volume that shows a scene material, or a shore's swash,
            // pays for reading them.
            let reads_scene = shore || self.shows_textures(*index);
            let (textured, plain) = match portal {
                Some(_) => (&pipelines.publish_portal_scene, &pipelines.publish_portal),
                None => (&pipelines.publish_scene, &pipelines.publish),
            };
            match (textured, &scene_group) {
                (Some(textured), Some(_)) if reads_scene => pass.set_pipeline(textured),
                _ => pass.set_pipeline(plain),
            }
            pass.set_bind_group(0, group, &[]);
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                continue;
            }
            pass.set_scissor_rect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
            let chain = portal.map_or(0, |portal| portal.chain);
            pass.draw(0..3, chain..chain + 1);
        }
    }

    /// Frames whose GPU times came back since the last call.
    pub fn take_timings(&mut self) -> Vec<FrameTimings> {
        std::mem::take(&mut self.timings)
    }

    /// Every resident node generated again (benchmarks: the same work
    /// each time), drawn as it is meanwhile.
    pub fn regenerate_all(&mut self) {
        let keys: Vec<NodeKey> = self.nodes.keys().copied().collect();
        for key in keys {
            if let Some(vol) = self.volumes[usize::from(key.volume)].as_mut() {
                vol.stale.insert(key);
            }
        }
    }

    /// The footprints the pool keeps with their slots, and the buffer of
    /// their placements (`CompiledFeatures::stride` word pairs a slot, a
    /// footprint's near spawns' squares as its level lays them out): what
    /// tests compare with the CPU's.
    pub fn footprint_placements(&self, id: VolumeId) -> (Vec<(Footprint, u32)>, &wgpu::Buffer) {
        let vol = self.volume(id).expect("a volume of this world");
        (
            vol.pool
                .slots
                .iter()
                .map(|(&fp, &slot)| (fp, slot))
                .collect(),
            &vol.tile_placements,
        )
    }
}

/// Groups `slots` by volume index (from `slot_keys[slot][0] >> 16`), returning
/// the packed slot array and each volume's `(offset, count)` slice.
fn bucket_drawn_slots(
    slots: impl IntoIterator<Item = u32, IntoIter: Clone>,
    slot_keys: &[[i32; 4]],
    volumes: usize,
) -> (Vec<u32>, Vec<(u32, u32)>) {
    let iter = slots.into_iter();
    let mut ranges = vec![(0u32, 0u32); volumes];
    for slot in iter.clone() {
        let Some(key) = slot_keys.get(slot as usize) else {
            continue;
        };
        if key[0] < 0 {
            continue;
        }
        let vol = ((key[0] as u32) >> 16) as usize;
        if let Some(range) = ranges.get_mut(vol) {
            range.1 += 1;
        }
    }
    let mut cursor = 0u32;
    for range in &mut ranges {
        range.0 = cursor;
        cursor += range.1;
    }
    let mut out = vec![0u32; cursor as usize];
    let mut cursors: Vec<u32> = ranges.iter().map(|&(offset, _)| offset).collect();
    for slot in iter {
        let Some(key) = slot_keys.get(slot as usize) else {
            continue;
        };
        if key[0] < 0 {
            continue;
        }
        let vol = ((key[0] as u32) >> 16) as usize;
        if let Some(at) = cursors.get_mut(vol) {
            out[*at as usize] = slot;
            *at += 1;
        }
    }
    (out, ranges)
}

#[cfg(test)]
mod tests {
    use super::{moved_from, world_moved_from, CostLine, GenCost};
    use glam::{DVec3, Mat4};

    /// A batch's fixed part apart from its tiles': batches of spread sizes
    /// find both; batches of one size find neither (no line).
    #[test]
    fn generation_cost_separates_a_batch_from_its_tiles() {
        let mut line = CostLine::EMPTY;
        for n in 0..200 {
            let tiles = 8 + (n * 37) % 120;
            line.add(tiles as f64, 0.2 + 0.01 * tiles as f64);
        }
        let (fixed, per) = line.fit().unwrap();
        assert!(
            (fixed - 0.2).abs() < 1e-6 && (per - 0.01).abs() < 1e-8,
            "{fixed} {per}"
        );
        let mut same = CostLine::EMPTY;
        for _ in 0..50 {
            same.add(14.0, 0.34);
        }
        assert!(same.fit().is_none());
        // Its budget: a 3 ms frame holds 280 such tiles, not the 75 their
        // small batches' average (0.04 ms) would allow.
        let cost = GenCost {
            tiles: line,
            chunks: CostLine::EMPTY,
            chunk: 0.0,
            ..GenCost::PRIOR
        };
        let (fixed, tile, _) = cost.model();
        assert_eq!(((3.0 - fixed) / tile).round(), 280.0);
    }

    /// Both shaders parse and validate as naga sees them, for spheres and
    /// planes, blocks and smooth, plain and counting builds (no GPU needed).
    #[test]
    fn chunk_shaders_validate() {
        let planet = crate::Planet::new(crate::PlanetRecipe::default()).unwrap();
        let program = planet.field().program();
        for form in crate::engine::Form::ALL {
            for counting in [false, true] {
                let [generate, (label, draw)] =
                    super::shader_sources(form, &program, false, counting);
                // The draw again with the scene materials spliced in.
                let textured = (
                    "chunk draw (scene materials)",
                    super::scene::scene_source(&draw, 64),
                );
                let verify = (
                    "terrain verification",
                    crate::engine::verify_source(form, &program, false),
                );
                for (label, source) in [generate, (label, draw), textured, verify] {
                    // HELIO_DUMP_SHADERS=<dir>: the sources, for offline tools.
                    if let Some(dir) = std::env::var_os("HELIO_DUMP_SHADERS") {
                        let name = format!("{label} {form} {counting}.wgsl").replace(' ', "_");
                        std::fs::write(std::path::Path::new(&dir).join(name), &source).unwrap();
                    }
                    let module = naga::front::wgsl::parse_str(&source)
                        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| {
                        panic!(
                            "{label} ({form}, counting {counting}): {}",
                            e.emit_to_string(&source)
                        )
                    });
                }
            }
        }
    }

    /// A moving, spinning volume's points far from the origin: the last
    /// frame's position of a point the eye sees, by the matrices the draw
    /// and the denoiser use, is where the last transform put it (relative
    /// to this frame's eye), to a millimetre at 10 000 km.
    #[test]
    fn moved_points_project_from_where_they_were() {
        use crate::volume::VolumeTransform;
        use glam::DQuat;
        let now = VolumeTransform::new(
            DVec3::new(1.0e7, -2.0e6, 3.5e6),
            DQuat::from_axis_angle(DVec3::new(0.2, 1.0, -0.4).normalize(), 0.8),
        );
        let prev = VolumeTransform::new(
            now.position - DVec3::new(31.0, -4.5, 12.25),
            DQuat::from_axis_angle(DVec3::new(0.2, 1.0, -0.4).normalize(), 0.79999),
        );
        let eye = now.to_world(DVec3::new(6_371_002.0, 5.0, -3.0));
        let local_eye = now.to_local(eye);
        for local in [
            DVec3::new(6_371_000.0, 2.0, 4.0),
            DVec3::new(6_370_990.0, -7.0, 1.0),
        ] {
            let was = prev.to_world(local) - eye;
            let by_local = moved_from(&prev, local_eye, eye)
                .transform_point3((local - local_eye).as_vec3())
                .as_dvec3();
            assert!(by_local.distance(was) < 1e-3, "{by_local} {was}");
            let by_world = world_moved_from(&now, &prev, eye)
                .transform_point3((now.to_world(local) - eye).as_vec3())
                .as_dvec3();
            assert!(by_world.distance(was) < 1e-3, "{by_world} {was}");
        }
        // Still: the identity.
        let still = world_moved_from(&now, &now, eye);
        assert!(still.abs_diff_eq(Mat4::IDENTITY, 1e-6), "{still}");
    }

    #[test]
    fn bucket_drawn_slots_partitions_by_volume() {
        // 3 volumes: volume 0 has 2 slots, volume 1 has 0, volume 2 has 3.
        let mut slot_keys = vec![[-1, 0, 0, 0]; 10];
        let key_for = |vol: i32| [(vol << 16) | 1, 0, 0, 0];
        slot_keys[1] = key_for(2);
        slot_keys[3] = key_for(0);
        slot_keys[4] = key_for(2);
        slot_keys[7] = key_for(0);
        slot_keys[9] = key_for(2);

        let (packed, ranges) = super::bucket_drawn_slots([1, 3, 4, 7, 9], &slot_keys, 3);
        assert_eq!(ranges, vec![(0, 2), (2, 0), (2, 3)]);
        assert_eq!(&packed[0..2], &[3, 7]);
        assert_eq!(&packed[2..5], &[1, 4, 9]);
    }

    #[test]
    fn resolve_pick_hit_uses_snapshot_across_slot_eviction() {
        let key = super::NodeKey {
            volume: 1,
            face: 2,
            level: 3,
            cx: 4,
            cy: -5,
            cz: 6,
        };
        let mut live_slot_keys = vec![[-1, 0, 0, 0], key.table_key()];
        let mut live_volume_tags = vec![Some(10), Some(42)];

        // Snapshot taken at copy_picks time.
        let snap_keys = live_slot_keys.clone();
        let snap_tags = live_volume_tags.clone();

        // Simulate eviction/reuse of slot 1 and removal of volume 1 before readback finishes.
        live_slot_keys[1] = super::NodeKey {
            volume: 0,
            face: 0,
            level: 0,
            cx: 99,
            cy: 99,
            cz: 99,
        }
        .table_key();
        live_volume_tags[1] = None;

        // cell: local=(5, 6, 7), axis=1, down=true, mat=11
        let cell = 5u32 | (6u32 << 6) | (7u32 << 12) | (1u32 << 18) | (1u32 << 20) | (11u32 << 21);
        let hit = super::ChunkWorld::resolve_pick_hit(&snap_keys, &snap_tags, [1, cell], 12.5)
            .expect("snapshot resolves original pick");
        assert_eq!(hit.volume, 42);
        assert_eq!(hit.level, 3);
        assert_eq!(hit.material, 11);
        assert_eq!(
            hit.cell,
            crate::grid::Cell::new(2, 4 * 64 + 5, -5 * 64 + 6, 6 * 64 + 7)
        );
        assert!(super::ChunkWorld::resolve_pick_hit(
            &live_slot_keys,
            &live_volume_tags,
            [1, cell],
            12.5
        )
        .is_some_and(|wrong| wrong.volume != 42));
    }

    #[test]
    fn pick_generating_volume_prioritizes_primary_without_starving_others() {
        use super::{pick_generating_volume, GenTurns};
        /// Who generates in `frames` frames.
        fn picked(
            indices: &[u16],
            frames: usize,
            has_urgent: impl Fn(u16) -> bool,
            wants_gen: impl Fn(u16) -> bool,
        ) -> Vec<u16> {
            let mut turns = GenTurns::default();
            let pick = |_| {
                let picked = pick_generating_volume(
                    indices,
                    Some(indices[0]),
                    turns,
                    &has_urgent,
                    &wants_gen,
                );
                let (volume, next) = picked.unwrap();
                turns = next;
                volume
            };
            (0..frames).map(pick).collect()
        }

        // 1. Single volume always selects itself.
        assert_eq!(picked(&[5], 4, |_| false, |_| true), [5; 4]);
        assert_eq!(picked(&[5], 4, |_| true, |_| true), [5; 4]);

        // 2. Primary + 3 background volumes all wanting generation: primary gets 2 of
        // every 3 turns, while background volumes cycle cleanly in round-robin order.
        let indices = [0u16, 1, 2, 3];
        assert_eq!(
            picked(&indices, 9, |_| false, |_| true),
            [0, 0, 1, 0, 0, 2, 0, 0, 3]
        );

        // 3. Urgent edits on a background volume preempt normal primary generation,
        // but not for as long as they go on.
        assert_eq!(
            picked(&indices, 8, |i| i == 2, |i| i == 0 || i == 2),
            [2, 2, 2, 0, 2, 2, 2, 0]
        );
        // With nothing else to do, all turns are theirs.
        assert_eq!(picked(&indices, 6, |i| i == 2, |i| i == 2), [2; 6]);

        // 4. When primary is idle, background volumes get every turn in round-robin.
        assert_eq!(picked(&indices, 3, |_| false, |i| i != 0), [1, 2, 3]);
    }

    /// Every point of a face is at its own index from the eye, wherever the
    /// eye is: from behind a face, half of it came a whole turn off, and
    /// showed as bare rock at a moon's limb.
    #[test]
    fn a_face_seen_from_behind_it_is_in_its_place() {
        use super::{FaceEye, Grid};
        let grid = Grid::new(1_737_400.0, 0.1).unwrap();
        let cells = f64::from(grid.cells());
        let delta = std::f64::consts::FRAC_PI_2 / cells;
        for eye in [
            DVec3::new(0.0, 5_741_400.0, 100_000.0),
            DVec3::new(-3.0, 5_741_400.0, -100_000.0),
            DVec3::new(2_100_000.0, 1_900_000.0, -2_000_000.0),
        ] {
            for face in 0..6 {
                let [n, a, b] = crate::grid::face_axes(face);
                let on = FaceEye::new(&grid, face, eye);
                for p in 0..81 {
                    let index = [p % 9, p / 9].map(|p| cells * f64::from(p) / 8.0);
                    let ground = grid.position(face, [index[0], index[1], 0.0]);
                    // As `grid_ray` and `grid_at` find it.
                    let org = ground - eye;
                    for (axis, along) in [a, b].into_iter().enumerate() {
                        let [c, s, r, frac] = on.index[axis].map(f64::from);
                        let (o, normal) = (org.dot(along), org.dot(n));
                        let across = o * c - normal * s;
                        let angle = across.atan2(r + o * s + normal * c);
                        let at = f64::from(on.cell[axis]) + frac + angle / delta;
                        let off = (at - index[axis]).abs() / cells;
                        assert!(off < 1e-6, "face {face} {eye:?}: {at} for {}", index[axis]);
                    }
                }
            }
        }
    }

    /// A tile is never thought farther than its nearest point, or ground
    /// before the horizon passes for ground behind it: a tile's first corner
    /// may be nearer its middle than the others.
    #[test]
    fn a_tile_is_never_thought_farther_than_it_is() {
        use super::{Footprint, Grid, CHUNK};
        let grid = Grid::new(1_737_400.0, 0.1).unwrap();
        let cells = f64::from(grid.cells());
        let top = (cells / f64::from(CHUNK)).log2().ceil() as u32;
        let range = |level: u32| (-(20_000 >> level) - 1, (20_000 >> level) + 1);
        for eye in [
            DVec3::new(0.0, 5_741_400.0, 100_000.0),
            DVec3::new(2_100_000.0, 1_900_000.0, -2_000_000.0),
            DVec3::new(-1_800_000.0, 30_000.0, 10_000.0),
        ] {
            let eye = super::Eye::new(&grid, eye);
            for level in [top - 1, top - 2, top - 4] {
                let s = f64::from(1u32 << level);
                let w = f64::from(CHUNK) * s;
                let tiles = (cells / w).ceil() as i32;
                for n in 0..tiles * tiles * 6 {
                    let tile = Footprint {
                        volume: 0,
                        face: (n / (tiles * tiles)) as u8,
                        level,
                        cx: n % tiles,
                        cy: n / tiles % tiles,
                    };
                    let (lo, hi) = range(level);
                    let nearest = (0..17 * 17 * 2)
                        .map(|p| {
                            let at = |c: i32, p: i32| {
                                (f64::from(c) * w + w * f64::from(p) / 16.0).min(cells)
                            };
                            let k = if p < 17 * 17 { lo } else { hi };
                            let (i, j) = (at(tile.cx, p % 17), at(tile.cy, p / 17 % 17));
                            let point = grid.position(tile.face, [i, j, f64::from(k) * s]);
                            (point - eye.position).length()
                        })
                        .fold(f64::INFINITY, f64::min);
                    let thought = super::tile_distance(&grid, tile, (lo, hi), &eye);
                    // The near frame's own error: 1 % at its reach.
                    assert!(thought <= nearest * 1.02, "{tile:?}: {thought} > {nearest}");
                }
            }
        }
    }

    #[test]
    fn local_clip_plane_matches_frame_space_signed_distance() {
        use glam::Vec3;

        let clip_frame = [0.6f32, 0.8, 0.0, -12.0];
        let eye_frame = Vec3::new(15.0, 22.0, -7.0);
        let rot = glam::DQuat::from_euler(glam::EulerRot::YXZ, 0.45, -0.3, 0.8);
        let local = super::local_clip_plane(clip_frame, eye_frame, rot);

        let n_world = Vec3::from_slice(&clip_frame[..3]);
        let len = n_world.length();
        for p_local in [
            Vec3::ZERO,
            Vec3::new(10.0, -5.0, 3.0),
            Vec3::new(-4.5, 18.0, 11.2),
        ] {
            let p_frame = eye_frame + (rot * p_local.as_dvec3()).as_vec3();
            let expected = (n_world.dot(p_frame) + clip_frame[3]) / len;
            let actual = Vec3::from_slice(&local[..3]).dot(p_local) + local[3];
            assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
        }
        assert_eq!(super::local_clip_plane([0.0; 4], eye_frame, rot), [0.0; 4]);
    }
}

#[cfg(test)]
mod idle_shrink_tests {
    use super::{idle::IdleTimer, idle_shrink_after, FOOTPRINT_KEEP_BYTES};
    use std::time::{Duration, Instant};

    /// How long a minute spent looking around, nothing new generated, is
    /// seen as.
    fn a_minute_looking() -> Duration {
        let start = Instant::now();
        let mut timer = IdleTimer::new(start);
        assert_eq!(timer.idle_for(1, start), Duration::ZERO);
        timer.idle_for(1, start + Duration::from_secs(60))
    }

    #[test]
    fn a_camera_that_stops_and_moves_on_keeps_its_footprints() {
        assert!(a_minute_looking() < idle_shrink_after(192 << 20));
    }

    #[test]
    fn a_large_idle_pool_is_given_back_soon() {
        assert!(a_minute_looking() >= idle_shrink_after(FOOTPRINT_KEEP_BYTES + 1));
    }
}
