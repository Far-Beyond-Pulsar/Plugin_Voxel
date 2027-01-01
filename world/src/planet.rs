//! Canonical editable voxel world (a planet or a plane): recipe, exact cell
//! queries and ray casts.
use crate::ground_stamps::Stamps;
use crate::edit_store::{BrickKey, ColumnKey, EditStore, StoreUndo};
use crate::edits::{apply, apply_depths, Brush, BrushOp, EditLog, FaceBrush, ALL_LAYERS};
use crate::exact;
use crate::features::{self, CompiledFeatures, FeatureEval, FeatureSet, Placement, PlacementStore};
use crate::grid::{face_axes, Cell, Grid, Shape, Surface, BRICK};
pub use crate::shape::{BlockShape, BlockShapes};
use crate::skyline::Open;
use crate::skyline::{Additions, FINEST};
use crate::smooth::{self, Corners};
use crate::terrain::{self, material, Column, TerrainField, TerrainSource, HEIGHT_ONE};
use crate::volumes::{Primitive, VolumeColumn, VolumeLayer, CLIFF_LEVELS, SITES};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

pub const RECIPE_VERSION: u32 = 2;
pub const EARTH_RADIUS: f64 = 6_371_000.0;
/// How many of the cells a long ray walks lie between it and where it
/// started, at least ([`Planet::long_ray`]).
const LONG_CELLS: f64 = 256.0;

/// Serialized authoring recipe: the world's form and its terrain generator.
/// Edits are stored separately (see `journal`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanetRecipe {
    pub version: u32,
    /// Sphere (planet), finite plane or infinite plane.
    pub shape: Shape,
    /// Blocks, or smooth ground.
    pub surface: Surface,
    /// Planet radius (spheres).
    pub radius_m: f64,
    /// Edge length of a finite plane, centred on the origin.
    pub plane_size_m: f64,
    pub voxel_size_m: f64,
    pub terrain: TerrainSource,
    /// Procedural content standing on the terrain (`crate::features`).
    pub features: FeatureSet,
    /// Level ground laid over the terrain (`crate::ground_stamps`).
    #[serde(default, skip_serializing_if = "Stamps::is_empty")]
    pub stamps: Stamps,
}

impl Default for PlanetRecipe {
    fn default() -> Self {
        Self {
            version: RECIPE_VERSION,
            shape: Shape::Sphere,
            surface: Surface::Blocks,
            radius_m: EARTH_RADIUS,
            plane_size_m: 4_096.0,
            voxel_size_m: 0.1,
            terrain: TerrainSource::default(),
            features: FeatureSet::default(),
            stamps: Stamps::default(),
        }
    }
}

impl PlanetRecipe {
    /// Fingerprint of the ground this recipe makes (form, voxel size,
    /// generator, seed and settings, the settings compared as JSON values).
    pub fn fingerprint(&self) -> u64 {
        let settings: serde_json::Value =
            serde_json::from_str(&self.terrain.settings).unwrap_or(serde_json::Value::Null);
        // Only the size the shape uses.
        let (radius, plane) = match self.shape {
            Shape::Sphere => (self.radius_m, 0.0),
            _ => (0.0, self.plane_size_m),
        };
        let mut key = serde_json::json!([
            self.version,
            self.shape,
            self.surface,
            radius,
            plane,
            self.voxel_size_m,
            self.terrain.generator,
            self.terrain.version,
            self.terrain.seed,
            settings,
            self.features
        ]);
        // Appended only when there are some: a world without keeps its mark.
        if let (false, Some(key)) = (self.stamps.is_empty(), key.as_array_mut()) {
            key.push(serde_json::json!(self.stamps));
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for byte in key.to_string().bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        // 0 means "no terrain yet".
        h.max(1)
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("recipe serializes")
    }
    /// The grid of the world this recipe makes, without generating it: what
    /// an edit is resolved against before its world is built.
    pub fn grid(&self) -> Result<Grid, String> {
        let grid = match self.shape {
            Shape::Sphere => Grid::new(self.radius_m, self.voxel_size_m),
            shape => Grid::plane(shape, self.plane_size_m, self.voxel_size_m),
        }?;
        Ok(grid.with_surface(self.surface))
    }
}

/// Result of an exact ray cast on the base grid.
/// The level column a walk is in (`Planet::kind_at`): its field height and
/// brushes, looked up once.
struct RayColumn {
    key: (u8, i32, i32, u32),
    volume: Arc<VolumeColumn>,
    large: Vec<FaceBrush>,
    recent: Vec<FaceBrush>,
}

/// Brushes kept exact before the oldest are sealed. Recent brushes draw
/// only at levels whose cells they span; sealed ones bake into cells whose
/// coarser levels show accumulated sculpting from any height, so the window
/// is short: a long recent window let a heavily dug area vanish from a few
/// hundred metres up.
pub const RECENT_BRUSHES: usize = 64;
/// Brushes sealed at a time.
const SEAL_BATCH: usize = 16;
/// Largest brush baked into base cells, radius in half base cells (32
/// cells): larger ones would bake millions of cells, and bake at their
/// [`bake_level`] instead.
pub const BAKE_RADIUS_HALF: u32 = 64;

/// The level a sealed large brush bakes at: the first whose cells it spans
/// at most [`BAKE_RADIUS_HALF`] half cells of. Below it the brush stays
/// analytic (`Edits::large`); there and above, baked cells hold it, so a
/// coarse chunk reads bricks, not every large brush over it (10000 digs 8 m
/// across cost a regenerated chunk 0.7 ms of brushes).
pub fn bake_level(fb: &FaceBrush) -> u32 {
    (0..31)
        .find(|&level| (fb.radius_half >> level) <= BAKE_RADIUS_HALF)
        .unwrap_or(31)
}
/// Sealed brushes that undo without rebuilding the world: at least the
/// latest this many (seals are kept whole, so it can be some more).
const UNDO_KEPT: usize = 2048;
/// Baked column changes kept for renderers to catch up with.
const CHANGES_KEPT: usize = 8192;
/// ...and the columns they list, at most (about 12 MB): a decoration batch
/// changes tens of thousands of columns.
const CHANGES_COLUMNS_KEPT: usize = 1 << 20;

/// A world's edits in three layers, applied to the terrain in this order
/// (see `edit_store`):
///
/// 1. `large`: sealed brushes too large to bake into base cells, analytic
///    below their [`bake_level`];
/// 2. `baked`: every other sealed brush, as baked cell edits (with coarser
///    levels built from the base level, so accumulated small edits show at
///    any distance), and the large ones from their bake level up;
/// 3. `recent`: the latest brushes, exact.
///
/// Sealing keeps the order exact: a small brush bakes on top of the store;
/// a large one is applied to the cells already baked (it came after them),
/// baked over its bake level's cells, and joins `large`, which is applied
/// under the store. Every cell then reads `recent(baked(large(terrain)))`,
/// the brushes in their order.
///
/// A [`BrushOp::Fell`] is no shape but the cells of a piece: it is sealed as
/// it is applied, with every brush before it, and never among `recent`.
///
/// Memory is bounded by the edits' effect, not their count: sealed brushes
/// leave only their baked cells (and large ones their analytic record), a
/// hash of the history, and for the latest seals what they replaced, so
/// they can be undone.
#[derive(Clone, Default)]
pub struct Edits {
    pub large: EditLog,
    pub baked: EditStore,
    pub recent: EditLog,
    /// History hash after each recent brush.
    recent_hash: Vec<u64>,
    /// Brushes sealed and the history hash after them: the baked state.
    sealed_count: usize,
    sealed_hash: u64,
    /// Shared by copies until one seals (a snapshot copies pointers).
    undo_seals: Arc<VecDeque<Arc<SealUndo>>>,
    changes: Arc<VecDeque<BakedChange>>,
}

/// A seal and what it replaced, to undo it.
#[derive(Clone)]
struct SealUndo {
    brushes: Vec<(Brush, u64)>,
    store: StoreUndo,
    /// The large brushes before the seal.
    large: EditLog,
    before: BakedState,
}

/// What the baked store holds: the brushes sealed and the history hash
/// after them. The store is a function of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BakedState {
    pub sealed: usize,
    pub hash: u64,
}

/// A baked column a change touched, and the heights (`bk`) of the bricks it
/// held before the change or holds after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChangedColumn {
    pub key: ColumnKey,
    pub bricks: [i32; 2],
}

/// Baked columns a change touched, between two baked states. A seal of recent
/// brushes, or its undo, restates what renderers already follow (the world is
/// the same); a seal of brushes new to the world changes it (`world`).
#[derive(Clone)]
pub struct BakedChange {
    pub before: BakedState,
    pub after: BakedState,
    pub columns: Arc<[ChangedColumn]>,
    pub world: bool,
}

/// The baked columns changed since a state: restated, and changed in the
/// world (see [`BakedChange`]).
#[derive(Clone, Debug, Default)]
pub struct BakedChanges {
    pub restated: Vec<ChangedColumn>,
    pub world: Vec<ChangedColumn>,
}

impl Edits {
    /// Brushes applied (every layer).
    pub fn len(&self) -> usize {
        self.sealed_count + self.recent_hash.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Brushes sealed (the first `sealed_len` of the history).
    pub fn sealed_len(&self) -> usize {
        self.sealed_count
    }
    /// Brushes [`Planet::undo`] can still remove.
    pub fn undoable(&self) -> usize {
        self.recent_hash.len()
            + self
                .undo_seals
                .iter()
                .map(|u| u.brushes.len())
                .sum::<usize>()
    }
    /// Hash of the whole history: equal hashes, equal edits.
    pub fn hash(&self) -> u64 {
        self.recent_hash.last().copied().unwrap_or(self.sealed_hash)
    }
    /// Hash of the first `n` brushes, for `n` from [`Self::sealed_len`] to
    /// [`Self::len`] (only the sealed brushes' total is kept).
    pub fn prefix_hash(&self, n: usize) -> Option<u64> {
        match n.checked_sub(self.sealed_count)? {
            0 => Some(self.sealed_hash),
            r => self.recent_hash.get(r - 1).copied(),
        }
    }
    /// Brush `index` of the history, while it is recent.
    pub fn brush(&self, index: usize) -> Option<Brush> {
        let r = index.checked_sub(self.sealed_count)?;
        (r < self.recent.len()).then(|| self.recent.resolved(r as u32).brush)
    }
    /// The baked state (see [`BakedState`]).
    pub fn baked_state(&self) -> BakedState {
        BakedState {
            sealed: self.sealed_count,
            hash: self.sealed_hash,
        }
    }
    /// Baked columns changed since baked state `state`, or `None` when that
    /// state is not in the kept changes (long ago, or another history).
    pub fn baked_changes_since(&self, state: BakedState) -> Option<BakedChanges> {
        let mut out = BakedChanges::default();
        if state == self.baked_state() {
            return Some(out);
        }
        let start = self.changes.iter().rposition(|c| c.before == state)?;
        for change in self.changes.range(start..) {
            let into = if change.world {
                &mut out.world
            } else {
                &mut out.restated
            };
            into.extend(change.columns.iter().copied());
        }
        Some(out)
    }
    fn keep_undo(&mut self, seal: SealUndo) {
        let undo_seals = Arc::make_mut(&mut self.undo_seals);
        undo_seals.push_back(Arc::new(seal));
        let mut kept: usize = undo_seals.iter().map(|u| u.brushes.len()).sum();
        while let Some(oldest) = undo_seals.front().map(|u| u.brushes.len()) {
            if kept - oldest < UNDO_KEPT {
                break;
            }
            kept -= oldest;
            undo_seals.pop_front();
        }
    }
    fn record(&mut self, brush: &Brush) {
        self.recent_hash
            .push(crate::edits::brush_hash(self.hash(), brush));
    }
    fn changed(&mut self, before: BakedState, columns: Vec<ChangedColumn>, world: bool) {
        let after = self.baked_state();
        let changes = Arc::make_mut(&mut self.changes);
        changes.push_back(BakedChange {
            before,
            after,
            columns: columns.into(),
            world,
        });
        let mut kept: usize = changes.iter().map(|c| c.columns.len()).sum();
        while changes.len() > 1 && (changes.len() > CHANGES_KEPT || kept > CHANGES_COLUMNS_KEPT) {
            if let Some(old) = changes.pop_front() {
                kept -= old.columns.len();
            }
        }
    }
    /// A recent log holding `brushes`.
    fn log(grid: &Grid, brushes: impl Iterator<Item = Brush>) -> Result<EditLog, String> {
        let mut log = EditLog::default();
        for brush in brushes {
            log.push(grid, brush)?;
        }
        Ok(log)
    }
}

/// The columns a recorded change of `store` replaced, with their bricks'
/// heights before and after it.
fn changed_columns(change: &StoreUndo, store: &EditStore) -> Vec<ChangedColumn> {
    change
        .spans(store)
        .into_iter()
        .map(|(key, bricks)| ChangedColumn { key, bricks })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub cell: Cell,
    /// Last empty cell before the hit (for building).
    pub previous: Cell,
    pub distance: f64,
    /// Outward normal of the entered cell face (planet-centred frame).
    pub normal: DVec3,
}

/// A base cell as [`Planet::sample_brick`] gives it: its `material` as
/// `Planet::sample_kind`, and its distance to the surface ([`crate::smooth`]:
/// solid over 0; a block's is [`smooth::FAR`] or minus it) with the features
/// and without them (`Matter::Ground`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrickCell {
    pub all: i8,
    pub ground: i8,
    pub material: u32,
}

impl BrickCell {
    /// 0 air, 1 solid, features included.
    pub fn kind(&self) -> u32 {
        u32::from(self.all > 0)
    }
}

/// What a ray's walk finds in a cell ([`Planet::walk_cells`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// Nothing: the ray passes.
    Clear,
    /// Nothing, nor in the cells around it: the ray passes them all in one
    /// step.
    Open(Open),
    /// A solid block: the ray ends where it enters.
    Solid,
    /// A block of another shape than a cube: the ray ends where it enters
    /// what of the cell it fills.
    Shaped(BlockShape),
    /// A smooth world's cell with ground in it: its corners' distances.
    Ground(Corners),
}

impl Seen {
    pub fn block(shape: BlockShape) -> Self {
        if shape.is_cube() {
            Self::Solid
        } else {
            Self::Shaped(shape)
        }
    }
    pub fn of(corners: Corners) -> Self {
        if corners.iter().all(|&c| c < 0) {
            Self::Clear
        } else {
            Self::Ground(corners)
        }
    }
}

/// The columns a walk is in: a block's own, or the four around a smooth cell.
#[derive(Default)]
struct SeenColumns([Option<RayColumn>; 4], Option<Nearby>);

/// The features near a walk: the boxes `[low, high)` (base cells along `i`,
/// `j` and `k`) of those that may reach a tile of level columns.
struct Nearby {
    /// The tile: face, level, and its place in tiles.
    tile: [i32; 4],
    boxes: Vec<[[i32; 3]; 2]>,
}

/// Level columns along a [`Nearby`] tile's side, as a shift.
const NEARBY_TILE: u32 = 3;

/// Where face coordinates `at` are in `cell`: its own [0, 1] coordinates.
pub(crate) fn within(cell: Cell, at: [f64; 3]) -> DVec3 {
    let low = DVec3::new(cell.i.into(), cell.j.into(), cell.k.into());
    (DVec3::from_array(at) - low).clamp(DVec3::ZERO, DVec3::ONE)
}

/// The cells a ray at `cell` leaves in one step, `[low, high)` along each
/// axis: that one, or those of the `open` air around it, on a face of `n`
/// cells.
fn passed(cell: Cell, open: Option<Open>, n: i32) -> ([i32; 3], [i32; 3]) {
    let Some(Open { level, layers }) = open else {
        return (
            [cell.i, cell.j, cell.k],
            [cell.i + 1, cell.j + 1, cell.k + 1],
        );
    };
    let low = [cell.i, cell.j].map(|v| (v >> level) << level);
    let high = low.map(|v| (i64::from(v) + (1 << level)).min(i64::from(n)) as i32);
    ([low[0], low[1], layers[0]], [high[0], high[1], layers[1]])
}

/// How a ray's cell walk ended (`Planet::walk_cells`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Walked {
    Hit(RayHit),
    /// Out of the world, or past the ray's length, without a hit.
    Miss,
    /// Stopped this far along, where the walk's source could not tell.
    Stopped(f64),
}

/// A feature's cell in a smooth world, a block among distances: its material,
/// or air it cleared.
fn featured(feature: Option<u32>) -> (i32, u32) {
    feature.map_or((-smooth::FAR, 0), |material| (smooth::FAR, material))
}

/// What a CPU query of the world counts as solid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matter {
    /// Everything drawn: the terrain, its edits and the features (trees,
    /// rocks, structures). Physics, picks and placement.
    All,
    /// The ground: the terrain and its edits, features passed through. An
    /// editor camera flies through a forest and stops at the ground.
    Ground,
}

/// The features around some columns ([`Planet::standing`]), in the order in
/// which they are placed: where two meet, the last decides.
#[derive(Clone, Debug, Default)]
pub struct Standing(Vec<Placement>);

/// What is solid in one base column, for every point of it
/// ([`Planet::column_solids`]).
pub struct ColumnSolids(Told);

enum Told {
    /// Layers `[bottom, top)` of one shape, from the lowest up. The first has
    /// no bottom.
    Blocks(Vec<(Option<i32>, i32, BlockShape)>),
    /// [`Planet::ground_of`].
    Ground(Vec<(i32, [i32; 4])>),
}

/// Adds solid layers `[bottom, top)` to `runs`, to the last one where they
/// touch.
fn join<T: PartialOrd + Copy>(runs: &mut Vec<(Option<T>, T)>, bottom: Option<T>, top: T) {
    match runs.last_mut() {
        Some(run) if bottom.is_some_and(|bottom| bottom <= run.1) => {
            if run.1 < top {
                run.1 = top;
            }
        }
        _ => runs.push((bottom, top)),
    }
}

impl ColumnSolids {
    /// The solid runs `[bottom, top)` at a point of the column (`at`, its own
    /// `[0, 1]` coordinates) from the lowest up, in layers, in place of what
    /// `runs` holds: what the shapes of its blocks leave open there is left
    /// out, and a smooth world's end on its surface. The first has no bottom.
    pub fn runs(&self, at: [f64; 2], runs: &mut Vec<(Option<f64>, f64)>) {
        runs.clear();
        match &self.0 {
            Told::Blocks(blocks) => {
                for &(bottom, top, shape) in blocks {
                    if shape == BlockShape::CUBE {
                        join(runs, bottom.map(f64::from), f64::from(top));
                        continue;
                    }
                    let [low, high] = shape.run(at[0], at[1]);
                    if low < high {
                        let layer = f64::from(top - 1);
                        join(runs, Some(layer + low), layer + high);
                    }
                }
            }
            Told::Ground(ground) => {
                let [x, y] = at;
                let share = [(1.0 - x) * (1.0 - y), x * (1.0 - y), (1.0 - x) * y, x * y];
                let blend = |distances: &[i32; 4]| -> f64 {
                    let of = |c: usize| f64::from(distances[c]) * share[c];
                    of(0) + of(1) + of(2) + of(3)
                };
                // The solid run it is in, and the layer before.
                let (mut open, mut before) = (Some(None), None);
                for (k, distances) in ground {
                    let (layer, distance) = (f64::from(*k), blend(distances));
                    let crossed = match before {
                        Some((below, last)) => below + (layer - below) * last / (last - distance),
                        None => layer,
                    };
                    match (open, distance > 0.0) {
                        (Some(bottom), false) => {
                            join(runs, bottom, crossed);
                            open = None;
                        }
                        (None, true) => open = Some(Some(crossed)),
                        _ => {}
                    }
                    before = Some((layer, distance));
                }
            }
        }
    }
}

impl Standing {
    /// What they make of base column `(i, j)`: from a layer up, `None` where
    /// they leave the terrain, `Some(None)` air.
    fn column(
        &self,
        features: &CompiledFeatures,
        face: u8,
        i: i32,
        j: i32,
    ) -> (i32, Vec<Option<Option<u32>>>) {
        let over: Vec<_> = self
            .0
            .iter()
            .filter(|p| p.face == face)
            .filter_map(|p| {
                let stamp = &features.stamps[p.stamp as usize];
                let at = |k: i32| p.local([i - p.i, k - p.k, j - p.j]);
                let [x, _, z] = at(p.k);
                let inside = |v: i32, axis: usize| {
                    (stamp.lo[axis]..stamp.lo[axis] + stamp.size[axis]).contains(&v)
                };
                let first = p.k + stamp.lo[1];
                (inside(x, 0) && inside(z, 2)).then_some((stamp, at, first..first + stamp.size[1]))
            })
            .collect();
        let first = over.iter().map(|(.., layers)| layers.start).min();
        let end = over.iter().map(|(.., layers)| layers.end).max();
        let (Some(first), Some(end)) = (first, end) else {
            return (0, Vec::new());
        };
        let mut made = vec![None; (end - first) as usize];
        for (stamp, at, layers) in over {
            for k in layers {
                if let Some(v) = stamp.at(at(k)) {
                    made[(k - first) as usize] = Some(v);
                }
            }
        }
        (first, made)
    }
}

pub struct Planet {
    /// Shared by copies (with features, hundreds of kilobytes).
    recipe: Arc<PlanetRecipe>,
    /// `fingerprint::recipe_fingerprint` of the recipe, once: a recipe with
    /// features serializes to hundreds of kilobytes (renderers compare it
    /// every frame).
    fingerprint: u64,
    grid: Grid,
    field: Arc<dyn TerrainField>,
    edits: Edits,
    revision: u64,
    /// Highest radius any add brush reaches.
    edit_top: f64,
    /// Lowest radius any remove brush reaches.
    edit_bottom: f64,
    /// How high add brushes built, by area.
    additions: Additions,
    /// Column heights and feature placements: functions of the terrain
    /// alone, so every copy of the world (a snapshot) shares them.
    heights: Arc<TerrainCache<(u8, i32, i32, u32), i32>>,
    features: Arc<CompiledFeatures>,
    /// The form of each material's blocks (a block world's).
    shapes: BlockShapes,
    placements: Arc<TerrainCache<(u32, u8, i32, i32), (Option<Placement>, Option<bool>)>>,
    /// The field's volume layer (`docs/volumes.md`), its regions' cave
    /// networks and the volume columns queries read (functions of the
    /// terrain alone, shared like the caches above).
    volumes: Option<VolumeLayer>,
    networks: Arc<TerrainCache<(u8, i32, i32), Arc<Vec<Primitive>>>>,
    volume_columns: Arc<TerrainCache<(u8, i32, i32, u32), Arc<VolumeColumn>>>,
    /// The air measured last around eyes (`eye.rs`), of the terrain alone.
    pub(crate) clear: Arc<Mutex<crate::eye::ClearAir>>,
}

/// One of the world's caches (heights, placements, cave networks, volume
/// columns): functions of the terrain alone, each entry inserted whole, so
/// what a thread that panicked holding one left is valid as it is. A query
/// after it reads the cache, not a poisoned lock.
pub(crate) fn cached<T>(cache: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Shards of a [`TerrainCache`].
const CACHE_SHARDS: usize = 64;

/// What a function of the terrain gave for each key asked so far (a
/// column's height, its volume column, a region's cave network), shared by
/// every copy of the world and every thread that queries one. Sharded by
/// key: threads sampling side by side (query workers, a rebuild on every
/// core, the game thread's own queries) seldom meet on a lock, and a shard
/// is held for a lookup or an insert only, never while a value is
/// evaluated (two threads that miss a key both evaluate it, to the same
/// value). A shard that fills starts over alone, so the cache never drops
/// everything it knows at once.
struct TerrainCache<K, V> {
    shards: [Mutex<rustc_hash::FxHashMap<K, V>>; CACHE_SHARDS],
}

impl<K, V> Default for TerrainCache<K, V> {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::default()),
        }
    }
}

impl<K: std::hash::Hash + Eq, V: Clone> TerrainCache<K, V> {
    fn shard_index(&self, key: &K) -> usize {
        use std::hash::BuildHasher;
        // Not the bits the map itself spreads its buckets by.
        let hash = rustc_hash::FxBuildHasher.hash_one(key);
        (hash >> 40) as usize % CACHE_SHARDS
    }

    fn shard(&self, key: &K) -> std::sync::MutexGuard<'_, rustc_hash::FxHashMap<K, V>> {
        cached(&self.shards[self.shard_index(key)])
    }

    #[cfg(test)]
    fn is_shard_poisoned(&self, key: &K) -> bool {
        self.shards[self.shard_index(key)].is_poisoned()
    }

    fn get(&self, key: &K) -> Option<V> {
        self.shard(key).get(key).cloned()
    }

    /// Keep `value` for `key`, in a cache of at most about `kept` entries.
    fn insert(&self, key: K, value: V, kept: usize) {
        let mut shard = self.shard(&key);
        if shard.len() >= kept / CACHE_SHARDS {
            shard.clear();
        }
        shard.insert(key, value);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.shards.iter().map(|shard| cached(shard).len()).sum()
    }
}

/// Sharded, short-locked view of `Planet::placements` for [`FeatureEval`]:
/// locks are held only for hash-map lookups/inserts, never across terrain or
/// candidate evaluation.
struct ShardedPlacements<'a>(
    &'a TerrainCache<(u32, u8, i32, i32), (Option<Placement>, Option<bool>)>,
);

impl PlacementStore for ShardedPlacements<'_> {
    fn get(&mut self, key: &(u32, u8, i32, i32)) -> Option<(Option<Placement>, Option<bool>)> {
        self.0.get(key)
    }

    fn insert(&mut self, key: (u32, u8, i32, i32), value: (Option<Placement>, Option<bool>)) {
        let mut shard = self.0.shard(&key);
        if shard.len() >= (1 << 20) / CACHE_SHARDS {
            shard.clear();
        }
        if value.1.is_none() && matches!(shard.get(&key), Some((_, Some(_)))) {
            return;
        }
        shard.insert(key, value);
    }
}

/// A copy shares everything but what its edits change: the recipe, field,
/// features and caches by pointer, the edits' layers structurally
/// (`Edits`), so publishing a snapshot costs microseconds and its queries
/// find the caches warm.
impl Clone for Planet {
    fn clone(&self) -> Self {
        Self {
            recipe: Arc::clone(&self.recipe),
            fingerprint: self.fingerprint,
            grid: self.grid,
            field: Arc::clone(&self.field),
            edits: self.edits.clone(),
            revision: self.revision,
            edit_top: self.edit_top,
            edit_bottom: self.edit_bottom,
            additions: self.additions.clone(),
            heights: Arc::clone(&self.heights),
            features: Arc::clone(&self.features),
            shapes: self.shapes.clone(),
            placements: Arc::clone(&self.placements),
            volumes: self.volumes.clone(),
            networks: Arc::clone(&self.networks),
            volume_columns: Arc::clone(&self.volume_columns),
            clear: Arc::clone(&self.clear),
        }
    }
}

/// Metres from point to point up to which a map of the land is of the ground
/// that one stands on. Further apart they are a map of the planet, where each
/// stands for the land around it: that is what the tiles of its own level hold,
/// and finer ones would be made by the hundred for it.
const NEAR_MAP: f64 = 1000.0;

impl Planet {
    pub fn new(mut recipe: PlanetRecipe) -> Result<Self, String> {
        // Name the registered generator version (0 accepts it), so saved
        // edits record the terrain they were made against.
        if recipe.terrain.version == 0 {
            recipe.terrain.version = terrain::find(&recipe.terrain.generator, 0)
                .ok_or_else(|| format!("unknown terrain generator {}", recipe.terrain.generator))?
                .info()
                .version;
        }
        let grid = recipe.grid()?;
        let field = terrain::build(&recipe.terrain, &grid)?;
        let field = crate::ground_stamps::stamped(field, &grid, &recipe.stamps);
        let features = Arc::new(CompiledFeatures::new(
            &recipe.features,
            &grid,
            recipe.terrain.seed,
        )?);
        let volumes = field.volumes().filter(|v| v.caves() || v.cliffs()).cloned();
        Ok(Self {
            fingerprint: crate::fingerprint::recipe_fingerprint(&recipe),
            recipe: Arc::new(recipe),
            grid,
            field,
            edits: Edits::default(),
            revision: 0,
            edit_top: 0.0,
            edit_bottom: f64::INFINITY,
            additions: Additions::default(),
            heights: Default::default(),
            features,
            shapes: BlockShapes::default(),
            placements: Default::default(),
            volumes,
            networks: Default::default(),
            volume_columns: Default::default(),
            clear: Default::default(),
        })
    }
    /// The form of each material's blocks.
    pub fn shapes(&self) -> &BlockShapes {
        &self.shapes
    }
    /// Gives the materials' blocks other forms. A smooth world has no blocks.
    pub fn set_shapes(&mut self, shapes: BlockShapes) {
        if !self.grid.is_smooth() && self.shapes != shapes {
            self.grid = self.grid.with_shapes(!shapes.all_cubes());
            self.shapes = shapes;
            self.revision += 1;
        }
    }
    /// How far the wind has carried the dunes, in 65536ths of a wave.
    pub fn drift(&self) -> u32 {
        (self.field.carry() & 0xffff) as u32
    }
    /// Lays the dunes where they are `drift` 65536ths of a wave downwind of
    /// where the recipe has them. A world without dunes stays as it is.
    pub fn set_drift(&mut self, drift: u32) {
        let drift = drift & 0xffff;
        if drift == self.drift() {
            return;
        }
        if let Some(field) = self.field.carried(drift) {
            self.field = field;
            // Caves and the ground they are dug by stay (`TerrainField::still`).
            self.heights = Default::default();
            self.placements = Default::default();
            self.volume_columns = Default::default();
            self.clear = Default::default();
            self.revision += 1;
        }
    }
    /// Lays the dunes where they are `metres` downwind of where the recipe
    /// has them ([`Self::set_drift`]).
    pub fn set_dunes_moved(&mut self, metres: f64) {
        let wave = self.field.dune_wave();
        if wave > 0.0 && metres.is_finite() {
            self.set_drift(((metres / wave).rem_euclid(1.0) * 65_536.0) as u32);
        }
    }
    /// Its dunes, as they lie now.
    pub fn dunes(&self) -> crate::dunes::DuneGround {
        crate::dunes::DuneGround {
            grid: self.grid,
            field: self.field.clone(),
        }
    }
    pub fn recipe(&self) -> &PlanetRecipe {
        &self.recipe
    }
    /// The recipe's fingerprint (`fingerprint::recipe_fingerprint`).
    pub fn recipe_fingerprint(&self) -> u64 {
        self.fingerprint
    }
    /// The world's features compiled (`crate::features`).
    pub fn features(&self) -> &CompiledFeatures {
        &self.features
    }
    /// What the features make of level cell `(i, j, k)` (`features::apply`):
    /// the near spawns' stamps over the far spawns' canopies.
    pub fn features_at(&self, level: u32, face: u8, i: i32, j: i32, k: i32) -> Option<Option<u32>> {
        if self.features.is_empty() {
            return None;
        }
        let heights = |f: u8, i: i32, j: i32, level: u32| self.column_height(f, i, j, level);
        let near = {
            let mut cache = ShardedPlacements(&self.placements);
            FeatureEval::with_store(
                &self.features,
                &self.grid,
                &*self.field,
                &heights,
                &mut cache,
            )
            .coarse_cell(face, level, i, j, k)
        };
        near.or_else(|| self.far_features_at(level, face, i, j, k))
    }
    /// What the far forms make of level cell `(i, j, k)`: they stand in for
    /// the spawns a level does not draw. Level 0 draws them all
    /// (`CompiledFeatures::far_cover`), so it reads no ground.
    fn far_features_at(&self, level: u32, face: u8, i: i32, j: i32, k: i32) -> Option<Option<u32>> {
        if level == 0 {
            return None;
        }
        let heights = |f: u8, i: i32, j: i32, level: u32| self.column_height(f, i, j, level);
        self.features
            .far_cover(&self.grid, &*self.field, &heights, face, level, i, j)
            .and_then(|cover| CompiledFeatures::far_cell(level, k, cover))
    }
    /// [`Self::features_of`] a walk's next cell: `nearby` lists what stands
    /// around it once for a tile of columns, so a cell none of it reaches
    /// costs a few comparisons.
    fn features_on_way(
        &self,
        nearby: &mut Option<Nearby>,
        matter: Matter,
        level: u32,
        cell: Cell,
    ) -> Option<Option<u32>> {
        if self.features.is_empty() || matter == Matter::Ground {
            return None;
        }
        let Cell { face, i, j, k } = cell;
        let tile = [
            i32::from(face),
            level as i32,
            i >> NEARBY_TILE,
            j >> NEARBY_TILE,
        ];
        if nearby.as_ref().is_none_or(|n| n.tile != tile) {
            let across = |v: i32| [v, v + 1].map(|v| v << (NEARBY_TILE + level));
            let standing = self.standing(face, across(tile[2]), across(tile[3]));
            let boxes = standing.0.iter().map(|p| {
                let ([i0, i1], [j0, j1]) = p.footprint(&self.features);
                let stamp = &self.features.stamps[p.stamp as usize];
                let low = p.k + stamp.lo[1];
                [[i0, j0, low], [i1, j1, low + stamp.size[1]]]
            });
            *nearby = Some(Nearby {
                tile,
                boxes: boxes.collect(),
            });
        }
        let low = [i, j, k].map(|v| v << level);
        let reached = nearby.iter().flat_map(|n| &n.boxes).any(|[from, to]| {
            (0..3).all(|axis| from[axis] < low[axis] + (1 << level) && low[axis] < to[axis])
        });
        if reached {
            self.features_at(level, face, i, j, k)
        } else {
            self.far_features_at(level, face, i, j, k)
        }
    }
    /// Layers features stand over the ground at most.
    pub(crate) fn features_above(&self) -> i32 {
        self.features_above_of(Matter::All)
    }
    /// [`Self::features_above`] of `matter`: none when features pass.
    pub(crate) fn features_above_of(&self, matter: Matter) -> i32 {
        if self.features.is_empty() || matter == Matter::Ground {
            0
        } else {
            self.features.above
        }
    }
    pub fn grid(&self) -> &Grid {
        &self.grid
    }
    /// The terrain generator's field for this world's grid.
    pub fn field(&self) -> &dyn TerrainField {
        &*self.field
    }
    pub fn edits(&self) -> &Edits {
        &self.edits
    }
    /// Increments with every applied or undone edit.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn apply(&mut self, brush: Brush) -> Result<u32, String> {
        if brush.op == BrushOp::Fell {
            return self.fell(brush);
        }
        self.edits.recent.push(&self.grid, brush)?;
        self.edits.record(&brush);
        let id = (self.edits.len() - 1) as u32;
        if self.edits.recent.len() > RECENT_BRUSHES {
            self.seal(SEAL_BATCH)?;
        }
        self.reach(&brush);
        self.revision += 1;
        Ok(id)
    }

    /// Seals the brushes before a [`BrushOp::Fell`] and it, by itself: it
    /// is cells, not a shape.
    fn fell(&mut self, brush: Brush) -> Result<u32, String> {
        self.seal_all()?;
        self.seal_new(&[brush])?;
        self.revision += 1;
        Ok((self.edits.len() - 1) as u32)
    }

    /// Apply `brushes` in order, or none of them when one cannot be. All but
    /// the latest [`RECENT_BRUSHES`] of a long list (a level's edits, a large
    /// stamp) are sealed without being recent first, in one go but for the
    /// latest [`UNDO_KEPT`] of them, which still undo.
    pub fn apply_all(&mut self, brushes: &[Brush]) -> Result<(), String> {
        for brush in brushes {
            brush.resolve(&self.grid)?;
        }
        // One by one, this many could seal some of themselves, as if
        // renderers followed them already ([`BakedChange::world`]).
        if brushes.len() > RECENT_BRUSHES - SEAL_BATCH {
            self.seal_all()?;
        }
        let (sealed, recent) = brushes.split_at(brushes.len().saturating_sub(RECENT_BRUSHES));
        let (past, undoable) = sealed.split_at(sealed.len().saturating_sub(UNDO_KEPT));
        if !past.is_empty() {
            self.seal_new(past)?;
            self.edits.undo_seals = Default::default();
        }
        // A felled piece is a seal of its own (see [`Edits`]). No seal is
        // longer than the recent brushes: undone, its brushes are recent.
        let shape = |brush: &Brush| brush.op != BrushOp::Fell;
        for run in undoable.chunk_by(|a, b| shape(a) && shape(b)) {
            for seal in run.chunks(RECENT_BRUSHES) {
                self.seal_new(seal)?;
            }
        }
        for brush in recent {
            self.apply(*brush)?;
        }
        Ok(())
    }

    /// Seal `brushes`, new to the world, after every brush before them is
    /// sealed.
    fn seal_new(&mut self, brushes: &[Brush]) -> Result<(), String> {
        let hashes = brushes
            .iter()
            .scan(self.edits.sealed_hash, |hash, brush| {
                *hash = crate::edits::brush_hash(*hash, brush);
                Some(*hash)
            })
            .collect();
        self.seal_brushes(brushes, hashes, true)
    }

    /// Bake `brushes`, the history's next after the sealed ones, `hashes`
    /// its hash after each, and keep what undoes them. `world`: they are new
    /// to it ([`BakedChange::world`]).
    fn seal_brushes(
        &mut self,
        brushes: &[Brush],
        hashes: Vec<u64>,
        world: bool,
    ) -> Result<(), String> {
        let before = self.edits.baked_state();
        let large = self.edits.large.clone();
        let store = self.bake(brushes)?;
        let edits = &mut self.edits;
        edits.sealed_count += brushes.len();
        edits.sealed_hash = *hashes.last().unwrap_or(&edits.sealed_hash);
        let columns = changed_columns(&store, &edits.baked);
        edits.keep_undo(SealUndo {
            brushes: brushes.iter().copied().zip(hashes).collect(),
            store,
            large,
            before,
        });
        edits.changed(before, columns, world);
        Ok(())
    }

    /// Bake `brushes` into the baked store in order (large ones over the
    /// cells already baked, at their bake level and into the large layer):
    /// what the store replaced.
    fn bake(&mut self, brushes: &[Brush]) -> Result<StoreUndo, String> {
        let resolved: Vec<Vec<FaceBrush>> = brushes
            .iter()
            .map(|b| b.resolve(&self.grid))
            .collect::<Result<_, _>>()?;
        self.edits.baked.begin_record();
        let mut changed = Vec::new();
        let small = |(brush, faces): &(&Brush, &[FaceBrush])| {
            brush.op != BrushOp::Fell && faces.iter().all(|fb| fb.radius_half <= BAKE_RADIUS_HALF)
        };
        let all: Vec<(&Brush, &[FaceBrush])> =
            brushes.iter().zip(resolved.iter().map(|f| &**f)).collect();
        for run in all.chunk_by(|a, b| small(a) && small(b)) {
            if small(&run[0]) {
                let run: Vec<_> = run
                    .iter()
                    .flat_map(|(brush, faces)| faces.iter().map(|fb| (fb, brush.op)))
                    .collect();
                changed.extend(self.bake_from(0, &run));
                continue;
            }
            // Every large brush is a run of its own.
            for (brush, faces) in run {
                if brush.op == BrushOp::Fell {
                    let (cell, _) = self.grid.locate(DVec3::from_array(brush.center));
                    if let Some(piece) = self.loose_at(cell, crate::fall::MAX_LOOSE) {
                        changed.extend(self.edits.baked.carve(&piece.bricks));
                    }
                    continue;
                }
                for fb in *faces {
                    let edits = &mut self.edits;
                    changed.extend(edits.baked.apply_over(&self.grid, fb, brush.op));
                    changed.extend(self.bake_from(bake_level(fb), &[(fb, brush.op)]));
                }
                self.edits
                    .large
                    .push(&self.grid, **brush)
                    .expect("resolved above");
            }
        }
        for brush in brushes {
            self.reach(brush);
        }
        let edits = &mut self.edits;
        edits.baked.rebuild_coarse(changed, &self.grid);
        Ok(edits.baked.end_record())
    }

    /// Bake `brushes` into the cells of `level`. A smooth world's coarser
    /// samples lie farther from a brush than the finer bricks around it
    /// reach, so there each level the brushes show at reads them itself;
    /// what is too small for a level still comes from the finer ones
    /// (`EditStore::rebuild_coarse`).
    fn bake_from(&mut self, level: u32, brushes: &[(&FaceBrush, BrushOp)]) -> Vec<BrickKey> {
        let baked = &mut self.edits.baked;
        let mut changed = baked.bake(&self.grid, level, brushes);
        if self.grid.is_smooth() {
            for coarse in level + 1..self.grid.levels() {
                let shown: Vec<_> = brushes
                    .iter()
                    .copied()
                    .filter(|(fb, _)| fb.active(coarse))
                    .collect();
                if shown.is_empty() {
                    break;
                }
                changed.extend(baked.bake(&self.grid, coarse, &shown));
            }
        }
        changed
    }

    /// The edits' bounds grown over `brush`.
    fn reach(&mut self, brush: &Brush) {
        // A cube brush reaches sqrt(3) radii from its centre.
        let reach = brush.radius * 1.7321 + brush.height + self.grid.voxel_size();
        let centre = self.grid.radial(DVec3::from_array(brush.center));
        match brush.op {
            BrushOp::Add => {
                self.edit_top = self.edit_top.max(centre + reach);
                // (One that does not resolve was refused.)
                for face in brush.resolve(&self.grid).into_iter().flatten() {
                    self.additions.add(&self.grid, &face);
                }
            }
            BrushOp::Remove | BrushOp::Fell => {
                self.edit_bottom = self.edit_bottom.min(centre - reach)
            }
            _ => {}
        }
    }

    /// Seal every recent brush now (a snapshot's or a benchmark's: the
    /// world is the same, its brushes baked).
    pub fn seal_all(&mut self) -> Result<(), String> {
        let n = self.edits.recent.len();
        if n > 0 {
            self.seal(n)?;
        }
        Ok(())
    }

    /// Undo the latest brush: a recent one, or one of the latest sealed ones
    /// (its seal is undone first); `None` past them
    /// ([`Edits::undoable`]).
    pub fn undo(&mut self) -> Option<Brush> {
        if self.edits.recent.is_empty() {
            self.unseal()?;
        }
        let brush = self.edits.recent.pop(&self.grid)?;
        self.edits.recent_hash.pop();
        self.revision += 1;
        Some(brush)
    }

    /// Seal the `n` oldest recent brushes (see [`Edits`]).
    fn seal(&mut self, n: usize) -> Result<(), String> {
        let brushes: Vec<Brush> = self.edits.recent.brushes().copied().collect();
        let (sealed, recent) = brushes.split_at(n.min(brushes.len()));
        self.edits.recent = Edits::log(&self.grid, recent.iter().copied())?;
        let hashes = self.edits.recent_hash.drain(..sealed.len()).collect();
        self.seal_brushes(sealed, hashes, false)
    }

    /// Undo the latest seal: its bricks and large brushes go back, its
    /// brushes become recent again.
    fn unseal(&mut self) -> Option<()> {
        let undo = Arc::make_mut(&mut self.edits.undo_seals).pop_back()?;
        let undo = Arc::try_unwrap(undo).unwrap_or_else(|shared| (*shared).clone());

        let edits = &mut self.edits;
        let before = edits.baked_state();
        let undone = undo.store.clone();
        edits.baked.restore(undo.store);
        edits.large = undo.large;
        let recent: Vec<Brush> = edits.recent.brushes().copied().collect();
        edits.recent = Edits::log(
            &self.grid,
            undo.brushes.iter().map(|(b, _)| *b).chain(recent),
        )
        .expect("brushes resolved when applied");
        edits
            .recent_hash
            .splice(0..0, undo.brushes.iter().map(|(_, h)| *h));
        (edits.sealed_count, edits.sealed_hash) = (undo.before.sealed, undo.before.hash);
        let columns = changed_columns(&undone, &edits.baked);
        // Its brushes show the same from the recent ones, but for one that
        // only shows baked.
        let world = undo.brushes.iter().any(|(b, _)| b.op == BrushOp::Fell);
        edits.changed(before, columns, world);
        Some(())
    }
    /// Conservative bound on terrain surface height above the datum (m).
    pub fn max_terrain_height(&self) -> f64 {
        f64::from(self.field.height_range().1) / f64::from(HEIGHT_ONE)
    }
    pub fn min_terrain_height(&self) -> f64 {
        f64::from(self.field.height_range().0) / f64::from(HEIGHT_ONE)
    }
    /// Radius below which every cell is solid (terrain and removals).
    pub fn inner_radius(&self) -> f64 {
        let caves = f64::from(self.volume_bounds().0) / f64::from(HEIGHT_ONE);
        (self.grid.radius() + self.min_terrain_height() - caves - self.grid.voxel_size() * 4.0)
            .min(self.edit_bottom)
    }
    /// Outer radius that bounds every solid cell (terrain and additions).
    pub fn outer_radius(&self) -> f64 {
        (self.grid.radius()
            + self.max_terrain_height()
            + self.overhang_height()
            + f64::from(self.features_above() + 4) * self.grid.voxel_size())
        .max(self.edit_top + self.grid.voxel_size())
    }
    /// Largest rise (m) of generated overhangs over the heightfield.
    pub fn overhang_height(&self) -> f64 {
        f64::from(self.volume_bounds().1) / f64::from(HEIGHT_ONE)
    }
    /// Largest depth (mm) under the surface and height over it at which
    /// any level's cells may differ from the heightfield
    /// (`VolumeLayer::bounds`).
    pub fn volume_bounds(&self) -> (i32, i32) {
        self.volumes.as_ref().map_or((0, 0), VolumeLayer::bounds)
    }
    pub(crate) fn additions(&self) -> &Additions {
        &self.additions
    }
    /// The world's volume layer (`docs/volumes.md`), if it has caves or
    /// cliff shapes.
    pub fn volumes(&self) -> Option<&VolumeLayer> {
        self.volumes.as_ref()
    }
    /// Region `(ri, rj)` of `face`'s cave network
    /// (`VolumeLayer::network`), its reference ground read from the field.
    pub fn cave_network(&self, face: u8, ri: i32, rj: i32) -> Arc<Vec<Primitive>> {
        let Some(v) = &self.volumes else {
            return Arc::default();
        };
        let key = (face, ri, rj);
        if let Some(n) = self.networks.get(&key) {
            return n;
        }
        let level = v.reference_level();
        let mut ground = [(0, 0); SITES];
        for (s, g) in v.sites(face, ri, rj).iter().zip(&mut ground) {
            if s.used {
                let (i, j) = (s.x >> level, s.y >> level);
                let (height, surface) = self.field.still(Column { face, i, j, level });
                *g = (height, self.field.cave_gate(surface & 0xff, height));
            }
        }
        let network = Arc::new(v.network(face, ri, rj, &ground));
        self.networks.insert(key, Arc::clone(&network), 1 << 16);
        network
    }
    /// What the volume layer reads of level column `(i, j)` once: its
    /// height, cliff shape and the cave primitives over it, and the cells
    /// below and above its top they may change (`tile_volumes_main`).
    pub fn volume_column(&self, face: u8, i: i32, j: i32, level: u32) -> Arc<VolumeColumn> {
        let key = (face, i, j, level);
        if let Some(c) = self.volume_columns.get(&key) {
            return c;
        }
        let height = self.column_height(face, i, j, level);
        let top = terrain::top_cells(&self.grid, height, level);
        let mut c = VolumeColumn {
            height,
            top,
            x: self.grid.sample_q2(i, level),
            y: self.grid.sample_q2(j, level),
            ..Default::default()
        };
        if self.grid.is_smooth() {
            let slope = self.column_slope(face, i, j, level);
            c.scale = smooth::height_scale(slope[0], slope[1], self.cell_mm(level));
        }
        if let Some(v) = &self.volumes {
            let (bi, bj) = (
                self.grid.sample_base(i, level),
                self.grid.sample_base(j, level),
            );
            if v.cliffs() && level < CLIFF_LEVELS {
                let slope = self.material_slope(face, bi, bj);
                c.cliff = v.cliff(self.grid.domain_point(face, i, j, level), slope, level);
                c.below = c.cliff.cells;
                c.above = c.cliff.cells;
            }
            if v.caves() && level as i32 <= v.deepest_level(true) {
                let (rough, margin) = (v.roughness(), v.margin(level));
                for (ri, rj) in v.owners(bi, bj) {
                    for p in self.cave_network(face, ri, rj).iter() {
                        if v.resolved(p, level) && p.covers(c.x, c.y, rough, margin) {
                            c.primitives.push(*p);
                        }
                    }
                }
                let deepest = v.max_depth_cells(level);
                for p in &c.primitives {
                    let low = p.z_range(rough, margin).0.div_euclid(4i64 << level) as i32;
                    c.below = c.below.max((top - low).clamp(0, deepest));
                }
            }
        }
        let c = Arc::new(c);
        self.volume_columns.insert(key, Arc::clone(&c), 1 << 18);
        c
    }
    /// The height differences (mm) of the samples two level cells apart
    /// around level column `(i, j)`, on each axis (one apart at the face's
    /// edges, doubled): a smooth world's slope.
    fn column_slope(&self, face: u8, i: i32, j: i32, level: u32) -> [i32; 2] {
        let last = if self.grid.shape() == Shape::InfinitePlane {
            i32::MAX
        } else {
            self.grid.cells() >> level
        };
        let span = |v: i32| {
            let first = if last == i32::MAX { i32::MIN } else { 0 };
            [
                v.saturating_sub(1).max(first),
                v.saturating_add(1).min(last),
            ]
        };
        let across = |[lo, hi]: [i32; 2], height: &dyn Fn(i32) -> i32| {
            height(hi).wrapping_sub(height(lo)) * (2 / (hi - lo).max(1))
        };
        [
            across(span(i), &|i| self.column_height(face, i, j, level)),
            across(span(j), &|j| self.column_height(face, i, j, level)),
        ]
    }
    /// A level cell's height (mm).
    fn cell_mm(&self, level: u32) -> i32 {
        (self.grid.layer_mm() << level) as i32
    }
    /// Distance of level cell `k`'s sample of a column in a smooth world to
    /// the ground, its cliffs' overhangs included, its caves not
    /// (`ground_distance` in chunk_smooth.wgsl).
    fn ground_distance(
        &self,
        c: &VolumeColumn,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        level: u32,
    ) -> i32 {
        if let Some(v) = &self.volumes {
            if c.cliff.rise > 0 && k >= c.top - c.cliff.cells && k < c.top + c.cliff.cells {
                let q = self.grid.volume_point(face, i, j, k, level);
                let over = v.cliff_over(&c.cliff, q, c.height, k, level);
                return smooth::signed(over as f32 * c.scale, over > 0, smooth::FAR);
            }
        }
        smooth::ground(c.height, k.wrapping_mul(self.cell_mm(level)), c.scale)
    }
    /// Generated distance of level cell `k`'s sample of a column in a smooth
    /// world, before edits ([`crate::smooth`], `smooth_columns_main`).
    pub fn column_distance(
        &self,
        c: &VolumeColumn,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        level: u32,
    ) -> i32 {
        let mut distance = self.ground_distance(c, face, i, j, k, level);
        let Some(v) = &self.volumes else {
            return distance;
        };
        if k < c.top - c.below || k >= c.top + c.above {
            return distance;
        }
        for p in &c.primitives {
            if distance == -smooth::FAR {
                break;
            }
            distance = smooth::carve(distance, v.carve_depth(p, c.x, c.y, k, level, c.height));
        }
        distance
    }
    /// Generated kind of level cell `k` of a column before edits (0 air,
    /// 1 solid): the heightfield, its cliff shape and its caves
    /// (`chunk_columns_main`).
    pub fn column_kind(
        &self,
        c: &VolumeColumn,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        level: u32,
    ) -> u32 {
        if self.grid.is_smooth() {
            return u32::from(self.column_distance(c, face, i, j, k, level) > 0);
        }
        let Some(v) = &self.volumes else {
            return terrain::terrain_kind(c.top, k);
        };
        if c.is_heightfield() || k < c.top - c.below || k >= c.top + c.above {
            return terrain::terrain_kind(c.top, k);
        }
        let mut solid = k < c.top;
        if c.cliff.rise > 0 && k >= c.top - c.cliff.cells && k < c.top + c.cliff.cells {
            let q = self.grid.volume_point(face, i, j, k, level);
            solid = v.cliff_over(&c.cliff, q, c.height, k, level) > 0;
        }
        if solid
            && c.primitives
                .iter()
                .any(|p| v.carves(p, c.x, c.y, k, level, c.height))
        {
            solid = false;
        }
        u32::from(solid)
    }
    /// [`Self::column_kind`] of level cell `(i, j, k)`.
    pub fn generated_kind(&self, face: u8, i: i32, j: i32, k: i32, level: u32) -> u32 {
        let c = self.volume_column(face, i, j, level);
        self.column_kind(&c, face, i, j, k, level)
    }
    /// Generated top of a column (level cells): the first air above its
    /// highest generated solid cell, edits excluded. The heightfield's top
    /// outside the volume's extent; material depth counts from it.
    pub fn generated_top(&self, face: u8, i: i32, j: i32, level: u32) -> i32 {
        let c = self.volume_column(face, i, j, level);
        if c.is_heightfield() {
            return c.top;
        }
        (c.top - c.below..c.top + c.above)
            .rev()
            .find(|&k| self.column_kind(&c, face, i, j, k, level) == 1)
            .map_or(c.top - c.below, |k| k + 1)
    }
    /// Band-limited surface height of a level column, in height units.
    pub fn column_height(&self, face: u8, i: i32, j: i32, level: u32) -> i32 {
        let key = (face, i, j, level);
        if let Some(h) = self.heights.get(&key) {
            return h;
        }
        let h = self
            .field
            .height(crate::terrain::Column { face, i, j, level });
        self.heights.insert(key, h, 1 << 20);
        h
    }
    /// Whether [`Self::column_height`] of this column is at hand: a lookup, no
    /// walk of the terrain.
    pub fn has_column_height(&self, face: u8, i: i32, j: i32, level: u32) -> bool {
        self.heights.get(&(face, i, j, level)).is_some()
    }
    /// Has the heights of the `n` by `n` base columns from `(i, j)` on at hand:
    /// together they cost a fraction of one by one.
    fn have_heights(&self, face: u8, i: i32, j: i32, n: i32) {
        let first = crate::terrain::Column {
            face,
            i,
            j,
            level: 0,
        };
        let known = |c: crate::terrain::Column| self.heights.get(&(face, c.i, c.j, 0)).is_some();
        if first.square(n).all(known) {
            return;
        }
        let mut heights = Vec::with_capacity((n * n) as usize);
        self.field.heights(first, n, &mut heights);
        for (c, height) in first.square(n).zip(heights) {
            self.heights.insert((face, c.i, c.j, 0), height, 1 << 20);
        }
    }
    /// First air layer above the column (level cells).
    pub fn column_top(&self, face: u8, i: i32, j: i32, level: u32) -> i32 {
        terrain::top_cells(&self.grid, self.column_height(face, i, j, level), level)
    }
    /// A layer at least [`Self::column_top`]'s, of the natural terrain
    /// (`TerrainField::height_bound`: cheaper, for bounds).
    pub fn column_top_bound(&self, face: u8, i: i32, j: i32, level: u32) -> i32 {
        // Cached with the heights, keyed past the grid's levels.
        let key = (face, i, j, level + 64);
        let h = self.heights.get(&key).unwrap_or_else(|| {
            let h = self
                .field
                .height_bound(crate::terrain::Column { face, i, j, level });
            self.heights.insert(key, h, 1 << 20);
            h
        });
        terrain::top_cells(&self.grid, h, level)
    }
    /// The brushes of `log` that can change level cell `(i, j, k)` (`k`
    /// `None`: any cell of the column), in order.
    fn face_brushes(
        &self,
        log: &EditLog,
        face: u8,
        i: i32,
        j: i32,
        k: Option<i32>,
        level: u32,
    ) -> Vec<FaceBrush> {
        let margin = self.grid.brush_margin(level);
        let range = |v: i32| {
            [
                (i64::from(v) << level) - margin,
                ((i64::from(v) + 1) << level) - 1 + margin,
            ]
        };
        log.query(face, range(i), range(j), k.map_or(ALL_LAYERS, range), level)
            .into_iter()
            .map(|(id, index)| log.resolved(id).faces[index as usize])
            .collect()
    }
    /// [`Self::face_brushes`] of the large layer: those below their bake
    /// level (baked cells hold them above).
    fn large_brushes(
        &self,
        face: u8,
        i: i32,
        j: i32,
        k: Option<i32>,
        level: u32,
    ) -> Vec<FaceBrush> {
        let mut brushes = self.face_brushes(&self.edits.large, face, i, j, k, level);
        brushes.retain(|fb| level < bake_level(fb));
        brushes
    }
    /// Canonical `(kind, material)` of a level cell: kind 0 air, 1 solid.
    /// Material 0 on a solid cell means "terrain rule".
    pub fn sample_kind(&self, level: u32, face: u8, i: i32, j: i32, k: i32) -> (u32, u32) {
        self.sample_kind_of(level, face, i, j, k, Matter::All)
    }
    /// [`Self::sample_kind`] of `matter`.
    fn sample_kind_of(
        &self,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        matter: Matter,
    ) -> (u32, u32) {
        if self.grid.is_smooth() {
            let (distance, material) = self.sample_distance(level, face, i, j, k, matter);
            return (u32::from(distance > 0), material);
        }
        let kind = self.generated_kind(face, i, j, k, level);
        let features = match matter {
            Matter::All => self.features_at(level, face, i, j, k),
            Matter::Ground => None,
        };
        let (kind, material) = features::apply(features, kind, 0);
        let center = [i, j, k].map(|v| self.grid.sample_half(v, level));
        let point = || self.grid.volume_point(face, i, j, k, level);
        let large = self.large_brushes(face, i, j, Some(k), level);
        let (kind, material) = apply(large.into_iter(), center, point, kind, material);
        let (kind, material) = self
            .edits
            .baked
            .cell(face, level, i, j, k)
            .apply_kind(kind, material);
        apply(
            self.face_brushes(&self.edits.recent, face, i, j, Some(k), level)
                .into_iter(),
            center,
            point,
            kind,
            material,
        )
    }
    /// Canonical `(distance, material)` of a smooth world's sample
    /// ([`crate::smooth`]): solid over 0, and material 0 there means
    /// "terrain rule".
    pub fn sample_distance(
        &self,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        matter: Matter,
    ) -> (i32, u32) {
        let mut column = None;
        self.distance_in(&mut column, level, face, i, j, k, matter)
    }
    /// [`Self::sample_distance`], what its column reads looked up once.
    fn distance_in(
        &self,
        column: &mut Option<RayColumn>,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        matter: Matter,
    ) -> (i32, u32) {
        let features = || self.features_of(matter, level, face, i, j, k);
        self.distance_given(column, level, face, i, j, k, features)
    }
    /// What the features of `matter` make of a level cell.
    fn features_of(
        &self,
        matter: Matter,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
    ) -> Option<Option<u32>> {
        match matter {
            Matter::All => self.features_at(level, face, i, j, k),
            Matter::Ground => None,
        }
    }
    /// [`Self::distance_in`] where `features` says what they make of the cell.
    fn distance_given(
        &self,
        column: &mut Option<RayColumn>,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        features: impl FnOnce() -> Option<Option<u32>>,
    ) -> (i32, u32) {
        let c = self.ray_column(column, level, face, i, j);
        let natural = features()
            .map(featured)
            .unwrap_or_else(|| (self.column_distance(&c.volume, face, i, j, k, level), 0));
        self.edited_distance(c, k, natural)
    }
    /// A smooth world's sample at `k` of column `c` after the edits over
    /// `natural`.
    fn edited_distance(&self, c: &RayColumn, k: i32, natural: (i32, u32)) -> (i32, u32) {
        let (face, i, j, level) = c.key;
        let sample = [i, j, k].map(|v| self.grid.sample_half(v, level));
        let point = || self.grid.volume_point(face, i, j, k, level);
        let edited = |brushes: &[FaceBrush], (distance, material): (i32, u32)| {
            let brushes = brushes.iter().copied();
            apply_depths(
                brushes, sample, point, level, &self.grid, distance, material,
            )
        };
        let (distance, material) = edited(&c.large, natural);
        let baked = self.edits.baked.cell(face, level, i, j, k);
        let (distance, material) = edited(&c.recent, baked.apply(distance, material));
        (distance.clamp(-smooth::FAR, smooth::FAR), material)
    }
    /// Every base cell of the `n`^3 brick at `origin` of `face` (index
    /// `((dj * n) + di) * n + dk`) as [`Self::sample_kind`] and
    /// [`Self::solid_of`] `Matter::Ground` give it: each column's height and
    /// brushes looked up once, and the features near the brick listed once
    /// (`FeatureEval::brick`). The same cells, exactly, as one query each,
    /// at a fraction of their cost. `with_features: false` leaves the
    /// features out (every cell its ground), cheaper still.
    pub fn sample_brick(
        &self,
        face: u8,
        origin: [i32; 3],
        n: i32,
        with_features: bool,
    ) -> Vec<BrickCell> {
        let [i0, j0, k0] = origin;
        let cells = (n * n * n) as usize;
        self.have_heights(face, i0, j0, n);
        let mut features = vec![None; cells];
        let with_features = with_features && !self.features.is_empty();
        if with_features {
            let heights = |f: u8, i: i32, j: i32, level: u32| self.column_height(f, i, j, level);
            let mut cache = ShardedPlacements(&self.placements);
            FeatureEval::with_store(
                &self.features,
                &self.grid,
                &*self.field,
                &heights,
                &mut cache,
            )
            .brick(face, origin, n, &mut features);
        }
        let edited = self.edited_in(face, origin, n);
        // A smooth world's samples keep distances two cells over the ground.
        let over = (self.overhang_height() / self.grid.voxel_size()).ceil() as i32
            + self.grid.brush_margin(0) as i32;
        let mut out = Vec::with_capacity(cells);
        for j in j0..j0 + n {
            for i in i0..i0 + n {
                let column = (((j - j0) * n + (i - i0)) * n) as usize;
                // Over the ground and any overhang: the features alone.
                if !edited && k0 >= self.column_top(face, i, j, 0) + over {
                    out.extend((column..column + n as usize).map(|c| {
                        let (distance, material) = features[c].map_or((-smooth::FAR, 0), featured);
                        BrickCell {
                            all: distance as i8,
                            ground: -smooth::FAR as i8,
                            material,
                        }
                    }));
                    continue;
                }
                let mut looked_up = None;
                let c = self.ray_column(&mut looked_up, 0, face, i, j);
                for k in k0..k0 + n {
                    // Base cells have no far cover (`features_at`).
                    let cell_features = features[column + (k - k0) as usize];
                    if self.grid.is_smooth() {
                        let natural = self.column_distance(&c.volume, face, i, j, k, 0);
                        let ground = self.edited_distance(c, k, (natural, 0));
                        let (all, material) = cell_features
                            .map_or(ground, |f| self.edited_distance(c, k, featured(f)));
                        out.push(BrickCell {
                            all: all as i8,
                            ground: ground.0 as i8,
                            material,
                        });
                        continue;
                    }
                    let generated = self.column_kind(&c.volume, face, i, j, k, 0);
                    let center = [i, j, k].map(|v| self.grid.sample_half(v, 0));
                    let point = || self.grid.volume_point(face, i, j, k, 0);
                    let baked = self.edits.baked.cell(face, 0, i, j, k);
                    let edited = |(kind, material): (u32, u32)| {
                        let (kind, material) =
                            apply(c.large.iter().copied(), center, point, kind, material);
                        let (kind, material) = baked.apply_kind(kind, material);
                        apply(c.recent.iter().copied(), center, point, kind, material)
                    };
                    let ground = edited((generated, 0));
                    let (kind, material) = match cell_features {
                        None => ground,
                        some => edited(features::apply(some, generated, 0)),
                    };
                    let block = |kind| (if kind == 1 { smooth::FAR } else { -smooth::FAR }) as i8;
                    out.push(BrickCell {
                        all: block(kind),
                        ground: block(ground.0),
                        material,
                    });
                }
            }
        }
        out
    }
    /// Whether an edit may touch the `n`^3 base cells at `origin` of `face`.
    fn edited_in(&self, face: u8, origin: [i32; 3], n: i32) -> bool {
        let margin = self.grid.brush_margin(0);
        let range = |a: usize| {
            [
                i64::from(origin[a]) - margin,
                i64::from(origin[a] + n - 1) + margin,
            ]
        };
        let bricks = |a: usize| origin[a].div_euclid(BRICK)..=(origin[a] + n - 1).div_euclid(BRICK);
        [&self.edits.large, &self.edits.recent]
            .iter()
            .any(|log| !log.query(face, range(0), range(1), range(2), 0).is_empty())
            || bricks(0).any(|ci| {
                bricks(1).any(|cj| {
                    let key = ColumnKey {
                        face,
                        level: 0,
                        ci,
                        cj,
                    };
                    self.edits.baked.column(&key).is_some()
                })
            })
    }
    /// [`Self::kind`] for cells walked by a ray: the column's top and
    /// brushes are looked up once per column, not per cell.
    fn kind_in(&self, column: &mut Option<RayColumn>, cell: Cell, matter: Matter) -> u32 {
        self.kind_at(column, 0, cell.face, cell.i, cell.j, cell.k, matter)
    }
    /// What walks read of level column `(i, j)`, kept in `column` while they
    /// stay in it.
    fn ray_column<'a>(
        &self,
        column: &'a mut Option<RayColumn>,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
    ) -> &'a RayColumn {
        let key = (face, i, j, level);
        if column.as_ref().is_none_or(|c| c.key != key) {
            *column = Some(RayColumn {
                key,
                volume: self.volume_column(face, i, j, level),
                large: self.large_brushes(face, i, j, None, level),
                recent: self.face_brushes(&self.edits.recent, face, i, j, None, level),
            });
        }
        column.as_ref().expect("filled above")
    }
    /// Canonical kind of level cell `(i, j, k)` (as [`Self::sample_kind`]),
    /// for walks: the column's height and brushes are looked up once per
    /// column. The last edit that removes or adds at the cell decides its
    /// kind (paint keeps it), so the field is sampled only where none does:
    /// a walk down a dug pit or tunnel crosses carved cells without
    /// evaluating the rock (and its caves) above them.
    fn kind_at(
        &self,
        column: &mut Option<RayColumn>,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        matter: Matter,
    ) -> u32 {
        let features = || self.features_of(matter, level, face, i, j, k);
        self.kind_given(column, level, face, i, j, k, features)
    }
    /// [`Self::kind_at`] where `features` says what they make of the cell.
    fn kind_given(
        &self,
        column: &mut Option<RayColumn>,
        level: u32,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        features: impl FnOnce() -> Option<Option<u32>>,
    ) -> u32 {
        if self.grid.is_smooth() {
            let (distance, _) = self.distance_given(column, level, face, i, j, k, features);
            return u32::from(distance > 0);
        }
        let c = self.ray_column(column, level, face, i, j);
        let center = [i, j, k].map(|v| self.grid.sample_half(v, level));
        let mut q = None;
        let point = || self.grid.volume_point(face, i, j, k, level);
        let mut decided = |brushes: &[FaceBrush]| {
            brushes
                .iter()
                .rev()
                .find(|b| b.op() < 2 && b.contains(center, || *q.get_or_insert_with(&point)))
                .map(|b| b.op())
        };
        if let Some(kind) = decided(&c.recent) {
            return kind;
        }
        if let Some(solid) = self.edits.baked.cell(face, level, i, j, k).solid() {
            return u32::from(solid);
        }
        if let Some(kind) = decided(&c.large) {
            return kind;
        }
        if let Some(v) = features() {
            return u32::from(v.is_some());
        }
        self.column_kind(&c.volume, face, i, j, k, level)
    }
    /// Slope (eighths of a cell per cell) that classifies the materials of
    /// base column (i, j), whatever level draws it: central differences of
    /// level-4 heights two cells (3.2 m) each way, in base layers (as
    /// `tile_slopes_main` in chunk_generate.wgsl evaluates them).
    ///
    /// Block slopes of level-4 cells are interpolated between their centres
    /// (in 32nds, truncated as the shader does).
    pub fn material_slope(&self, face: u8, i: i32, j: i32) -> i32 {
        const LEVEL: u32 = 4;
        // Central differences two level-4 cells each way, in base layers
        // (Q16 level-4 cells in the shader), and the gradient's length,
        // rounded down exactly (`gradient_length` in the shader): the larger
        // difference alone measured slopes across the axes short, and a
        // material threshold on it traced squares on the face's grid.
        let block = |mi: i32, mj: i32| {
            let top = |x: i32, y: i32| {
                terrain::top_cells(&self.grid, self.column_height(face, x, y, LEVEL), 0)
            };
            let di = (top(mi + 2, mj) - top(mi - 2, mj))
                .unsigned_abs()
                .min(46_340);
            let dj = (top(mi, mj + 2) - top(mi, mj - 2))
                .unsigned_abs()
                .min(46_340);
            (((di * di + dj * dj).isqrt() as i32) << (16 - LEVEL)) / 32_768
        };
        let from = self.grid.sample_offset(0) - self.grid.sample_offset(LEVEL);
        let (ri, rj) = (i * 2 + from, j * 2 + from);
        let (ai, aj) = (ri >> 5, rj >> 5);
        let (wi, wj) = (ri - (ai << 5), rj - (aj << 5));
        ((32 - wi) * (32 - wj) * block(ai, aj)
            + wi * (32 - wj) * block(ai + 1, aj)
            + (32 - wi) * wj * block(ai, aj + 1)
            + wi * wj * block(ai + 1, aj + 1))
            >> 10
    }
    /// Canonical kind at a base cell.
    pub fn kind(&self, cell: Cell) -> u32 {
        self.sample_kind(0, cell.face, cell.i, cell.j, cell.k).0
    }
    pub fn solid(&self, cell: Cell) -> bool {
        self.kind(cell) == 1
    }
    /// Whether base cell `cell` is solid `matter`.
    pub fn solid_of(&self, cell: Cell, matter: Matter) -> bool {
        self.sample_kind_of(0, cell.face, cell.i, cell.j, cell.k, matter)
            .0
            == 1
    }
    /// Whether point `p` is in solid `matter`: in a solid block, or under a
    /// smooth world's surface.
    pub fn solid_point(&self, p: DVec3, matter: Matter) -> bool {
        let (cell, at) = self.grid.locate(p);
        match self.seen(&mut SeenColumns::default(), cell, matter) {
            Seen::Clear | Seen::Open(_) => false,
            Seen::Solid => true,
            Seen::Shaped(shape) => shape.holds(within(cell, at)),
            Seen::Ground(corners) => smooth::holds(&corners, cell, at),
        }
    }
    /// The material that an edit or a feature gave base cell `cell`, or
    /// [`material::AIR`]; `None` where it is the land's own
    /// ([`Self::terrain_material`]).
    pub fn given_material(&self, cell: Cell) -> Option<u32> {
        match self.sample_kind(0, cell.face, cell.i, cell.j, cell.k) {
            (0, _) => Some(material::AIR),
            (_, 0) => None,
            (_, given) => Some(given),
        }
    }
    /// Resolved material of a base cell (0 for air).
    pub fn material(&self, cell: Cell) -> u32 {
        self.given_material(cell)
            .unwrap_or_else(|| self.terrain_material(cell))
    }
    /// The solid runs `[bottom, top)` of base column `(i, j)`, in layers from
    /// the lowest up: its ground and edits, features left out. The first has
    /// no bottom (`None`). Only the layers the volume or an edit can change
    /// are sampled, so a column costs its caves and edits, not its height.
    pub fn solid_runs(&self, face: u8, i: i32, j: i32) -> Vec<(Option<i32>, i32)> {
        self.solid_runs_with(&Standing::default(), face, i, j)
    }
    /// The features that may stand over base columns `[i0, i1)` x `[j0, j1)`
    /// of `face`, listed once for [`Self::solid_runs_with`].
    pub fn standing(&self, face: u8, i: [i32; 2], j: [i32; 2]) -> Standing {
        if self.features.is_empty() {
            return Standing::default();
        }
        let heights = |f: u8, i: i32, j: i32, level: u32| self.column_height(f, i, j, level);
        let mut cache = ShardedPlacements(&self.placements);
        let mut features = FeatureEval::with_store(
            &self.features,
            &self.grid,
            &*self.field,
            &heights,
            &mut cache,
        );
        let spawns = 0..features.features.spawns.len();
        Standing(
            spawns
                .flat_map(|s| features.placements_near(s, face, i, j))
                .collect(),
        )
    }
    /// [`Self::solid_runs`] with the features of `standing`, which has to
    /// have been listed around the column: what a body meets in it
    /// (`Matter::All`).
    pub fn solid_runs_with(
        &self,
        standing: &Standing,
        face: u8,
        i: i32,
        j: i32,
    ) -> Vec<(Option<i32>, i32)> {
        let mut runs: Vec<(Option<i32>, i32)> = Vec::new();
        self.blocks_of(standing, Cell::new(face, i, j, 0), |bottom, top, _| {
            join(&mut runs, bottom, top);
        });
        runs
    }
    /// What is solid in the base column of `column`, told once for every
    /// point of it: with the features of `standing`, which has to have been
    /// listed around it, and a column further each way in a smooth world.
    pub fn column_solids(&self, standing: &Standing, column: Cell) -> ColumnSolids {
        if self.grid.is_smooth() {
            return ColumnSolids(Told::Ground(self.ground_of(standing, column)));
        }
        let mut blocks: Vec<(Option<i32>, i32, BlockShape)> = Vec::new();
        self.blocks_of(standing, column, |bottom, top, k| {
            let shape = match k {
                Some(k) if self.grid.is_shaped() => {
                    self.shapes.of(self.material(Cell { k, ..column }))
                }
                _ => BlockShape::CUBE,
            };
            match blocks.last_mut() {
                Some((_, end, last))
                    if Some(*end) == bottom
                        && *last == BlockShape::CUBE
                        && shape == BlockShape::CUBE =>
                {
                    *end = top;
                }
                _ => blocks.push((bottom, top, shape)),
            }
        });
        ColumnSolids(Told::Blocks(blocks))
    }
    /// The layers of base column `(i, j)` that a volume, an edit or a feature
    /// can change, in order, some of them more than once. `featured` is what
    /// the features make of it ([`Standing::column`]).
    fn changed_layers(
        &self,
        volume: &VolumeColumn,
        (first, featured): &(i32, Vec<Option<Option<u32>>>),
        face: u8,
        i: i32,
        j: i32,
    ) -> Vec<(i32, i32)> {
        let volumes = self.volumes.iter();
        let mut changed: Vec<(i32, i32)> = volumes.flat_map(|v| volume.layers(v)).collect();
        if !featured.is_empty() {
            changed.push((*first, first + featured.len() as i32));
        }
        for brush in self
            .large_brushes(face, i, j, None, 0)
            .iter()
            .chain(&self.face_brushes(&self.edits.recent, face, i, j, None, 0))
        {
            // Half cells, a cell's centre at an odd one.
            changed.push((brush.k_lo.div_euclid(2), brush.k_hi.div_euclid(2) + 1));
        }
        let key = BrickKey::of_cell(face, 0, i, j, 0).column();
        if let Some(bricks) = self.edits.baked.column(&key) {
            changed.extend(bricks.iter().map(|(k, _)| (k * BRICK, (k + 1) * BRICK)));
        }
        changed.sort_unstable();
        changed
    }
    /// The solid cells of a base column from the lowest up, `[bottom, top)`:
    /// the terrain's own together, and one by one (their layer the third
    /// value) those a volume, an edit or a feature can change.
    fn blocks_of(
        &self,
        standing: &Standing,
        Cell { face, i, j, .. }: Cell,
        mut solid: impl FnMut(Option<i32>, i32, Option<i32>),
    ) {
        let volume = self.volume_column(face, i, j, 0);
        let featured = standing.column(&self.features, face, i, j);
        let features = |k: i32| *featured.1.get(usize::try_from(k - featured.0).ok()?)?;
        let mut column = None;
        // Where no edit and no volume reaches, the heightfield decides.
        let mut done = None;
        for (low, high) in self.changed_layers(&volume, &featured, face, i, j) {
            let low = done.map_or(low, |done: i32| low.max(done));
            if low >= high {
                continue;
            }
            let natural = low.min(volume.top);
            if done.is_none_or(|done| done < natural) {
                solid(done, natural, None);
            }
            for k in low..high {
                if self.kind_given(&mut column, 0, face, i, j, k, || features(k)) == 1 {
                    solid(Some(k), k + 1, Some(k));
                }
            }
            done = Some(high);
        }
        if done.is_none_or(|done| done < volume.top) {
            solid(done, volume.top, None);
        }
    }
    /// A smooth world's distances along the four edges of a base column, from
    /// the lowest layer up where its surface can be. Where layers are left
    /// out, all of them are as solid as the ones beside them.
    fn ground_of(
        &self,
        standing: &Standing,
        Cell { face, i, j, .. }: Cell,
    ) -> Vec<(i32, [i32; 4])> {
        let edges: [_; 4] = std::array::from_fn(|c| {
            let (i, j) = (i + (c & 1) as i32, j + (c >> 1) as i32);
            let volume = self.volume_column(face, i, j, 0);
            (i, j, volume, standing.column(&self.features, face, i, j))
        });
        let tops = || edges.iter().map(|(.., volume, _)| volume.top);
        let (low, high) = (tops().min(), tops().max());
        let mut changed: Vec<_> = low
            .zip(high)
            .map(|(low, high)| (low - 1, high + 1))
            .into_iter()
            .collect();
        for (i, j, volume, featured) in &edges {
            changed.extend(self.changed_layers(volume, featured, face, *i, *j));
        }
        changed.sort_unstable();
        let mut columns: [Option<RayColumn>; 4] = Default::default();
        let mut ground: Vec<(i32, [i32; 4])> = Vec::new();
        for (low, high) in changed {
            // And the layer beside each end, for the surface between them.
            let next = ground.last().map_or(i32::MIN, |(k, _)| k + 1);
            for k in next.max(low - 1)..=high {
                let distances = std::array::from_fn(|c| {
                    let (i, j, _, (first, featured)) = &edges[c];
                    let features = || *featured.get(usize::try_from(k - first).ok()?)?;
                    self.distance_given(&mut columns[c], 0, face, *i, *j, k, features)
                        .0
                });
                ground.push((k, distances));
            }
        }
        ground
    }
    /// The terrain's own top over base column `(i, j)`: one over its highest
    /// solid cell, caves and overhangs included, edits and features
    /// ignored. A host deciding features from it decides a region the same
    /// whenever it does.
    pub fn terrain_top(&self, face: u8, i: i32, j: i32) -> i32 {
        self.generated_top(face, i, j, 0)
    }
    /// The terrain's rock: its material 64 cells under the middle of the
    /// first face. What a renderer shows where a ray meets ground it has
    /// not generated yet (an edit uncovering it).
    pub fn rock_material(&self) -> u32 {
        let face = self.grid.faces()[0];
        let middle = if self.grid.shape() == Shape::InfinitePlane {
            0
        } else {
            self.grid.cells() / 2
        };
        let top = self.terrain_top(face, middle, middle);
        match self.terrain_material(Cell::new(face, middle, middle, top - 64)) {
            material::AIR => material::STONE,
            m => m,
        }
    }
    /// The material the terrain gives base cell `cell` were it solid there,
    /// edits and features ignored.
    pub fn terrain_material(&self, cell: Cell) -> u32 {
        let slope = self.material_slope(cell.face, cell.i, cell.j);
        // Materials vary in 3D (`shade` samples the cell's volume point): a
        // cliff's voxels are not one column's colour.
        let q = self.grid.volume_point(cell.face, cell.i, cell.j, cell.k, 0);
        let top_height = self.column_height(cell.face, cell.i, cell.j, 0);
        let depth = if self.grid.is_smooth() {
            // A sample near the ground is its surface, however steep.
            let c = self.volume_column(cell.face, cell.i, cell.j, 0);
            match self.ground_distance(&c, cell.face, cell.i, cell.j, cell.k, 0) {
                ..=smooth::SKIN => 0,
                _ => (c.top - 1 - cell.k).max(0),
            }
        } else {
            // Depth counts from the generated top: overhangs and the rock
            // around caves lie below it.
            let generated = self.generated_top(cell.face, cell.i, cell.j, 0);
            (generated - 1 - cell.k).max(0)
        };
        let surface = self.field.surface(
            crate::terrain::Column {
                face: cell.face,
                i: cell.i,
                j: cell.j,
                level: 0,
            },
            top_height,
        ) & 0xff;
        self.field
            .ground_material(q, surface, top_height, depth, slope, cell.k)
            & material::ID
    }
    /// The height (metres over the datum) and the material of the natural ground
    /// at a point of the sphere, smoothed over `width` metres or over a cell of
    /// the coarsest level: for a map of the planet. Where it is level it is made
    /// of that; edits, features, caves and steep rock are not looked at, and
    /// nothing is kept. Up to [`NEAR_MAP`] metres its valleys are where the ground
    /// close by has them ([`TerrainField::on_map`]).
    pub fn ground_on_map(&self, point: DVec3, width: f64) -> (f64, u32) {
        let (cell, _) = self.grid.locate(point);
        let finest = exact::log2((width / self.grid.voxel_size()).max(1.0)) as u32;
        let level = finest.min(self.grid.levels() - 1);
        let column = crate::terrain::Column {
            face: cell.face,
            i: cell.i >> level,
            j: cell.j >> level,
            level,
        };
        let (height, surface) = if width <= NEAR_MAP {
            self.field.on_map(column)
        } else {
            let height = self.field.height(column);
            (height, self.field.surface(column, height))
        };
        let k = terrain::top_cells(&self.grid, height, 0) - 1;
        let q = self.grid.volume_point(cell.face, cell.i, cell.j, k, 0);
        let surface = surface & 0xff;
        let material = self.field.ground_material(q, surface, height, 0, 0, k);
        let metres = f64::from(height) / f64::from(terrain::HEIGHT_ONE);
        (metres, material & material::ID)
    }
    /// The exact base-grid walk of a ray, clipped to the world's shell (or
    /// slab and edges on a plane): `visit` is given each cell in order and
    /// says what the ray meets there, or cannot tell (`None`, which stops the
    /// walk there). `max_distance` may be infinite. What [`Self::raycast`]
    /// walks, over any source of cells (cached query bricks:
    /// `crate::queries`). It is told how far along the ray enters the cell.
    pub fn walk_cells(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        mut visit: impl FnMut(Cell, f64) -> Option<Seen>,
    ) -> Walked {
        if self.grid.is_plane() {
            return self.walk_plane(origin, direction, max_distance, visit);
        }
        let d = direction.normalize();
        let grid = &self.grid;
        let outer = self.outer_radius();
        let b = origin.dot(d);
        let c = origin.length_squared() - outer * outer;
        let mut t = 0.0f64;
        if c > 0.0 {
            let disc = b * b - c;
            if b >= 0.0 || disc < 0.0 {
                return Walked::Miss;
            }
            t = -b - disc.sqrt();
        }
        let limit = max_distance.min(-b + (b * b - c).max(0.0).sqrt());
        let s = grid.voxel_size();
        let eps = s * 1e-6;
        let (mut cell, _) = grid.locate(origin + d * (t + eps));
        let mut previous = cell;
        let mut normal = -d;
        let n = grid.cells();
        let ol = origin.length();
        for _ in 0..4_000_000 {
            if t > limit {
                return Walked::Miss;
            }
            let (mut ground, mut shaped, mut open) = (None, None, None);
            match visit(cell, t) {
                Some(Seen::Solid) => {
                    return Walked::Hit(RayHit {
                        cell,
                        previous,
                        distance: t,
                        normal,
                    })
                }
                Some(Seen::Clear) => {}
                Some(Seen::Open(air)) => open = Some(air),
                Some(Seen::Shaped(shape)) => shaped = Some(shape),
                Some(Seen::Ground(corners)) => ground = Some(corners),
                None => return Walked::Stopped(t),
            }
            // The cells the ray leaves at once, `[lo, hi)` along each axis:
            // its own, or the open ones around it.
            let (lo, hi) = passed(cell, open, n);
            let [fn_, fa, fb] = face_axes(cell.face);
            let mut best = f64::INFINITY;
            let mut step = (0usize, 0i32, DVec3::ZERO);
            for (axis, u) in [fa, fb].into_iter().enumerate() {
                for (wall, dir) in [(hi[axis], 1), (lo[axis], -1)] {
                    let angle = grid.angle(f64::from(wall));
                    let m = u * angle.cos() - fn_ * angle.sin();
                    let dm = d.dot(m);
                    // Leaving through the upper plane needs dm > 0, lower dm < 0.
                    // That exit plane is never behind the ray: a crossing
                    // rounded behind `t` (grazing planes, 6e6 m origins) is
                    // taken now, not dropped (a dropped crossing left the
                    // index stale for the rest of the ray).
                    if (dir == 1 && dm > 0.0) || (dir == -1 && dm < 0.0) {
                        let hit = -origin.dot(m) / dm;
                        if hit < best {
                            best = hit;
                            step = (axis, dir, -m * f64::from(dir));
                        }
                    }
                }
            }
            let r_lo = grid.layer_radius(f64::from(lo[2]));
            let r_hi = match hi[2] {
                // The sky.
                i32::MAX => outer.max(ol + limit) + s,
                top => r_lo + f64::from(top - lo[2]) * s,
            };
            let c_lo = (ol - r_lo) * (ol + r_lo);
            let disc_lo = b * b - c_lo;
            let mut radial = None;
            if disc_lo >= 0.0 {
                let root = disc_lo.sqrt();
                let enter = if b < 0.0 {
                    c_lo / (-b + root)
                } else {
                    -b - root
                };
                // Descending (before the perigee at -b): the lower layer
                // crossing is the exit, wherever rounding puts it.
                if b + t < 0.0 && b + enter < 0.0 {
                    radial = Some((enter, -1));
                }
            }
            if radial.is_none() {
                let c_hi = (ol - r_hi) * (ol + r_hi);
                let root = (b * b - c_hi).max(0.0).sqrt();
                let exit = if b > 0.0 {
                    -c_hi / (b + root)
                } else {
                    -b + root
                };
                radial = Some((exit, 1));
            }
            if let Some((hit, dir)) = radial {
                if hit < best {
                    best = hit;
                    let point = origin + d * hit;
                    step = (2, dir, point.normalize() * f64::from(dir) * -1.0);
                }
            }
            if !best.is_finite() {
                return Walked::Miss;
            }
            if let Some(corners) = ground {
                let span = [t, best.max(t)];
                if let Some(hit) = self.ground_hit(cell, previous, &corners, origin, d, span) {
                    return Walked::Hit(hit);
                }
            }
            if let Some(shape) = shaped {
                let ray = (origin, d, [t, best.max(t)]);
                if let Some(hit) = self.shape_hit(cell, previous, shape, ray, normal) {
                    return Walked::Hit(hit);
                }
            }
            previous = cell;
            t = best.max(t);
            normal = step.2;
            let (axis, dir, _) = step;
            let mut next = cell;
            if open.is_some() {
                // Where it leaves the open cells: on the side it leaves by,
                // the last of them, the others by its point there.
                let at = grid.locate(origin + d * t).0;
                let at = if at.face == cell.face {
                    [at.i, at.j, at.k]
                } else {
                    [cell.i, cell.j, at.k]
                };
                let mut last: [i32; 3] = std::array::from_fn(|a| at[a].clamp(lo[a], hi[a] - 1));
                last[axis] = if dir > 0 { hi[axis] - 1 } else { lo[axis] };
                next = Cell::new(cell.face, last[0], last[1], last[2]);
                previous = next;
            }
            match axis {
                0 => next.i += dir,
                1 => next.j += dir,
                _ => next.k += dir,
            }
            if !(0..n).contains(&next.i) || !(0..n).contains(&next.j) {
                // Radial layers are shared by all faces; only (face, i, j) change.
                next = grid.locate(origin + d * (t + eps.max(t * 1e-12))).0;
                next.k = previous.k;
            }
            cell = next;
        }
        Walked::Miss
    }
    /// Where a ray from `origin` along `d`, inside smooth `cell` over the
    /// distances `span`, meets the surface its `corners` blend to.
    fn ground_hit(
        &self,
        cell: Cell,
        previous: Cell,
        corners: &Corners,
        origin: DVec3,
        d: DVec3,
        span: [f64; 2],
    ) -> Option<RayHit> {
        let local = |t: f64| {
            Some(within(
                cell,
                self.grid.face_coords(cell.face, origin + d * t)?,
            ))
        };
        let (a, b) = (local(span[0])?, local(span[1])?);
        let share = smooth::cross(corners, a, b)?;
        let distance = span[0] + (span[1] - span[0]) * share;
        let normal = self.outward(cell, smooth::gradient(corners, a.lerp(b, share)));
        Some(RayHit {
            cell,
            previous,
            distance,
            normal: normal.unwrap_or(-d),
        })
    }
    /// Where a ray from `origin` along `d`, inside `cell` over the distances
    /// `span`, meets its block of `shape`; `entered` is the normal of the side
    /// it came into the cell by.
    fn shape_hit(
        &self,
        cell: Cell,
        previous: Cell,
        shape: BlockShape,
        (origin, d, span): (DVec3, DVec3, [f64; 2]),
        entered: DVec3,
    ) -> Option<RayHit> {
        let local = |t: f64| {
            Some(within(
                cell,
                self.grid.face_coords(cell.face, origin + d * t)?,
            ))
        };
        let entry = shape.enter(local(span[0])?, local(span[1])?)?;
        let normal = entry.face.and_then(|(axis, up)| {
            let mut inward = DVec3::ZERO;
            inward[axis] = if up { 1.0 } else { -1.0 };
            self.outward(cell, inward)
        });
        // On a face inside its cell, what is built there goes over that face.
        let over = entry.face.and_then(|(axis, up)| self.over(cell, axis, up));
        let previous = over.unwrap_or(previous);
        Some(RayHit {
            cell,
            previous,
            distance: span[0] + (span[1] - span[0]) * entry.share,
            normal: normal.unwrap_or(entered),
        })
    }
    /// The open cell before `cell` for what moves along `axis` (`up` it),
    /// none across a face's edge.
    fn over(&self, cell: Cell, axis: usize, up: bool) -> Option<Cell> {
        let mut at = [cell.i, cell.j, cell.k];
        at[axis] += if up { -1 } else { 1 };
        let within = |v: &i32| (0..self.grid.cells()).contains(v);
        let on_face = self.grid.is_plane() || at[..2].iter().all(within);
        let next = Cell::new(cell.face, at[0], at[1], at[2]);
        (on_face && !self.solid(next)).then_some(next)
    }
    /// What a ray over solid `matter` finds in `cell`.
    fn seen(&self, columns: &mut SeenColumns, cell: Cell, matter: Matter) -> Seen {
        if self.grid.is_smooth() {
            return Seen::of(self.corners(columns, 0, cell, matter));
        }
        if self.clear(columns, 0, cell, matter) {
            Seen::Clear
        } else if self.shapes.all_cubes() {
            Seen::Solid
        } else {
            Seen::block(self.shapes.of(self.material(cell)))
        }
    }
    /// A smooth world's distances at the corners of `cell` of `level`. The four columns
    /// around it are still the next cell's when a walk rises or falls.
    fn corners(
        &self,
        columns: &mut SeenColumns,
        level: u32,
        cell: Cell,
        matter: Matter,
    ) -> Corners {
        let samples = smooth::corner_cells(cell);
        let SeenColumns(columns, nearby) = columns;
        std::array::from_fn(|c| {
            let Cell { face, i, j, k } = samples[c];
            let features = || self.features_on_way(nearby, matter, level, samples[c]);
            self.distance_given(&mut columns[c & 3], level, face, i, j, k, features)
                .0
        })
    }
    /// Cartesian cell walk on a plane grid, clipped to the slab between the
    /// lowest and highest solid layers and to the plane's edges.
    fn walk_plane(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        mut visit: impl FnMut(Cell, f64) -> Option<Seen>,
    ) -> Walked {
        let grid = &self.grid;
        let d = direction.normalize();
        let [n_axis, a_axis, b_axis] = face_axes(crate::grid::PLANE_FACE);
        let Some(o) = grid.face_coords(crate::grid::PLANE_FACE, origin) else {
            return Walked::Miss;
        };
        let s = grid.voxel_size();
        let v = [d.dot(a_axis) / s, d.dot(b_axis) / s, d.dot(n_axis) / s];
        let n = f64::from(grid.cells());
        let lo = [0.0, 0.0, (self.inner_radius() / s).floor()];
        let hi = [n, n, (self.outer_radius() / s).ceil()];
        // Slab clipping in index space (t in metres).
        let (mut t0, mut t1) = (0.0f64, max_distance);
        for axis in 0..3 {
            if v[axis] == 0.0 {
                if o[axis] < lo[axis] || o[axis] >= hi[axis] {
                    return Walked::Miss;
                }
                continue;
            }
            let a = (lo[axis] - o[axis]) / v[axis];
            let b = (hi[axis] - o[axis]) / v[axis];
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t0 > t1 {
            return Walked::Miss;
        }
        let eps = 1e-9;
        let at = |t: f64| [o[0] + v[0] * t, o[1] + v[1] * t, o[2] + v[2] * t];
        let start = at(t0 + eps);
        let mut idx = [0i64; 3];
        for axis in 0..3 {
            idx[axis] = (start[axis].floor() as i64).clamp(lo[axis] as i64, hi[axis] as i64 - 1);
        }
        let step: [i64; 3] = std::array::from_fn(|axis| {
            if v[axis] > 0.0 {
                1
            } else if v[axis] < 0.0 {
                -1
            } else {
                0
            }
        });
        // Where the ray leaves layer `index` of an axis.
        let after = |axis: usize, index: i64| {
            if step[axis] == 0 {
                f64::INFINITY
            } else {
                let boundary = index as f64 + if step[axis] > 0 { 1.0 } else { 0.0 };
                (boundary - o[axis]) / v[axis]
            }
        };
        let mut next: [f64; 3] = std::array::from_fn(|axis| after(axis, idx[axis]));
        let delta: [f64; 3] = std::array::from_fn(|axis| {
            if step[axis] == 0 {
                f64::INFINITY
            } else {
                1.0 / v[axis].abs()
            }
        });
        let axes = [a_axis, b_axis, n_axis];
        let cell_of = |idx: [i64; 3]| {
            Cell::new(
                crate::grid::PLANE_FACE,
                idx[0] as i32,
                idx[1] as i32,
                idx[2] as i32,
            )
        };
        let mut t = t0;
        let mut previous = cell_of(idx);
        let mut normal = -d;
        for _ in 0..4_000_000 {
            if t > t1 {
                return Walked::Miss;
            }
            let cell = cell_of(idx);
            let (mut ground, mut shaped) = (None, None);
            match visit(cell, t) {
                Some(Seen::Solid) => {
                    return Walked::Hit(RayHit {
                        cell,
                        previous,
                        distance: t,
                        normal,
                    })
                }
                Some(Seen::Clear) => {}
                Some(Seen::Open(air)) => {
                    // To the last of the open cells the ray is in: each axis
                    // goes on from the wall before it leaves them.
                    let (low, high) = passed(cell, Some(air), grid.cells());
                    let wall = |axis: usize| match step[axis] {
                        0 => f64::INFINITY,
                        1 => (f64::from(high[axis]) - o[axis]) / v[axis],
                        _ => (f64::from(low[axis]) - o[axis]) / v[axis],
                    };
                    let walls = [wall(0), wall(1), wall(2)];
                    let leaves = walls[0].min(walls[1]).min(walls[2]).max(t);
                    let on = at(leaves);
                    for axis in (0..3).filter(|&axis| step[axis] != 0) {
                        let (low, high) = (i64::from(low[axis]), i64::from(high[axis]) - 1);
                        let last = if walls[axis] <= leaves {
                            if step[axis] > 0 {
                                high
                            } else {
                                low
                            }
                        } else {
                            (on[axis].floor() as i64).clamp(low, high)
                        };
                        // Never back: a floor rounded behind the walk.
                        idx[axis] = if step[axis] > 0 {
                            last.max(idx[axis])
                        } else {
                            last.min(idx[axis])
                        };
                        next[axis] = after(axis, idx[axis]);
                    }
                }
                Some(Seen::Shaped(shape)) => shaped = Some(shape),
                Some(Seen::Ground(corners)) => ground = Some(corners),
                None => return Walked::Stopped(t),
            }
            let cell = cell_of(idx);
            let axis = if next[0] <= next[1] && next[0] <= next[2] {
                0
            } else if next[1] <= next[2] {
                1
            } else {
                2
            };
            if let Some(corners) = ground {
                let span = [t, next[axis]];
                if let Some(hit) = self.ground_hit(cell, previous, &corners, origin, d, span) {
                    return Walked::Hit(hit);
                }
            }
            if let Some(shape) = shaped {
                let ray = (origin, d, [t, next[axis]]);
                if let Some(hit) = self.shape_hit(cell, previous, shape, ray, normal) {
                    return Walked::Hit(hit);
                }
            }
            previous = cell;
            t = next[axis];
            next[axis] += delta[axis];
            idx[axis] += step[axis];
            normal = -axes[axis] * step[axis] as f64;
            if idx[axis] < lo[axis] as i64 || idx[axis] >= hi[axis] as i64 {
                return Walked::Miss;
            }
        }
        Walked::Miss
    }
    /// Ray cast that stops at solid cells (terrain and additions).
    pub fn raycast(&self, origin: DVec3, direction: DVec3, max_distance: f64) -> Option<RayHit> {
        self.raycast_of(origin, direction, max_distance, Matter::All)
    }
    /// [`Self::raycast`] at solid `matter`.
    pub fn raycast_of(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        matter: Matter,
    ) -> Option<RayHit> {
        let mut columns = SeenColumns::default();
        let mut skips = self.skips();
        match self.walk_cells(origin, direction, max_distance, |cell, _| {
            let open = self.open_around(&mut skips, FINEST, cell, matter);
            Some(open.map_or_else(|| self.seen(&mut columns, cell, matter), Seen::Open))
        }) {
            Walked::Hit(hit) => Some(hit),
            Walked::Miss | Walked::Stopped(_) => None,
        }
    }
    /// [`Self::raycast_of`] for a ray of any length (a shot, a line of sight):
    /// the exact cell where it ends, but past [`LONG_CELLS`] cells it finds
    /// its way by the level whose cells are that small a part of the
    /// distance, as a view from there is drawn. So it may pass what is thinner
    /// than that (0.4 % of the distance), and costs about the same number of
    /// cells for each doubling of its length.
    pub fn long_ray(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        matter: Matter,
    ) -> Option<RayHit> {
        let near = self.grid.voxel_size() * LONG_CELLS;
        let coarsest = self.grid.levels() - 1;
        let mut skips = self.skips();
        let mut columns: Vec<SeenColumns> = Vec::new();
        columns.resize_with(coarsest as usize + 1, SeenColumns::default);
        // The cell of each level last found to hold something.
        let mut held: Vec<Option<Cell>> = vec![None; coarsest as usize + 1];
        match self.walk_cells(origin, direction, max_distance, |cell, t| {
            let wide = ((t / near).max(1.0).log2() as u32).min(coarsest);
            let open = self.open_around(&mut skips, FINEST.max(wide + 1), cell, matter);
            if let Some(open) = open {
                return Some(Seen::Open(open));
            }
            for level in (1..=wide).rev() {
                let around =
                    Cell::new(cell.face, cell.i >> level, cell.j >> level, cell.k >> level);
                let at = level as usize;
                if held[at] == Some(around) {
                    continue;
                }
                // A cell of air over it as well: a crest the level leaves out
                // is lower than that.
                let under = Cell {
                    k: around.k - 1,
                    ..around
                };
                if self.clear(&mut columns[at], level, around, matter)
                    && self.clear(&mut columns[at], level, under, matter)
                {
                    let low = around.k << level;
                    return Some(Seen::Open(Open {
                        level,
                        layers: [low, low + (1 << level)],
                    }));
                }
                held[at] = Some(around);
            }
            Some(self.seen(&mut columns[0], cell, matter))
        }) {
            Walked::Hit(hit) => Some(hit),
            Walked::Miss | Walked::Stopped(_) => None,
        }
    }
    /// Whether nothing of `matter` shows in `cell` of `level`.
    fn clear(&self, columns: &mut SeenColumns, level: u32, cell: Cell, matter: Matter) -> bool {
        if self.grid.is_smooth() {
            let corners = self.corners(columns, level, cell, matter);
            return corners.iter().all(|&c| c < 0);
        }
        let Cell { face, i, j, k } = cell;
        let SeenColumns([column, ..], nearby) = columns;
        let features = || self.features_on_way(nearby, matter, level, cell);
        self.kind_given(column, level, face, i, j, k, features) != 1
    }
    /// [`Self::raycast_of`] through every cell on its way.
    #[cfg(test)]
    pub(crate) fn raycast_cell_by_cell(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        matter: Matter,
    ) -> Option<RayHit> {
        let mut columns = SeenColumns::default();
        match self.walk_cells(origin, direction, max_distance, |cell, _| {
            Some(self.seen(&mut columns, cell, matter))
        }) {
            Walked::Hit(hit) => Some(hit),
            Walked::Miss | Walked::Stopped(_) => None,
        }
    }
    /// The hit a renderer drew `distance` along a ray from `origin` (a GPU
    /// pick: what the user aimed at). At level 0 it is exact: the drawn
    /// voxel, and the air cell in front of the face the ray `entered`
    /// (`engine::PickHit`). A coarser level drew a cell standing for many
    /// voxels: the base cells either side of the drawn surface along the
    /// ray.
    pub fn drawn_hit(
        &self,
        origin: DVec3,
        direction: DVec3,
        distance: f64,
        cell: Cell,
        level: u32,
        entered: Option<u32>,
    ) -> RayHit {
        let g = &self.grid;
        let d = direction.normalize();
        let at = origin + d * distance;
        let half = d * g.voxel_size() * 0.5;
        let (mut hit, mut previous) = (g.locate(at + half).0, g.locate(at - half).0);
        if level == 0 {
            hit = cell;
            // Across a face edge the walk's neighbour is on another face.
            let over = |code: u32| self.over(cell, (code >> 1) as usize, code & 1 == 1);
            previous = entered.and_then(over).unwrap_or(previous);
        }
        RayHit {
            cell: hit,
            previous,
            distance,
            normal: -d,
        }
    }
    /// A point `clearance` metres above the solid surface over `p` (a
    /// direction or any point above the ground point on a planet; any point
    /// on a plane).
    ///
    /// Walks the base column under `p` down from the highest layer that can
    /// be solid there (its generated top, the top of an Add brush over it or
    /// of a baked solid cell), with the column's edits queried once: a few
    /// cells, not a ray from the world's outer radius through the edit index
    /// cell by cell.
    pub fn surface_point(&self, p: DVec3, clearance: f64) -> DVec3 {
        self.surface_point_of(p, clearance, Matter::All)
    }
    /// [`Self::surface_point`] over the solid `matter`.
    pub fn surface_point_of(&self, p: DVec3, clearance: f64, matter: Matter) -> DVec3 {
        let g = &self.grid;
        let (cell, _) = g.locate(g.at_radial(p, g.radius()));
        if g.is_smooth() {
            // The highest ground of the cell's four samples, then the
            // surface between them under `p`.
            let top = (0..4)
                .map(|c| self.solid_top(cell.face, cell.i + (c & 1), cell.j + (c >> 1), matter))
                .max()
                .expect("four samples");
            let above = g.layer_radius(f64::from(top + 1));
            let from = g.at_radial(p, above);
            let height = self
                .raycast_of(from, -g.up(from), f64::INFINITY, matter)
                .map_or(above, |hit| above - hit.distance);
            return g.at_radial(p, height + clearance);
        }
        let top = self.solid_top(cell.face, cell.i, cell.j, matter);
        g.at_radial(p, g.layer_radius(f64::from(top)) + clearance)
    }
    /// One over the highest layer of base column `(i, j)` that can be solid:
    /// its generated `top`, the features over it, an Add brush or a baked
    /// solid cell.
    fn solid_ceiling(
        &self,
        column: &mut Option<RayColumn>,
        face: u8,
        i: i32,
        j: i32,
        top: i32,
        matter: Matter,
    ) -> i32 {
        let c = self.ray_column(column, 0, face, i, j);
        let added = c
            .large
            .iter()
            .chain(&c.recent)
            .filter(|b| b.op() == 1)
            .map(|b| b.k_hi.div_euclid(2) + 1)
            .max()
            .unwrap_or(i32::MIN);
        let baked = self
            .edits
            .baked
            .solid_top(face, 0, i, j)
            .unwrap_or(i32::MIN);
        (top + self.features_above_of(matter)).max(added).max(baked)
    }
    /// One over the highest solid base cell of column `(i, j)`.
    fn solid_top(&self, face: u8, i: i32, j: i32, matter: Matter) -> i32 {
        let g = &self.grid;
        let mut column = None;
        let top = self.generated_top(face, i, j, 0);
        let mut k = self.solid_ceiling(&mut column, face, i, j, top, matter);
        let floor = ((self.inner_radius() - g.radius()) / g.voxel_size()).floor() as i32;
        while k > floor && self.kind_in(&mut column, Cell::new(face, i, j, k - 1), matter) != 1 {
            k -= 1;
        }
        k
    }
    /// `limit`, or less where an addition (an Add brush or a baked solid
    /// cell) may lie within `limit` of `eye`, conservatively.
    pub(crate) fn addition_clearance(&self, eye: DVec3, cell: Cell, limit: f64) -> f64 {
        let g = &self.grid;
        if limit <= 0.0 || self.edit_top < g.radial(eye) - limit {
            return limit;
        }
        let base = if g.is_plane() {
            g.voxel_size()
        } else {
            g.delta() * g.radius() * 0.7
        };
        let reach = (limit / base).ceil() as i64 + 1;
        let (i, j) = (i64::from(cell.i), i64::from(cell.j));
        let mut clearance = limit;
        for log in [&self.edits.large, &self.edits.recent] {
            for (id, index) in log.query(
                cell.face,
                [i - reach, i + reach],
                [j - reach, j + reach],
                ALL_LAYERS,
                0,
            ) {
                if log.resolved(id).faces[index as usize].op() != 1 {
                    continue;
                }
                let brush = &log.resolved(id).brush;
                // A box's farthest corner bounds it whatever its frame.
                let extent = match brush.shape {
                    crate::edits::BrushShape::Sphere => brush.radius,
                    crate::edits::BrushShape::Cube | crate::edits::BrushShape::Tilted { .. } => {
                        let half_height = if brush.height > 0.0 {
                            brush.height
                        } else {
                            brush.radius
                        };
                        (2.0 * brush.radius * brush.radius + half_height * half_height).sqrt()
                    }
                };
                let distance = (eye.distance(DVec3::from_array(brush.center)) - extent).max(0.0);
                clearance = clearance.min(distance);
            }
        }
        // Baked additions: the highest solid cell of every store column in
        // reach (base columns while few, else the coarsest level that keeps
        // them few, whose cells are majorities of their children).
        let mut level = 0;
        while ((reach >> level) * 2 / 8 + 1).pow(2) > 1024 {
            level += 1;
        }
        let columns = (reach >> level) / 8 + 1;
        let (ci, cj) = (
            i64::from(cell.i >> level) / 8,
            i64::from(cell.j >> level) / 8,
        );
        let height = g.height(eye);
        for a in ci - columns..=ci + columns {
            for b in cj - columns..=cj + columns {
                let key = ColumnKey {
                    face: cell.face,
                    level: level as u8,
                    ci: a as i32,
                    cj: b as i32,
                };
                let Some(column) = self.edits.baked.column(&key) else {
                    continue;
                };
                let Some(&(bk, _)) = column.last() else {
                    continue;
                };
                let top = f64::from((bk + 1) * crate::grid::BRICK) * g.level_size(level);
                clearance = clearance.min((height - top).max(0.0));
            }
        }
        clearance
    }
    /// The floor below known-air layer `air` of base column `(i, j)`,
    /// starting at the probe `k` below it (`k < air`), as a height above
    /// it: a walk down whose stride grows with the distance walked (a step
    /// per 1/16 of it, so about a hundred cells to 400 m), refined to the
    /// exact air-to-solid layer. A solid slab thinner than the stride there
    /// can be stepped over (a cave roof or floor, a floating block).
    fn ground_below(
        &self,
        start: Cell,
        air: i32,
        height: f64,
        matter: Matter,
        column: &mut Option<RayColumn>,
    ) -> f64 {
        const REACH: i32 = 4096;
        let g = &self.grid;
        let s = g.voxel_size();
        let floor = ((self.inner_radius() - g.radius()) / s).floor() as i32;
        let (face, i, j) = (start.face, start.i, start.j);
        let mut k = start.k;
        let solid = |column: &mut Option<RayColumn>, k: i32| {
            self.kind_in(column, Cell::new(face, i, j, k), matter) == 1
        };
        let mut air = air;
        let start_air = air;
        while k > floor && start_air - k <= REACH {
            if solid(column, k) {
                // Air at `air`, solid at `k`: the topmost solid layer between.
                let mut lo = k;
                while air - lo > 1 {
                    let mid = (air + lo) / 2;
                    if solid(column, mid) {
                        lo = mid;
                    } else {
                        air = mid;
                    }
                }
                return height - f64::from(lo + 1) * s;
            }
            air = k;
            k -= 1 + (start_air - k) / 16;
        }
        height - f64::from(air) * s
    }
    /// The biome of the place `p` stands over (`biomes`), none for a terrain
    /// without a table.
    pub fn biome(&self, p: DVec3) -> Option<&str> {
        let (cell, _) = self.grid.locate(p);
        let column = self.grid.domain_point(cell.face, cell.i, cell.j, 0);
        self.field.biome(column)
    }

    /// Height of `eye` above the ground directly below it, along the local
    /// vertical: the surface as edited over open terrain, the floor of the
    /// hollow below the eye in the air of a pit, tunnel or cave, and
    /// additions standing above either (negative when buried in solid
    /// rock). Unlike [`Self::eye_clearance`] this is not a bound on the
    /// distance to all terrain: it is the altitude a camera or vehicle
    /// moves by.
    ///
    /// A dug surface is found whether the eye is inside the hollow or above
    /// its old, generated top. The floor is found by a walk down the column
    /// whose stride grows with the distance walked (a step per 1/16 of it,
    /// so about a hundred cells to 400 m), refined to the exact
    /// air-to-solid layer; a solid slab thinner than the stride there can be
    /// stepped over.
    pub fn ground_height(&self, eye: DVec3) -> f64 {
        self.ground_height_of(eye, Matter::All)
    }
    /// [`Self::ground_height`] over the solid `matter`.
    pub fn ground_height_of(&self, eye: DVec3, matter: Matter) -> f64 {
        let g = &self.grid;
        let (cell, _) = g.locate(eye);
        let (face, i, j) = (cell.face, cell.i, cell.j);
        // The generated top: overhang lips and cave mouths included.
        let top = self.generated_top(face, i, j, 0);
        let height = g.height(eye);
        let s = g.voxel_size();
        let mut column = None;
        let solid = |column: &mut Option<RayColumn>, k: i32| {
            self.kind_in(column, Cell::new(face, i, j, k), matter) == 1
        };
        if cell.k >= top {
            // At or over the generated top: features and additions may
            // stand on it, and a dig may have taken the surface away.
            let ceiling = self.solid_ceiling(&mut column, face, i, j, top, matter);
            let mut k = ceiling.min(cell.k);
            while k > top && !solid(&mut column, k - 1) {
                k -= 1;
            }
            if k > top {
                return height - f64::from(k) * s;
            }
            // No solid above the generated top. The surface itself may be
            // edited: a dig leaves air where the generated top's cell was.
            if solid(&mut column, top - 1) {
                return height - f64::from(top) * s;
            }
            return self.ground_below(
                Cell::new(face, i, j, top - 2),
                top - 1,
                height,
                matter,
                &mut column,
            );
        }
        if solid(&mut column, cell.k) {
            return height - f64::from(top) * s;
        }
        self.ground_below(
            Cell::new(face, i, j, cell.k - 1),
            cell.k,
            height,
            matter,
            &mut column,
        )
    }
    /// The normal of the ground's surface at `point`, edits included: out of
    /// the solid, in the world. Unlike [`Self::material_slope`] (the
    /// generated heightfield's slope) a dug pit, a built wall, a cave and a
    /// feature all shape it. Zero where there is no surface near (inside
    /// solid rock, in open air).
    ///
    /// In a smooth world it is the distance's difference half a cell each
    /// way, as the ground is shaded. In a block world, whose faces have only
    /// their own normals ([`RayHit::normal`]), it is that of the surface the
    /// blocks approximate: the gradient of their density, each solid cell's
    /// centre weighted by a quadratic B-spline over the 3x3x3 cells around
    /// `point`. It is the face's own where the ground is flat and rounds
    /// edges, steps and corners over about a cell.
    pub fn smooth_normal(&self, point: DVec3) -> DVec3 {
        self.smooth_normal_of(point, Matter::All)
    }
    /// [`Self::smooth_normal`] over the solid `matter`.
    pub fn smooth_normal_of(&self, point: DVec3, matter: Matter) -> DVec3 {
        let (cell, at) = self.grid.locate(point);
        let gradient = if self.grid.is_smooth() {
            self.distance_gradient(cell, at, matter)
        } else {
            self.density_gradient(cell, at, matter)
        };
        self.outward(cell, gradient).unwrap_or(DVec3::ZERO)
    }
    /// Gradient, per cell along the axes of `cell`'s face, of a smooth
    /// world's distance at grid coordinates `at`: its difference half a cell
    /// each way (one way at the face's edge, where the samples end).
    fn distance_gradient(&self, cell: Cell, at: [f64; 3], matter: Matter) -> DVec3 {
        let n = f64::from(self.grid.cells());
        let mut columns: [SeenColumns; 5] = Default::default();
        DVec3::from_array(std::array::from_fn(|axis| {
            let side = |way: f64| {
                let mut p = at;
                p[axis] += way;
                if axis < 2 {
                    p[axis] = p[axis].clamp(0.0, n);
                }
                p
            };
            let ends = [side(-0.5), side(0.5)];
            let values = [0, 1].map(|end| {
                let p = ends[end];
                let low = |v: f64, last: f64| v.floor().min(last) as i32;
                let c = Cell::new(
                    cell.face,
                    low(p[0], n - 1.0),
                    low(p[1], n - 1.0),
                    low(p[2], f64::MAX),
                );
                // Up and down keep to the columns of the point's own cell.
                let columns = &mut columns[if axis == 2 { 4 } else { axis * 2 + end }];
                let corners = self.corners(columns, 0, c, matter);
                let own = DVec3::from_array(p) - DVec3::new(c.i.into(), c.j.into(), c.k.into());
                smooth::blend(&corners, own)
            });
            (values[1] - values[0]) / (ends[1][axis] - ends[0][axis])
        }))
    }
    /// Gradient, per cell along the axes of `cell`'s face, of the density of
    /// a block world's solid cells at grid coordinates `at` in `cell`.
    fn density_gradient(&self, cell: Cell, at: [f64; 3], matter: Matter) -> DVec3 {
        let base = [cell.i, cell.j, cell.k];
        let [wx, wy, wz] = [0, 1, 2].map(|axis| {
            [-1, 0, 1].map(|n| spline_weights(at[axis] - (f64::from(base[axis] + n) + 0.5)))
        });
        let mut gradient = DVec3::ZERO;
        for (i, x) in (cell.i - 1..).zip(wx) {
            for (j, y) in (cell.j - 1..).zip(wy) {
                let mut column = None;
                for (k, z) in (cell.k - 1..).zip(wz) {
                    if self.kind_near(&mut column, cell.face, i, j, k, matter) == 1 {
                        gradient += DVec3::new(x.1 * y.0 * z.0, x.0 * y.1 * z.0, x.0 * y.0 * z.1);
                    }
                }
            }
        }
        gradient
    }
    /// The way out of the solid whose density or distance grows by
    /// `gradient` per cell along the axes of `cell`: a covector, to the world
    /// by the cell frame's inverse transposed (a planet's cells are skewed
    /// towards its cube's corners). `None` where it is flat.
    fn outward(&self, cell: Cell, gradient: DVec3) -> Option<DVec3> {
        let [i0, i1, i2] = self.cell_frame_rows(cell);
        let out = -(gradient.x * i0 + gradient.y * i1 + gradient.z * i2);
        (gradient.length_squared() > 1e-12)
            .then(|| out.try_normalize())
            .flatten()
    }
    /// The rows of the inverse of base cell `cell`'s frame: the mapping from
    /// cell coordinates (i, j, k) to the world (`chunk_draw.wgsl`'s
    /// `cell_frame` at an exact level). Its inverse transposed maps a
    /// cell-space gradient to the world.
    fn cell_frame_rows(&self, cell: Cell) -> [DVec3; 3] {
        let g = &self.grid;
        let [n, a, b] = face_axes(cell.face);
        let s = g.voxel_size();
        if g.is_plane() {
            return [a / s, b / s, n / s];
        }
        let u = exact::tan(g.angle(f64::from(cell.i) + 0.5));
        let v = exact::tan(g.angle(f64::from(cell.j) + 0.5));
        let w = n + a * u + b * v;
        let len = w.length();
        let dir = w / len;
        let delta = g.delta();
        let radius = g.layer_radius(f64::from(cell.k) + 0.5);
        let mx = (a - dir * dir.dot(a)) * (radius * (1.0 + u * u) * delta / len);
        let my = (b - dir * dir.dot(b)) * (radius * (1.0 + v * v) * delta / len);
        let mz = dir * s;
        let det = mx.dot(my.cross(mz));
        [my.cross(mz) / det, mz.cross(mx) / det, mx.cross(my) / det]
    }
    /// Canonical kind of base cell `(face, i, j, k)`, across a face edge
    /// resolving the cell holding the extended cell's centre: the same cell
    /// the walk's neighbour is.
    fn kind_near(
        &self,
        column: &mut Option<RayColumn>,
        face: u8,
        i: i32,
        j: i32,
        k: i32,
        matter: Matter,
    ) -> u32 {
        let g = &self.grid;
        if g.is_plane() || ((0..g.cells()).contains(&i) && (0..g.cells()).contains(&j)) {
            return self.kind_at(column, 0, face, i, j, k, matter);
        }
        let centre = g.position(
            face,
            [f64::from(i) + 0.5, f64::from(j) + 0.5, f64::from(k) + 0.5],
        );
        let (cell, _) = g.locate(centre);
        self.kind_at(column, 0, cell.face, cell.i, cell.j, cell.k, matter)
    }
}

/// The quadratic B-spline kernel at distance `x` (cells): its value and
/// slope. It spans three cells, so a point in a cell meets exactly that cell
/// and its neighbours, and its sum over a lattice is 1 (a flat face keeps
/// its normal), with a continuous slope.
fn spline_weights(x: f64) -> (f64, f64) {
    let a = x.abs();
    if a < 0.5 {
        (0.75 - a * a, -2.0 * x)
    } else if a < 1.5 {
        let u = 1.5 - a;
        (0.5 * u * u, -x.signum() * u)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edits::{BrushOp, BrushShape};

    fn planet() -> Planet {
        Planet::new(PlanetRecipe::default()).unwrap()
    }

    /// A map of points far apart has the valleys of the ground close by: over two
    /// mountain ranges of an Earth it is off by what lies between its points on
    /// slopes of a twentieth, the gullies, and no more.
    #[test]
    fn a_wide_map_has_the_ground_of_a_near_one() {
        let planet = planet();
        for middle in [DVec3::new(0.3, 0.5, 0.8), DVec3::new(-0.6, 0.35, 0.1)] {
            let middle = middle.normalize();
            let across = middle.any_orthonormal_vector();
            let along = middle.cross(across);
            for width in [64.0, 250.0] {
                let (mut off, mut uneven) = (0.0, 0.0);
                for n in 0..256 {
                    let at = [n % 16, n / 16].map(|n| 500.0 * f64::from(n));
                    let place = (across * at[0] + along * at[1]) / planet.grid().radius();
                    let height = |width| planet.ground_on_map(middle + place, width).0;
                    let near = height(0.1);
                    off += (height(width) - near).powi(2) / 256.0;
                    uneven += (height(16_000.0) - near).powi(2) / 256.0;
                }
                let (off, uneven) = (f64::sqrt(off), f64::sqrt(uneven));
                assert!(off < width / 20.0, "{off} m at {width} m");
                assert!(uneven > 2.0 * off, "{uneven} m: no hills there to miss");
            }
        }
    }

    /// A column's runs are its solid cells, whatever made them: the natural
    /// ground with its caves, brushes still recent, baked or large.
    #[test]
    fn solid_runs_are_the_solid_cells() {
        for surface in [Surface::Blocks, Surface::Smooth] {
            let recipe = PlanetRecipe {
                surface,
                ..PlanetRecipe::default()
            };
            runs_are_the_solid_cells(Planet::new(recipe.clone()).unwrap(), Matter::Ground);
            // A forest, dug into as the ground is.
            let features =
                crate::feature_recipe::FeatureRecipe::earth().grow(recipe.voxel_size_m, 7);
            let forest = Planet::new(PlanetRecipe { features, ..recipe }).unwrap();
            runs_are_the_solid_cells(forest, Matter::All);
        }
    }

    /// Only the layers a cliff or a cave may change are asked for
    /// ([`VolumeColumn::layers`]), and the runs are the ground's all the same.
    #[test]
    fn solid_runs_ask_only_where_caves_and_cliffs_are() {
        let planet = planet();
        let part = planet.grid().cells() / 12;
        let (mut caves, mut cliffs, mut all, mut asked) = (0, 0, 0, 0);
        // Hills with caves under them, every third column of 180 x 120.
        for (n, m) in (0..40).flat_map(|n| (0..60).map(move |m| (n, m))) {
            let (face, i, j) = (0, 3 * part + 3 * m, 4 * part + 3 * n);
            let c = planet.volume_column(face, i, j, 0);
            if c.is_heightfield() {
                continue;
            }
            caves += i32::from(!c.primitives.is_empty());
            cliffs += i32::from(c.cliff.rise > 0);
            all += c.below + c.above;
            let layers = c.layers(planet.volumes.as_ref().unwrap());
            asked += layers.map(|(from, to)| to - from).sum::<i32>();
            let runs = planet.solid_runs(face, i, j);
            for k in c.top - c.below - 3..c.top + c.above + 3 {
                let in_run =
                    |run: &(Option<i32>, i32)| run.0.is_none_or(|low| low <= k) && k < run.1;
                let solid = planet.column_kind(&c, face, i, j, k, 0) == 1;
                assert_eq!(runs.iter().any(in_run), solid, "{i} {j} {k}: {runs:?}");
            }
        }
        println!("{caves} with caves, {cliffs} with cliffs: {asked} of {all} layers");
        assert!(
            caves > 1000 && cliffs > 50,
            "{caves} caves, {cliffs} cliffs"
        );
        assert!(asked * 4 < all * 3, "{asked} of {all}");
    }

    /// A slab's column ends half a cell up, a stair's where it is asked, and
    /// under a slab hung from a block there is room.
    #[test]
    fn solids_follow_the_blocks_shapes() {
        let mut planet = planet();
        let (slab, stairs, hung) = (100, 101, 102);
        planet.set_shapes(BlockShapes::new([
            (slab, BlockShape::SLAB),
            (stairs, BlockShape::STAIRS),
            (hung, BlockShape::SLAB.flipped()),
        ]));
        let (face, middle) = (2, planet.grid().cells() / 2);
        let top = planet.generated_top(face, middle, middle, 0) + 40;
        for (up, material) in [(0, slab), (2, stairs), (4, hung), (5, material::STONE)] {
            let at = Cell::new(face, middle, middle, top + up);
            planet
                .apply(Brush {
                    center: planet.grid().cell_center(at).to_array(),
                    radius: planet.grid().voxel_size() * 0.5,
                    shape: BrushShape::Cube,
                    op: BrushOp::Add,
                    material,
                    height: 0.0,
                })
                .unwrap();
        }
        let column = Cell::new(face, middle, middle, 0);
        for (x, step) in [(0.2, 0.5), (0.8, 1.0)] {
            let mut runs = Vec::new();
            planet
                .column_solids(&Standing::default(), column)
                .runs([x, 0.3], &mut runs);
            let over = |layer: f64| layer - f64::from(top);
            let above: Vec<_> = runs
                .iter()
                .filter_map(|(bottom, end)| Some((over((*bottom)?), over(*end))))
                .filter(|(bottom, _)| *bottom >= 0.0)
                .collect();
            assert_eq!(above, [(0.0, 0.5), (2.0, 2.0 + step), (4.5, 6.0)]);
        }
    }

    fn runs_are_the_solid_cells(mut planet: Planet, matter: Matter) {
        let (voxel, face) = (planet.grid().voxel_size(), 2u8);
        let near = |v: i32| [v - 30, v + 31];
        // With features: where some stand, from the face's middle on.
        let middle = (0..200)
            .map(|n| planet.grid().cells() / 2 + n * 250)
            .find(|&m| {
                matter == Matter::Ground || !planet.standing(face, near(m), near(m)).0.is_empty()
            })
            .expect("a place where something grows");
        let top = planet.generated_top(face, middle, middle, 0);
        // More brushes than stay recent, over and under the ground, small
        // and larger than what bakes into cells.
        let mut rng = 1u32;
        let mut random = |n: i32| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as i32 % (2 * n + 1) - n
        };
        for n in 0..RECENT_BRUSHES as i32 * 2 {
            let at = Cell::new(
                face,
                middle + random(20),
                middle + random(20),
                top + random(60),
            );
            planet
                .apply(Brush {
                    center: planet.grid().cell_center(at).to_array(),
                    radius: voxel
                        * if n % 40 == 0 {
                            40.0
                        } else {
                            f64::from(2 + n % 9)
                        },
                    shape: if n % 3 == 0 {
                        BrushShape::Cube
                    } else {
                        BrushShape::Sphere
                    },
                    op: if n % 2 == 0 {
                        BrushOp::Remove
                    } else {
                        BrushOp::Add
                    },
                    material: material::STONE,
                    height: 0.0,
                })
                .unwrap();
        }
        let mut split = 0;
        let (standing, layers) = match matter {
            Matter::Ground => (Standing::default(), 400),
            Matter::All => (planet.standing(face, near(middle), near(middle)), 150),
        };
        for (di, dj) in (0..400).map(|n| (n % 20 * 3 - 30, n / 20 * 3 - 30)) {
            let (i, j) = (middle + di, middle + dj);
            let runs = planet.solid_runs_with(&standing, face, i, j);
            split += usize::from(runs.len() > 1);
            assert!(runs.windows(2).all(|w| Some(w[0].1) < w[1].0), "{runs:?}");
            for k in top - layers..top + layers {
                let in_run = runs
                    .iter()
                    .any(|&(low, high)| low.is_none_or(|low| low <= k) && k < high);
                let solid = planet.solid_of(Cell::new(face, i, j, k), matter);
                assert_eq!(
                    in_run, solid,
                    "column {i} {j}, layer {k}, top {top}: {runs:?}"
                );
            }
        }
        assert!(split > 50, "only {split} columns had more than one run");
        // And at points of a column: its cells, or where the smooth surface is.
        let mut found = Vec::new();
        for n in 0..60 {
            let column = Cell::new(face, middle + n * 7 % 61 - 30, middle + n * 11 % 61 - 30, 0);
            let solids = planet.column_solids(&standing, column);
            let mut seen = SeenColumns::default();
            for at in [[0.1, 0.8], [0.5, 0.5], [0.97, 0.03]] {
                solids.runs(at, &mut found);
                assert!(found.windows(2).all(|w| Some(w[0].1) < w[1].0), "{found:?}");
                for step in -4 * layers..4 * layers {
                    let layer = f64::from(top) + (f64::from(step) + 0.5) / 4.0;
                    let end = |end: f64| (layer - end).abs() < 1.0e-3;
                    if found.iter().any(|run| run.0.is_some_and(end) || end(run.1)) {
                        continue;
                    }
                    let in_run = found
                        .iter()
                        .any(|&(low, high)| low.is_none_or(|low| low < layer) && layer < high);
                    let cell = Cell {
                        k: layer.floor() as i32,
                        ..column
                    };
                    let solid = match planet.seen(&mut seen, cell, matter) {
                        Seen::Solid => true,
                        Seen::Ground(corners) => {
                            smooth::blend(&corners, DVec3::new(at[0], at[1], layer.rem_euclid(1.0)))
                                > 0.0
                        }
                        _ => false,
                    };
                    assert_eq!(in_run, solid, "{column:?} {at:?}, layer {layer}: {found:?}");
                }
            }
        }
    }

    /// Over a feature (a tree on Earth), every query of all matter stops at
    /// it; the ground's pass through it to the terrain: what an editor
    /// camera flies through and lands on.
    #[test]
    fn ground_matter_passes_features() {
        let planet = Planet::new(PlanetRecipe {
            radius_m: EARTH_RADIUS,
            terrain: crate::layers::TerrainLayers::earth().source(7),
            features: crate::feature_recipe::FeatureRecipe::earth().grow(0.1, 7),
            ..Default::default()
        })
        .unwrap();
        let g = planet.grid();
        let heights = |f: u8, i: i32, j: i32, level: u32| planet.column_height(f, i, j, level);
        let mut cache = crate::features::PlacementCache::default();
        let mut eval = FeatureEval::new(&*planet.features, g, planet.field(), &heights, &mut cache);
        // A feature's solid cell over the terrain, in the column of its
        // anchor, wherever on the planet one grows.
        let mut spots = terrain::Spots::new(g, 40, 40, 3);
        let kinds = planet.features.spawns.len();
        let (face, cell, ground) = (0..40)
            .map(|_| spots.column())
            .flat_map(|(f, i, j)| (0..kinds).map(move |s| (s, f, i, j)))
            .flat_map(|(s, f, i, j)| {
                let near = eval.placements_near(s, f, [i, i + 1000], [j, j + 1000]);
                near.into_iter().map(move |p| (f, p))
            })
            .find_map(|(face, p)| {
                let ground = planet.terrain_top(face, p.i, p.j);
                (ground..ground + 400)
                    .map(|k| Cell::new(face, p.i, p.j, k))
                    .find(|c| matches!(planet.features_at(0, face, c.i, c.j, c.k), Some(Some(_))))
                    .map(|c| (face, c, ground))
            })
            .expect("a feature over the terrain");
        assert!(
            planet.solid_of(cell, Matter::All) && planet.solid(cell),
            "{cell:?}"
        );
        assert!(
            !planet.solid_of(cell, Matter::Ground),
            "the ground has no feature at {cell:?}"
        );
        // From above: all matter lands on the feature, the ground on the terrain.
        let eye = g.position(
            face,
            [
                f64::from(cell.i) + 0.5,
                f64::from(cell.j) + 0.5,
                f64::from(ground + 600),
            ],
        );
        let over_ground = planet.ground_height_of(eye, Matter::Ground);
        assert!(
            (over_ground - 600.0 * g.voxel_size()).abs() < 1e-4,
            "{over_ground}"
        );
        assert!(
            planet.ground_height_of(eye, Matter::All)
                <= over_ground - f64::from(cell.k + 1 - ground) * g.voxel_size() + 1e-4
        );
        let landed = planet.surface_point_of(eye, 0.0, Matter::Ground);
        assert!((g.height(landed) - f64::from(ground) * g.voxel_size()).abs() < 1e-4);
    }

    /// A thread that panics holding one of the world's caches leaves the
    /// world answering: every query after it reads the caches as they are
    /// (whole entries), with the answers of a world never touched.
    #[test]
    fn a_panic_holding_a_cache_does_not_poison_the_world() {
        let recipe = PlanetRecipe {
            terrain: crate::layers::TerrainLayers::earth().source(7),
            features: crate::feature_recipe::FeatureRecipe::earth().grow(0.1, 7),
            ..Default::default()
        };
        let planet = Planet::new(recipe.clone()).unwrap();
        let (face, c0) = (2u8, planet.grid().cells() / 2);
        let top = planet.column_top(face, c0, c0, 0);
        let cells: Vec<Cell> = (0..40)
            .flat_map(|d| (-3..6).map(move |k| Cell::new(face, c0 + d * 7, c0 - d * 3, top + k)))
            .collect();
        // Warm, so the caches hold entries when they are poisoned.
        for cell in &cells[..90] {
            planet.material(*cell);
        }
        let key = (face, c0, c0, 0u32);
        let pkey = (0u32, face, c0, c0);
        let panicked = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _placements = planet.placements.shard(&pkey);
                    let _heights = planet.heights.shard(&key);
                    let _columns = planet.volume_columns.shard(&key);
                    let _networks = planet.networks.shard(&(face, 0, 0));
                    panic!("a query fell over holding the caches");
                })
                .join()
        });
        assert!(panicked.is_err() && planet.placements.is_shard_poisoned(&pkey));
        let fresh = Planet::new(recipe).unwrap();
        for cell in &cells {
            assert_eq!(planet.material(*cell), fresh.material(*cell), "{cell:?}");
            assert_eq!(
                planet.solid_of(*cell, Matter::All),
                fresh.solid_of(*cell, Matter::All)
            );
        }
        assert_eq!(
            planet.sample_brick(face, [c0, c0, top - 8], 16, true),
            fresh.sample_brick(face, [c0, c0, top - 8], 16, true)
        );
        assert_eq!(
            planet.cave_network(face, 0, 0),
            fresh.cave_network(face, 0, 0)
        );
    }

    /// A terrain cache holds about what it is told to keep: a shard that
    /// fills starts over alone, the others keep what they know.
    #[test]
    fn a_full_cache_shard_starts_over_alone() {
        let cache = TerrainCache::<(u8, i32, i32, u32), i32>::default();
        let kept = CACHE_SHARDS * 32;
        let mut most = 0;
        for n in 0..20_000i32 {
            let key = (0, n, n * 7, 0);
            cache.insert(key, n, kept);
            assert_eq!(cache.get(&key), Some(n));
            most = most.max(cache.len());
        }
        assert!(most <= kept, "{most} entries of {kept}");
        assert!(
            cache.len() > kept / 4,
            "shards start over one at a time: {} entries left",
            cache.len()
        );
    }

    /// Earth without caves and overhangs: a pure heightfield, for
    /// column-top invariants.
    fn heightfield(recipe: PlanetRecipe) -> Planet {
        let terrain = crate::layers::TerrainLayers::earth()
            .heightfield()
            .source(TerrainSource::default().seed);
        Planet::new(PlanetRecipe { terrain, ..recipe }).unwrap()
    }

    /// Diagnostic: surface material shares of a mountain flank as each
    /// level draws it (shading's coarse-cell rule), against level 0.
    #[test]
    fn ground_height_is_altitude_above_the_column_below() {
        let p = heightfield(PlanetRecipe::default());
        for dir in [
            DVec3::new(0.1, 1.0, 0.2),
            DVec3::new(0.9, 0.4, -0.3),
            DVec3::new(-0.2, -0.7, 0.8),
        ] {
            for h in [0.5, 12.0, 3000.0] {
                let eye = p.surface_point(dir, h);
                let measured = p.ground_height(eye);
                assert!(
                    (measured - h).abs() <= p.grid().voxel_size() * 1.01,
                    "{dir} {h}: {measured}"
                );
                // A conservative clearance never exceeds it.
                assert!(
                    p.eye_clearance(eye, crate::eye::Made::Wait).metres
                        <= measured + p.grid().voxel_size()
                );
            }
        }
    }

    #[test]
    fn terrain_bounds_hold_for_sampled_cells() {
        let flat = crate::layers::TerrainLayers::flat_at(3.3).source(7);
        for (terrain, voxel) in [
            (TerrainSource::default(), 0.1),
            (TerrainSource::default(), 0.3),
            (TerrainSource::default(), 1.0),
            (flat, 0.1),
        ] {
            let p = Planet::new(PlanetRecipe {
                voxel_size_m: voxel,
                terrain: terrain.clone(),
                ..Default::default()
            })
            .unwrap();
            let worst = terrain::check_field(&p, 6_000)
                .unwrap_or_else(|e| panic!("{} at {voxel} m: {e}", terrain.generator));
            eprintln!(
                "{} {voxel}: margins {:?}\nworst {worst:?}",
                terrain.generator,
                &p.field().bound_margins()[..p.grid().levels() as usize]
            );
        }
    }

    fn plane(shape: Shape) -> Planet {
        heightfield(PlanetRecipe {
            shape,
            plane_size_m: 3_000.0,
            ..Default::default()
        })
    }

    #[test]
    fn plane_raycast_down_hits_the_column_top_and_matches_edits() {
        for shape in [Shape::Plane, Shape::InfinitePlane] {
            let mut p = plane(shape);
            let g = *p.grid();
            let face = crate::grid::PLANE_FACE;
            for &(dx, dz) in &[(0.0, 0.0), (731.3, -412.9), (-1_100.0, 1_200.5)] {
                let ground = p.surface_point(DVec3::new(dx, 0.0, dz), 0.0);
                let (cell, _) = g.locate(ground + DVec3::Y * 0.01);
                let top = p.column_top(face, cell.i, cell.j, 0);
                assert_eq!(cell.k, top, "surface point sits on the first air layer");
                let eye = ground + DVec3::Y * 20.0;
                let hit = p.raycast(eye, -DVec3::Y, 1000.0).expect("hit");
                assert_eq!(hit.cell, Cell::new(face, cell.i, cell.j, top - 1));
                assert!((hit.distance - 20.0).abs() < g.voxel_size() * 1.01);
                assert_eq!(hit.normal, DVec3::Y);
            }
            // Oblique rays agree with a cell walk through a carved hole.
            let centre = p.surface_point(DVec3::new(50.0, 0.0, 60.0), -0.45);
            p.apply(Brush {
                center: centre.to_array(),
                radius: 0.45,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
            let eye = centre + DVec3::new(0.3, 30.0, 0.0);
            let hit = p.raycast(eye, centre - eye, 100.0).expect("hit");
            assert!(p.solid(hit.cell));
            assert!(!p.solid(hit.previous));
            // Nothing past the edge of a finite plane.
            if shape == Shape::Plane {
                assert!(p
                    .raycast(DVec3::new(5_000.0, 10.0, 0.0), -DVec3::Y, 1000.0)
                    .is_none());
            }
        }
    }

    /// A point placed above the ground reads that height, wherever the
    /// ground is (overhang lips and cave mouths included).
    #[test]
    fn ground_height_is_height_above_the_generated_ground() {
        let p = planet();
        for dir in [
            DVec3::Y,
            DVec3::new(0.3, 1.0, -0.2),
            DVec3::new(-0.7, 0.2, 0.68),
            DVec3::new(0.1, -0.4, 0.9),
        ] {
            let eye = p.surface_point(dir.normalize(), 2.0);
            let h = p.ground_height(eye);
            assert!((h - 2.0).abs() < 0.2, "{dir}: {h}");
        }
    }

    /// Level selection measures the eye's height over the terrain as
    /// edited: inside a dig, over its floor; additions count only where
    /// they are.
    #[test]
    fn eye_clearance_counts_additions() {
        let mut p = heightfield(PlanetRecipe::default());
        let g = *p.grid();
        let up = DVec3::new(-0.3, 1.0, 0.4).normalize();
        let eye = p.surface_point(up, 40.0);
        assert!(p.eye_clearance(eye, crate::eye::Made::Wait).metres > 30.0);
        let side = up.any_orthonormal_vector();
        let wall = eye + side * 8.0;
        p.apply(Brush {
            center: wall.to_array(),
            radius: 6.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Add,
            material: 3,
            height: 0.0,
        })
        .unwrap();
        let near = p.eye_clearance(eye, crate::eye::Made::Wait).metres;
        assert!(near <= 2.0 + 1e-9, "a ball 2 m away: {near} m");
        // Sealed into the store, small additions still count.
        let mut q = heightfield(PlanetRecipe::default());
        for n in 0..(crate::planet::RECENT_BRUSHES + crate::planet::SEAL_BATCH) as i32 {
            let at = wall + up * (f64::from(n) * 0.3 - 6.0);
            q.apply(Brush {
                center: at.to_array(),
                radius: 0.3,
                shape: BrushShape::Cube,
                op: BrushOp::Add,
                material: 3,
                height: 0.0,
            })
            .unwrap();
        }
        assert!(q.edits().sealed_len() > 0);
        let near = q.eye_clearance(eye, crate::eye::Made::Wait).metres;
        assert!(near <= 8.0, "a sealed column 8 m away: {near} m");
        let _ = g;
    }

    /// Beside a slope the ground comes nearer than the ground below: the
    /// clearance is no more than the distance to a solid cell up the slope.
    #[test]
    fn eye_clearance_sees_the_ground_beside_it() {
        let p = Planet::new(PlanetRecipe {
            radius_m: 1_737_000.0,
            terrain: crate::layers::TerrainLayers::moon().source(7),
            ..Default::default()
        })
        .unwrap();
        let g = *p.grid();
        let (mut steep, mut worst) = (0, 0.0f64);
        for n in 0..4000 {
            let (z, a) = (
                1.0 - (f64::from(n) + 0.5) / 2000.0,
                f64::from(n) * 2.399_963,
            );
            let s = (1.0 - z * z).sqrt();
            let up = DVec3::new(s * a.cos(), z, s * a.sin());
            let side = up.any_orthonormal_vector();
            let foot = p.surface_point(up, 0.0);
            let beside = p.surface_point(foot + side * 20.0, 0.0);
            if g.height(beside) - g.height(foot) < 20.0 {
                continue;
            }
            steep += 1;
            let eye = foot + up * (g.height(beside) - g.height(foot));
            worst = worst
                .max(p.eye_clearance(eye, crate::eye::Made::Wait).metres / eye.distance(beside));
        }
        assert!(steep >= 5, "{steep} steep places");
        assert!(
            worst <= 1.2,
            "clearance {worst} times the distance to the slope"
        );
    }

    /// In a dug pit the camera's altitude is its height above the pit's
    /// floor, not a depth below the generated ground it no longer stands on.
    #[test]
    fn ground_height_in_a_pit_is_height_above_its_floor() {
        let mut p = planet();
        let g = *p.grid();
        let up = DVec3::new(0.2, 1.0, -0.1).normalize();
        let ground = p.surface_point(up, 0.0);
        // A 30 m deep shaft 12 m wide, its floor flat.
        let floor = g.radial(ground) - 30.0;
        p.apply(Brush {
            center: g.at_radial(up, floor + 20.0).to_array(),
            radius: 6.0,
            shape: BrushShape::Cube,
            op: BrushOp::Remove,
            material: 0,
            height: 20.0,
        })
        .unwrap();
        for above in [0.5, 4.0, 25.0] {
            let eye = g.at_radial(up, floor + above);
            let h = p.ground_height(eye);
            assert!(
                (h - above).abs() <= g.voxel_size() * 1.01,
                "{above} m over the floor: {h}"
            );
        }
        // Over open ground nearby and buried in rock it is as before.
        let side = up.any_orthonormal_vector();
        let open = p.surface_point((up + side * 0.001).normalize(), 3.0);
        assert!((p.ground_height(open) - 3.0).abs() < 0.2);
        let buried = p.surface_point((up + side * 0.001).normalize(), -5.0);
        assert!(p.ground_height(buried) < -4.0);
    }

    /// From above a dig, the ground is the pit's floor, not the old
    /// generated surface (`#2356`): recent, and once sealed.
    #[test]
    fn ground_height_from_above_a_dig_is_height_above_its_floor() {
        let mut p = heightfield(PlanetRecipe::default());
        let g = *p.grid();
        let up = DVec3::new(0.2, 1.0, -0.1).normalize();
        let ground = p.surface_point(up, 0.0);
        // A flat-bottomed pit 4 m deep, 12 m across, under the eye.
        let floor = g.radial(ground) - 4.0;
        p.apply(Brush {
            center: g.at_radial(up, floor + 2.0).to_array(),
            radius: 6.0,
            shape: BrushShape::Cube,
            op: BrushOp::Remove,
            material: 0,
            height: 2.0,
        })
        .unwrap();
        let eye = g.at_radial(up, g.radial(ground) + 10.0);
        let want = {
            let floor = p.surface_point_of(eye, 0.0, Matter::Ground);
            g.radial(eye) - g.radial(floor)
        };
        assert!(want > 13.0, "{want} m above the pit's floor");
        let h = p.ground_height_of(eye, Matter::Ground);
        assert!(
            (h - want).abs() <= g.voxel_size() * 1.01,
            "recent dig: {h} against {want}"
        );
        p.seal_all().unwrap();
        assert!(p.edits().sealed_len() > 0);
        let h = p.ground_height_of(eye, Matter::Ground);
        assert!(
            (h - want).abs() <= g.voxel_size() * 1.01,
            "sealed dig: {h} against {want}"
        );
    }

    /// The smooth CPU normal reads the cells as edited: flat ground's
    /// vertical beside a fresh pit leans into the pit (`#2356`).
    #[test]
    fn smooth_normal_sees_a_dug_pit() {
        let mut p = Planet::new(PlanetRecipe {
            shape: Shape::Plane,
            plane_size_m: 128.0,
            terrain: crate::layers::TerrainLayers::flat_at(3.3).source(7),
            ..Default::default()
        })
        .unwrap();
        let ground = p.surface_point(DVec3::ZERO, 0.0);
        let point = DVec3::new(-0.05, ground.y, 0.0);
        let before = p.smooth_normal(point);
        assert!((before - DVec3::Y).length() < 0.05, "flat ground: {before}");
        let floor = ground.y - 4.0;
        p.apply(Brush {
            center: DVec3::new(4.0, floor + 2.0, 0.0).to_array(),
            radius: 4.0,
            shape: BrushShape::Cube,
            op: BrushOp::Remove,
            material: 0,
            height: 2.0,
        })
        .unwrap();
        let after = p.smooth_normal(point);
        assert!((after.length() - 1.0).abs() < 1e-9, "{after}");
        assert!(after.y > 0.5, "{after}");
        assert!(after.x > 0.05, "the normal leans into the pit: {after}");
        assert!((after - before).length() > 0.1, "{before} -> {after}");
    }

    /// The smooth normal on the planet's curved cells reads a dig beside
    /// the point and maps it to world axes through the cell frame.
    #[test]
    fn smooth_normal_on_a_planet_sees_a_dig() {
        let mut p = heightfield(PlanetRecipe::default());
        let g = *p.grid();
        let up = DVec3::new(0.2, 1.0, -0.1).normalize();
        let ground = p.surface_point(up, 0.0);
        let side = up.any_orthonormal_vector();
        let point = ground + side * 0.05;
        let before = p.smooth_normal_of(point, Matter::Ground);
        assert!((before.length() - 1.0).abs() < 1e-9, "normal: {before}");
        let floor = g.radial(ground) - 4.0;
        p.apply(Brush {
            center: (g.at_radial(up, floor + 2.0) + side * 4.0).to_array(),
            radius: 4.0,
            shape: BrushShape::Cube,
            op: BrushOp::Remove,
            material: 0,
            height: 2.0,
        })
        .unwrap();
        let after = p.smooth_normal_of(point, Matter::Ground);
        assert!((after.length() - 1.0).abs() < 1e-9, "normal: {after}");
        assert!(
            after.dot(side) > before.dot(side) + 0.1,
            "leaning into the dig: {before} -> {after}"
        );
    }

    #[test]
    fn raycast_down_hits_the_column_top() {
        let p = heightfield(PlanetRecipe::default());
        let g = *p.grid();
        for &(face, fi, fj) in &[(4u8, 0.31, 0.62), (0, 0.9, 0.1), (3, 0.5, 0.5)] {
            let i = (f64::from(g.cells()) * fi) as i32;
            let j = (f64::from(g.cells()) * fj) as i32;
            let top = p.column_top(face, i, j, 0);
            let dir = g.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
            let eye = dir * g.layer_radius(f64::from(top) + 20.0);
            let hit = p.raycast(eye, -dir, 1000.0).expect("hit");
            assert_eq!(hit.cell, Cell::new(face, i, j, top - 1));
            assert!((hit.distance - 20.0 * g.voxel_size()).abs() < 1e-6);
        }
    }

    #[test]
    fn brushes_carve_and_fill_exactly() {
        let mut p = planet();
        let g = *p.grid();
        let (face, i, j) = (4u8, g.cells() / 3, g.cells() / 5);
        let top = p.column_top(face, i, j, 0);
        let centre = g.cell_center(Cell::new(face, i, j, top - 1));
        p.apply(Brush {
            center: centre.to_array(),
            radius: 1.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
        assert!(!p.solid(Cell::new(face, i, j, top - 1)));
        assert!(!p.solid(Cell::new(face, i, j, top - 9)));
        assert!(p.solid(Cell::new(face, i, j, top - 12)));
        p.apply(Brush {
            center: centre.to_array(),
            radius: 0.25,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
        assert!(p.solid(Cell::new(face, i, j, top - 1)));
        assert_eq!(p.material(Cell::new(face, i, j, top - 1)), material::BRICK);
        assert!(p.undo().is_some());
        assert!(!p.solid(Cell::new(face, i, j, top - 1)));
    }

    #[test]
    fn oblique_raycast_matches_cell_walk_through_carved_hole() {
        let mut p = planet();
        let g = *p.grid();
        let (face, i, j) = (2u8, g.cells() / 2 + 17, g.cells() / 2 - 40);
        let top = p.column_top(face, i, j, 0);
        let centre = g.cell_center(Cell::new(face, i, j, top - 5));
        p.apply(Brush {
            center: centre.to_array(),
            radius: 0.45,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
        let up = centre.normalize();
        let eye = centre + up * 30.0 + up.any_orthonormal_vector() * 0.3;
        let hit = p.raycast(eye, centre - eye, 100.0).expect("hit");
        assert!(p.solid(hit.cell));
        assert!(!p.solid(hit.previous));
        let n = g.voxel_size();
        assert!(
            g.cell_center(hit.cell)
                .distance(eye + (centre - eye).normalize() * hit.distance)
                < n * 1.8
        );
    }

    /// Level-0 cells read the same through the edit layers (large, baked,
    /// recent, with brushes sealed many times) as every brush replayed in
    /// order over the terrain.
    #[test]
    fn edit_layers_match_brushes_replayed_in_order() {
        let mut p = heightfield(PlanetRecipe::default());
        let g = *p.grid();
        let (face, i0, j0) = (2u8, g.cells() / 2 + 8, g.cells() / 2 - 24);
        let top = p.column_top(face, i0 + 20, j0 + 20, 0);
        let mut seed = 0x9e37_79b9u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let ops = [BrushOp::Remove, BrushOp::Add, BrushOp::Paint];
        let mut applied = Vec::new();
        for n in 0..805 {
            let cell = Cell::new(
                face,
                i0 + (next() * 40.0) as i32,
                j0 + (next() * 40.0) as i32,
                top - 16 + (next() * 24.0) as i32,
            );
            // Every 50th brush is too large to bake.
            let radius = if n % 50 == 7 {
                4.0
            } else {
                0.05 + next() * 0.6
            };
            let shape = if next() < 0.5 {
                BrushShape::Sphere
            } else {
                BrushShape::Cube
            };
            // A third of the cubes are flat-topped boxes.
            let height = if shape == BrushShape::Cube && next() < 0.33 {
                0.05 + next() * 0.4
            } else {
                0.0
            };
            let brush = Brush {
                center: g.cell_center(cell).to_array(),
                radius,
                shape,
                op: ops[(next() * 3.0) as usize],
                material: 1 + (next() * 20.0) as u32,
                height,
            };
            p.apply(brush).unwrap();
            applied.push(brush);
        }
        let edits = p.edits();
        assert!(
            !edits.baked.is_empty()
                && !edits.large.is_empty()
                && edits.recent.len() <= RECENT_BRUSHES
        );
        check_replay(&p, &applied, face, i0, j0, top);
        // Undo past several seals: they come undone, exactly.
        assert!(
            p.edits().undoable() >= 400,
            "{} undoable",
            p.edits().undoable()
        );
        for n in 0..400 {
            p.undo().unwrap_or_else(|| {
                panic!(
                    "undo {n} of 400: {} undoable, {} recent, {} sealed",
                    p.edits().undoable(),
                    p.edits().recent.len(),
                    p.edits().sealed_len()
                )
            });
        }
        applied.truncate(applied.len() - 400);
        assert_eq!(p.edits().hash(), crate::edits::history_hash(&applied));
        check_replay(&p, &applied, face, i0, j0, top);
    }

    /// Every level-0 cell of a 40x40x40 block reads what `applied` replayed
    /// in order over the terrain gives.
    fn check_replay(p: &Planet, applied: &[Brush], face: u8, i0: i32, j0: i32, top: i32) {
        let g = *p.grid();
        let faces: Vec<FaceBrush> = applied
            .iter()
            .flat_map(|b| b.resolve(&g).unwrap())
            .filter(|fb| fb.face() == face)
            .collect();
        let mut edited = 0;
        let mut column = None;
        for i in i0..i0 + 40 {
            for j in j0..j0 + 40 {
                for k in top - 24..top + 16 {
                    let kind = p.generated_kind(face, i, j, k, 0);
                    let center = [i, j, k].map(|v| p.grid.sample_half(v, 0));
                    let expected = apply(
                        faces.iter().copied(),
                        center,
                        || g.volume_point(face, i, j, k, 0),
                        kind,
                        0,
                    );
                    assert_eq!(
                        p.sample_kind(0, face, i, j, k),
                        expected,
                        "cell ({i}, {j}, {k})"
                    );
                    assert_eq!(p.solid(Cell::new(face, i, j, k)), expected.0 == 1);
                    // The walks' kind, decided by the last edit at the cell.
                    assert_eq!(
                        p.kind_in(&mut column, Cell::new(face, i, j, k), Matter::All),
                        expected.0,
                        "walked cell ({i}, {j}, {k})"
                    );
                    edited += usize::from(expected != (kind, 0));
                }
            }
        }
        assert!(edited > 1000, "{edited} cells edited");
    }

    /// The walks' kinds are the canonical ones at every level.
    #[test]
    fn sealed_large_brushes_read_the_same_at_their_bake_level() {
        // A dig 8 m across, sealed (it bakes at level 2), on unedited ground:
        // at its bake level every cell reads as the brush applied
        // analytically to the terrain, and below it the brush stays
        // analytic.
        let mut p = heightfield(PlanetRecipe::default());
        let unedited = p.clone();
        let g = *p.grid();
        let (face, i0, j0) = (2u8, g.cells() / 2 + 16, g.cells() / 2 - 32);
        let top = p.column_top(face, i0, j0, 0);
        let centre = g.cell_center(Cell::new(face, i0, j0, top));
        let dig = Brush {
            center: centre.to_array(),
            radius: 8.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        p.apply(dig).unwrap();
        // Far away small brushes push it out of the recent window.
        let far = g.cell_center(Cell::new(face, i0 + 4000, j0, top));
        for _ in 0..RECENT_BRUSHES + SEAL_BATCH {
            p.apply(Brush {
                center: far.to_array(),
                radius: 0.1,
                shape: BrushShape::Cube,
                op: BrushOp::Paint,
                material: 3,
                height: 0.0,
            })
            .unwrap();
        }
        assert_eq!(p.edits().large.len(), 1, "the dig is sealed and large");
        let faces = dig.resolve(&g).unwrap();
        let level = bake_level(&faces[0]);
        assert_eq!(level, 2);
        assert!(p.edits().baked.brick_counts()[level as usize] > 0);
        let (ci, cj, ck) = (i0 >> level, j0 >> level, top >> level);
        let reach = 30;
        let mut inside = 0;
        for i in ci - reach..=ci + reach {
            for j in cj - reach..=cj + reach {
                for k in ck - reach..=ck + reach {
                    let center = [i, j, k].map(|v| p.grid.sample_half(v, level));
                    let point = || g.volume_point(face, i, j, k, level);
                    let natural = unedited.sample_kind(level, face, i, j, k);
                    let want = apply(faces.iter().copied(), center, point, natural.0, natural.1);
                    assert_eq!(
                        p.sample_kind(level, face, i, j, k),
                        want,
                        "level {level} cell ({i}, {j}, {k})"
                    );
                    inside += usize::from(natural.0 == 1 && want.0 == 0);
                }
            }
        }
        assert!(inside > 1000, "{inside} cells dug");
        assert_eq!(
            p.large_brushes(face, i0 >> (level - 1), j0 >> (level - 1), None, level - 1)
                .len(),
            1
        );
        assert!(p.large_brushes(face, ci, cj, None, level).is_empty());
    }

    #[test]
    fn sealed_small_edits_show_at_coarse_levels() {
        let mut p = heightfield(PlanetRecipe::default());
        let unedited = p.clone();
        let g = *p.grid();
        let (face, i0, j0) = (2u8, g.cells() / 2 + 16, g.cells() / 2 - 32);
        let top = (i0..i0 + 16)
            .flat_map(|i| (j0..j0 + 16).map(move |j| (i, j)))
            .map(|(i, j)| p.column_top(face, i, j, 0))
            .min()
            .unwrap();
        // Level-2 layers fully inside [k_lo, top - 1).
        let k_lo = top - 16;
        for i in i0..i0 + 16 {
            for j in j0..j0 + 16 {
                for k in k_lo..top {
                    let centre = g.cell_center(Cell::new(face, i, j, k));
                    p.apply(Brush {
                        center: centre.to_array(),
                        radius: g.voxel_size() * 0.3,
                        shape: BrushShape::Cube,
                        op: BrushOp::Remove,
                        material: 0,
                        height: 0.0,
                    })
                    .unwrap();
                }
            }
        }
        assert!(p.edits().baked.brick_counts()[2] > 0);
        // The last row of brushes (i0 + 12..) may still be recent.
        let (ci, cj) = (i0 >> 2, j0 >> 2);
        let mut checked = 0;
        for i in ci..ci + 3 {
            for j in cj..cj + 4 {
                for k in (k_lo + 3) >> 2..top >> 2 {
                    if (k << 2) < k_lo || (k << 2) + 3 >= top {
                        continue;
                    }
                    assert_eq!(
                        unedited.sample_kind(2, face, i, j, k).0,
                        1,
                        "level-2 cell ({i}, {j}, {k}) before"
                    );
                    assert_eq!(
                        p.sample_kind(2, face, i, j, k).0,
                        0,
                        "level-2 cell ({i}, {j}, {k})"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 12 * 2, "{checked} cells checked");
    }
}

#[cfg(test)]
mod scaling {
    use super::*;
    use crate::edits::{BrushOp, BrushShape};

    /// Cost of what sculpting does per stamp, as edits pile up in one area
    /// (editor strokes): copy the world, apply a stamp, cast the editor's
    /// aim ray, find the ground. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement to read, not a check"]
    fn sculpt_query_costs() {
        let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
        let ground = planet.surface_point(DVec3::new(0.3, 1.0, 0.2), 0.0);
        let up = ground.normalize();
        let side = up.any_orthonormal_vector();
        let ahead = up.cross(side);
        let eye = ground + up * 8.0;
        let time = |f: &mut dyn FnMut()| {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            t.elapsed().as_secs_f64() * 1000.0 / 20.0
        };
        let mut stamp = 0usize;
        for target in [0usize, 100, 400, 1000, 2000] {
            while stamp < target {
                let angle = stamp as f64 * 0.6 / 6.0;
                let p = ground + (side * angle.cos() + ahead * angle.sin()) * 6.0;
                planet
                    .apply(Brush {
                        center: (p - up * 0.3).to_array(),
                        radius: 1.0,
                        shape: BrushShape::Sphere,
                        op: BrushOp::Remove,
                        material: 0,
                        height: 0.0,
                    })
                    .unwrap();
                stamp += 1;
            }
            let aim = (ground + side * 6.0 - eye).normalize();
            let clone = time(&mut || {
                std::hint::black_box(planet.clone());
            });
            let mut copy = planet.clone();
            let apply = time(&mut || {
                copy.apply(Brush {
                    center: (ground - up * 0.3).to_array(),
                    radius: 1.0,
                    shape: BrushShape::Sphere,
                    op: BrushOp::Remove,
                    material: 0,
                    height: 0.0,
                })
                .unwrap();
            });
            let raycast = time(&mut || {
                std::hint::black_box(planet.raycast(eye, aim, 200.0));
            });
            let surface = time(&mut || {
                std::hint::black_box(planet.surface_point(ground + side * 6.0, 0.0));
            });
            let (cell, _) = planet.grid().locate(ground + side * 6.0 - up * 0.5);
            let solid = time(&mut || {
                std::hint::black_box(planet.solid(cell));
            });
            eprintln!("SCULPT_COST {stamp:5} edits: clone {clone:.3} ms, apply {apply:.3} ms, aim raycast {raycast:.3} ms, surface_point {surface:.3} ms, solid {solid:.4} ms");
        }
    }

    /// Cost of copying a world with many edits (what a shared world pays per
    /// appended edit). Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement to read, not a check"]
    fn clone_cost_with_many_edits() {
        let mut planet = Planet::new(PlanetRecipe {
            shape: Shape::Plane,
            plane_size_m: 4096.0,
            ..Default::default()
        })
        .unwrap();
        for n in [1_000usize, 10_000, 50_000] {
            let appending = std::time::Instant::now();
            let before = planet.edits().len();
            while planet.edits().len() < n {
                let k = planet.edits().len() as f64;
                let p = DVec3::new((k * 7.31) % 900.0 - 450.0, 2.0, (k * 3.17) % 900.0 - 450.0);
                planet
                    .apply(Brush {
                        center: p.to_array(),
                        radius: 0.05,
                        shape: BrushShape::Cube,
                        op: BrushOp::Add,
                        material: 13,
                        height: 0.0,
                    })
                    .unwrap();
            }
            let per_edit = appending.elapsed().as_secs_f64() * 1e6 / (n - before) as f64;
            let t = std::time::Instant::now();
            let copies = 20;
            for _ in 0..copies {
                std::hint::black_box(planet.clone());
            }
            eprintln!(
                "{n} edits: clone {:.3} ms, append {per_edit:.1} us/edit",
                t.elapsed().as_secs_f64() * 1000.0 / copies as f64
            );
        }
    }

    #[test]
    fn tall_box_add_updates_outer_radius_before_sealing() {
        let mut planet = Planet::new(PlanetRecipe {
            shape: Shape::Plane,
            plane_size_m: 128.0,
            ..Default::default()
        })
        .unwrap();
        let before = planet.outer_radius();
        let ground = planet.surface_point(DVec3::new(0.0, 0.0, 0.0), 0.0);
        let height = before + 500.0;
        planet
            .apply(Brush {
                center: ground.to_array(),
                radius: 1.0,
                shape: BrushShape::Cube,
                op: BrushOp::Add,
                material: 1,
                height,
            })
            .unwrap();
        assert!(
            planet.outer_radius() >= ground.y + height && planet.outer_radius() > before + 400.0,
            "outer_radius {} did not grow past {before} for tall box above {}",
            planet.outer_radius(),
            ground.y
        );
        let hit = planet.raycast(
            DVec3::new(0.0, ground.y + height + 5.0, 0.0),
            DVec3::new(0.0, -1.0, 0.0),
            20.0,
        );
        assert!(hit.is_some(), "raycast missed tall box top before sealing");
    }
}
