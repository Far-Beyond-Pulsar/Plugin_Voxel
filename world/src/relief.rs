//! Relief: the ground as water wears it (`docs/relief.md`).
//!
//! A `Rivers` layer turns the layers before it into rock that rises and is
//! worn down by the rain running off it. The planet maps
//! ([`crate::planet_maps`]) solve this once for the whole planet at tens of
//! kilometres a texel: which way the land drains and how high it stands.
//! This module refines them, tile by tile, down to about fifty metres a
//! texel: each level doubles the one above and lets its water run for a
//! fixed number of steps, in which
//!
//! - every texel drains to its steepest lower neighbour and gathers the
//!   area of those draining to it,
//! - rock rises and streams cut it back in proportion to the square root of
//!   the water they carry (the stream power law, solved implicitly),
//! - slopes no steeper than the rock holds stay, steeper ones fall, and
//! - rivers plane the ground beside them into valley floors.
//!
//! A step reads only a texel's neighbours, so what a texel becomes depends
//! on a bounded window of the level above and nothing else: a tile made
//! alone holds the values it would have in a map of the whole planet, and
//! tiles meet exactly whatever order they are made in. Making one uses only
//! IEEE basic operations and square roots, so every machine makes the same;
//! it is packed to integers once, and the CPU and GPU sample those words
//! with the same integer arithmetic ([`Relief::sample`],
//! `shaders/relief.wgsl`).
//!
//! Tiles lie on the six faces of a gnomonic cube (one square on a plane), a
//! quadtree of [`TILE`] texels a side. Each face's tiles go on past its
//! edges, and within [`BLEND`] texels of an edge both faces' are mixed by
//! weights that depend on the direction alone, so the ground is continuous
//! across them.
use crate::exact;
use crate::grid::FACE_BASIS;
use crate::landform::{recip_q30, SingleRate};
use crate::noise::{hash3, mul_shr, mul_shr_signed, noise_fine, unit_q30, FINE_ONE, Q30};
use crate::planet_maps::{PlanetMaps, RiverSpec, MAP_HEADER};
use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock};

/// Texels a side of a tile.
pub const TILE: i32 = 128;
/// Texels kept around a tile (a spline's reach from any point of it).
pub const RING: i32 = 2;
/// Texels a side of a tile with its ring.
pub const SIDE: i32 = TILE + 2 * RING;
/// Texels from a face's edge within which both faces' tiles are mixed.
pub const BLEND: i32 = 8;
/// Steps the water runs at each level.
const STEPS: usize = 20;
/// Texels a tile's window reaches past its ring: two a step (a texel's
/// area comes from neighbours whose receivers are their neighbours'), and
/// the valley floors' and river beds' one each.
const APRON: i32 = 2 * STEPS as i32 + 3 + BENDS as i32;
/// Texels between the points the slowly varying fields are made at.
const BLOCK: i32 = 8;
/// Times a stream's course is evened: each reads the texels before and after.
const BENDS: usize = 4;
/// The same for the layers' heights near the coasts.
const SHORE: i32 = 4;
/// The layers' height (m) up to which their finer wavelengths shape the
/// coast.
const SHORE_M: f32 = 300.0;
/// The layers' shortest wavelength that lifts rock (m): what is smaller is
/// the water's to shape.
const RANGES_M: f64 = 4000.0;
/// Share of the way to equilibrium a step goes on flat ground.
pub(crate) const RATE: f32 = 0.1;
/// Bounds of the tiles, checked on samples
/// (`tests::levels_stay_within_their_bounds`): how far the levels below a
/// texel move its ground, over the texel; the steepest a spline of a tile
/// slopes.
const REFINE: f64 = 1.0;
const STEEPEST: f64 = 1.8;
/// Finest texels lie between this and twice it (m).
const FINEST_M: f64 = 32.0;
/// How much more one way down may draw water than another as steep, over 15.
const UNEVEN: f32 = 0.04;

/// The eight neighbours, opposite ones at `k` and `7 - k`.
pub(crate) const AROUND: [(i32, i32); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// A tile's address: level (its texels are the face's side over
/// `TILE << level`), face and position; `x` and `y` run from -1 to
/// `1 << level`, the first and last past the face's edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub level: u8,
    pub face: u8,
    pub x: i32,
    pub y: i32,
}

/// What a tile's making leaves for the level below: [`SIDE`]² texels.
struct Worn {
    /// Height (m), drainage area (m², wet), valley floor (0..1).
    h: Vec<f32>,
    a: Vec<f32>,
    floor: Vec<f32>,
    /// River beds a texel wide or more (0 or 1).
    bed: Vec<f32>,
    /// Receiver ([`AROUND`]; 8: none).
    to: Vec<u8>,
    /// The finest level's stream nodes: how far (texels) each lies from its
    /// texel's centre, and the way its stream runs there (texels a segment).
    node: Vec<[f32; 4]>,
}

/// Values made once, the `limit` used last. Two threads wanting the same
/// one make it once.
struct Cache<V> {
    entries: RwLock<FxHashMap<TileKey, Entry<V>>>,
    clock: AtomicU64,
    limit: usize,
}

struct Entry<V> {
    value: Arc<OnceLock<Arc<V>>>,
    used: AtomicU64,
}

impl<V> Cache<V> {
    fn new(limit: usize) -> Self {
        Self {
            entries: RwLock::new(FxHashMap::default()),
            clock: AtomicU64::new(0),
            limit,
        }
    }
    /// The value, if it is kept and made.
    fn made(&self, key: TileKey) -> Option<Arc<V>> {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let e = entries.get(&key)?;
        // (Written only as tiles come: readers share the line.)
        let now = self.clock.load(Relaxed);
        if e.used.load(Relaxed) != now {
            e.used.store(now, Relaxed);
        }
        e.value.get().cloned()
    }
    fn get(&self, key: TileKey, make: impl FnOnce() -> V) -> Arc<V> {
        if let Some(value) = self.made(key) {
            return value;
        }
        // Frames read what is made while threads that stand back for them make
        // more: such a thread holds the entries for writing no longer than it
        // must, lest it lose its turn there. What to let go is found while
        // others read, and freed after.
        let old = self.least_used();
        let mut gone = Vec::with_capacity(old.len());
        let cell = {
            let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
            let now = self.clock.fetch_add(1, Relaxed) + 1;
            if entries.len() >= self.limit && !entries.contains_key(&key) {
                gone.extend(old.iter().filter_map(|k| entries.remove(k)));
            }
            let e = entries.entry(key).or_insert_with(|| Entry {
                value: Arc::default(),
                used: AtomicU64::new(now),
            });
            e.value.clone()
        };
        drop(gone);
        cell.get_or_init(|| Arc::new(make())).clone()
    }
    /// The least recently used eighth, once the cache is full.
    fn least_used(&self) -> Vec<TileKey> {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        if entries.len() < self.limit {
            return Vec::new();
        }
        let mut used: Vec<(u64, TileKey)> = entries
            .iter()
            .map(|(k, e)| (e.used.load(Relaxed), *k))
            .collect();
        drop(entries);
        used.sort_unstable();
        used.truncate(self.limit / 8 + 1);
        used.into_iter().map(|(_, k)| k).collect()
    }
}

/// The faces' tile lattice.
#[derive(Clone, Copy, Debug)]
struct Lattice {
    /// Plane half width (m; 0 on spheres) and sphere radius (m).
    half: f64,
    radius: f64,
    /// Domain units a metre.
    du: f64,
}

impl Lattice {
    fn faces(&self) -> u8 {
        if self.half > 0.0 {
            1
        } else {
            6
        }
    }
    fn basis(&self, face: u8) -> [DVec3; 3] {
        let f = if self.half > 0.0 {
            crate::grid::PLANE_FACE
        } else {
            face
        };
        FACE_BASIS[usize::from(f)].map(|v| IVec3::from_array(v).as_dvec3())
    }
    /// A face's half width at its tangent plane (m).
    fn reach(&self) -> f64 {
        if self.half > 0.0 {
            self.half
        } else {
            self.radius
        }
    }
    /// A texel's side at a face's centre (m).
    fn texel(&self, level: u8) -> f64 {
        2.0 * self.reach() / f64::from(TILE << level)
    }
    /// Face coordinates (-1..1 on the face) of continuous texel coordinates.
    fn uv(level: u8, x: f64, y: f64) -> (f64, f64) {
        let n = f64::from(TILE << level);
        (2.0 * x / n - 1.0, 2.0 * y / n - 1.0)
    }
    /// The point (m) at face coordinates, on the sphere or plane.
    fn point(&self, face: u8, u: f64, v: f64) -> DVec3 {
        let [n, a, b] = self.basis(face);
        if self.half > 0.0 {
            (a * u + b * v) * self.half
        } else {
            (n + a * u + b * v).normalize() * self.radius
        }
    }
    /// Face coordinates of a point on `face` (its tangent plane).
    fn on(&self, face: u8, p: DVec3) -> (f64, f64) {
        let [n, a, b] = self.basis(face);
        let pn = if self.half > 0.0 { self.half } else { p.dot(n) };
        (p.dot(a) / pn, p.dot(b) / pn)
    }
    fn domain(&self, p: DVec3) -> IVec3 {
        (p * self.du).round().as_ivec3()
    }
    /// Texels (of `level`) a point lies inside a face's edge (negative
    /// past it).
    fn inside(level: u8, u: f64, v: f64) -> f64 {
        (1.0 - u.abs().max(v.abs())) * f64::from(TILE << level) * 0.5
    }
}

/// A face's weight at a point `inside` texels inside its edge.
fn weight(inside: f64) -> f64 {
    (0.5 + inside / f64::from(2 * BLEND)).clamp(0.0, 1.0)
}

/// Uniform cubic B-spline weights at `t` in 0..1.
pub(crate) fn spline(t: f32) -> [f32; 4] {
    let s = 1.0 - t;
    [
        s * s * s / 6.0,
        (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
        (3.0 * s * s * s - 6.0 * s * s + 4.0) / 6.0,
        t * t * t / 6.0,
    ]
}

/// The slowly varying fields a level's water runs over.
#[derive(Clone, Copy, Default)]
struct Rock {
    /// Rise (m a step at rate one), steepest slope held, wetness, the area
    /// (m²) a channel starts at.
    rise: f32,
    hold: f32,
    wet: f32,
    head: f32,
}

/// What varies slowly enough to be made at a few points and mixed.
trait Lerp: Copy {
    fn lerp(a: Self, b: Self, t: f32) -> Self;
}

/// The layers' height (m) as the level above knows it, and what this one
/// adds.
#[derive(Clone, Copy)]
struct Shore {
    ground: f32,
    adds: f32,
}

/// The layers' height (m).
#[derive(Clone, Copy)]
struct Height(f32);

impl Lerp for Height {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self(a.0 + (b.0 - a.0) * t)
    }
}

impl Lerp for Shore {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            ground: a.ground + (b.ground - a.ground) * t,
            adds: a.adds + (b.adds - a.adds) * t,
        }
    }
}

impl Lerp for Rock {
    fn lerp(a: Rock, b: Rock, t: f32) -> Rock {
        let l = |a: f32, b: f32| a + (b - a) * t;
        Rock {
            rise: l(a.rise, b.rise),
            hold: l(a.hold, b.hold),
            wet: l(a.wet, b.wet),
            head: l(a.head, b.head),
        }
    }
}

/// How fast (m a step at rate one) ground of the layers' height `ground`
/// (m) rises where the `highest` rises by `most`.
pub(crate) fn uplift(ground: f32, highest: f32, most: f32) -> f32 {
    let v = ((ground + 0.06 * highest) / (1.06 * highest)).clamp(0.0, 1.0);
    (0.04 + 0.96 * v * v * (3.0 - 2.0 * v)) * most
}

/// The most rise (m a step at rate one) of a world whose faces are `face_m`
/// wide. Relief grows by about the rise every halving of the texels, down to
/// where it turns less lively, and ranges end up as high as their layers: so
/// a small world, of fewer halvings, rises faster.
pub(crate) fn most_uplift(highest: f32, face_m: f64) -> f32 {
    let halvings = exact::log2(face_m / LIVELY_M).max(0.0) + 2.0;
    (UPLIFT / halvings) as f32 * highest
}

/// The share of its rise ground of `texel` metres keeps: finer than ranges it
/// rises less, or every face would stand at the slope its rock holds. Rise
/// over width stays near what the coarser levels gave it.
pub(crate) fn lively(texel: f64) -> f32 {
    let share = (texel / LIVELY_M).min(1.0) as f32;
    share.sqrt() * share.sqrt().sqrt()
}

/// How high worn ground rises, over the layers' highest: a layer's height is
/// a range's mean, with its valleys.
const TOP: f32 = 2.5;
/// How far under the maps' deepest sea floor the layers' finer wavelengths
/// reach (m).
const DEEPER_M: f64 = 1000.0;

/// The most rise over the height of the highest ground, of all halvings
/// together.
const UPLIFT: f64 = 1.47;

/// The share of the rain running off ground of moisture `wet` (0..1).
pub(crate) fn runoff(wet: f32) -> f32 {
    0.15 + 0.85 * wet
}

/// Texels (m) down to which the rock rises at its full rate.
const LIVELY_M: f64 = 600.0;

/// Half an Earth river's width (m) per square root of the wet km² it
/// drains: 80 m across at a thousand km².
const HALF_WIDTH: f32 = 1.25;

/// Half a valley floor's width (m): narrow where the rock rises fast.
fn floor_width(a: f32, rise: f32) -> f32 {
    70.0 * (a * 1e-6).sqrt() * (1.25 - rise / 320.0).clamp(0.25, 1.2)
}

/// Bits of a packed texel (`Relief::pack`): height above -2^18 units of
/// 1/16 m, the neighbour it drains to, how much water it carries, valley
/// floor share, wide river bed.
const HEIGHT_BITS: u32 = 19;
const HEIGHT_BIAS: i32 = 1 << (HEIGHT_BITS - 1);
const TO_SHIFT: u32 = 19;
const FLOW_SHIFT: u32 = 22;
const FLOOR_SHIFT: u32 = 28;
const BED_SHIFT: u32 = 31;
/// Words of a tile.
pub const TILE_WORDS: usize = (SIDE * SIDE) as usize;
/// The most a spline's texel differs from its first (units of 1/16 m, times
/// two a level above the finest): 256 m over at most two and a half texels.
const STEP_MAX: i32 = 4096;
/// Words of a tile's region: its texels', then their nodes' (`Relief::pack`).
pub const REGION_WORDS: usize = 2 * TILE_WORDS;
/// Furthest a stream's node lies from its texel's centre along an axis
/// (texels).
const NODE_REACH: f32 = 0.35;
/// Furthest a stream shapes the ground (1/4096 texels): any further, a
/// stream past the sixteen texels a point reads could.
const STREAM_REACH: i32 = 2000;

/// How far a stream's curve passes its nodes' box (1/4096 texels).
const STREAM_BULGE: i32 = 720;
/// The widest half a stream; wider ones are beds of texels.
const HALF_MAX: i32 = 1500;
/// A curve's points a quarter apart: the second node's share, the first
/// way's and the second way's (negative), of 64.
const CURVE: [[i32; 3]; 5] = [[0, 0, 0], [10, 9, 3], [32, 8, 8], [54, 3, 9], [64, 0, 0]];

/// What the relief gives a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ground {
    /// Height (mm).
    pub height: i32,
    /// Valley floor share (Q16: a coarser one steps the ground it calms).
    pub floor: i32,
    /// Whether the point lies in a river's channel.
    pub channel: bool,
    /// The slope uphill as a vector along the ground, by domain axes: mm
    /// per gradient span ([`crate::landform::GRAD_SHIFT`]) at the face's
    /// centre.
    pub slope: IVec3,
    /// The nearest stream's distance (domain units, `i32::MAX`: none in
    /// reach), its bed there (mm) and the point's [`Relief`] flow class.
    pub stream: i32,
    pub bed: i32,
    pub flow: i32,
}

/// Flags of [`Relief::drainage`]: under the sea, in a river's channel.
pub const DRAINS_OCEAN: i32 = 1;
pub const DRAINS_RIVER: i32 = 2;

/// A planet's relief, made tile by tile as it is asked for.
pub struct Relief {
    maps: Arc<PlanetMaps>,
    lattice: Lattice,
    seed: u32,
    /// Coarsest and finest levels.
    root: u8,
    finest: u8,
    /// The height of the ground that rises the most (m).
    highest: f32,
    /// How fast it does ([`most_uplift`]).
    most: f32,
    /// No ground rises above this (m).
    top: f32,
    rivers: RiverSpec,
    worn: Cache<Worn>,
    packed: Cache<Box<[u32]>>,
}

impl Relief {
    /// The relief of maps baked with rivers.
    pub fn new(maps: Arc<PlanetMaps>) -> Self {
        let rivers = &maps.rivers().expect("maps worn by rivers").0;
        let g = maps.cube();
        let lattice = if g.is_plane() {
            let half = g.texel_du() * f64::from(g.n) * 0.5 * crate::grid::DOMAIN_UNIT;
            Lattice {
                half,
                radius: 0.0,
                du: 1.0 / crate::grid::DOMAIN_UNIT,
            }
        } else {
            let du = g.du_per_m();
            Lattice {
                half: 0.0,
                radius: g.texel_du() * f64::from(g.n) * 0.5 / du,
                du,
            }
        };
        let mut finest = 0;
        while lattice.texel(finest) >= 2.0 * FINEST_M && finest < 15 {
            finest += 1;
        }
        // The maps' texels are the coarsest tiles'.
        let root = (g.n / TILE).ilog2() as u8;
        let finest = finest.max(root);
        Self {
            seed: maps.header[3][3] as u32,
            highest: maps.highest(),
            most: most_uplift(maps.highest(), maps.cube().face_m()),
            top: (TOP * maps.highest()).clamp(100.0, 16_000.0),
            rivers: rivers.clone(),
            maps,
            lattice,
            root,
            finest,
            // 300 KB and 140 KB each.
            worn: Cache::new(384),
            packed: Cache::new(512),
        }
    }

    pub fn levels(&self) -> std::ops::RangeInclusive<u8> {
        self.root..=self.finest
    }

    /// A texel's side at face centres (m).
    pub fn texel_m(&self, level: u8) -> f64 {
        self.lattice.texel(level)
    }

    /// The layers' height (m) at a point, of their wavelengths from
    /// `finest` metres up.
    fn layers(&self, finest: f64) -> impl Fn(DVec3) -> f32 + '_ {
        let k = &self.maps.rivers().expect("maps worn by rivers").1;
        // A level resolves wavelengths of four of its cells.
        let cell = (finest * self.lattice.du / 32.0).max(1.0);
        let field = SingleRate::new(k, exact::log2(cell).ceil() as u32);
        // The maps' climate, for the biomes' strengths.
        let maps = crate::planet_maps::MapView {
            header: &self.maps.header,
            tables: &self.maps.tables,
            relief: None,
        };
        move |p| field.height(k, Some(maps), self.lattice.domain(p)) as f32 / 1000.0
    }

    /// The rock at a point where the layers' height is `ground`.
    fn rock(&self, p: DVec3, ground: f32) -> Rock {
        let q = self.lattice.domain(p);
        let noise =
            |shift: u32, salt: u32| noise_fine(q, shift, self.seed ^ salt) as f32 / FINE_ONE as f32;
        // Uplift: the layers' height, in provinces of ~60 km and blocks of
        // ~10 km that rise more or less than their surroundings.
        let provinces = noise(22, 0x31a7_55d1) + 0.5 * noise(21, 0x64c1_90ef);
        let blocks = noise(20, 0x1f83_d9ab) + 0.5 * noise(19, 0x5be0_cd19);
        let rise = uplift(ground, self.highest, self.most)
            * (0.85 + 0.9 * provinces).clamp(0.15, 1.7)
            * (0.95 + 0.8 * blocks).clamp(0.3, 1.6);
        // Hard rock stands steeper; soft rock and dry ground are cut finely.
        let hard = (noise(21, 0x243f_6a88) + 0.6 * noise(19, 0x85a3_08d3)).clamp(-1.0, 1.0);
        let start = 1.0 + 0.45 * hard + 0.25 * noise(20, 0x1319_8a2e);
        Rock {
            rise,
            hold: 0.7 + 0.3 * hard,
            wet: runoff(self.maps.wet_at(q)),
            head: 4000.0 * (start * start * start).clamp(0.1, 6.0),
        }
    }

    /// The tile `key`, made if it is not kept.
    fn tile(&self, key: TileKey) -> Arc<Worn> {
        self.worn.get(key, || self.make(key))
    }

    /// Texel `(x, y)` of `face` at `level` (which may lie past the face's
    /// edges): height, area, floor and bed, mixed with the faces across a
    /// near edge, and where it drains to.
    fn texel(
        &self,
        level: u8,
        face: u8,
        x: i32,
        y: i32,
        last: &mut Option<(TileKey, Arc<Worn>)>,
    ) -> ([f32; 4], u8) {
        let own = |last: &mut Option<(TileKey, Arc<Worn>)>| {
            let key = TileKey {
                level,
                face,
                x: x.div_euclid(TILE),
                y: y.div_euclid(TILE),
            };
            if last.as_ref().is_none_or(|l| l.0 != key) {
                *last = Some((key, self.tile(key)));
            }
            let t = &last.as_ref().expect("a tile").1;
            let c = ((y.rem_euclid(TILE) + RING) * SIDE + x.rem_euclid(TILE) + RING) as usize;
            ([t.h[c], t.a[c], t.floor[c], t.bed[c]], t.to[c])
        };
        if self.lattice.half > 0.0 {
            return own(last);
        }
        let n = TILE << level;
        if x >= BLEND && y >= BLEND && x < n - BLEND && y < n - BLEND {
            return own(last);
        }
        let (u, v) = Lattice::uv(level, f64::from(x) + 0.5, f64::from(y) + 0.5);
        let p = self.lattice.point(face, u, v);
        let mut sum = [0.0f64; 4];
        let (mut total, mut to) = (0.0, 8);
        for f in 0..6u8 {
            let (fu, fv) = self.lattice.on(f, p);
            if p.dot(self.lattice.basis(f)[0]) <= 0.0 {
                continue;
            }
            let w = weight(Lattice::inside(level, fu, fv));
            if w <= 0.0 {
                continue;
            }
            let s = if f == face {
                let (s, k) = own(last);
                to = k;
                s
            } else {
                self.spline_at(level, f, fu, fv)
            };
            for (a, b) in sum.iter_mut().zip(s) {
                *a += f64::from(b) * w;
            }
            total += w;
        }
        (sum.map(|s| (s / total.max(1e-9)) as f32), to)
    }

    /// A face's own tiles at face coordinates `(u, v)`: height, floor and
    /// bed by the spline, area of the nearest texel.
    fn spline_at(&self, level: u8, face: u8, u: f64, v: f64) -> [f32; 4] {
        let n = f64::from(TILE << level);
        let (x, y) = ((u + 1.0) * 0.5 * n, (v + 1.0) * 0.5 * n);
        let key = TileKey {
            level,
            face,
            x: (x / f64::from(TILE)).floor() as i32,
            y: (y / f64::from(TILE)).floor() as i32,
        };
        let t = self.tile(key);
        let at = |v: f64, k: i32| {
            let f = v - f64::from(k * TILE) - 0.5;
            let i = f.floor();
            (i as i32 + RING, (f - i) as f32)
        };
        let ((i, fx), (j, fy)) = (at(x, key.x), at(y, key.y));
        let (wx, wy) = (spline(fx), spline(fy));
        let mut out = [0.0f32; 4];
        for (l, wy) in wy.iter().enumerate() {
            for (k, wx) in wx.iter().enumerate() {
                let c = ((j - 1 + l as i32) * SIDE + i - 1 + k as i32) as usize;
                out[0] += t.h[c] * wx * wy;
                out[2] += t.floor[c] * wx * wy;
                out[3] += t.bed[c] * wx * wy;
            }
        }
        let c = ((j + (fy >= 0.5) as i32) * SIDE + i + (fx >= 0.5) as i32) as usize;
        out[1] = t.a[c];
        out
    }

    /// The words of tile `key` ([`REGION_WORDS`]), made once.
    pub fn words(&self, key: TileKey) -> Arc<Box<[u32]>> {
        self.packed.get(key, || self.pack(key))
    }

    /// A tile as the CPU and GPU sample it.
    fn pack(&self, key: TileKey) -> Box<[u32]> {
        // (Nothing is made from the finest.)
        let t = if key.level == self.finest {
            Arc::new(self.make(key))
        } else {
            self.tile(key)
        };
        let source = (self.rivers.source_km2 * 1e6) as f32;
        let (highest, lowest) = self.range();
        let (highest, lowest) = (highest as f32, lowest as f32);
        let texels = (0..TILE_WORDS).map(|c| {
            let h = ((t.h[c].clamp(lowest, highest) * 16.0).round() as i32 + HEIGHT_BIAS)
                .clamp(0, (1 << HEIGHT_BITS) - 1) as u32;
            // Water carried: half powers of two of a source's, from 1.
            let mut flow = 0u32;
            let mut a = t.a[c] / source;
            while a >= 1.0 && flow < 63 {
                a *= std::f32::consts::FRAC_1_SQRT_2;
                flow += 1;
            }
            let bed = t.bed[c] > 0.5;
            // Streams run between dry land's texels (a wide river's
            // are its bed).
            let to = match t.to[c] {
                k @ 0..=7 if t.h[c] > 0.0 && !bed => u32::from(k),
                _ => {
                    flow = 0;
                    0
                }
            };
            h | to << TO_SHIFT
                | flow << FLOW_SHIFT
                | ((t.floor[c] * 7.0).round() as u32).min(7) << FLOOR_SHIFT
                | u32::from(bed) << BED_SHIFT
        });
        // Signed bytes: of 1/256 texels, and of 1/128 for the way.
        let node = |c: usize| {
            let byte = |v: f32| (v * 256.0).round().clamp(-127.0, 127.0) as i8 as u8;
            t.node.get(c).map_or(0, |n| {
                u32::from_le_bytes([byte(n[0]), byte(n[1]), byte(0.5 * n[2]), byte(0.5 * n[3])])
            })
        };
        texels.chain((0..TILE_WORDS).map(node)).collect()
    }

    /// The maps' header with what the lookups read of the relief
    /// ([`MAP_HEADER`]).
    pub fn header(&self) -> [[i32; 4]; MAP_HEADER] {
        let mut h = self.maps.header;
        let texel = self.lattice.texel(self.finest);
        // The finest tiles serve columns up to half their texels.
        let cells = texel / crate::grid::REFERENCE_VOXEL;
        h[0][2] = (exact::log2(cells * 0.5).floor() as i32).max(0);
        h[0][3] = (texel * self.lattice.du).round() as i32;
        let width = f64::from(HALF_WIDTH) * self.rivers.width * self.rivers.source_km2.sqrt();
        h[1] = [
            i32::from(self.root),
            i32::from(self.finest),
            (width / texel * 4096.0).round().clamp(1.0, 2048.0) as i32,
            (self.rivers.depth_m * 1000.0)
                .round()
                .clamp(200.0, 60_000.0) as i32,
        ];
        h
    }

    /// The most a height differs from the finer levels' over it (m), at
    /// reference level `level`, and the steepest the ground slopes (rise
    /// over run).
    pub fn bounds(&self, level: u32) -> (f64, f64) {
        let header = self.header();
        let tile = Reads { header: &header }.level(level);
        let texel = self.lattice.texel(tile as u8);
        let banks = 2.0 * self.rivers.depth_m;
        let above = if tile == u32::from(self.finest) {
            0.0
        } else {
            REFINE * texel
        };
        (above + banks, STEEPEST)
    }

    /// The highest and lowest ground of any tile (m): packed heights keep
    /// within them.
    pub fn range(&self) -> (f64, f64) {
        let (highest, lowest) = self.maps.range();
        (
            highest.max(f64::from(self.top)),
            (lowest - DEEPER_M).max(-16_000.0),
        )
    }

    /// The drainage at domain point `p` for a column of reference level
    /// `level`
    /// ([`crate::terrain::TerrainField::drainage`], `terrain_drainage` in
    /// WGSL).
    pub fn drainage(&self, header: &[[i32; 4]; MAP_HEADER], p: IVec3, level: u32) -> [i32; 4] {
        let g = self.sample(header, p, level);
        [
            g.flow,
            (i32::from(g.height < 0) * DRAINS_OCEAN) | (i32::from(g.channel) * DRAINS_RIVER),
            g.stream,
            g.bed,
        ]
    }

    /// The coarsest tiles are the maps' own texels.
    fn mapped(&self, key: TileKey) -> Worn {
        let texels: Vec<(f32, f32, u8)> = (0..SIDE * SIDE)
            .map(|c| {
                self.maps.worn_texel(
                    usize::from(key.face),
                    key.x * TILE - RING + c % SIDE,
                    key.y * TILE - RING + c / SIDE,
                )
            })
            .collect();
        Worn {
            h: texels.iter().map(|t| t.0).collect(),
            a: texels.iter().map(|t| t.1).collect(),
            floor: vec![0.0; TILE_WORDS],
            bed: vec![0.0; TILE_WORDS],
            node: Vec::new(),
            to: texels.iter().map(|t| t.2).collect(),
        }
    }

    fn make(&self, key: TileKey) -> Worn {
        if key.level == self.root {
            return self.mapped(key);
        }
        let n = (SIDE + 2 * APRON) as usize;
        let (x0, y0) = (key.x * TILE - RING - APRON, key.y * TILE - RING - APRON);
        let texel = self.lattice.texel(key.level);
        let place = &|x: f64, y: f64| {
            let (u, v) = Lattice::uv(key.level, x, y);
            self.lattice.point(key.face, u, v)
        };
        // The rock, and how long the steps to the neighbours are (a
        // gnomonic texel narrows toward its face's edges), block by block.
        let blocks = Blocks::new(x0, y0, n, BLOCK, {
            // Several samples a block where it is wider than what they
            // show, so ranges between two still lift it.
            let ground = self.layers((8.0 * texel).max(RANGES_M));
            let mapped = 8.0 * texel > self.lattice.texel(self.root);
            let several = f64::from(2 * BLOCK) * texel > RANGES_M;
            move |x, y| {
                let p = place(x, y);
                let ground = if mapped {
                    self.maps.ground_at(p)
                } else if several {
                    let third = f64::from(BLOCK) / 3.0;
                    (0..9)
                        .map(|k| {
                            let at = |k: i32| f64::from(k - 1) * third;
                            ground(place(x + at(k % 3), y + at(k / 3)))
                        })
                        .sum::<f32>()
                        / 9.0
                } else {
                    ground(p)
                };
                self.rock(p, ground)
            }
        });
        // What the layers' height adds at this level's scale, for the coasts
        // and the sea's floor.
        let finest = texel * f64::from(4 * SHORE);
        let above = Blocks::new(
            x0 - 2 * SHORE,
            y0 - 2 * SHORE,
            n + 4 * SHORE as usize,
            2 * SHORE,
            {
                let (above, first) = (self.layers(2.0 * finest), key.level == self.root + 1);
                move |x, y| {
                    let p = place(x, y);
                    Height(if first {
                        self.maps.ground_at(p)
                    } else {
                        above(p)
                    })
                }
            },
        );
        let shores = Blocks::new(x0, y0, n, SHORE, {
            let here = self.layers(finest);
            move |x, y| {
                let ground = above.at(x as i32, y as i32).0;
                Shore {
                    ground,
                    // (Inland it is not asked for.)
                    adds: if ground < SHORE_M {
                        here(place(x, y)) - ground
                    } else {
                        0.0
                    },
                }
            }
        });
        let shore = |x: i32, y: i32, h: f32| {
            let s = shores.at(x, y);
            let near = (1.5 - 1.5 * s.ground.abs() / SHORE_M).clamp(0.0, 1.0);
            h + s.adds * near.max((-h / 50.0).clamp(0.0, 1.0))
        };
        let metric = |x: i32, y: i32| -> ([f32; 4], f32) {
            if self.lattice.half > 0.0 {
                let d = texel as f32;
                let g = d * std::f32::consts::SQRT_2;
                return ([g, d, g, d], d * d);
            }
            let c = |v: i32| f64::from(v.div_euclid(BLOCK) * BLOCK) + 0.5 * f64::from(BLOCK);
            let at = place(c(x), c(y));
            let (px, py) = (place(c(x) + 1.0, c(y)) - at, place(c(x), c(y) + 1.0) - at);
            (
                [
                    (px + py).length(),
                    py.length(),
                    (px - py).length(),
                    px.length(),
                ]
                .map(|v| v as f32),
                px.cross(py).length() as f32,
            )
        };
        let steps_of = |[pp, y, pm, x]: [f32; 4]| [pp, y, pm, x, x, pm, y, pp];

        // The level above, smooth between its texels, with this level's
        // bumps.
        let mut s = Window::new(n);
        let amplitude = 0.10 * texel as f32;
        let shift = exact::log2(texel * self.lattice.du * 2.2).round() as u32;
        let salt = 0x9e37_79b9u32.wrapping_mul(u32::from(key.level) + 1);
        let bump = |x: i32, y: i32, rise: f32| {
            let p = self
                .lattice
                .domain(place(f64::from(x) + 0.5, f64::from(y) + 0.5));
            let share = (1.6 * rise / self.most).clamp(0.05, 1.0);
            // Coarse texels' relief is what the rise makes of them.
            let most = (amplitude * share).min(0.6 * rise);
            most * noise_fine(p, shift, self.seed ^ salt) as f32 / FINE_ONE as f32
        };
        {
            // Texel x's centre lies at (x + 1/2) / 2 of the parent's.
            let (px0, py0) = ((x0 - 1).div_euclid(2) - 3, (y0 - 1).div_euclid(2) - 3);
            let m = n / 2 + 9;
            let mut parent = vec![[0.0f32; 4]; m * m];
            let mut to = vec![8u8; m * m];
            let mut last = None;
            for (c, v) in parent.iter_mut().enumerate() {
                (*v, to[c]) = self.texel(
                    key.level - 1,
                    key.face,
                    px0 + (c % m) as i32,
                    py0 + (c / m) as i32,
                    &mut last,
                );
            }
            let halves = [spline(0.25), spline(0.75)];
            // First texel of the spline's four, its weights and the nearest.
            let axis = |v: i32, o: i32| {
                let i = (v - 1).div_euclid(2);
                let odd = (v & 1) as usize;
                (
                    (i - 1 - o) as usize,
                    1 - odd,
                    (v.div_euclid(2) - o) as usize,
                )
            };
            // Rows first: every child row reads four parent rows.
            let mut rows = vec![[0.0f32; 3]; n * m];
            for y in 0..m {
                for x in 0..n {
                    let (i, w, _) = axis(x0 + x as i32, px0);
                    let mut o = [0.0f32; 3];
                    for (k, w) in halves[w].iter().enumerate() {
                        let p = &parent[y * m + i + k];
                        o[0] += p[0] * w;
                        o[1] += p[2] * w;
                        o[2] += p[3] * w;
                    }
                    rows[y * n + x] = o;
                }
            }
            for y in 0..n {
                let gy = y0 + y as i32;
                let (j, w, near_y) = axis(gy, py0);
                for x in 0..n {
                    let gx = x0 + x as i32;
                    let (_, _, near_x) = axis(gx, px0);
                    let mut o = [0.0f32; 3];
                    for (k, w) in halves[w].iter().enumerate() {
                        let r = &rows[(j + k) * n + x];
                        o[0] += r[0] * w;
                        o[1] += r[1] * w;
                        o[2] += r[2] * w;
                    }
                    let mut most = 0.0f32;
                    for y in near_y.max(1) - 1..=(near_y + 1).min(m - 1) {
                        for x in near_x.max(1) - 1..=(near_x + 1).min(m - 1) {
                            most = most.max(parent[y * m + x][1]);
                        }
                    }
                    let c = y * n + x;
                    let still = 1.0 - 0.9 * o[1].clamp(0.0, 1.0);
                    let h = if o[2] > 0.5 {
                        o[0]
                    } else {
                        shore(gx, gy, o[0])
                    };
                    s.h[c] = h + if h < 0.0 || o[2] > 0.5 {
                        0.0
                    } else {
                        // Land stays land.
                        (bump(gx, gy, blocks.at(gx, gy).rise) * still).max(-0.5 * h)
                    };
                    s.a[c] =
                        (parent[near_y * m + near_x][1] * 0.5).min(3.0 * (texel * texel) as f32);
                    s.most[c] = most * 1.05;
                    s.floor[c] = o[1].clamp(0.0, 1.0);
                    s.bed[c] = o[2];
                }
            }
            // Its streams go on along their beds: between two texels a
            // valley's floor is the line between them, not the smooth
            // ground's (which closes valleys to rows of basins), and what
            // carries water keeps to it.
            let node = |x: usize, y: usize| {
                let (gx, gy) = (px0 + x as i32, py0 + y as i32);
                let h = hash3(gx, gy, i32::from(key.face), self.seed ^ salt ^ 0x5bd1_e995);
                // One of the texel's four, or a neighbour of them.
                let o = |h: u32| ((h & 1023) as i32 * 10 - 5115).div_euclid(4096);
                [2 * gx - x0 + 1 + o(h), 2 * gy - y0 + 1 + o(h >> 10)]
            };
            let channel = 12.0 * (texel * texel) as f32;
            // Where two of its streams share a texel the lower leads: along
            // a stream its bed only falls, so no lead comes back on itself.
            let mut leads = vec![f32::MAX; n * n];
            for py in 1..m - 1 {
                for px in 1..m - 1 {
                    let c = py * m + px;
                    let [h, a, ..] = parent[c];
                    if to[c] > 7 || h <= 0.0 {
                        continue;
                    }
                    let (dx, dy) = AROUND[usize::from(to[c])];
                    let (qx, qy) = ((px as i32 + dx) as usize, (py as i32 + dy) as usize);
                    let falls = parent[qy * m + qx][0] < h;
                    let end = parent[qy * m + qx][0].clamp(0.0, h);
                    let (p, q) = (node(px, py), node(qx, qy));
                    let e = [q[0] - p[0], q[1] - p[1]];
                    let steps = e[0].abs().max(e[1].abs());
                    let cell = |i: i32| {
                        let at =
                            |k: usize| p[k] + (2 * e[k] * i + steps).div_euclid(2 * steps.max(1));
                        [at(0), at(1)]
                    };
                    for i in 0..=steps {
                        let [x, y] = cell(i);
                        if x < 0 || y < 0 || x >= n as i32 || y >= n as i32 {
                            continue;
                        }
                        let c = y as usize * n + x as usize;
                        if s.h[c] <= 0.0 {
                            continue;
                        }
                        let t = i as f32 / steps.max(1) as f32;
                        let bed = h + (end - h) * t;
                        s.h[c] = s.h[c].min(bed.max(0.1));
                        s.a[c] = s.a[c].max(a);
                        if i < steps && falls && a >= channel && bed < leads[c] {
                            let [x1, y1] = cell(i + 1);
                            leads[c] = bed;
                            s.lead[c] = AROUND
                                .iter()
                                .position(|&d| d == (x1 - x, y1 - y))
                                .map_or(8, |k| k as u8);
                        }
                    }
                }
            }
        }
        // Fixed ground: the sea's floor, and river beds the level above
        // resolved.
        for c in 0..n * n {
            s.fixed[c] = f32::from(s.h[c] < 0.0 || s.bed[c] > 0.5);
            s.bed[c] = f32::from(s.bed[c] > 0.5);
        }
        s.led = (0..(n * n) as u32)
            .filter(|c| s.lead[*c as usize] < 8)
            .collect();
        let lively = lively(texel);
        // Per texel: rise, slope held, own water, channel head.
        for y in 0..n {
            let gy = y0 + y as i32;
            let mut x = 0;
            while x < n {
                let gx = x0 + x as i32;
                let end = ((gx.div_euclid(BLOCK) + 1) * BLOCK - x0).min(n as i32) as usize;
                let (l, area) = metric(gx, gy);
                let l = steps_of(l);
                for x in x..end {
                    let c = y * n + x;
                    let h = hash3(x0 + x as i32, gy, i32::from(key.face), self.seed ^ salt);
                    for k in 0..8 {
                        s.length[k][c] = l[k];
                        s.draw[k][c] = (1.0 + UNEVEN * ((h >> (4 * k)) & 15) as f32) / l[k];
                    }
                    let rock = blocks.at(x0 + x as i32, gy);
                    s.rise[c] = rock.rise * lively;
                    // Bands and knobs of harder rock: a slope held alike
                    // everywhere would stand in flat facets.
                    let p = self
                        .lattice
                        .domain(place(f64::from(x0 + x as i32) + 0.5, f64::from(gy) + 0.5));
                    let uneven = |k: u32| {
                        noise_fine(p, shift + k, self.seed ^ salt ^ 0x9b05_688c ^ k) as f32
                            / FINE_ONE as f32
                    };
                    s.hold[c] =
                        rock.hold * (1.0 + 0.5 * uneven(1) + 0.35 * uneven(2)).clamp(0.4, 1.7);
                    s.head[c] = rock.head;
                    s.own[c] = area * rock.wet;
                }
                x = end;
            }
        }
        let wear = RATE * self.rivers.wear as f32;
        for step in 0..STEPS {
            s.step(step, wear, self.top);
        }
        s.valleys(texel as f32, HALF_WIDTH * self.rivers.width as f32);
        let node = if key.level == self.finest {
            // Rivers swing over their valleys' floors.
            let swing = |x: i32, y: i32| {
                let p = self
                    .lattice
                    .domain(place(f64::from(x) + 0.5, f64::from(y) + 0.5));
                [0x3c6e_f372u32, 0x510e_527f].map(|salt| {
                    let at = |k: u32| {
                        noise_fine(p, shift + k, self.seed ^ salt ^ k) as f32 / FINE_ONE as f32
                    };
                    at(1) + 0.5 * at(0)
                })
            };
            let mut nodes = s.courses(self.seed ^ salt, [x0, y0]);
            let inside = |out: i32| {
                let side = SIDE + 2 * out;
                (0..side * side).map(move |c| {
                    let (x, y) = (c % side + APRON - out, c / side + APRON - out);
                    (x, y, y as usize * n + x as usize)
                })
            };
            for (x, y, c) in inside(1) {
                let by = 0.08 + 0.3 * s.floor[c];
                let swing = swing(x0 + x, y0 + y);
                for k in 0..2 {
                    nodes.at[c][k] =
                        (nodes.at[c][k] + by * swing[k]).clamp(-NODE_REACH, NODE_REACH);
                }
            }
            inside(0).map(|(_, _, c)| nodes.node(c, &s)).collect()
        } else {
            Vec::new()
        };
        // The tile and its ring.
        let cut = |v: &[f32]| -> Vec<f32> {
            (0..SIDE as usize)
                .flat_map(|y| {
                    let a = (y + APRON as usize) * n + APRON as usize;
                    v[a..a + SIDE as usize].iter().copied()
                })
                .collect()
        };
        Worn {
            h: cut(&s.h),
            a: cut(&s.a),
            floor: cut(&s.floor),
            bed: cut(&s.bed),
            node,
            to: (0..(SIDE * SIDE) as usize)
                .map(|c| {
                    let (x, y) = (c % SIDE as usize, c / SIDE as usize);
                    s.to[(y + APRON as usize) * n + x + APRON as usize] as u8
                })
                .collect(),
        }
    }
}

/// The rock at the corners of [`BLOCK`]s, bilinear between them.
struct Blocks<T> {
    x0: i32,
    y0: i32,
    n: usize,
    side: i32,
    at: Vec<T>,
}

impl<T: Lerp> Blocks<T> {
    fn new(x0: i32, y0: i32, n: usize, side: i32, make: impl Fn(f64, f64) -> T) -> Self {
        let (x0, y0) = (x0.div_euclid(side), y0.div_euclid(side));
        let n = n / side as usize + 3;
        let at = (0..n * n)
            .map(|c| {
                make(
                    f64::from((x0 + (c % n) as i32) * side),
                    f64::from((y0 + (c / n) as i32) * side),
                )
            })
            .collect();
        Self {
            x0,
            y0,
            n,
            side,
            at,
        }
    }
    fn at(&self, x: i32, y: i32) -> T {
        let (i, j) = (
            (x.div_euclid(self.side) - self.x0) as usize,
            (y.div_euclid(self.side) - self.y0) as usize,
        );
        let f = |v: i32| (v.rem_euclid(self.side) as f32 + 0.5) / self.side as f32;
        let c = j * self.n + i;
        T::lerp(
            T::lerp(self.at[c], self.at[c + 1], f(x)),
            T::lerp(self.at[c + self.n], self.at[c + self.n + 1], f(x)),
            f(y),
        )
    }
}

/// A tile's window while its water runs.
struct Window {
    n: usize,
    h: Vec<f32>,
    a: Vec<f32>,
    /// The most area a texel may gather (what the level above drained
    /// around it).
    most: Vec<f32>,
    own: Vec<f32>,
    floor: Vec<f32>,
    bed: Vec<f32>,
    /// What the water does not move (0 or 1).
    fixed: Vec<f32>,
    /// Receiver ([`AROUND`]; 8: none), its height and how far it lies.
    to: Vec<u32>,
    base: Vec<f32>,
    run: Vec<f32>,
    /// Where the level above's streams run (8: none here), and the texels
    /// they do.
    lead: Vec<u8>,
    led: Vec<u32>,
    pits: Vec<u32>,
    /// The lowest stream into a texel (m).
    inflow: Vec<f32>,
    rise: Vec<f32>,
    hold: Vec<f32>,
    head: Vec<f32>,
    length: [Vec<f32>; 8],
    /// How strongly each way draws water: over its length, uneven like
    /// ground (else channels follow the grid's eight ways).
    draw: [Vec<f32>; 8],
    h1: Vec<f32>,
    a1: Vec<f32>,
}

/// How many levels finer than a column's own tiles those are that a map of the
/// land reads ([`crate::terrain::TerrainField::on_map`]): about four texels to
/// each of its points. A tile then serves a thousand points of a map, however
/// far apart they are, and from points of 400 m on down it is the finest one,
/// the ground as it is close by.
pub const MAP_FINER: i32 = 4;

/// What the lookups read of the header (`TerrainConstants::maps`).
#[derive(Clone, Copy)]
struct Reads<'a> {
    header: &'a [[i32; 4]; MAP_HEADER],
}

impl Reads<'_> {
    /// The tile level columns of reference level `level` read.
    fn level(&self, level: u32) -> u32 {
        let [root, finest, ..] = self.header[1];
        (finest - (level as i32 - self.header[0][2]).max(0)).max(root) as u32
    }
}

/// A point on a face's tile lattice: face coordinates in Q30 (`relief_on`
/// in WGSL).
#[derive(Clone, Copy)]
struct On {
    face: u32,
    u: i32,
    v: i32,
}

/// `p` on `face`'s tangent plane, to a quarter past its edges.
fn on_face(half: i32, p: IVec3, face: u32) -> On {
    let (pn, pa, pb) = if half > 0 {
        (half, p.x, p.z.wrapping_neg())
    } else {
        let [n, a, b] = FACE_BASIS[face as usize].map(IVec3::from_array);
        (n.dot(p), a.dot(p), b.dot(p))
    };
    let pn = pn.max(1) as u32;
    let bits = 32 - pn.leading_zeros();
    let norm = |x: u32| {
        if bits > 30 {
            x >> (bits - 30)
        } else {
            x << (30 - bits)
        }
    };
    let r = recip_q30(norm(pn));
    let q = |c: i32| {
        let m = mul_shr(norm(c.unsigned_abs().min(pn + pn / 4)), r, 30) as i32;
        if c < 0 {
            -m
        } else {
            m
        }
    };
    On {
        face,
        u: q(pa),
        v: q(pb),
    }
}

/// Texels (Q16) of tile level `level` that `o` lies inside its face's
/// edge, within twice [`BLEND`].
fn inside_q16(o: On, level: u32) -> i32 {
    let e = Q30 as i32 - o.u.abs().max(o.v.abs());
    // Half a face is 2^(6 + level) texels: Q30 to Q16 texels.
    let most = (2 * BLEND) << 16;
    let shift = 8 - level as i32;
    if shift >= 0 {
        (e >> shift).clamp(-most, most)
    } else {
        e.clamp(-(most >> -shift), most >> -shift) << -shift
    }
}

/// A face's weight (Q8, 0..=4096) at `inside_q16`.
fn weight_q8(inside: i32) -> i32 {
    ((BLEND << 16) + inside).clamp(0, (2 * BLEND) << 16) >> 8
}

/// A coordinate on the lattice: the texel whose centre is at or before it
/// and how far past (Q16). Coordinates start an eighth of a face before it,
/// so nothing is negative; `texel` is counted from the face's edge.
fn lattice_at(c: i32, level: u32) -> (i32, u32) {
    let at = (c.wrapping_add((Q30 + Q30 / 4) as i32) as u32).wrapping_sub(Q30 >> (7 + level));
    let n = (TILE as u32) << level;
    let texel = mul_shr(at, n, 31) as i32 - (n >> 3) as i32;
    (texel, (at.wrapping_mul(n) & 0x7fff_ffff) >> 15)
}

/// The tile of `level` holding the point's own texel.
fn tile_of(o: On, level: u32) -> TileKey {
    let ((x, fx), (y, fy)) = (lattice_at(o.u, level), lattice_at(o.v, level));
    TileKey {
        level: level as u8,
        face: o.face as u8,
        x: (x + (fx >> 15) as i32) >> 7,
        y: (y + (fy >> 15) as i32) >> 7,
    }
}

/// The faces across the edges `own` lies near, whose tiles are mixed in, and
/// their weights ([`weight_q8`]; 0: none).
fn faces_beside(half: i32, p: IVec3, own: On, level: u32) -> [(u32, i32); 2] {
    let mut near = [(0u32, 0i32); 2];
    if half > 0 {
        return near;
    }
    let [_, a, b] = FACE_BASIS[own.face as usize].map(IVec3::from_array);
    for (near, (c, axis)) in near.iter_mut().zip([(own.u, a), (own.v, b)]) {
        let other = On { u: c, v: 0, ..own };
        if inside_q16(other, level) >= BLEND << 16 {
            continue;
        }
        let f = crate::planet_maps::face_of_normal(if c > 0 { axis } else { -axis });
        *near = (f, weight_q8(inside_q16(on_face(half, p, f), level)));
    }
    near
}

/// Six times the cubic B-spline's weights (Q16) and its derivative's at `t`
/// (Q16): both sum exactly (to 6 and 0).
fn spline_q16(t: u32) -> ([i32; 4], [i32; 4]) {
    let t2 = (t * t) >> 16;
    let t3 = ((t2 * t) >> 16) as i32;
    let (t, t2, one) = (t as i32, t2 as i32, 65_536);
    (
        [
            one - 3 * t + 3 * t2 - t3,
            4 * one - 6 * t2 + 3 * t3,
            one + 3 * t + 3 * t2 - 3 * t3,
            t3,
        ],
        [
            -3 * (one - 2 * t + t2),
            9 * t2 - 12 * t,
            3 * one + 6 * t - 9 * t2,
            3 * t2,
        ],
    )
}

/// A face's ground before it is mixed with another's.
#[derive(Clone, Copy)]
struct Patch {
    height: i32,
    floor: i32,
    bed: i32,
    slope: [i32; 2],
}

/// A share easing in and out (Q12; `relief_smooth` in WGSL).
fn smooth_q12(x: i32) -> i32 {
    (((x * x) >> 12) * (12_288 - 2 * x)) >> 12
}

/// How far a stream shapes the ground around it (`relief_ease` in WGSL):
/// wholly (Q12) to `from`, easing to none at `to`.
fn ease(d: i32, from: i32, to: i32) -> i32 {
    smooth_q12(((to - d).clamp(0, to - from) << 12) / (to - from).max(1))
}

/// Half a stream's width (1/4096 finest texels) by its flow class: the
/// source's times the fourth root of two a class.
fn stream_width(source: i32, flow: i32) -> i32 {
    const ROOT: [i32; 4] = [256, 304, 362, 431];
    let k = flow - 1;
    ((source * ROOT[(k & 3) as usize]) >> 8) << (k >> 2).min(12)
}

impl Relief {
    /// The sixteen texels around `o` at tile level `level` and the point
    /// between them.
    fn texels(&self, o: On, level: u32) -> ([u32; 16], [i32; 2], [u32; 2]) {
        self.sixteen(o, level, 0)
    }

    /// The sixteen words of a tile's texels (`plane` 0) or their nodes (1).
    fn sixteen(&self, o: On, level: u32, plane: usize) -> ([u32; 16], [i32; 2], [u32; 2]) {
        let ((x, fx), (y, fy)) = (lattice_at(o.u, level), lattice_at(o.v, level));
        let key = tile_of(o, level);
        let words = self.words(key);
        let at = (y - 1 - key.y * TILE + RING) * SIDE + x - 1 - key.x * TILE + RING;
        (
            std::array::from_fn(|k| {
                words[plane * TILE_WORDS + (at + (k as i32 >> 2) * SIDE + (k as i32 & 3)) as usize]
            }),
            [x, y],
            [fx, fy],
        )
    }

    /// The splines over sixteen texels (`relief_patch` in WGSL). `rough`:
    /// levels above the finest, whose texel is `texel` domain units.
    fn patch(w: &[u32; 16], [fx, fy]: [u32; 2], rough: u32, texel: i32) -> Patch {
        let ((wx, dx), (wy, dy)) = (spline_q16(fx), spline_q16(fy));
        let height = |w: u32| (w & ((1 << HEIGHT_BITS) - 1)) as i32;
        let base = height(w[5]);
        let (mut z, mut zx, mut zy, mut floor, mut bed) = (0i32, 0i32, 0i32, 0i32, 0i32);
        for j in 0..4 {
            let (mut row, mut slope, mut f, mut b) = (0i32, 0i32, 0i32, 0i32);
            for i in 0..4 {
                let t = w[j * 4 + i];
                let d = ((height(t) - base) >> rough).clamp(-STEP_MAX, STEP_MAX);
                row += d * wx[i];
                slope += d * dx[i];
                f += ((t >> FLOOR_SHIFT) & 7) as i32 * wx[i];
                b += (t >> BED_SHIFT) as i32 * wx[i];
            }
            z += mul_shr_signed(row, wy[j], 20);
            zx += mul_shr_signed(slope, wy[j], 20);
            zy += mul_shr_signed(row, dy[j], 20);
            floor += mul_shr_signed(f, wy[j], 12);
            bed += mul_shr_signed(b, wy[j], 12);
        }
        // `z` is in 1/(36 * 4096) of 2^rough / 16 m.
        let mm = |z: i32| mul_shr_signed(z, 910_222, 31 - rough);
        Patch {
            height: (((base - HEIGHT_BIAS) * 125) >> 1) + mm(z),
            // 7 * 36 * 2^20 to 2^16; 36 * 2^20 to 2^16.
            floor: (floor / 4_032).clamp(0, 65_536),
            bed: (bed / 576).clamp(0, 65_536),
            slope: [zx, zy].map(|z| mul_shr_signed(mm(z), (1 << 30) / texel, 12 + rough)),
        }
    }

    /// Whether [`Self::sample`] of the same point finds its tiles made.
    pub fn is_made(&self, header: &[[i32; 4]; MAP_HEADER], p: IVec3, level: u32) -> bool {
        let tile_level = Reads { header }.level(level);
        let half = header[2][0];
        let own = on_face(half, p, if half > 0 { 0 } else { face_of(p) });
        let made = |o: On| self.packed.made(tile_of(o, tile_level)).is_some();
        made(own)
            && faces_beside(half, p, own, tile_level)
                .into_iter()
                .all(|(f, w)| w == 0 || made(on_face(half, p, f)))
    }

    /// The ground at domain point `p` for a column of reference level
    /// `level` (`relief_ground` in WGSL).
    pub fn sample(&self, header: &[[i32; 4]; MAP_HEADER], p: IVec3, level: u32) -> Ground {
        let reads = Reads { header };
        let half = header[2][0];
        let tile_level = reads.level(level);
        let rough = header[1][1] as u32 - tile_level;
        let face = if half > 0 { 0 } else { face_of(p) };
        let own = on_face(half, p, face);
        let (words, _, past) = self.texels(own, tile_level);
        let mut g = Self::patch(&words, past, rough, header[0][3]);
        let inside = inside_q16(own, tile_level);
        let mut slope = along(half, own, g.slope);
        if half <= 0 && inside < BLEND << 16 {
            let first = g;
            let near = faces_beside(half, p, own, tile_level);
            let total = weight_q8(inside) + near[0].1 + near[1].1;
            for (f, w) in near {
                if w == 0 {
                    continue;
                }
                let o = on_face(half, p, f);
                let (words, _, past) = self.texels(o, tile_level);
                let n = Self::patch(&words, past, rough, header[0][3]);
                let share = (w << 16) / total;
                let mix = |a: i32, b: i32, first: i32| a + mul_shr_signed(b - first, share, 16);
                g.height = mix(g.height, n.height, first.height);
                g.floor = mix(g.floor, n.floor, first.floor);
                g.bed = mix(g.bed, n.bed, first.bed);
                let s = along(half, o, n.slope);
                let s0 = along(half, own, first.slope);
                slope += IVec3::new(
                    mul_shr_signed(s.x - s0.x, share, 16),
                    mul_shr_signed(s.y - s0.y, share, 16),
                    mul_shr_signed(s.z - s0.z, share, 16),
                );
            }
        }
        let mut out = Ground {
            height: g.height,
            floor: g.floor,
            channel: false,
            slope,
            stream: i32::MAX,
            bed: 0,
            flow: ((words
                [if past[0] >> 15 == 0 { 5 } else { 6 } + if past[1] >> 15 == 0 { 0 } else { 4 }]
                >> FLOW_SHIFT)
                & 63) as i32,
        };
        let depth = header[1][3];
        // Rivers wider than a texel: their beds are the tiles'.
        if g.bed > 24_576 {
            out.height -= (depth * smooth_q12((g.bed - 24_576).min(16_384) >> 2)) >> 12;
            out.channel = g.bed >= 32_768;
        }
        if rough == 0 && words.iter().any(|w| (w >> FLOW_SHIFT) & 63 != 0) {
            let nodes = self.sixteen(own, tile_level, 1).0;
            streams(header, &words, &nodes, past, level, &mut out);
        }
        out
    }
}

impl crate::terrain::TerrainRegions for Relief {
    fn words(&self) -> usize {
        REGION_WORDS
    }

    /// The baked maps (one per world and process).
    fn identity(&self) -> u64 {
        Arc::as_ptr(&self.maps) as u64
    }

    fn keys(
        &self,
        grid: &crate::grid::Grid,
        face: u8,
        level: u32,
        i: [i32; 2],
        j: [i32; 2],
        out: &mut Vec<[u32; 2]>,
    ) {
        let header = self.header();
        let half = header[2][0];
        let tile = Reads { header: &header }.level(level + grid.level_offset());
        // Halos and features' ground reads: a chunk past the footprint.
        let pad = 64;
        let start = out.len();
        // Every point the footprint reads lies in the boxes of its corners,
        // edges' middles and centre, a texel over.
        let mut boxes: Vec<(u32, [i32; 4])> = Vec::with_capacity(3);
        let axis = |v: [i32; 2]| [v[0] - pad, (v[0] + v[1]) / 2, v[1] + pad];
        for a in axis(i) {
            for b in axis(j) {
                let p = grid.domain_point(face, a, b, level);
                let own = if half > 0 { 0 } else { face_of(p) };
                for f in 0..self.lattice.faces().into() {
                    let o = on_face(half, p, f);
                    if f != own && (half > 0 || !beside(half, p, own, f, tile)) {
                        continue;
                    }
                    let (x, y) = (lattice_at(o.u, tile).0, lattice_at(o.v, tile).0);
                    match boxes.iter_mut().find(|b| b.0 == f) {
                        Some((_, b)) => *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)],
                        None => boxes.push((f, [x, y, x, y])),
                    }
                }
            }
        }
        for (f, b) in boxes {
            let (lo, hi) = ([b[0] - 2, b[1] - 2], [b[2] + 3, b[3] + 3]);
            let last = 1i32 << tile;
            for y in (lo[1] >> 7).max(-1)..=(hi[1] >> 7).min(last) {
                for x in (lo[0] >> 7).max(-1)..=(hi[0] >> 7).min(last) {
                    out.push(region_key(tile, f, x, y));
                }
            }
        }
        out[start..].sort_unstable();
        let mut k = start;
        for n in start..out.len() {
            if n == start || out[n] != out[k - 1] {
                out[k] = out[n];
                k += 1;
            }
        }
        out.truncate(k);
    }

    fn region(&self, key: [u32; 2], out: &mut [u32]) {
        out.copy_from_slice(&self.words(TileKey {
            level: (key[0] & 31) as u8,
            face: ((key[0] >> 5) & 7) as u8,
            x: (key[0] >> 8) as i32 - 1,
            y: key[1] as i32 - 1,
        }));
    }
}

/// A tile's region key (`relief_key` in WGSL).
fn region_key(level: u32, face: u32, x: i32, y: i32) -> [u32; 2] {
    [level | face << 5 | ((x + 1) as u32) << 8, (y + 1) as u32]
}

/// Whether a point of face `own` near one of its edges may be mixed with
/// `f`'s tiles (a texel over).
fn beside(half: i32, p: IVec3, own: u32, f: u32, level: u32) -> bool {
    let o = on_face(half, p, own);
    let [_, a, b] = FACE_BASIS[own as usize].map(IVec3::from_array);
    [(o.u, a), (o.v, b)].into_iter().any(|(c, axis)| {
        inside_q16(On { u: c, v: 0, ..o }, level) < (BLEND + 2) << 16
            && crate::planet_maps::face_of_normal(if c > 0 { axis } else { -axis }) == f
    })
}

/// The face of a domain point: its largest component's (`relief_face`).
fn face_of(p: IVec3) -> u32 {
    let a = p.abs();
    if a.x >= a.y && a.x >= a.z {
        u32::from(p.x < 0)
    } else if a.y >= a.z {
        2 + u32::from(p.y < 0)
    } else {
        4 + u32::from(p.z < 0)
    }
}

/// A slope along a face's axes as a vector along the ground: uphill
/// (`relief_along` in WGSL).
fn along(half: i32, o: On, [x, y]: [i32; 2]) -> IVec3 {
    if half > 0 {
        return IVec3::new(x, 0, -y);
    }
    let [n, a, b] = FACE_BASIS[o.face as usize].map(IVec3::from_array);
    a * x + b * y - n * (mul_shr_signed(x, o.u, 30) + mul_shr_signed(y, o.v, 30))
}

/// The streams among sixteen texels shape the ground at `p`
/// (`relief_streams` in WGSL): each runs from its texel's node to the node
/// of the texel it drains to, its bed falling evenly between their
/// heights, and draws the ground around it to its bed and banks.
fn streams(
    header: &[[i32; 4]; MAP_HEADER],
    w: &[u32; 16],
    nodes: &[u32; 16],
    [fx, fy]: [u32; 2],
    level: u32,
    out: &mut Ground,
) {
    // A column's cell in 1/4096 texels: the finest texel is between 2^12
    // and 2^13 domain units.
    let texel = header[0][3];
    let cell = ((8i32 << level.min(16)) << 12) / texel;
    // From the sixteen's first centre.
    let at = [4096 + (fx >> 4) as i32, 4096 + (fy >> 4) as i32];
    let byte = |k: usize, n: usize| i32::from(nodes[k].to_le_bytes()[n] as i8);
    let node = |k: usize| {
        let (i, j) = ((k & 3) as i32, (k >> 2) as i32);
        [(i << 12) + (byte(k, 0) << 4), (j << 12) + (byte(k, 1) << 4)]
    };
    let way = |k: usize| [byte(k, 2) << 5, byte(k, 3) << 5];
    let height = |k: usize| (((w[k] & ((1 << HEIGHT_BITS) - 1)) as i32 - HEIGHT_BIAS) * 125) >> 1;
    let (mut most, mut sum, mut lift) = (0i32, 0i32, 0i32);
    for k in 0..16usize {
        let flow = ((w[k] >> FLOW_SHIFT) & 63) as i32;
        if flow == 0 {
            continue;
        }
        let (dx, dy) = AROUND[((w[k] >> TO_SHIFT) & 7) as usize];
        let (i, j) = ((k & 3) as i32 + dx, (k >> 2) as i32 + dy);
        // One leaving the sixteen is a texel or more away.
        if !(0..4).contains(&i) || !(0..4).contains(&j) {
            continue;
        }
        let k1 = (j * 4 + i) as usize;
        let (a, b) = (node(k), node(k1));
        let far = |i: usize| {
            at[i] < a[i].min(b[i]) - STREAM_BULGE - STREAM_REACH
                || at[i] > a[i].max(b[i]) + STREAM_BULGE + STREAM_REACH
        };
        if far(0) || far(1) {
            continue;
        }
        // The curve that leaves and arrives along the nodes' ways, in four
        // straight pieces: the nearest point's distance and share of it.
        let (wa, wb) = (way(k), way(k1));
        let on = |n: usize| {
            let [b1, a2, b2] = CURVE[n];
            let at = |i: usize| (a[i] * (64 - b1) + b[i] * b1 + wa[i] * a2 - wb[i] * b2) >> 6;
            [at(0), at(1)]
        };
        let (mut near, mut t, mut q) = (i32::MAX, 0, [0; 2]);
        let mut from = a;
        for n in 0..4 {
            let to = on(n + 1);
            let (e, d) = (
                [to[0] - from[0], to[1] - from[1]],
                [at[0] - from[0], at[1] - from[1]],
            );
            let ee = ((e[0] * e[0] + e[1] * e[1]) >> 10).max(1);
            let s = (d[0] * e[0] + d[1] * e[1]).clamp(0, ee << 10) / ee;
            // In 1/65536 texels: steps of a whole 1/4096 would show on banks.
            let off = [
                (d[0] << 4) + (fx & 15) as i32 - ((e[0] * s) >> 6),
                (d[1] << 4) + (fy & 15) as i32 - ((e[1] * s) >> 6),
            ];
            let far = (off[0] >> 4) * (off[0] >> 4) + (off[1] >> 4) * (off[1] >> 4);
            if far < near {
                (near, t, q) = (far, (((n as i32) << 10) + s) >> 2, off);
            }
            from = to;
        }
        let q = IVec3::new(q[0], q[1], 0);
        if q.abs().max_element() >= STREAM_REACH << 4 {
            continue;
        }
        let unit = unit_q30(q);
        let dist = mul_shr_signed(q.x, unit.x, 30) + mul_shr_signed(q.y, unit.y, 30);
        // The channel widens toward the larger stream it joins.
        let own = stream_width(header[1][2], flow);
        let next = stream_width(
            header[1][2],
            (((w[k1] >> FLOW_SHIFT) & 63) as i32).clamp(flow, flow + 4),
        );
        let half = (own + (((next - own) * t) >> 10)).min(HALF_MAX);
        let z = height(k) + mul_shr_signed(height(k1) - height(k), t, 10);
        if dist < out.stream {
            out.stream = dist;
            out.bed = z;
        }
        let shown = ((half << 12) / cell.max(1) - 4096).clamp(0, 4096);
        let depth = header[1][3].min((half * texel) >> 11).max(200);
        let mut bed = z;
        if dist < half << 4 {
            let r = (dist << 8) / half.max(1);
            bed -= (((depth * (4096 - ((r * r) >> 12))) >> 12) * shown) >> 12;
            out.channel |= shown > 0;
        } else {
            bed += ((dist - (half << 4)) * texel) >> 16;
        }
        let ease = ease(dist, half << 4, STREAM_REACH << 4);
        most = most.max(ease);
        let share = (ease * ease) >> 12;
        sum += share;
        lift += ((bed - out.height).clamp(-60_000, 60_000) * share) >> 2;
    }
    if out.stream != i32::MAX {
        out.stream = mul_shr_signed(out.stream, texel, 16);
    }
    if sum > 0 {
        // (`lift` is in 4 mm of its whole.)
        let by = (lift / sum) * 4 + (lift % sum) * 4 / sum;
        out.height += (by * most) >> 12;
    }
}

/// The steepest of the eight ways down of each texel of a row, and the
/// height there. (The loops here and in [`wear_row`] are what a tile costs:
/// plain ones over rows, which compilers turn into wide instructions.)
#[inline(never)]
fn steepest(h: &[f32], down: [&[f32]; 8], draw: [&[f32]; 8], to: &mut [u32], base: &mut [f32]) {
    let n = h.len();
    let (down, draw) = (down.map(|v| &v[..n]), draw.map(|v| &v[..n]));
    let (to, base) = (&mut to[..n], &mut base[..n]);
    for i in 0..n {
        let (mut best, mut way, mut low) = (0.0f32, 8u32, 0.0f32);
        for k in 0..8 {
            let s = (h[i] - down[k][i]) * draw[k][i];
            let more = s > best;
            way = if more { k as u32 } else { way };
            low = if more { down[k][i] } else { low };
            best = if more { s } else { best };
        }
        to[i] = way;
        base[i] = low;
    }
}

/// A row of a [`Window`], of one length.
struct Row<'a> {
    h: &'a [f32],
    beside: [&'a [f32]; 4],
    a: &'a [f32],
    base: &'a [f32],
    run: &'a [f32],
    rise: &'a [f32],
    hold: &'a [f32],
    head: &'a [f32],
    floor: &'a [f32],
    fixed: &'a [f32],
    inflow: &'a [f32],
}

#[inline(never)]
fn wear_row(r: &Row, [wear, top]: [f32; 2], [creep, dry_creep]: [f32; 2], out: &mut [f32]) {
    let n = out.len();
    let (h, a, base, run) = (&r.h[..n], &r.a[..n], &r.base[..n], &r.run[..n]);
    let (rise, hold, head) = (&r.rise[..n], &r.hold[..n], &r.head[..n]);
    let (floor, fixed, inflow) = (&r.floor[..n], &r.fixed[..n], &r.inflow[..n]);
    let [west, east, north, south] = r.beside.map(|v| &v[..n]);
    let (inverse, smallest) = (1.0 / top, |a: f32, b: f32| if a < b { a } else { b });
    let largest = |a: f32, b: f32| if a > b { a } else { b };
    for i in 0..n {
        // Land drains into the sea at its surface.
        let below = largest(base[i], 0.0);
        let running = largest(a[i] - head[i], 0.0);
        let f = wear * running.sqrt() / run[i];
        // The higher, the slower: no ground passes the top.
        let share = h[i] * inverse;
        let slower = largest(1.0 - share * share, 0.0);
        let up = rise[i] * slower * (1.0 - 0.97 * floor[i]);
        let v = (h[i] + up * RATE + f * below) / (1.0 + f);
        let v = smallest(v, below + hold[i] * run[i]);
        // Soil creeps on the slopes water does not run over yet.
        let dry = largest(1.0 - running / (2.0 * head[i] + 1.0), 0.0);
        let bend = west[i] + east[i] + north[i] + south[i] - 4.0 * h[i];
        // A stream bed is no higher than the streams into it.
        let v = smallest(v + (creep + dry_creep * dry) * bend, inflow[i]);
        let v = largest(v, 0.05);
        out[i] = if fixed[i] == 0.0 { v } else { h[i] };
    }
}

/// The nodes of a window's streams and the way back to the largest stream
/// into each texel ([`AROUND`]; 8: none).
struct Courses {
    at: Vec<[f32; 2]>,
    from: Vec<u8>,
}

impl Courses {
    /// Texel `c`'s node and the way its stream runs there: along the line
    /// from the node before to the one after, so segments join in curves.
    fn node(&self, c: usize, s: &Window) -> [f32; 4] {
        let off = s.offsets();
        let [x, y] = self.at[c];
        let beside = |k: usize| {
            let Some(&(dx, dy)) = AROUND.get(k) else {
                return [x, y];
            };
            let [x, y] = self.at[(c as isize + off[k]) as usize];
            [x + dx as f32, y + dy as f32]
        };
        let (a, b) = (beside(usize::from(self.from[c])), beside(s.to[c] as usize));
        let way = [0, 1].map(|k| (0.5 * (b[k] - a[k])).clamp(-0.7, 0.7));
        [x, y, way[0], way[1]]
    }
}

impl Window {
    fn new(n: usize) -> Self {
        let f = || vec![0.0f32; n * n];
        Self {
            n,
            h: f(),
            a: f(),
            most: f(),
            own: f(),
            floor: f(),
            bed: f(),
            fixed: f(),
            to: vec![8; n * n],
            base: f(),
            run: f(),
            lead: vec![8; n * n],
            led: Vec::new(),
            pits: Vec::new(),
            inflow: f(),
            rise: f(),
            hold: f(),
            head: f(),
            length: std::array::from_fn(|_| f()),
            draw: std::array::from_fn(|_| f()),
            h1: f(),
            a1: f(),
        }
    }

    fn offsets(&self) -> [isize; 8] {
        AROUND.map(|(x, y)| y as isize * self.n as isize + x as isize)
    }

    /// One step of the water: each reads only neighbours, so the texels a
    /// window's edge spoils move two inward a step.
    fn step(&mut self, step: usize, wear: f32, top: f32) {
        let n = self.n;
        let off = self.offsets();
        let near = |c: usize, k: usize| (c as isize + off[k]) as usize;
        let skip = 2 * step + 1;
        // Receivers: the steepest way down, or on along the stream above.
        for y in skip..n - skip {
            let row = y * n + skip..y * n + n - skip;
            steepest(
                &self.h[row.clone()],
                std::array::from_fn(|k| &self.h[near(row.start, k)..][..row.len()]),
                std::array::from_fn(|k| &self.draw[k][row.clone()]),
                &mut self.to[row.clone()],
                &mut self.base[row.clone()],
            );
        }
        let inside = |v: usize| (skip..n - skip).contains(&v);
        self.inflow.fill(f32::MAX);
        for &c in &self.led {
            let c = c as usize;
            if inside(c % n) && inside(c / n) {
                let k = usize::from(self.lead[c]);
                let d = near(c, k);
                self.to[c] = k as u32;
                self.base[c] = self.h[d];
                self.inflow[d] = self.inflow[d].min(self.h[c]);
            }
        }
        // Water: each texel's own and what its neighbours pass on.
        self.a1.copy_from_slice(&self.own);
        self.pits.clear();
        for y in skip..n - skip {
            for c in y * n + skip..y * n + n - skip {
                let k = self.to[c] as usize;
                if k == 8 {
                    self.pits.push(c as u32);
                    continue;
                }
                self.run[c] = self.length[k][c];
                self.a1[near(c, k)] += self.a[c];
            }
        }
        for ((a, most), own) in self.a1.iter_mut().zip(&self.most).zip(&self.own) {
            *a = a.min(most.max(*own));
        }
        // Rock rises, streams cut it, slopes fall.
        let skip = skip + 1;
        let settling = step + 4 < STEPS;
        for y in skip..n - skip {
            let (from, len) = (y * n + skip, n - 2 * skip);
            wear_row(
                &Row {
                    h: &self.h[from..][..len],
                    beside: [from - 1, from + 1, from - n, from + n].map(|c| &self.h[c..][..len]),
                    a: &self.a1[from..][..len],
                    base: &self.base[from..][..len],
                    run: &self.run[from..][..len],
                    rise: &self.rise[from..][..len],
                    hold: &self.hold[from..][..len],
                    head: &self.head[from..][..len],
                    floor: &self.floor[from..][..len],
                    fixed: &self.fixed[from..][..len],
                    inflow: &self.inflow[from..][..len],
                },
                [wear, top],
                if settling { [0.03, 0.07] } else { [0.0, 0.04] },
                &mut self.h1[from..][..len],
            );
        }
        // A pit fills to its rim, which rises meanwhile. The last step fills
        // it no higher than what drains into it: no step follows in which
        // the water would turn round.
        let last = step + 1 == STEPS;
        for &c in &self.pits {
            let c = c as usize;
            if self.fixed[c] == 0.0 {
                let on = |v: usize| (skip..n - skip).contains(&v);
                if on(c % n) && on(c / n) {
                    let rim = (0..8).map(|k| self.h[near(c, k)]).fold(f32::MAX, f32::min);
                    let mut filled = rim + self.rise[c] * RATE + 0.001 * self.length[1][c];
                    if last {
                        for d in (0..8).map(|k| near(c, k)).filter(|&d| self.to[d] < 8) {
                            filled = filled.min(self.h1[d]);
                        }
                    }
                    self.h1[c] = filled;
                }
            }
        }
        std::mem::swap(&mut self.h, &mut self.h1);
        std::mem::swap(&mut self.a, &mut self.a1);
    }

    /// Where streams run: D8 ways are straight and turn by forty-five degrees,
    /// so each texel's node (its offset from the texel's centre, in texels)
    /// moves toward the middle of the largest stream's before it and the one
    /// it drains to. Window and tile agree wherever they overlap: what a node
    /// becomes depends on [`BENDS`] texels around it.
    fn courses(&self, seed: u32, [x0, y0]: [i32; 2]) -> Courses {
        let n = self.n;
        let off = self.offsets();
        let skip = 2 * STEPS + 1;
        let inside = |skip: usize| {
            (skip..n - skip).flat_map(move |y| (skip..n - skip).map(move |x| y * n + x))
        };
        // The way back to the largest stream into each texel (8: none).
        let mut from = vec![8u8; n * n];
        let mut most = vec![0.0f32; n * n];
        for c in inside(skip) {
            let k = self.to[c] as usize;
            if k < 8 {
                let d = (c as isize + off[k]) as usize;
                if self.a[c] > most[d] {
                    most[d] = self.a[c];
                    // AROUND's opposite ways mirror.
                    from[d] = 7 - k as u8;
                }
            }
        }
        let mut node: Vec<[f32; 2]> = (0..n * n)
            .map(|c| {
                let h = hash3(x0 + (c % n) as i32, y0 + (c / n) as i32, 0, seed);
                [h, h >> 10].map(|h| ((h & 1023) as f32 - 511.5) * (0.3 / 1023.0))
            })
            .collect();
        let mut next = node.clone();
        for round in 0..BENDS {
            for c in inside(skip + 1 + round) {
                let (up, down) = (usize::from(from[c]), self.to[c] as usize);
                if up == 8 || down == 8 {
                    continue;
                }
                let at = |k: usize| {
                    let (dx, dy) = AROUND[k];
                    let [x, y] = node[(c as isize + off[k]) as usize];
                    [x + dx as f32, y + dy as f32]
                };
                let (a, b) = (at(up), at(down));
                next[c] = std::array::from_fn(|i| {
                    (0.25 * (a[i] + b[i]) + 0.5 * node[c][i]).clamp(-NODE_REACH, NODE_REACH)
                });
            }
            std::mem::swap(&mut node, &mut next);
        }
        Courses { at: node, from }
    }

    /// Rivers plane the ground beside them to valley floors, and those
    /// about a texel wide lay out their beds.
    fn valleys(&mut self, texel: f32, width: f32) {
        let n = self.n;
        let off = self.offsets();
        let skip = 2 * STEPS + 1;
        for y in skip..n - skip {
            for c in y * n + skip..y * n + n - skip {
                let (mut z, mut floor, mut bed) = (self.h[c], self.floor[c], self.bed[c]);
                if self.fixed[c] == 0.0 {
                    for k in 0..9 {
                        let (d, l) = if k == 8 {
                            (c, 0.0)
                        } else {
                            ((c as isize + off[k]) as usize, self.length[k][c])
                        };
                        if self.h[d] < 0.0 {
                            continue;
                        }
                        let w = floor_width(self.a[d], self.rise[d]);
                        let t = ((w - 0.6 * l) / texel).clamp(0.0, 1.0);
                        if t > 0.0 {
                            let level = self.h[d] + 0.006 * l + 1.0;
                            if k < 8 && self.h[c] > level {
                                z = z.min(self.h[c] + (level - self.h[c]) * t);
                            }
                            floor = floor.max(t);
                        }
                        let half = width * (self.a[d] * 1e-6).sqrt();
                        if half >= 0.5 * texel && l <= half {
                            bed = 1.0;
                            z = z.min(self.h[d]);
                        }
                    }
                }
                self.h1[c] = z;
                self.a1[c] = floor;
                self.most[c] = bed;
            }
        }
        std::mem::swap(&mut self.h, &mut self.h1);
        std::mem::swap(&mut self.floor, &mut self.a1);
        std::mem::swap(&mut self.bed, &mut self.most);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Grid;
    use crate::layers::TerrainLayers;

    fn earth() -> Arc<Relief> {
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        TerrainLayers::earth()
            .field(&grid, 7)
            .unwrap()
            .relief()
            .expect("Earth has rivers")
            .clone()
    }

    fn direction(lat: f64, lon: f64) -> DVec3 {
        let (lat, lon) = (lat.to_radians(), lon.to_radians());
        DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
    }

    impl Relief {
        fn over(&self, d: DVec3, level: u8) -> TileKey {
            let face = crate::grid::face_of(d);
            let (u, v) = self.lattice.on(face, d);
            let n = f64::from(1 << level);
            TileKey {
                level,
                face,
                x: ((u + 1.0) * 0.5 * n).floor() as i32,
                y: ((v + 1.0) * 0.5 * n).floor() as i32,
            }
        }
    }

    /// Metres of water each texel of a tile holds before it runs into the
    /// sea or over the tile's edge.
    fn ponds(t: &Worn) -> Vec<f32> {
        use std::cmp::Reverse;
        let side = SIDE as usize;
        let mm = |c: usize| (t.h[c].max(0.0) * 1000.0) as i64;
        let mut level = vec![i64::MAX; TILE_WORDS];
        let mut heap = std::collections::BinaryHeap::new();
        for c in 0..TILE_WORDS {
            let (x, y) = (c % side, c / side);
            // The sea takes its water whatever closes it off.
            if x == 0 || y == 0 || x == side - 1 || y == side - 1 || t.h[c] <= 0.0 {
                level[c] = mm(c);
                heap.push(Reverse((level[c], c)));
            }
        }
        while let Some(Reverse((l, c))) = heap.pop() {
            for (dx, dy) in AROUND {
                let (x, y) = ((c % side) as i32 + dx, (c / side) as i32 + dy);
                if !(0..SIDE).contains(&x) || !(0..SIDE).contains(&y) {
                    continue;
                }
                let d = y as usize * side + x as usize;
                if level[d] == i64::MAX {
                    level[d] = mm(d).max(l);
                    heap.push(Reverse((level[d], d)));
                }
            }
        }
        (0..TILE_WORDS)
            .map(|c| (level[c] - mm(c)) as f32 / 1000.0)
            .collect()
    }

    /// The processor time (ms) this thread has used.
    // Linux's own counters: no project file.
    #[expect(clippy::disallowed_methods)]
    fn busy_ms() -> f64 {
        let s = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap_or_default();
        s.split(' ')
            .next()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
            / 1e6
    }

    /// A flight needs few new tiles, so they are made long before it reaches
    /// them: those within ninety texels' reach of each level's, over 200 km.
    /// At 300 m/s this is under a tile a second, of some 20 ms each.
    #[test]
    fn a_flight_needs_few_tiles() {
        let r = earth();
        let (from, way) = (direction(-10.0, 65.0), DVec3::new(0.3, 0.9, 0.1));
        let way = (way - from * way.dot(from)).normalize();
        let (mut seen, mut first) = (std::collections::HashSet::new(), 0);
        for km in 0..=200 {
            let eye = from + way * (f64::from(km) * 1000.0 / r.lattice.radius);
            for level in r.levels() {
                let reach = 90.0 * r.texel_m(level) / r.lattice.radius;
                for (x, y) in [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let aside = way.cross(from);
                    let d = (eye + (way * x + aside * y) * reach).normalize();
                    let key = r.over(d, level);
                    seen.insert((key.level, key.face, key.x, key.y));
                }
            }
            if km == 0 {
                first = seen.len();
            }
        }
        let new = (seen.len() - first) as f64 / 200.0;
        println!("{first} tiles at once, {new:.2} new a kilometre");
        assert!(first < 60 && new < 2.0, "{first}, {new}");
    }

    /// What a tile costs to make.
    #[test]
    #[ignore = "a measurement to read, not a check"]
    fn tile_costs() {
        let r = earth();
        let level = r.finest;
        let key = r.over(direction(-43.16, -98.73), level);
        r.tile(key);
        for (dx, dy) in [(1, 0), (0, 1), (1, 1)] {
            let key = TileKey {
                x: key.x + dx,
                y: key.y + dy,
                ..key
            };
            let parents = TileKey {
                level: level - 1,
                x: key.x >> 1,
                y: key.y >> 1,
                ..key
            };
            for y in -1..=1 {
                for x in -1..=1 {
                    r.tile(TileKey {
                        x: parents.x + x,
                        y: parents.y + y,
                        ..parents
                    });
                }
            }
            let start = busy_ms();
            r.words(key);
            println!("a tile: {:.1} ms", busy_ms() - start);
        }
    }

    /// Places of dry high mountains, wetter low land and a coast.
    const PLACES: [(f64, f64); 4] = [
        (-43.16, -98.73),
        (-42.0, -97.0),
        (-10.0, 65.0),
        (-38.56, -23.61),
    ];

    /// A tile is the same whoever makes it first, so a walk and a jump to a
    /// place, or the CPU and a loaded region, stand on one ground.
    #[test]
    fn a_tile_does_not_depend_on_what_was_made_before() {
        let (a, b) = (earth(), Arc::new(Relief::new(earth().maps.clone())));
        for (lat, lon) in &PLACES[..2] {
            let key = a.over(direction(*lat, *lon), a.finest);
            let beside = TileKey {
                x: key.x + 1,
                ..key
            };
            let alone = a.words(key);
            b.words(beside);
            assert!(*alone == *b.words(key), "{lat}, {lon}");
        }
    }

    /// Two tiles of a face give the texels they share the same height and
    /// receiver: no seam.
    #[test]
    fn neighbouring_tiles_agree_where_they_overlap() {
        let r = earth();
        let at = |x: i32, y: i32| ((y + RING) * SIDE + x + RING) as usize;
        for (lat, lon) in &PLACES[..2] {
            for level in [r.finest, r.finest - 3] {
                let key = r.over(direction(*lat, *lon), level);
                let (a, right, below) = (
                    r.words(key),
                    r.words(TileKey {
                        x: key.x + 1,
                        ..key
                    }),
                    r.words(TileKey {
                        y: key.y + 1,
                        ..key
                    }),
                );
                for t in -RING..TILE + RING {
                    for past in -RING..RING {
                        assert_eq!(a[at(TILE + past, t)], right[at(past, t)], "{key:?} right");
                        assert_eq!(a[at(t, TILE + past)], below[at(t, past)], "{key:?} below");
                    }
                }
            }
        }
    }

    /// The ground runs on across the edges and corners of the cube's faces:
    /// a step across is no higher than the ground is steep.
    #[test]
    fn faces_meet_without_a_step() {
        let r = earth();
        let header = r.header();
        let edges = [
            (DVec3::new(1.0, 0.3, 1.0), DVec3::new(1.0, 0.0, -1.0)),
            (DVec3::new(-1.0, 1.0, 0.6), DVec3::new(1.0, 1.0, 0.0)),
            (DVec3::new(1.0, 1.0, 1.0), DVec3::new(1.0, -1.0, 0.0)),
        ];
        for (on, across) in edges {
            let (on, across) = (on.normalize(), across.normalize());
            // The blend is texels wide; walk over it in steps of 2 m.
            let step = 2.0 / r.lattice.radius;
            let mut last: Option<i32> = None;
            for n in -600..=600 {
                let d = (on + across * step * f64::from(n)).normalize();
                let p = r.lattice.domain(d * r.lattice.radius);
                let h = r.sample(&header, p, 0).height;
                if let Some(last) = last {
                    let rise = f64::from((h - last).abs()) / 2000.0;
                    assert!(rise < STEEPEST, "{on} at {n}: {rise} m a metre");
                }
                last = Some(h);
            }
        }
    }

    /// Water never runs uphill, and little of the land is hollows it cannot
    /// leave.
    #[test]
    fn streams_fall_and_land_drains() {
        let r = earth();
        let side = SIDE as usize;
        for (lat, lon) in PLACES {
            for level in [r.finest, r.finest - 2, r.finest - 4] {
                let t = r.tile(r.over(direction(lat, lon), level));
                let (mut up, mut worst) = (0, 0.0f32);
                for y in 1..side - 1 {
                    for x in 1..side - 1 {
                        let c = y * side + x;
                        let k = usize::from(t.to[c]);
                        if k == 8 || t.h[c] <= 0.0 {
                            continue;
                        }
                        let (dx, dy) = AROUND[k];
                        let d = (y as i32 + dy) as usize * side + (x as i32 + dx) as usize;
                        let rise = t.h[d] - t.h[c];
                        up += usize::from(rise > 0.0);
                        worst = worst.max(rise);
                    }
                }
                let deep =
                    ponds(&t).iter().filter(|d| **d > 5.0).count() as f64 / TILE_WORDS as f64;
                println!(
                    "{lat} {lon} level {level}: {up} up (worst {worst:.2} m), ponds over {:.1}%",
                    deep * 100.0
                );
                assert!(
                    deep < 0.05,
                    "{lat} {lon} level {level}: hollows cover {deep}"
                );
                assert!(
                    up * 200 < TILE_WORDS,
                    "{lat} {lon} level {level}: {up} texels drain uphill, by {worst} m"
                );
            }
        }
    }

    /// Coarser ground stays within what it declares of the finest over it,
    /// and no ground is steeper than declared.
    #[test]
    fn levels_keep_their_bounds() {
        let r = earth();
        let header = r.header();
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        let mut spots = crate::terrain::Spots::new(&grid, 24, 12_000, 5);
        let mut worst = [0.0f64; 24];
        let mut steepest = 0.0f64;
        for _ in 0..12_000 {
            let (face, i, j) = spots.column();
            let p = grid.domain_point(face, i, j, 0);
            let fine = r.sample(&header, p, 0);
            let level = spots.below(24) as u32;
            let coarse = r.sample(&header, p, level);
            let apart = f64::from((fine.height - coarse.height).abs()) / 1000.0;
            let (most, _) = r.bounds(level);
            worst[level as usize] = worst[level as usize].max(apart / most);
            let q = grid.domain_point(face, (i + 10).min(grid.cells() - 1), j, 0);
            let run = (q - p).as_dvec3().length() * crate::grid::DOMAIN_UNIT;
            if run > 0.5 {
                let rise = f64::from((r.sample(&header, q, 0).height - fine.height).abs()) / 1000.0;
                steepest = steepest.max(rise / run);
            }
        }
        println!("of the bounds: {worst:.2?}, steepest {steepest:.2}");
        assert!(worst.iter().all(|w| *w <= 1.0), "{worst:.2?}");
        assert!(steepest <= STEEPEST, "{steepest}");
    }
}
