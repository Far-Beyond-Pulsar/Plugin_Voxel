//! Planet maps: what the terrain knows of its planet as a whole
//! (`docs/planet-maps.md`).
//!
//! A world's stack may bake, once from its seed and layers, maps over the
//! whole planet (a cube map of six gnomonic faces; one square on a plane):
//!
//! - **Climate.** Sea-level temperature from latitude, and moisture from
//!   latitude's rain belts, the way to the sea upwind and across the
//!   coast, rain shadows behind high ground and the rivers. Height lowers
//!   the temperature at sampling ([`climate`]): materials and features read
//!   both (snow, dry lands, forests, tree lines).
//! - **Worn ground.** The land as its rain wears it, a few tens of
//!   kilometres a texel: the layers' heights rise as rock, every texel
//!   drains to its steepest lower neighbour (filled from the sea and from
//!   dry basins) and is cut in proportion to the water it carries, until
//!   the rivers reach the sea along even slopes ([`wear`]). It is what the
//!   tiles of [`crate::relief`] refine, and stays on the CPU.
//!
//! The climate is integer data: the GPU reads the same words (the program's
//! storage table, `terrain_tables`) and samples them with the same integer
//! arithmetic (`shaders/planet_maps.wgsl`), so the field stays bit for bit
//! the CPU's. Positions are looked up by domain point (gnomonic: one
//! division per lookup, a Q30 reciprocal), never by grid column, so every
//! level and every voxel size samples the same maps, and each face's map
//! carries a ring of the neighbouring faces' texels.
//!
//! Baking uses only IEEE basic operations and square roots (no
//! transcendental functions), in a fixed order, so every machine bakes the
//! same maps from the same world.
use crate::exact;
use crate::grid::{face_of, Grid, DOMAIN_UNIT, FACE_BASIS, PLANE_FACE};
use crate::landform::{self, recip_q30, LandformConstants};
use crate::noise::{mul_shr, noise_fine, FINE_ONE, Q30};
use glam::{DVec3, IVec3};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Rows of `LandformConstants::maps` (`TerrainConstants::maps` in WGSL):
///
/// | row | x | y | z | w |
/// |---|---|---|---|---|
/// | 0 | flags | texels a side `n` | relief: reference levels its finest tiles serve | its finest texel (domain units) |
/// | 1 | relief: coarsest level | finest level | half a river's width at its source (1/4096 texels; at least 1, 0 without a relief) | deepest channel (mm) |
/// | 2 | plane half width (domain units; 0 on spheres) | unmapped temperature | unmapped moisture | lapse rate |
/// | 3 | snow temperature | snowline mm per temperature unit | | seed |
///
/// Temperatures are in 1/128 °C, moisture in Q16 (0 dry, 65535 wet), the
/// lapse rate in 1/128 °C per kilometre. The relief's are 0 without one
/// ([`crate::relief::Relief::header`]).
pub const MAP_HEADER: usize = 4;
pub const FLAG_CLIMATE: i32 = 1;
/// Temperature units per °C.
pub const DEGREE: i32 = 128;
/// Moisture of wet ground.
pub const WET: i32 = 65_535;
/// Ghost texels around each face of the climate map (bilinear).
pub(crate) const GHOST: i32 = 1;
/// Fewest map texels along a face side: a relief tile's.
const MIN_TEXELS: i32 = crate::relief::TILE;
/// Most map texels of a world (all faces): larger worlds get larger
/// texels, so a bake costs the same from the Moon's size up (finer ground
/// is made per tile, not baked).
pub const MAX_MAP_TEXELS: i32 = 6 * 256 * 256;
/// Steps the ground is worn on each grid, from a quarter of the maps'
/// texels a side up to all of them: the coarse grids carry the rivers
/// across continents, the finer ones only refine them.
const WEAR_STEPS: [usize; 3] = [60, 24, 10];
/// Domain units per metre.
const DU: f64 = 1.0 / DOMAIN_UNIT;

/// How a world's climate is made (`crate::layers::Climate`, compiled).
#[derive(Clone, Debug, PartialEq)]
pub struct ClimateSpec {
    pub maps: bool,
    pub pole: DVec3,
    pub latitude_deg: f64,
    pub equator_c: f64,
    pub pole_c: f64,
    pub lapse_c_per_km: f64,
    pub snow_c: f64,
    pub wetness: f64,
    pub continentality_km: f64,
    pub rain_shadow_m: f64,
    pub ocean: bool,
    pub texel_km: f64,
}

/// A `Rivers` layer's parameters (`crate::layers::LayerKind::Rivers`).
#[derive(Clone, Debug, PartialEq)]
pub struct RiverSpec {
    /// Wet drainage area a river's channel begins at (km²).
    pub source_km2: f64,
    /// How hard the water cuts (1: Earth's).
    pub wear: f64,
    /// Rivers' width, over Earth's.
    pub width: f64,
    /// Deepest a channel is (m).
    pub depth_m: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MapSpec {
    pub climate: ClimateSpec,
    pub rivers: Option<RiverSpec>,
    pub seed: u32,
}

impl MapSpec {
    /// Whether the world bakes maps.
    pub fn baked(&self) -> bool {
        self.climate.maps || self.rivers.is_some()
    }
}

/// What a bake made (reports, tests, the `planet_map` example).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapStats {
    pub texels: usize,
    pub ocean: usize,
    /// Land texels no water leaves (dry basins).
    pub sinks: usize,
    /// The highest worn ground (m) and the most wet area a river drains
    /// (km²).
    pub highest_m: f64,
    pub largest_km2: f64,
    pub bake_ms: f64,
    /// Of which: the layers' heights, climate, wear and the table.
    pub phase_ms: [f64; 4],
    pub table_bytes: usize,
    /// Whether these maps were loaded from the disk cache (the bake's
    /// times are the original bake's).
    pub loaded: bool,
}

/// A world's baked maps: the header rows, the GPU table and the worn
/// ground the relief refines.
#[derive(Debug)]
pub struct PlanetMaps {
    pub header: [[i32; 4]; MAP_HEADER],
    pub tables: Vec<u32>,
    pub stats: MapStats,
    grid: CubeGrid,
    /// By texel: the layers' height (m), the worn ground's (m) and the wet
    /// area draining through it (m²).
    ground: Vec<f32>,
    worn: Vec<f32>,
    area: Vec<f32>,
    /// By texel: the neighbour it drains to ([`crate::relief::AROUND`]; 8:
    /// none).
    to: Vec<u8>,
    /// The height (m) of ground that rises the most.
    highest: f32,
    rivers: Option<Box<(RiverSpec, LandformConstants)>>,
}

impl PlanetMaps {
    pub(crate) fn cube(&self) -> &CubeGrid {
        &self.grid
    }
    /// The height (m) of the ground that rises the most.
    pub(crate) fn highest(&self) -> f32 {
        self.highest
    }
    /// What the ground was worn from, and the rivers that did.
    pub(crate) fn rivers(&self) -> Option<&(RiverSpec, LandformConstants)> {
        self.rivers.as_deref()
    }
    /// The `n` highest places of the worn ground, no two within ten texels:
    /// latitudes and longitudes (degrees, about the y axis) and heights (m).
    pub fn summits(&self, n: usize) -> Vec<(f64, f64, f32)> {
        let mut ids: Vec<usize> = (0..self.worn.len()).collect();
        ids.sort_unstable_by(|&a, &b| self.worn[b].total_cmp(&self.worn[a]));
        let mut out: Vec<(DVec3, f32)> = Vec::new();
        for id in ids {
            let (slot, x, y) = self.grid.at(id);
            let p = self
                .grid
                .metres(slot, f64::from(x) + 0.5, f64::from(y) + 0.5);
            if out
                .iter()
                .all(|o| (o.0 - p).length() > 10.0 * self.grid.side_m(id))
            {
                out.push((p, self.worn[id]));
                if out.len() == n {
                    break;
                }
            }
        }
        out.into_iter()
            .map(|(p, h)| {
                let d = p.normalize_or(DVec3::Y);
                (
                    exact::asin(d.y).to_degrees(),
                    exact::atan2(d.z, d.x).to_degrees(),
                    h,
                )
            })
            .collect()
    }
    /// The highest and lowest worn ground (m).
    pub(crate) fn range(&self) -> (f64, f64) {
        let lowest = self.worn.iter().copied().fold(0.0, f32::min);
        (self.stats.highest_m, f64::from(lowest))
    }
    /// The layers' height (m) at a point (metres from the planet's centre
    /// or the plane's origin): a cubic spline between texels.
    pub(crate) fn ground_at(&self, p: DVec3) -> f32 {
        self.grid.spline(&self.ground, p)
    }
    /// Texel `(x, y)` of face `slot`, which may lie past the face's edges,
    /// as the relief's coarsest: the worn ground's height (m), the wet area
    /// draining through it (m²) and where to.
    pub(crate) fn worn_texel(&self, slot: usize, x: i32, y: i32) -> (f32, f32, u8) {
        let g = &self.grid;
        if (0..g.n).contains(&x) && (0..g.n).contains(&y) {
            let id = g.id(slot, x, y);
            return (self.worn[id], self.area[id], self.to[id]);
        }
        let p = g.metres(slot, f64::from(x) + 0.5, f64::from(y) + 0.5);
        let near = g.real(slot, x, y, true).unwrap_or(0);
        (g.spline(&self.worn, p), self.area[near], 8)
    }
    /// The moisture (0..1) at a domain point.
    pub(crate) fn wet_at(&self, p: IVec3) -> f32 {
        let view = MapView {
            header: &self.header,
            tables: &self.tables,
            relief: None,
        };
        climate(view, p, 0).1 as f32 / WET as f32
    }
}

/// The header and table a lookup reads (a world without maps has a header
/// of uniform climate and an empty table).
#[derive(Clone, Copy)]
pub struct MapView<'a> {
    pub header: &'a [[i32; 4]; MAP_HEADER],
    pub tables: &'a [u32],
    /// The ground the rivers wear, if the stack has any.
    pub relief: Option<&'a crate::relief::Relief>,
}

/// The uniform climate rows of a world without maps (and the climate rows
/// every world has).
pub fn climate_header(c: &ClimateSpec) -> [[i32; 4]; MAP_HEADER] {
    let lat = c.latitude_deg.clamp(-90.0, 90.0) * std::f64::consts::PI / 180.0;
    let s = sin_poly(lat).abs();
    let t = temperature(c, s);
    let m = (c.wetness * precipitation(s)).clamp(0.0, 1.0);
    // At least 1/8 °C per km when it cools at all: snowlines stay within
    // 32-bit heights.
    let lapse = if c.lapse_c_per_km > 0.0 {
        ((c.lapse_c_per_km * f64::from(DEGREE)).round() as i32).clamp(16, 1 << 16)
    } else {
        0
    };
    let mut h = [[0; 4]; MAP_HEADER];
    h[2] = [
        0,
        (t * f64::from(DEGREE)).round() as i32,
        (m * f64::from(WET)).round() as i32,
        lapse,
    ];
    h[3] = [
        (c.snow_c * f64::from(DEGREE)).round() as i32,
        if lapse > 0 { 1_000_000 / lapse } else { 0 },
        0,
        0,
    ];
    h
}

/// `sin x` for `|x| <= pi/2` by its Taylor series (basic operations only,
/// so every machine agrees).
fn sin_poly(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..10 {
        term *= -x2 / f64::from((2 * n) * (2 * n + 1));
        sum += term;
    }
    sum
}

fn cos_poly(x: f64) -> f64 {
    (1.0 - sin_poly(x) * sin_poly(x)).max(0.0).sqrt()
}

/// Piecewise linear table lookup at `x`.
fn table(points: &[(f64, f64)], x: f64) -> f64 {
    let x = x.clamp(points[0].0, points[points.len() - 1].0);
    for w in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0).max(1e-12);
        }
    }
    points[points.len() - 1].1
}

/// Sea-level annual mean temperature (°C) at `|sin latitude|` `s` (Earth's
/// zonal means, between the equator's and the poles').
fn temperature(c: &ClimateSpec, s: f64) -> f64 {
    const WARMTH: [(f64, f64); 6] = [
        (0.0, 1.0),
        (0.5, 0.865),
        (0.707, 0.71),
        (0.866, 0.52),
        (0.966, 0.25),
        (1.0, 0.0),
    ];
    c.pole_c + (c.equator_c - c.pole_c) * table(&WARMTH, s)
}

/// The rain belts (0..1) at `|sin latitude|` `s`: the equator's, the dry
/// subtropics, the mid-latitudes' storm tracks, the dry poles.
fn precipitation(s: f64) -> f64 {
    const RAIN: [(f64, f64); 9] = [
        (0.0, 1.0),
        (0.17, 0.95),
        (0.34, 0.5),
        (0.5, 0.32),
        (0.64, 0.62),
        (0.77, 0.8),
        (0.87, 0.65),
        (0.97, 0.35),
        (1.0, 0.25),
    ];
    table(&RAIN, s)
}

/// The prevailing zonal wind at `|sin latitude|` `s`: -1 easterlies (trades
/// and polar), +1 westerlies.
fn zonal_wind(s: f64) -> f64 {
    const WIND: [(f64, f64); 6] = [
        (0.0, -1.0),
        (0.4, -1.0),
        (0.6, 1.0),
        (0.8, 1.0),
        (0.92, -1.0),
        (1.0, -1.0),
    ];
    table(&WIND, s)
}

/// The texel grid of a map: six gnomonic cube faces of `n` texels a side,
/// or one square over a plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CubeGrid {
    pub(crate) n: i32,
    /// Plane half width (domain units); 0 on spheres.
    half: f64,
    /// Sphere radius (m) and domain radius (domain units).
    radius_m: f64,
    radius_du: f64,
}

impl CubeGrid {
    pub(crate) fn is_plane(&self) -> bool {
        self.half > 0.0
    }
    /// Domain units per metre (a sphere's domain radius is its grid's, not
    /// exactly the planet's radius over `DOMAIN_UNIT`).
    pub(crate) fn du_per_m(&self) -> f64 {
        if self.half > 0.0 {
            DU
        } else {
            self.radius_du / self.radius_m
        }
    }
    /// A texel's side at face centres (domain units).
    pub(crate) fn texel_du(&self) -> f64 {
        if self.half > 0.0 {
            2.0 * self.half / f64::from(self.n)
        } else {
            2.0 * self.radius_du / f64::from(self.n)
        }
    }
    /// A face's side (m).
    pub(crate) fn face_m(&self) -> f64 {
        self.texel_du() * f64::from(self.n) / self.du_per_m()
    }
    fn slots(&self) -> usize {
        if self.half > 0.0 {
            1
        } else {
            6
        }
    }
    fn texels(&self) -> usize {
        self.slots() * (self.n * self.n) as usize
    }
    pub(crate) fn id(&self, slot: usize, x: i32, y: i32) -> usize {
        slot * (self.n * self.n) as usize + (y * self.n + x) as usize
    }
    fn at(&self, id: usize) -> (usize, i32, i32) {
        let per = (self.n * self.n) as usize;
        let r = (id % per) as i32;
        (id / per, r % self.n, r / self.n)
    }
    fn basis(&self, slot: usize) -> [DVec3; 3] {
        let face = if self.half > 0.0 {
            PLANE_FACE
        } else {
            slot as u8
        };
        FACE_BASIS[face as usize].map(|v| IVec3::from_array(v).as_dvec3())
    }
    /// Face coordinates `(u, v)` in `[-1, 1]` of continuous texel coordinates.
    fn uv(&self, x: f64, y: f64) -> (f64, f64) {
        let n = f64::from(self.n);
        (2.0 * x / n - 1.0, 2.0 * y / n - 1.0)
    }
    /// Unit direction (sphere) or domain position (plane) at continuous
    /// texel coordinates, which may lie past the face (its tangent plane).
    pub(crate) fn local(&self, slot: usize, x: f64, y: f64) -> DVec3 {
        let [n, a, b] = self.basis(slot);
        let (u, v) = self.uv(x, y);
        if self.half > 0.0 {
            (a * u + b * v) * self.half
        } else {
            (n + a * u + b * v).normalize()
        }
    }
    /// Position in metres (distances between texels).
    fn metres(&self, slot: usize, x: f64, y: f64) -> DVec3 {
        let p = self.local(slot, x, y);
        if self.half > 0.0 {
            p * DOMAIN_UNIT
        } else {
            p * self.radius_m
        }
    }
    /// Domain point (domain units, rounded).
    fn point(&self, slot: usize, x: f64, y: f64) -> IVec3 {
        let p = self.local(slot, x, y);
        let p = if self.half > 0.0 {
            p
        } else {
            p * self.radius_du
        };
        IVec3::new(p.x.round() as i32, p.y.round() as i32, p.z.round() as i32)
    }
    /// The slot and continuous texel coordinates of a direction (sphere) or
    /// a position in metres (plane), clamped to the face.
    pub(crate) fn locate(&self, p: DVec3) -> (usize, f64, f64) {
        let slot = if self.half > 0.0 {
            0
        } else {
            face_of(p) as usize
        };
        let [n, a, b] = self.basis(slot);
        let (u, v) = if self.half > 0.0 {
            let half = self.half * DOMAIN_UNIT;
            (p.dot(a) / half, p.dot(b) / half)
        } else {
            let pn = p.dot(n);
            (p.dot(a) / pn, p.dot(b) / pn)
        };
        let s = f64::from(self.n);
        let c = |u: f64| ((u.clamp(-1.0, 1.0) + 1.0) * 0.5 * s).clamp(0.0, s - 1e-9);
        (slot, c(u), c(v))
    }
    /// The cubic B-spline of `values` (one a texel) at a point, whose
    /// texels past a face's edge are the neighbouring face's.
    fn spline(&self, values: &[f32], p: DVec3) -> f32 {
        let (slot, x, y) = self.locate(p);
        let (x, y) = (x - 0.5, y - 0.5);
        let (i, j) = (x.floor(), y.floor());
        let (wx, wy) = (
            crate::relief::spline((x - i) as f32),
            crate::relief::spline((y - j) as f32),
        );
        let mut out = 0.0;
        for (l, wy) in wy.iter().enumerate() {
            for (k, wx) in wx.iter().enumerate() {
                let id = self
                    .real(slot, i as i32 - 1 + k as i32, j as i32 - 1 + l as i32, true)
                    .unwrap_or(0);
                out += values[id] * wx * wy;
            }
        }
        out
    }
    /// The real texel holding texel `(x, y)` of `slot`, which may lie in the
    /// ring past the face: on a sphere the neighbouring face's texel under
    /// its centre, on a plane the nearest edge texel (`None` past a plane's
    /// edge when `edge` is false).
    fn real(&self, slot: usize, x: i32, y: i32, edge: bool) -> Option<usize> {
        if (0..self.n).contains(&x) && (0..self.n).contains(&y) {
            return Some(self.id(slot, x, y));
        }
        if self.half > 0.0 {
            return edge.then(|| self.id(slot, x.clamp(0, self.n - 1), y.clamp(0, self.n - 1)));
        }
        let (s, fx, fy) = self.locate(self.local(slot, f64::from(x) + 0.5, f64::from(y) + 0.5));
        Some(self.id(s, fx as i32, fy as i32))
    }
    /// A texel's eight neighbours (fewer at cube corners and plane edges)
    /// into `out`; returns how many.
    fn neighbours(&self, id: usize, out: &mut [usize; 8]) -> usize {
        let (slot, x, y) = self.at(id);
        let mut count = 0;
        for (dx, dy) in [
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ] {
            if let Some(n) = self.real(slot, x + dx, y + dy, false) {
                if n != id && !out[..count].contains(&n) {
                    out[count] = n;
                    count += 1;
                }
            }
        }
        count
    }
    /// Whether a texel lies on a plane's edge.
    fn on_edge(&self, id: usize) -> bool {
        let (_, x, y) = self.at(id);
        self.half > 0.0 && (x == 0 || y == 0 || x == self.n - 1 || y == self.n - 1)
    }
    /// Area (km²) of a texel.
    fn area_km2(&self, id: usize) -> f64 {
        let (slot, x, y) = self.at(id);
        let (x, y) = (f64::from(x), f64::from(y));
        let a = self.metres(slot, x + 1.0, y + 0.5) - self.metres(slot, x, y + 0.5);
        let b = self.metres(slot, x + 0.5, y + 1.0) - self.metres(slot, x + 0.5, y);
        a.cross(b).length() * 1e-6
    }
    /// The shorter of a texel's two sides (m).
    fn side_m(&self, id: usize) -> f64 {
        let (slot, x, y) = self.at(id);
        let (x, y) = (f64::from(x), f64::from(y));
        let a = (self.metres(slot, x + 1.0, y + 0.5) - self.metres(slot, x, y + 0.5)).length();
        let b = (self.metres(slot, x + 0.5, y + 1.0) - self.metres(slot, x + 0.5, y)).length();
        a.min(b)
    }
}

/// The grid of a world's maps with `texel_km` texels (at face centres).
fn cube_grid(grid: &Grid, texel_km: f64) -> CubeGrid {
    let texel_m = (texel_km * 1000.0).max(1.0);
    let slots = if grid.is_plane() { 1.0 } else { 6.0 };
    let most = (f64::from(MAX_MAP_TEXELS) / slots).sqrt();
    // The relief's tiles go on from the maps' texels: a side is a tile's
    // times a power of two.
    let even = |n: f64| {
        let mut side = MIN_TEXELS;
        while f64::from(side) * std::f64::consts::SQRT_2 < n && f64::from(2 * side) <= most {
            side *= 2;
        }
        side
    };
    if grid.is_plane() {
        let last = grid.cells() - 1;
        let half = [
            grid.domain_point(PLANE_FACE, 0, 0, 0),
            grid.domain_point(PLANE_FACE, last, last, 0),
        ]
        .iter()
        .flat_map(|p| [p.x.unsigned_abs(), p.z.unsigned_abs()])
        .max()
        .unwrap_or(1) as f64
            + 16.0;
        let n = even(2.0 * half * DOMAIN_UNIT / texel_m);
        CubeGrid {
            n,
            half,
            radius_m: 0.0,
            radius_du: 0.0,
        }
    } else {
        let n = even(2.0 * grid.radius() / texel_m);
        CubeGrid {
            n,
            half: 0.0,
            radius_m: grid.radius(),
            radius_du: f64::from(grid.sphere_constants()[2]),
        }
    }
}

/// Map lookup coordinates of domain point `p`: its slot (face) and
/// continuous texel coordinates on the river grid of `n` texels (Q16).
/// Integer arithmetic only (`map_coords` in WGSL): the face is the largest
/// component's, `u = (a . p) / (n . p)` through a Q30 reciprocal.
pub fn coords(header: &[[i32; 4]; MAP_HEADER], p: IVec3) -> (u32, i32, i32) {
    let a = p.abs();
    let face = if a.x >= a.y && a.x >= a.z {
        u32::from(p.x < 0)
    } else if a.y >= a.z {
        2 + u32::from(p.y < 0)
    } else {
        4 + u32::from(p.z < 0)
    };
    coords_on(header, p, face)
}

/// The face whose normal is `normal` (a signed axis; `map_face_of_normal`
/// in WGSL).
pub fn face_of_normal(normal: IVec3) -> u32 {
    if normal.x != 0 {
        u32::from(normal.x < 0)
    } else if normal.y != 0 {
        2 + u32::from(normal.y < 0)
    } else {
        4 + u32::from(normal.z < 0)
    }
}

/// [`coords`] of `p` on face `face` (a sphere's; a plane's is its one
/// square), which may lie past the face's edges (its tangent plane).
pub fn coords_on(header: &[[i32; 4]; MAP_HEADER], p: IVec3, face: u32) -> (u32, i32, i32) {
    let half = header[2][0];
    let (slot, pn, pa, pb) = if half > 0 {
        (0u32, half, p.x, p.z.wrapping_neg())
    } else {
        let [n, u, v] = FACE_BASIS[face as usize].map(IVec3::from_array);
        (face, n.dot(p), u.dot(p), v.dot(p))
    };
    let pn = pn.max(1) as u32;
    let bits = 32 - pn.leading_zeros();
    let norm = |x: u32| {
        let x = x.min(pn);
        if bits > 30 {
            x >> (bits - 30)
        } else {
            x << (30 - bits)
        }
    };
    let r = recip_q30(norm(pn));
    let n = header[0][1] as u32;
    let texel = |c: i32| {
        let u = mul_shr(norm(c.unsigned_abs()), r, 30).min(Q30) as i32;
        let u = if c < 0 { -u } else { u };
        mul_shr(u.wrapping_add(Q30 as i32) as u32, n << 15, 30) as i32
    };
    (slot, texel(pa), texel(pb))
}

/// Climate at domain point `p` and height `height` (mm): temperature
/// (1/128 °C, the sea level's less the lapse rate) and moisture (Q16),
/// bilinear between climate texels (`terrain_climate` in WGSL).
pub fn climate(m: MapView, p: IVec3, height: i32) -> (i32, i32) {
    let h = m.header;
    let fall = height.div_euclid(1000).wrapping_mul(h[2][3]) / 1000;
    if h[0][0] & FLAG_CLIMATE == 0 {
        return (h[2][1].wrapping_sub(fall), h[2][2]);
    }
    let (slot, xq, yq) = coords(h, p);
    let (nc, sc) = (h[0][1], h[0][1] + 2 * GHOST);
    let axis = |q: i32| {
        let f = q - 32_768;
        let i = (f >> 16).clamp(-1, nc - 1);
        (i, ((f - (i << 16)).clamp(0, 65_536)) >> 8)
    };
    let ((ix, wx), (iy, wy)) = (axis(xq), axis(yq));
    let at = slot as usize * (sc * sc) as usize;
    let word = |x: i32, y: i32| m.tables[at + ((y + 1) * sc + x + 1) as usize];
    let lerp = |a: i32, b: i32, w: i32| a + (((b - a) * w) >> 8);
    let channel = |f: &dyn Fn(u32) -> i32| {
        let a = lerp(f(word(ix, iy)), f(word(ix + 1, iy)), wx);
        let b = lerp(f(word(ix, iy + 1)), f(word(ix + 1, iy + 1)), wx);
        lerp(a, b, wy)
    };
    let t = channel(&|w| w as u16 as i16 as i32);
    let wet = channel(&|w| (w >> 16) as i32);
    (t.wrapping_sub(fall), wet)
}

struct InFlight {
    done: Mutex<Option<Option<Arc<PlanetMaps>>>>,
    wake: std::sync::Condvar,
}

enum CacheEntry {
    Ready(Weak<PlanetMaps>),
    Building(Arc<InFlight>),
}

#[derive(Default)]
struct MapCache {
    entries: Mutex<Vec<(u64, CacheEntry)>>,
}

struct InFlightGuard<'a> {
    cache: &'a MapCache,
    key: u64,
    slot: Arc<InFlight>,
    completed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut entries = self.cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.retain(|(k, entry)| {
            !(*k == self.key
                && matches!(entry, CacheEntry::Building(s) if Arc::ptr_eq(s, &self.slot)))
        });
        drop(entries);
        let mut done = self.slot.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = Some(None);
        drop(done);
        self.slot.wake.notify_all();
    }
}

impl MapCache {
    fn get_or_build(&self, key: u64, build: impl FnOnce() -> PlanetMaps) -> Arc<PlanetMaps> {
        let mut build = Some(build);
        loop {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.retain(|(_, entry)| match entry {
                CacheEntry::Ready(w) => w.strong_count() > 0,
                CacheEntry::Building(_) => true,
            });
            match entries.iter().find(|(k, _)| *k == key) {
                Some((_, CacheEntry::Ready(w))) => {
                    if let Some(maps) = w.upgrade() {
                        return maps;
                    }
                }
                Some((_, CacheEntry::Building(slot))) => {
                    let slot = Arc::clone(slot);
                    drop(entries);
                    let mut done = slot.done.lock().unwrap_or_else(|e| e.into_inner());
                    while done.is_none() {
                        done = slot.wake.wait(done).unwrap_or_else(|e| e.into_inner());
                    }
                    if let Some(maps) = done.as_ref().and_then(|m| m.as_ref()) {
                        return Arc::clone(maps);
                    }
                    // The builder panicked; retry cleanly.
                    continue;
                }
                None => {}
            }
            let slot = Arc::new(InFlight {
                done: Mutex::new(None),
                wake: std::sync::Condvar::new(),
            });
            entries.push((key, CacheEntry::Building(Arc::clone(&slot))));
            drop(entries);

            let mut guard = InFlightGuard {
                cache: self,
                key,
                slot: Arc::clone(&slot),
                completed: false,
            };
            let maps = Arc::new(build.take().expect("builder consumed once")());

            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let replaced = entries.iter_mut().any(|(k, entry)| {
                if *k == key && matches!(entry, CacheEntry::Building(s) if Arc::ptr_eq(s, &slot)) {
                    *entry = CacheEntry::Ready(Arc::downgrade(&maps));
                    true
                } else {
                    false
                }
            });
            if !replaced {
                entries.push((key, CacheEntry::Ready(Arc::downgrade(&maps))));
            }
            drop(entries);

            let mut done = slot.done.lock().unwrap_or_else(|e| e.into_inner());
            *done = Some(Some(Arc::clone(&maps)));
            drop(done);
            slot.wake.notify_all();
            guard.completed = true;
            return maps;
        }
    }
}

/// Process-wide bakes, by world: planets of the same world share them.
fn cache() -> &'static MapCache {
    static CACHE: OnceLock<MapCache> = OnceLock::new();
    CACHE.get_or_init(MapCache::default)
}

/// The maps of `spec` over the terrain `k` (its rivers not yet carved) on
/// `grid`, baked once per process and world, and kept on disk
/// ([`set_disk_cache`]): later runs load them.
pub fn maps(spec: &MapSpec, k: &LandformConstants, grid: &Grid) -> Arc<PlanetMaps> {
    let key = fingerprint(spec, k, grid);
    cache().get_or_build(key, || {
        let path = disk_dir().map(|dir| dir.join(format!("{key:016x}.maps")));
        let loaded = path
            .as_ref()
            .and_then(|p| load(p, key))
            .map(|m| PlanetMaps {
                rivers: spec.rivers.clone().map(|r| Box::new((r, *k))),
                ..m
            });
        loaded.unwrap_or_else(|| {
            let maps = bake(spec, k, grid);
            if let Some(p) = &path {
                // A failed write only costs the next run a bake.
                let _ = store(p, key, &maps);
            }
            maps
        })
    })
}

fn source_hashes() -> [u64; 6] {
    static HASHES: OnceLock<[u64; 6]> = OnceLock::new();
    *HASHES.get_or_init(|| {
        [
            crate::fingerprint::fnv64(include_str!("planet_maps.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("landform.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("noise.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("grid.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("relief.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("biomes.rs").as_bytes()),
        ]
    })
}

/// What a world's maps depend on: its spec, terrain and grid, and the
/// code that bakes them (a changed bake never loads an old file).
pub fn fingerprint(spec: &MapSpec, k: &LandformConstants, grid: &Grid) -> u64 {
    let mut bytes = format!("{spec:?}").into_bytes();
    bytes.extend_from_slice(bytemuck::bytes_of(k));
    bytes.extend_from_slice(format!("{grid:?}").as_bytes());
    for hash in source_hashes() {
        bytes.extend_from_slice(&hash.to_le_bytes());
    }
    crate::fingerprint::fnv64(&bytes)
}

/// Where bakes are kept: `HELIO_PLANET_MAPS_CACHE` (a directory; empty
/// turns the disk cache off), else the user's cache directory.
fn disk_dir() -> Option<std::path::PathBuf> {
    let configured = DISK
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(dir) = configured {
        return dir;
    }
    if let Some(dir) = std::env::var_os("HELIO_PLANET_MAPS_CACHE") {
        return (!dir.is_empty()).then(|| dir.into());
    }
    let env = |key: &str| {
        std::env::var_os(key)
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Caches"))
    } else {
        env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache")))
    };
    base.map(|b| b.join("helio").join("planet-maps"))
}

static DISK: OnceLock<Mutex<Option<Option<std::path::PathBuf>>>> = OnceLock::new();

/// Keep bakes in `dir` (`None`: never on disk), over the environment's
/// and the default.
pub fn set_disk_cache(dir: Option<std::path::PathBuf>) {
    *DISK
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(dir);
}

const FILE_MAGIC: &[u8; 8] = b"HPMAPS05";

/// A bake as a file: magic, key, header, stats, table, grid, ground,
/// checksum.
fn encode(key: u64, maps: &PlanetMaps) -> Vec<u8> {
    let mut out = Vec::with_capacity(maps.tables.len() * 4 + 13 * maps.ground.len() + 256);
    out.extend_from_slice(FILE_MAGIC);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(&maps.header));
    let s = &maps.stats;
    let g = &maps.grid;
    for v in [
        s.texels,
        s.ocean,
        s.sinks,
        s.table_bytes,
        maps.tables.len(),
        maps.ground.len(),
        g.n as usize,
    ] {
        out.extend_from_slice(&(v as u64).to_le_bytes());
    }
    for v in [s.highest_m, s.largest_km2, s.bake_ms]
        .iter()
        .chain(&s.phase_ms)
        .chain(&[g.half, g.radius_m, g.radius_du])
    {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&maps.highest.to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(&maps.tables));
    for v in [&maps.ground, &maps.worn, &maps.area] {
        out.extend_from_slice(bytemuck::cast_slice(v));
    }
    out.extend_from_slice(&maps.to);
    let sum = crate::fingerprint::fnv64(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

fn decode(bytes: &[u8], key: u64) -> Option<PlanetMaps> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if crate::fingerprint::fnv64(body).to_le_bytes() != sum || !body.starts_with(FILE_MAGIC) {
        return None;
    }
    let mut at = FILE_MAGIC.len();
    let mut take = |n: usize| -> Option<&[u8]> {
        let s = body.get(at..at.checked_add(n)?)?;
        at += n;
        Some(s)
    };
    if u64::from_le_bytes(take(8)?.try_into().ok()?) != key {
        return None;
    }
    let mut header = [[0i32; 4]; MAP_HEADER];
    bytemuck::cast_slice_mut::<_, u8>(&mut header).copy_from_slice(take(MAP_HEADER * 16)?);
    let mut counts = [0usize; 7];
    for c in &mut counts {
        *c = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
    }
    let [texels, ocean, sinks, table_bytes, words, ground, n] = counts;
    let mut reals = [0f64; 10];
    for r in &mut reals {
        *r = f64::from_le_bytes(take(8)?.try_into().ok()?);
    }
    let highest = f32::from_le_bytes(take(4)?.try_into().ok()?);
    let mut tables = vec![0u32; words];
    bytemuck::cast_slice_mut::<_, u8>(&mut tables).copy_from_slice(take(words.checked_mul(4)?)?);
    let mut floats = || {
        let mut v = vec![0f32; ground];
        bytemuck::cast_slice_mut::<_, u8>(&mut v).copy_from_slice(take(ground.checked_mul(4)?)?);
        Some(v)
    };
    let texels_worn = ground;
    let (ground, worn, area) = (floats()?, floats()?, floats()?);
    let to = take(texels_worn)?.to_vec();
    Some(PlanetMaps {
        header,
        tables,
        stats: MapStats {
            texels,
            ocean,
            sinks,
            highest_m: reals[0],
            largest_km2: reals[1],
            bake_ms: reals[2],
            phase_ms: [reals[3], reals[4], reals[5], reals[6]],
            table_bytes,
            loaded: true,
        },
        grid: CubeGrid {
            n: n as i32,
            half: reals[7],
            radius_m: reals[8],
            radius_du: reals[9],
        },
        ground,
        worn,
        area,
        to,
        highest,
        rivers: None,
    })
}

// Helio-layer crate (below Pulsar, so no `engine_fs`): the bake cache lives in
// the machine's cache directory (see `disk_dir`), outside any project.
#[expect(clippy::disallowed_methods)]
fn load(path: &std::path::Path, key: u64) -> Option<PlanetMaps> {
    decode(&std::fs::read(path).ok()?, key)
}

// Helio-layer crate (below Pulsar, so no `engine_fs`): the bake cache lives in
// the machine's cache directory (see `disk_dir`), outside any project.
#[expect(clippy::disallowed_methods)]
fn store(path: &std::path::Path, key: u64, maps: &PlanetMaps) -> std::io::Result<()> {
    let dir = path.parent().expect("a cache file's directory");
    std::fs::create_dir_all(dir)?;
    // Written whole, then renamed: readers never see half a file.
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    std::fs::write(&partial, encode(key, maps))?;
    std::fs::rename(&partial, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&partial);
    })?;
    // The newest few only: every changed world or bake writes a new file.
    let mut files: Vec<(std::time::SystemTime, std::path::PathBuf)> = std::fs::read_dir(dir)?
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "maps"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort_by_key(|file| std::cmp::Reverse(file.0));
    for (_, old) in files.into_iter().skip(DISK_KEEP) {
        let _ = std::fs::remove_file(old);
    }
    Ok(())
}

/// Bakes the disk cache keeps (the most recently written).
const DISK_KEEP: usize = 8;

/// Bake the maps (see the module doc).
pub fn bake(spec: &MapSpec, k: &LandformConstants, grid: &Grid) -> PlanetMaps {
    let started = std::time::Instant::now();
    let ms = || started.elapsed().as_secs_f64() * 1e3;
    let c = &spec.climate;
    let g = cube_grid(grid, c.texel_km);
    let seed = spec.seed;

    // The layers' heights: the mean of 4x4 samples a texel, at a level
    // resolving wavelengths of a quarter of a texel.
    let level = (64 - ((g.texel_du() / 4.0) as u64).max(1).leading_zeros()).saturating_sub(6);
    let field = landform::SingleRate::new(k, level);
    let heights = |k: &LandformConstants, maps: Option<MapView>| -> Vec<f32> {
        (0..g.texels())
            .into_par_iter()
            .map(|id| {
                let (slot, x, y) = g.at(id);
                let mut sum = 0i64;
                for s in 0..16 {
                    let at = |v: i32, s: i32| f64::from(v) + (f64::from(s) + 0.5) * 0.25;
                    let p = g.point(slot, at(x, s % 4), at(y, s / 4));
                    sum += i64::from(field.height(k, maps, p));
                }
                (sum / 16) as f32 / 1000.0
            })
            .collect()
    };
    // Biomes shape the ground by its climate, and the climate comes from the
    // ground: that of the ground as authored, then the biomes' ground.
    let shaped = k.biomes.count() > 0;
    let mut plain = *k;
    plain.biomes.head[0] = 0;
    let mut ground = heights(&plain, None);
    let heights_ms = ms();

    let weather = |ground: &[f32]| -> (Vec<bool>, Vec<(f64, f64)>, Vec<f64>) {
        let ocean: Vec<bool> = ground.iter().map(|&h| c.ocean && h < 0.0).collect();
        // Climate.
        let pole = c.pole.normalize_or(DVec3::Y);
        let (lat0, north) = (
            c.latitude_deg.clamp(-90.0, 90.0) * std::f64::consts::PI / 180.0,
            -DVec3::Z,
        );
        // Sine of the latitude and the eastward direction at a point.
        let frame = |p: DVec3| -> (f64, DVec3) {
            if g.half > 0.0 {
                let s =
                    (sin_poly(lat0) + p.dot(north) / 6_371_000.0 * cos_poly(lat0)).clamp(-1.0, 1.0);
                (s, DVec3::X)
            } else {
                let east = pole.cross(p);
                let east = if east.length_squared() < 1e-12 {
                    p.any_orthonormal_vector()
                } else {
                    east.normalize()
                };
                (p.dot(pole).clamp(-1.0, 1.0), east)
            }
        };
        let step_m = g.side_m(g.id(0, g.n / 2, g.n / 2)).max(1.0);
        let reach_m = (c.continentality_km * 3_000.0).max(step_m);
        // The wind has crossed the whole world by then.
        let across_m = if g.half > 0.0 {
            2.0 * std::f64::consts::SQRT_2 * g.half * DOMAIN_UNIT
        } else {
            std::f64::consts::TAU * g.radius_m
        };
        // Distance to the sea any way (m).
        let coast = distances(&g, &ocean);
        let moisture_shift = 64
            - ((c.continentality_km * 500.0 * DU) as u64)
                .max(2)
                .leading_zeros()
            - 1;
        let c_climate: Vec<(f64, f64)> = (0..g.texels())
            .into_par_iter()
            .map(|id| {
                let (slot, x, y) = g.at(id);
                let (fx, fy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let here = if g.half > 0.0 {
                    g.metres(slot, fx, fy)
                } else {
                    g.local(slot, fx, fy)
                };
                let (s, _) = frame(here);
                let point = g.point(slot, fx, fy);
                let wander = |salt: u32| {
                    f64::from(noise_fine(point, moisture_shift, seed ^ salt)) / f64::from(FINE_ONE)
                };
                let t = temperature(c, s.abs()) + 1.5 * wander(0x2c1b_3c6d);
                let base = precipitation(s.abs());
                if ocean[id] {
                    return (t, base);
                }
                // Upwind: march against the prevailing wind to the sea.
                let zonal = zonal_wind(s.abs());
                let (mut d_up, mut barrier) = (reach_m, 0.0f64);
                let mut p = here;
                let mut walked = 0.0;
                while walked < reach_m.min(across_m) {
                    let (_, e) = frame(p);
                    let back = -e * zonal.signum();
                    p = if g.half > 0.0 {
                        p + back * step_m
                    } else {
                        (p + back * (step_m / g.radius_m)).normalize()
                    };
                    walked += step_m;
                    let (ts, tx, ty) = g.locate(p);
                    let t_id = g.id(ts, tx as i32, ty as i32);
                    if ocean[t_id] {
                        d_up = walked;
                        break;
                    }
                    barrier = barrier.max(f64::from(ground[t_id]));
                }
                let local = f64::from(ground[id]).max(0.0);
                let l = c.continentality_km.max(1.0) * 1000.0;
                let decay = |d: f64| 1.0 / (1.0 + (d / l) * (d / l));
                let lift = (barrier - local).max(0.0) / c.rain_shadow_m.max(1.0);
                let shadow = 1.0 / (1.0 + lift * lift);
                let up = 0.25 + 0.75 * decay(d_up) * shadow;
                let any = 0.25 + 0.75 * decay(coast[id]);
                let wind = zonal.abs();
                let wet = base * (wind * up + (1.0 - wind) * any.max(up));
                (t, (wet * (1.0 + 0.3 * wander(0x51ed_270b))).clamp(0.0, 1.0))
            })
            .collect();
        // Smoothed: neighbouring texels' upwind marches find their sea apart.
        let mut moist: Vec<f64> = c_climate.iter().map(|c| c.1).collect();
        for _ in 0..3 {
            moist = (0..g.texels())
                .into_par_iter()
                .map(|id| {
                    let mut out = [0usize; 8];
                    let count = g.neighbours(id, &mut out);
                    (moist[id] + out[..count].iter().map(|&n| moist[n]).sum::<f64>())
                        / (1 + count) as f64
                })
                .collect();
        }

        (ocean, c_climate, moist)
    };
    let (mut ocean, c_climate, mut moist) = weather(&ground);
    // The climate's words, `moist` (of [`WET`]) over `c_climate`'s heat.
    let words = |c_climate: &[(f64, f64)], moist: &[f64]| -> Vec<u32> {
        let s = g.n + 2 * GHOST;
        let mut tables = vec![0u32; (g.slots() * (s * s) as usize).next_multiple_of(4)];
        for slot in 0..g.slots() {
            for y in -GHOST..g.n + GHOST {
                for x in -GHOST..g.n + GHOST {
                    if let Some(id) = g.real(slot, x, y, true) {
                        let t = (c_climate[id].0 * f64::from(DEGREE))
                            .round()
                            .clamp(-32_768.0, 32_767.0) as i16;
                        let w = ((moist[id] * c.wetness).clamp(0.0, 1.0) * f64::from(WET)).round()
                            as u32;
                        tables[slot * (s * s) as usize + ((y + GHOST) * s + x + GHOST) as usize] =
                            u32::from(t as u16) | w << 16;
                    }
                }
            }
        }
        tables
    };
    let mut header = climate_header(c);
    header[0] = [if c.maps { FLAG_CLIMATE } else { 0 }, g.n, 0, 0];
    header[2][0] = g.half.round() as i32;
    header[3][3] = seed as i32;
    if shaped && c.maps {
        let tables = words(&c_climate, &moist);
        ground = heights(
            k,
            Some(MapView {
                header: &header,
                tables: &tables,
                relief: None,
            }),
        );
        for (o, &h) in ocean.iter_mut().zip(&ground) {
            *o = c.ocean && h < 0.0;
        }
    } else if shaped {
        ground = heights(k, None);
    }
    let climate_ms = ms();

    // The ground the rain wears, from coarse grids to the maps' own.
    let wet: Vec<f64> = moist
        .iter()
        .map(|m| (m * c.wetness).clamp(0.0, 1.0))
        .collect();
    let mut order: Vec<f32> = ground.iter().copied().filter(|&h| h > 0.0).collect();
    order.sort_unstable_by(f32::total_cmp);
    let highest = order
        .get(order.len() * 199 / 200)
        .copied()
        .unwrap_or(0.0)
        .max(1.0);
    let mut stats = MapStats {
        texels: g.texels(),
        ocean: ocean.iter().filter(|&&o| o).count(),
        ..MapStats::default()
    };
    let (worn, area, to) = match &spec.rivers {
        Some(r) => wear(&g, &ground, &ocean, &wet, highest, r.wear, &mut stats),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let wear_ms = ms();

    // Moisture along the rivers (riparian ground).
    for (m, a) in moist.iter_mut().zip(&area) {
        let q = f64::from(*a) * 1e-6 / 20_000.0;
        if q >= 1.0 {
            *m = (*m + (0.04 * f64::from(1 + (q as u64).ilog2())).min(0.3)).min(1.0);
        }
    }

    // The table: temperature and moisture, with a ring.
    let tables = words(&c_climate, &moist);
    stats.table_bytes = tables.len() * 4;
    stats.bake_ms = ms();
    stats.phase_ms = [
        heights_ms,
        climate_ms - heights_ms,
        wear_ms - climate_ms,
        stats.bake_ms - wear_ms,
    ];
    PlanetMaps {
        header,
        tables,
        stats,
        grid: g,
        ground: if worn.is_empty() { Vec::new() } else { ground },
        worn,
        area,
        to,
        highest,
        rivers: spec.rivers.clone().map(|r| Box::new((r, *k))),
    }
}

struct Neighbours {
    list: Vec<[u32; 8]>,
    count: Vec<u8>,
}

impl Neighbours {
    fn new(g: &CubeGrid) -> Self {
        let (list, count) = (0..g.texels())
            .into_par_iter()
            .map(|id| {
                let mut out = [0usize; 8];
                let n = g.neighbours(id, &mut out);
                (out.map(|v| v as u32), n as u8)
            })
            .unzip();
        Self { list, count }
    }
    fn of(&self, id: usize) -> &[u32] {
        &self.list[id][..usize::from(self.count[id])]
    }
}

/// A drainage: heights filled from their outlets, each texel's steepest
/// lower neighbour (`None` at outlets), the texels from the highest filled
/// down, and the outlets.
struct Routing {
    down: Vec<Option<usize>>,
    order: Vec<usize>,
    seed_set: Vec<bool>,
}

/// The drainage of heights `h` (mm): filled from the sea, the plane's
/// edges and dry basins' floors (priority flood, rising 1 mm a texel), each
/// texel draining to its steepest lower neighbour.
fn route(
    g: &CubeGrid,
    nb: &Neighbours,
    h: &[i32],
    ocean: &[bool],
    wet: &[f64],
    centres: &[DVec3],
) -> Routing {
    let key = |id: usize| (h[id], id);
    let mut seeds: Vec<usize> = (0..g.texels())
        .into_par_iter()
        .filter(|&id| {
            ocean[id]
                || g.on_edge(id)
                || (nb.of(id).iter().all(|&n| key(n as usize) > key(id)) && wet[id] < 0.22)
        })
        .collect();
    if seeds.is_empty() {
        seeds.push((0..g.texels()).min_by_key(|&id| key(id)).unwrap_or(0));
    }
    let mut filled = vec![i32::MIN; g.texels()];
    let mut heap = BinaryHeap::new();
    for &id in &seeds {
        filled[id] = h[id];
        heap.push(Reverse((h[id], id)));
    }
    while let Some(Reverse((level, id))) = heap.pop() {
        for &n in nb.of(id) {
            let n = n as usize;
            if filled[n] == i32::MIN {
                filled[n] = h[n].max(level.saturating_add(1));
                heap.push(Reverse((filled[n], n)));
            }
        }
    }
    let mut seed_set = vec![false; g.texels()];
    for &id in &seeds {
        seed_set[id] = true;
    }
    let down: Vec<Option<usize>> = (0..g.texels())
        .into_par_iter()
        .map(|id| {
            if seed_set[id] {
                return None;
            }
            let mut best: Option<(f64, usize)> = None;
            for &n in nb.of(id) {
                let n = n as usize;
                if filled[n] < filled[id] {
                    let slope = f64::from(filled[id] - filled[n])
                        / (centres[id] - centres[n]).length().max(1.0);
                    if best.is_none_or(|(s, b)| slope > s || (slope == s && n < b)) {
                        best = Some((slope, n));
                    }
                }
            }
            best.map(|b| b.1)
        })
        .collect();
    let mut order: Vec<usize> = (0..g.texels()).collect();
    order.par_sort_unstable_by_key(|&id| Reverse((filled[id], id)));
    Routing {
        down,
        order,
        seed_set,
    }
}

/// The ground `ground` (m) becomes as rain wears it: on each grid in turn
/// (a quarter of the maps' texels a side, half, all) the land rises as rock
/// ([`crate::relief::uplift`]) and its streams cut it, downstream first, by
/// the stream power law's implicit step. Returns the worn heights (m; the
/// sea floor as it was) and the wet area (m²) draining through every texel.
fn wear(
    g: &CubeGrid,
    ground: &[f32],
    ocean: &[bool],
    wet: &[f64],
    highest: f32,
    strength: f64,
    stats: &mut MapStats,
) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    // What its rivers run down to: the sea, or on a flat world without one
    // the lowest ground of its edges, over which they leave it.
    let base = if ocean.contains(&true) {
        0.0
    } else {
        let edge = (0..g.texels()).filter(|&id| g.on_edge(id));
        edge.map(|id| f64::from(ground[id]))
            .reduce(f64::min)
            .unwrap_or(0.0)
            .max(0.0)
    };
    let most = crate::relief::most_uplift(highest, g.face_m());
    let mut above: Option<(CubeGrid, Vec<f32>)> = None;
    let (mut area, mut to) = (Vec::new(), Vec::new());
    for (level, steps) in WEAR_STEPS.into_iter().enumerate() {
        let shrink = 4 >> level;
        let gk = CubeGrid {
            n: (g.n / shrink).max(16.min(g.n)),
            ..*g
        };
        let last = level + 1 == WEAR_STEPS.len();
        // A coarse texel takes the maps' texel at its centre.
        let centre = |id: usize| {
            let (slot, x, y) = gk.at(id);
            gk.metres(slot, f64::from(x) + 0.5, f64::from(y) + 0.5)
        };
        let centres: Vec<DVec3> = (0..gk.texels()).map(centre).collect();
        let of: Vec<usize> = centres
            .iter()
            .map(|&p| {
                let (slot, x, y) = g.locate(p);
                g.id(slot, x as i32, y as i32)
            })
            .collect();
        let sea: Vec<bool> = of.iter().map(|&id| ocean[id]).collect();
        let damp: Vec<f64> = of.iter().map(|&id| wet[id]).collect();
        let lively = crate::relief::lively(g.face_m() / f64::from(gk.n));
        let rise: Vec<f64> = of
            .iter()
            .map(|&id| f64::from(lively * crate::relief::uplift(ground[id], highest, most)))
            .collect();
        let own: Vec<f64> = (0..gk.texels())
            .map(|id| gk.area_km2(id) * 1e6 * f64::from(crate::relief::runoff(damp[id] as f32)))
            .collect();
        let mut h: Vec<f64> = match &above {
            Some((a, worn)) => centres
                .par_iter()
                .zip(&of)
                .map(|(&p, &id)| {
                    let h = a.spline(worn, p);
                    f64::from(if ocean[id] {
                        ground[id].min(-1.0)
                    } else {
                        h.max(base as f32 + 1.0)
                    })
                })
                .collect(),
            // Flat land: its rivers find their ways as it rises.
            None => of
                .iter()
                .map(|&id| {
                    if ocean[id] {
                        f64::from(ground[id].min(-1.0))
                    } else {
                        base + 1.0 + 0.01 * f64::from(ground[id])
                    }
                })
                .collect(),
        };
        let nb = Neighbours::new(&gk);
        for step in 0..steps {
            let mm: Vec<i32> = h.iter().map(|&v| (v * 1000.0).round() as i32).collect();
            let r = route(&gk, &nb, &mm, &sea, &damp, &centres);
            area = own.clone();
            for &id in &r.order {
                if let Some(d) = r.down[id] {
                    area[d] += area[id];
                }
            }
            for &id in r.order.iter().rev() {
                if sea[id] {
                    continue;
                }
                let lifted = h[id] + rise[id] * f64::from(crate::relief::RATE);
                h[id] = match r.down[id] {
                    Some(d) => {
                        let run = (centres[id] - centres[d]).length().max(1.0);
                        let f = f64::from(crate::relief::RATE) * strength * area[id].sqrt() / run;
                        (lifted + f * h[d].max(0.0)) / (1.0 + f)
                    }
                    // Dry basins' floors stay; a plane's edge is its sea.
                    None if gk.on_edge(id) => base + 0.5,
                    None => h[id],
                };
            }
            if last && step + 1 == steps {
                to = (0..gk.texels())
                    .into_par_iter()
                    .map(|id| {
                        let (slot, x, y) = gk.at(id);
                        crate::relief::AROUND
                            .iter()
                            .position(|&(dx, dy)| {
                                r.down[id].is_some()
                                    && gk.real(slot, x + dx, y + dy, false) == r.down[id]
                            })
                            .map_or(8, |k| k as u8)
                    })
                    .collect();
                stats.sinks = (0..gk.texels())
                    .filter(|&id| r.seed_set[id] && !sea[id] && !gk.on_edge(id))
                    .count();
            }
        }
        above = Some((gk, h.iter().map(|&v| v as f32).collect()));
    }
    let worn = above.expect("a worn grid").1;
    stats.highest_m = f64::from(worn.iter().copied().fold(0.0, f32::max));
    stats.largest_km2 = area.iter().copied().fold(0.0, f64::max) * 1e-6;
    (worn, area.into_iter().map(|a| a as f32).collect(), to)
}

/// Distance (m) from every texel to the nearest of `sources` along the
/// texel graph (Dijkstra; unreachable: `f64::INFINITY`).
fn distances(g: &CubeGrid, sources: &[bool]) -> Vec<f64> {
    let mut d = vec![u64::MAX; g.texels()];
    let mut heap = BinaryHeap::new();
    for id in 0..g.texels() {
        if sources[id] {
            d[id] = 0;
            heap.push(Reverse((0u64, id)));
        }
    }
    let centre = |id: usize| {
        let (slot, x, y) = g.at(id);
        g.metres(slot, f64::from(x) + 0.5, f64::from(y) + 0.5)
    };
    while let Some(Reverse((dist, id))) = heap.pop() {
        if dist > d[id] {
            continue;
        }
        let here = centre(id);
        let mut out = [0usize; 8];
        let count = g.neighbours(id, &mut out);
        for &n in &out[..count] {
            let next = dist + (centre(n) - here).length().round() as u64;
            if next < d[n] {
                d[n] = next;
                heap.push(Reverse((next, n)));
            }
        }
    }
    d.iter()
        .map(|&v| {
            if v == u64::MAX {
                f64::INFINITY
            } else {
                v as f64
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{Layer, LayerKind, TerrainLayers};

    fn earth_maps() -> (Grid, Arc<PlanetMaps>) {
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        let field = TerrainLayers::earth().field(&grid, 7).unwrap();
        (grid, field.maps().expect("Earth bakes maps").clone())
    }

    /// Lookups land on the texel whose centre direction they came from,
    /// on every face, and agree with the bake's own (f64) inverse.
    #[test]
    fn lookups_find_their_texels() {
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        let g = cube_grid(&grid, 25.0);
        let mut header = [[0; 4]; MAP_HEADER];
        header[0][1] = g.n;
        for slot in 0..6 {
            for (x, y) in [(0, 0), (g.n - 1, 3), (g.n / 2, g.n / 3), (5, g.n - 1)] {
                let p = g.point(slot, f64::from(x) + 0.5, f64::from(y) + 0.5);
                let (s, xq, yq) = coords(&header, p);
                assert_eq!(s as usize, slot);
                assert!(
                    (xq - ((x << 16) + 32_768)).abs() < 64,
                    "{slot} {x} {y}: {xq}"
                );
                assert!(
                    (yq - ((y << 16) + 32_768)).abs() < 64,
                    "{slot} {x} {y}: {yq}"
                );
            }
        }
    }

    /// The same world bakes the same maps; another seed others.
    #[test]
    fn bakes_are_deterministic() {
        let grid = Grid::new(1_000_000.0, 0.1).unwrap();
        let stack = TerrainLayers::earth();
        let k = stack.ground(&grid, 3).unwrap();
        let spec = stack.map_spec(3).unwrap();
        let a = bake(&spec, &k, &grid);
        let b = bake(&spec, &k, &grid);
        assert_eq!(a.tables, b.tables);
        assert_eq!(a.header, b.header);
        let k2 = stack.ground(&grid, 4).unwrap();
        let c = bake(&stack.map_spec(4).unwrap(), &k2, &grid);
        assert_ne!(a.tables, c.tables);
        eprintln!("{:?}", a.stats);
    }

    /// Rain wears Earth's ranges down, and all land but dry basins falls
    /// toward the sea along its rivers.
    #[test]
    fn wear_lowers_ranges_and_drains_land() {
        let (_, maps) = earth_maps();
        let s = &maps.stats;
        eprintln!("{s:?}");
        let (mut ground, mut worn) = (0.0f64, 0.0f64);
        for (g, w) in maps.ground.iter().zip(&maps.worn) {
            if *g > 1000.0 {
                ground += f64::from(*g);
                worn += f64::from(*w);
            }
        }
        assert!(worn < 0.8 * ground, "{worn} of {ground}");
        assert!(s.sinks * 50 < s.texels, "{s:?}");
        assert!(s.largest_km2 > 1.0e5, "{s:?}");
    }

    /// A texel's centre in metres is on that texel, on a plane as on a
    /// sphere: the wind and the rain look their ground up that way.
    #[test]
    fn centres_lie_on_their_texels() {
        for grid in [
            Grid::new(600_000.0, 0.1).unwrap(),
            Grid::plane(crate::grid::Shape::Plane, 4_000.0, 0.1).unwrap(),
        ] {
            let g = cube_grid(&grid, 50.0);
            for id in (0..g.texels()).step_by(7) {
                let (slot, x, y) = g.at(id);
                let p = g.metres(slot, f64::from(x) + 0.5, f64::from(y) + 0.5);
                let (s, fx, fy) = g.locate(p);
                assert_eq!((s, fx as i32, fy as i32), (slot, x, y));
            }
        }
    }

    /// Rivers of a flat world without a sea run down to its edges, not to
    /// a sea far below them.
    #[test]
    fn a_plateau_drains_over_its_edges() {
        let mut stack = TerrainLayers::flat_at(400.0);
        stack.climate = crate::layers::Climate {
            ocean: false,
            ..crate::layers::Climate::earth()
        };
        for kind in [LayerKind::Hills, LayerKind::Rivers] {
            stack.layers.push(Layer::new(kind));
        }
        let grid = Grid::plane(crate::grid::Shape::Plane, 8_000.0, 0.1).unwrap();
        let field = stack.field(&grid, 3).unwrap();
        let maps = field.maps().expect("rivers bake maps");
        let least = |v: &[f32]| v.iter().copied().fold(f32::MAX, f32::min);
        let (ground, worn) = (least(&maps.ground), least(&maps.worn));
        eprintln!("ground from {ground} m, worn from {worn} m");
        assert!(ground > 200.0 && worn >= ground, "{worn} under {ground}");
    }

    /// A bake survives the disk cache's file whole, and a damaged or
    /// foreign file is refused.
    #[test]
    fn cache_files_load_the_bake() {
        let grid = Grid::new(600_000.0, 0.1).unwrap();
        let stack = TerrainLayers::earth();
        let k = stack.ground(&grid, 5).unwrap();
        let spec = stack.map_spec(5).unwrap();
        let maps = bake(&spec, &k, &grid);
        let key = fingerprint(&spec, &k, &grid);
        let mut bytes = encode(key, &maps);
        let back = decode(&bytes, key).expect("its own file loads");
        assert!(back.stats.loaded);
        assert_eq!(
            (back.header, &back.tables, back.grid, back.highest),
            (maps.header, &maps.tables, maps.grid, maps.highest)
        );
        assert_eq!(
            (&back.ground, &back.worn, &back.area, &back.to),
            (&maps.ground, &maps.worn, &maps.area, &maps.to)
        );
        assert_eq!(
            MapStats {
                loaded: false,
                ..back.stats
            },
            maps.stats
        );
        assert!(decode(&bytes, key ^ 1).is_none());
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        assert!(decode(&bytes, key).is_none());
        assert!(decode(&bytes[..10], key).is_none());
        assert_ne!(fingerprint(&stack.map_spec(6).unwrap(), &k, &grid), key);
    }

    /// Bake time by planet size (`--ignored --nocapture`): the
    /// Moon, Earth and twice Earth.
    #[test]
    #[ignore = "a measurement to read, not a check"]
    fn bake_costs() {
        for radius in [1_737_000.0, 6_371_000.0, 12_742_000.0] {
            let grid = Grid::new(radius, 0.1).unwrap();
            let stack = TerrainLayers::earth();
            let k = stack.ground(&grid, 7).unwrap();
            let maps = bake(&stack.map_spec(7).unwrap(), &k, &grid);
            let s = &maps.stats;
            // What a later run pays instead: the cache file's decode.
            let bytes = encode(1, &maps);
            let loading = std::time::Instant::now();
            assert!(decode(&bytes, 1).is_some());
            eprintln!(
                "  cache file {:.1} MB, decoded in {:.0} ms",
                bytes.len() as f64 / 1e6,
                loading.elapsed().as_secs_f64() * 1e3
            );
            let texel_km = 2.0 * radius / 1000.0 / f64::from(maps.header[0][1]);
            eprintln!(
                "radius {:.0} km: {} texels ({texel_km:.1} km), bake {:.2} s (heights {:.2}, climate {:.2}, wear {:.2}, table {:.2}), table {:.1} MB",
                radius / 1000.0,
                s.texels,
                s.bake_ms / 1e3,
                s.phase_ms[0] / 1e3,
                s.phase_ms[1] / 1e3,
                s.phase_ms[2] / 1e3,
                s.phase_ms[3] / 1e3,
                s.table_bytes as f64 / 1e6,
            );
        }
    }

    /// The climate: tropics warmer than poles, heights colder, and both
    /// wet and dry land.
    #[test]
    fn climate_follows_latitude_and_height() {
        use crate::terrain::TerrainField;
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        let field = TerrainLayers::earth().field(&grid, 7).unwrap();
        let maps = field.maps().unwrap();
        let r = f64::from(grid.sphere_constants()[2]);
        let at = |d: DVec3| {
            let p = d.normalize() * r;
            IVec3::new(p.x.round() as i32, p.y.round() as i32, p.z.round() as i32)
        };
        let pole = DVec3::new(0.0, 1.0, 1.0);
        let equator = DVec3::new(1.0, 0.0, 0.0);
        let (t_pole, _) = field.climate(at(pole), 0);
        let (t_equator, _) = field.climate(at(equator), 0);
        eprintln!(
            "equator {} C, pole {} C",
            t_equator / DEGREE,
            t_pole / DEGREE
        );
        assert!(t_equator > t_pole + 35 * DEGREE);
        let (t_high, _) = field.climate(at(equator), 3_000_000);
        assert!((t_equator - t_high - (6.5 * 3.0 * f64::from(DEGREE)) as i32).abs() < DEGREE);
        let (mut dry, mut wet) = (0, 0);
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..20_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let d = DVec3::new(
                (rng & 0xffff) as f64 - 32_768.0,
                ((rng >> 16) & 0xffff) as f64 - 32_768.0,
                ((rng >> 32) & 0xffff) as f64 - 32_768.0,
            );
            let p = at(d);
            if maps.ground_at(p.as_dvec3()) <= 0.0 {
                continue;
            }
            let (_, m) = field.climate(p, 0);
            dry += usize::from(m < WET * 3 / 10);
            wet += usize::from(m > WET * 6 / 10);
        }
        eprintln!("land samples: {dry} dry, {wet} wet");
        assert!(dry > 200 && wet > 200, "{dry} dry, {wet} wet");
    }

    /// Earth: oceans cover a quarter to three quarters of it.
    #[test]
    fn earth_has_seas_and_land() {
        let (_, maps) = earth_maps();
        let s = &maps.stats;
        assert!(
            s.ocean * 4 > s.texels && s.ocean * 4 < s.texels * 3,
            "{s:?}"
        );
    }

    #[test]
    fn fingerprint_matches_unmemoized_sources() {
        let grid = Grid::new(1_000_000.0, 0.1).unwrap();
        let stack = TerrainLayers::earth();
        let k = stack.ground(&grid, 3).unwrap();
        let spec = stack.map_spec(3).unwrap();
        let expected = [
            crate::fingerprint::fnv64(include_str!("planet_maps.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("landform.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("noise.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("grid.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("relief.rs").as_bytes()),
            crate::fingerprint::fnv64(include_str!("biomes.rs").as_bytes()),
        ];
        assert_eq!(source_hashes(), expected);
        assert_eq!(fingerprint(&spec, &k, &grid), fingerprint(&spec, &k, &grid));
    }

    #[test]
    fn map_cache_coalesces_same_key_and_allows_parallel_keys() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let dummy = |tag: u32| PlanetMaps {
            header: [[tag as i32; 4]; MAP_HEADER],
            tables: vec![tag],
            stats: MapStats::default(),
            grid: CubeGrid {
                n: 32,
                half: 1.0,
                radius_m: 1.0,
                radius_du: 1.0,
            },
            ground: Vec::new(),
            worn: Vec::new(),
            area: Vec::new(),
            to: Vec::new(),
            highest: 0.0,
            rivers: None,
        };

        let cache = MapCache::default();

        // 1. Two distinct keys execute their builders concurrently (Barrier(2) would deadlock
        // if the cache lock were held across the build).
        let parallel_barrier = Barrier::new(2);
        let (a, b) = std::thread::scope(|s| {
            let ta = s.spawn(|| {
                cache.get_or_build(1, || {
                    parallel_barrier.wait();
                    dummy(1)
                })
            });
            let tb = s.spawn(|| {
                cache.get_or_build(2, || {
                    parallel_barrier.wait();
                    dummy(2)
                })
            });
            (ta.join().unwrap(), tb.join().unwrap())
        });
        assert_eq!(a.tables, vec![1]);
        assert_eq!(b.tables, vec![2]);

        // 2. Two threads requesting the same key build once and share the same Arc.
        let entered = Barrier::new(2);
        let release = Barrier::new(2);
        let builds = AtomicUsize::new(0);
        let (c1, c2) = std::thread::scope(|s| {
            let t1 = s.spawn(|| {
                cache.get_or_build(3, || {
                    builds.fetch_add(1, Ordering::Relaxed);
                    entered.wait();
                    release.wait();
                    dummy(3)
                })
            });
            entered.wait();
            let t2 = s.spawn(|| {
                cache.get_or_build(3, || {
                    builds.fetch_add(1, Ordering::Relaxed);
                    dummy(3)
                })
            });
            release.wait();
            (t1.join().unwrap(), t2.join().unwrap())
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
        assert!(Arc::ptr_eq(&c1, &c2));

        // 3. A panicking builder wakes waiters and allows clean recovery.
        let panic_entered = Barrier::new(2);
        let panic_release = Barrier::new(2);
        let (r1, r2) = std::thread::scope(|s| {
            let t1 = s.spawn(std::panic::AssertUnwindSafe(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    cache.get_or_build(4, || {
                        panic_entered.wait();
                        panic_release.wait();
                        panic!("simulated bake failure");
                    })
                }))
            }));
            panic_entered.wait();
            let t2 = s.spawn(|| cache.get_or_build(4, || dummy(4)));
            // Let t2 enter Building wait before t1 panics.
            std::thread::yield_now();
            panic_release.wait();
            (t1.join().unwrap(), t2.join().unwrap())
        });
        assert!(r1.is_err());
        assert_eq!(r2.tables, vec![4]);
    }
}
