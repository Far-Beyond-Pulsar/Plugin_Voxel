//! Ground stamps: level ground with a place, laid over whatever a terrain
//! generator made. A stamp is an outline (circle, rectangle or a path with a
//! width), a height, a border over which the ground rises or falls to it and,
//! if wanted, a material for its top. Stamps are part of a world's
//! description ([`crate::PlanetRecipe::stamps`]), not of its edits: a world
//! built again without one has no trace of it, and digging lies on a stamped
//! ground as on any other.
//!
//! [`stamped`] wraps a generator's [`TerrainField`]: the same integer code
//! answers on the CPU here and on the GPU in `shaders/ground_stamps.wgsl`.
//! The stamps reach the GPU at the end of `terrain_tables`, found by a footer
//! in its last `vec4<u32>`, so a program's own tables lie where they did.
//!
//! Stamps are cut into *primitives* (a capsule or a rectangle, long paths
//! into pieces), indexed by a hash grid over domain space, so a column looks
//! at the stamps around it and not at all of them.

use std::borrow::Cow;
use std::sync::Arc;

use glam::{DVec3, IVec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::grid::{Grid, DOMAIN_UNIT};
use crate::noise::{mul_shr_signed, unit_q30};
use crate::terrain::{
    Column, TerrainAppearance, TerrainField, TerrainProgram, HEIGHT_ONE, MAX_CONSTANT_BYTES,
};
use crate::volumes::VolumeLayer;

/// Longest radius, half extent or border of a stamp (metres).
pub const MAX_STAMP_SIZE_M: f64 = 2_000.0;
/// Longest piece of a path one primitive holds (metres).
const PIECE_M: f64 = 512.0;
/// Most pieces of one stamp.
const MAX_PIECES: usize = 4_096;
/// A primitive reaches fewer local units than this from its centre, which
/// keeps its distances within 32 bits.
const LOCAL: i32 = 8_192;
/// Cell sizes of the index, as shifts of domain units (13 m to 13 km, then
/// the whole planet). A primitive is in the finest cells wider than it, so it
/// is in at most eight and a cell lists only what lies near it.
const CELLS: [u32; 8] = [10, 12, 14, 16, 18, 20, 24, 30];
const PRIM_WORDS: usize = 28;
const MAGIC: u32 = 0x5354_4d50;
const KEEPS_OFF: u32 = 1;
const RECTANGLE: u32 = 2;
const FLAT: u32 = 4;

/// Metres as whole centimetres, what a stamp is described in: its world is
/// the same world while what it follows only jitters.
pub fn centimetres(metres: f64) -> i64 {
    (metres * 100.0).round() as i64
}

fn metres(cm: i64) -> f64 {
    cm as f64 / 100.0
}

/// The outline of a stamp, in centimetres in its own plane (`x` along its
/// heading, `z` to the right of it).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outline {
    Circle { radius: i64 },
    Rectangle { half: [i64; 2] },
    Path { points: Vec<[i64; 2]>, width: i64 },
}

/// One stamp of a world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundStamp {
    /// Its place from the world's centre, in the world's frame (cm). On a
    /// planet only the direction counts; on a plane only `x` and `z`.
    pub place: [i64; 3],
    /// Its heading in the world's frame, of length about 32767.
    pub heading: [i32; 3],
    pub outline: Outline,
    /// The height of its ground over the datum (cm).
    pub height: i64,
    /// The width over which the ground goes from natural to its height (cm).
    pub border: i64,
    /// Flat on a planet: a plane touching it at the place, instead of
    /// following its curve.
    pub flat: bool,
    /// The material of its top (0: the ground's own).
    pub material: u32,
    /// How deep that material goes (cm).
    pub thickness: i64,
    /// Whether spawns stay off it.
    pub keep_off: bool,
}

/// The stamps of a world, in the order they are laid: a later one over an
/// earlier one. Shared, so a world's description is cheap to copy and to
/// compare.
#[derive(Clone, Debug, Default, Eq)]
pub struct Stamps(pub Arc<[GroundStamp]>);

impl PartialEq for Stamps {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Stamps {
    pub fn new(stamps: Vec<GroundStamp>) -> Self {
        Self(stamps.into())
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for Stamps {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Stamps {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Vec::<GroundStamp>::deserialize(d).map(Self::new)
    }
}

/// A primitive as both sides read it (seven `vec4`s).
#[derive(Clone, Copy, Debug)]
struct Prim {
    /// Its centre in domain units and its flags.
    centre: IVec3,
    flags: u32,
    /// Its axes (Q30) and the shift of its local units.
    u: IVec3,
    shift: u32,
    v: IVec3,
    /// Which stamp it is of, in laying order.
    stamp: u32,
    /// A capsule's ends, or a rectangle's half extents in `ends[0..2]`.
    ends: [i32; 4],
    radius: i32,
    border: i32,
    /// Its height (mm) and, packed, material and thickness in base cells.
    target: i32,
    top: u32,
    /// The stamp's centre and the factor of its flat plane.
    middle: IVec3,
    drop: u32,
    /// Its reach from `centre` (domain units), for the box test.
    reach: i32,
    drop_shift: u32,
}

impl Prim {
    fn words(&self) -> [u32; PRIM_WORDS] {
        let v = |a: IVec3, w: u32| [a.x as u32, a.y as u32, a.z as u32, w];
        let mut out = [0; PRIM_WORDS];
        let rows = [
            v(self.centre, self.flags),
            v(self.u, self.shift | (self.drop_shift << 8)),
            v(self.v, self.stamp),
            self.ends.map(|e| e as u32),
            [
                self.radius as u32,
                self.border as u32,
                self.target as u32,
                self.top,
            ],
            v(self.middle, self.drop),
            [self.reach as u32, 0, 0, 0],
        ];
        for (row, words) in rows.iter().enumerate() {
            out[row * 4..row * 4 + 4].copy_from_slice(words);
        }
        out
    }
}

/// `isqrt`, bit by bit (mirrored in WGSL).
fn isqrt(mut x: u32) -> u32 {
    let mut root = 0;
    let mut bit = 1u32 << 30;
    while bit != 0 {
        if x >= root + bit {
            x -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn length(x: i32, y: i32) -> i32 {
    isqrt((x * x) as u32 + (y * y) as u32) as i32
}

fn dot_q30(a: IVec3, b: IVec3) -> i32 {
    mul_shr_signed(a.x, b.x, 30)
        .wrapping_add(mul_shr_signed(a.y, b.y, 30))
        .wrapping_add(mul_shr_signed(a.z, b.z, 30))
}

/// A world's stamps ready to evaluate, and the words the GPU reads them from.
struct Index {
    prims: Vec<Prim>,
    /// Cells to the primitives that reach them, in laying order.
    cells: rustc_hash::FxHashMap<(IVec3, u32), Vec<u32>>,
    /// Which of [`CELLS`] are in use (bits).
    levels: u32,
    plane: bool,
    /// The planet's radius in domain units (0 on a plane).
    radius: i32,
    /// The base cell's size (mm).
    cell_mm: i32,
}

impl Index {
    fn new(grid: &Grid, stamps: &[GroundStamp]) -> Self {
        let plane = grid.is_plane();
        // The radius the grid samples its domain on (0 on a plane).
        let radius = grid.sphere_constants()[2];
        let mut index = Self {
            prims: Vec::new(),
            cells: Default::default(),
            levels: 0,
            plane,
            radius: radius as i32,
            cell_mm: (grid.voxel_size() * 1000.0).round() as i32,
        };
        for (stamp, described) in stamps.iter().enumerate() {
            index.add(stamp as u32, described);
        }
        for (at, prim) in index.prims.iter().enumerate() {
            let g = CELLS
                .iter()
                .position(|&g| (1i64 << g) > 2 * i64::from(prim.reach))
                .unwrap_or(CELLS.len() - 1);
            let shift = CELLS[g];
            let lo = (prim.centre - IVec3::splat(prim.reach)).to_array();
            let hi = (prim.centre + IVec3::splat(prim.reach)).to_array();
            index.levels |= 1 << g;
            for x in (lo[0] >> shift)..=(hi[0] >> shift) {
                for y in (lo[1] >> shift)..=(hi[1] >> shift) {
                    for z in (lo[2] >> shift)..=(hi[2] >> shift) {
                        let cell = (IVec3::new(x, y, z), g as u32);
                        index.cells.entry(cell).or_default().push(at as u32);
                    }
                }
            }
        }
        index
    }

    fn add(&mut self, stamp: u32, described: &GroundStamp) {
        let place = DVec3::from_array(described.place.map(metres));
        let heading = DVec3::from_array(described.heading.map(f64::from));
        let up = match self.plane {
            true => DVec3::Y,
            false => match place.try_normalize() {
                Some(up) => up,
                None => return,
            },
        };
        let tangent = |up: DVec3, towards: DVec3| {
            (towards - up * towards.dot(up))
                .try_normalize()
                .unwrap_or_else(|| up.any_orthonormal_vector())
        };
        let u = tangent(up, heading);
        let v = u.cross(up);
        let radius_m = f64::from(self.radius) * DOMAIN_UNIT;
        let middle_m = match self.plane {
            true => DVec3::new(place.x, 0.0, place.z),
            false => up * radius_m,
        };
        let size = |cm: i64| metres(cm).clamp(0.0, MAX_STAMP_SIZE_M);
        let border = size(described.border);
        // Capsules as (ends, radius), or one rectangle as (half, 0).
        let mut pieces: Vec<([f64; 4], f64)> = Vec::new();
        let mut rectangle = false;
        match &described.outline {
            Outline::Circle { radius } => pieces.push(([0.0; 4], size(*radius))),
            Outline::Rectangle { half } => {
                rectangle = true;
                pieces.push(([size(half[0]), size(half[1]), 0.0, 0.0], 0.0));
            }
            Outline::Path { points, width } => {
                let width = size(*width) * 0.5;
                if let [only] = points.as_slice() {
                    let [x, z] = only.map(metres);
                    pieces.push(([x, z, x, z], width));
                }
                for pair in points.windows(2) {
                    let [ax, az] = pair[0].map(metres);
                    let [bx, bz] = pair[1].map(metres);
                    let long = (bx - ax).hypot(bz - az);
                    let n = ((long / PIECE_M).ceil() as usize).clamp(1, MAX_PIECES);
                    for i in 0..n {
                        let at = |t: f64| [ax + (bx - ax) * t, az + (bz - az) * t];
                        let [px, pz] = at(i as f64 / n as f64);
                        let [qx, qz] = at((i + 1) as f64 / n as f64);
                        pieces.push(([px, pz, qx, qz], width));
                        if pieces.len() >= MAX_PIECES {
                            break;
                        }
                    }
                }
            }
        }
        // The factor of a flat plane: `1 / (2 R')` with `R' = R^2 / (R + H)`,
        // as a mantissa in [2^29, 2^30) over `2^(30 + drop_shift)`.
        let (drop, drop_shift) = if described.flat && !self.plane {
            let r = f64::from(self.radius);
            let h = metres(described.height) / DOMAIN_UNIT;
            let per = (r + h) / (2.0 * r * r);
            let shift = (-per.log2()).ceil() as i32 - 1;
            let shift = shift.clamp(0, 31);
            let mantissa = (per * 2f64.powi(30 + shift)).round();
            (mantissa.min(f64::from(i32::MAX)) as u32, shift as u32)
        } else {
            (0, 0)
        };
        let units = |m: f64| (m / DOMAIN_UNIT).round() as i32;
        let thickness = (metres(described.thickness) / (f64::from(self.cell_mm) / 1000.0))
            .round()
            .clamp(1.0, 65_535.0) as u32;
        let flags = u32::from(described.keep_off) * KEEPS_OFF
            + u32::from(rectangle) * RECTANGLE
            + u32::from(drop != 0) * FLAT;
        for (ends, piece_radius) in pieces {
            let (mid, half) = if rectangle {
                ([0.0, 0.0], [ends[0], ends[1]])
            } else {
                (
                    [(ends[0] + ends[2]) * 0.5, (ends[1] + ends[3]) * 0.5],
                    [(ends[2] - ends[0]) * 0.5, (ends[3] - ends[1]) * 0.5],
                )
            };
            let centre_m = middle_m + u * mid[0] + v * mid[1];
            let (centre_m, u, v) = match self.plane {
                true => (centre_m, u, v),
                false => {
                    let up = centre_m.normalize();
                    let u = tangent(up, u);
                    (up * radius_m, u, u.cross(up))
                }
            };
            let reach_m = half[0].hypot(half[1]) + piece_radius + border;
            // A little past the outline: the chord and rounding.
            let reach = units(reach_m * 1.01) + 8;
            let mut shift = 0;
            while (i64::from(reach) * 2) >> shift >= i64::from(LOCAL) * 2 {
                shift += 1;
            }
            let local = |m: f64| units(m) >> shift;
            let ends = if rectangle {
                [local(half[0]), local(half[1]), 0, 0]
            } else {
                [
                    local(-half[0]),
                    local(-half[1]),
                    local(half[0]),
                    local(half[1]),
                ]
            };
            let q30 =
                |a: DVec3| IVec3::from_array(a.to_array().map(|x| (x * (1u32 << 30) as f64) as i32));
            let point = |m: DVec3| IVec3::from_array(m.to_array().map(units));
            self.prims.push(Prim {
                centre: point(centre_m),
                flags,
                u: q30(u),
                shift,
                v: q30(v),
                stamp,
                ends,
                radius: local(piece_radius),
                border: local(border),
                target: (described.height.clamp(-2_000_000_00, 2_000_000_00) * 10) as i32,
                top: (described.material & 0xff) | (thickness << 16),
                middle: point(middle_m),
                drop,
                reach,
                drop_shift,
            });
        }
    }

    /// The primitives of the cells around `p`, in laying order.
    fn around(&self, p: IVec3, mut visit: impl FnMut(&Prim)) {
        let mut lists: [&[u32]; CELLS.len()] = [&[]; CELLS.len()];
        for (g, &shift) in CELLS.iter().enumerate() {
            if self.levels & (1 << g) != 0 {
                let cell = IVec3::new(p.x >> shift, p.y >> shift, p.z >> shift);
                if let Some(list) = self.cells.get(&(cell, g as u32)) {
                    lists[g] = list;
                }
            }
        }
        loop {
            let Some((g, at)) = lists
                .iter()
                .enumerate()
                .filter_map(|(g, l)| l.first().map(|&at| (g, at)))
                .min_by_key(|&(_, at)| at)
            else {
                return;
            };
            lists[g] = &lists[g][1..];
            visit(&self.prims[at as usize]);
        }
    }

    /// How far outside `prim`'s outline `p` is, in its local units (not past
    /// 0 inside it); none far from it.
    fn distance(prim: &Prim, p: IVec3) -> Option<i32> {
        let d = p.wrapping_sub(prim.centre);
        if d.x.unsigned_abs() > prim.reach as u32
            || d.y.unsigned_abs() > prim.reach as u32
            || d.z.unsigned_abs() > prim.reach as u32
        {
            return None;
        }
        let a = dot_q30(d, prim.u) >> prim.shift;
        let b = dot_q30(d, prim.v) >> prim.shift;
        let [ax, ay, bx, by] = prim.ends;
        if prim.flags & RECTANGLE != 0 {
            let x = a.abs() - ax;
            let y = b.abs() - ay;
            return Some(if x <= 0 && y <= 0 {
                x.max(y)
            } else {
                length(x.max(0), y.max(0))
            });
        }
        let (ex, ey) = (bx - ax, by - ay);
        let (px, py) = (a - ax, b - ay);
        let long = ex * ex + ey * ey;
        let t = if long == 0 {
            0
        } else {
            let dot = (px * ex + py * ey).clamp(0, long);
            if long < 32_768 {
                dot * 32_768 / long
            } else {
                (dot / (long >> 15)).min(32_768)
            }
        };
        Some(length(px - ((ex * t) >> 15), py - ((ey * t) >> 15)) - prim.radius)
    }

    /// How much of `prim` a point `d` outside it takes, Q15.
    fn weight(prim: &Prim, d: i32) -> i32 {
        if d <= 0 {
            return 32_768;
        }
        if d >= prim.border {
            return 0;
        }
        let t = (d as u32 * 32_768) / prim.border as u32;
        let t2 = (t * t) >> 15;
        32_768 - ((t2 * (3 * 32_768 - 2 * t)) >> 15) as i32
    }

    /// `prim`'s height (mm) at `p`: a flat one rises from the planet as the
    /// planet falls away from it.
    fn target(prim: &Prim, p: IVec3) -> i32 {
        if prim.flags & FLAT == 0 {
            return prim.target;
        }
        let d = p.wrapping_sub(prim.middle);
        let drop = |x: i32| {
            mul_shr_signed(
                x,
                mul_shr_signed(x, prim.drop as i32, prim.drop_shift),
                30,
            )
        };
        let units = drop(d.x) + drop(d.y) + drop(d.z);
        prim.target.wrapping_add(units.wrapping_mul(25) / 2)
    }

    /// The natural `height` (mm) of the column at domain point `p` with the
    /// stamps laid over it.
    fn height(&self, p: IVec3, mut height: i32) -> i32 {
        let (mut stamp, mut weight, mut target) = (u32::MAX, 0, 0);
        let lay = |height: &mut i32, weight: i32, target: i32| {
            if weight > 0 {
                *height = height.wrapping_add(mul_shr_signed(
                    target.wrapping_sub(*height),
                    weight,
                    15,
                ));
            }
        };
        self.around(p, |prim| {
            if prim.stamp != stamp {
                lay(&mut height, weight, target);
                (stamp, weight) = (prim.stamp, 0);
            }
            let Some(d) = Self::distance(prim, p) else {
                return;
            };
            let here = Self::weight(prim, d);
            if here > weight {
                weight = here;
                target = Self::target(prim, p);
            }
        });
        lay(&mut height, weight, target);
        height
    }

    /// The point of the domain's surface under volume point `p`.
    fn below(&self, p: IVec3) -> IVec3 {
        if self.plane {
            return IVec3::new(p.x, 0, p.z);
        }
        let up = unit_q30(p);
        IVec3::new(
            mul_shr_signed(up.x, self.radius, 30),
            mul_shr_signed(up.y, self.radius, 30),
            mul_shr_signed(up.z, self.radius, 30),
        )
    }

    /// The top material of the last stamp over volume point `p`, `depth` base
    /// cells under the ground.
    fn material(&self, p: IVec3, depth: i32) -> Option<u32> {
        let q = self.below(p);
        let mut material = None;
        self.around(q, |prim| {
            let id = prim.top & 0xff;
            if id != 0
                && depth < (prim.top >> 16) as i32
                && Self::distance(prim, q).is_some_and(|d| d <= 0)
            {
                material = Some(id);
            }
        });
        material
    }

    /// Whether spawns stay off domain point `p`.
    fn keeps_off(&self, p: IVec3) -> bool {
        let mut off = false;
        self.around(p, |prim| {
            off |=
                prim.flags & KEEPS_OFF != 0 && Self::distance(prim, p).is_some_and(|d| d <= 0);
        });
        off
    }

    /// The index as words after `tables`, with the footer that finds it.
    ///
    /// From its start, in `vec4`s: a head (cell mask, levels, radius, plane),
    /// the cell table (two a slot: the cell and level + 1; first and count of
    /// its list), the lists, the primitives. The footer is (start, magic,
    /// lists' start, primitives' start), both from the index's start.
    fn append(&self, tables: &[u32]) -> Arc<[u32]> {
        let mut words = tables.to_vec();
        words.resize(words.len().next_multiple_of(4), 0);
        let base = words.len() / 4;
        let slots = (self.cells.len() * 2).next_power_of_two().max(2);
        let mut table = vec![[0u32; 8]; slots];
        let mut lists = Vec::new();
        let mut cells: Vec<_> = self.cells.iter().collect();
        cells.sort_by_key(|((c, g), _)| (*g, c.x, c.y, c.z));
        for (&(cell, level), list) in cells {
            let mut at = cell_hash(cell, level) as usize & (slots - 1);
            while table[at][3] != 0 {
                at = (at + 1) & (slots - 1);
            }
            table[at] = [
                cell.x as u32,
                cell.y as u32,
                cell.z as u32,
                level + 1,
                lists.len() as u32,
                list.len() as u32,
                0,
                0,
            ];
            lists.extend_from_slice(list);
        }
        lists.resize(lists.len().next_multiple_of(4), 0);
        words.extend([
            (slots - 1) as u32,
            self.levels,
            self.radius as u32,
            u32::from(self.plane),
        ]);
        words.extend(table.into_iter().flatten());
        let lists_at = 1 + slots * 2;
        let prims_at = lists_at + lists.len() / 4;
        words.extend(lists);
        for prim in &self.prims {
            words.extend(prim.words());
        }
        words.extend([base as u32, MAGIC, lists_at as u32, prims_at as u32]);
        words.into()
    }
}

/// A cell's slot hash (`stamp_cell_hash` in WGSL).
fn cell_hash(cell: IVec3, level: u32) -> u32 {
    crate::noise::hash3(cell.x, cell.y, cell.z, level.wrapping_mul(0x9e37_79b9))
}

/// A generator's field with a world's stamps over it.
#[derive(Clone)]
struct Stamped {
    inner: Arc<dyn TerrainField>,
    grid: Grid,
    index: Arc<Index>,
    bounds: [i32; 24],
    range: (i32, i32),
}

/// `field` with `stamps` laid over it, or `field` itself without any: a world
/// without stamps costs nothing for them.
pub fn stamped(
    field: Arc<dyn TerrainField>,
    grid: &Grid,
    stamps: &Stamps,
) -> Arc<dyn TerrainField> {
    if stamps.is_empty() {
        return field;
    }
    let index = Index::new(grid, &stamps.0);
    let (mut lo, mut hi) = field.height_range();
    let mut bounds = field.bound_margins();
    // How far each stamp moves the ground, sampled where it lies: coarse
    // columns bound finer ones by it.
    for prim in &index.prims {
        let width = 2.0 * f64::from(prim.reach) * DOMAIN_UNIT;
        let level = (width / 4.0 / grid.voxel_size()).max(1.0).log2() as u32;
        let level = level.min(grid.levels() - 1);
        let reach_m = f64::from(prim.reach) * DOMAIN_UNIT;
        let centre = DVec3::from_array(prim.centre.to_array().map(f64::from)) * DOMAIN_UNIT;
        let axis = |a: IVec3| {
            DVec3::from_array(a.to_array().map(f64::from)) / f64::from(1u32 << 30) * reach_m
        };
        let (u, v) = (axis(prim.u), axis(prim.v));
        let far = Index::target(prim, prim.centre + IVec3::splat(0)).max(prim.target);
        let mut target_hi = far;
        let mut moved = 0;
        for at in [DVec3::ZERO, u, -u, v, -v] {
            let (cell, _) = grid.locate(centre + at);
            let column = Column {
                face: cell.face,
                i: cell.i >> level,
                j: cell.j >> level,
                level,
            };
            let p = grid.domain_point(column.face, column.i, column.j, column.level);
            let target = Index::target(prim, p);
            target_hi = target_hi.max(target);
            moved = moved.max(target.saturating_sub(field.height(column)).saturating_abs());
        }
        lo = lo.min(prim.target);
        hi = hi.max(target_hi);
        // The border climbs `moved` over its width, at most 1.5 times as
        // steep in the middle.
        let border = f64::from(prim.border << prim.shift) * DOMAIN_UNIT;
        for (l, bound) in bounds.iter_mut().enumerate().skip(1) {
            let cell = grid.voxel_size() * 2f64.powi(l as i32);
            let rise = f64::from(moved) / f64::from(HEIGHT_ONE);
            let rise = rise.min(rise * 1.5 * cell / border.max(grid.voxel_size()));
            *bound = (*bound).max(field.bound_margins()[l] + (rise / cell).ceil() as i32);
        }
    }
    Arc::new(Stamped {
        inner: field,
        grid: *grid,
        index: Arc::new(index),
        bounds,
        range: (lo, hi),
    })
}

impl Stamped {
    fn point(&self, column: Column) -> IVec3 {
        self.grid
            .domain_point(column.face, column.i, column.j, column.level)
    }
    fn lay(&self, column: Column, height: i32) -> i32 {
        self.index.height(self.point(column), height)
    }
}

/// `wgsl` with the function `name` called `unstamped_name`, for
/// `ground_stamps.wgsl` to define `name` over it.
fn under_stamps(wgsl: &str, name: &str) -> String {
    wgsl.replace(&format!("fn {name}("), &format!("fn unstamped_{name}("))
}

impl TerrainField for Stamped {
    fn height(&self, column: Column) -> i32 {
        self.lay(column, self.inner.height(column))
    }
    fn heights(&self, first: Column, wide: i32, out: &mut Vec<i32>) {
        let from = out.len();
        self.inner.heights(first, wide, out);
        for (column, height) in first.square(wide).zip(&mut out[from..]) {
            *height = self.lay(column, *height);
        }
    }
    fn on_map(&self, column: Column) -> (i32, u32) {
        let (height, surface) = self.inner.on_map(column);
        (self.lay(column, height), surface)
    }
    fn is_made(&self, column: Column) -> bool {
        self.inner.is_made(column)
    }
    fn height_bound(&self, column: Column) -> i32 {
        // A stamp may raise or lower: the natural bound does not serve.
        let p = self.point(column);
        let natural = self.inner.height_bound(column);
        natural.max(self.index.height(p, natural))
    }
    fn ground_material(
        &self,
        p: IVec3,
        surface: u32,
        top_height: i32,
        depth: i32,
        slope: i32,
        layer: i32,
    ) -> u32 {
        self.index.material(p, depth).unwrap_or_else(|| {
            self.inner
                .ground_material(p, surface, top_height, depth, slope, layer)
        })
    }
    fn surface(&self, column: Column, height: i32) -> u32 {
        self.inner.surface(column, height)
    }
    fn climate(&self, p: IVec3, height: i32) -> (i32, i32) {
        self.inner.climate(p, height)
    }
    fn drainage(&self, p: IVec3, level: u32) -> [i32; 4] {
        self.inner.drainage(p, level)
    }
    fn height_range(&self) -> (i32, i32) {
        self.range
    }
    fn bound_margins(&self) -> [i32; 24] {
        self.bounds
    }
    fn volumes(&self) -> Option<&VolumeLayer> {
        self.inner.volumes()
    }
    fn cave_gate(&self, surface: u32, height: i32) -> i32 {
        self.inner.cave_gate(surface, height)
    }
    fn still(&self, column: Column) -> (i32, u32) {
        let (height, surface) = self.inner.still(column);
        (self.lay(column, height), surface)
    }
    fn carry(&self) -> i32 {
        self.inner.carry()
    }
    fn carry_at(&self) -> Option<u64> {
        self.inner.carry_at()
    }
    fn carried(&self, drift: u32) -> Option<Arc<dyn TerrainField>> {
        let inner = self.inner.carried(drift)?;
        Some(Arc::new(Self {
            inner,
            ..self.clone()
        }))
    }
    fn dune_wave(&self) -> f64 {
        self.inner.dune_wave()
    }
    fn dune_wind(&self, p: IVec3) -> DVec3 {
        self.inner.dune_wind(p)
    }
    fn has_dunes(&self, p: IVec3) -> bool {
        self.inner.has_dunes(p)
    }
    fn appearance(&self) -> TerrainAppearance {
        self.inner.appearance()
    }
    fn keeps_spawns_off(&self, p: IVec3) -> bool {
        self.index.keeps_off(p)
    }
    fn program(&self) -> TerrainProgram {
        let inner = self.inner.program();
        debug_assert!(inner.constants.len() <= MAX_CONSTANT_BYTES);
        let wgsl = under_stamps(&inner.wgsl, "terrain_column_nodes");
        let wgsl = under_stamps(&wgsl, "column_ground_material");
        // Callers within the program keep calling the names, now the
        // stamped ones.
        TerrainProgram {
            key: Cow::Owned(format!("{}+stamps", inner.key)),
            wgsl: Cow::Owned(wgsl + include_str!("../shaders/ground_stamps.wgsl")),
            constants: inner.constants,
            tables: self.index.append(&inner.tables),
            regions: inner.regions,
        }
    }
}

#[cfg(test)]
#[path = "ground_stamps_tests.rs"]
mod tests;
