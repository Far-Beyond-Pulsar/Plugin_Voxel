//! Dunes of the terrain stack (`LayerKind::Dunes`, `docs/dunes.md`): sand,
//! or snow, that the wind has heaped into waves with a gentle windward side
//! and a slip face at the angle of repose.
//!
//! A dune field is one wave: `r cos(phase)`, `r sin(phase)` summed over the
//! corners of a lattice, each with its own phase, bearing and wavelength.
//! The sum's phase places a column between two crests and its length `r`
//! says how high the dunes stand there, so crests wander, join and end as
//! they do where winds have worked. The profile over the phase is drawn once
//! for the whole sum: crests stay sharp however many corners meet.
//!
//! The wind's work is one number, [`drift`](octave): it turns every corner's
//! phase alike, which moves every crest downwind and leaves the fields where
//! they are. A level sees it in whole cells of its own ([`carried`]), so the
//! ground of a coarse level changes as seldom as it can show.
//!
//! Integer only, mirrored to the bit by `shaders/dunes.wgsl`.
use crate::grid::Grid;
use crate::noise::{fade, hash3, mul16, mul_shr_signed, noise, sin_turns, unit_q30, ONE, Q30};
use crate::terrain::TerrainField;
use glam::{DVec3, IVec3};
use std::sync::Arc;

/// Waves in a lattice spacing.
pub const WAVES: i32 = 2;
/// The mean height of a full field, of its dunes' height (Q16, tested): the
/// dunes stand on ground lowered by it, so a level that shows none of them
/// keeps the height.
pub const MEAN: i32 = 24_600;
/// The dunes of a level are drawn from four of its cells a wave.
pub const RESOLVED_SHIFT: u32 = 6;
/// Sand this deep (mm) makes a column's surface dune sand.
pub const COVERED: i32 = 250;
/// Shortest slip face, of a wave (Q16).
const SHORTEST_SLIP: i32 = 2_048;
/// Most a crest bends, in waves (Q16).
const BEND: i32 = 39_322;
/// Slopes (height units per gradient span, `landform::GRAD_SHIFT`) up to
/// which sand lies as deep as on level ground, and past which none stays:
/// 0.15 and 0.35.
const STEEPEST: i32 = 1_146_880;
const FADE: i32 = 10;

/// How much sand lies where the ground slopes by `slope` (Q16).
pub fn on_slope(slope: i32) -> i32 {
    (STEEPEST - slope.min(STEEPEST)).min(FADE * ONE) / FADE
}

/// How much sand moves where the ground's moisture is `wet`, of a layer
/// whose dunes stop at `wettest` (Q16).
pub fn on_moisture(wet: i32, wettest: i32) -> i32 {
    ((wettest - wet) * 16).clamp(0, ONE)
}

/// How much of the ground's finer shapes shows through `sand` mm of dunes
/// (Q16): under a metre of it, an eighth.
pub fn bare(sand: i32) -> i32 {
    ONE - (sand.min(1 << 10) * 64).clamp(0, ONE / 8 * 7)
}

/// A planet's pole as 10 bits an axis (`LandformConstants::levels[0]`).
pub fn pack_pole(pole: [f64; 3]) -> i32 {
    let v = glam::DVec3::from_array(pole).normalize_or_zero() * 511.0;
    (v.x.round() as i32 & 1023)
        | ((v.y.round() as i32 & 1023) << 10)
        | ((v.z.round() as i32 & 1023) << 20)
}

fn unpack_pole(pole: i32) -> IVec3 {
    IVec3::new(
        ((pole << 22) >> 22) << 21,
        ((pole << 12) >> 22) << 21,
        ((pole << 2) >> 22) << 21,
    )
}

#[inline]
fn cross_q30(a: IVec3, b: IVec3) -> IVec3 {
    IVec3::new(
        mul_shr_signed(a.y, b.z, 30) - mul_shr_signed(a.z, b.y, 30),
        mul_shr_signed(a.z, b.x, 30) - mul_shr_signed(a.x, b.z, 30),
        mul_shr_signed(a.x, b.y, 30) - mul_shr_signed(a.y, b.x, 30),
    )
}

/// The way the wind blows at the vertical `up` and the level direction across
/// it (Q30): `heading` (Q16 turns) from east towards north. A plane's east is
/// +X, its north -Z. Zero at a planet's poles.
pub fn wind(plane: bool, pole: i32, heading: i32, up: IVec3) -> (IVec3, IVec3) {
    let east = if plane {
        IVec3::new(Q30 as i32, 0, 0)
    } else {
        unit_q30(cross_q30(unpack_pole(pole), up))
    };
    let north = cross_q30(up, east);
    let (c, s) = (sin_turns(heading + 16_384), sin_turns(heading));
    let mix = |e: i32, n: i32| mul_shr_signed(e, c, 16) + mul_shr_signed(n, s, 16);
    let wind = IVec3::new(
        mix(east.x, north.x),
        mix(east.y, north.y),
        mix(east.z, north.z),
    );
    (wind, cross_q30(up, wind))
}

/// [`carry`] of ground that shows no waves: its sand lies level.
pub const LEVEL_SAND: i32 = -1;

/// How far the wind carried the dunes (Q16 of their largest wave, which is
/// `1 << (shift - 1)` domain units) and that wave's `shift`, in a word.
pub fn carry(drift: u32, shift: u32) -> i32 {
    ((drift & 0xffff) | (shift << 16)) as i32
}

/// A cell of `level` as a power of two of a 65536th of the largest wave.
fn cell_shift(carry: i32, level: u32) -> u32 {
    (level + 20).saturating_sub((carry >> 16) as u32)
}

/// How far (Q16 of its own waves) a dune octave of `shift` came at `level`:
/// whole cells of the level. Smaller dunes go twice as fast, over the large
/// ones, and are back where they were when those are.
pub fn carried(carry: i32, shift: u32, level: u32) -> i32 {
    let cell = cell_shift(carry, level);
    let whole = ((carry & 0xffff) >> cell) << cell;
    let first = (carry >> 16) as u32;
    if shift < first {
        whole << (first - shift + 1)
    } else {
        whole
    }
}

/// Whether `level` shows other ground after `now` than after `before`: it
/// shows the largest dunes, and they came a cell of its further.
pub fn moves(before: i32, now: i32, level: u32) -> bool {
    let cell = cell_shift(now, level);
    (now >> 16) as u32 >= level + RESOLVED_SHIFT
        && (before & 0xffff) >> cell != (now & 0xffff) >> cell
}

/// Where a world's dunes may lie and how far the wind carried them: what
/// those who hold parts of its ground follow them by.
#[derive(Clone)]
pub struct DuneGround {
    pub(crate) grid: Grid,
    pub(crate) field: Arc<dyn TerrainField>,
}

impl DuneGround {
    /// Whether level `level` of `self` shows other ground than `before`'s,
    /// the same world's.
    pub fn moved_since(&self, before: &Self, level: u32) -> bool {
        let level = level + self.grid.level_offset();
        moves(before.field.carry(), self.field.carry(), level)
    }
    /// Whether dunes may lie on tile `(cx, cy)` of `cells` cells a side of
    /// `level`: false is certain while a tile is far smaller than the
    /// regions of the dunes (a kilometre or two).
    pub fn on_tile(&self, face: u8, level: u32, cells: i32, [cx, cy]: [i32; 2]) -> bool {
        (0..9).any(|n| {
            let at = |c: i32, step: i32| c * cells + step * (cells / 2);
            let (i, j) = (at(cx, n % 3), at(cy, n / 3));
            (self.field).has_dunes(self.grid.domain_point(face, i, j, level))
        })
    }
    /// Metres from one of the largest dunes to the next, after which all lie
    /// as before (0: the world has none).
    pub fn wave(&self) -> f64 {
        self.field.dune_wave()
    }
    /// The way downwind at `place` (metres, in the world's frame). None where
    /// no dunes lie within a kilometre or so.
    pub fn downwind(&self, place: DVec3) -> Option<DVec3> {
        if self.wave() <= 0.0 {
            return None;
        }
        let (cell, _) = self.grid.locate(place);
        let level = 8.min(self.grid.levels() - 1);
        let tile = [cell.i, cell.j].map(|c| (c >> level) / 64);
        self.on_tile(cell.face, level, 64, tile)
            .then(|| self.grid.domain_point(cell.face, cell.i, cell.j, 0))
            .map(|p| self.field.dune_wind(p))
    }
    /// How far they came, as the terrain's program reads it, and where that
    /// lies in its constants (bytes). None where the world has none.
    pub fn constant(&self) -> Option<(u64, i32)> {
        Some((self.field.carry_at()?, self.field.carry()))
    }
}

/// The angle of `(x, y)` (each within [`ONE`]) in Q16 turns, `0..65536`:
/// within 0.0007 turns, without a kink.
fn turns(x: i32, y: i32) -> i32 {
    let (ax, ay) = (x.abs(), y.abs());
    let q = (ax.min(ay) << 14) / ax.max(ay).max(1);
    let mut t = (q >> 1) + ((((q * (16_384 - q)) >> 14) * 2_847) >> 14);
    if ay > ax {
        t = 16_384 - t;
    }
    if x < 0 {
        t = 32_768 - t;
    }
    if y < 0 {
        t = -t;
    }
    t & 0xffff
}

/// One size of dunes at `p`: their height there, of the layer's (Q16).
/// `shift` is the lattice's, `seed` holds the slip face's share of a wave at
/// full height in its low 16 bits, `supply` (Q16) is how much sand lies
/// about: with little, dunes are low and stand apart. `drift` (Q16 waves) is
/// how far the wind has carried them.
pub fn octave(
    shift: u32,
    seed: u32,
    p: IVec3,
    (wind, across): (IVec3, IVec3),
    supply: i32,
    drift: i32,
) -> i32 {
    let s = shift;
    let c = IVec3::new(p.x >> s, p.y >> s, p.z >> s);
    let f = [p.x, p.y, p.z].map(|v| crate::landform::lattice_q16(v, s));
    let w = f.map(fade);
    let dot = |d: IVec3| {
        mul_shr_signed(f[0], d.x, 30)
            + mul_shr_signed(f[1], d.y, 30)
            + mul_shr_signed(f[2], d.z, 30)
    };
    let (along0, aside0) = (dot(wind), dot(across));
    let step = |d: IVec3| IVec3::new(d.x >> 14, d.y >> 14, d.z >> 14);
    let (along_step, aside_step) = (step(wind), step(across));
    let bend = mul16(noise(p, s + 1, seed ^ 0x3C6E_F372), BEND) - drift;
    let mut cos = [0i32; 8];
    let mut sin = [0i32; 8];
    for index in 0..8usize {
        let k = IVec3::new(
            (index & 1) as i32,
            ((index >> 1) & 1) as i32,
            (index >> 2) as i32,
        );
        let corner = c + k;
        let h = hash3(corner.x, corner.y, corner.z, seed);
        let along = along0 - (k * along_step).element_sum();
        let aside = aside0 - (k * aside_step).element_sum();
        // Each corner's waves are up to a fifth longer or shorter than the
        // next one's, and come from up to 14 degrees aside.
        let stretch = ((((h >> 16) & 0xff) as i32 - 128) * 102) >> 7;
        let turn = (h >> 24) as i32 - 128;
        let phase =
            ((along * (256 * WAVES + stretch) + aside * turn) >> 8) + (h & 0xffff) as i32 + bend;
        cos[index] = sin_turns(phase + 16_384);
        sin[index] = sin_turns(phase);
    }
    let (x, y) = (
        crate::landform::trilerp(cos, w),
        crate::landform::trilerp(sin, w),
    );
    let v = unit_q30(IVec3::new(x, y, 0));
    if v == IVec3::ZERO {
        return 0;
    }
    let r = mul_shr_signed(x, v.x, 30) + mul_shr_signed(y, v.y, 30);
    // Eased, so a dune comes out of level ground and not out of a crease.
    let full = fade_in((r + (r >> 2) - (ONE - supply)).clamp(0, ONE));
    // A slip face lies at the angle of repose however high it is.
    let slip = mul16(full, (seed & 0xffff) as i32).max(SHORTEST_SLIP);
    mul16(full, profile(turns(v.x >> 14, v.y >> 14), slip))
}

/// `x^2 (3 - 2x)` in Q16.
fn fade_in(x: i32) -> i32 {
    mul16(mul16(x, x), 3 * ONE - 2 * x)
}

/// A dune's height (Q16) at `t` (Q16) of the way from one foot to the next,
/// downwind, its slip face `slip` long: a rise that steepens and eases
/// towards the brink, then a straight fall that runs out over its last
/// eighth.
fn profile(t: i32, slip: i32) -> i32 {
    let rise = ONE - slip;
    if t < rise {
        let u = (t << 14) / rise;
        ((((u * u) >> 14) * (32_768 - u)) >> 14) << 2
    } else {
        let v = (((ONE - t) << 14) / slip) << 2;
        let v = if v < ONE / 8 {
            (v * v) >> 14
        } else {
            v - ONE / 16
        };
        v + v / 15
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pole_survives_its_packing() {
        for pole in [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [-0.3, -0.8, 0.5]] {
            let want = glam::DVec3::from_array(pole).normalize();
            let got = unpack_pole(pack_pole(pole)).as_dvec3() / f64::from(Q30);
            assert!((want - got).length() < 0.004, "{want} {got}");
        }
    }

    #[test]
    fn angles_are_right_all_the_way_round() {
        for n in 0..4_096 {
            let a = f64::from(n) / 4_096.0;
            let (y, x) = (a * std::f64::consts::TAU).sin_cos();
            let t = turns((x * 65_536.0) as i32, (y * 65_536.0) as i32);
            let off = (f64::from(t) / 65_536.0 - a + 0.5).rem_euclid(1.0) - 0.5;
            assert!(off.abs() < 0.0008, "{a}: {off}");
        }
    }

    /// The wind is level, its sides are square, and east is the way a planet
    /// turns.
    #[test]
    fn the_wind_is_level() {
        let q = |v: IVec3| v.as_dvec3() / f64::from(Q30);
        let pole = pack_pole([0.0, 1.0, 0.0]);
        let up = IVec3::new(Q30 as i32, 0, 0);
        let (w, _) = wind(false, pole, 0, up);
        assert!((q(w) - glam::DVec3::NEG_Z).length() < 0.01, "{}", q(w));
        for heading in [0, 9_000, 40_000] {
            let up = unit_q30(IVec3::new(300, 200, -100));
            let (w, a) = wind(false, pole, heading, up);
            assert!((q(w).length() - 1.0).abs() < 0.01);
            assert!(q(w).dot(q(up)).abs() < 1e-3 && q(w).dot(q(a)).abs() < 1e-3);
        }
    }

    fn field(supply: i32, drift: i32) -> impl Fn(i32, i32) -> i32 {
        // 12 m dunes 102 m apart on a plane, repose 0.6.
        let up = IVec3::new(0, Q30 as i32, 0);
        let wind = wind(true, 0, 0, up);
        move |x, z| {
            octave(
                14,
                0x5EED_0000 | 12_800,
                IVec3::new(x, 900, z),
                wind,
                supply,
                drift,
            )
        }
    }

    #[test]
    fn a_full_field_has_the_mean_its_ground_is_lowered_by() {
        for (supply, share) in [(ONE, 1.0), (ONE / 2, 0.5)] {
            let f = field(supply, 0);
            let (mut sum, mut n) = (0i64, 0i64);
            for a in 0..400 {
                for b in 0..400 {
                    sum += i64::from(f(a * 1_237, b * 1_511));
                    n += 1;
                }
            }
            let mean = sum as f64 / n as f64;
            eprintln!("supply {supply}: mean {mean:.0}");
            assert!((mean - f64::from(MEAN) * share).abs() < 2_500.0, "{mean}");
        }
    }

    /// Going downwind a dune rises gently and falls at the angle of repose:
    /// the falls take a fifth of the way at about 0.6, the rises stay under
    /// 0.45, and no step is higher than the slope makes it.
    #[test]
    fn a_dune_rises_gently_and_slips_at_repose() {
        let f = field(ONE, 0);
        let (mut rising, mut falling) = (Vec::new(), Vec::new());
        for z in 0..60 {
            let mut last = f(0, z * 5_003);
            for x in 1..4_000 {
                let h = f(x * 40, z * 5_003);
                // Rise over run: 12 m of 65536, over 40 units of 12.5 mm.
                let slope = f64::from(h - last) / 65_536.0 * 12.0 / 0.5;
                if slope > 0.001 {
                    rising.push(slope);
                } else if slope < -0.001 {
                    falling.push(-slope);
                }
                last = h;
            }
        }
        rising.sort_by(f64::total_cmp);
        falling.sort_by(f64::total_cmp);
        let at = |v: &[f64], q: f64| v[(v.len() as f64 * q) as usize];
        eprintln!(
            "rising {} median {:.2} 99% {:.2}; falling {} median {:.2} 99% {:.2}",
            rising.len(),
            at(&rising, 0.5),
            at(&rising, 0.99),
            falling.len(),
            at(&falling, 0.5),
            at(&falling, 0.99)
        );
        assert!(at(&rising, 0.5) < 0.25 && at(&rising, 0.99) < 0.45);
        assert!(at(&falling, 0.5) > 0.45 && at(&falling, 0.99) < 1.0);
        assert!(falling.len() * 3 < rising.len());
    }

    /// A level moves by whole cells of its own, a coarse one seldom, and every
    /// size of dunes is back in its place after one large wave.
    #[test]
    fn a_level_follows_the_wind_in_its_own_cells() {
        // Waves of 2^14 units, 205 m: a cell of level 0 is a 2048th of one.
        let (shift, small) = (15, 12);
        for level in 0..6 {
            let steps = (1..=65_536u32)
                .filter(|&d| moves(carry(d - 1, shift), carry(d, shift), level))
                .count();
            assert_eq!(steps, 2_048 >> level);
            for d in (0..65_536u32).step_by(777) {
                let now = carry(d, shift);
                assert!(d as i32 - carried(now, shift, level) < 32 << level);
                assert_eq!(carried(now, small, level), carried(now, shift, level) * 16);
            }
        }
        assert_eq!(carried(carry(65_536, shift), small, 0), 0);
    }

    /// The wind carries every crest downwind and brings the field back after
    /// one wave.
    #[test]
    fn drift_moves_crests_downwind_and_comes_round() {
        let (still, moved) = (field(ONE, 0), field(ONE, 6_554));
        let (mut downwind, mut upwind) = (0i64, 0i64);
        for a in 0..200 {
            for b in 0..50 {
                let (x, z) = (a * 1_237, b * 3_511);
                assert_eq!(still(x, z), field(ONE, 65_536)(x, z));
                // A tenth of a wave of 8192 units.
                downwind += i64::from((moved(x, z) - still(x - 819, z)).abs());
                upwind += i64::from((moved(x, z) - still(x + 819, z)).abs());
            }
        }
        eprintln!("off by {downwind} downwind, {upwind} upwind");
        assert!(downwind * 3 < upwind);
    }
}
