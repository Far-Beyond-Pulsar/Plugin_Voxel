//! The ground as an eye meets it: how high the eye is over it, and how much
//! air is around it, as exactly as the distance needs.
//!
//! What is far need not be known to a cell, so the ground is read at the
//! coarsest level whose error ([`crate::terrain::TerrainField::bound_margins`])
//! is a small share of the distance. That also keeps a high eye from making
//! ground nobody sees.
//!
//! Where a place's ground is not made yet
//! ([`crate::terrain::TerrainField::is_made`]), reading it can take seconds.
//! A frame's thread takes [`Made::Now`]: the finest made level stands in,
//! and the answer says that a better one waits to be made
//! ([`EyeAnswer::waiting`]), for a worker to ask with [`Made::Wait`].

use crate::grid::Cell;
use crate::planet::{cached, Matter, Planet};
use glam::DVec3;

/// Whether a question may make the ground it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Made {
    /// It is made, however long that takes.
    Wait,
    /// Only made ground is read.
    Now,
}

/// An answer from the ground read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeAnswer {
    pub metres: f64,
    /// Finer ground than was read would answer better, and is not made.
    pub waiting: bool,
}

/// The share of a distance its answer may be off by.
const SHARE: f64 = 1.0 / 16.0;

/// The generated ground's distances measured last, a few eyes' worth. An eye
/// that moved a metre has a metre less air at the least, so until it moved
/// [`SHARE`] of the air measured around it, no ground is read again: far over
/// the ground that is hundreds of columns a question.
#[derive(Debug, Default)]
pub(crate) struct ClearAir {
    /// Where, and how far the ground was from there.
    measured: [Option<(DVec3, f64)>; 4],
    /// The entry the next one replaces.
    next: usize,
}

impl ClearAir {
    /// The air around `eye` at the least, where one measured is near enough.
    fn around(&self, eye: DVec3) -> Option<f64> {
        self.measured
            .iter()
            .flatten()
            .filter_map(|&(at, metres)| {
                let moved = at.distance(eye);
                (moved <= metres * SHARE).then_some(metres - moved)
            })
            .reduce(f64::max)
    }

    fn put(&mut self, eye: DVec3, metres: f64) {
        self.measured[self.next] = Some((eye, metres));
        self.next = (self.next + 1) % self.measured.len();
    }
}

impl Planet {
    /// The level to read ground for an answer off by `error` metres at most.
    fn level_within(&self, error: f64) -> u32 {
        let margins = self.field().bound_margins();
        let levels = self.grid().levels().min(margins.len() as u32);
        (1..levels)
            .rev()
            .find(|&level| {
                let cell = self.grid().voxel_size() * f64::from(1u32 << level);
                f64::from(margins[level as usize]) * cell <= error
            })
            .unwrap_or(0)
    }

    /// Whether level `level`'s ground over base cell `cell` is made.
    fn is_made(&self, cell: Cell, level: u32) -> bool {
        self.field().is_made(crate::terrain::Column {
            face: cell.face,
            i: cell.i >> level,
            j: cell.j >> level,
            level,
        })
    }

    /// `level`, or the finest made level over it, and whether it is another.
    fn made_level(&self, cell: Cell, level: u32, made: Made) -> (u32, bool) {
        let coarsest = self.grid().levels() - 1;
        let mut read = level;
        while made == Made::Now && read < coarsest && !self.is_made(cell, read) {
            read += 1;
        }
        (read, read != level)
    }

    /// The first layer over all the generated heightfield's cells of the
    /// `level` column holding `cell`: exact at level 0.
    fn top_over(&self, cell: Cell, level: u32) -> i32 {
        let top = self.column_top(cell.face, cell.i >> level, cell.j >> level, level);
        if level == 0 {
            return top;
        }
        (top + self.field().bound_margins()[level as usize]) << level
    }

    /// How high `eye` is over the ground of `matter`: exact
    /// ([`Self::ground_height_of`]) near it, off by a sixteenth of itself at
    /// most far over it.
    pub fn eye_height(&self, eye: DVec3, matter: Matter, made: Made) -> EyeAnswer {
        let (cell, _) = self.grid().locate(eye);
        let height = self.grid().height(eye);
        let mut level = self.level_within(f64::INFINITY);
        loop {
            let (read, waiting) = self.made_level(cell, level, made);
            let top = self.column_top(cell.face, cell.i >> read, cell.j >> read, read);
            let metres = height - f64::from(top << read) * self.grid().voxel_size();
            let finer = self.level_within(metres.max(0.0) * SHARE);
            if finer < level && !waiting {
                level = finer;
                continue;
            }
            // Edits, caves and what stands on the ground count up close.
            if level == 0 && !waiting {
                return EyeAnswer {
                    metres: self.ground_height_of(eye, matter),
                    waiting,
                };
            }
            return EyeAnswer { metres, waiting };
        }
    }

    /// How far the nearest solid cell is from `eye`: to the ground under it
    /// and beside it (a cliff, the slope it flies along), to features' most
    /// height over that ground and to additions; 0 under any of them. The
    /// ground beside it is sampled, so this sizes a near plane or a step with
    /// a margin; it does not prove a place empty.
    pub fn eye_clearance(&self, eye: DVec3, made: Made) -> EyeAnswer {
        let above_outer = self.grid().radial(eye) - self.outer_radius();
        if above_outer > 0.0 {
            return EyeAnswer {
                metres: above_outer,
                waiting: false,
            };
        }
        let (cell, _) = self.grid().locate(eye);
        let ground = cached(&self.clear).around(eye);
        let ground = match ground {
            Some(metres) => EyeAnswer {
                metres,
                waiting: false,
            },
            None => {
                let measured = self.ground_clearance(eye, cell, made);
                if !measured.waiting {
                    cached(&self.clear).put(eye, measured.metres);
                }
                measured
            }
        };
        // Additions stand above the generated ground: a near plane a quarter
        // of the height over it clipped a wall built beside the eye.
        EyeAnswer {
            metres: self.addition_clearance(eye, cell, ground.metres),
            ..ground
        }
    }

    /// [`Self::eye_clearance`] of the generated ground alone, measured.
    fn ground_clearance(&self, eye: DVec3, cell: Cell, made: Made) -> EyeAnswer {
        let voxel = self.grid().voxel_size();
        let over = f64::from(self.features_above()) * voxel + self.overhang_height();
        let mut level = self.level_within(f64::INFINITY);
        let ground = loop {
            let (read, waiting) = self.made_level(cell, level, made);
            let ground = f64::from(cell.k - self.top_over(cell, read)) * voxel - over;
            // What the error may hide is not air yet: it decides the level.
            let error = f64::from(self.field().bound_margins()[read as usize] << read) * voxel;
            let finer = self.level_within((ground + error).max(0.0) * SHARE);
            if finer >= level || waiting {
                break EyeAnswer {
                    metres: ground.max(0.0),
                    waiting,
                };
            }
            level = finer;
        };
        self.ground_beside(eye, ground, over, made)
    }

    /// `under`, or less where the ground around `eye` comes nearer than the
    /// ground under it: columns in rings around it, each ring half as wide
    /// again as the last and turned against it, out to the nearest found.
    fn ground_beside(&self, eye: DVec3, under: EyeAnswer, over: f64, made: Made) -> EyeAnswer {
        const DIRECTIONS: u32 = 12;
        let g = self.grid();
        let up = g.up(eye);
        let a = up.any_orthonormal_vector();
        let b = up.cross(a);
        let height = g.height(eye);
        let mut nearest = under;
        let mut distance = 2.0 * g.voxel_size();
        let mut turn = 0.0f64;
        while distance < nearest.metres {
            let level = self.level_within(distance * SHARE);
            for n in 0..DIRECTIONS {
                let angle = turn + f64::from(n) * std::f64::consts::TAU / f64::from(DIRECTIONS);
                let (sin, cos) = angle.sin_cos();
                let at = eye + (a * cos + b * sin) * distance;
                let (cell, _) = g.locate(at);
                if g.is_plane() && !(0..g.cells()).contains(&cell.i.max(cell.j)) {
                    continue;
                }
                let (read, waiting) = self.made_level(cell, level, made);
                nearest.waiting |= waiting;
                // On a planet the ground falls away under the tangent.
                let drop = g.height(at) - height;
                let top = f64::from(self.top_over(cell, read)) * g.voxel_size();
                let below = height + drop - top - over;
                nearest.metres = nearest.metres.min(distance.hypot(below.max(0.0)));
            }
            distance *= 1.5;
            turn += 2.399_963;
        }
        nearest
    }

    /// Whether the exact ground at `eye` is made: what
    /// [`Self::ground_height_of`] and [`Self::solid_point`] read there.
    pub fn is_ground_made(&self, eye: DVec3) -> bool {
        self.is_made(self.grid().locate(eye).0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planet::PlanetRecipe;

    fn earth() -> Planet {
        Planet::new(PlanetRecipe {
            terrain: crate::layers::TerrainLayers::earth().source(7),
            ..Default::default()
        })
        .unwrap()
    }

    /// A frame's question over ground nobody was near makes none, says so,
    /// and gets what a worker's question made. The two then agree.
    #[test]
    fn a_frame_takes_what_is_made() {
        let planet = earth();
        let eye = planet.grid().at_radial(
            DVec3::new(0.3, 0.8, -0.5).normalize(),
            planet.grid().radius() + 300.0,
        );
        // The coarsest ground holds a whole face: the only ground a first
        // question may make.
        let first = planet.eye_height(eye, Matter::Ground, Made::Now);
        let clear = planet.eye_clearance(eye, Made::Now);
        assert!(first.waiting && clear.waiting, "{first:?} {clear:?}");
        assert!(!planet.is_ground_made(eye), "a frame made ground");

        let height = planet.eye_height(eye, Matter::Ground, Made::Wait);
        let air = planet.eye_clearance(eye, Made::Wait);
        assert!(!height.waiting && !air.waiting);
        assert!(clear.metres <= air.metres, "{clear:?} over {air:?}");
        assert_eq!(planet.eye_height(eye, Matter::Ground, Made::Now), height);
        assert_eq!(planet.eye_clearance(eye, Made::Now), air);
    }

    /// A flying eye's questions read the ground now and then, not each time,
    /// and answer no more air than is there: as a fresh world measures it, or
    /// a sixteenth less.
    #[test]
    fn a_flight_s_questions_share_the_air_measured() {
        let planet = earth();
        let up = DVec3::new(0.3, 0.8, -0.5).normalize();
        let along = up.any_orthonormal_vector();
        let start = planet.surface_point_of(up, 460.0, Matter::Ground);
        let mut measured = 0;
        for n in 0..300 {
            let eye = start + along * (f64::from(n) * 0.4);
            let before = cached(&planet.clear).next;
            let air = planet.eye_clearance(eye, Made::Wait).metres;
            measured += i32::from(cached(&planet.clear).next != before);
            if n % 25 == 0 {
                let fresh = planet.ground_clearance(eye, planet.grid().locate(eye).0, Made::Wait);
                // The ground sampled from two places differs by its samples.
                let off = 3.0 * SHARE * fresh.metres;
                assert!(
                    (air - fresh.metres).abs() <= off,
                    "{air} m of air, measured {fresh:?} {n} steps on"
                );
            }
        }
        assert!((1..=20).contains(&measured), "measured {measured} times");
    }

    /// Far over the ground the height is off by a sixteenth at most, and the
    /// air around an eye is never more than the way down.
    #[test]
    fn heights_are_as_exact_as_the_distance_needs() {
        for terrain in [
            crate::layers::TerrainLayers::earth(),
            crate::layers::TerrainLayers::moon(),
        ] {
            let planet = Planet::new(PlanetRecipe {
                radius_m: 1_737_400.0,
                terrain: terrain.source(7),
                ..Default::default()
            })
            .unwrap();
            for n in 0..6 {
                let a = f64::from(n) * 1.1;
                let up = DVec3::new(a.cos(), 0.4, a.sin()).normalize();
                for over in [2.0, 50.0, 900.0, 20_000.0, 3.0e6] {
                    let eye = planet.surface_point_of(up, over, Matter::Ground);
                    let height = planet.eye_height(eye, Matter::Ground, Made::Wait).metres;
                    let most = if over < 10.0 { 0.2 } else { over * SHARE + 0.2 };
                    assert!((height - over).abs() <= most, "{height} m, {over} m up");
                    let air = planet.eye_clearance(eye, Made::Wait).metres;
                    assert!(air <= over + 0.2, "{air} m of air, {over} m up");
                }
            }
        }
    }
}
