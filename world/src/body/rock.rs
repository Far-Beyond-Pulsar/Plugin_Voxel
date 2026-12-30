//! Irregular rocks: asteroids and boulders with no up.
//!
//! A lopsided ellipsoid broken by three octaves of noise, with craters dug
//! into it: dust or bare rock on the outside, rock inside, and lumps of ore.
//! The same recipe makes the same rock on every machine: noise is the
//! terrain's integer noise, and what is done with it only adds, multiplies
//! and takes roots.

use super::{BodyShape, VoxelBody};
use crate::grid::Surface;
use crate::noise::{hash3, noise, NOISE_SLOPE, ONE};
use glam::{DVec3, IVec3};

/// A rock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockRecipe {
    pub seed: u32,
    /// Metres across, about.
    pub size: f64,
    /// Metres of a voxel's side.
    pub voxel: f64,
    /// How far from a smooth ellipsoid it is, 0 to 1.
    pub roughness: f64,
    /// Craters, 0 (none) to 1 (covered).
    pub craters: f64,
    /// What it is made of outside and inside: materials 1 to 127.
    pub surface: u8,
    pub inside: u8,
    /// Ore in it, and about how much of it (0 to 1).
    pub ore: u8,
    pub ore_share: f64,
    /// Blocks, or a smooth surface.
    pub voxels: Surface,
}

/// Units of noise a cell: its lattice is powers of two of them.
const CELL_UNITS: f64 = 16.0;

struct Ball {
    centre: DVec3,
    radius: f64,
}

struct Rock {
    recipe: RockRecipe,
    /// Cells.
    radius: f64,
    axes: DVec3,
    /// Each octave's lattice (`2^shift` units) and height (cells).
    octaves: [(u32, f64); 3],
    craters: Vec<Ball>,
    ore: Vec<Ball>,
    /// Cells of `surface` over `inside`.
    skin: f64,
    /// How fast [`Self::depth`] changes, at most, a cell.
    slope: f64,
}

/// A number from 0 to 1 of a rock: `which` of its `of`th kind.
fn random(seed: u32, of: i32, which: i32) -> f64 {
    f64::from(hash3(of, which, 0x5ca1, seed)) / f64::from(u32::MAX)
}

/// A direction, even over the sphere.
fn direction(seed: u32, of: i32, which: i32) -> DVec3 {
    // The first of a few points of the cube that is in the ball.
    (0..32)
        .map(|n| {
            DVec3::from_array(std::array::from_fn(|a| {
                random(seed, of, which * 128 + n * 3 + a as i32) * 2.0 - 1.0
            }))
        })
        .find(|p| (0.01..1.0).contains(&p.length_squared()))
        .map_or(DVec3::Y, |p| p / p.length_squared().sqrt())
}

impl Rock {
    fn new(recipe: RockRecipe) -> Self {
        let seed = recipe.seed;
        let across = (recipe.size / recipe.voxel).clamp(4.0, 1024.0);
        // Its longest axis is its size.
        let mut axes = DVec3::from_array(std::array::from_fn(|a| {
            0.65 + 0.35 * random(seed, 1, a as i32)
        }));
        axes /= axes.max_element();
        let rough = recipe.roughness.clamp(0.0, 1.0);
        let radius = across * 0.5 / (1.0 + 0.25 * rough);
        let octaves = [(1.0, 0.24), (0.4, 0.16), (0.14, 0.12)].map(|(wave, height)| {
            // The power of two at or under the wavelength.
            let units = (radius * wave * CELL_UNITS).max(2.0) as u32;
            let shift = units.ilog2().min(24);
            let cells = f64::from(1u32 << shift) / CELL_UNITS;
            (shift, height * rough * cells)
        });
        let mut rock = Self {
            recipe,
            radius,
            axes,
            octaves,
            craters: Vec::new(),
            ore: Vec::new(),
            skin: (0.03 * radius).clamp(1.0, 6.0),
            slope: 1.0 / axes.min_element()
                + octaves
                    .iter()
                    .map(|(shift, height)| {
                        let cells = f64::from(1u32 << shift) / CELL_UNITS;
                        f64::from(NOISE_SLOPE) / f64::from(ONE) * height / cells
                    })
                    .sum::<f64>(),
        };
        let craters = (recipe.craters.clamp(0.0, 1.0) * 24.0).round() as i32;
        rock.craters = (0..craters)
            .map(|n| {
                // Many small ones, a few large.
                let share = random(seed, 2, n);
                let size = radius * (0.08 + 0.4 * share * share * share);
                let way = direction(seed, 3, n);
                // Where the bare rock ends that way, and out by most of the
                // ball, so a shallow bowl is left.
                Ball {
                    centre: way * (rock.edge(way) + 0.62 * size),
                    radius: size,
                }
            })
            .collect();
        let ore = (recipe.ore_share.clamp(0.0, 1.0) * 40.0).ceil() as i32;
        let each = (recipe.ore_share.clamp(0.0, 1.0) / f64::from(ore.max(1))).cbrt();
        rock.ore = (0..if recipe.ore == 0 { 0 } else { ore })
            .map(|n| Ball {
                centre: direction(seed, 4, n) * axes * radius * random(seed, 5, n).cbrt() * 0.95,
                radius: radius * each * (0.6 + 0.8 * random(seed, 6, n)),
            })
            .collect();
        rock
    }

    /// How deep in the rock a point is, craters apart (cells; negative: out).
    fn bare(&self, p: DVec3) -> f64 {
        let mut depth = self.radius - (p / self.axes).length_squared().sqrt();
        let at = (p * CELL_UNITS).floor().as_ivec3();
        for (n, (shift, height)) in self.octaves.iter().enumerate() {
            let n = noise(at, *shift, self.recipe.seed ^ (0x9e37 * (n as u32 + 1)));
            depth += height * f64::from(n) / f64::from(ONE);
        }
        depth
    }

    /// How far out the bare rock reaches along `way`.
    fn edge(&self, way: DVec3) -> f64 {
        let (mut inside, mut outside) = (0.0, self.reach());
        for _ in 0..24 {
            let middle = (inside + outside) * 0.5;
            if self.bare(way * middle) > 0.0 {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        inside
    }

    fn depth(&self, p: DVec3) -> f64 {
        let craters = self.craters.iter().map(|c| p.distance(c.centre) - c.radius);
        craters.fold(self.bare(p), f64::min)
    }

    fn reach(&self) -> f64 {
        self.radius + self.octaves.iter().map(|(_, height)| height).sum::<f64>()
    }

    fn material(&self, p: DVec3, depth: f64) -> u8 {
        if depth <= 0.0 {
            0
        } else if self.ore.iter().any(|o| p.distance(o.centre) < o.radius) {
            self.recipe.ore
        } else if depth < self.skin {
            self.recipe.surface
        } else {
            self.recipe.inside
        }
    }
}

impl BodyShape for Rock {
    fn bounds(&self) -> [IVec3; 2] {
        let reach = IVec3::splat(self.reach().ceil() as i32 + 1);
        [-reach, reach]
    }

    fn uniform(&self, lo: IVec3, size: i32) -> Option<u8> {
        let half = f64::from(size) * 0.5;
        let centre = lo.as_dvec3() + half;
        // To the centre of a corner cell.
        let around = (half - 0.5) * 3f64.sqrt();
        let depth = self.depth(centre);
        if depth + around * self.slope <= 0.0 {
            return Some(0);
        }
        if depth - around * self.slope < self.skin {
            return None;
        }
        let near = |o: &Ball| (centre.distance(o.centre) - o.radius).abs() <= around;
        (!self.ore.iter().any(near)).then(|| self.material(centre, depth))
    }

    fn cell(&self, c: IVec3) -> u8 {
        let p = c.as_dvec3() + 0.5;
        self.material(p, self.depth(p))
    }

    fn sample(&self, c: IVec3) -> (f64, u8) {
        let p = c.as_dvec3();
        let depth = self.depth(p);
        let material = self.material(p, depth);
        // The depth grows faster than the distance: where that shows, by how
        // much it does there. Half a cell is a whole step of the noise.
        if depth.abs() > 2.0 * self.slope {
            return (depth, material);
        }
        let slope = DVec3::AXES.map(|axis| (self.depth(p + axis * 0.5) - depth) * 2.0);
        let steep = DVec3::from_array(slope).length();
        (depth / steep.clamp(0.5, self.slope), material)
    }
}

impl VoxelBody {
    /// The rock of a recipe: its largest piece, centred about its origin.
    pub fn rock(recipe: RockRecipe) -> Self {
        let body = Self::new(recipe.voxel, recipe.voxels, &Rock::new(recipe));
        let mut pieces = body.split();
        pieces.swap_remove(0)
    }
}
