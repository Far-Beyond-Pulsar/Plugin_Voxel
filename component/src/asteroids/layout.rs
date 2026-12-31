//! Where the rocks of a field are and what each looks like, from its seed.

use std::collections::HashMap;
use std::f64::consts::TAU;

use glam::{DQuat, DVec3, IVec3};
use helio_voxel_world::Surface;
use helio_voxel_world::body::rock::RockRecipe;

use super::AsteroidForm;

/// The most rocks a field has, and shapes they share.
pub const MAX_ROCKS: u32 = 50_000;
pub const MAX_SHAPES: u32 = 64;
/// The most voxels across a shape: a larger rock has larger ones.
const MAX_ACROSS: f64 = 256.0;
/// Places tried for a rock before the field has no room for it.
const TRIES: usize = 24;
/// Rocks are apart by this share of their sizes at least.
const APART: f64 = 0.6;

/// What a field's rocks are made from.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub form: AsteroidForm,
    /// Metres: of the cluster, or from the ring's centre to its middle.
    pub radius: f64,
    /// The ring's: across it, and from its lower to its upper side.
    pub width: f64,
    pub thickness: f64,
    pub count: u32,
    /// The smallest and the largest rock, metres across.
    pub sizes: [f64; 2],
    pub voxel: f64,
    /// Whether the rocks are blocks or smooth.
    pub voxels: Surface,
    pub seed: u64,
    pub shapes: u32,
    pub roughness: f64,
    pub craters: f64,
    pub surface: u8,
    pub inside: u8,
    pub ore: u8,
    pub ore_share: f64,
    /// Radians a second, the fastest.
    pub tumble: f64,
}

/// A rock as the field starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    /// Of [`Layout::recipes`].
    pub shape: usize,
    /// Of its middle, in the field's frame.
    pub position: DVec3,
    pub rotation: DQuat,
    /// Over the shape's own size.
    pub scale: f64,
    pub spin: DVec3,
}

/// Numbers from a seed (SplitMix64), the same everywhere.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 to 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Even over the sphere.
    fn direction(&mut self) -> DVec3 {
        let y = self.unit() * 2.0 - 1.0;
        let (sin, cos) = (self.unit() * TAU).sin_cos();
        let across = (1.0 - y * y).max(0.0).sqrt();
        DVec3::new(cos * across, y, sin * across)
    }

    /// Even over all turns (Shoemake's).
    fn turn(&mut self) -> DQuat {
        let u = self.unit();
        let (a, b) = ((self.unit() * TAU).sin_cos(), (self.unit() * TAU).sin_cos());
        let (p, q) = ((1.0 - u).sqrt(), u.sqrt());
        DQuat::from_xyzw(p * a.0, p * a.1, q * b.0, q * b.1).normalize()
    }
}

/// The rocks placed so far, by place.
struct Taken {
    cell: f64,
    cells: HashMap<IVec3, Vec<(DVec3, f64)>>,
}

impl Taken {
    fn cell(&self, at: DVec3) -> IVec3 {
        (at / self.cell).floor().as_ivec3()
    }

    /// Whether a rock `size` across has room at `at`. A cell is as long as
    /// the largest two are kept apart, so only its neighbours matter.
    fn room(&self, at: DVec3, size: f64) -> bool {
        let cell = self.cell(at);
        let around = -1..=1;
        !around.clone().any(|x| {
            around.clone().any(|y| {
                around.clone().any(|z| {
                    let near = self.cells.get(&(cell + IVec3::new(x, y, z)));
                    near.into_iter()
                        .flatten()
                        .any(|(there, other)| there.distance(at) < (size + other) * APART)
                })
            })
        })
    }

    fn take(&mut self, at: DVec3, size: f64) {
        let cell = self.cell(at);
        self.cells.entry(cell).or_default().push((at, size));
    }
}

impl Layout {
    /// The size of the rock `share` of the way from the smallest to the
    /// largest: many small ones and a few large.
    fn size(&self, share: f64) -> f64 {
        let [least, most] = self.sizes;
        least * (most / least).powf(share * share)
    }

    /// The shapes its rocks share, small to large.
    pub fn recipes(&self) -> Vec<RockRecipe> {
        let mut random = Random(self.seed ^ 0x005b_a9e5);
        (0..self.shapes)
            .map(|n| {
                let size = self.size((f64::from(n) + 0.5) / f64::from(self.shapes));
                RockRecipe {
                    seed: random.next() as u32,
                    size,
                    voxel: self.voxel.max(size / MAX_ACROSS),
                    roughness: self.roughness,
                    craters: self.craters,
                    surface: self.surface,
                    inside: self.inside,
                    ore: self.ore,
                    ore_share: self.ore_share,
                    voxels: self.voxels,
                }
            })
            .collect()
    }

    fn place(&self, random: &mut Random) -> DVec3 {
        match self.form {
            AsteroidForm::Cluster => random.direction() * self.radius * random.unit().cbrt(),
            AsteroidForm::Ring => {
                let inner = (self.radius - self.width * 0.5).max(0.0);
                let outer = self.radius + self.width * 0.5;
                // Even over the ring's area, thickest in its middle.
                let from = (inner * inner + (outer * outer - inner * inner) * random.unit()).sqrt();
                let height = (random.unit() + random.unit() - 1.0) * 0.5 * self.thickness;
                let (sin, cos) = (random.unit() * TAU).sin_cos();
                DVec3::new(cos * from, height, sin * from)
            }
        }
    }

    /// Every rock: fewer than [`Self::count`] when the field has no room for
    /// them. The first ones stay where they are when the count changes.
    pub fn rocks(&self) -> Vec<Placed> {
        let sizes: Vec<f64> = self.recipes().iter().map(|recipe| recipe.size).collect();
        let mut random = Random(self.seed);
        let mut taken = Taken {
            cell: self.sizes[1] * APART * 2.0,
            cells: HashMap::new(),
        };
        let mut rocks = Vec::with_capacity(self.count as usize);
        for _ in 0..self.count {
            let share = random.unit();
            let size = self.size(share);
            // A shape about as large, so voxels are about as large on all.
            let nearest = (share * sizes.len() as f64) as usize;
            let shape = (nearest + (random.unit() * 3.0) as usize)
                .saturating_sub(1)
                .min(sizes.len() - 1);
            let (rotation, axis) = (random.turn(), random.direction());
            // Large ones turn slowly.
            let speed = self.tumble * (0.25 + 0.75 * random.unit()) * (self.sizes[0] / size).sqrt();
            let position = (0..TRIES)
                .map(|_| self.place(&mut random))
                .find(|at| taken.room(*at, size));
            let Some(position) = position else {
                continue;
            };
            taken.take(position, size);
            rocks.push(Placed {
                shape,
                position,
                rotation,
                scale: size / sizes[shape],
                spin: axis * speed,
            });
        }
        rocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_voxel_world::terrain::material;

    pub fn layout(form: AsteroidForm) -> Layout {
        Layout {
            form,
            radius: 1000.0,
            width: 400.0,
            thickness: 100.0,
            count: 800,
            sizes: [6.0, 60.0],
            voxel: 0.5,
            voxels: Surface::Blocks,
            seed: 7,
            shapes: 12,
            roughness: 0.6,
            craters: 0.4,
            surface: material::REGOLITH as u8,
            inside: material::STONE as u8,
            ore: 0,
            ore_share: 0.0,
            tumble: 0.1,
        }
    }

    #[test]
    fn rocks_are_in_the_field_and_apart() {
        for form in [AsteroidForm::Cluster, AsteroidForm::Ring] {
            let layout = layout(form);
            let shapes = layout.recipes();
            let rocks = layout.rocks();
            assert!(rocks.len() > 780, "{} have room", rocks.len());
            let size = |rock: &Placed| shapes[rock.shape].size * rock.scale;
            for (n, rock) in rocks.iter().enumerate() {
                let at = rock.position;
                match form {
                    AsteroidForm::Cluster => assert!(at.length() <= 1000.0),
                    AsteroidForm::Ring => {
                        let from = at.x.hypot(at.z);
                        assert!((800.0..=1200.0).contains(&from) && at.y.abs() <= 50.0);
                    }
                }
                assert!((5.99..60.01).contains(&size(rock)), "{}", size(rock));
                assert!((0.5..2.0).contains(&rock.scale), "{}", rock.scale);
                assert!(rock.spin.length() <= 0.1);
                for other in &rocks[..n] {
                    let apart = at.distance(other.position);
                    assert!(apart > (size(rock) + size(other)) * 0.5);
                }
            }
            let small = rocks.iter().filter(|rock| size(rock) < 15.0).count();
            assert!(small > rocks.len() / 2, "{small} small ones");
        }
    }

    #[test]
    fn the_same_seed_is_the_same_field_and_more_rocks_move_none() {
        let layout = layout(AsteroidForm::Ring);
        let rocks = layout.rocks();
        assert_eq!(rocks, layout.rocks());
        let fewer = Layout {
            count: 100,
            ..layout.clone()
        };
        assert_eq!(fewer.rocks()[..], rocks[..fewer.rocks().len()]);
        let other = Layout { seed: 8, ..layout };
        assert_ne!(other.rocks(), rocks);
    }

    #[test]
    fn a_field_without_room_has_fewer() {
        let crowded = Layout {
            radius: 60.0,
            ..layout(AsteroidForm::Cluster)
        };
        let n = crowded.rocks().len();
        assert!((1..500).contains(&n), "{n}");
    }
}
