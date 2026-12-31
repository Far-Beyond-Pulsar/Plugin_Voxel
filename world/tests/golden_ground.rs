//! The ground of a recipe is the same on every machine: a level that names a
//! seed, a saved game and the players of a server all count on it. Each world
//! here is made and looked at in many places, and what is there is held to a
//! number that was written down once.
//!
//! A change that is meant to move the ground changes these numbers; the test
//! prints the new ones. One that differs between two machines is a fault.

use glam::DVec3;
use helio_voxel_world::feature_recipe::FeatureRecipe;
use helio_voxel_world::fingerprint::{fnv64_more, FNV64};
use helio_voxel_world::grid::Shape;
use helio_voxel_world::layers::TerrainLayers;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Cell, Planet, PlanetRecipe, Surface};

struct Hash(u64);

impl Hash {
    fn add(&mut self, value: i64) {
        self.0 = fnv64_more(self.0, &value.to_le_bytes());
    }
}

/// The heights and materials of `planet` all over it.
fn ground(planet: &Planet, places: i64) -> u64 {
    let grid = planet.grid();
    let mut hash = Hash(FNV64);
    let (faces, cells) = (grid.faces(), i64::from(grid.cells()));
    for n in 0..places {
        let face = faces[n as usize % faces.len()];
        // Spread over the face, the first and the last column among them.
        let spread = |step: i64| match n {
            0 => 0,
            1 => (cells - 1) as i32,
            _ => (n * n * step % cells) as i32,
        };
        let (i, j) = (spread(104_729), spread(1_299_709));
        for level in [0, 5, 11.min(grid.levels() - 1)] {
            let height = planet.column_height(face, i >> level, j >> level, level);
            hash.add(i64::from(height));
        }
        let top = planet.generated_top(face, i, j, 0);
        hash.add(i64::from(top));
        for depth in [1, 4, 30, 400] {
            let cell = Cell::new(face, i, j, top - depth);
            hash.add(i64::from(planet.terrain_material(cell)));
            hash.add(i64::from(planet.generated_kind(face, i, j, top - depth, 0)));
        }
    }
    hash.0
}

/// What stands around a point, and how many things that are.
fn growth(planet: &Planet, at: DVec3) -> (u64, usize) {
    const AROUND: i32 = 600;
    let (cell, _) = planet.grid().locate(at);
    let around = |v: i32| [v - AROUND, v + AROUND];
    let standing = format!(
        "{:?}",
        planet.standing(cell.face, around(cell.i), around(cell.j))
    );
    let count = standing.matches("Placement").count();
    (fnv64_more(FNV64, standing.as_bytes()), count)
}

/// The cells that a brush took and gave at `at`, a point of the ground.
fn brushed(planet: &mut Planet, at: DVec3) -> u64 {
    let up = at.normalize_or(DVec3::Y);
    let (middle, _) = planet.grid().locate(at);
    let side = up.any_orthonormal_vector();
    for (op, away) in [(BrushOp::Remove, 0.0), (BrushOp::Add, 1.3)] {
        planet
            .apply(Brush {
                op,
                shape: BrushShape::Sphere,
                center: (at + side * away).to_array(),
                radius: 1.05,
                material: 3,
                height: 0.0,
            })
            .unwrap();
    }
    let mut hash = Hash(FNV64);
    for i in -14..=30 {
        for j in -14..=14 {
            for k in -14..=14 {
                let cell = Cell::new(middle.face, middle.i + i, middle.j + j, middle.k + k);
                hash.add(i64::from(planet.kind(cell)));
            }
        }
    }
    hash.0
}

fn sphere(radius_m: f64, terrain: TerrainLayers, features: FeatureRecipe) -> PlanetRecipe {
    PlanetRecipe {
        radius_m,
        terrain: terrain.source(7),
        features: features.grow(0.1, 7),
        ..Default::default()
    }
}

fn plane(terrain: TerrainLayers, features: FeatureRecipe) -> PlanetRecipe {
    PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 4_000.0,
        ..sphere(1.0, terrain, features)
    }
}

/// The ground of `recipe`, what grows on it and what brushes do to it are the
/// `golden` ones.
fn hold(recipe: PlanetRecipe, golden: [u64; 3]) {
    let is_plane = recipe.shape != Shape::Sphere;
    let mut planet = Planet::new(recipe).unwrap();
    // Where rivers wear the ground, all around a place is made with it.
    let is_worn = planet.recipe().terrain.settings.contains("Rivers");
    let ground = ground(&planet, if is_worn { 6 } else { 240 });
    // The stamps themselves, trunks and leaves.
    let stamps = serde_json::to_string(&planet.recipe().features).unwrap();
    let mut grown = Hash(fnv64_more(FNV64, stamps.as_bytes()));
    let mut edited = Hash(FNV64);
    let mut standing = 0;
    for n in 0..4 {
        // Plain numbers only: this test takes no sine either.
        let way = DVec3::new(f64::from(n % 3) - 0.9, 0.8, f64::from(n) * 0.37 - 1.1);
        let above = if is_plane {
            DVec3::new(
                way.x * 900.0,
                planet.max_terrain_height() + 1.0,
                way.z * 900.0,
            )
        } else {
            way.normalize() * planet.outer_radius()
        };
        let (hash, count) = growth(&planet, above);
        grown.add(hash as i64);
        standing += count;
        let at = planet.surface_point(above, 0.0);
        edited.add(brushed(&mut planet, at) as i64);
    }
    let made = [ground, grown.0, edited.0];
    assert!(standing > 0, "nothing grows where it was looked");
    assert!(made == golden, "it is {made:#018x?}");
}

#[test]
fn earth() {
    let recipe = sphere(300_000.0, TerrainLayers::earth(), FeatureRecipe::earth());
    hold(
        recipe,
        [
            0xcbc0_766b_b510_9c7a,
            0x771f_047e_8ad6_17d1,
            0xc3c4_ca18_320d_4dd4,
        ],
    );
}

#[test]
fn moon() {
    let recipe = sphere(200_000.0, TerrainLayers::moon(), FeatureRecipe::moon());
    hold(
        recipe,
        [
            0xcd98_9990_6f68_95cb,
            0x53ea_7e37_7d84_119d,
            0xca1e_e10c_ee66_6a26,
        ],
    );
}

#[test]
fn islands() {
    let recipe = sphere(60_000.0, TerrainLayers::islands(), FeatureRecipe::islands());
    hold(
        recipe,
        [
            0x7d8d_baff_5977_f2ed,
            0x1a7d_046c_02e0_cce0,
            0xc250_1e42_3feb_76e7,
        ],
    );
}

#[test]
fn smooth_red_desert() {
    let recipe = sphere(
        100_000.0,
        TerrainLayers::red_desert(),
        FeatureRecipe::red_desert(),
    );
    let recipe = PlanetRecipe {
        surface: Surface::Smooth,
        ..recipe
    };
    hold(
        recipe,
        [
            0xe45f_2b1c_0eee_e61e,
            0x28eb_d986_b021_40fb,
            0x88e9_2275_6e24_ae7e,
        ],
    );
}

#[test]
fn volcanic_plane() {
    let recipe = plane(TerrainLayers::volcanic(), FeatureRecipe::volcanic());
    hold(
        recipe,
        [
            0x6663_7949_c913_3ae2,
            0x8a34_03bf_5740_7245,
            0x787b_b99d_7d1f_7c36,
        ],
    );
}

#[test]
fn desert_plane() {
    let recipe = plane(TerrainLayers::desert(), FeatureRecipe::desert());
    hold(
        recipe,
        [
            0x250e_dd93_c6d9_7cee,
            0xcea5_e647_7aa1_9e6a,
            0xed7a_77ac_ff1c_68a3,
        ],
    );
}

#[test]
fn ice_plane() {
    let recipe = plane(TerrainLayers::ice(), FeatureRecipe::ice());
    hold(
        recipe,
        [
            0x096d_f123_06e1_6704,
            0x5cce_ae68_c315_a977,
            0x68cc_7842_2499_7983,
        ],
    );
}
