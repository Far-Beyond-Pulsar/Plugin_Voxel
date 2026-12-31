use super::*;
use crate::{Brush, BrushOp, BrushShape, Planet, PlanetRecipe};

fn flat_ground(radius_m: f64, stamps: Vec<GroundStamp>) -> PlanetRecipe {
    let layers = crate::layers::TerrainLayers::flat_at(10.0);
    let mut recipe = PlanetRecipe {
        radius_m,
        voxel_size_m: 0.5,
        stamps: Stamps::new(stamps),
        ..PlanetRecipe::default()
    };
    recipe.terrain.settings = serde_json::to_string(&layers).unwrap();
    recipe
}

/// A stamp on top of a planet of `radius_m` (+Y).
fn stamp(outline: Outline, radius_m: f64) -> GroundStamp {
    GroundStamp {
        place: [0, centimetres(radius_m), 0],
        heading: [32_767, 0, 0],
        outline,
        height: centimetres(30.0),
        border: centimetres(20.0),
        flat: false,
        material: 0,
        thickness: centimetres(1.0),
        keep_off: false,
    }
}

fn pad() -> Outline {
    Outline::Circle {
        radius: centimetres(25.0),
    }
}

/// The height (metres) `east` metres from the top of the planet towards +X.
fn height_at(planet: &Planet, east: f64, south: f64) -> f64 {
    let radius = planet.grid().radius();
    let up = DVec3::new(east, radius, south).normalize();
    let (cell, _) = planet.grid().locate(up * radius);
    f64::from(planet.column_height(cell.face, cell.i, cell.j, 0)) / 1000.0
}

#[test]
fn a_pad_is_level_has_a_border_and_leaves_no_trace_when_moved() {
    let r = 2_000.0;
    let natural = Planet::new(flat_ground(r, Vec::new())).unwrap();
    let with = Planet::new(flat_ground(r, vec![stamp(pad(), r)])).unwrap();
    for (east, south) in [(0.0, 0.0), (24.0, 0.0), (0.0, -24.0), (17.0, 17.0)] {
        assert!((height_at(&with, east, south) - 30.0).abs() < 0.01);
    }
    let half_way = height_at(&with, 35.0, 0.0);
    assert!((half_way - 20.0).abs() < 1.0, "{half_way}");
    for east in [46.0, 100.0, 1_500.0] {
        assert_eq!(height_at(&with, east, 0.0), height_at(&natural, east, 0.0));
    }
    // The other side of the planet is not under it.
    let below = |p: &Planet| {
        let (cell, _) = p.grid().locate(DVec3::new(0.0, -r, 0.0));
        p.column_height(cell.face, cell.i, cell.j, 0)
    };
    assert_eq!(below(&with), below(&natural));
    let mut moved = stamp(pad(), r);
    moved.place = [centimetres(500.0), centimetres(r), 0];
    let moved = Planet::new(flat_ground(r, vec![moved])).unwrap();
    assert_eq!(height_at(&moved, 0.0, 0.0), height_at(&natural, 0.0, 0.0));
}

#[test]
fn a_stamp_survives_a_new_size_of_the_world() {
    // The same place (only its direction counts) on a world twice the size.
    let described = stamp(pad(), 2_000.0);
    let grown = Planet::new(flat_ground(4_000.0, vec![described])).unwrap();
    assert!((height_at(&grown, 0.0, 0.0) - 30.0).abs() < 0.01);
    assert!((height_at(&grown, 24.0, 0.0) - 30.0).abs() < 0.01);
}

#[test]
fn a_road_follows_its_points_in_its_heading() {
    let r = 2_000.0;
    let road = Outline::Path {
        points: vec![
            [0, 0],
            [centimetres(900.0), 0],
            [centimetres(900.0), centimetres(300.0)],
        ],
        width: centimetres(8.0),
    };
    let mut described = stamp(road, r);
    described.border = centimetres(2.0);
    let planet = Planet::new(flat_ground(r, vec![described])).unwrap();
    for (east, south) in [(0.0, 0.0), (450.0, 3.0), (880.0, 0.0)] {
        assert!(
            (height_at(&planet, east, south) - 30.0).abs() < 0.05,
            "{east} {south}"
        );
    }
    assert!((height_at(&planet, 450.0, 10.0) - 10.0).abs() < 0.05);
}

#[test]
fn a_flat_stamp_is_a_plane_and_a_curved_one_follows_the_planet() {
    let r = 2_000.0;
    let big = Outline::Circle {
        radius: centimetres(200.0),
    };
    let curved = Planet::new(flat_ground(r, vec![stamp(big.clone(), r)])).unwrap();
    assert!((height_at(&curved, 150.0, 0.0) - 30.0).abs() < 0.01);
    let mut flat = stamp(big, r);
    flat.flat = true;
    let flat = Planet::new(flat_ground(r, vec![flat])).unwrap();
    // A plane touching 2030 m from the centre, met 150/2000 off its middle.
    let at = height_at(&flat, 150.0, 0.0);
    let plane = 2_030.0 * (1.0f64 + 0.075 * 0.075).sqrt() - 2_000.0;
    assert!((at - plane).abs() < 0.1, "{at}");
}

#[test]
fn a_later_stamp_lies_over_an_earlier_one_with_its_material_and_keeps_spawns_off() {
    let r = 2_000.0;
    let mut low = stamp(
        Outline::Rectangle {
            half: [centimetres(40.0); 2],
        },
        r,
    );
    low.material = crate::terrain::material::BRICK;
    low.keep_off = true;
    let mut high = stamp(pad(), r);
    high.height = centimetres(40.0);
    high.material = crate::terrain::material::COBBLE;
    let planet = Planet::new(flat_ground(r, vec![low, high])).unwrap();
    let top = |east: f64| {
        let radius = planet.grid().radius();
        let up = DVec3::new(east, radius, 0.0).normalize();
        let (mut cell, _) = planet.grid().locate(up * radius);
        cell.k = planet.column_top(cell.face, cell.i, cell.j, 0) - 1;
        (
            planet.terrain_material(cell),
            planet
                .field()
                .keeps_spawns_off(planet.grid().domain_point(cell.face, cell.i, cell.j, 0)),
        )
    };
    assert!((height_at(&planet, 0.0, 0.0) - 40.0).abs() < 0.01);
    assert!(
        (height_at(&planet, 35.0, 0.0) - 30.0).abs() < 0.05 || height_at(&planet, 35.0, 0.0) > 30.0
    );
    assert_eq!(top(0.0), (crate::terrain::material::COBBLE, true));
    assert_eq!(top(35.0).0, crate::terrain::material::BRICK);
    assert!(!top(200.0).1);
}

#[test]
fn a_thousand_stamps_are_looked_up_where_they_lie() {
    let r = 6_371_000.0;
    let stamps: Vec<_> = (0..1_000)
        .map(|n| {
            let mut s = stamp(pad(), r);
            s.place = [centimetres(f64::from(n) * 200.0), centimetres(r), 0];
            s
        })
        .collect();
    let index = Index::new(&flat_ground(r, Vec::new()).grid().unwrap(), &stamps);
    let longest = index.cells.values().map(Vec::len).max().unwrap();
    assert!(longest < 20, "{longest}");
    let planet = Planet::new(flat_ground(r, stamps)).unwrap();
    assert!((height_at(&planet, 200.0 * 999.0, 0.0) - 30.0).abs() < 0.05);
    assert!((height_at(&planet, 100.0, 0.0) - 10.0).abs() < 0.05);
}

#[test]
fn digging_lies_on_a_stamp_and_a_recipe_keeps_its_stamps() {
    let r = 2_000.0;
    let recipe = flat_ground(r, vec![stamp(pad(), r)]);
    let again: PlanetRecipe = serde_json::from_str(&recipe.to_json()).unwrap();
    assert_eq!(again, recipe);
    assert_ne!(
        recipe.fingerprint(),
        flat_ground(r, Vec::new()).fingerprint()
    );
    let mut planet = Planet::new(recipe).unwrap();
    let up = DVec3::Y * (r + 30.0);
    assert!(planet.solid_point(up - DVec3::Y, crate::planet::Matter::Ground));
    let (cell, _) = planet.grid().locate(up - DVec3::Y);
    planet
        .apply(Brush {
            center: planet.grid().cell_center(cell).to_array(),
            radius: 4.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    assert!(!planet.solid_point(up - DVec3::Y, crate::planet::Matter::Ground));
}

/// The CPU cost of a chunk's columns with 0, 10 and 1,000 stamps in the
/// world: `cargo test --release -p helio-voxel-world stamp_cost -- --ignored
/// --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn stamp_cost() {
    let r = 6_371_000.0;
    for (count, spacing) in [(0, 0.0), (10, 60.0), (1_000, 60.0), (1_000, 6.0)] {
        // A square of stamps around the chunks measured.
        let side = f64::from(count).sqrt().ceil().max(1.0) as i32;
        let stamps = (0..count)
            .map(|n| {
                let at = |i: i32| f64::from(i - side / 2) * spacing;
                let mut s = stamp(pad(), r);
                s.place = [
                    centimetres(at(n % side)),
                    centimetres(r),
                    centimetres(at(n / side)),
                ];
                s
            })
            .collect();
        let planet = Planet::new(flat_ground(r, stamps)).unwrap();
        let (cell, _) = planet.grid().locate(DVec3::Y * r);
        let mut heights = Vec::new();
        let chunks = 2_000;
        let started = std::time::Instant::now();
        for n in 0..chunks {
            heights.clear();
            let first = Column {
                face: cell.face,
                i: cell.i + (n % 40) * 32,
                j: cell.j + (n / 40) * 32,
                level: 0,
            };
            planet.field().heights(first, 32, &mut heights);
            std::hint::black_box(&heights);
        }
        let us = started.elapsed().as_secs_f64() * 1e6 / f64::from(chunks);
        println!("{count} stamps {spacing} m apart: {us:.1} us a chunk of 32 x 32 columns");
    }
}

#[test]
fn stamped_ground_still_says_its_biome() {
    let terrain = crate::layers::TerrainLayers::many_biomes().source(7);
    let recipe = |stamps| PlanetRecipe {
        radius_m: 1_000.0,
        terrain: terrain.clone(),
        stamps,
        ..Default::default()
    };
    let plain = Planet::new(recipe(Default::default())).unwrap();
    let stamped = Planet::new(recipe(Stamps::new(vec![stamp(pad(), 1_000.0)]))).unwrap();
    let p = glam::DVec3::new(0.0, 1_000.0, 0.0);
    assert!(plain.biome(p).is_some());
    assert_eq!(stamped.biome(p), plain.biome(p));
}
