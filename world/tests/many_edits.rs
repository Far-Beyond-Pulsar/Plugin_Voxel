//! A world with a hundred thousand edits builds in the time a level takes
//! to load: `cargo test --test many_edits -- --ignored --nocapture`.
use glam::DVec3;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Planet, PlanetRecipe};
use std::time::Instant;

/// A thousand strokes of a hundred stamps, a quarter radius apart.
#[test]
#[ignore]
fn a_hundred_thousand_edits_build() {
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let ground = planet.surface_point(up, 0.0);
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let brushes: Vec<Brush> = (0..100_000u32)
        .map(|k| {
            let (stroke, stamp) = (k / 100, k % 100);
            let at = |m: u32| f64::from(stroke.wrapping_mul(m) >> 8) / f64::from(1 << 24) - 0.5;
            let radius = 0.5 + f64::from(stroke % 8) * 0.25;
            let along = f64::from(stamp) * radius * 0.25;
            let (x, y) = (at(2_654_435_761) * 4000.0, at(3_266_489_917) * 4000.0);
            Brush {
                center: (ground + side * (x + along) + fwd * y).to_array(),
                radius,
                shape: BrushShape::Sphere,
                op: if stroke % 3 == 0 {
                    BrushOp::Add
                } else {
                    BrushOp::Remove
                },
                material: 3,
                height: 0.0,
            }
        })
        .collect();
    let started = Instant::now();
    planet.apply_all(&brushes).unwrap();
    eprintln!(
        "MANYEDITS {:.2} s, {} bricks",
        started.elapsed().as_secs_f64(),
        planet.edits().baked.brick_counts().iter().sum::<usize>()
    );
    assert_eq!(planet.edits().len(), brushes.len());
}

/// A list of edits applied at once leaves the cells they leave one by one,
/// at every level, small and large brushes mixed.
#[test]
fn a_list_of_edits_bakes_as_its_edits_do() {
    let base = Planet::new(PlanetRecipe::default()).unwrap();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let ground = base.surface_point(up, 0.0);
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let brushes: Vec<Brush> = (0..2600u32)
        .map(|k| {
            let at = |m: u32| (f64::from(k.wrapping_mul(m) >> 8) / f64::from(1 << 24) - 0.5) * 24.0;
            let (x, y, z) = (at(2_654_435_761), at(1_640_531_527), at(3_266_489_917));
            Brush {
                center: (ground + side * x + fwd * y + up * (z * 0.2)).to_array(),
                radius: if k % 400 == 7 {
                    5.0
                } else {
                    0.1 + f64::from(k % 7) * 0.15
                },
                shape: if k % 5 == 0 {
                    BrushShape::Cube
                } else {
                    BrushShape::Sphere
                },
                op: [BrushOp::Remove, BrushOp::Add, BrushOp::Paint][k as usize % 3],
                material: 1 + k % 5,
                height: 0.0,
            }
        })
        .collect();
    let (mut listed, mut single) = (base.clone(), base);
    listed.apply_all(&brushes).unwrap();
    for brush in &brushes {
        single.apply(*brush).unwrap();
    }
    listed.seal_all().unwrap();
    single.seal_all().unwrap();
    let (a, b) = (listed.edits(), single.edits());
    assert_eq!((a.len(), a.hash()), (b.len(), b.hash()));
    assert_eq!(a.baked_state(), b.baked_state());
    assert_eq!(a.large.len(), b.large.len());
    let bricks = |planet: &Planet| {
        let mut bricks: Vec<_> = planet
            .edits()
            .baked
            .bricks()
            .map(|(key, brick)| (key, brick.unpack().cells))
            .collect();
        bricks.sort_unstable_by_key(|(key, _)| *key);
        bricks
    };
    let (a, b) = (bricks(&listed), bricks(&single));
    assert_eq!(a.len(), b.len());
    let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "of {} bricks", a.len());
}
