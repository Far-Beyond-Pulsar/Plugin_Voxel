//! A world with a hundred thousand edits builds in the time a level takes
//! to load: `cargo bench --bench many_edits`.
use glam::DVec3;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Planet, PlanetRecipe};
use std::time::Instant;

/// A thousand strokes of a hundred stamps, a quarter radius apart.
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

fn main() {
    // `cargo bench` passes `--bench`; `cargo test --all-targets` runs this too, without it.
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    a_hundred_thousand_edits_build();
}
