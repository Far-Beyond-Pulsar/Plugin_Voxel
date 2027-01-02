//! A batch of edits (`Planet::apply_all`: a loaded level's, a large stamp)
//! against the same edits made one by one.
use glam::DVec3;
use helio_voxel_world::planet::RECENT_BRUSHES;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Planet, PlanetRecipe};
use std::collections::HashSet;

/// Sealed brushes that undo without rebuilding the world, at least.
const UNDO_KEPT: usize = 2048;

/// A world and its ground, with two directions along it.
fn site() -> (Planet, [DVec3; 4]) {
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let ground = planet.surface_point(up, 0.0);
    let side = up.any_orthonormal_vector();
    (planet, [ground, up, side, up.cross(side)])
}

/// `count` brushes of every kind over each other in 24 m of `ground`, one in
/// `large` too large to bake into base cells.
fn mixed([ground, up, side, fwd]: [DVec3; 4], count: u32, large: u32) -> Vec<Brush> {
    let brush = |k: u32| {
        let at = |m: u32| (f64::from(k.wrapping_mul(m) >> 8) / f64::from(1 << 24) - 0.5) * 24.0;
        let (x, y, z) = (at(2_654_435_761), at(1_640_531_527), at(3_266_489_917));
        Brush {
            center: (ground + side * x + fwd * y + up * (z * 0.2)).to_array(),
            radius: if k % large == 7 {
                5.0
            } else {
                0.1 + f64::from(k % 7) * 0.15
            },
            shape: if k.is_multiple_of(5) {
                BrushShape::Cube
            } else {
                BrushShape::Sphere
            },
            op: [BrushOp::Remove, BrushOp::Add, BrushOp::Paint][k as usize % 3],
            material: 1 + k % 5,
            height: 0.0,
        }
    };
    (0..count).map(brush).collect()
}

/// Both worlds hold the same edits: the history, the large brushes, and with
/// every brush sealed each baked cell of every level.
fn assert_same(a: &Planet, b: &Planet, what: &str) {
    let sealed = |planet: &Planet| {
        let mut planet = planet.clone();
        planet.seal_all().unwrap();
        planet
    };
    let (a, b) = (sealed(a), sealed(b));
    let large = |planet: &Planet| planet.edits().large.brushes().copied().collect::<Vec<_>>();
    assert_eq!(a.edits().baked_state(), b.edits().baked_state(), "{what}");
    assert_eq!(large(&a), large(&b), "{what}");
    assert_eq!(a.inner_radius(), b.inner_radius(), "{what}");
    assert_eq!(a.outer_radius(), b.outer_radius(), "{what}");
    let bricks = |planet: &Planet| {
        let baked = planet.edits().baked.bricks();
        let mut bricks: Vec<_> = baked.map(|(key, b)| (key, b.unpack().cells)).collect();
        bricks.sort_unstable_by_key(|(key, _)| *key);
        bricks
    };
    let (a, b) = (bricks(&a), bricks(&b));
    assert_eq!(a.len(), b.len(), "{what}");
    let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{what}: of {} bricks", a.len());
}

/// Batches of any size leave the cells their edits leave one by one, at every
/// level, small and large brushes mixed, and undo to them too.
#[test]
fn batches_bake_as_their_edits_do() {
    let (base, at) = site();
    let brushes = mixed(at, 3500, 400);
    let (mut batches, mut single) = (base.clone(), base);
    let mut rest = &brushes[..];
    for size in [3, 200, 1, 40, 70, 500, 2600, 86] {
        let (batch, after) = rest.split_at(size);
        let shown = batches.edits().baked_state();
        batches.apply_all(batch).unwrap();
        assert!(batches.edits().baked_changes_since(shown).is_some());
        for brush in batch {
            single.apply(*brush).unwrap();
        }
        assert_same(&batches, &single, &format!("after a batch of {size}"));
        rest = after;
    }
    assert!(rest.is_empty() && !single.edits().large.is_empty());
    for _ in 0..1000 {
        assert_eq!(batches.undo(), single.undo());
    }
    assert_same(&batches, &single, "undone");
}

/// However edits came (one long batch, or many of a frame's), at least the
/// latest [`UNDO_KEPT`] sealed ones undo, not many more are kept, and an undo
/// leaves no more brushes recent than an edit does.
#[test]
fn the_latest_edits_undo_whatever_batches_they_came_in() {
    let (base, at) = site();
    let brushes = mixed(at, 5000, 997);
    let mut before = base.clone();
    let last = brushes.len() - UNDO_KEPT;
    before.apply_all(&brushes[..last]).unwrap();
    for size in [5000, 3000, 900, 300, 17, 1] {
        let mut planet = base.clone();
        for batch in brushes.chunks(size) {
            planet.apply_all(batch).unwrap();
        }
        let edits = planet.edits();
        let kept = edits.undoable() - (edits.len() - edits.sealed_len());
        let most = UNDO_KEPT + RECENT_BRUSHES;
        assert!((UNDO_KEPT..most).contains(&kept), "{size}: {kept}");
        for brush in brushes[last..].iter().rev() {
            let shown = planet.edits().baked_state();
            assert_eq!(planet.undo(), Some(*brush), "{size}");
            let edits = planet.edits();
            assert!(edits.len() - edits.sealed_len() <= RECENT_BRUSHES);
            assert!(edits.baked_changes_since(shown).is_some());
        }
        assert_same(&planet, &before, &format!("batches of {size}"));
    }
}

/// A batch with a brush that cannot be applied leaves the world as it was.
#[test]
fn a_batch_with_a_bad_brush_changes_nothing() {
    let (mut planet, at) = site();
    let mut brushes = mixed(at, 200, 400);
    planet.apply_all(&brushes[..100]).unwrap();
    let before = planet.clone();
    brushes[199].radius = f64::NAN;
    assert!(planet.apply_all(&brushes[100..]).is_err());
    assert_eq!(planet.revision(), before.revision());
    assert_same(&planet, &before, "refused");
}

/// A seal of brushes renderers follow already restates them. What a batch
/// seals of its own is a change of the world, or they would go on drawing the
/// ground without it.
#[test]
fn what_a_batch_seals_of_its_own_changes_the_world() {
    let (base, [ground, _, side, _]) = site();
    // Two metres apart: each in columns of its own.
    let brush = |n: u32| Brush {
        center: (ground + side * (f64::from(n) * 2.0)).to_array(),
        radius: 0.5,
        shape: BrushShape::Sphere,
        op: BrushOp::Add,
        material: 3,
        height: 0.0,
    };
    let brushes: Vec<Brush> = (0..400).map(brush).collect();
    for before in [0, 1, 15, 40, 64] {
        let mut shown = base.clone();
        shown.apply_all(&brushes[..before]).unwrap();
        let state = shown.edits().baked_state();
        let restated = |planet: &Planet| -> HashSet<_> {
            let changes = planet.edits().baked_changes_since(state).unwrap();
            changes.restated.iter().map(|c| c.key).collect()
        };
        let mut own = shown.clone();
        own.seal_all().unwrap();
        let own = restated(&own);
        for size in [1, 48, 49, 64, 65, 70, 80, 81, 300] {
            let mut planet = shown.clone();
            planet.apply_all(&brushes[before..before + size]).unwrap();
            assert_eq!(planet.edits().len(), before + size);
            assert!(
                restated(&planet).is_subset(&own),
                "{size} after {before}: some of the batch only restated"
            );
        }
    }
}
