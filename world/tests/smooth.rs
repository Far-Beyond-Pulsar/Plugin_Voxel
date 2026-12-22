//! Smooth worlds ([`helio_voxel_world::smooth`]): the surface the samples'
//! distances blend to is the terrain's and the brushes', whatever holds the
//! edits, and every reader finds the same one.
use glam::DVec3;
use helio_voxel_world::queries::{Resident, WorldQueries};
use helio_voxel_world::{
    Brush, BrushOp, BrushShape, Cell, Matter, Planet, PlanetRecipe, RayHit, Surface,
};
use std::sync::Arc;

fn earth() -> Planet {
    Planet::new(PlanetRecipe {
        surface: Surface::Smooth,
        ..Default::default()
    })
    .unwrap()
}

/// Directions spread over the planet.
fn directions(n: usize) -> impl Iterator<Item = DVec3> {
    (0..n).map(move |i| {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let a = i as f64 * 2.399_963;
        let r = (1.0 - y * y).sqrt();
        DVec3::new(r * a.cos(), y, r * a.sin())
    })
}

fn ball(center: DVec3, radius: f64, op: BrushOp) -> Brush {
    Brush {
        center: center.to_array(),
        radius,
        shape: BrushShape::Sphere,
        op,
        material: 5,
        height: 0.0,
    }
}

/// Straight down onto a column's sample, away from caves and cliffs, a ray
/// ends at the column's height: not at the top of a block. (Each direction
/// makes its own region of the relief, some seconds.)
#[test]
fn rays_end_at_the_terrains_height() {
    let p = earth();
    let g = *p.grid();
    let (mut met, mut worst) = (0, 0.0f64);
    for dir in directions(12) {
        let (cell, _) = g.locate(dir * g.radius());
        let v = p.volume_column(cell.face, cell.i, cell.j, 0);
        if !v.is_heightfield() {
            continue;
        }
        let height = f64::from(p.column_height(cell.face, cell.i, cell.j, 0)) / 1000.0;
        let index = [cell.i, cell.j, 0].map(f64::from);
        let at = g.position(cell.face, index).normalize();
        let hit = p
            .raycast_of(at * (g.radius() + height + 30.0), -at, 60.0, Matter::Ground)
            .expect("ground below");
        worst = worst.max((30.0 - hit.distance).abs());
        assert!(hit.normal.dot(at) > 0.0, "{cell:?}: {:?}", hit.normal);
        met += 1;
    }
    eprintln!("SMOOTH GROUND {met} columns, worst {worst:.4} m off the height");
    assert!(met > 3, "{met}");
    assert!(worst < 0.02, "{worst}");
}

/// A dug ball's wall faces its middle, by the ray that meets it and by the
/// point, also by a corner of the planet's cube, where cells are skewed by
/// some 30 degrees; from over the hole the ground is the ball's floor.
#[test]
fn a_dug_balls_wall_faces_its_middle() {
    for dir in [DVec3::new(0.3, 0.9, 0.2), DVec3::new(0.59, 0.58, 0.57)] {
        let mut p = earth();
        let g = *p.grid();
        let dir = dir.normalize();
        let ground = p.surface_point_of(dir, 0.0, Matter::Ground);
        // A pit of the ball's lower half. The brush's own centre: the volume
        // point of the centre's cell.
        let (cell, _) = g.locate(ground);
        let middle = g.position(cell.face, [cell.i, cell.j, cell.k].map(f64::from));
        let radius = 6.0;
        p.apply(ball(middle, radius, BrushOp::Remove)).unwrap();
        let (mut met, mut by_hit, mut worst) = (0, 0.0, 1.0f64);
        for ray in directions(200).filter(|ray| ray.dot(dir) < -0.4) {
            let hit = p
                .raycast_of(middle, ray, 20.0, Matter::Ground)
                .expect("the wall");
            // Where the ball's wall is the ground (not a cave beside it). The
            // volume's points stretch by some 3% over a face.
            if (hit.distance / radius - 1.0).abs() > 0.04 {
                continue;
            }
            let normal = p.smooth_normal_of(middle + ray * hit.distance, Matter::Ground);
            // A hit's is its cell's own, which turns at the cell's sides.
            by_hit += hit.normal.dot(-ray);
            worst = worst.min(normal.dot(-ray));
            met += 1;
        }
        let by_hit = by_hit / f64::from(met);
        eprintln!("SMOOTH NORMALS {dir}: {met} rays, mean cosine by hit {by_hit:.4}, worst by point {worst:.4}");
        assert!(met > 40, "{met}");
        assert!(by_hit > 0.99 && worst > 0.97, "{by_hit} {worst}");

        let eye = g.at_radial(dir, g.radial(ground) + 10.0);
        let height = p.ground_height_of(eye, Matter::Ground);
        assert!(
            (height - 10.0 - radius).abs() < 2.0 * g.voxel_size(),
            "{height} m over the floor"
        );
    }
}

/// A dug ball's wall is its sphere, seen from inside it, whether the brush
/// is recent or sealed, and at the levels it is shown at.
#[test]
fn a_dug_ball_is_round() {
    let mut p = earth();
    let g = *p.grid();
    let dir = DVec3::new(0.3, 0.9, 0.2).normalize();
    let center = p.surface_point_of(dir * p.outer_radius(), -9.0, Matter::Ground);
    let radius = 2.5;
    p.apply(ball(center, radius, BrushOp::Remove)).unwrap();
    let mut sealed = p.clone();
    sealed.seal_all().unwrap();
    let (cell, _) = g.locate(center);
    // The brush's own centre: the volume point of the centre's cell.
    let middle = g.position(cell.face, [cell.i, cell.j, cell.k].map(f64::from));
    for (world, name) in [(&p, "recent"), (&sealed, "sealed")] {
        let mut off = Vec::new();
        for ray in directions(500) {
            let hit = world.raycast(middle, ray, 10.0).expect("a wall");
            off.push((hit.distance - radius).abs());
            assert!(hit.normal.dot(-ray) > 0.95, "{name}: {} {ray}", hit.normal);
        }
        off.sort_by(f64::total_cmp);
        eprintln!(
            "SMOOTH BALL {name}: median {:.4} worst {:.4} m",
            off[250], off[499]
        );
        assert!(off[499] < 0.35 * g.voxel_size(), "{name}: {}", off[499]);
    }
    // Every sample near it alike, from either layer, at every level.
    for level in 0..5 {
        let at = |v: i32| v >> level;
        let reach = (30 >> level) + 3;
        let mut near = 0;
        for k in at(cell.k) - reach..=at(cell.k) + reach {
            for j in at(cell.j) - reach..=at(cell.j) + reach {
                for i in at(cell.i) - reach..=at(cell.i) + reach {
                    let read =
                        |w: &Planet| w.sample_distance(level, cell.face, i, j, k, Matter::All);
                    let ((a, ma), (b, mb)) = (read(&p), read(&sealed));
                    assert_eq!(
                        (a > 0, ma),
                        (b > 0, mb),
                        "level {level} ({i}, {j}, {k}): {a} {b}"
                    );
                    // Halved from the finer level: a unit a level, and under
                    // a cell of the depth an edit keeps.
                    if a.abs() < 60 {
                        assert!((a - b).abs() <= 1 + level as i32, "level {level}: {a} {b}");
                        near += 1;
                    }
                }
            }
        }
        assert!(near > 20, "level {level}: {near} samples near the wall");
    }
}

/// Hundreds of strokes over each other, dug, filled and painted: what the
/// store keeps is what the brushes do one after another.
#[test]
fn sealed_strokes_are_the_strokes() {
    let mut recent = earth();
    let g = *recent.grid();
    let dir = DVec3::new(-0.2, 0.4, 0.9).normalize();
    let ground = recent.surface_point_of(dir * recent.outer_radius(), 0.0, Matter::Ground);
    let side = dir.any_orthonormal_vector();
    let mut sealed = recent.clone();
    for n in 0..48 {
        let a = f64::from(n);
        let at = ground + side * (a * 0.7).sin() * 1.5 + dir * (a * 0.31).cos() * 0.8;
        let op = [
            BrushOp::Remove,
            BrushOp::Add,
            BrushOp::Remove,
            BrushOp::Paint,
        ][n as usize % 4];
        let mut brush = ball(at, 0.35 + 0.1 * f64::from(n % 7), op);
        brush.material = 1 + n % 5;
        if n % 6 == 5 {
            brush.shape = BrushShape::Cube;
        }
        recent.apply(brush).unwrap();
        sealed.apply(brush).unwrap();
        if n % 5 == 4 {
            sealed.seal_all().unwrap();
        }
    }
    sealed.seal_all().unwrap();
    let (c, _) = g.locate(ground);
    let mut near = 0;
    for k in c.k - 32..c.k + 32 {
        for j in c.j - 32..c.j + 32 {
            for i in c.i - 32..c.i + 32 {
                let read = |w: &Planet| w.sample_distance(0, c.face, i, j, k, Matter::All);
                let (a, b) = (read(&recent), read(&sealed));
                assert_eq!(a, b, "({i}, {j}, {k})");
                near += u32::from(a.0.abs() < 100);
            }
        }
    }
    assert!(near > 2000, "{near}");
}

/// Queries over resident bricks answer rays as the world does, before and
/// after an edit.
#[test]
fn query_rays_are_the_worlds() {
    let planet = earth();
    let dir = DVec3::new(0.6, 0.5, -0.4).normalize();
    let eye = planet.surface_point_of(dir * planet.outer_radius(), 2.0, Matter::Ground);
    let dig = ball(eye - dir * 2.5, 1.2, BrushOp::Remove);
    let queries = WorldQueries::new(Arc::new(planet.clone()), 2);
    queries.focus(1, eye, 8.0);
    let check = |world: &Planet, name: &str| {
        let mut hits = 0;
        for ray in directions(300) {
            let wanted = world.raycast_of(eye, ray, 6.0, Matter::All);
            let read = || queries.raycast(eye, ray, 6.0, Matter::All);
            let start = std::time::Instant::now();
            let got = loop {
                if let Resident::Ready(hit) = read() {
                    break hit;
                }
                assert!(start.elapsed().as_secs() < 60, "{name}: pending");
                std::thread::sleep(std::time::Duration::from_millis(2));
            };
            let key = |h: Option<RayHit>| h.map(|h| (h.cell, (h.distance * 1e6).round()));
            assert_eq!(key(got), key(wanted), "{name}: {ray}");
            // The surface, not the samples, is what a point is under.
            if let Some(hit) = wanted {
                for (off, solid) in [(-1e-3, false), (1e-3, true)] {
                    let p = eye + ray * hit.distance - hit.normal * off;
                    assert_eq!(world.solid_point(p, Matter::All), solid, "{name}: {ray}");
                    let read = queries.solid_point(p, Matter::All);
                    assert!(
                        matches!(read, Resident::Pending)
                            || matches!(read, Resident::Ready(s) if s == solid)
                    );
                }
            }
            hits += u32::from(wanted.is_some());
        }
        assert!(hits > 100, "{name}: {hits}");
    };
    check(&planet, "natural");
    let mut edited = planet.clone();
    edited.apply(dig).unwrap();
    queries.edit(&[dig]);
    let start = std::time::Instant::now();
    while queries.editing() > 0 {
        assert!(start.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    check(&edited, "pending edit");
    queries.publish(Arc::new(edited.clone()));
    check(&edited, "published");
}

/// Caves and cliffs carve the same air at a sample whatever level or walk
/// reads it, and their walls lie between samples: rays from inside end off
/// the grid's planes.
#[test]
fn cave_walls_are_smooth() {
    let p = earth();
    let g = *p.grid();
    let v = p.volumes().expect("caves");
    let mut walls = 0;
    'found: for dir in directions(4000) {
        let (cell, _) = g.locate(dir * g.radius());
        let shift = v.region_shift();
        for c in p
            .cave_network(cell.face, cell.i >> shift, cell.j >> shift)
            .iter()
        {
            let at = [c.a[0], c.a[1], c.a[2]].map(|q| q as f64 / 4.0);
            let middle = g.position(cell.face, at);
            let (m, _) = g.locate(middle);
            if p.solid_of(m, Matter::Ground) {
                continue;
            }
            let mut on_grid = 0;
            let mut hits = 0;
            for ray in directions(200) {
                let Some(hit) = p.raycast_of(middle, ray, 60.0, Matter::Ground) else {
                    continue;
                };
                hits += 1;
                let local = g
                    .face_coords(cell.face, middle + ray * hit.distance)
                    .unwrap();
                on_grid += u32::from(local.iter().any(|v| (v - v.round()).abs() < 1e-3));
                let inside = Cell::new(hit.cell.face, hit.cell.i, hit.cell.j, hit.cell.k);
                assert_eq!(inside, hit.cell);
            }
            if hits > 150 {
                assert!(
                    on_grid * 10 < hits,
                    "{on_grid} of {hits} on the grid's planes"
                );
                walls += 1;
                if walls == 5 {
                    break 'found;
                }
            }
        }
    }
    assert_eq!(walls, 5, "five caves met");
}
