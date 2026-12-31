//! An Earth of the smallest voxels it may have (19 mm, just under 2^29 cells
//! a face): rays, surface tops and digs beside a face's edges and corners are
//! as exact as in an ordinary world.
use glam::DVec3;
use helio_voxel_world::layers::TerrainLayers;
use helio_voxel_world::{Brush, BrushOp, BrushShape, Cell, Planet, PlanetRecipe};

fn world() -> Planet {
    Planet::new(PlanetRecipe {
        voxel_size_m: 0.019,
        // Tops are the ground: no cliff hangs over a column.
        terrain: TerrainLayers::earth().heightfield().source(7),
        ..PlanetRecipe::default()
    })
    .unwrap()
}

/// Columns at a face's middle, corners and beside its edges.
fn places(n: i32) -> [(i32, i32); 6] {
    [
        (n / 2, n / 2),
        (0, 0),
        (n - 1, n - 1),
        (n - 1, n / 3),
        (n / 5, 0),
        (n - 3, n - 40),
    ]
}

#[test]
fn rays_down_meet_the_ground_of_the_largest_grid() {
    let p = world();
    let g = *p.grid();
    assert!(i64::from(g.cells()) * 100 > (1i64 << 29) * 98);
    for face in [1, 2, 4] {
        for (i, j) in places(g.cells()) {
            let top = p.column_top(face, i, j, 0);
            let over = g.cell_center(Cell::new(face, i, j, top + 100));
            let hit = p.raycast(over, -g.up(over), 1_000.0).expect("ground");
            assert_eq!(
                (hit.cell.face, hit.cell.i, hit.cell.j),
                (face, i, j),
                "a ray down a column stays in it"
            );
            assert!(p.solid(hit.cell));
            let height = g.height(over) - hit.distance;
            assert!(
                (height - f64::from(hit.cell.k + 1) * g.voxel_size()).abs() < 1e-4,
                "{hit:?} at {height} m"
            );
        }
    }
}

/// A grazing ray over a face's edge walks from the last cells of one face
/// into the first of the next: it ends in the solid cell its point is in, and
/// a ball dug there opens cells of both faces.
#[test]
fn rays_and_digs_cross_the_largest_grids_edges() {
    let mut p = world();
    let g = *p.grid();
    let n = g.cells();
    for (face, j) in [(0, n / 3), (2, n - 40), (4, n / 2)] {
        let top = p.column_top(face, n - 20, j, 0);
        let eye = g.cell_center(Cell::new(face, n - 20, j, top + 30));
        let up = g.up(eye);
        let over = g.cell_center(Cell::new(face, n - 1, j, top + 30)) - eye;
        let level = (over - up * over.dot(up)).normalize();
        let mut crossed = 0;
        for down in [0.4, 0.6, 0.9] {
            let dir = (level - up * down).normalize();
            let hit = p.raycast(eye, dir, 1_000.0).expect("ground");
            assert!(p.solid(hit.cell), "{hit:?}");
            let inside = g.locate(eye + dir * (hit.distance + 1e-5)).0;
            assert_eq!(inside, hit.cell, "the cell at the ray's end");
            let before = g.locate(eye + dir * (hit.distance - 1e-5)).0;
            assert!(!p.solid(before), "air before it");
            crossed += usize::from(hit.cell.face != face);
        }
        assert!(crossed > 0, "no ray left face {face}");
        // At the edge itself.
        let k = p.column_top(face, n - 1, j, 0);
        let last = Cell::new(face, n - 1, j, k - 3);
        let centre: DVec3 = g.cell_center(last);
        let beside = g
            .locate(
                centre + (g.cell_center(last) - g.cell_center(Cell::new(face, n - 2, j, k - 3))),
            )
            .0;
        assert_ne!(beside.face, face);
        p.apply(Brush {
            center: centre.to_array(),
            // Brushes are balls of the noise domain, whose points on two
            // faces agree to 12 units of 1.25 cm at an edge.
            radius: 0.5,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
        for cell in [last, beside] {
            assert!(!p.solid(cell), "{cell:?} is dug");
        }
        let far = Cell::new(face, n - 60, j, k - 60);
        assert!(p.solid(far), "{far:?} is not");
    }
}
