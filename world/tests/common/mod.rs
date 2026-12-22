//! What the query tests share.

use glam::DVec3;
use helio_voxel_world::{Cell, Matter, Planet};

/// A point 1.7 m over the ground in a forest: 10 cells along its face's `i`
/// and 5 along its `j` from a tree's trunk.
pub fn forest(planet: &Planet) -> DVec3 {
    let grid = planet.grid();
    (0..64)
        .find_map(|t| {
            let a = f64::from(t) * 0.37;
            let dir = DVec3::new(a.cos(), 0.8 + 0.1 * (a * 1.3).sin(), a.sin()).normalize();
            let above = dir * planet.outer_radius();
            let ground = planet.surface_point_of(above, 0.0, Matter::Ground);
            let crown = planet.surface_point_of(above, 0.0, Matter::All).length();
            if crown - ground.length() < 5.0 {
                return None;
            }
            // Its trunk, within a crown's reach.
            let (c, _) = grid.locate(ground);
            let trunk = (-40..40)
                .flat_map(|dj| (-40..40).map(move |di| (c.i + di, c.j + dj)))
                .find(|&(i, j)| {
                    let cell = Cell::new(c.face, i, j, planet.terrain_top(c.face, i, j) + 15);
                    planet.solid_of(cell, Matter::All) && !planet.solid_of(cell, Matter::Ground)
                })?;
            let beside = grid.cell_center(Cell::new(c.face, trunk.0 + 10, trunk.1 + 5, c.k));
            Some(planet.surface_point_of(beside, 1.7, Matter::Ground))
        })
        .expect("a forest")
}
