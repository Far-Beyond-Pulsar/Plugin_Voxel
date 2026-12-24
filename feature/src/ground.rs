//! The height of the voxel terrain's ground, for what is baked from a
//! terrain's heights (water's shoreline map).

use glam::DVec3;

use crate::{Matter, Planet, VolumeTransform};

/// The world height of the ground under `at`, edits included. On a voxel plane
/// this is the exact vertical column. On a sphere it is the radial column
/// through `at`, so `at` should be near the ground; `None` beside the planet.
pub fn ground_height(planet: &Planet, transform: VolumeTransform, at: DVec3) -> Option<f64> {
    let beside = (at.x - transform.position.x).hypot(at.z - transform.position.z);
    if !planet.grid().is_plane() && beside > planet.outer_radius() {
        return None;
    }
    let ground = planet.surface_point_of(transform.to_local(at), 0.0, Matter::Ground);
    Some(transform.to_world(ground).y)
}
