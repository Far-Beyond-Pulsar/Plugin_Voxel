//! What a tool asks of a terrain before it reads or edits it: whether the
//! world it describes is built ([`world_status`]), and the ground at a point
//! ([`ground_at`]).

use std::sync::Arc;

use glam::DVec3;
use helio_voxel_data::VoxelBrushShape;
use helio_voxel_world::{Matter, Planet, VolumeTransform};
use pulsar_scenedb::{Entity, World};

use crate::VoxelTerrainComponent;
use crate::runtime::{VoxelTerrainRuntime, entity_target};
use crate::sculpt::{VoxelBrushAlign, VoxelBrushRequest, VoxelBrushTool};
use crate::world::{is_generated, material};

/// Whether a terrain's world is built as the terrain describes it now, its
/// newest edits included.
#[derive(Clone)]
pub enum WorldStatus {
    Ready(Arc<Planet>),
    /// It is being built, or waits to be: a scene that is not stepped builds
    /// nothing.
    Building,
    /// It has no world, and none is on its way.
    Failed(String),
}

/// How far the world of terrain instance `entity` is.
pub fn world_status(world: &World, entity: Entity) -> WorldStatus {
    let failed = |why: &str| WorldStatus::Failed(why.into());
    let Some(terrain) = world.get::<VoxelTerrainComponent>(entity) else {
        return failed("the entity has no voxel terrain");
    };
    if !terrain.enabled || !pulsar_scene_model::attachments::is_enabled(world, entity) {
        return failed("the voxel terrain is disabled");
    }
    if !is_generated(terrain) {
        return WorldStatus::Failed(format!(
            "unknown terrain generator {} v{}",
            terrain.generator.id, terrain.generator.version
        ));
    }
    let target = match entity_target(world, entity, terrain) {
        Ok(target) => target,
        Err(error) => return WorldStatus::Failed(error),
    };
    let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
        return WorldStatus::Building;
    };
    if let Some(built) = runtime.shown().filter(|built| built.target == target) {
        return WorldStatus::Ready(built.planet.clone());
    }
    match runtime.failure_of(&target) {
        Some(error) => WorldStatus::Failed(error),
        None => WorldStatus::Building,
    }
}

/// The ground straight below or above a point: the terrain and its edits,
/// without the trees and rocks on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundPoint {
    /// The place on the ground, in the world.
    pub point: DVec3,
    /// The way up there, in the world.
    pub up: DVec3,
    /// The way the ground faces, in the world, measured over
    /// [`SLOPE_REACH_M`] to each side (two blocks where those are larger).
    pub normal: DVec3,
    /// The ground's height over a planet's radius, or over a plane's zero.
    pub height: f64,
    /// How far the point asked about is over the ground (negative: under it).
    pub above: f64,
    /// The number of the ground's block, as `get_block` gives it.
    pub block: u32,
}

/// How far to each side the ground's slope is measured, in metres.
pub const SLOPE_REACH_M: f64 = 1.0;

impl GroundPoint {
    /// How steep the ground is, in degrees: 0 is level.
    pub fn slope_degrees(&self) -> f64 {
        self.normal.angle_between(self.up).to_degrees()
    }
}

/// An error when no ground can be under the world point `point`: it is no place
/// at all, or past the edge of a flat world.
pub fn check_point(
    planet: &Planet,
    transform: &VolumeTransform,
    point: DVec3,
) -> Result<(), String> {
    if !point.is_finite() {
        return Err("a point needs finite coordinates".into());
    }
    let grid = planet.grid();
    if grid.is_plane() {
        let (_, at) = grid.locate(transform.to_local(point));
        let cells = 0.0..f64::from(grid.cells());
        if !at[..2].iter().all(|index| cells.contains(index)) {
            return Err("the point is outside the edge of the world".into());
        }
    }
    Ok(())
}

/// Whether a stamp of `brush` at the world point `point`, made as
/// [`stamp_at`](crate::sculpt::stamp_at) makes it, comes as far down as the
/// ground or what stands on it. It looks at a few places under the brush, so it
/// can miss something thin; under an overhang or in a cave it says yes. A
/// flatten stamp comes to the ground when its level is no farther from it than
/// the brush is tall.
pub fn reaches_ground(
    planet: &Planet,
    transform: &VolumeTransform,
    point: DVec3,
    level: Option<f64>,
    brush: VoxelBrushRequest,
) -> bool {
    let grid = planet.grid();
    let voxel = grid.voxel_size();
    let local = transform.to_local(point);
    let radius = f64::from(brush.radius).max(voxel * 0.5);
    let ground = |at: DVec3| grid.radial(planet.surface_point(at, 0.0));
    match brush.tool {
        VoxelBrushTool::Smooth => return true,
        VoxelBrushTool::Flatten => {
            let level = level.unwrap_or_else(|| grid.radial(local));
            let moved = (ground(local) - level).abs() * f64::from(brush.strength);
            return moved <= radius + voxel;
        }
        VoxelBrushTool::Stamp => {}
    }
    let up = grid.up(local);
    let side = up.any_orthonormal_vector();
    let ahead = up.cross(side);
    let turned = brush.align != VoxelBrushAlign::Level;
    let mut places = vec![(0.0_f64, 0.0_f64)];
    for (a, b) in [(1.0, 0.0), (0.0, 1.0), (0.7, 0.7), (0.7, -0.7)] {
        for far in [0.5, 0.95] {
            places.extend([(a * far, b * far), (-a * far, -b * far)]);
        }
    }
    places.into_iter().any(|(a, b)| {
        let down = match brush.shape {
            VoxelBrushShape::Sphere => (1.0 - a * a - b * b).max(0.0).sqrt(),
            // To the corner of a cube that stands on it.
            _ if turned => 3f64.sqrt(),
            _ => 1.0,
        };
        // A block more: the stamp's middle is that of the point's block.
        let bottom = grid.radial(local) - radius * down - voxel;
        ground(local + (side * a + ahead * b) * radius) >= bottom
    })
}

/// The ground at the world point `point`, on the terrain `planet` that stands
/// at `transform`. It can take a moment where nobody was before, so do not
/// hold the scene for it.
pub fn ground_at(
    planet: &Planet,
    transform: &VolumeTransform,
    point: DVec3,
) -> Result<GroundPoint, String> {
    check_point(planet, transform, point)?;
    let grid = planet.grid();
    let local = transform.to_local(point);
    let ground = planet.surface_point_of(local, 0.0, Matter::Ground);
    let up = grid.up(ground);
    let below = |blocks: f64| grid.locate(ground - up * (blocks * grid.voxel_size())).0;
    // Smooth ground may end a little over its highest solid block.
    let block = [0.5, 1.5, 2.5]
        .map(|blocks| planet.material(below(blocks)) & material::ID)
        .into_iter()
        .find(|block| *block != material::AIR)
        .unwrap_or(material::AIR);
    let normal = crate::sculpt::ground_normal(planet, below(0.5), SLOPE_REACH_M, Matter::Ground);
    Ok(GroundPoint {
        point: transform.to_world(ground),
        up: transform.dir_to_world(up),
        normal: transform.dir_to_world(normal),
        height: grid.height(ground),
        above: grid.radial(local) - grid.radial(ground),
        block,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ground_is_found_from_above_and_from_below() {
        let planet = Planet::new(Default::default()).expect("a planet");
        let place = VolumeTransform::from_position(DVec3::new(50.0, 0.0, -20.0));
        let up = DVec3::new(0.3, 0.9, 0.25).normalize();
        let surface = planet.surface_point_of(up, 0.0, Matter::Ground);
        for over in [30.0, -30.0] {
            let asked = place.to_world(surface + up * over);
            let ground = ground_at(&planet, &place, asked).expect("ground");
            assert!((ground.above - over).abs() < 1.0e-3, "{ground:?}");
            assert!(ground.point.distance(place.to_world(surface)) < 1.0e-3);
            assert!((0.0..90.0).contains(&ground.slope_degrees()));
            assert!(material::is_solid(ground.block), "{ground:?}");
        }
        assert!(ground_at(&planet, &place, DVec3::NAN).is_err());
    }

    #[test]
    fn a_stamp_high_in_the_air_does_not_reach_the_ground() {
        let planet = Planet::new(Default::default()).expect("a planet");
        let place = VolumeTransform::IDENTITY;
        let up = DVec3::new(0.3, 0.9, 0.25).normalize();
        let ground = planet.surface_point(up, 0.0);
        let reaches = |tool: &str, over: f64, level: Option<f64>| {
            let brush = crate::sculpt::script_brush(tool, "sphere", 4.0, material::STONE);
            let point = ground + up * over;
            reaches_ground(&planet, &place, point, level, brush.unwrap())
        };
        assert!(reaches("dig", 0.0, None) && reaches("dig", 3.0, None));
        assert!(reaches("dig", -50.0, None), "it is in the ground");
        assert!(!reaches("dig", 500.0, None));
        let height = planet.grid().radial(ground);
        assert!(reaches("flatten", 500.0, Some(height + 3.0)));
        assert!(!reaches("flatten", 0.0, Some(height + 50.0)));
        assert!(reaches("smooth", 500.0, None), "it starts from the ground");
    }
}
