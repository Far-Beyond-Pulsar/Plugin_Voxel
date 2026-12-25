//! How planets pull, for whatever falls or stands ([`pulsar_gravity`]).

use pulsar_gravity::Well;
use pulsar_scene_model::attachments;
use pulsar_scenedb::World;

use crate::{VoxelTerrainComponent, VoxelWorldShape};

/// The nearest a pull may end, in radii: it fades over the last fifth, and
/// the ground has all of it.
pub(crate) const NEAREST: f64 = 1.5;

/// The scene's enabled planets that pull (`GravityRegistration::wells`).
pub fn wells(world: &World, out: &mut Vec<Well>) {
    for (instance, owner, terrain) in
        attachments::enabled_components::<VoxelTerrainComponent>(world)
    {
        let pulls = terrain.shape == VoxelWorldShape::Sphere && terrain.gravity > 0.0;
        if !terrain.enabled || !pulls {
            continue;
        }
        let Ok((at, scale)) = crate::world::owner_transform(world, instance) else {
            continue;
        };
        let radius = terrain.planet_radius * scale;
        out.push(Well {
            object: owner,
            centre: at.position,
            radius,
            pull: f64::from(terrain.gravity),
            reach: radius * terrain.gravity_reach.max(NEAREST),
        });
    }
}
