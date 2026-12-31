//! Voxel worlds in the level editor, which the plugin's root crate registers
//! through the level editor's extension points (`ui_level_editor::extend`):
//! - the **Voxel Sculpt** tool mode ([`sculpt`]): strokes through the
//!   terrain component's `sculpt` method on the render thread, each stroke
//!   one undo step ([`journal`]) once its last samples landed (an
//!   interaction the editor polls and finishes before undo);
//! - the **Terrain** tool mode ([`terrain`]): a ready-made world in one
//!   click ([`add_world`], one undoable command) and the level's terrains;
//! - what a level save does first ([`save`]): the new edits go to the
//!   terrains' files beside the level;
//! - choosing a terrain's generator attaches its settings
//!   (`voxel_component::world::ensure_generator_settings`, the component's
//!   method);
//! - framing a voxel world over its ground, and picking it by that ground;
//! - an assistant's tools ([`ai_tools`]): the same strokes and commands at
//!   given places, and the ground there.

pub mod add_world;
pub mod ai_tools;
pub mod journal;
pub mod save;
pub mod sculpt;
pub mod state;
pub mod terrain;

use engine_backend::scene::pick::{PickRay, PickShape, RayTest};
use glam::DVec3;
use helio_voxel_world::planet::{Matter, Planet};
use helio_voxel_world::volume::{VolumeTransform, bounding_radius};
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;
use ui_level_editor::{LevelEditorState, ToolMode, ToolModeId};

/// The Voxel Sculpt mode's id.
pub const SCULPT_MODE: ToolModeId = ToolModeId("voxel_sculpt");
/// The Terrain mode's id.
pub const TERRAIN_MODE: ToolModeId = ToolModeId("terrain");

/// A new Voxel Sculpt mode (its tool mode registration's factory).
pub fn sculpt_mode() -> Box<dyn ToolMode> {
    Box::new(sculpt::VoxelSculptMode)
}

/// A new Terrain mode (its tool mode registration's factory).
pub fn terrain_mode() -> Box<dyn ToolMode> {
    Box::new(terrain::TerrainMode)
}

/// Whether a sculpt stroke is still waiting for its last samples (the
/// editor finishes it before undo).
pub fn stroke_in_progress(state: &LevelEditorState) -> bool {
    state::in_progress(state).is_some()
}

/// Finishes the stroke in progress as one undo step (`force`: without
/// waiting for its last samples).
pub fn finish_stroke(state: &mut LevelEditorState, force: bool) {
    state::VoxelStroke::finish(state, force);
}

/// What a level save does first: the new edits go to the terrains' files
/// beside the level ([`save`]).
pub fn before_save(scene: &engine_backend::scene::SharedScene, level: &std::path::Path) {
    save::write_edits(scene, level);
}

/// The terrain's class, whose `generator` property [`generator_changed`]
/// follows.
pub const TERRAIN_CLASS: &str = "VoxelTerrainComponent";

/// Choosing a terrain's generator attaches its settings
/// (`voxel_component::world::ensure_generator_settings`).
pub fn generator_changed(world: &mut World, owner: Entity, instance: Entity) {
    if let Err(error) = voxel_component::world::ensure_generator_settings(world, owner, instance) {
        tracing::warn!("{error}");
    }
}

/// The enabled voxel terrains of `object` whose worlds are built, where they
/// are.
fn shown_terrains(
    world: &World,
    object: Entity,
) -> impl Iterator<Item = (Arc<Planet>, VolumeTransform)> + '_ {
    engine_backend::scene::attachments::enabled_components_of::<
        voxel_component::VoxelTerrainComponent,
    >(world, object)
    .into_iter()
    .filter_map(move |(terrain, _)| {
        let planet = voxel_component::world::terrain_world(world, terrain).ok()?;
        let place = voxel_component::world::terrain_transform(world, terrain).ok()?;
        Some((planet, place))
    })
}

/// How far a world without an end is picked.
const ENDLESS: f64 = 1.0e6;

/// The box around an object's voxel terrains, in its local space: only the
/// broad phase of a pick, [`terrain_hit`] says what of it is ground.
pub fn terrain_shape(world: &World, object: Entity) -> Option<PickShape> {
    let radius = shown_terrains(world, object)
        .map(|(planet, _)| bounding_radius(&planet).unwrap_or(ENDLESS))
        .max_by(f64::total_cmp)?;
    // A world is made at its object's scale, which the shape is without.
    let scale = engine_backend::scene::hierarchy_transform::world_transform_of(world, object)?
        .scale[0]
        .abs();
    let half = glam::Vec3::splat(radius as f32 / scale);
    Some(PickShape::Custom {
        min: -half,
        max: half,
    })
}

/// Where a ray meets the ground of an object's voxel terrains. Cast in f64:
/// a planet's ground is half a metre coarse in f32. Off the frame: a first
/// ray over forest nobody was near makes its trees.
pub fn terrain_hit(world: &World, object: Entity, ray: &PickRay) -> Option<RayTest> {
    let terrains: Vec<_> = shown_terrains(world, object).collect();
    if terrains.is_empty() {
        return None;
    }
    let (origin, direction) = (ray.world_origin, ray.world_direction);
    Some(RayTest::Deferred(Box::new(move || {
        terrains
            .iter()
            .filter_map(|(planet, place)| {
                let (from, along) = (place.to_local(origin), place.dir_to_local(direction));
                let reach = match bounding_radius(planet) {
                    Some(radius) => from.length() + radius,
                    None => ENDLESS,
                };
                planet.long_ray(from, along, reach, Matter::All)
            })
            .map(|hit| hit.distance as f32)
            .min_by(f32::total_cmp)
    })))
}

/// Frames an object's first enabled voxel terrain over its ground, by day for
/// an eye that comes from elsewhere (`None` when the object holds none).
pub fn frame_terrain(
    world: &World,
    object: Entity,
    eye: DVec3,
    forward: DVec3,
) -> Option<Result<(DVec3, DVec3), String>> {
    let terrain = engine_backend::scene::attachments::enabled_components_of::<
        voxel_component::VoxelTerrainComponent,
    >(world, object)
    .first()
    .map(|(instance, _)| *instance)?;
    let transform = match voxel_component::world::terrain_transform(world, terrain) {
        Ok(t) => t,
        Err(error) => return Some(Err(error)),
    };
    let sun = voxel_component::runtime::scene_sun(world).map(|sun| sun.as_dvec3().normalize());
    Some(
        voxel_component::world::terrain_world(world, terrain)
            .map(|planet| {
                voxel_component::world::frame_view_in(&planet, transform, eye, forward, 30.0, sun)
            })
            .map_err(|error| error.to_string()),
    )
}
