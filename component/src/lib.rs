//! Voxel worlds (`pulsar.voxel`): the component crate of the plugin that
//! owns the voxel terrain.
//!
//! - Components ([`component`]): `VoxelTerrainComponent` and
//!   `VoxelTerrainLayersComponent`, their scripting methods (blocks,
//!   brushes, ground queries, sculpting) and block events.
//! - Ground stamps ([`stamps`]): `VoxelStampComponent`, level ground that
//!   follows its object.
//! - Their runtime ([`runtime`]): one world per terrain, built off the game
//!   thread; the scene subsystem that keeps journals on their ground, skies
//!   on their air ([`sync`]) and publishes the worlds to the renderer
//!   (`helio_pass_voxel_planet::engine::VOXEL_FRAME`).
//! - Asteroid fields ([`asteroids`]): thousands of floating rocks as one
//!   component, drawn (`helio_pass_voxel_planet::bodies::VOXEL_BODIES`), dug
//!   and moved by physics.
//! - What falls when a dig leaves it hanging ([`falling`]), which are bodies
//!   as an asteroid field's rocks are ([`bodies`]).
//! - How the players of a multiplayer game hear what the server dug
//!   ([`online`]).
//! - The materials a terrain extends the built-in ones with ([`materials`])
//!   and what its ground looks like with them (`ground_look`).
//! - Where a terrain is solid, for other plugins ([`solids`]), whether the
//!   ground of a place is made ([`area_ready`]), and how a planet pulls
//!   ([`gravity`]).
//! - File formats: the edit journal (in the component) and its file beside
//!   the level ([`edit_files`]), terrain rule graphs ([`rule_graph`]),
//!   ready-made worlds ([`presets`]).
//! - The plugin's Helio feature ([`render_features`]:
//!   `helio_pass_voxel_planet::VoxelFeature`) and its settings
//!   ([`configure_renderer`], `VOXELS`), and the terrain's
//!   material names for ground-material lists ([`material_name`], foliage's
//!   ground).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`voxel_plugin`) submits the component classes, the feature, its
//! settings, the material names, the scene subsystem, the solids, the gravity,
//! whether an area is ready, the logs players are told of and the frame payload,
//! in one place.

pub mod area_ready;
pub mod asteroids;
pub mod bodies;
pub mod component;
mod component_runtime;
pub mod dunes;
pub mod edit_files;
pub mod falling;
pub mod features;
pub mod gravity;
#[cfg(feature = "gpu")]
mod ground_look;
pub mod materials;
pub mod online;
pub mod others;
pub mod presets;
pub mod records;
pub mod rule_graph;
pub mod runtime;
pub mod sculpt;
pub mod shapes;
pub mod solids;
pub mod stamps;
pub mod sync;
pub mod world;

pub use asteroids::{AsteroidFieldComponent, AsteroidForm, RockEdit};
pub use component::*;
pub use features::*;
// The rows of the scene materials the ground shows (`ground_look`).
#[cfg(feature = "gpu")]
pub use helio_mats::instance::register_columns;
/// The terrain's data formats: brushes, the edit journal and its file.
pub use helio_voxel_data as data;
pub use materials::{VoxelMaterial, VoxelMaterialPath, VoxelMaterialRef};
pub use rule_graph::VoxelRuleGraphPath;
pub use shapes::{VoxelBlockForm, VoxelBlockShape};
pub use stamps::{VoxelStampComponent, VoxelStampPoint, VoxelStampShape};

use helio_voxel_world::terrain::material;

/// A number at random.
fn draw() -> u32 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(0) as u32
}

/// Everyone this program has written edits as ([`write_edits`]).
static AUTHORS: std::sync::Mutex<std::collections::BTreeSet<u32>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Add `edits`, made here, after all others of `journal`
/// ([`data::VoxelEditJournal::write`]).
pub fn write_edits(
    journal: &mut data::VoxelEditJournal,
    edits: impl IntoIterator<Item = data::VoxelBrushEdit>,
) {
    journal.write(edits, draw);
    let mut authors = AUTHORS.lock().unwrap_or_else(|p| p.into_inner());
    authors.extend(journal.writer());
}

/// Whether this program made the edit named `key`, on whichever copy of its
/// journal. On the copy it was made on, [`data::VoxelEditJournal::is_own`]
/// says so too.
pub fn is_made_here(key: data::EditKey) -> bool {
    let authors = AUTHORS.lock().unwrap_or_else(|p| p.into_inner());
    authors.contains(&key.author())
}

/// The voxel feature: the chunk terrain at the G-buffer, its sun, its ray
/// stream tracer, foliage ground and water terrain.
#[cfg(feature = "gpu")]
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_voxel_planet::VoxelFeature)
}

/// The feature's settings from the project's voxel settings.
#[cfg(feature = "gpu")]
pub fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(helio_pass_voxel_planet::VoxelSettings::from_settings(
        &project_settings::resolved(&helio_pass_voxel_planet::settings::VOXELS),
    ))
}

/// A built-in terrain material's name (ids start at 1).
pub fn material_name(id: u32) -> Option<&'static str> {
    let index = (id as usize).checked_sub(1)?;
    material::NAMES.get(index).copied()
}
