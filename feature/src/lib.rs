//! Destructible voxel worlds, drawn: the Helio passes of
//! [`helio_voxel_world`]'s planets and planes. The world's modules are
//! re-exported, so a host names one crate.
//!
//! * `chunks` — chunk trees in an octree (docs/chunk-octree.md): GPU
//!   residency, drawing and lighting of every volume, and the Helio pass.
//! * [`bodies`] — free-form bodies (asteroids, broken-off pieces): drawn and
//!   traced beside the terrain.
//! * `engine` — what hosts publish for the pass (frames, requests) and the
//!   terrain half of the shaders, checked against the CPU field.
//! * `meadow` — the terrain's foliage types.
//! * [`VoxelFeature`] — the node that adds the chunk pass to preset graphs
//!   (with [`VoxelSettings`]); hosts publish their volumes (`engine::VOXEL_FRAME`).

// The render and planner threads must never wait on whoever reads the process's
// output: diagnostics go to the host's logger (`log`), not to stderr.
#![cfg_attr(not(test), deny(clippy::print_stderr))]

// The tests in here share the integration tests' GPU helpers, which name the
// crate as they see it.
#[cfg(test)]
extern crate self as helio_pass_voxel_planet;

pub mod bodies;
pub mod chunks;
pub mod engine;
mod feature;
mod ground;
mod region_makers;
pub use ground::ground_height;
pub mod meadow;
pub mod settings;

pub use feature::{tracer, VoxelFeature, VoxelSettings};

pub use helio_voxel_world::{
    body, edit_store, edit_yield, edits, eye, feature_recipe, features, fingerprint, flora, frame,
    grid, landform, layers, noise, planet, planet_maps, queries, relief, shape, stamp, terrain,
    volume, volumes,
};
pub use helio_voxel_world::{
    BrickCell, Brush, BrushOp, BrushShape, Cell, GeneratorInfo, Grid, Matter, Planet, PlanetRecipe,
    RayHit, Standing, TerrainField, TerrainGenerator, TerrainProgram, TerrainSource,
    VolumeTransform, Volumes, VoxelVolume, Walked,
};
