//! Destructible voxel worlds, the data: cube-sphere planets and planes, their
//! terrain, edits and queries. Renderer-independent: the GPU half (residency,
//! drawing, lighting) is `helio-pass-voxel-planet`, which evaluates this
//! crate's field on the GPU through the WGSL mirrors in [`wgsl`].
//!
//! * [`grid`] — equal-angle cube-sphere cells aligned with gravity.
//! * [`terrain`] — pluggable terrain generators, evaluated bit-for-bit
//!   identically on CPU and GPU, built from [`noise`]; [`layers`] is the
//!   built-in one (ordered layer stacks, interpreted by [`landform`]).
//! * [`biomes`] — a terrain's optional table of places in the climate, each
//!   with its own ground and shape (docs/biomes.md).
//! * [`edits`] — ordered brushes with exact integer containment;
//!   [`edit_store`] bakes them into cells, [`edit_yield`] counts what one
//!   changes (gameplay's blocks broken and placed).
//! * [`planet`] — canonical queries, materials and exact ray casts.
//! * [`planet_maps`] — what the terrain knows of its planet as a whole:
//!   drainage, rivers, lakes and climate, baked once per world.
//! * [`features`] — procedural content (trees, rocks, buildings) generated
//!   like the terrain (docs/features.md), from [`stamp`] models; [`flora`]
//!   grows natural ones (trees, shrubs, boulders, craters), and a
//!   [`feature_recipe`] describes a world's (what grows where, in metres)
//!   for any voxel size and seed.
//! * [`ground_stamps`] — level ground with a place, laid over any
//!   generator's.
//! * [`volumes`] — the terrain's volumetric shapes: cave networks and
//!   cliff overhangs (docs/volumes.md).
//! * [`frame`] — the volumes a scene shows and what their owners ask of the
//!   drawn world.
//! * [`volume`] — worlds placed in a scene by f64 transforms, any number
//!   of them, queried by world positions.
//! * [`eye`] — how high an eye is over the ground and how much air is around
//!   it, answered at once where a frame asks.
//! * [`fall`] — what a dig leaves hanging on nothing, found and made a body.
//! * [`body`] — free-form bodies: asteroids and broken-off pieces, a box of
//!   voxels with no ground under it and no up.
pub mod biomes;
pub mod body;
pub mod dunes;
pub mod edit_store;
pub mod edit_yield;
pub mod edits;
mod exact;
pub mod eye;
pub mod fall;
pub mod feature_recipe;
pub mod features;
pub mod fingerprint;
pub mod flora;
pub mod frame;
pub mod grid;
pub mod ground_stamps;
pub mod landform;
pub mod layers;
pub mod noise;
pub mod planet;
pub mod planet_maps;
pub mod queries;
pub mod relief;
mod ridge_envelope;
pub mod shape;
pub mod skin;
mod skyline;
pub mod smooth;
pub mod stamp;
pub mod terrain;
pub mod volume;
pub mod volumes;

pub use edits::{Brush, BrushOp, BrushShape};
pub use grid::{Cell, Grid, Surface};
pub use ground_stamps::{GroundStamp, Outline, Stamps};
pub use planet::{
    BrickCell, ColumnSolids, Matter, Planet, PlanetRecipe, RayHit, Seen, Standing, Walked,
};
pub use terrain::{GeneratorInfo, TerrainField, TerrainGenerator, TerrainProgram, TerrainSource};
pub use volume::{VolumeTransform, Volumes, VoxelVolume};

/// The GPU mirrors of this crate's field, bit for bit: what a renderer
/// composes its terrain program from. Paths are relative to [`DIR`], for
/// hot reloading (`HELIO_SHADER_FROM_DISK`).
pub mod wgsl {
    /// This crate's directory (the mirrors' paths are relative to it).
    /// Empty in a build that must name no folder of its machine
    /// (`helio_core::source_dir!`, which this crate has no dependency for).
    pub const DIR: &str = match option_env!("PULSAR_NO_SOURCE_PATHS") {
        Some(_) => "",
        None => env!("CARGO_MANIFEST_DIR"),
    };
    /// Integer noise ([`crate::noise`]).
    pub const NOISE: &str = include_str!("../shaders/noise.wgsl");
    pub const NOISE_PATH: &str = "shaders/noise.wgsl";
    /// The grid mapping ([`crate::grid`]): `World`.
    pub const WORLD: &str = include_str!("../shaders/world.wgsl");
    /// Smooth ground's distances and ray hits ([`crate::smooth`]).
    pub const SMOOTH: &str = include_str!("../shaders/smooth.wgsl");
    /// The volume layer ([`crate::volumes`], docs/volumes.md).
    pub const VOLUMES: &str = include_str!("../shaders/volumes.wgsl");
}
