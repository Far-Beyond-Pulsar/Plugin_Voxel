//! Renderer-independent voxel data: a voxel world's brush journal (the
//! ordered edits of a level, and the file beside it that keeps them) and the
//! names hosts and renderers share.
//!
//! The SceneDB component owns the journal. No GPU resource or render pass is
//! owned here.

mod base64;
mod brush;
pub mod edit_file;
mod ids;
mod journal;

pub use brush::{MAX_MATERIAL, VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};
pub use edit_file::Filed;
pub use ids::{VOXEL_TERRAIN_GENERATOR, VOXEL_TERRAIN_GENERATOR_VERSION, VOXEL_TERRAIN_RENDERER};
pub use journal::{EditKey, Entries, MAX_ENTRIES_BYTES, VoxelEditJournal};
