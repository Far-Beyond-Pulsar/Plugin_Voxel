//! One shape edit of a voxel world: the destruction and construction every
//! terrain generator understands. Edits are ordered
//! ([`crate::VoxelEditJournal`]): a later one wins where they overlap.
//! Coordinates are metres from the terrain's origin.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoxelBrushShape {
    Sphere,
    /// An axis-aligned cube in the world's own cell axes.
    Cube,
    /// A cube turned so that its top faces `up`, a direction in the
    /// terrain's axes as `helio_voxel_world::edits::encode_up` holds it.
    Tilted {
        up: [i16; 2],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoxelBrushOp {
    /// Carve cells to air.
    Remove,
    /// Fill cells with `material`.
    Add,
    /// Recolour existing solid cells with `material`.
    Paint,
    /// Take away what hangs together with the cell at the centre, if nothing
    /// holds it there. The radius says how far it may reach.
    Fell,
}

/// The largest number a cell's material has.
pub const MAX_MATERIAL: u32 = 255;

/// One journal entry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoxelBrushEdit {
    pub center: [f64; 3],
    pub radius: f64,
    pub shape: VoxelBrushShape,
    pub op: VoxelBrushOp,
    /// Terrain material for `Add` and `Paint` (the generator's material
    /// table), or past [`MAX_MATERIAL`] a name that says what the block is, for
    /// which each world has a number of its own; ignored by `Remove`.
    #[serde(default)]
    pub material: u32,
    /// Cubes, level or tilted: half height along the vertical, metres; 0 is a cube of
    /// `radius`. A flat-topped box (flatten, smooth).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub height: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl VoxelBrushEdit {
    /// The name of the blocks it puts, if it does not give a material's number.
    pub fn block_name(&self) -> Option<u32> {
        let puts = matches!(self.op, VoxelBrushOp::Add | VoxelBrushOp::Paint);
        (puts && self.material > MAX_MATERIAL).then_some(self.material)
    }

    /// Finite centre, positive finite radius.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.height.is_finite() && self.height >= 0.0) {
            return Err("brush height must be finite and non-negative".into());
        }
        if !self.center.iter().all(|v| v.is_finite())
            || !(self.radius.is_finite() && self.radius > 0.0)
        {
            return Err("brush centre and radius must be finite, radius positive".into());
        }
        Ok(())
    }
}
