//! Stable fingerprints of a world's recipe, grid and sources.

use crate::grid::Grid;
use crate::planet::PlanetRecipe;

/// Stable fingerprint of a recipe (FNV-1a over its canonical JSON).
pub fn recipe_fingerprint(recipe: &PlanetRecipe) -> u64 {
    fnv64(recipe.to_json().as_bytes())
}

/// FNV-1a of `bytes`: the fingerprints of recipes, sources and saved chunks.
pub fn fnv64(bytes: &[u8]) -> u64 {
    fnv64_more(FNV64, bytes)
}

/// [`fnv64`] of no bytes: where a hash made in parts starts.
pub const FNV64: u64 = 0xcbf2_9ce4_8422_2325;

/// `hash` (of the bytes so far) continued over `bytes`: the parts of a run
/// hashed one after another give [`fnv64`] of the run.
pub fn fnv64_more(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Fingerprint of a grid: its form, size and voxel size.
pub fn grid_fingerprint(grid: &Grid) -> u64 {
    let form = format!("{:?}", grid.shape());
    let mut bytes = form.into_bytes();
    for v in [
        grid.radius().to_bits(),
        grid.voxel_size().to_bits(),
        grid.cells() as u64,
    ] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fnv64(&bytes)
}
