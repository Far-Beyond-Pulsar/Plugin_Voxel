//! Which terrain regions (`crate::terrain::TerrainRegions`) a footprint's
//! generation reads: a function of the volume's terrain alone, so the planner
//! works it out on its own thread for what it asks for ([`KeyCache`]) and the
//! frame only for the few footprints an edit made urgent.

use super::classify::Footprint;
use super::CHUNK;
use crate::features::{CompiledFeatures, NEAR_LEVELS};
use crate::grid::Grid;
use crate::planet::Planet;
use crate::terrain::Regions;
use crate::volumes::VolumeLayer;
use rustc_hash::FxHashMap;
use std::sync::Arc;

pub type RegionKeys = Arc<[[u32; 2]]>;

/// A volume's footprints' regions.
#[derive(Clone)]
pub struct FootprintRegions {
    grid: Grid,
    /// None: its program reads no regions.
    source: Option<Regions>,
    /// Levels whose features' candidates read the ground at level 0.
    near: [bool; NEAR_LEVELS as usize],
    volumes: Option<VolumeLayer>,
}

impl FootprintRegions {
    pub fn new(planet: &Planet, source: Option<Regions>, features: &CompiledFeatures) -> Self {
        Self {
            grid: *planet.grid(),
            source,
            near: std::array::from_fn(|level| {
                !features.is_empty() && features.near(level as u32) > 0
            }),
            volumes: planet.volumes().cloned(),
        }
    }

    /// The regions footprint `fp`'s generation reads: under it (at level 0
    /// where its features' candidates do), and its cave networks' reference
    /// ground beside it (`tile_caves_main`).
    pub fn keys(&self, fp: Footprint) -> RegionKeys {
        let Some(Regions(source)) = &self.source else {
            return Arc::default();
        };
        let near = self.near.get(fp.level as usize).copied();
        let read = if near == Some(true) { 0 } else { fp.level };
        let span = |c: i32, up: u32| [(c * CHUNK) << up, ((c * CHUNK + CHUNK) << up) - 1];
        let up = fp.level - read;
        let mut keys = Vec::new();
        let (i, j) = (span(fp.cx, up), span(fp.cy, up));
        source.keys(&self.grid, fp.face, read, i, j, &mut keys);
        let ground = self.volumes.as_ref().and_then(|v| {
            let (i, j) = (span(fp.cx, fp.level), span(fp.cy, fp.level));
            let (i, j) = v.ground_columns(fp.level, i, j)?;
            Some((v.reference_level(), i, j))
        });
        if let Some((reference, i, j)) = ground {
            source.keys(&self.grid, fp.face, reference, i, j, &mut keys);
            keys.sort_unstable();
            keys.dedup();
        }
        keys.into()
    }
}

/// Footprints' keys kept at most: what waits is asked for in many plans.
const KEPT: usize = 1 << 16;

/// [`FootprintRegions`] and the keys of the footprints asked for lately.
pub(super) struct KeyCache {
    regions: FootprintRegions,
    kept: FxHashMap<Footprint, RegionKeys>,
}

impl KeyCache {
    pub fn new(regions: FootprintRegions) -> Self {
        Self {
            regions,
            kept: FxHashMap::default(),
        }
    }

    pub fn keys(&mut self, fp: Footprint) -> RegionKeys {
        if self.kept.len() >= KEPT {
            self.kept.clear();
        }
        let regions = &self.regions;
        self.kept
            .entry(fp)
            .or_insert_with(|| regions.keys(fp))
            .clone()
    }
}
