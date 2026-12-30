//! Ground the wind moved (`helio_voxel_world::dunes`): the footprints whose
//! dunes came a cell further, made again with what the frame's budget leaves.
//!
//! A level's dunes move in whole cells of its own, so half as many footprints
//! a second are made again at each coarser level: what a storm costs is the
//! finest level's share about twice, wherever the eye is.
use super::*;
use helio_voxel_world::dunes::DuneGround;
use std::collections::VecDeque;

/// Tiles whose dunes are looked up at once: `1 << TILE` footprints a side.
const TILE: u32 = 3;
/// The coarsest level of such tiles: 2 km of 0.1 m cells.
const COARSEST: u32 = 8;
/// Tiles remembered.
const TILES: usize = 4096;

/// The footprints to make again, the longest waiting first.
#[derive(Default)]
pub(super) struct Blown {
    order: VecDeque<Footprint>,
    waits: FxHashSet<Footprint>,
    /// Whether dunes may lie on a tile (`DuneGround::on_tile`).
    tiles: FxHashMap<(u8, u32, i32, i32), bool>,
}

impl Blown {
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.waits.clear();
    }

    /// `fp` waits to be made again, behind those that do.
    pub fn push(&mut self, fp: Footprint) {
        if self.waits.insert(fp) {
            self.order.push_back(fp);
        }
    }

    pub fn pop(&mut self) -> Option<Footprint> {
        let fp = self.order.pop_front()?;
        self.waits.remove(&fp);
        Some(fp)
    }

    /// Whether dunes may lie on `fp`.
    fn holds(&mut self, dunes: &DuneGround, fp: &Footprint) -> bool {
        let up = COARSEST.saturating_sub(fp.level).min(TILE);
        let level = fp.level + up;
        let (x, y) = (fp.cx >> up, fp.cy >> up);
        if self.tiles.len() >= TILES {
            self.tiles.clear();
        }
        *(self.tiles.entry((fp.face, level, x, y)))
            .or_insert_with(|| dunes.on_tile(fp.face, level, CHUNK, [x, y]))
    }
}

impl ChunkWorld {
    /// The dunes of `vol` lie as `planet`'s from now on: what is generated
    /// has them there, and the footprints they moved under wait their turn.
    pub(super) fn follow_dunes(&mut self, vol: &mut volumes::Volume, planet: &Planet) {
        let dunes = planet.dunes();
        let before = std::mem::replace(&mut vol.dunes, dunes);
        let (now, then) = (vol.dunes.constant(), before.constant());
        let Some((at, carry)) = now.filter(|_| now != then) else {
            return;
        };
        self.queue
            .write_buffer(&vol.terrain, at, bytemuck::bytes_of(&carry));
        let moved: Vec<bool> = (0..vol.grid.levels())
            .map(|level| vol.dunes.moved_since(&before, level))
            .collect();
        if !moved.contains(&true) {
            return;
        }
        // Columns kept for no node that is drawn are made when they are asked for.
        let mut kept: Vec<Footprint> = vol.pool.slots.keys().copied().collect();
        kept.retain(|fp| moved[fp.level as usize] && vol.blown.holds(&vol.dunes, fp));
        for fp in kept {
            if !self.footprint_nodes.contains_key(&fp) {
                vol.forget_columns(&fp, self.frame_now);
            }
        }
        // What stands on the ground stands on it where it is now.
        if vol.has_features && moved[0] {
            vol.blocks.forget();
        }
        let eye = vol.last_local_eye.map_or(DVec3::ZERO, |(eye, ..)| eye);
        let mut drawn: Vec<(f64, Footprint)> = Vec::new();
        for (fp, layers) in &self.footprint_nodes {
            if fp.volume == vol.index && moved[fp.level as usize] && vol.blown.holds(&vol.dunes, fp)
            {
                let layer = layers.first().copied().unwrap_or(0);
                let at = [fp.cx, fp.cy, layer]
                    .map(|c| f64::from(c * CHUNK) * f64::from(1u32 << fp.level));
                drawn.push((vol.grid.position(fp.face, at).distance_squared(eye), *fp));
            }
        }
        drawn.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (_, fp) in drawn {
            vol.blown.push(fp);
        }
    }

    /// Makes ground the wind moved again until `full`: each footprint whole,
    /// drawn as it was until it is there.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn queue_blown(
        &mut self,
        vol: &mut volumes::Volume,
        full: impl Fn(&GenBatch) -> bool,
        batch: &mut GenBatch,
        readback: &mut Readback,
        evictions: &mut Vec<u32>,
        stats: &mut UpdateStats,
    ) {
        let mut boxes: FxHashMap<u8, Vec<residency::NodeBox>> = FxHashMap::default();
        for _ in 0..vol.blown.order.len() {
            if full(batch) || stats.out_of_slots {
                break;
            }
            let Some(fp) = vol.blown.pop() else { break };
            let Some(layers) = self.footprint_nodes.get(&fp).cloned() else {
                vol.forget_columns(&fp, self.frame_now);
                continue;
            };
            if !vol.forget_columns(&fp, self.frame_now) {
                // Something of this frame's reads them.
                vol.blown.push(fp);
                continue;
            }
            let regions = vol.footprint_regions.keys(fp);
            let made = self.queue_footprint(
                vol, fp, &layers, &regions, batch, readback, evictions, stats,
            );
            if made == 0 {
                // It waits for its regions or for what stands on it.
                vol.blown.push(fp);
                break;
            }
            stats.blown_footprints += 1;
            vol.stale
                .extend(layers[made..].iter().map(|&cz| fp.node(cz)));
            for &cz in &layers[..made] {
                vol.stale.remove(&fp.node(cz));
            }
            // A layer found empty may hold ground now.
            boxes.entry(fp.face).or_default().push(residency::NodeBox {
                level: fp.level,
                x: [fp.cx, fp.cx],
                y: [fp.cy, fp.cy],
                z: [i32::MIN, i32::MAX],
            });
        }
        for (face, boxes) in boxes {
            (vol.events).push(residency::Event::Edited(face, boxes.into()));
        }
    }
}
