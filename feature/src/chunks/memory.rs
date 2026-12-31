//! What a voxel world's memory goes to, now and at the most it was
//! ([`MemoryStats`]): the pools a view and its edits fill. What a frame
//! needs whatever it shows (a batch's scratch, the screen's targets) is not
//! counted, nor the old buffers of a pool while it is copied into a larger
//! one.

use super::volumes::Volume;
use super::ChunkWorld;

/// Bytes by what they hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUse {
    /// Device memory of the chunk pools: slots, leaves and the chunk table.
    pub chunks: u64,
    /// Device memory of the per-voxel materials.
    pub details: u64,
    /// Device memory of the volumes' footprint pools.
    pub footprints: u64,
    /// Device memory of the volumes' planet maps and terrain regions.
    pub terrain: u64,
    /// Device memory of the edits: brushes and baked bricks.
    pub edits: u64,
    /// Main memory of the edits: the brushes made and the baked bricks.
    /// Copies share it, so the game's own world is not counted again.
    pub edits_cpu: u64,
}

impl MemoryUse {
    /// The device memory together.
    pub fn device(&self) -> u64 {
        self.chunks + self.details + self.footprints + self.terrain + self.edits
    }

    /// The larger of each part.
    fn most(self, o: Self) -> Self {
        Self {
            chunks: self.chunks.max(o.chunks),
            details: self.details.max(o.details),
            footprints: self.footprints.max(o.footprints),
            terrain: self.terrain.max(o.terrain),
            edits: self.edits.max(o.edits),
            edits_cpu: self.edits_cpu.max(o.edits_cpu),
        }
    }
}

/// A world's memory at the last update and at its most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub now: MemoryUse,
    /// The most each part has taken since the world was made (parts peak at
    /// different times, so together they may be more than `peak_device`).
    pub peak: MemoryUse,
    /// The most device memory all parts took at one time.
    pub peak_device: u64,
}

impl MemoryStats {
    pub(super) fn saw(&mut self, now: MemoryUse) {
        self.now = now;
        self.peak = self.peak.most(now);
        self.peak_device = self.peak_device.max(now.device());
    }
}

/// Mebibytes, now and at the most, by part.
impl std::fmt::Display for MemoryStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        write!(
            f,
            "gpu_mib={:.1}/{:.1}",
            mib(self.now.device()),
            mib(self.peak_device)
        )?;
        let (n, p) = (self.now, self.peak);
        for (name, now, peak) in [
            ("chunk", n.chunks, p.chunks),
            ("detail", n.details, p.details),
            ("footprint", n.footprints, p.footprints),
            ("terrain", n.terrain, p.terrain),
            ("edit", n.edits, p.edits),
            ("edit_cpu", n.edits_cpu, p.edits_cpu),
        ] {
            write!(f, " {name}_mib={:.1}/{:.1}", mib(now), mib(peak))?;
        }
        Ok(())
    }
}

fn sizes<const N: usize>(buffers: [&wgpu::Buffer; N]) -> u64 {
    buffers.iter().map(|b| b.size()).sum()
}

impl Volume {
    fn edits_cpu(&self) -> u64 {
        let brushes = self.edit_state.len * std::mem::size_of::<crate::edits::Resolved>();
        let faces = self.edits.faces.len() * std::mem::size_of::<crate::edits::FaceBrush>();
        brushes as u64 + faces as u64 + self.edits.baked.bytes()
    }
}

impl ChunkWorld {
    /// What the pools take, and the most they took.
    pub fn memory(&self) -> MemoryStats {
        self.memory
    }

    pub(super) fn measure_memory(&self) -> MemoryUse {
        let mut used = MemoryUse {
            chunks: sizes([
                &self.chunk_meta,
                &self.mids,
                &self.mid_leaves,
                &self.mid_materials,
                &self.leaves,
                &self.leaf_materials,
                &self.leaf_normals,
                &self.leaf_pages,
                &self.free_pages,
                &self.chunk_keys,
                &self.chunk_table,
                &self.statics,
                &self.draw_list,
                &self.drawn_slots,
                &self.cull_bins,
            ]),
            details: sizes([
                &self.detail_pages,
                &self.detail_cells,
                &self.detail_free,
                &self.slot_details,
            ]),
            ..Default::default()
        };
        for vol in self.volumes.iter().flatten() {
            used.footprints += sizes([
                &vol.tile_data,
                &vol.tile_cave_data,
                &vol.tile_slope_data,
                &vol.tile_placements,
            ]);
            used.terrain += vol.terrain_tables.size() + vol.regions.bytes();
            used.edits += sizes([&vol.brushes, &vol.brick_cache.buffer]);
            used.edits_cpu += vol.edits_cpu();
        }
        used
    }
}
