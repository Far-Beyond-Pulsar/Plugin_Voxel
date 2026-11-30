use crate::edit_store::Brick;
use rustc_hash::FxHashMap;
use wgpu::util::DeviceExt;

/// A uniform brick's table entry flag (`UNIFORM_BRICK` of
/// chunk_generate.wgsl): its cells' one edit in the low 16 bits.
pub(super) const UNIFORM_BRICK: u32 = 0x4000_0000;

/// Bytes a cached brick takes.
pub(super) const BRICK_BYTES: u64 = 1024;

/// Baked bricks on the GPU across batches (`baked_cells`), 256 words a
/// slot: a brick is uploaded once while it stays in use, so regenerating
/// chunks under heavily edited ground costs their tables, not their bricks
/// again (a seal's regenerated chunks sent 5.5 MB of bricks a frame). Keyed
/// by the brick's address; the cache holds the brick, so the address names
/// it while cached. A brick of one edit (a large dig's inside) is its table
/// entry (`UNIFORM_BRICK`), no slot. Slots not used this frame are reused
/// least recently used first once `limit` are taken (the buffer grows to
/// them, and past them when one frame wants more).
pub(super) struct BrickCache {
    pub(super) entries: FxHashMap<usize, (u32, std::sync::Arc<Brick>, u64)>,
    pub(super) free: Vec<u32>,
    /// Slots handed out; the buffer holds `buffer_slots`.
    pub(super) slots: u32,
    pub(super) limit: u32,
    pub(super) buffer: wgpu::Buffer,
    pub(super) buffer_slots: u32,
    /// Bricks given slots since the last upload.
    pub(super) pending: Vec<(u32, std::sync::Arc<Brick>)>,
}

impl BrickCache {
    pub(super) fn new(device: &wgpu::Device, limit: u32) -> Self {
        let buffer_slots = 1;
        Self {
            entries: FxHashMap::default(),
            free: Vec::new(),
            slots: 0,
            limit,
            buffer: Self::buffer(device, buffer_slots),
            buffer_slots,
            pending: Vec::new(),
        }
    }

    pub(super) fn buffer(device: &wgpu::Device, slots: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk baked bricks"),
            size: u64::from(slots) * BRICK_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// `brick`'s table entry for `frame`: its slot (uploaded at the next
    /// [`Self::upload`] when new), or its uniform edit.
    pub(super) fn entry(&mut self, brick: &std::sync::Arc<Brick>, frame: u64) -> u32 {
        let key = std::sync::Arc::as_ptr(brick) as usize;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.2 = frame;
            return entry.0;
        }
        let entry = if brick.cells.iter().all(|c| *c == brick.cells[0]) {
            UNIFORM_BRICK | u32::from(brick.cells[0].0)
        } else {
            let slot = self
                .free
                .pop()
                .or_else(|| {
                    (self.slots >= self.limit)
                        .then(|| self.evict(frame))
                        .flatten()
                })
                .unwrap_or_else(|| {
                    self.slots += 1;
                    self.slots - 1
                });
            self.pending.push((slot, brick.clone()));
            slot
        };
        self.entries.insert(key, (entry, brick.clone(), frame));
        entry
    }

    /// The least recently used quarter of the entries not used this frame
    /// dropped; one of the slots they free.
    fn evict(&mut self, frame: u64) -> Option<u32> {
        let mut old: Vec<(u64, usize)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.2 < frame)
            .map(|(k, e)| (e.2, *k))
            .collect();
        if old.is_empty() {
            return None;
        }
        old.sort_unstable();
        for &(_, key) in &old[..(old.len() / 4).max(1)] {
            if let Some((entry, ..)) = self.entries.remove(&key) {
                if entry & UNIFORM_BRICK == 0 {
                    self.free.push(entry);
                }
            }
        }
        self.free.pop()
    }

    /// The new bricks written, after growing the buffer to every slot
    /// handed out (its old contents copied first, then the new bricks
    /// copied over them in the same order).
    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut helio_core::CommandRecorder<'_>,
    ) {
        let words = |brick: &Brick| {
            brick
                .cells
                .chunks(2)
                .map(|p| u32::from(p[0].0) | (u32::from(p[1].0) << 16))
                .collect::<Vec<u32>>()
        };
        if self.slots <= self.buffer_slots {
            // Runs of consecutive slots in one write each.
            self.pending.sort_unstable_by_key(|(slot, _)| *slot);
            let mut at = 0;
            while at < self.pending.len() {
                let first = self.pending[at].0;
                let run = self.pending[at..]
                    .iter()
                    .enumerate()
                    .take_while(|(n, (slot, _))| *slot == first + *n as u32)
                    .count();
                let data: Vec<u32> = self.pending[at..at + run]
                    .iter()
                    .flat_map(|(_, brick)| words(brick))
                    .collect();
                queue.write_buffer(
                    &self.buffer,
                    u64::from(first) * BRICK_BYTES,
                    bytemuck::cast_slice(&data),
                );
                at += run;
            }
            self.pending.clear();
            return;
        }
        let slots = self.slots.max(64).next_power_of_two();
        let buffer = Self::buffer(device, slots);
        encoder.copy_buffer_to_buffer(
            &self.buffer,
            0,
            &buffer,
            0,
            u64::from(self.buffer_slots) * BRICK_BYTES,
        );
        if !self.pending.is_empty() {
            let data: Vec<u32> = self
                .pending
                .iter()
                .flat_map(|(_, brick)| words(brick))
                .collect();
            let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk baked bricks upload"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            for (n, (slot, _)) in self.pending.drain(..).enumerate() {
                encoder.copy_buffer_to_buffer(
                    &staging,
                    n as u64 * BRICK_BYTES,
                    &buffer,
                    u64::from(slot) * BRICK_BYTES,
                    BRICK_BYTES,
                );
            }
        }
        self.buffer = buffer;
        self.buffer_slots = slots;
    }
}
