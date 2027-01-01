//! What the view shows of each footprint, counted on the GPU from the hits of
//! a frame (`chunk_shown.wgsl`) and read back without waiting: the planner
//! asks for the ground that covers most of the view first
//! (`residency::Planner::set_shown`). A count is a few frames old when it
//! arrives and only orders what is generated: it never decides what is drawn,
//! refined or released.

use super::classify::Footprint;
use super::{entry, storage, uniform};
use helio_core::gpu_cache::{GpuCache, PooledBuffer, ReadbackPool};
use helio_core::upload::FrameUploads;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) const SOURCE: &str = include_str!("../../shaders/chunk_shown.wgsl");

/// Pixels along a block's side, one of them looked at a frame
/// (`chunk_shown.wgsl`).
const BLOCK: u32 = 16;

/// Counts on their way back at most: past them a frame counts nothing.
const IN_FLIGHT: usize = 4;

/// Each footprint's share of the view (over 0, 1 for all of it).
pub type Shares = Vec<(Footprint, f32)>;

struct Count {
    buffer: PooledBuffer,
    ready: Arc<AtomicBool>,
    blocks: usize,
}

pub(super) struct ShownCounts {
    layout: wgpu::BindGroupLayout,
    frame: wgpu::Buffer,
    slots: wgpu::Buffer,
    pool: ReadbackPool,
    /// Copied by the frame being recorded, mapped once it is submitted.
    copied: Option<Count>,
    in_flight: std::collections::VecDeque<Count>,
}

impl ShownCounts {
    pub fn new(device: &wgpu::Device) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunks shown"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(1, false, c),
                uniform(2, c),
            ],
        });
        Self {
            layout,
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunks shown frame"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            slots: slots_buffer(device, 4),
            pool: ReadbackPool::new("chunks shown"),
            copied: None,
            in_flight: Default::default(),
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Count the hits of `visibility` (`size` pixels) for `frame`, to be read
    /// back once submitted.
    #[expect(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cache: &GpuCache,
        uploads: &FrameUploads,
        encoder: &mut helio_core::CommandRecorder<'_>,
        pipeline: &wgpu::ComputePipeline,
        visibility: &wgpu::TextureView,
        size: [u32; 2],
        frame: u64,
    ) {
        if self.copied.is_some() || self.in_flight.len() >= IN_FLIGHT {
            return;
        }
        let [x, y] = size.map(|s| s.div_ceil(BLOCK));
        let blocks = (x * y) as usize;
        let bytes = blocks as u64 * 4;
        if self.slots.size() < bytes {
            self.slots = slots_buffer(device, bytes);
        }
        uploads.write(
            encoder,
            &self.frame,
            0,
            bytemuck::cast_slice(&[frame as u32, 0, 0, 0]),
        );
        let group = cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("chunks shown"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(visibility),
                    },
                    entry(1, &self.slots),
                    entry(2, &self.frame),
                ],
            },
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("chunks shown"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
        drop(pass);
        let buffer = self.pool.get(device, bytes);
        encoder.copy_buffer_to_buffer(&self.slots, 0, &buffer, 0, bytes);
        self.copied = Some(Count {
            buffer,
            ready: Default::default(),
            blocks,
        });
    }

    /// The frame was submitted: its count comes back.
    pub fn submitted(&mut self) {
        if let Some(count) = self.copied.take() {
            count.buffer.map_read(count.ready.clone());
            self.in_flight.push_back(count);
        }
    }

    /// The latest count that came back since the last call, by footprint;
    /// `footprint`: whose chunk a slot holds. (A slot taken by another chunk
    /// since the count was made is counted for that one: rare, and right
    /// again with the next count.)
    pub fn take(&mut self, footprint: impl Fn(usize) -> Option<Footprint>) -> Option<Shares> {
        let mut latest = None;
        while let Some(count) = self
            .in_flight
            .pop_front_if(|c| c.ready.load(Ordering::Acquire))
        {
            latest = Some(count);
        }
        let count = latest?;
        let data = count.buffer.slice(..).get_mapped_range().ok()?;
        let slots: &[u32] = bytemuck::cast_slice(&data);
        Some(shares(&slots[..count.blocks], footprint))
    }
}

fn slots_buffer(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunks shown"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Each footprint's share of `slots`, a chunk's slot a block of the view.
fn shares(slots: &[u32], footprint: impl Fn(usize) -> Option<Footprint>) -> Shares {
    // Neighbouring blocks mostly hit the same chunk: a run is counted at once.
    let mut counts: FxHashMap<Footprint, u32> = FxHashMap::default();
    for run in slots.chunk_by(|a, b| a == b) {
        if let Some(fp) = footprint(run[0] as usize) {
            *counts.entry(fp).or_default() += run.len() as u32;
        }
    }
    let part = 1.0 / slots.len().max(1) as f32;
    counts
        .into_iter()
        .map(|(fp, n)| (fp, n as f32 * part))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A footprint's chunks over each other count together; blocks that hit
    /// nothing, and slots without a chunk, count for the view only.
    #[test]
    fn shares_are_of_the_whole_view_by_footprint() {
        let fp = |cx| Footprint {
            volume: 0,
            face: 2,
            level: 1,
            cx,
            cy: 0,
        };
        let held = [Some(fp(0)), Some(fp(0)), Some(fp(1)), None];
        let slots = [0, 0, 1, u32::MAX, 2, 2, 3, 0];
        let mut shares = shares(&slots, |s| held.get(s).copied().flatten());
        shares.sort_by_key(|(fp, _)| fp.cx);
        assert_eq!(shares, [(fp(0), 0.5), (fp(1), 0.25)]);
    }
}
