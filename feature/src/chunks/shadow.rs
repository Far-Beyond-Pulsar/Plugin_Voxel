//! The voxel terrain in the lamps' shadow maps.
//!
//! Analytic light shadows local lights from the lights' shadow atlas, so the
//! terrain draws itself there as meshes do, in `Phase::ShadowCasters`: for
//! each local light's face whose static layer is being drawn, one ray a texel
//! from the light through the drawn cut ([`super::rays`], chunk_draw.wgsl 9),
//! its depths then put into the face's tile. A face is drawn when the atlas
//! redraws it, and is asked for again when the drawn ground changes inside it:
//! the boxes that changed ([`super::rays::RayLink::take_ground`]) are tested
//! against the faces' matrices on the GPU, which alone has them
//! (chunk_reach.wgsl), and the answer is read back a few frames later. The sun
//! is not drawn here: its rays and pages answer for the terrain.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use glam::DVec3;

use helio_core::gpu_cache::{GpuCache, PooledBuffer, ReadbackPool};
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Value};
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_light_api::{
    ShadowAtlasControl, ShadowAtlasFrameData, ShadowDirtyBuffers, ShadowFaceMode,
    ShadowMatricesFrameData, SHADOW_ATLAS_TARGET, SHADOW_DIRTY, SHADOW_VIEWS,
};
use helio_scene_join::origin_pair;

use super::rays::{push_boxes, RayCut, RayKernel, RayKernels, RayLink};

/// Faces drawn a frame; the atlas hands out fewer. One past it is asked for again.
const MAX_FACES: usize = 32;
/// Bytes between two jobs' parameters (the dynamic offset alignment's ceiling).
const STRIDE: u64 = 256;
/// The bit of `face_dirty` that marks the static layer.
const STATIC_BIT: u32 = 2;
/// The kind a light's casters leave out (`ShadowResident::flags`): static ones.
const SKIPS_STATIC: u32 = 16;
/// Frames between two redraws the ground's changes ask for, so ground that
/// keeps changing (streaming) does not redraw its faces every frame.
const REDRAW_EVERY: u32 = 30;
/// Frames the ground must hold still in the faces before they are drawn again,
/// and the longest they wait while it keeps changing (streaming in while
/// flying).
const SETTLED: u32 = 8;
const REDRAW_AT_LATEST: u32 = 180;

#[derive(Clone, Copy)]
pub struct VoxelShadowPorts {
    views: Port<Value<ShadowMatricesFrameData>>,
    target: Port<Value<ShadowAtlasFrameData>>,
}

impl Ports for VoxelShadowPorts {
    fn declare(io: &mut Io) -> Self {
        // Orders the drawer after the stale-face marking.
        io.optional("shadow_dirty", SHADOW_DIRTY);
        Self {
            views: io.read("shadow_views", SHADOW_VIEWS),
            target: io.read("shadow_atlas_target", SHADOW_ATLAS_TARGET),
        }
    }
}

struct Job {
    face: usize,
    gate: u32,
    /// x, y and size in the atlas.
    tile: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRayFrame {
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    tracer: [u32; 4],
}

/// `ShadowFaceJob` of chunk_draw.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowFaceJob {
    face: u32,
    gate: u32,
    size: u32,
    pad: u32,
}

/// `ShadowFaceRow` of chunk_draw.wgsl: the lights' row of a shadow face
/// ([`helio_light_api::GpuShadowMatrix`]) as the kernel reads it. Only its
/// layout is used: the atlas's buffer is bound as it is.
#[repr(C)]
#[allow(dead_code)]
struct ShadowFaceRow {
    mat: [f32; 16],
    atlas: [f32; 4],
    policy: [u32; 4],
}

const _: () = assert!(
    std::mem::size_of::<ShadowFaceRow>() == std::mem::size_of::<helio_light_api::GpuShadowMatrix>()
);

/// Which of the faces a list names have changed ground inside them
/// (chunk_reach.wgsl).
pub(super) struct LampReach {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// The face and box counts.
    counts: wgpu::Buffer,
    faces: wgpu::Buffer,
    /// Eight corners a box, relative to the frame's origin.
    corners: wgpu::Buffer,
    /// A word a listed face.
    touched: wgpu::Buffer,
    readbacks: ReadbackPool,
}

/// A test the GPU is answering.
pub(super) struct ReachTest {
    faces: Vec<u32>,
    pub(super) answer: PooledBuffer,
    pub(super) ready: Arc<AtomicBool>,
    mapping: bool,
}

/// Bytes of the most faces a test lists.
const FACE_BYTES: u64 = helio_light_api::MAX_SHADOW_FACES as u64 * 4;

impl LampReach {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel lamp reach"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, read),
                entry(2, read),
                entry(3, read),
                entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel lamp reach"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/chunk_reach.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel lamp reach"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("voxel lamp reach"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("lamp_reach"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        Self {
            pipeline,
            layout,
            counts: buffer(
                device,
                "voxel lamp reach counts",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            faces: buffer(device, "voxel lamp reach faces", FACE_BYTES, storage),
            corners: buffer(device, "voxel lamp reach corners", 64 * 128, storage),
            touched: buffer(
                device,
                "voxel lamp reach touched",
                FACE_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            readbacks: ReadbackPool::new("voxel lamp reach readback"),
        }
    }

    /// The test's inputs; `write` is the graph's `write_buffer`.
    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        faces: &[u32],
        boxes: &[[DVec3; 8]],
        origin: DVec3,
        mut write: impl FnMut(&wgpu::Buffer, &[u8]),
    ) {
        let corners: Vec<[f32; 4]> = boxes
            .iter()
            .flatten()
            .map(|p| (*p - origin).as_vec3().extend(1.0).to_array())
            .collect();
        let bytes = std::mem::size_of_val(&corners[..]) as u64;
        if bytes > self.corners.size() {
            self.corners = buffer(
                device,
                "voxel lamp reach corners",
                bytes.next_power_of_two(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
        }
        let counts = [faces.len() as u32, boxes.len() as u32, 0, 0];
        write(&self.counts, bytemuck::cast_slice(&counts));
        write(&self.faces, bytemuck::cast_slice(faces));
        write(&self.corners, bytemuck::cast_slice(&corners));
    }

    /// Records the uploaded test of `faces` of `matrices`.
    pub(super) fn record(
        &self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        groups: &GpuCache,
        matrices: &wgpu::Buffer,
        faces: Vec<u32>,
    ) -> ReachTest {
        let group = groups.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("voxel lamp reach"),
                layout: &self.layout,
                entries: &[
                    super::entry(0, &self.counts),
                    super::entry(1, &self.faces),
                    super::entry(2, &self.corners),
                    super::entry(3, matrices),
                    super::entry(4, &self.touched),
                ],
            },
        );
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel lamp reach"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((faces.len() as u32).div_ceil(64), 1, 1);
        }
        let answer = self.readbacks.get(device, FACE_BYTES);
        cmds.copy_buffer_to_buffer(&self.touched, 0, &answer, 0, faces.len() as u64 * 4);
        ReachTest {
            faces,
            answer,
            ready: Default::default(),
            mapping: false,
        }
    }
}

impl ReachTest {
    /// The faces the changed ground was inside, once the GPU has answered.
    pub(super) fn answered(&self) -> Option<Vec<usize>> {
        if !self.ready.load(Ordering::Acquire) {
            return None;
        }
        let touched = {
            let view = self.answer.slice(..).get_mapped_range();
            // A map that failed reads as every face touched.
            let words = view.ok().map(|bytes| bytes.to_vec());
            self.faces
                .iter()
                .enumerate()
                .filter(|(i, _)| words.as_ref().is_none_or(|w| w[i * 4..i * 4 + 4] != [0; 4]))
                .map(|(_, &face)| face as usize)
                .collect()
        };
        self.answer.unmap();
        Some(touched)
    }
}

pub struct VoxelShadowPass {
    decls: Vec<PortDecl>,
    io: VoxelShadowPorts,
    link: Arc<RayLink>,
    dirty: ShadowDirtyBuffers,
    control: ShadowAtlasControl,
    blit: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    frame: wgpu::Buffer,
    /// A job each: `ShadowFaceJob`, and its tile for the blit.
    jobs: wgpu::Buffer,
    tiles: wgpu::Buffer,
    depths: wgpu::Buffer,
    groups: GpuCache,
    reach: LampReach,
    /// The test in flight.
    test: Option<ReachTest>,
    /// Changed boxes not tested yet.
    changed: Vec<[DVec3; 8]>,
    /// Faces to ask for again, once due.
    stale: BTreeSet<usize>,
    /// Every local face is stale: the terrain has not been traceable.
    all_stale: bool,
    since_redraw: u32,
    /// Frames since changed ground was last found in a face.
    still: u32,
    origin: DVec3,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn depths_buffer(device: &wgpu::Device, side: u32) -> wgpu::Buffer {
    buffer(
        device,
        "voxel shadow depths",
        u64::from(side) * u64::from(side) * 4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )
}

impl VoxelShadowPass {
    pub fn new(
        device: &wgpu::Device,
        link: Arc<RayLink>,
        dirty: ShadowDirtyBuffers,
        control: ShadowAtlasControl,
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel shadow blit"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel shadow blit"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/chunk_shadow.wgsl").into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel shadow blit"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel shadow blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let (decls, io) = VoxelShadowPorts::declared(Vec::new());
        Self {
            decls,
            io,
            link,
            dirty,
            control,
            blit,
            blit_bgl,
            frame: buffer(device, "voxel shadow frame", 48, uniform),
            jobs: buffer(
                device,
                "voxel shadow jobs",
                MAX_FACES as u64 * STRIDE,
                uniform,
            ),
            tiles: buffer(
                device,
                "voxel shadow tiles",
                MAX_FACES as u64 * STRIDE,
                uniform,
            ),
            depths: depths_buffer(device, 512),
            groups: GpuCache::new(),
            reach: LampReach::new(device),
            test: None,
            changed: Vec::new(),
            stale: BTreeSet::new(),
            all_stale: true,
            since_redraw: REDRAW_EVERY,
            still: 0,
            origin: DVec3::ZERO,
        }
    }

    /// Asks for the local lights' faces the drawn ground changed inside, once
    /// due; all of them once the terrain can be traced.
    fn follow_ground(
        &mut self,
        ctx: &mut PassContext,
        residency: &helio_light_api::ResidencyTable,
        matrices: &wgpu::Buffer,
    ) {
        if let Some(touched) = self.test.as_ref().and_then(ReachTest::answered) {
            self.test = None;
            if !touched.is_empty() {
                self.still = 0;
                self.stale.extend(touched);
            }
        }
        if self.all_stale {
            self.all_stale = false;
            self.changed.clear();
            self.stale
                .extend(local_faces(residency).map(|f| f as usize));
        } else if self.test.is_none() && !self.changed.is_empty() {
            let faces: Vec<u32> = local_faces(residency).collect();
            let boxes = std::mem::take(&mut self.changed);
            if !faces.is_empty() {
                self.reach
                    .upload(ctx.device, &faces, &boxes, self.origin, |buffer, bytes| {
                        ctx.write_buffer(buffer, 0, bytes)
                    });
                let device = ctx.device;
                let mut cmds = ctx.graphics_cmds();
                let test = self
                    .reach
                    .record(device, &mut cmds, &self.groups, matrices, faces);
                self.test = Some(test);
            }
        }
        if self.stale.is_empty() || !redraw_now(self.since_redraw, self.still) {
            return;
        }
        self.since_redraw = 0;
        for face in std::mem::take(&mut self.stale) {
            self.control.redraw_static(face);
        }
    }

    fn face_jobs(
        atlas: &ShadowAtlasFrameData,
        residency: &helio_light_api::ResidencyTable,
    ) -> Vec<Job> {
        let mut jobs = Vec::new();
        if !atlas.static_work {
            return jobs;
        }
        for service in atlas.selected.iter() {
            let light = &residency.residents[service.face / 6];
            if light.light_type == 0
                || service.mode != ShadowFaceMode::InPlace
                || light.flags & SKIPS_STATIC != 0
            {
                continue;
            }
            let tile = light.tiles[service.face % 6];
            jobs.push(Job {
                face: service.face,
                gate: if service.static_dirty { 0 } else { STATIC_BIT },
                tile: [tile.x, tile.y, tile.size],
            });
        }
        jobs
    }
}

/// The faces of the local lights that hold a tile of static casters.
fn local_faces(residency: &helio_light_api::ResidencyTable) -> impl Iterator<Item = u32> + '_ {
    residency
        .residents
        .iter()
        .enumerate()
        .filter(|(_, light)| {
            light.owner != 0 && light.light_type != 0 && light.flags & SKIPS_STATIC == 0
        })
        .flat_map(|(slot, light)| {
            light
                .tiles
                .iter()
                .enumerate()
                .filter(|(_, tile)| tile.size != 0)
                .map(move |(face, _)| (slot * 6 + face) as u32)
        })
}

/// Whether faces drawn `since` frames ago are due, the ground having held
/// still for `still` frames: soon after a dig, seldom while it streams.
fn redraw_now(since: u32, still: u32) -> bool {
    since >= REDRAW_AT_LATEST || (since >= REDRAW_EVERY && still >= SETTLED)
}

#[cfg(test)]
mod redraw_tests {
    use super::*;

    #[test]
    fn moving_ground_is_redrawn_late_and_settled_ground_soon() {
        assert!(!redraw_now(REDRAW_EVERY, 0));
        assert!(redraw_now(REDRAW_EVERY, SETTLED));
        assert!(!redraw_now(REDRAW_EVERY - 1, SETTLED));
        assert!(redraw_now(REDRAW_AT_LATEST, 0));
    }
}

impl RenderPass for VoxelShadowPass {
    fn name(&self) -> &'static str {
        "VoxelShadows"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _ctx: &helio_core::DescriptorContext<'a>,
        _storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.groups.end_frame();
        self.origin = ctx.world_origin;
        if let Some(test) = self.test.as_mut().filter(|test| !test.mapping) {
            test.answer.map_read(Arc::clone(&test.ready));
            test.mapping = true;
        }
        let (origin_hi, origin_lo) = origin_pair(ctx.world_origin);
        let frame = GpuRayFrame {
            origin_hi,
            origin_lo,
            tracer: [0; 4],
        };
        ctx.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let atlas = ctx.value(self.io.target);
        let views = ctx.value(self.io.views);
        self.since_redraw = self.since_redraw.saturating_add(1);
        self.still = self.still.saturating_add(1);
        push_boxes(&mut self.changed, self.link.take_ground());
        let Some(residency) = views.residency.as_deref() else {
            return Ok(());
        };
        let local = residency
            .residents
            .iter()
            .any(|light| light.owner != 0 && light.light_type != 0);
        if !local {
            self.changed.clear();
            self.stale.clear();
            return Ok(());
        }
        let kernels = RayKernels::NONE.with(RayKernel::ShadowFace);
        self.link.want(kernels);
        let Some(cut) = self.link.cut().filter(|cut| cut.ready(kernels)) else {
            self.all_stale = true;
            return Ok(());
        };
        let desired = views
            .desired_matrices
            .as_ref()
            .unwrap_or(&views.shadow_matrices);
        self.follow_ground(ctx, residency, desired);

        let spread = atlas
            .spread
            .as_ref()
            .filter(|spread| spread.next == 0)
            .map(|spread| Job {
                face: spread.face,
                gate: 0,
                tile: [spread.tile.x, spread.tile.y, spread.tile.size],
            })
            .filter(|job| residency.residents[job.face / 6].light_type != 0);
        // Each job with its face's matrices and target; the spread layer has
        // its own.
        let mut jobs: Vec<(Job, &wgpu::Buffer, &wgpu::TextureView)> = Vec::new();
        if let (Some(job), Some(matrices), Some(view)) = (
            spread,
            atlas.spread_matrices.as_ref(),
            atlas.spread_back_view.as_ref(),
        ) {
            jobs.push((job, matrices, view));
        }
        jobs.extend(
            Self::face_jobs(&atlas, residency)
                .into_iter()
                .map(|job| (job, desired, &atlas.static_face_view)),
        );
        for (job, ..) in jobs.iter().skip(MAX_FACES) {
            self.control.redraw_static(job.face);
        }
        jobs.truncate(MAX_FACES);
        let Some(side) = jobs.iter().map(|(job, ..)| job.tile[2]).max() else {
            return Ok(());
        };
        if u64::from(side) * u64::from(side) * 4 > self.depths.size() {
            self.depths = depths_buffer(ctx.device, side);
        }

        let mut job_bytes = vec![0u8; jobs.len() * STRIDE as usize];
        let mut tile_bytes = job_bytes.clone();
        for (((job, ..), params), tile) in jobs
            .iter()
            .zip(job_bytes.chunks_exact_mut(STRIDE as usize))
            .zip(tile_bytes.chunks_exact_mut(STRIDE as usize))
        {
            let [x, y, size] = job.tile;
            let row = ShadowFaceJob {
                face: job.face as u32,
                gate: job.gate,
                size,
                pad: 0,
            };
            params[..16].copy_from_slice(bytemuck::bytes_of(&row));
            tile[..16].copy_from_slice(bytemuck::cast_slice(&[x, y, size, 0]));
        }
        ctx.write_buffer(&self.jobs, 0, &job_bytes);
        ctx.write_buffer(&self.tiles, 0, &tile_bytes);

        let blit = self.groups.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("voxel shadow blit"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.tiles,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                    super::entry(1, &self.depths),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        for (at, (job, matrices, view)) in jobs.iter().enumerate() {
            let offset = [at as u32 * STRIDE as u32];
            let group = self.face_group(ctx.device, &cut, matrices);
            cmds.clear_buffer(&self.depths, 0, None);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("voxel shadow rays"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(1, &group, &offset);
                for volume in &cut.volumes {
                    let Some(kernel) =
                        cut.pipelines[volume.form.index()].ready(RayKernel::ShadowFace)
                    else {
                        continue;
                    };
                    pass.set_pipeline(kernel);
                    pass.set_bind_group(0, &volume.group, &[]);
                    let groups = job.tile[2].div_ceil(8);
                    pass.dispatch_workgroups(groups, groups, 1);
                }
            }
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel shadow faces"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    // The atlas pass cleared the tiles, other casters drew into them.
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let [x, y, size] = job.tile.map(|v| v as f32);
            pass.set_viewport(x, y, size, size, 0.0, 1.0);
            pass.set_pipeline(&self.blit);
            pass.set_bind_group(0, &blit, &offset);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

impl VoxelShadowPass {
    fn face_group(
        &self,
        device: &wgpu::Device,
        cut: &RayCut,
        matrices: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.groups.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("voxel shadow rays"),
                layout: &cut.shadow_layout,
                entries: &[
                    super::entry(71, &self.frame),
                    super::entry(72, &cut.eye),
                    wgpu::BindGroupEntry {
                        binding: 90,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.jobs,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                    super::entry(91, &self.depths),
                    super::entry(92, &self.dirty.face_dirty),
                    super::entry(93, matrices),
                ],
            },
        )
    }
}
