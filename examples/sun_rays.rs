//! A measurement for the plan of one shadow path (Helio
//! `docs/architecture/rendering.md`, section 8, step 0): what one occlusion
//! ray toward the sun from each visible pixel costs through the frame's ray
//! streams, and how its answer compares with the visibility the terrain's
//! own shadow system publishes (`DIRECTIONAL_VISIBILITY`, its walks, pages
//! and denoiser).
//!
//! `HELIO_SUN_RAYS=<pixels a ray>`: 1 (every pixel) or 4 (one pixel of each
//! 2x2 block, in turn over four frames). The node ([`SunRaysFeature`], at
//! `Slot::LightingInputs`, after the G-buffer and the terrain's shadows) adds
//! a generator pass (`SunRays`: a ray from each visible traced pixel, off its
//! surface by the stream contract's offset (`scene_surface_offset`), as wide
//! as the pixels it stands for, toward the direction the terrain's visibility
//! holds for the sun, saying it leaves a surface no tracer is named for
//! (`SCENE_ORIGIN_SURFACE`, as the direct pass's pixels will)), every
//! tracer's passes for that stream (`stream::trace`: the voxel tracer's are
//! `VoxelRays sun_rays`), and a comparison (`SunRaysCompare`) that sums, over
//! the pixels facing the sun, the rays' visibility, the terrain's, their
//! difference and the pixels where the two disagree. Nothing it computes is
//! read by the frame: the image is unchanged, and its passes' GPU times show
//! in the host's pass timings.
//!
//! Every `HELIO_SUN_RAYS_WINDOW` frames (default 240) it logs the sums'
//! means over the window (`[sun_rays] <name> <value>`); with
//! `HELIO_SUN_RAYS_IMAGES=<folder>` it also writes the window's last frame's
//! rays' visibility, the terrain's and their difference as PNGs there.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_feature_api::{Feature, FeatureRegistrar, FeatureSet, NodeBuild, NodeDescriptor};
use helio_frame_api::lighting::DIRECTIONAL_VISIBILITY;
use helio_frame_api::rays::stream::{self, Answers, RayClass, Stream, StreamBuffers};
use helio_frame_api::{FrameNode, Slot};

/// The stream's name (its tracer passes are `VoxelRays sun_rays`, ...).
const STREAM: &str = "sun_rays";

/// The comparison's sums (`sun_rays.wgsl` `stats`).
const STATS: [&str; 12] = [
    "rays",
    "facing_sun",
    "ray_visibility",
    "terrain_visibility",
    "mean_abs_difference",
    "mean_square_difference",
    "disagree",
    "ray_darker",
    "ray_brighter",
    "differ_by_a_tenth",
    "ray_partial",
    "terrain_partial",
];
const FIXED: f64 = 256.0;

/// The pixels a ray stands for, from `HELIO_SUN_RAYS` (1 or 4), if asked.
fn rate() -> Option<u32> {
    match std::env::var("HELIO_SUN_RAYS").ok()?.trim() {
        "1" => Some(1),
        "4" => Some(4),
        other => panic!("HELIO_SUN_RAYS={other}: 1 (every pixel) or 4 (one of each 2x2 block)"),
    }
}

/// The measurement's feature, when `HELIO_SUN_RAYS` asks for it; nothing
/// otherwise.
pub fn features() -> FeatureSet {
    match rate() {
        Some(rate) => FeatureSet::new().with(SunRaysFeature { rate }),
        None => FeatureSet::new(),
    }
}

pub struct SunRaysFeature {
    rate: u32,
}

impl Feature for SunRaysFeature {
    fn id(&self) -> &'static str {
        "example.sun_rays"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let side = if self.rate == 4 { 2 } else { 1 };
        registrar.node(
            NodeDescriptor::new(
                "example.pass.sun_rays",
                "Measure: Sun Occlusion Rays",
                "Passes: Debug",
                "One occlusion ray toward the sun a traced pixel through every tracer, against \
                 the terrain's published visibility; draws nothing.",
                move |build| build_node(build, side),
            )
            .with_generated_pins()
            .in_slot(Slot::LightingInputs, 20),
        );
    }
}

fn build_node(build: &mut NodeBuild<'_, '_>, side: u32) -> Result<(), String> {
    if stream::traced(build.env) == 0 {
        log::warn!("sun rays: nothing traces rays in this graph");
        return Ok(());
    }
    let frame = build.env.frame;
    let traced = [
        frame.internal_width.max(1).div_ceil(side),
        frame.internal_height.max(1).div_ceil(side),
    ];
    let stream = Stream::new(STREAM, RayClass::Occlusion, traced[0] * traced[1]);
    let answers = stream::answers(build.env, &stream);
    let device = build.env.device.clone();
    let shared = Arc::new(Shared::new(&device, side, stream));
    build.graph.add_pass(Box::new(SunRaysPass {
        shared: shared.clone(),
        answers,
    }));
    stream::trace(build, &stream)?;
    build.graph.add_pass(Box::new(SunRaysCompare { shared }));
    log::info!(
        "sun rays: one ray every {} pixels ({}x{} traced texels), through {:?}",
        side * side,
        traced[0],
        traced[1],
        stream::tracer_names(build.env)
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuFrame {
    size: [u32; 4],
    info: [u32; 4],
    pixel: [f32; 4],
}

/// A copy of the sums (or the picture) on its way back: copied in one
/// frame's commands, mapped from the next frame on (after that frame's
/// submission), read once mapped.
struct Readback {
    buffer: wgpu::Buffer,
    /// 0 free, 1 copied this frame, 2 mapping.
    state: u8,
    ready: Arc<AtomicBool>,
    /// For the picture: its size.
    size: [u32; 2],
}

impl Readback {
    fn new(device: &wgpu::Device, label: &str, bytes: u64) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: 0,
            ready: Arc::new(AtomicBool::new(false)),
            size: [0, 0],
        }
    }

    /// After the frame that copied into it was submitted: map it.
    fn map(&mut self) {
        if self.state == 1 {
            self.state = 2;
            let ready = self.ready.clone();
            self.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    if result.is_ok() {
                        ready.store(true, Ordering::Release);
                    }
                });
        }
    }

    /// The mapped bytes, once (then it is free again).
    fn take(&mut self) -> Option<Vec<u8>> {
        if self.state != 2 || !self.ready.swap(false, Ordering::AcqRel) {
            return None;
        }
        let bytes = self.buffer.slice(..).get_mapped_range().unwrap().to_vec();
        self.buffer.unmap();
        self.state = 0;
        Some(bytes)
    }
}

struct Buffers {
    size: [u32; 2],
    traced: [u32; 2],
    rays: StreamBuffers,
    owners: wgpu::Buffer,
    picture: wgpu::Buffer,
}

/// The window's sums over the frames read back.
#[derive(Default)]
struct Window {
    frames: u32,
    sums: [f64; 12],
}

struct State {
    buffers: Option<Buffers>,
    frame: GpuFrame,
    sums: Vec<Readback>,
    picture: Option<Readback>,
    window: Window,
    /// Frames since the last window's log (the picture is taken at the
    /// window's end).
    frames: u32,
}

struct Shared {
    side: u32,
    stream: Stream,
    layout: wgpu::BindGroupLayout,
    emit: wgpu::ComputePipeline,
    header: wgpu::ComputePipeline,
    compare: wgpu::ComputePipeline,
    frame: wgpu::Buffer,
    stats: wgpu::Buffer,
    /// The rays this frame (`ray_count`), and the stand-in the comparison
    /// binds for the header it dispatches from.
    count: wgpu::Buffer,
    no_header: wgpu::Buffer,
    window: u32,
    images: Option<String>,
    cache: helio_core::gpu_cache::GpuCache,
    state: Mutex<State>,
}

impl Shared {
    fn new(device: &wgpu::Device, side: u32, stream: Stream) -> Self {
        let buffer = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun rays"),
            entries: &[
                uniform(0),
                uniform(1),
                texture(2, wgpu::TextureSampleType::Depth),
                texture(3, unfiltered),
                texture(4, unfiltered),
                buffer(5, false),
                buffer(6, false),
                buffer(7, false),
                buffer(8, false),
                buffer(9, false),
                buffer(10, false),
                buffer(11, false),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Sun rays",
            helio_core::include_wgsl!("shaders/sun_rays.wgsl"),
            &[stream::SNIPPET],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sun rays"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let small = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            side,
            stream,
            emit: pipeline("sun_rays_emit"),
            header: pipeline("sun_rays_header"),
            compare: pipeline("sun_rays_compare"),
            layout,
            frame: small(
                "Sun rays frame",
                std::mem::size_of::<GpuFrame>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            stats: small(
                "Sun rays stats",
                (STATS.len() * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            count: small("Sun rays count", 16, wgpu::BufferUsages::STORAGE),
            no_header: small("Sun rays no header", 16, wgpu::BufferUsages::STORAGE),
            window: std::env::var("HELIO_SUN_RAYS_WINDOW")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(240u32)
                .max(1),
            images: std::env::var("HELIO_SUN_RAYS_IMAGES").ok(),
            cache: helio_core::gpu_cache::GpuCache::new(),
            state: Mutex::new(State {
                buffers: None,
                frame: bytemuck::Zeroable::zeroed(),
                sums: (0..4)
                    .map(|_| Readback::new(device, "Sun rays sums", (STATS.len() * 4) as u64))
                    .collect(),
                picture: None,
                window: Window::default(),
                frames: 0,
            }),
        }
    }
}

/// The rays: a frame's buffers and its generator.
pub struct SunRaysPass {
    shared: Arc<Shared>,
    answers: Arc<Answers>,
}

impl RenderPass for SunRaysPass {
    fn name(&self) -> &'static str {
        "SunRays"
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
            DIRECTIONAL_VISIBILITY,
        ]
    }

    fn writes(&self) -> &'static [&'static str] {
        let s = &self.shared.stream;
        helio_frame_api::static_names(&[s.header, s.rays, s.hits])
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let shared = &self.shared;
        let mut guard = shared.state.lock().unwrap();
        let state = &mut *guard;
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let traced = [size[0].div_ceil(shared.side), size[1].div_ceil(shared.side)];
        if state.buffers.as_ref().is_none_or(|b| b.size != size) {
            let stream = Stream {
                capacity: traced[0] * traced[1],
                ..shared.stream
            };
            let storage = |label: &str, bytes: u64| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes.max(16),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };
            let pixels = u64::from(size[0]) * u64::from(size[1]);
            state.buffers = Some(Buffers {
                size,
                traced,
                rays: StreamBuffers::new(ctx.device, &stream),
                owners: storage("Sun rays owners", u64::from(stream.capacity) * 4),
                picture: storage("Sun rays picture", pixels * 4),
            });
        }
        let buffers = state.buffers.as_ref().unwrap();
        // A fresh count each frame: the generator adds to it.
        buffers.rays.set_count(ctx.queue, 0);
        let p = ctx.camera_data.proj;
        state.frame = GpuFrame {
            size: [size[0], size[1], traced[0], traced[1]],
            info: [
                shared.side,
                ctx.frame_num as u32,
                ctx.camera_data.view_info[3],
                0,
            ],
            // A pixel's width a metre of view depth: 2 / (P[1][1] h).
            pixel: [
                2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
                0.0,
                0.0,
                0.0,
            ],
        };
        helio_core::upload::write_buffer(
            ctx.queue,
            &shared.frame,
            0,
            bytemuck::bytes_of(&state.frame),
        );
        // What the previous frames copied back: map it now that they were
        // submitted, and take the sums that came back.
        for slot in state.sums.iter_mut() {
            slot.map();
        }
        let mut taken = Vec::new();
        for slot in state.sums.iter_mut() {
            taken.extend(slot.take());
        }
        for bytes in taken {
            let values: &[u32] = bytemuck::cast_slice(&bytes[..STATS.len() * 4]);
            state.window.frames += 1;
            for (sum, v) in state.window.sums.iter_mut().zip(values) {
                *sum += f64::from(*v);
            }
        }
        let mut written = None;
        if let Some(picture) = state.picture.as_mut() {
            picture.map();
            written = picture.take().map(|bytes| (picture.size, bytes));
        }
        if let (Some((size, bytes)), Some(folder)) = (written, shared.images.clone()) {
            state.picture = None;
            std::thread::spawn(move || write_images(&folder, size, &bytes));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        let shared = &self.shared;
        let state = shared.state.lock().unwrap();
        let Some(b) = state.buffers.as_ref() else {
            return Ok(());
        };
        let Some(normal) = ctx
            .registry
            .get::<helio_core::ViewGroup<'_, 4>>(helio_core::ResourceKey::new(
                helio_frame_api::gbuffer::GROUP,
            ))
            .map(|group| group.views[1])
        else {
            return Ok(());
        };
        let Some(terrain) = ctx.registry.texture_binding(DIRECTIONAL_VISIBILITY) else {
            return Ok(());
        };
        shared.cache.end_frame();
        let group = group(
            shared,
            ctx.device,
            ctx.camera,
            [ctx.depth, normal, terrain],
            b,
            &b.rays.header,
        );
        let mut cmds = ctx.graphics_cmds();
        b.rays.clear(&mut cmds);
        cmds.clear_buffer(&shared.stats, 0, None);
        cmds.clear_buffer(&b.picture, 0, None);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Sun rays"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&shared.emit);
            pass.dispatch_workgroups(b.traced[0].div_ceil(8), b.traced[1].div_ceil(8), 1);
            pass.set_pipeline(&shared.header);
            pass.dispatch_workgroups(1, 1, 1);
        }
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        let state = self.shared.state.lock().unwrap();
        if let Some(b) = state.buffers.as_ref() {
            b.rays.publish(&self.shared.stream, frame, "SunRays");
        }
    }
}

fn group(
    shared: &Shared,
    device: &wgpu::Device,
    camera: &wgpu::Buffer,
    // The depth, the G-buffer's normal and the terrain's visibility.
    [depth, normal, terrain]: [&wgpu::TextureView; 3],
    b: &Buffers,
    header: &wgpu::Buffer,
) -> wgpu::BindGroup {
    fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }
    }
    fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }
    }
    shared.cache.bind_group(
        device,
        &wgpu::BindGroupDescriptor {
            label: Some("Sun rays"),
            layout: &shared.layout,
            entries: &[
                buffer(0, &shared.frame),
                buffer(1, camera),
                view(2, depth),
                view(3, normal),
                view(4, terrain),
                buffer(5, header),
                buffer(6, &b.rays.rays),
                buffer(7, &b.rays.hits),
                buffer(8, &b.owners),
                buffer(9, &shared.stats),
                buffer(10, &b.picture),
                buffer(11, &shared.count),
            ],
        },
    )
}

/// The rays' answers against the terrain's visibility, and the window's
/// read-backs.
pub struct SunRaysCompare {
    shared: Arc<Shared>,
}

impl RenderPass for SunRaysCompare {
    fn name(&self) -> &'static str {
        "SunRaysCompare"
    }

    fn reads(&self) -> &'static [&'static str] {
        let s = &self.shared.stream;
        helio_frame_api::static_names(&[s.header, s.rays, s.hits, DIRECTIONAL_VISIBILITY])
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = &self.shared;
        let mut guard = shared.state.lock().unwrap();
        let state = &mut *guard;
        let Some(b) = state.buffers.as_ref() else {
            return Ok(());
        };
        let Some(normal) = ctx
            .registry
            .get::<helio_core::ViewGroup<'_, 4>>(helio_core::ResourceKey::new(
                helio_frame_api::gbuffer::GROUP,
            ))
            .map(|group| group.views[1])
        else {
            return Ok(());
        };
        let Some(terrain) = ctx.registry.texture_binding(DIRECTIONAL_VISIBILITY) else {
            return Ok(());
        };
        let group = group(
            shared,
            ctx.device,
            ctx.camera,
            [ctx.depth, normal, terrain],
            b,
            &shared.no_header,
        );
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Sun rays compare"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&shared.compare);
            pass.dispatch_workgroups_indirect(&b.rays.header, 0);
        }
        if let Some(slot) = state.sums.iter_mut().find(|s| s.state == 0) {
            cmds.copy_buffer_to_buffer(&shared.stats, 0, &slot.buffer, 0, None);
            slot.state = 1;
        }
        state.frames += 1;
        if state.frames >= shared.window {
            state.frames = 0;
            log_window(&std::mem::take(&mut state.window), shared.side);
            if shared.images.is_some() && state.picture.is_none() {
                let bytes = u64::from(b.size[0]) * u64::from(b.size[1]) * 4;
                let mut picture = Readback::new(ctx.device, "Sun rays picture", bytes);
                cmds.copy_buffer_to_buffer(&b.picture, 0, &picture.buffer, 0, None);
                picture.state = 1;
                picture.size = b.size;
                state.picture = Some(picture);
            }
        }
        Ok(())
    }
}

/// The window's means: rays a frame, the visibilities' means over the pixels
/// facing the sun, and the shares of those pixels where the two differ.
fn log_window(window: &Window, side: u32) {
    if window.frames == 0 {
        return;
    }
    let n = f64::from(window.frames);
    let s = &window.sums;
    let facing = s[1].max(1.0);
    log::info!(
        "[sun_rays] one ray every {} pixels, over {} frames read back",
        side * side,
        window.frames
    );
    log::info!("[sun_rays] rays {:.0}", s[0] / n);
    log::info!("[sun_rays] facing_sun {:.0}", s[1] / n);
    for (k, name) in STATS.iter().enumerate().skip(2) {
        let value = if k < 6 {
            s[k] / FIXED / facing
        } else {
            s[k] / facing
        };
        log::info!("[sun_rays] {name} {value:.5}");
    }
}

/// The picture as three PNGs in `folder`: the rays' visibility, the
/// terrain's, and their difference (red where the ray is darker, green where
/// it is brighter, black where they agree or nothing was traced).
fn write_images(folder: &str, size: [u32; 2], bytes: &[u8]) {
    let _ = std::fs::create_dir_all(folder);
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let pixels = (size[0] * size[1]) as usize;
    let grey = |shift: u32| -> Vec<u8> {
        words[..pixels]
            .iter()
            .map(|w| {
                if w >> 24 == 0 {
                    0
                } else {
                    ((w >> shift) & 255) as u8
                }
            })
            .collect()
    };
    let (ray, terrain) = (grey(0), grey(8));
    let difference: Vec<u8> = ray
        .iter()
        .zip(&terrain)
        .flat_map(|(r, t)| {
            let d = i32::from(*r) - i32::from(*t);
            [(-d).max(0) as u8, d.max(0) as u8, 0]
        })
        .collect();
    let save = |name: &str, data: &[u8], colour: image::ColorType| {
        let path = format!("{folder}/{name}.png");
        match image::save_buffer(&path, data, size[0], size[1], colour) {
            Ok(()) => log::info!("[sun_rays] image -> {path}"),
            Err(error) => log::warn!("[sun_rays] {path}: {error}"),
        }
    };
    save("sun_rays_traced", &ray, image::ColorType::L8);
    save("sun_rays_terrain", &terrain, image::ColorType::L8);
    save("sun_rays_difference", &difference, image::ColorType::Rgb8);
}
