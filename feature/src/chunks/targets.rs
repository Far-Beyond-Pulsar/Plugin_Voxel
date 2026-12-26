use super::{sun_pages, CopySlot, CopyState, DrawParams, CHUNKS_START, CULL_BYTES, MAX_VOLUMES};
use glam::{DVec3, Mat4, Vec2, Vec3};

/// A sun occlusion trace view's side in texels (`sun_pages::VIEW_PAGES`
/// pages).
pub(super) const OCCLUSION_VIEW: u32 =
    sun_pages::VIEW_PAGES as u32 * helio_light_api::SUN_OCCLUSION_PAGE;
/// Bytes of a trace view's parameters in the ring (aligned for copies).
pub(super) const OCCLUSION_PARAMS_STRIDE: u64 =
    (std::mem::size_of::<DrawParams>() as u64).next_multiple_of(256);

pub(super) const SEED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub(super) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// A frame's self-describing page request buffer on its way back.
pub(super) struct RequestSlot {
    pub(super) slot: CopySlot,
}

/// The sun's occlusion by the terrain (`ChunkWorld::draw_sun_occlusion`,
/// `helio_light_api::sun_occlusion`): the trace views' own buffers
/// (their volumes' parameters a pass each in a ring, copied in order into
/// each volume's sun view; the ring's room in passes) and targets,
/// the atlas of physical pages, the page tables and near planes, the frame,
/// the pages occlusion rays ask for and their copies back, and the pages
/// planned on the CPU.
pub(super) struct SunOcclusion {
    pub(super) params_ring: wgpu::Buffer,
    pub(super) ring_passes: u64,
    pub(super) cull_state: wgpu::Buffer,
    pub(super) cull_bins: wgpu::Buffer,
    pub(super) draw_list: wgpu::Buffer,
    pub(super) seed_args: wgpu::Buffer,
    pub(super) counters: wgpu::Buffer,
    pub(super) targets: OrthoTargets,
    pub(super) atlas: wgpu::Texture,
    pub(super) atlas_view: wgpu::TextureView,
    pub(super) pages_buffer: wgpu::Buffer,
    pub(super) frame: wgpu::Buffer,
    pub(super) requests: wgpu::Buffer,
    pub(super) request_slots: Vec<RequestSlot>,
    /// `requests`'s header as last stamped (invalid: no live epoch).
    pub(super) requests_header: helio_light_api::SunOcclusionRequestHeader,
    /// A page of zeros: pages with no terrain under them.
    pub(super) empty: wgpu::Buffer,
    /// The pages' planner, on its own thread a frame ahead.
    pub(super) pages: sun_pages::SunPlanner,
    /// The last frame drawn, and the frame since which the residency has
    /// been settled (`ChunkWorld::settled`).
    pub(super) drawn_frame: u64,
    pub(super) settled_since: Option<u64>,
    /// The first frame of the round of requests a settled view waits for:
    /// the residency settled and the rays that ask compiled (none: the last
    /// frame drew no pages).
    pub(super) round_from: Option<u64>,
}

impl SunOcclusion {
    pub(super) fn new(device: &wgpu::Device, voxel: f64) -> Self {
        use helio_light_api as so;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let max_chunks = (device.limits().max_storage_buffer_binding_size / 4).min(1 << 20) as u64;
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("chunk sun occlusion atlas"),
            size: wgpu::Extent3d {
                width: so::SUN_OCCLUSION_ATLAS_SIDE,
                height: so::SUN_OCCLUSION_ATLAS_SIDE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: so::SUN_OCCLUSION_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            params_ring: params_ring(device, sun_pages::MAX_VIEWS as u64),
            ring_passes: sun_pages::MAX_VIEWS as u64,
            cull_state: buffer("chunk sun cull", CULL_BYTES, s),
            cull_bins: buffer("chunk sun cull bins", max_chunks * 4, s),
            draw_list: buffer("chunk sun draw list", max_chunks * 4, s),
            seed_args: buffer("chunk sun seed draws", 32, s | wgpu::BufferUsages::INDIRECT),
            counters: buffer("chunk sun counters", 1024, s),
            targets: OrthoTargets::new(device, [OCCLUSION_VIEW; 2]),
            atlas_view: view(&atlas),
            atlas,
            pages_buffer: buffer(
                "chunk sun occlusion pages",
                so::SUN_OCCLUSION_PAGES_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            frame: buffer(
                "chunk sun occlusion frame",
                so::SUN_OCCLUSION_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            requests: {
                use wgpu::util::DeviceExt;
                let mut init = vec![0u8; so::SUN_OCCLUSION_REQUEST_BYTES as usize];
                let header = so::SunOcclusionRequestHeader::empty();
                let hdr_len = so::SUN_OCCLUSION_REQUEST_HEADER_BYTES as usize;
                init[..hdr_len].copy_from_slice(bytemuck::bytes_of(&header));
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk sun occlusion requests"),
                    contents: &init,
                    usage: s | wgpu::BufferUsages::COPY_SRC,
                })
            },
            request_slots: (0..3)
                .map(|_| RequestSlot {
                    slot: CopySlot {
                        buffer: buffer(
                            "chunk sun occlusion requests read",
                            so::SUN_OCCLUSION_REQUEST_BYTES,
                            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        ),
                        state: CopyState::Free,
                    },
                })
                .collect(),
            requests_header: so::SunOcclusionRequestHeader::empty(),
            empty: buffer(
                "chunk sun occlusion empty page",
                u64::from(so::SUN_OCCLUSION_PAGE * so::SUN_OCCLUSION_PAGE * 4),
                wgpu::BufferUsages::COPY_SRC,
            ),
            pages: sun_pages::SunPlanner::spawn(voxel),
            drawn_frame: 0,
            settled_since: None,
            round_from: None,
        }
    }
}

/// A ring of trace views' parameters for `passes` passes.
pub(super) fn params_ring(device: &wgpu::Device, passes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk sun params ring"),
        size: OCCLUSION_PARAMS_STRIDE * passes,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The targets of an orthographic trace view (`trace_view`): seed, its
/// depth, visibility, colour, distance and exits.
pub(super) struct OrthoTargets {
    pub(super) seed: wgpu::Texture,
    pub(super) depth: wgpu::Texture,
    pub(super) visibility: wgpu::Texture,
    pub(super) colour: wgpu::Texture,
    pub(super) distance: wgpu::Texture,
    pub(super) exits: wgpu::Texture,
}

impl OrthoTargets {
    pub(super) fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let texture = |label: &str,
                       extent: [u32; 2],
                       format: wgpu::TextureFormat,
                       usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: extent[0],
                    height: extent[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let a = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let s = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        Self {
            seed: texture("chunk sun seed", size, SEED_FORMAT, a),
            depth: texture("chunk sun depth", size, DEPTH_FORMAT, a),
            visibility: texture(
                "chunk sun visibility",
                size,
                wgpu::TextureFormat::Rg32Uint,
                s,
            ),
            colour: texture(
                "chunk sun colour",
                [1, 1],
                wgpu::TextureFormat::Rgba8Unorm,
                s,
            ),
            distance: texture("chunk sun distance", size, wgpu::TextureFormat::R32Float, s),
            exits: texture(
                "chunk sun exits",
                size,
                wgpu::TextureFormat::R32Float,
                s | wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        }
    }

    pub(super) fn trace(&self) -> TraceTextures<'_> {
        TraceTextures {
            seed: &self.seed,
            depth: &self.depth,
            visibility: &self.visibility,
            colour: &self.colour,
            distance: &self.distance,
            exits: &self.exits,
        }
    }
}

/// The textures a view's trace draws into (`trace_view`): the camera's
/// [`Targets`], or an [`OrthoTargets`].
#[derive(Clone, Copy)]
pub(super) struct TraceTextures<'a> {
    pub(super) seed: &'a wgpu::Texture,
    pub(super) depth: &'a wgpu::Texture,
    pub(super) visibility: &'a wgpu::Texture,
    pub(super) colour: &'a wgpu::Texture,
    pub(super) distance: &'a wgpu::Texture,
    pub(super) exits: &'a wgpu::Texture,
}

/// What one view's trace binds of its own (`ChunkWorld::trace_view`): its
/// parameters, cull state, bins and draw list, seed draws and counters.
#[derive(Clone, Copy)]
pub(super) struct ViewBuffers<'a> {
    pub(super) params: &'a wgpu::Buffer,
    pub(super) cull_state: &'a wgpu::Buffer,
    pub(super) cull_bins: &'a wgpu::Buffer,
    pub(super) draw_list: &'a wgpu::Buffer,
    pub(super) seed_args: &'a wgpu::Buffer,
    pub(super) counters: &'a wgpu::Buffer,
    pub(super) motions: &'a wgpu::Buffer,
}

/// The targets [`ChunkWorld::draw`] traces into and publishes: its per-pixel
/// visibility, normal, sky occlusion, plain colour output, and the buffers
/// the sky denoiser keeps.
pub struct Targets {
    pub size: [u32; 2],
    pub(super) seed: wgpu::Texture,
    /// The seed's box entries (Depth32Float, reversed: `seed_box`).
    pub depth: wgpu::Texture,
    /// Chunk slot (u32::MAX: none) and cell, face (Rg32Uint).
    pub visibility: wgpu::Texture,
    /// Plain colour (Rgba8Unorm).
    pub colour: wgpu::Texture,
    /// Distance from the eye to the hit, 0 for none (R32Float).
    pub distance: wgpu::Texture,
    /// Where each ray left its last box without a hit (R32Float).
    pub(super) exits: wgpu::Texture,
    /// The normal each hit is lit with and its sky sample (Rgba16Float;
    /// zero where no terrain hit is shown).
    pub normal: wgpu::Texture,
    /// What the screen's sky rays write and their denoiser keeps, while the
    /// view casts them ([`ViewInput::own_sky`]; [`Self::sync_sky`]).
    pub sky: Option<SkyTargets>,
}

/// The screen's sky visibility: its samples, the denoiser's history and the
/// result the gbuffer takes (44 bytes a pixel, so held only while the view
/// casts sky rays of its own).
pub struct SkyTargets {
    /// The sky's visibility at each hit, denoised, for the gbuffer
    /// (R32Float).
    pub visibility: wgpu::Texture,
    /// A sky visibility sample a 4x4 block: visibility, distance
    /// (Rg32Float).
    pub(super) samples: wgpu::Texture,
    /// An eye's history (the camera's; a stereo pair's right, once drawn).
    pub(super) eyes: [Option<SkyHistory>; 2],
    /// The filters' sky mean and variance (two halves = 1 u32/px), in turn:
    /// the history's, the first pass's, the second's.
    pub(super) filtered: [wgpu::Buffer; 2],
}

/// The sky denoiser's history of one eye, this frame's and the last in turn
/// (`frames`' parity), two words a pixel (rows of the frame).
pub(super) struct SkyHistory {
    /// The sky's long mean, second moment, short mean and frames accumulated
    /// (four halves).
    pub(super) terms: [wgpu::Buffer; 2],
    /// The hits they are for: view depth, packed normal.
    pub(super) geometry: [wgpu::Buffer; 2],
    /// Frames denoised into them.
    pub(super) frames: u64,
}

impl SkyHistory {
    fn new(device: &wgpu::Device, pixels: u64) -> Self {
        Self {
            terms: pixel_buffers(device, "chunk sky history", pixels * 8),
            geometry: pixel_buffers(device, "chunk sky history hits", pixels * 8),
            frames: 0,
        }
    }
}

fn pixel_buffers(device: &wgpu::Device, label: &str, size: u64) -> [wgpu::Buffer; 2] {
    std::array::from_fn(|_| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    })
}

impl SkyTargets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let texture = |label: &str, size: [u32; 2], format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        Self {
            visibility: texture("chunk sky", size, wgpu::TextureFormat::R32Float),
            samples: texture(
                "chunk sky samples",
                size.map(|n| n.div_ceil(4)),
                wgpu::TextureFormat::Rg32Float,
            ),
            eyes: [None, None],
            filtered: pixel_buffers(device, "chunk sky filtered", pixels * 4),
        }
    }
}

impl Targets {
    pub(super) fn trace(&self) -> TraceTextures<'_> {
        TraceTextures {
            seed: &self.seed,
            depth: &self.depth,
            visibility: &self.visibility,
            colour: &self.colour,
            distance: &self.distance,
            exits: &self.exits,
        }
    }

    pub(super) fn new(device: &wgpu::Device, size: [u32; 2], plain_colour: bool) -> Self {
        let texture = |label: &str,
                       extent: [u32; 2],
                       format: wgpu::TextureFormat,
                       usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: extent[0],
                    height: extent[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let a = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let s = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let colour_extent = if plain_colour { size } else { [1, 1] };
        Self {
            size,
            seed: texture("chunk seed", size, SEED_FORMAT, a),
            depth: texture("chunk depth", size, DEPTH_FORMAT, a),
            visibility: texture("chunk visibility", size, wgpu::TextureFormat::Rg32Uint, s),
            colour: texture(
                "chunk colour",
                colour_extent,
                wgpu::TextureFormat::Rgba8Unorm,
                s,
            ),
            distance: texture("chunk distance", size, wgpu::TextureFormat::R32Float, s),
            exits: texture(
                "chunk exits",
                size,
                wgpu::TextureFormat::R32Float,
                s | wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
            normal: texture("chunk normal", size, wgpu::TextureFormat::Rgba16Float, s),
            sky: None,
        }
    }

    pub(super) fn sync_plain_colour(&mut self, device: &wgpu::Device, plain_colour: bool) -> bool {
        let want = if plain_colour { self.size } else { [1, 1] };
        if self.colour.width() == want[0] && self.colour.height() == want[1] {
            return false;
        }
        let s = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        self.colour = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("chunk colour"),
            size: wgpu::Extent3d {
                width: want[0],
                height: want[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: s | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        true
    }

    /// Holds the sky's targets while the view casts sky rays (`wanted`),
    /// with eye `eye`'s history, and counts a frame denoised into it.
    /// Returns whether targets went (bind groups over them are stale).
    pub(super) fn sync_sky(&mut self, device: &wgpu::Device, wanted: bool, eye: usize) -> bool {
        if !wanted {
            return self.sky.take().is_some();
        }
        let size = self.size;
        let sky = self
            .sky
            .get_or_insert_with(|| SkyTargets::new(device, size));
        sky.eyes[eye]
            .get_or_insert_with(|| SkyHistory::new(device, u64::from(size[0]) * u64::from(size[1])))
            .frames += 1;
        false
    }
}

pub(super) fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&Default::default())
}

/// Per-view GPU targets, cull/parameter scratch, and sky denoiser history for a
/// secondary [`RenderView`](helio_core::ViewKind::Capture) (e.g. a planar
/// reflection) reading from a shared [`super::ChunkWorld`].
pub struct CaptureState {
    pub(super) targets: Targets,
    pub(super) params: wgpu::Buffer,
    pub(super) vol_params: Vec<wgpu::Buffer>,
    pub(super) cull_state: wgpu::Buffer,
    pub(super) cull_bins: wgpu::Buffer,
    pub(super) draw_list: wgpu::Buffer,
    pub(super) seed_args: wgpu::Buffer,
    pub(super) motions: wgpu::Buffer,
    pub(super) slot_capacity: usize,
    pub(super) pool_version: (usize, u32, u64, u64),
    pub(super) drawn_transform: Vec<Option<crate::volume::VolumeTransform>>,
    pub(super) last_groups: Vec<(u16, wgpu::BindGroup, [u32; 4])>,
    pub(super) gpu_cache: helio_core::gpu_cache::GpuCache,
}

impl CaptureState {
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let size = [size[0].max(1), size[1].max(1)];
        let buffer = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let slot_capacity = CHUNKS_START;
        Self {
            targets: Targets::new(device, size, false),
            params: buffer(
                "voxel capture draw params",
                std::mem::size_of::<DrawParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            vol_params: Vec::new(),
            cull_state: buffer("voxel capture cull state", CULL_BYTES, s),
            cull_bins: buffer("voxel capture cull bins", slot_capacity as u64 * 4, s),
            draw_list: buffer("voxel capture draw list", slot_capacity as u64 * 4, s),
            seed_args: buffer(
                "voxel capture seed args",
                32,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            motions: buffer("voxel capture motions", MAX_VOLUMES as u64 * 64, s),
            slot_capacity,
            pool_version: (0, 0, 0, 0),
            drawn_transform: Vec::new(),
            last_groups: Vec::new(),
            gpu_cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let size = [size[0].max(1), size[1].max(1)];
        if self.targets.size != size {
            self.targets = Targets::new(device, size, false);
            self.gpu_cache.clear();
        }
    }

    /// Distance texture from the most recent [`super::ChunkWorld::draw_capture`] pass.
    pub fn distance_texture(&self) -> &wgpu::Texture {
        &self.targets.distance
    }

    pub(super) fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        slot_capacity: usize,
        pool_version: (usize, u32, u64, u64),
        volume_count: usize,
    ) {
        if self.pool_version != pool_version {
            self.gpu_cache.clear();
            self.pool_version = pool_version;
        }
        if self.slot_capacity < slot_capacity {
            let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            self.cull_bins = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel capture cull bins"),
                size: slot_capacity as u64 * 4,
                usage: s,
                mapped_at_creation: false,
            });
            self.draw_list = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel capture draw list"),
                size: slot_capacity as u64 * 4,
                usage: s,
                mapped_at_creation: false,
            });
            self.slot_capacity = slot_capacity;
            self.gpu_cache.clear();
        }
        let make_param = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<DrawParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        while self.vol_params.len() < volume_count {
            self.vol_params
                .push(make_param("voxel capture volume params"));
        }
        if self.drawn_transform.len() < volume_count {
            self.drawn_transform.resize(volume_count, None);
        }
    }
}

/// Camera and filtering parameters for rendering a secondary view via
/// [`super::ChunkWorld::draw_capture`].
pub struct CaptureView<'a> {
    pub frame: u64,
    pub eye: DVec3,
    /// Camera eye position in frame space (`GpuCameraUniforms::position_near[..3]`),
    /// used to rebase frame-space `clip_plane` to eye-relative coordinates.
    pub eye_frame: Vec3,
    pub view_proj: Mat4,
    pub prev_view_proj: Mat4,
    pub jitter: [Vec2; 2],
    pub near: f32,
    pub sun: Vec3,
    pub size: [u32; 2],
    pub mirrored: bool,
    pub clip_plane: [f32; 4],
    pub space: Option<u32>,
    /// How far each pixel's sky rays walk, as the primary view's
    /// ([`super::ChunkWorld::set_sky_reach`]): this view's graph's own.
    pub sky_reach: Option<f32>,
    pub scene_depth: Option<&'a wgpu::TextureView>,
}
