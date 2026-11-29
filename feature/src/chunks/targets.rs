use super::{sun_pages, BURIED_BYTES, CHUNKS_START, CULL_BYTES, DrawParams, MAX_VOLUMES, ReachSlot, ReachState};
use glam::{DVec3, Mat4, Vec2, Vec3};
use rustc_hash::FxHashMap;

/// A sun occlusion trace view's side in texels (`sun_pages::VIEW_PAGES`
/// pages).
pub(super) const OCCLUSION_VIEW: u32 =
    sun_pages::VIEW_PAGES as u32 * helio_light_api::SUN_OCCLUSION_PAGE;
/// Bytes of the pages a frame's shadow pass asks for: a bit a window page
/// of every level.
pub(super) const SUN_REQUEST_BYTES: u64 = (sun_pages::LEVELS as u64
    * helio_light_api::SUN_OCCLUSION_WINDOW as u64
    * helio_light_api::SUN_OCCLUSION_WINDOW as u64)
    / 8;
/// Bytes of a trace view's parameters in the ring (aligned for copies).
pub(super) const OCCLUSION_PARAMS_STRIDE: u64 =
    (std::mem::size_of::<DrawParams>() as u64).next_multiple_of(256);

pub(super) const SEED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub(super) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// A frame's page requests on their way back, and what they were asked
/// against.
pub(super) struct RequestSlot {
    pub(super) slot: ReachSlot,
    pub(super) asking: Option<sun_pages::Asking>,
}

/// The sun's occlusion by the terrain (`ChunkWorld::draw_sun_occlusion`,
/// `helio_light_api::sun_occlusion`): the trace views' own buffers
/// (their volumes' parameters a pass each in a ring, copied in order into
/// each volume's sun view; the ring's room in passes) and targets,
/// the atlas of physical pages, the page tables and near planes, the frame,
/// the pages the shadow pass asks for and their copies back, and the pages
/// planned on the CPU.
pub(super) struct SunOcclusion {
    pub(super) params_ring: wgpu::Buffer,
    pub(super) ring_passes: u64,
    pub(super) cull_state: wgpu::Buffer,
    pub(super) cull_bins: wgpu::Buffer,
    pub(super) draw_list: wgpu::Buffer,
    pub(super) seed_args: wgpu::Buffer,
    pub(super) buried: wgpu::Buffer,
    pub(super) counters: wgpu::Buffer,
    pub(super) targets: OrthoTargets,
    pub(super) atlas: wgpu::Texture,
    pub(super) atlas_view: wgpu::TextureView,
    pub(super) pages_buffer: wgpu::Buffer,
    pub(super) frame: wgpu::Buffer,
    pub(super) requests: wgpu::Buffer,
    pub(super) request_slots: Vec<RequestSlot>,
    /// What this frame's shadow pass asks against (`draw_sun_occlusion`).
    pub(super) asking: Option<sun_pages::Asking>,
    /// A page of zeros: pages with no terrain under them.
    pub(super) empty: wgpu::Buffer,
    /// The pages' planner, on its own thread a frame ahead.
    pub(super) pages: sun_pages::SunPlanner,
    /// Each volume's placement when last seen (a move changes the
    /// occluders where it was and is).
    pub(super) placed: FxHashMap<u16, crate::volume::VolumeTransform>,
    /// The last frame drawn, and the frame since which the residency has
    /// been settled (`ChunkWorld::settled`).
    pub(super) drawn_frame: u64,
    pub(super) settled_since: Option<u64>,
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
        });
        Self {
            params_ring: params_ring(device, sun_pages::MAX_VIEWS as u64),
            ring_passes: sun_pages::MAX_VIEWS as u64,
            cull_state: buffer("chunk sun cull", CULL_BYTES, s),
            cull_bins: buffer("chunk sun cull bins", max_chunks * 4, s),
            draw_list: buffer("chunk sun draw list", max_chunks * 4, s),
            seed_args: buffer("chunk sun seed draws", 32, s | wgpu::BufferUsages::INDIRECT),
            buried: buffer("chunk sun buried hits", BURIED_BYTES, s),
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
            requests: buffer(
                "chunk sun occlusion requests",
                SUN_REQUEST_BYTES,
                s | wgpu::BufferUsages::COPY_SRC,
            ),
            request_slots: (0..3)
                .map(|_| RequestSlot {
                    slot: ReachSlot {
                        buffer: buffer(
                            "chunk sun occlusion requests read",
                            SUN_REQUEST_BYTES,
                            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        ),
                        state: ReachState::Free,
                        bytes: SUN_REQUEST_BYTES,
                    },
                    asking: None,
                })
                .collect(),
            asking: None,
            empty: buffer(
                "chunk sun occlusion empty page",
                u64::from(so::SUN_OCCLUSION_PAGE * so::SUN_OCCLUSION_PAGE * 4),
                wgpu::BufferUsages::COPY_SRC,
            ),
            pages: sun_pages::SunPlanner::spawn(voxel),
            placed: FxHashMap::default(),
            drawn_frame: 0,
            settled_since: None,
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
            })
        };
        let a = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let s = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        Self {
            seed: texture("chunk sun seed", size, SEED_FORMAT, a),
            depth: texture("chunk sun depth", size, DEPTH_FORMAT, a),
            visibility: texture("chunk sun visibility", size, wgpu::TextureFormat::Rg32Uint, s),
            colour: texture("chunk sun colour", [1, 1], wgpu::TextureFormat::Rgba8Unorm, s),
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
/// parameters, cull state, bins and draw list, seed draws, the Buried nodes
/// its rays met and its counters.
#[derive(Clone, Copy)]
pub(super) struct ViewBuffers<'a> {
    pub(super) params: &'a wgpu::Buffer,
    pub(super) cull_state: &'a wgpu::Buffer,
    pub(super) cull_bins: &'a wgpu::Buffer,
    pub(super) draw_list: &'a wgpu::Buffer,
    pub(super) seed_args: &'a wgpu::Buffer,
    pub(super) buried: &'a wgpu::Buffer,
    pub(super) counters: &'a wgpu::Buffer,
    pub(super) motions: &'a wgpu::Buffer,
}

/// A frame's scene lights, for the terrain's shadows of them
/// (`local_visibility`): Helio's lights (`GpuLight`, 128 bytes each), its
/// tile light lists and counts (16 px tiles, 64 lights a tile), and the
/// eye in the lights' coordinates.
pub struct SceneLights<'a> {
    pub lights: &'a wgpu::Buffer,
    pub tile_lists: &'a wgpu::Buffer,
    pub tile_counts: &'a wgpu::Buffer,
    pub eye: Vec3,
}

/// The targets [`ChunkWorld::draw`] traces into and publishes: its per-pixel
/// visibility, normal, sun and sky visibility, local lights, plain colour
/// output, and the buffers the denoiser keeps.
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
    /// The sun's visibility at each hit, denoised, and the sun's direction
    /// (Rgba16Float, Helio's `directional_visibility`), and its view.
    pub sun: wgpu::Texture,
    pub(super) sun_view: wgpu::TextureView,
    /// The share of each pixel's light its sun samples give stochastically
    /// (helio-pass-tsr's `tsr_stochastic`; r, the rest unused). The view
    /// keeps its texture alive.
    pub(super) stochastic_view: wgpu::TextureView,
    /// Each pixel's sun as the walks found it, 0 or 1; whether it is its
    /// own walk's (1) or a neighbour's (0); whether a terrain hit is shown
    /// (bytes of a word a pixel, rows of the frame).
    pub sun_walked: wgpu::Buffer,
    /// The sky's visibility at each hit, denoised, for the gbuffer
    /// (R32Float).
    pub sky: wgpu::Texture,
    /// The local lights each pixel's walks see past the terrain: two words
    /// a pixel, row by row: bit i the tile list's light i; 1 where they are
    /// its own walks', 0 a neighbour's.
    pub(super) local_seen: wgpu::Buffer,
    /// The denoised local lights (`LocalTargets`), made with the first
    /// draw that has lights.
    pub(super) local: Option<LocalTargets>,
    /// A local lights' sample a 2x2 block: word, distance.
    pub(super) local_samples: wgpu::Buffer,
    /// The normal each hit is lit with and its sky sample (Rgba16Float;
    /// zero where no terrain hit is shown).
    pub normal: wgpu::Texture,
    /// The denoiser's history, this frame's and the last in turn
    /// (`denoised`'s parity), two words a pixel (rows of the frame): the
    /// sun's mean, the sky's mean and second moment, the sky's frames
    /// accumulated; the short histories, the sun's samples' weight
    /// accumulated (halves); the hits they are for: view depth, packed
    /// normal.
    pub(super) history: [wgpu::Buffer; 2],
    pub(super) history_short: [wgpu::Buffer; 2],
    pub(super) geometry: [wgpu::Buffer; 2],
    pub(super) right_history: Option<[wgpu::Buffer; 2]>,
    pub(super) right_history_short: Option<[wgpu::Buffer; 2]>,
    pub(super) right_geometry: Option<[wgpu::Buffer; 2]>,
    /// The filters' sun and sky and their variance (halves), in turn: the
    /// history's, the first pass's, the second's.
    pub(super) filtered: [wgpu::Buffer; 2],
    /// Frames denoised into these targets.
    pub(super) denoised: [u64; 2],
    /// A sun sample a 2x2 block: flags, distance, slope (Rgba32Uint).
    pub(super) sun_samples: wgpu::Texture,
    /// A sky visibility sample a 4x4 block: visibility, distance
    /// (Rg32Float).
    pub(super) sky_samples: wgpu::Texture,
    /// Hits no sample serves: count, pixels; their indirect workgroups.
    pub(super) fallbacks: wgpu::Buffer,
    pub(super) fallback_groups: wgpu::Buffer,
}

/// The denoised local lights: Helio's `local_visibility` (three words a
/// pixel: the tracked lights' tile slots, their visibility, a byte each;
/// the other slots' bits) and the tracked lights' history, this frame's
/// and the last in turn (four words a pixel).
pub struct LocalTargets {
    pub visibility: wgpu::Buffer,
    pub(super) history: [wgpu::Buffer; 2],
    pub(super) right_history: Option<[wgpu::Buffer; 2]>,
    /// The local lights' passes' indirect dispatch, and whether the scene
    /// had local lights this frame and the last (`local_gate`).
    pub(super) dispatch: wgpu::Buffer,
}

impl LocalTargets {
    pub(super) fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let buffer = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let history = [
            buffer("chunk local light history", 16),
            buffer("chunk local light history", 16),
        ];
        let dispatch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk local light dispatch"),
            size: 20,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        Self {
            visibility: buffer("chunk local lights", 12),
            history,
            right_history: None,
            dispatch,
        }
    }

    pub(super) fn ensure_right_history(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.right_history.is_some() {
            return;
        }
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let buffer = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        self.right_history = Some([
            buffer("chunk local light history right"),
            buffer("chunk local light history right"),
        ]);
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
            })
        };
        let a = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let s = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let sun = texture("chunk sun", size, wgpu::TextureFormat::Rgba16Float, s);
        let stochastic = texture(
            "chunk stochastic sun",
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            s,
        );
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let buffer = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let pair = |label: &str| [buffer(label, 8), buffer(label, 8)];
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
            sun_view: view(&sun),
            sun,
            stochastic_view: view(&stochastic),
            sun_walked: buffer("chunk walked sun", 4),
            sky: texture("chunk sky", size, wgpu::TextureFormat::R32Float, s),
            local_seen: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk local lights walked"),
                size: u64::from(size[0]) * u64::from(size[1]) * 8,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            local: None,
            history: pair("chunk shadow history"),
            history_short: pair("chunk shadow short history"),
            geometry: pair("chunk shadow history hits"),
            right_history: None,
            right_history_short: None,
            right_geometry: None,
            filtered: pair("chunk shadow filtered"),
            denoised: [0; 2],
            local_samples: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk local light samples"),
                size: u64::from(size[0].div_ceil(2)) * u64::from(size[1].div_ceil(2)) * 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            normal: texture("chunk normal", size, wgpu::TextureFormat::Rgba16Float, s),
            sun_samples: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("chunk sun samples"),
                size: wgpu::Extent3d {
                    width: size[0].div_ceil(2),
                    height: size[1].div_ceil(2),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: s,
                view_formats: &[],
            }),
            sky_samples: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("chunk sky samples"),
                size: wgpu::Extent3d {
                    width: size[0].div_ceil(4),
                    height: size[1].div_ceil(4),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg32Float,
                usage: s,
                view_formats: &[],
            }),
            fallbacks: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk sun fallbacks"),
                size: 4 + 4 * u64::from(size[0]) * u64::from(size[1]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            fallback_groups: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("chunk sun fallback workgroups"),
                size: 12,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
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
        });
        true
    }

    pub(super) fn ensure_right_history(&mut self, device: &wgpu::Device) {
        if self.right_history.is_some() {
            return;
        }
        let pixels = u64::from(self.size[0]) * u64::from(self.size[1]);
        let pair = |label: &str| {
            std::array::from_fn(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: pixels * 8,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
        };
        self.right_history = Some(pair("chunk shadow history right"));
        self.right_history_short = Some(pair("chunk shadow short history right"));
        self.right_geometry = Some(pair("chunk shadow history hits right"));
    }
}

pub(super) fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&Default::default())
}

/// Per-view GPU targets, cull/parameter scratch, and denoiser history for a
/// secondary [`RenderView`](helio_core::ViewKind::Capture) (e.g. a planar
/// reflection) reading from a shared [`super::ChunkWorld`].
pub struct CaptureState {
    pub(super) targets: Targets,
    pub(super) params: wgpu::Buffer,
    pub(super) vol_params: Vec<wgpu::Buffer>,
    pub(super) cross_params: Vec<wgpu::Buffer>,
    pub(super) cull_state: wgpu::Buffer,
    pub(super) cull_bins: wgpu::Buffer,
    pub(super) draw_list: wgpu::Buffer,
    pub(super) seed_args: wgpu::Buffer,
    pub(super) buried: wgpu::Buffer,
    pub(super) motions: wgpu::Buffer,
    pub(super) sun_requests: wgpu::Buffer,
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
            cross_params: Vec::new(),
            cull_state: buffer("voxel capture cull state", CULL_BYTES, s),
            cull_bins: buffer("voxel capture cull bins", slot_capacity as u64 * 4, s),
            draw_list: buffer("voxel capture draw list", slot_capacity as u64 * 4, s),
            seed_args: buffer(
                "voxel capture seed args",
                32,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
            buried: buffer("voxel capture buried", 32, s),
            motions: buffer("voxel capture motions", MAX_VOLUMES as u64 * 64, s),
            sun_requests: buffer(
                "voxel capture sun requests",
                SUN_REQUEST_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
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

    pub fn sun_view(&self) -> &wgpu::TextureView {
        &self.targets.sun_view
    }

    pub fn stochastic_view(&self) -> &wgpu::TextureView {
        &self.targets.stochastic_view
    }

    pub fn local_visibility(&self) -> Option<&wgpu::Buffer> {
        self.targets.local.as_ref().map(|l| &l.visibility)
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
        while self.cross_params.len() < volume_count {
            self.cross_params
                .push(make_param("voxel capture cross params"));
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
    pub scene_depth: Option<&'a wgpu::TextureView>,
    pub lights: Option<&'a SceneLights<'a>>,
}
