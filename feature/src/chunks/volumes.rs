//! A [`ChunkWorld`]'s volumes (`docs/chunk-octree.md#volumes`): each placed
//! world's generation (its terrain program's pipelines, footprint pool,
//! features and edits), residency state and draw parameters, beside the
//! chunk pool, planner and tracer they share; and drawing's layouts and
//! pipelines, built for each world form a volume brings.

use super::*;
use crate::shape::BlockShapes;
use crate::volume::VolumeTransform;
use helio_voxel_world::dunes::DuneGround;

/// A volume of a [`ChunkWorld`]: its index, the `volume` of its node keys
/// (`NodeKey::table_key` keeps it in bits 16 and up of the chunk table's
/// keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VolumeId(pub u16);

/// The most volumes a world holds at once (chunk keys keep 15 bits of it).
pub const MAX_VOLUMES: usize = 4096;

/// Generation pipelines of one terrain program and world form
/// (`generation_source`), shared by the volumes that have them.
pub(super) struct GenPipelines {
    pub tile_nodes: wgpu::ComputePipeline,
    pub tile_columns: wgpu::ComputePipeline,
    pub tile_caves: wgpu::ComputePipeline,
    pub tile_volumes: wgpu::ComputePipeline,
    pub tile_slope_nodes: wgpu::ComputePipeline,
    pub tile_slope_heights: wgpu::ComputePipeline,
    pub tile_slopes: wgpu::ComputePipeline,
    pub feature_block_quads: wgpu::ComputePipeline,
    pub feature_block_nodes: wgpu::ComputePipeline,
    pub feature_block_grounds: wgpu::ComputePipeline,
    pub feature_block_candidates: wgpu::ComputePipeline,
    pub tile_features: wgpu::ComputePipeline,
    pub chunk_columns: wgpu::ComputePipeline,
    /// (None in a smooth world.)
    pub chunk_cells: Option<wgpu::ComputePipeline>,
    pub chunk_build: wgpu::ComputePipeline,
    pub evict: wgpu::ComputePipeline,
}

impl GenPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        source: &str,
        smooth: bool,
        layouts: &generation::Layouts,
    ) -> Self {
        let module = helio_core::shader::module(device, "chunk generation", source);
        let compute = |entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(layouts.pipeline(generation::Stage::of(entry))),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let mut kernels = super::kernels::Kernels::new(device);
        let tile_nodes = kernels.add(|| compute("tile_nodes_main"));
        let tile_columns = kernels.add(|| compute("tile_columns_main"));
        let tile_caves = kernels.add(|| compute("tile_caves_main"));
        let tile_volumes = kernels.add(|| compute("tile_volumes_main"));
        let tile_slope_nodes = kernels.add(|| compute("tile_slope_nodes_main"));
        let tile_slope_heights = kernels.add(|| compute("tile_slope_heights_main"));
        let tile_slopes = kernels.add(|| compute("tile_slopes_main"));
        let feature_block_quads = kernels.add(|| compute("feature_block_quads_main"));
        let feature_block_nodes = kernels.add(|| compute("feature_block_nodes_main"));
        let feature_block_grounds = kernels.add(|| compute("feature_block_grounds_main"));
        let feature_block_candidates = kernels.add(|| compute("feature_block_candidates_main"));
        let tile_features = kernels.add(|| compute("tile_features_main"));
        let chunk_columns = kernels.add(|| {
            compute(if smooth {
                "smooth_columns_main"
            } else {
                "chunk_columns_main"
            })
        });
        let chunk_cells = (!smooth).then(|| kernels.add(|| compute("chunk_cells_main")));
        let chunk_build = kernels.add(|| compute("chunk_build_main"));
        let evict = kernels.add(|| compute("evict"));
        kernels.compile();
        Self {
            tile_nodes: tile_nodes.take(),
            tile_columns: tile_columns.take(),
            tile_caves: tile_caves.take(),
            tile_volumes: tile_volumes.take(),
            tile_slope_nodes: tile_slope_nodes.take(),
            tile_slope_heights: tile_slope_heights.take(),
            tile_slopes: tile_slopes.take(),
            feature_block_quads: feature_block_quads.take(),
            feature_block_nodes: feature_block_nodes.take(),
            feature_block_grounds: feature_block_grounds.take(),
            feature_block_candidates: feature_block_candidates.take(),
            tile_features: tile_features.take(),
            chunk_columns: chunk_columns.take(),
            chunk_cells: chunk_cells.map(|k| k.take()),
            chunk_build: chunk_build.take(),
            evict: evict.take(),
        }
    }
}

/// A volume's camera and sun views' parameters (`DrawParams`): each its
/// own buffer, as a frame's writes all land before its passes run.
pub(super) struct VolumeViews {
    pub camera: wgpu::Buffer,
    pub sun: wgpu::Buffer,
    /// The camera's view again for the passes in which it lights another
    /// volume's points (`ChunkWorld::draw`: shadows across volumes over its
    /// shadow's rectangle, GI rays, foliage probes).
    pub cross: wgpu::Buffer,
    /// The camera's view as ray streams walk the volume (`chunks::rays`):
    /// written with each camera draw, read until the next.
    pub rays: wgpu::Buffer,
}

/// One placed world of a [`ChunkWorld`].
pub(super) struct Volume {
    /// The host's name for it (`PickHit::volume`).
    pub tag: u64,
    pub index: u16,
    pub transform: VolumeTransform,
    /// Whether it has moved since it was added (rays of movable casters see
    /// it, `chunks::rays`; else those of static ones).
    pub movable: bool,
    /// The authored coordinate space slot it is in (0: the world): rays of
    /// another space do not see it (`chunks::rays`).
    pub space: u32,
    /// The transform each eye's last draw placed it with (its hits' motion
    /// from there), and where the eye was in its frame at the last update,
    /// with the transform then and when (its motion relative to the eye).
    pub drawn_transform: [Option<VolumeTransform>; 2],
    pub last_local_eye: Option<(DVec3, VolumeTransform, std::time::Instant)>,
    pub grid: Grid,
    /// Its solid cells' bounding radius about its origin (none: unbounded).
    pub bounds: Option<f64>,
    /// Base cells per face edge.
    pub face_cells: u32,
    /// Height over the datum above which nothing is solid (terrain,
    /// overhangs, edits), with a margin: rays rising past it end.
    pub ceiling: f64,
    /// Height over the datum below which nothing is seen (caves, digs),
    /// less a margin: where the sun's occlusion views end.
    pub floor: f64,
    /// What Solid nodes not added by a brush show where a ray
    /// meets them (`Planet::rock_material`). Its terrain is made at a spot
    /// for it (seconds on a busy processor), so it is worked out off the
    /// frame like the pipelines, and drawing waits for it with them.
    pub rock: std::sync::Arc<helio_core::compile::Compiling<Rock>>,
    /// The world's height range in base layers (the roots' estimate).
    pub height_layers: (i32, i32),
    pub gen: std::sync::Arc<helio_core::compile::Compiling<GenPipelines>>,
    pub world: wgpu::Buffer,
    pub terrain: wgpu::Buffer,
    /// Its terrain program's tables (`terrain_tables`: its planet's maps)
    /// and regions (`terrain_regions`: its streams), kept resident for the
    /// footprints it generates, and which regions a footprint reads.
    pub terrain_tables: std::sync::Arc<wgpu::Buffer>,
    pub regions: crate::engine::RegionPool,
    pub footprint_regions: super::region_keys::FootprintRegions,
    /// The volume layer's constants (`crate::volumes::VolumeConstants`).
    pub volumes: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    /// Its materials' blocks, as `materials` has them.
    pub shapes: BlockShapes,
    /// Whether its materials show any of the scene's (`set_appearance`).
    pub textured: bool,
    pub views: VolumeViews,
    /// Its footprint pool: columns, cave primitives
    /// (`crate::volumes::CAVE_SLOT_WORDS` a footprint), material slopes,
    /// feature placements and candidate blocks.
    pub tile_data: wgpu::Buffer,
    pub tile_cave_data: wgpu::Buffer,
    pub tile_slope_data: wgpu::Buffer,
    pub feature_set: wgpu::Buffer,
    pub tile_placements: wgpu::Buffer,
    pub feature_blocks: wgpu::Buffer,
    pub blocks: candidates::CandidateBlocks,
    pub features: crate::features::CompiledFeatures,
    pub has_features: bool,
    pub pool: SlotPool<Footprint>,
    pub pool_idle: super::idle::IdleTimer,
    pub pool_measured: Vec<Option<Quarters>>,
    /// The footprints its pool holds at most, and each one's placement
    /// bytes.
    pub pool_max: usize,
    pub placement_stride: u64,
    /// The edits classification and generation read, shared with the
    /// planner; the version it has not seen yet; the brushes' buffer and
    /// the faces it has room for; baked bricks on the GPU; which edits.
    pub edits: std::sync::Arc<EditView>,
    pub edits_unsent: Option<std::sync::Arc<EditView>>,
    pub brushes: wgpu::Buffer,
    pub brush_capacity: usize,
    pub brick_cache: BrickCache,
    pub edit_state: EditState,
    /// Nodes to generate again: under brushes that came or went (first,
    /// coarsest first), drawn ones the frame they change; under baked
    /// edits that changed, as budget allows.
    pub urgent: FxHashSet<NodeKey>,
    /// Urgent nodes' distances from the eye when first ranked.
    pub urgent_distance: FxHashMap<NodeKey, f64>,
    pub stale: FxHashSet<NodeKey>,
    /// Its dunes, and the ground they moved from under.
    pub dunes: DuneGround,
    pub blown: super::blown::Blown,
    /// Events for its next plan, its latest plan and what it was made for.
    pub events: Vec<residency::Event>,
    pub plan: residency::Plan,
    /// Nodes found empty that its plan may still want.
    pub found_empty: super::found_empty::FoundEmpty,
    pub planned_for: Option<residency::PlannedFor>,
    /// Nodes its plan wants and does not have (settling), and whether
    /// anything structural happened since it was planned.
    pub last_requests: usize,
}

impl Volume {
    /// The eye's position in the volume's frame.
    pub fn local_eye(&self, eye: DVec3) -> DVec3 {
        self.transform.to_local(eye)
    }

    /// `fp`'s columns are not kept: they are computed when it is next asked
    /// for. False, and they stay, where something of `frame` reads them.
    pub fn forget_columns(&mut self, fp: &Footprint, frame: u64) -> bool {
        match self.pool.forget(fp, frame) {
            Some(slot) => self.pool_measured[slot as usize] = None,
            None if self.pool.slots.contains_key(fp) => return false,
            None => {}
        }
        true
    }

    /// Whether anything waits to be generated for it.
    pub fn wants_generation(&self) -> bool {
        !self.urgent.is_empty()
            || !self.stale.is_empty()
            || !self.plan.requests.is_empty()
            || !self.blown.is_empty()
    }
}

/// A world's rock material ([`Volume::rock`]).
pub struct Rock(pub u8);

/// Drawing's bind group layouts, the same for every world form.
#[derive(Clone)]
pub(super) struct DrawLayouts {
    pub draw: wgpu::BindGroupLayout,
    pub trace: wgpu::BindGroupLayout,
    pub seed: wgpu::BindGroupLayout,
    pub resolve: wgpu::BindGroupLayout,
    /// [`Self::resolve`] with a portal chain's rows and aperture mask.
    pub resolve_portal: wgpu::BindGroupLayout,
    /// The cull writes the draw list the draw layout reads: its own layouts.
    pub cull: [wgpu::BindGroupLayout; 2],
    pub sky_sample: wgpu::BindGroupLayout,
    pub shade_normals: wgpu::BindGroupLayout,
    pub temporal: wgpu::BindGroupLayout,
    pub filter: wgpu::BindGroupLayout,
    pub resolve_sky: wgpu::BindGroupLayout,
    pub ground: wgpu::BindGroupLayout,
    /// The hits the texture demand reads (`scene_demand`), and the buffer it notes
    /// them in (group 3: `scene::demand_layout`).
    pub demand_hits: wgpu::BindGroupLayout,
    pub demand: wgpu::BindGroupLayout,
    /// A ray stream's traces and its surfaces (`chunks::rays`).
    pub rays: wgpu::BindGroupLayout,
    pub ray_occlusion: wgpu::BindGroupLayout,
    pub ray_surfaces: wgpu::BindGroupLayout,
    /// A lamp's shadow face (`super::shadow`).
    pub shadow_face: wgpu::BindGroupLayout,
}

impl DrawLayouts {
    pub(crate) fn draw_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        let all =
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        vec![
            uniform(0, all),
            storage(1, true, all),
            storage(2, true, all),
            storage(3, true, all),
            storage(4, true, all),
            storage(5, true, all),
            storage(6, true, all),
            uniform(7, all),
            storage(8, true, all),
            storage(9, false, c),
            storage(10, true, all),
            storage(11, true, all),
            storage(12, true, all),
            storage(14, true, all),
            storage(15, true, all),
            storage(16, true, all),
            storage(17, true, all),
            storage(18, true, all),
            storage(19, true, all),
        ]
    }

    /// What the camera's rays met, where a pixel's own ray starts
    /// (chunk_draw.wgsl `pixel_side`).
    fn picture_entry() -> wgpu::BindGroupLayoutEntry {
        texture_entry(
            7,
            wgpu::TextureSampleType::Uint,
            wgpu::ShaderStages::COMPUTE,
        )
    }

    pub(crate) fn rays_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        let read = |binding| storage(binding, true, c);
        let write = |binding| storage(binding, false, c);
        vec![
            read(67),
            read(68),
            write(69),
            uniform(71, c),
            uniform(72, c),
            write(73),
            write(74),
            read(75),
            Self::picture_entry(),
        ]
    }

    pub(crate) fn ray_occlusion_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        let read = |binding| storage(binding, true, c);
        let write = |binding| storage(binding, false, c);
        vec![
            read(67),
            read(68),
            write(69),
            uniform(71, c),
            uniform(72, c),
            uniform(62, c),
            super::sun_occlusion_maps_entry(63),
            read(65),
            write(66),
            Self::picture_entry(),
        ]
    }

    /// A lamp's shadow face (`chunk_draw.wgsl` 9).
    pub(crate) fn shadow_face_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        vec![
            uniform(71, c),
            uniform(72, c),
            wgpu::BindGroupLayoutEntry {
                binding: 90,
                visibility: c,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            },
            storage(91, false, c),
            storage(92, true, c),
            storage(93, true, c),
        ]
    }

    pub(crate) fn ray_surfaces_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        let read = |binding| storage(binding, true, c);
        let write = |binding| storage(binding, false, c);
        vec![
            read(67),
            read(68),
            write(69),
            write(70),
            uniform(71, c),
            uniform(72, c),
        ]
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let draw = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk draw"),
            entries: &Self::draw_entries(),
        });
        let trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk trace"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Uint, c),
                storage_texture(1, wgpu::TextureFormat::Rg32Uint),
                texture_entry(25, wgpu::TextureSampleType::Float { filterable: true }, c),
                sampler_entry(26, c),
                storage_texture(2, wgpu::TextureFormat::Rgba8Unorm),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: c,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::ReadWrite,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: c,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::ReadWrite,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // The meshes' depth: rays end at it.
                texture_entry(27, wgpu::TextureSampleType::Depth, c),
            ],
        });
        let seed = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk seed exits"),
            entries: &[
                texture_entry(
                    5,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::ShaderStages::FRAGMENT,
                ),
                texture_entry(
                    4,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::ShaderStages::FRAGMENT,
                ),
                storage(22, true, wgpu::ShaderStages::VERTEX),
                // The meshes' depth: boxes behind it are marked hidden.
                texture_entry(
                    27,
                    wgpu::TextureSampleType::Depth,
                    wgpu::ShaderStages::FRAGMENT,
                ),
            ],
        });
        let cull = [
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk cull frames"),
                entries: &[
                    uniform(0, c),
                    storage(1, true, c),
                    storage(2, true, c),
                    storage(11, true, c),
                ],
            }),
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk cull"),
                entries: &[
                    storage(17, true, c),
                    storage(18, false, c),
                    storage(19, false, c),
                    storage(20, false, c),
                    storage(21, false, c),
                ],
            }),
        ];
        let f = wgpu::ShaderStages::FRAGMENT;
        let resolve = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk depth resolve"),
            entries: &[
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(7, wgpu::TextureSampleType::Uint, f),
                texture_entry(14, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(28, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(25, wgpu::TextureSampleType::Float { filterable: true }, f),
                sampler_entry(26, f),
            ],
        });
        let resolve_portal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chunk portal resolve"),
            entries: &[
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(7, wgpu::TextureSampleType::Uint, f),
                texture_entry(14, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(28, wgpu::TextureSampleType::Float { filterable: false }, f),
                texture_entry(25, wgpu::TextureSampleType::Float { filterable: true }, f),
                sampler_entry(26, f),
                storage(50, true, f),
                storage(51, true, f),
                texture_entry(52, wgpu::TextureSampleType::Uint, f),
            ],
        });
        let hits = [
            texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }, c),
            texture_entry(7, wgpu::TextureSampleType::Uint, c),
        ];
        let scene_depth = texture_entry(27, wgpu::TextureSampleType::Depth, c);
        let float = |binding| {
            texture_entry(
                binding,
                wgpu::TextureSampleType::Float { filterable: false },
                c,
            )
        };
        let read = |binding| storage(binding, true, c);
        let write = |binding| storage(binding, false, c);
        Self {
            shade_normals: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk shade normals"),
                entries: &[
                    hits[0],
                    hits[1],
                    storage_texture(13, wgpu::TextureFormat::Rgba16Float),
                    float(16),
                    scene_depth,
                ],
            }),
            sky_sample: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk sky samples"),
                entries: &[
                    hits[0],
                    hits[1],
                    storage_texture(15, wgpu::TextureFormat::Rg32Float),
                ],
            }),
            // The sky denoiser: the hits, their normals and sky samples, and
            // the sky history (the last frame's read, this frame's written).
            temporal: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk sky history"),
                entries: &[
                    hits[0],
                    hits[1],
                    float(29),
                    read(42),
                    read(43),
                    write(44),
                    write(45),
                    write(48),
                ],
            }),
            filter: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk sky filter"),
                entries: &[hits[0], read(46), read(47), write(48)],
            }),
            resolve_sky: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk sky resolve"),
                entries: &[
                    hits[0],
                    hits[1],
                    float(29),
                    read(46),
                    read(47),
                    storage_texture(2, wgpu::TextureFormat::Rgba8Unorm),
                    storage_texture(49, wgpu::TextureFormat::R32Float),
                ],
            }),
            // Foliage ground probes: the probe frame, queries, hits, the
            // tiles.
            ground: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk ground probes"),
                entries: &[uniform(58, c), read(59), write(60), read(61)],
            }),
            // A nearest-hit stream's trace: its header, rays and hits, the
            // frame (its origin, the tracer's number), the eye
            // of the cut drawn last and the rays' and runs' starts; an
            // occlusion stream's: no starts, the sun's occlusion pages
            // instead (their frame, atlas and tables); the
            // surfaces' passes: no starts.
            rays: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel rays"),
                entries: &Self::rays_entries(),
            }),
            ray_occlusion: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel occlusion rays"),
                entries: &Self::ray_occlusion_entries(),
            }),
            shadow_face: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel shadow face"),
                entries: &Self::shadow_face_entries(),
            }),
            ray_surfaces: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel ray surfaces"),
                entries: &Self::ray_surfaces_entries(),
            }),
            demand_hits: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk texture demand hits"),
                entries: &[hits[0], hits[1], float(14)],
            }),
            demand: scene::demand_layout(device),
            draw,
            trace,
            seed,
            resolve,
            resolve_portal,
            cull,
        }
    }
}

impl Volume {
    /// Bytes of a footprint's columns (`tile_data`).
    fn tile_bytes(&self) -> u64 {
        Form::of(&self.grid).tile_columns() * 16
    }

    /// Bytes its footprint pool holds.
    pub fn pool_bytes(&self) -> u64 {
        let footprint = self.tile_bytes()
            + CAVE_SLOT_BYTES
            + SLOPE_STRIDE * 4
            + self.placement_stride;
        self.pool.len() as u64 * footprint
    }

    /// Its footprint pool doubled (up to its most): columns, caves, slopes
    /// and placements copied into buffers twice the size (submitted at
    /// once, before the update records anything), the new slots free.
    pub fn grow_footprints(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let size = (self.pool.len() * 2).min(self.pool_max);
        let n = size as u64;
        let mut encoder = device.create_command_encoder(&Default::default());
        let e = &mut encoder;
        self.tile_data = regrown(
            device,
            e,
            &self.tile_data,
            "chunk footprint columns",
            n * self.tile_bytes(),
        );
        self.tile_cave_data = regrown(
            device,
            e,
            &self.tile_cave_data,
            "chunk footprint caves",
            n * CAVE_SLOT_BYTES,
        );
        self.tile_slope_data = regrown(
            device,
            e,
            &self.tile_slope_data,
            "chunk footprint slopes",
            n * SLOPE_STRIDE * 4,
        );
        self.tile_placements = regrown(
            device,
            e,
            &self.tile_placements,
            "chunk footprint placements",
            (n * self.placement_stride).max(8),
        );
        queue.submit([encoder.finish()]);
        self.pool.grow(size);
        self.pool_measured.resize(size, None);
    }

    /// Shrinks the footprint pool back down to the initial lazy slab size once
    /// the volume has gone idle with no queued generation work.
    pub fn shrink_footprints(&mut self, device: &wgpu::Device) {
        let size = self.pool_max.clamp(1, super::FOOTPRINT_POOL_START);
        if self.pool.len() <= size {
            return;
        }
        let n = size as u64;
        let buffer = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        self.tile_data = buffer("chunk footprint columns", n * self.tile_bytes());
        self.tile_cave_data = buffer("chunk footprint caves", n * CAVE_SLOT_BYTES);
        self.tile_slope_data = buffer("chunk footprint slopes", n * SLOPE_STRIDE * 4);
        self.tile_placements = buffer(
            "chunk footprint placements",
            (n * self.placement_stride).max(8),
        );
        self.pool = super::SlotPool::new(size);
        self.pool_measured = vec![None; size];
    }
}

/// Drawing's pipelines for one world form (`draw_source`: spheres and
/// planes compile apart).
pub(super) struct DrawPipelines {
    pub seed_outside: wgpu::RenderPipeline,
    pub seed_inside: wgpu::RenderPipeline,
    /// The draw list built on the GPU (`cull_bin`, `cull_offsets`,
    /// `cull_scatter`).
    pub cull_bin: wgpu::ComputePipeline,
    pub cull_offsets: wgpu::ComputePipeline,
    pub cull_scatter: wgpu::ComputePipeline,
    /// The trace of the camera's rays (from the eye), of orthographic
    /// views' (`trace_ortho`: the sun's occlusion), and of the camera's
    /// counting each ray's steps (`trace_heat`: debug mode 32).
    pub trace: wgpu::ComputePipeline,
    pub trace_ortho: wgpu::ComputePipeline,
    pub trace_heat: wgpu::ComputePipeline,
    pub sky_sample: wgpu::ComputePipeline,
    pub shade_normals: wgpu::ComputePipeline,
    /// The sky occlusion denoiser (`chunk_draw.wgsl` 4b): history, two
    /// filter passes, and jitter-aware resolve into `out_sky`.
    pub temporal: wgpu::ComputePipeline,
    pub filter: [wgpu::ComputePipeline; 2],
    pub resolve_sky: wgpu::ComputePipeline,
    /// Foliage ground probes (the primary volume's, from where they are).
    pub ground_probe: wgpu::ComputePipeline,
    /// Names the draw source and the scene tables it is built for: what is
    /// compiled from [`Self::module`] is shared by it.
    pub key: u64,
    /// The draw source's module, for the passes lighting across volumes
    /// ([`CrossPipelines`]).
    pub module: wgpu::ShaderModule,
    pub publish: wgpu::RenderPipeline,
    /// [`Self::publish`] of a portal chain's view (`publish_portal`).
    pub publish_portal: wgpu::RenderPipeline,
    pub publish_portal_scene: Option<wgpu::RenderPipeline>,
    /// Opens rects of an orthographic view's exits (`trace_view`'s `open`).
    pub exits_open: wgpu::RenderPipeline,
    /// The publish with the host's scene materials (devices with texture
    /// binding arrays: `SceneState`'s layout), and its compiled shader module
    /// shared with `RayKernel::SurfaceFull`.
    pub publish_scene: Option<wgpu::RenderPipeline>,
    pub scene_module: Option<wgpu::ShaderModule>,
    /// The scene materials' texture demand (`scene_demand`), from the same module:
    /// what the voxel feedback pass runs in the frame's `Slot::Feedback`.
    pub scene_demand: Option<wgpu::ComputePipeline>,
}

impl DrawPipelines {
    /// The pipelines of `source` (a form's `draw_source`); with the scene
    /// materials' layout and table capacity, the textured publish too.
    pub fn new(
        device: &wgpu::Device,
        layouts: &DrawLayouts,
        source: &str,
        key: u64,
        scene: Option<&(wgpu::BindGroupLayout, u32, wgpu::BindGroupLayout)>,
    ) -> Self {
        let module = helio_core::shader::module(device, "chunk draw", source);
        let layout = |second: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layouts.draw), Some(second)],
                immediate_size: 0,
            })
        };
        let seed_layout = layout(&layouts.seed);
        let depth = |compare: wgpu::CompareFunction| {
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: Default::default(),
            })
        };
        let seed = |vertex: &str, fragment: &str| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(fragment),
                    layout: Some(&seed_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vertex),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        cull_mode: Some(wgpu::Face::Back),
                        front_face: wgpu::FrontFace::Ccw,
                        ..Default::default()
                    },
                    // The nearest box wins (`seed_box`).
                    depth_stencil: depth(helio_core::depth::NEARER),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &[Some(SEED_FORMAT.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chunk cull"),
            bind_group_layouts: &[Some(&layouts.cull[0]), Some(&layouts.cull[1])],
            immediate_size: 0,
        });
        let compute = |label: &str, layout: &wgpu::PipelineLayout, entry: &str, heat: bool| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: if heat { &[("STEP_HEAT", 1.0)] } else { &[] },
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        // Kernels that fill their workgroup tiles before reading them: no
        // zeroing first (naga zeroes workgroup memory from one invocation
        // while the others wait, longer than the kernels' own work).
        let tiled = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let trace_layout = layout(&layouts.trace);
        let sky_layout = layout(&layouts.sky_sample);
        let filter_layout = layout(&layouts.filter);
        let gbuffer_targets = helio_frame_api::gbuffer::TARGET_FORMATS.map(|format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        });
        let mut kernels = super::kernels::Kernels::new(device);
        let publish = kernels.add(|| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("chunk gbuffer"),
                    layout: Some(&layout(&layouts.resolve)),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("resolve_vertex"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    // `shadow` decided which hits show against the meshes' depth.
                    depth_stencil: depth(wgpu::CompareFunction::Always),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("publish"),
                        compilation_options: Default::default(),
                        targets: &gbuffer_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        });
        let publish_portal = kernels.add(|| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("chunk portal gbuffer"),
                    layout: Some(&layout(&layouts.resolve_portal)),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("portal_vertex"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    // Nearer than what the frame has there: other chains, and the
                    // meshes' occurrences.
                    depth_stencil: depth(helio_core::depth::NEARER_EQUAL),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("publish_portal"),
                        compilation_options: Default::default(),
                        targets: &gbuffer_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        });
        let exits_open = kernels.add(|| {
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("chunk exits open"),
                    layout: Some(
                        &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: None,
                            bind_group_layouts: &[],
                            immediate_size: 0,
                        }),
                    ),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("resolve_vertex"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("exits_open"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::R32Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                },
            )
        });
        // The publish again, textured by the host's scene materials, where
        // the device has texture binding arrays.
        let publish_scene = kernels.add(|| {
            scene.map(|(textures, capacity, shore_params)| {
                let capacity = *capacity;
                let module = helio_core::shader::module(
                    device,
                    "chunk draw (scene materials)",
                    &scene::scene_source(source, capacity),
                );
                let pipeline_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[
                            Some(&layouts.draw),
                            Some(&layouts.resolve),
                            Some(textures),
                            Some(shore_params),
                        ],
                        immediate_size: 0,
                    });
                let pipeline = helio_core::shader::create_render_pipeline(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("chunk gbuffer (scene materials)"),
                        layout: Some(&pipeline_layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("resolve_vertex"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: Default::default(),
                        depth_stencil: depth(wgpu::CompareFunction::Always),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("publish"),
                            compilation_options: Default::default(),
                            targets: &gbuffer_targets,
                        }),
                        multiview_mask: None,
                        cache: None,
                    },
                );
                let portal_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[
                            Some(&layouts.draw),
                            Some(&layouts.resolve_portal),
                            Some(textures),
                            Some(shore_params),
                        ],
                        immediate_size: 0,
                    });
                let portal = helio_core::shader::create_render_pipeline(
                    device,
                    wgpu::RenderPipelineDescriptor {
                        label: Some("chunk portal gbuffer (scene materials)"),
                        layout: Some(&portal_layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("portal_vertex"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: Default::default(),
                        depth_stencil: depth(helio_core::depth::NEARER_EQUAL),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("publish_portal"),
                            compilation_options: Default::default(),
                            targets: &gbuffer_targets,
                        }),
                        multiview_mask: None,
                        cache: None,
                    },
                );
                // The texture demand of the hits this publish shows: its own
                // layout (the hits, the scene table, the demand buffer), so
                // the shading pipeline above binds no demand.
                let demand = helio_core::shader::create_compute_pipeline(
                    device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some("chunk texture demand"),
                        layout: Some(&device.create_pipeline_layout(
                            &wgpu::PipelineLayoutDescriptor {
                                label: None,
                                bind_group_layouts: &[
                                    Some(&layouts.draw),
                                    Some(&layouts.demand_hits),
                                    Some(textures),
                                    Some(&layouts.demand),
                                ],
                                immediate_size: 0,
                            },
                        )),
                        module: &module,
                        entry_point: Some("scene_demand"),
                        compilation_options: Default::default(),
                        cache: None,
                    },
                );
                (pipeline, module, demand, portal)
            })
        });
        let seed_outside = kernels.add(|| seed("seed_vertex", "seed_fragment"));
        let seed_inside = kernels.add(|| seed("seed_vertex_inside", "seed_fragment_inside"));
        let cull_bin = kernels.add(|| compute("cull_bin", &cull_layout, "cull_bin", false));
        let cull_offsets =
            kernels.add(|| compute("cull_offsets", &cull_layout, "cull_offsets", false));
        let cull_scatter =
            kernels.add(|| compute("cull_scatter", &cull_layout, "cull_scatter", false));
        let trace = kernels.add(|| compute("chunk trace", &trace_layout, "trace", false));
        let trace_ortho =
            kernels.add(|| compute("chunk ortho trace", &trace_layout, "trace_ortho", false));
        let trace_heat = kernels.add(|| compute("chunk heat trace", &trace_layout, "trace", true));
        let sky_sample =
            kernels.add(|| compute("chunk sky samples", &sky_layout, "sky_sample", false));
        let shade_normals = kernels.add(|| {
            compute(
                "chunk shade normals",
                &layout(&layouts.shade_normals),
                "shade_normals",
                false,
            )
        });
        let temporal = kernels.add(|| {
            compute(
                "chunk sky history",
                &layout(&layouts.temporal),
                "temporal",
                false,
            )
        });
        let filter = kernels.add(|| {
            [
                tiled("chunk sky filter", &filter_layout, "filter_first"),
                tiled("chunk sky filter", &filter_layout, "filter_second"),
            ]
        });
        let resolve_sky = kernels.add(|| {
            tiled(
                "chunk sky resolve",
                &layout(&layouts.resolve_sky),
                "resolve",
            )
        });
        let ground_probe = kernels.add(|| {
            compute(
                "chunk ground probes",
                &layout(&layouts.ground),
                "ground_probe",
                false,
            )
        });
        kernels.compile();
        let (publish_scene, scene_module, scene_demand, publish_portal_scene) =
            match publish_scene.take() {
                Some((pipeline, module, demand, portal)) => {
                    (Some(pipeline), Some(module), Some(demand), Some(portal))
                }
                None => (None, None, None, None),
            };
        Self {
            seed_outside: seed_outside.take(),
            seed_inside: seed_inside.take(),
            cull_bin: cull_bin.take(),
            cull_offsets: cull_offsets.take(),
            cull_scatter: cull_scatter.take(),
            trace: trace.take(),
            trace_ortho: trace_ortho.take(),
            trace_heat: trace_heat.take(),
            sky_sample: sky_sample.take(),
            shade_normals: shade_normals.take(),
            temporal: temporal.take(),
            filter: filter.take(),
            resolve_sky: resolve_sky.take(),
            ground_probe: ground_probe.take(),
            publish: publish.take(),
            publish_portal: publish_portal.take(),
            publish_portal_scene,
            exits_open: exits_open.take(),
            publish_scene,
            scene_module,
            key,
            scene_demand,
            module,
        }
    }
}

impl CrossPipelines {
    /// The passes of a form whose draw source is `module` lighting other
    /// volumes' points: built once a world holds more than one volume
    /// (`ChunkWorld::pipelines_ready`), as their walks are long kernels to
    /// compile, which a world of one volume never runs.
    pub fn new(device: &wgpu::Device, layouts: &DrawLayouts, module: &wgpu::ShaderModule) -> Self {
        let compute = |label: &str, second: &wgpu::BindGroupLayout, entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layouts.draw), Some(second)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let mut kernels = super::kernels::Kernels::new(device);
        let ground_probe = kernels.add(|| {
            compute(
                "chunk ground probes across volumes",
                &layouts.ground,
                "ground_probe_cross",
            )
        });
        kernels.compile();
        Self {
            ground_probe: ground_probe.take(),
        }
    }
}

/// A volume's passes answering other volumes' queries: foliage's probes
/// entering it (`ChunkWorld::cross_volumes`).
pub(super) struct CrossPipelines {
    pub ground_probe: wgpu::ComputePipeline,
}

/// Footprints a world of `grid` has at every level (its pool never needs
/// more slots).
fn footprints_of(grid: &Grid) -> u64 {
    (0..grid.levels())
        .map(|l| {
            let n = residency::tiles_at(grid, l) as u64;
            n * n * grid.faces().len() as u64
        })
        .sum()
}

impl ChunkWorld {
    /// Add `planet` to the world placed by `transform`, named `tag` (what
    /// its hits report): its terrain program's generation pipelines
    /// (shared with volumes of the same program and form), its footprint
    /// pool (no larger than the footprints it has), its edits, and its
    /// planner. Its chunks share the world's pool.
    pub fn add_volume(
        &mut self,
        tag: u64,
        planet: &Planet,
        transform: VolumeTransform,
    ) -> VolumeId {
        let index = (0..self.volumes.len())
            .find(|&n| self.volumes[n].is_none() && !self.on_its_way(n as u16))
            .unwrap_or(self.volumes.len());
        assert!(
            index < MAX_VOLUMES,
            "a world holds {MAX_VOLUMES} volumes at most"
        );
        if index == self.volumes.len() {
            self.volumes.push(None);
        }
        let index16 = index as u16;
        let device = self.device.clone();
        let queue = self.queue.clone();
        let grid = *planet.grid();
        let program = planet.field().program();
        let world_form = Form::of(&grid);
        // Drawing's pipelines for its form.
        let form = world_form.index();
        // Compiled off the frame from now (PSO precaching): the world draws
        // and generates once they are ready (`ChunkWorld::pipelines_ready`).
        if self.pipelines[form].is_none() {
            let source = draw_source(world_form, self.counting);
            let layouts = self.layouts.clone();
            let scene = self
                .scene
                .as_ref()
                .map(|s| (s.layout.clone(), s.capacity, s.shore_params_layout.clone()));
            let tables = scene.as_ref().map(|(_, capacity, _)| *capacity);
            let key = crate::fingerprint::fnv64(format!("{tables:?} {source}").as_bytes());
            self.pipelines[form] = Some(helio_core::compile::Compiling::shared(
                &device,
                key,
                format!("voxel draw pipelines ({world_form})"),
                move |device| DrawPipelines::new(device, &layouts, &source, key, scene.as_ref()),
            ));
        }
        let gen_source = generation_source(world_form, &program, self.wide64);
        // Volumes of one terrain program and form share them.
        let gen_layouts = self.gen_layouts.clone();
        let gen = helio_core::compile::Compiling::shared(
            &device,
            crate::fingerprint::fnv64(gen_source.as_bytes()),
            "voxel generation pipelines",
            move |device| GenPipelines::new(device, &gen_source, world_form.smooth, &gen_layouts),
        );
        // (A copy of the world shares its recipe and what it made.)
        let rock = helio_core::compile::Compiling::shared(
            &device,
            planet.recipe_fingerprint(),
            "voxel world's rock",
            {
                let planet = planet.clone();
                move |_| Rock(planet.rock_material() as u8)
            },
        );
        let volume_constants = crate::engine::volume_constants(planet);
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let limits = device.limits();
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let features = planet.features();
        let placement_stride = features.stride as u64 * 8;
        // A lazy pool starting small and doubling up to the capacity's limit,
        // no more than the world has.
        let pool_max = (self.capacity.footprints as u64)
            .min(binding / (world_form.tile_columns() * 16))
            .min(binding / placement_stride.max(1))
            .min(footprints_of(&grid).max(1))
            .max(1) as usize;
        let pool_size = pool_max.min(FOOTPRINT_POOL_START);
        let g = s | wgpu::BufferUsages::COPY_SRC;
        // Brushes kept analytic: the large ones, then the recent ones.
        let edits = planet.edits();
        let view = std::sync::Arc::new(
            edit_view(
                planet,
                0,
                None,
                std::sync::Arc::new(classify::BrickIndex::new(&grid, &edits.baked, index16)),
            )
            .0,
        );
        let (brushes, brush_capacity) = brush_buffer(&device, &queue, &view.faces);
        let materials =
            crate::engine::material_table(&planet.field().appearance(), &[], planet.shapes());
        let params = |label: &str| {
            buffer(
                label,
                std::mem::size_of::<DrawParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
        };
        // The terrain's heights, its features standing over and sunk under
        // them.
        let height_layers = (
            (planet.min_terrain_height() / grid.voxel_size()).floor() as i32
                - 64
                - planet.features().below,
            (planet.max_terrain_height() / grid.voxel_size()).ceil() as i32
                + 64
                + planet.features().above,
        );
        // The batch's two-rate nodes, shared (one volume generates a
        // frame): the tiles', the scratch nodes, the tiles' slope lattice
        // rings, the block jobs' node quads, and the 8 a column's node words
        // read past the last, for the largest program.
        let node_bytes = (2 * TILE_BATCH as u64 * u64::from(crate::engine::TILE_NODES.pow(2))
            + u64::from(crate::engine::NODE_SCRATCH)
            + if features.is_empty() {
                0
            } else {
                4 * (candidates::BLOCK_JOBS * candidates::BLOCK_READS) as u64
            }
            + 8)
            * u64::from(crate::engine::node_words(&program))
            * 4;
        let job_bytes = super::DETAIL_JOBS as u64 * world_form.job_words() * 4;
        if job_bytes > self.cell_materials.size() {
            self.cell_materials = buffer(
                "chunk cell materials",
                job_bytes,
                wgpu::BufferUsages::STORAGE,
            );
        }
        if node_bytes > self.tile_node_data.size() {
            self.tile_node_data =
                buffer("chunk tile nodes", node_bytes, wgpu::BufferUsages::STORAGE);
        }
        let terrain_tables = self.shared_terrain_tables(&program);
        // Its planner from the next update (with that update's settings).
        self.unplanned.push(index16);
        self.motion_version += 1;
        self.drawn_set.set_volume(index16, grid);
        self.volumes[index] = Some(Volume {
            tag,
            index: index16,
            transform,
            movable: false,
            space: 0,
            drawn_transform: [None; 2],
            last_local_eye: None,
            grid,
            bounds: crate::volume::bounding_radius(planet),
            face_cells: grid.cells() as u32,
            ceiling: planet.outer_radius() - grid.radius() + CEILING_MARGIN,
            floor: planet.inner_radius() - grid.radius() - CEILING_MARGIN,
            rock,
            height_layers,
            gen,
            world: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk world"),
                contents: bytemuck::bytes_of(&WorldGpu::new(planet)),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            terrain: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk terrain"),
                contents: &terrain_bytes(&program),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            terrain_tables,
            regions: crate::engine::RegionPool::new(
                &device,
                &program,
                program
                    .regions
                    .as_ref()
                    .map_or(0, |r| REGION_BYTES / (4 * r.0.words().max(1))),
            ),
            footprint_regions: super::region_keys::FootprintRegions::new(
                planet,
                program.regions.clone(),
                features,
            ),
            volumes: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk volumes"),
                contents: bytemuck::bytes_of(&volume_constants),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            materials: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk materials"),
                contents: bytemuck::bytes_of(&*materials),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            shapes: planet.shapes().clone(),
            textured: false,
            views: VolumeViews {
                camera: params("chunk draw params"),
                sun: params("chunk sun params"),
                cross: params("chunk cross params"),
                rays: params("chunk ray params"),
            },
            tile_data: buffer(
                "chunk footprint columns",
                pool_size as u64 * world_form.tile_columns() * 16,
                g,
            ),
            tile_cave_data: buffer(
                "chunk footprint caves",
                pool_size as u64 * CAVE_SLOT_BYTES,
                g,
            ),
            tile_slope_data: buffer(
                "chunk footprint slopes",
                pool_size as u64 * SLOPE_STRIDE * 4,
                g,
            ),
            feature_set: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk features"),
                contents: bytemuck::cast_slice(&features.gpu_words()),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            tile_placements: buffer(
                "chunk footprint placements",
                (pool_size as u64 * placement_stride).max(8),
                g,
            ),
            feature_blocks: buffer(
                "chunk feature candidate blocks",
                candidates::words(features) as u64 * 4,
                s,
            ),
            blocks: candidates::CandidateBlocks::new(),
            features: features.clone(),
            has_features: !features.is_empty(),
            pool: SlotPool::new(pool_size),
            pool_idle: super::idle::IdleTimer::new(std::time::Instant::now()),
            pool_measured: vec![None; pool_size],
            pool_max,
            placement_stride,
            edits: view,
            edits_unsent: None,
            brushes,
            brush_capacity,
            brick_cache: BrickCache::new(
                &device,
                self.capacity.bricks.min((binding / BRICK_BYTES) as usize) as u32,
            ),
            edit_state: EditState::of(edits),
            urgent: FxHashSet::default(),
            urgent_distance: FxHashMap::default(),
            stale: FxHashSet::default(),
            dunes: planet.dunes(),
            blown: Default::default(),
            events: Vec::new(),
            plan: Default::default(),
            found_empty: Default::default(),
            planned_for: None,
            last_requests: 1,
        });
        if self.primary.is_none() {
            self.primary = Some(index16);
        }
        VolumeId(index16)
    }

    /// Whether something that names volume index `index` is still to come: a
    /// plan or a readback of a volume removed since. Another volume does not
    /// take the index before (it would take them for its own).
    fn on_its_way(&self, index: u16) -> bool {
        self.worker.plans(index)
            || self.readbacks.iter().any(|r| {
                r.footprints.iter().any(|fp| fp.volume == index)
                    || r.chunks.iter().any(|(key, ..)| key.volume == index)
            })
    }

    /// Remove volume `id`: its chunks go back to the pool, its nodes leave
    /// the cut.
    pub fn remove_volume(&mut self, id: VolumeId) {
        let Some(vol) = self
            .volumes
            .get_mut(usize::from(id.0))
            .and_then(Option::take)
        else {
            return;
        };
        if !self.unplanned.contains(&vol.index) {
            self.worker.remove_volume(vol.index);
        }
        self.unplanned.retain(|&u| u != vol.index);
        self.motion_version += 1;
        let keys: Vec<NodeKey> = self
            .nodes
            .keys()
            .filter(|k| k.volume == vol.index)
            .copied()
            .collect();
        for key in keys {
            if let Some(old) = self.remove_resident(key) {
                self.dropped.push(old.slot);
            }
        }
        // Its nodes leave the cut the next update.
        let drawn: Vec<NodeKey> = self.drawn_set.nodes_of(vol.index);
        self.removed_drawn.extend(drawn);
        if self.primary == Some(vol.index) {
            self.primary = self.volumes.iter().flatten().map(|v| v.index).next();
        }
        self.ground_placed.remove(&vol.index);
    }

    /// Place volume `id` by `transform` (from the next draw; its hits' motion
    /// since the last draw is that between them).
    pub fn set_transform(&mut self, id: VolumeId, transform: VolumeTransform) {
        if let Some(vol) = self.volume_mut(id) {
            vol.movable |= vol.transform != transform;
            vol.transform = transform;
        }
    }

    /// Volume `id` is authored in coordinate space slot `space` (0: the
    /// world; `pulsar_scene_model::frames::space_of`): a ray stream's rays
    /// of another space do not see it.
    pub fn set_space(&mut self, id: VolumeId, space: u32) {
        if let Some(vol) = self.volume_mut(id) {
            vol.space = space;
        }
    }

    /// Where volume `id` is.
    pub fn transform(&self, id: VolumeId) -> Option<VolumeTransform> {
        self.volume(id).map(|v| v.transform)
    }

    /// The volumes held, in index order: id and tag.
    pub fn volume_ids(&self) -> Vec<(VolumeId, u64)> {
        self.volumes
            .iter()
            .flatten()
            .map(|v| (VolumeId(v.index), v.tag))
            .collect()
    }

    /// Each volume's residency (diagnostics): its id and tag, resident
    /// chunks, drawn chunks, and nodes its plan waits for.
    pub fn volume_stats(&self) -> Vec<(VolumeId, u64, usize, usize, usize)> {
        self.volumes
            .iter()
            .flatten()
            .map(|v| {
                let resident = self.nodes.keys().filter(|k| k.volume == v.index).count();
                let drawn = self
                    .drawn_set
                    .list
                    .iter()
                    .filter(|c| (self.slot_keys[c.slot as usize][0] >> 16) as u16 == v.index)
                    .count();
                (VolumeId(v.index), v.tag, resident, drawn, v.plan.waiting)
            })
            .collect()
    }

    /// The volume foliage tiles and GI probes are placed in (in f64, its
    /// cells): the one whose surface is nearest the eye (`follow_eye`), the
    /// first added before an update has seen the eye. The others light
    /// them where they reach (`ChunkWorld::draw`, `probe_ground`).
    pub fn primary(&self) -> Option<VolumeId> {
        self.primary.map(VolumeId)
    }

    /// The primary volume for an eye at `eye` (world): the volume whose
    /// ground the eye is nearest (the distance from its terrain's height
    /// range, `height_layers`; past a plane's edges, from them too), kept
    /// until another's is nearer by half (no switching back and forth
    /// between two about as near; an eye in two volumes' ranges keeps the
    /// one it had).
    pub(super) fn follow_eye(&mut self, eye: DVec3) {
        let surface = |v: &Volume| {
            let local = v.transform.to_local(eye);
            let h = v.grid.height(local);
            let voxel = v.grid.voxel_size();
            let (lo, hi) = (
                f64::from(v.height_layers.0) * voxel,
                f64::from(v.height_layers.1) * voxel,
            );
            let height = (lo - h).max(h - hi).max(0.0);
            if v.grid.shape() != crate::grid::Shape::Plane {
                return height;
            }
            let half = f64::from(v.grid.cells()) * v.grid.voxel_size() * 0.5;
            let out = (local.x.abs() - half)
                .max(0.0)
                .hypot((local.z.abs() - half).max(0.0));
            height.hypot(out)
        };
        let Some((best, nearest)) = self
            .volumes
            .iter()
            .flatten()
            .map(|v| (v.index, surface(v)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return;
        };
        let current = self
            .primary
            .and_then(|p| self.volumes[usize::from(p)].as_ref())
            .map(surface);
        if current.is_none_or(|c| nearest < 0.5 * c) {
            self.primary = Some(best);
        }
    }

    fn shared_terrain_tables(
        &mut self,
        program: &crate::terrain::TerrainProgram,
    ) -> std::sync::Arc<wgpu::Buffer> {
        self.terrain_tables
            .retain(|entry| entry.source.strong_count() > 0 && entry.buffer.strong_count() > 0);
        let ptr = std::sync::Arc::as_ptr(&program.tables);
        if let Some(buffer) = self
            .terrain_tables
            .iter()
            .find(|entry| std::ptr::eq(entry.source.as_ptr(), ptr))
            .and_then(|entry| entry.buffer.upgrade())
        {
            return buffer;
        }
        let buffer = std::sync::Arc::new(crate::engine::tables_buffer(&self.device, program));
        self.terrain_tables.push(super::SharedTable {
            source: std::sync::Arc::downgrade(&program.tables),
            buffer: std::sync::Arc::downgrade(&buffer),
        });
        buffer
    }

    pub(super) fn volume(&self, id: VolumeId) -> Option<&Volume> {
        self.volumes.get(usize::from(id.0)).and_then(Option::as_ref)
    }

    pub(super) fn volume_mut(&mut self, id: VolumeId) -> Option<&mut Volume> {
        self.volumes
            .get_mut(usize::from(id.0))
            .and_then(Option::as_mut)
    }

    /// Volume `index` taken out to work on it beside the world's shared
    /// state ([`Self::put_volume`] puts it back).
    pub(super) fn take_volume(&mut self, index: u16) -> Option<Volume> {
        self.volumes
            .get_mut(usize::from(index))
            .and_then(Option::take)
    }

    pub(super) fn put_volume(&mut self, vol: Volume) {
        let at = usize::from(vol.index);
        self.volumes[at] = Some(vol);
    }

    /// Indices of the volumes held.
    pub(super) fn volume_indices(&self) -> Vec<u16> {
        self.volumes.iter().flatten().map(|v| v.index).collect()
    }
}

#[cfg(test)]
mod ray_layout_tests {
    use super::*;

    #[test]
    fn voxel_ray_kernels_match_hand_written_layouts() {
        let source = super::draw_source(Form::ALL[0], false);
        let draw = DrawLayouts::draw_entries();
        let rays = DrawLayouts::rays_entries();
        let occ = DrawLayouts::ray_occlusion_entries();
        let surf = DrawLayouts::ray_surfaces_entries();
        for entry in ["ray_enter_nearest", "ray_nearest", "ray_enter_runs"] {
            helio_core::shader::reflection::verify_entry_layout(
                &source,
                entry,
                &[(0, &draw), (1, &rays)],
            )
            .unwrap_or_else(|e| panic!("{e}"));
        }
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "ray_occlusion",
            &[(0, &draw), (1, &occ)],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        helio_core::shader::reflection::verify_entry_layout(
            &source,
            "shadow_face",
            &[(0, &draw), (1, &DrawLayouts::shadow_face_entries())],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        for entry in ["ray_surface", "ray_surface_full"] {
            helio_core::shader::reflection::verify_entry_layout(
                &source,
                entry,
                &[(0, &draw), (1, &surf)],
            )
            .unwrap_or_else(|e| panic!("{e}"));
        }
    }
}
