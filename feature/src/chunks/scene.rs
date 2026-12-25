//! Voxel materials drawn with the host's scene materials.
//!
//! Each voxel material's top, side and bottom may show a row of Helio's
//! material table (scene `MaterialRow` rows and the descriptor-indexed
//! texture table), which its volume names
//! ([`crate::engine::MaterialTextures`], published with the volume). The
//! publish stage then textures the terrain with those materials over the
//! faces' mean colours, so voxel terrain shades like any other Helio
//! surface (and graph-compiled materials flow through the same rows), and
//! what shades it without textures (global illumination, foliage's ground,
//! the far ground) agrees with it.
//!
//! Only on devices with texture binding arrays: elsewhere the faces' mean
//! colours are drawn.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, Texture, Value};
use helio_core::PortReads;
use helio_mats::MaterialTable;
use std::sync::Arc;

/// A frame's scene material resources, borrowed from the host's context.
#[derive(Clone, Copy)]
pub struct SceneMaterialInputs<'a> {
    /// `GpuMaterial` rows (the materials' table), indexed by scene material row.
    pub materials: &'a wgpu::Buffer,
    /// The descriptor-indexed texture table, `texture_capacity` long.
    pub texture_views: &'a [&'a wgpu::TextureView],
    /// The one sampler the table is read through.
    pub sampler: &'a wgpu::Sampler,
    /// The texture entries, two words per virtual id (`scene_texture_entries`).
    pub entries: &'a wgpu::Buffer,
    /// The material graphs' texture lists, bound after the entries.
    pub graph_textures: &'a wgpu::Buffer,
    /// Shared Ultra-Water terrain fields; optional when no authored shore map
    /// is active. The texture is a two-layer `shore`/`travel` RGBA32F array.
    pub water_shore_fields: Option<&'a wgpu::TextureView>,
    /// WaterSim's 32-byte shore uniform. `state.zw` is the map center relative
    /// to the current eye for chunk hit positions; `state.x` disables sampling
    /// when the map is absent.
    pub water_shore_params: Option<&'a wgpu::Buffer>,
    /// Changes whenever the buffer or any table entry does (a bind group is
    /// rebuilt only then).
    pub version: (u64, u64),
}

/// Texture table entries a device's binding arrays hold (the materials'
/// table, `helio_mats::MaterialBindingConfig`), or none where it has no
/// descriptor indexing.
pub fn texture_capacity(device: &wgpu::Device) -> Option<u32> {
    let binding = helio_mats::MaterialBindingConfig::for_device(device);
    // The publish shader uses groups 0..=3; without four groups the
    // textured/swash path cannot be created even if arrays are supported.
    (binding.uses_binding_arrays() && device.limits().max_bind_groups >= 4)
        .then_some(binding.max_textures as u32)
}

/// The lines of chunk_look.wgsl the scene materials replace: no scene surface,
/// and no demand to note for one (`scene_demand`: a block of 4 and no sweep).
pub(crate) const STUB: &str = "fn voxel_scene_surface(m: u32, face: u32, axis: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32, slant: f32, world_xz_from_eye: vec2<f32>) -> VoxelSceneSurface {\n    return VoxelSceneSurface(vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, vec3<f32>(0.0), 1.0, false);\n}\nfn voxel_scene_demand(m: u32, face: u32, axis: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32) {}\nfn voxel_demand_block() -> u32 { return 4u; }";

/// The draw source with the scene materials spliced in for a texture table
/// of `capacity` entries, their texture demand note (`texture_demand.wgsl`:
/// only `scene_demand` calls it) and Helio's specular anti-aliasing, which
/// they shade normal maps with.
pub(crate) fn scene_source(draw: &str, capacity: u32) -> String {
    let real = table_binding(capacity).lower_scene_texture_table(
        &helio_mats::inline_texture_demand(include_str!("../../shaders/scene_materials.wgsl")),
    ) + "\n"
        + helio_mats::SPECULAR_AA;
    format!(
        "enable wgpu_binding_array;\n{}",
        draw.replacen(STUB, &real, 1)
    )
}

/// The binding of the shore fields, after the table's own (2: the sampler, 3: the
/// textures, 4: the entries, 5: the graph texture lists). `scene_materials.wgsl`
/// repeats it; a test checks.
pub(crate) const SHORE_FIELDS_BINDING: u32 = 6;

/// The texture table's binding for a table of `capacity` entries: always
/// binding arrays (the scene materials need descriptor indexing, see
/// [`texture_capacity`]). Bound at 2 (the sampler), 3 (the textures), 4 (the entries) and 5 (the graph
/// texture lists).
pub(crate) fn table_binding(capacity: u32) -> helio_mats::MaterialBindingConfig {
    helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::BindingArray,
        max_textures: capacity as usize,
    }
}

pub(crate) fn layout_entries(capacity: u32) -> Vec<wgpu::BindGroupLayoutEntry> {
    let stages = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    let storage = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = vec![storage(1)];
    table_binding(capacity).append_layout_entries(&mut entries, 2, stages);
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: SHORE_FIELDS_BINDING,
        visibility: stages,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    });
    entries
}

/// The texture demand's group (3, bindings 1 and 2; `scene_materials.wgsl`): the
/// materials' table buffer of one word a slot, written by `scene_demand` only.
/// A group of its own beside the shore's uniform, which the shading
/// pipelines bind, so they bind nothing that records.
pub(crate) fn demand_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("chunk texture demand"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // The table's feedback parameters: which texel of each block this run
            // samples, and the block's side (`helio_mats::TextureFeedbackParams`).
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                        helio_mats::feedback::TextureFeedbackParams,
                    >() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Water's frame parameters use a separate group because WGPU forbids a
/// bind group from combining binding arrays with uniform-buffer bindings.
pub(crate) fn shore_params_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("chunk water shore parameters"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

/// A pass's ports of the frame's scene materials (the `materials` rows, the
/// descriptor-indexed texture table and the water's shore fields): voxel
/// terrain is textured by the same `MaterialRow`s as meshes.
#[derive(Clone, Copy)]
pub(crate) struct SceneMaterialPorts {
    materials: Port<Buffer>,
    pub(crate) table: Opt<Value<MaterialTable>>,
    shore_fields: Port<Texture>,
    shore_params: Port<Buffer>,
}

/// What [`SceneMaterialPorts`] read this frame, held for
/// [`SceneMaterials::inputs`] to borrow.
pub(crate) struct SceneMaterials {
    pub(crate) table: Arc<MaterialTable>,
    materials: helio_core::BufferHandle,
    shore_fields: Option<wgpu::TextureView>,
    shore_params: Option<wgpu::Buffer>,
}

impl SceneMaterialPorts {
    pub(crate) fn declare(io: &mut Io) -> Self {
        Self {
            materials: io.scene(helio_mats::MATERIALS),
            table: io.maybe("material_table", helio_mats::MATERIAL_TABLE),
            // Water draws after the terrain: last frame's fields.
            shore_fields: io.previous("water_shore_fields", helio_water_api::SHORE_FIELDS),
            shore_params: io.previous("water_shore_params", helio_water_api::SHORE_PARAMS),
        }
    }

    /// None in a frame without the table.
    pub(crate) fn read(&self, ctx: &helio_core::PassContext) -> Option<SceneMaterials> {
        let table = ctx.try_value(self.table)?;
        let materials = ctx.rows(self.materials)?;
        let shore_fields = ctx
            .reads()
            .is_bound(self.shore_fields)
            .then(|| ctx.view(self.shore_fields));
        let shore_params = ctx
            .reads()
            .is_bound(self.shore_params)
            .then(|| ctx.buffer(self.shore_params));
        Some(SceneMaterials {
            table,
            materials,
            shore_fields,
            shore_params,
        })
    }
}

impl SceneMaterials {
    /// Over `views` ([`MaterialTable::view_refs`] of [`Self::table`]).
    pub(crate) fn inputs<'a>(
        &'a self,
        views: &'a [&'a wgpu::TextureView],
    ) -> SceneMaterialInputs<'a> {
        let textures = self.table.bindings(views);
        SceneMaterialInputs {
            materials: &self.materials.buffer,
            texture_views: textures.texture_views,
            sampler: textures.sampler,
            entries: textures.entries,
            graph_textures: textures.graph_textures,
            water_shore_fields: self.shore_fields.as_ref(),
            water_shore_params: self.shore_params.as_ref(),
            version: (textures.version, self.materials.epoch),
        }
    }
}

struct CachedSceneGroup {
    version: (u64, u64),
    shore_fields: Option<wgpu::TextureView>,
    shore_params: Option<wgpu::Buffer>,
    materials: wgpu::BindGroup,
    shore: wgpu::BindGroup,
}

/// Shading with the host's scene materials: the layouts of groups 2 and 3 of
/// a source with them spliced in ([`scene_source`]), and the frame's bind
/// groups of them.
pub(crate) struct SceneState {
    pub layout: wgpu::BindGroupLayout,
    pub shore_params_layout: wgpu::BindGroupLayout,
    /// Entries of the texture table the pipelines are built for.
    pub capacity: u32,
    /// Bound when the frame has no water fields. `state.x` disables swash.
    swash_fallback_view: wgpu::TextureView,
    swash_fallback_params: wgpu::Buffer,
    /// The bind group of the inputs' version and bound shore resources.
    group: std::sync::Mutex<Option<CachedSceneGroup>>,
}

impl SceneState {
    /// On devices with texture binding arrays ([`texture_capacity`]).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        use wgpu::util::DeviceExt;
        let capacity = texture_capacity(device)?;
        let fallback = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Chunk Disabled Water Swash Fields"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Some(Self {
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("chunk scene materials"),
                entries: &layout_entries(capacity),
            }),
            shore_params_layout: shore_params_layout(device),
            capacity,
            swash_fallback_view: fallback.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Chunk Disabled Water Swash Fields View"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(2),
                ..Default::default()
            }),
            swash_fallback_params: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Chunk Disabled Water Swash Parameters"),
                contents: bytemuck::cast_slice(&[0.0f32; 8]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            group: std::sync::Mutex::new(None),
        })
    }

    /// Groups 2 and 3 over the frame's `inputs` (none: its texture table is
    /// larger than the pipelines' own).
    pub fn bind(
        &self,
        device: &wgpu::Device,
        cache: &helio_core::gpu_cache::GpuCache,
        inputs: SceneMaterialInputs<'_>,
    ) -> Option<(wgpu::BindGroup, wgpu::BindGroup)> {
        let i = inputs;
        if i.texture_views.len() > self.capacity as usize {
            return None;
        }
        let mut cached = self.group.lock().unwrap();
        let cache_hit = cached.as_ref().is_some_and(|entry| {
            entry.version == i.version
                && entry.shore_fields.as_ref() == i.water_shore_fields
                && entry.shore_params.as_ref() == i.water_shore_params
        });
        if !cache_hit {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 1,
                resource: i.materials.as_entire_binding(),
            }];
            table_binding(self.capacity).append_bind_group_entries(
                &mut entries,
                2,
                i.texture_views,
                i.sampler,
                i.entries,
                i.graph_textures,
            );
            entries.push(wgpu::BindGroupEntry {
                binding: SHORE_FIELDS_BINDING,
                resource: wgpu::BindingResource::TextureView(
                    i.water_shore_fields.unwrap_or(&self.swash_fallback_view),
                ),
            });
            let materials = cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk scene materials"),
                    layout: &self.layout,
                    entries: &entries,
                },
            );
            let shore = cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("chunk water shore parameters"),
                    layout: &self.shore_params_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: i
                            .water_shore_params
                            .unwrap_or(&self.swash_fallback_params)
                            .as_entire_binding(),
                    }],
                },
            );
            *cached = Some(CachedSceneGroup {
                version: i.version,
                shore_fields: i.water_shore_fields.cloned(),
                shore_params: i.water_shore_params.cloned(),
                materials,
                shore,
            });
        }
        cached
            .as_ref()
            .map(|entry| (entry.materials.clone(), entry.shore.clone()))
    }
}

#[cfg(test)]
mod tests {
    /// The shore fields sit right after the table's own bindings (sampler, textures, entries),
    /// which `scene_materials.wgsl` repeats as a literal.
    #[test]
    fn the_shore_fields_binding_follows_the_table() {
        assert_eq!(
            super::SHORE_FIELDS_BINDING,
            2 + super::table_binding(16).binding_count()
        );
        let wgsl = include_str!("../../shaders/scene_materials.wgsl");
        assert!(wgsl.contains(&format!(
            "@group(2) @binding({}) var water_shore_fields",
            super::SHORE_FIELDS_BINDING
        )));
    }

    #[test]
    fn scene_source_replaces_the_stub() {
        let draw = include_str!("../../shaders/chunk_look.wgsl").replace("\r\n", "\n");
        let stub = super::STUB;
        assert!(
            draw.contains("SCENE_MATERIALS"),
            "chunk_look.wgsl must contain SCENE_MATERIALS placeholder"
        );
        let with_stub = draw.replace("SCENE_MATERIALS", stub);
        assert!(with_stub.contains(stub));
        let patched = super::scene_source(&with_stub, 16);
        assert!(!patched.contains(stub), "scene_source must replace STUB");
        assert!(patched.contains("fn voxel_scene_surface("));
    }
}
