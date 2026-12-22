//! Voxel materials drawn with the host's scene materials.
//!
//! A host that owns Helio's material table (scene `MaterialRow` rows
//! and the descriptor-indexed texture table) maps each voxel material id to
//! scene material rows, one for the top, side and bottom faces. The publish
//! stage then textures the terrain with those materials instead of the
//! flat appearance table's colours, so voxel terrain shades like any other
//! Helio surface (and graph-compiled materials flow through the same rows).
//!
//! Only on devices with texture binding arrays: elsewhere the map is
//! ignored and the flat appearance is drawn.

use bytemuck::{Pod, Zeroable};

/// Voxel material slots (`engine::MATERIALS`).
pub const SLOTS: usize = crate::terrain::MATERIALS;

/// No scene material: the flat appearance colour.
pub const NO_MATERIAL: u32 = u32::MAX;

/// Which scene material rows each voxel material shows on its faces, and
/// how large its textures are in the world.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct VoxelMaterialMap {
    /// Per voxel material: scene material rows of its top, side and bottom
    /// faces (`NO_MATERIAL`: flat), and the side of a texture in the world
    /// (metres, f32 bits; 0: one voxel).
    pub faces: [[u32; 4]; SLOTS],
}

impl Default for VoxelMaterialMap {
    fn default() -> Self {
        Self {
            faces: [[NO_MATERIAL; 4]; SLOTS],
        }
    }
}

impl VoxelMaterialMap {
    /// Voxel material `material` shows scene material rows `top`, `side`
    /// and `bottom`, a texture spanning `tile_m` metres (to the nearest
    /// whole number of voxels; 0: one voxel, a block's face). Textures run
    /// on across voxels, so a world of small voxels shows its surfaces at
    /// their size, not a texture a voxel.
    pub fn set(&mut self, material: u32, top: u32, side: u32, bottom: u32, tile_m: f32) {
        self.faces[material as usize % SLOTS] = [top, side, bottom, tile_m.max(0.0).to_bits()];
    }
}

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

/// How a host reads this frame's scene materials from its pass context.
pub type SceneMaterialSource = Box<
    dyn for<'b> Fn(&helio_core::PassContext<'b>) -> Option<SceneMaterialInputs<'b>> + Send + Sync,
>;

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

/// The lines of chunk_draw.wgsl the scene materials replace: no scene surface,
/// and no demand to note for one (`scene_demand`: a block of 4 and no sweep).
pub(crate) const STUB: &str = "fn voxel_scene_surface(m: u32, axis: u32, sign: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32, slant: f32, world_xz_from_eye: vec2<f32>) -> VoxelSceneSurface {\n    return VoxelSceneSurface(vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, vec3<f32>(0.0), false);\n}\nfn voxel_scene_demand(m: u32, axis: u32, sign: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32) {}\nfn voxel_demand_block() -> u32 { return 4u; }";

/// chunk_draw.wgsl with the scene materials spliced in for a texture table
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
    let mut entries = vec![storage(0), storage(1)];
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

/// The frame's scene materials as Helio publishes them (the `materials`
/// rows and the descriptor-indexed texture table), for
/// [`ChunkPass::set_scene_materials`](super::pass::ChunkPass::set_scene_materials):
/// voxel terrain textured by the same `MaterialRow`s as meshes.
pub fn helio_scene_materials() -> SceneMaterialSource {
    Box::new(|ctx| {
        let textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures())?;
        let materials = ctx.scene_buffers.get(helio_mats::MATERIALS.key())?;
        let water_shore_fields = ctx.registry.texture_binding("water_shore_fields");
        let water_shore_params = ctx.registry.buffer_binding("water_shore_params");
        Some(SceneMaterialInputs {
            materials: &materials.buffer,
            texture_views: textures.texture_views,
            sampler: textures.sampler,
            entries: textures.entries,
            graph_textures: textures.graph_textures,
            water_shore_fields,
            water_shore_params,
            version: (textures.version, materials.epoch),
        })
    })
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
    fn scene_source_replaces_chunk_draw_stub() {
        let draw = include_str!("../../shaders/chunk_draw.wgsl").replace("\r\n", "\n");
        let stub = super::STUB;
        assert!(
            draw.contains("SCENE_MATERIALS"),
            "chunk_draw.wgsl must contain SCENE_MATERIALS placeholder"
        );
        let with_stub = draw.replace("SCENE_MATERIALS", stub);
        assert!(with_stub.contains(stub));
        let patched = super::scene_source(&with_stub, 16);
        assert!(!patched.contains(stub), "scene_source must replace STUB");
        assert!(patched.contains("fn voxel_scene_surface("));
    }
}
