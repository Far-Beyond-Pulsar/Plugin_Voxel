//! Which of generation's buffers each of its kernels is bound.
//!
//! The kernels share one shader (`chunk_generate.wgsl`, `chunk_smooth.wgsl`)
//! and its binding numbers, over some forty buffers. A Metal shader stage takes
//! 31 buffers in all, two of them wgpu's own, so each [`Stage`] of generation
//! has a layout of the buffers its kernels use.

use super::*;

/// The kernels that are bound together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    /// Footprints: nodes, columns, slopes, caves and feature placements.
    Footprints,
    /// A chunk's columns and its detail cells, from its footprint, the edits
    /// and the terrain program.
    Columns,
    /// A chunk's bricks, leaves and details from its columns, and the leaves
    /// of evicted chunks given back.
    Build,
}

impl Stage {
    pub const ALL: [Self; 3] = [Self::Footprints, Self::Columns, Self::Build];

    /// The stage of the kernel with entry point `entry`.
    pub fn of(entry: &str) -> Self {
        match entry {
            "chunk_build_main" | "evict" => Self::Build,
            "chunk_columns_main" | "smooth_columns_main" | "chunk_cells_main" => Self::Columns,
            _ => Self::Footprints,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Footprints => "chunk footprint generation",
            Self::Columns => "chunk column generation",
            Self::Build => "chunk build",
        }
    }

    /// The bindings its kernels use. Those that evaluate the terrain program
    /// have all it may read (its nodes, tables and regions: 25, 40, 41).
    fn bindings(self) -> &'static [u32] {
        match self {
            Self::Footprints => &[1, 2, 3, 4, 16, 18, 25, 26, 34, 35, 36, 37, 39, 40, 41],
            Self::Columns => &[
                1, 2, 3, 4, 5, 6, 7, 8, 14, 16, 18, 22, 23, 25, 26, 28, 34, 36, 37, 38, 40, 41,
            ],
            Self::Build => &[
                1, 2, 3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 24, 27, 28, 29, 30,
                31, 32, 33,
            ],
        }
    }

    pub fn layout_entries(self) -> Vec<wgpu::BindGroupLayoutEntry> {
        let c = wgpu::ShaderStages::COMPUTE;
        self.bindings()
            .iter()
            .map(|&binding| match binding {
                1 | 16 | 18 => uniform(binding, c),
                2 | 5 | 7 | 8 | 21 | 22 | 23 | 36 | 40 | 41 => storage(binding, true, c),
                _ => storage(binding, false, c),
            })
            .collect()
    }
}

/// The stages' layouts, shared by every volume's pipelines.
#[derive(Clone)]
pub(super) struct Layouts([(wgpu::BindGroupLayout, wgpu::PipelineLayout); 3]);

impl Layouts {
    pub fn new(device: &wgpu::Device) -> Self {
        Self(Stage::ALL.map(|stage| {
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(stage.label()),
                entries: &stage.layout_entries(),
            });
            let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(stage.label()),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            (group, pipeline)
        }))
    }

    pub fn pipeline(&self, stage: Stage) -> &wgpu::PipelineLayout {
        &self.0[stage as usize].1
    }
}

impl ChunkWorld {
    /// The buffers `stage` generates `vol`'s chunks with.
    pub(super) fn gen_group(&self, vol: &volumes::Volume, stage: Stage) -> wgpu::BindGroup {
        let buffer = |binding| match binding {
            1 => &vol.world,
            2 => &self.tile_jobs,
            3 => &vol.tile_data,
            4 => &self.tile_ranges,
            5 => &self.chunk_jobs,
            6 => &self.column_masks,
            7 => &vol.brushes,
            8 => &self.refs_buffer,
            9 => &self.chunk_meta,
            10 => &self.mids,
            11 => &self.mid_leaves,
            12 => &self.leaves,
            13 => &self.leaf_alloc,
            14 => &self.column_materials,
            15 => &self.leaf_materials,
            16 => &vol.terrain,
            17 => &self.mid_materials,
            18 => &vol.volumes,
            19 => &self.job_results,
            20 => &self.free_pages,
            21 => &self.evictions_buffer,
            22 => &self.baked_refs_buffer,
            23 => &vol.brick_cache.buffer,
            24 => &self.leaf_pages,
            25 => &self.tile_node_data,
            26 => &vol.tile_cave_data,
            27 => &self.leaf_normals,
            28 => &self.cell_materials,
            29 => &self.detail_pages,
            30 => &self.detail_cells,
            31 => &self.detail_alloc,
            32 => &self.detail_free,
            33 => &self.slot_details,
            34 => &vol.tile_slope_data,
            35 => &self.slope_lattice,
            36 => &vol.feature_set,
            37 => &vol.tile_placements,
            38 => &self.job_features,
            39 => &vol.feature_blocks,
            40 => &vol.terrain_tables,
            41 => vol.regions.buffer(),
            _ => unreachable!("generation has no binding {binding}"),
        };
        let entries: Vec<_> = stage
            .bindings()
            .iter()
            .map(|&binding| entry(binding, buffer(binding)))
            .collect();
        self.gpu_cache.bind_group(
            &self.device,
            &wgpu::BindGroupDescriptor {
                label: Some(stage.label()),
                layout: &self.gen_layouts.0[stage as usize].0,
                entries: &entries,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel finds the buffers it uses in its stage's layout, as it
    /// uses them, no stage has a buffer that none of its kernels uses, and
    /// each fits a Metal shader stage (no GPU needed).
    #[test]
    fn a_stage_has_what_its_kernels_use() {
        let program = crate::Planet::new(crate::PlanetRecipe::default())
            .unwrap()
            .field()
            .program();
        // What a terrain program may read, whether this one does or not.
        let of_programs = [1, 16, 18, 25, 40, 41];
        let mut used = Stage::ALL.map(|_| of_programs.to_vec());
        for form in Form::ALL {
            let source = generation_source(form, &program, false);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{form}: {}", e.emit_to_string(&source)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            for (at, kernel) in module.entry_points.iter().enumerate() {
                let stage = Stage::of(&kernel.name);
                let layout = stage.layout_entries();
                for (handle, global) in module.global_variables.iter() {
                    let Some(place) = &global.binding else {
                        continue;
                    };
                    if info.get_entry_point(at)[handle].is_empty() {
                        continue;
                    }
                    let c = wgpu::ShaderStages::COMPUTE;
                    let wanted = match global.space {
                        naga::AddressSpace::Uniform => uniform(place.binding, c),
                        naga::AddressSpace::Storage { access } => storage(
                            place.binding,
                            !access.contains(naga::StorageAccess::STORE),
                            c,
                        ),
                        space => panic!("{:?} is in {space:?}", global.name),
                    };
                    assert!(
                        layout.contains(&wanted),
                        "{} ({form}) uses {:?}, which {stage:?} does not have so",
                        kernel.name,
                        global.name
                    );
                    used[stage as usize].push(place.binding);
                }
            }
        }
        for (stage, used) in Stage::ALL.into_iter().zip(used) {
            assert!(stage.bindings().len() as u32 <= helio_core::METAL_STAGE_BUFFERS);
            let idle: Vec<_> = stage
                .bindings()
                .iter()
                .filter(|binding| !used.contains(binding))
                .collect();
            assert!(idle.is_empty(), "no kernel of {stage:?} uses {idle:?}");
        }
    }
}
