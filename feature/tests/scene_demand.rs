//! The terrain's texture feedback: which entries of the draw shader record the
//! mip each scene texture is read at, and where the buffer they record in is
//! bound. The terrain's shading (`publish`, the ray surfaces) never records: a
//! shader with a storage write has side effects, which switches off early
//! work, so only `scene_demand`, a compute entry the voxel feedback pass runs
//! in the frame's `Slot::Feedback` over one pixel of each 4x4 block, touches
//! the buffer (`helio_mats::feedback`). The GPU side of this (the levels it
//! records for a face's textures) is in `tests/chunks.rs`.

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

const TEXTURED: &str = "chunk draw (scene materials) (sphere)";
const FLAT: &str = "chunk draw (sphere)";

fn validated(label: &str) -> (naga::Module, ModuleInfo) {
    let sources = helio_pass_voxel_planet::engine::validation_sources();
    let (_, source) = sources
        .iter()
        .find(|(name, _)| name == label)
        .unwrap_or_else(|| panic!("no composed shader named {label}"));
    let source = helio_core::shader::resolve_with(
        source,
        &[
            helio_mats::SPECULAR_AA_SNIPPET,
            helio_light_api::SUN_OCCLUSION_SNIPPET,
        ],
    )
    .into_owned();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{label}:\n{}", e.emit_to_string(&source)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
    (module, info)
}

#[test]
fn only_the_demand_entry_records_and_its_buffer_is_in_group_three_beside_the_shore_uniform() {
    let (module, info) = validated(TEXTURED);
    let (handle, demand) = module
        .global_variables
        .iter()
        .find(|(_, global)| global.name.as_deref() == Some("texture_demand"))
        .expect("the textured draw declares the demand buffer");
    let binding = demand.binding.as_ref().expect("a resource binding");
    assert_eq!(
        (binding.group, binding.binding),
        (3, 1),
        "group 3, with the shore's uniform at binding 0 (a uniform cannot share group 2 with the table's binding array)"
    );
    assert!(
        matches!(
            demand.space,
            naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE)
        ),
        "{:?}",
        demand.space
    );
    let mut recording = Vec::new();
    for (index, entry) in module.entry_points.iter().enumerate() {
        if !info.get_entry_point(index)[handle].is_empty() {
            recording.push(entry.name.as_str());
        }
    }
    assert_eq!(
        recording,
        ["scene_demand"],
        "the entries reaching the demand buffer: shading must not record"
    );
}

#[test]
fn the_demand_entry_is_a_compute_kernel_of_8x8_threads_over_blocks_of_pixels() {
    for label in [TEXTURED, FLAT] {
        let (module, _) = validated(label);
        let entry = module
            .entry_points
            .iter()
            .find(|entry| entry.name == "scene_demand")
            .unwrap_or_else(|| panic!("{label} has no scene_demand entry"));
        assert_eq!(entry.stage, naga::ShaderStage::Compute, "{label}");
        assert_eq!(entry.workgroup_size, [8, 8, 1], "{label}");
    }
}

#[test]
fn a_form_without_scene_materials_has_nothing_to_record() {
    let (module, _) = validated(FLAT);
    assert!(
        !module
            .global_variables
            .iter()
            .any(|(_, global)| global.name.as_deref() == Some("texture_demand")),
        "the flat draw declares no demand buffer"
    );
}
