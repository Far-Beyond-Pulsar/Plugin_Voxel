//! Helio's voxel meadow is a level's foliage: every row of it, tall stands
//! included, comes back from its component bit for bit.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;
// The kinds a voxel world composes register through their roots.
use foliage_plugin as _;

use foliage_component::PlantType;

#[test]
fn the_engine_meadow_is_authored_foliage() {
    let meadow = helio_pass_voxel_planet::meadow::meadow().with_tall_stands();
    for row in &meadow.types {
        let row = helio_pass_foliage_place::GpuFoliageType::from(*row);
        let plant = PlantType::from_type(&row);
        let derived: helio_pass_foliage_place::GpuFoliageType =
            plant.type_row().expect("a procedural kind").into();
        // The plant type's rows carry no impostor (the meadow's is unused).
        let derived = helio_pass_foliage_place::GpuFoliageType {
            mesh_or_impostor_id: row.mesh_or_impostor_id,
            ..derived
        };
        assert_eq!(
            bytemuck::bytes_of(&derived),
            bytemuck::bytes_of(&row),
            "{row:?}"
        );
    }
}
