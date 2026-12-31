// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use pulsar_reflection::EngineClass;
use voxel_component::{VoxelSurface, VoxelTerrainComponent, VoxelTerrainLayersComponent};

#[test]
fn voxel_terrain_defaults_and_round_trips_as_scene_component_data() {
    let terrain = VoxelTerrainComponent::default();
    assert!(terrain.materials.is_empty());
    assert_eq!(terrain.air, voxel_component::VoxelAir::Custom);
    // New terrain rows start as a 4 km plane of Helio's terrain generator.
    assert_eq!(
        terrain.generator.id,
        helio_voxel_data::VOXEL_TERRAIN_GENERATOR
    );
    assert_eq!(terrain.voxel_size, 0.1);
    let terrain_json = serde_json::to_value(&terrain).expect("serialize terrain component");
    let terrain_restored: VoxelTerrainComponent =
        serde_json::from_value(terrain_json).expect("restore terrain component");
    assert_eq!(terrain_restored.generator.id, terrain.generator.id);
    assert_eq!(
        terrain_restored.generator.version,
        helio_voxel_data::VOXEL_TERRAIN_GENERATOR_VERSION
    );
    assert_eq!(terrain_restored.source_revision, terrain.source_revision);
    let mut older_json = serde_json::to_value(&terrain).unwrap();
    older_json
        .as_object_mut()
        .unwrap()
        .remove("generator_version");
    older_json.as_object_mut().unwrap().remove("materials");
    older_json.as_object_mut().unwrap().remove("patch_contrast");
    older_json.as_object_mut().unwrap().remove("surface");
    let older: VoxelTerrainComponent = serde_json::from_value(older_json).unwrap();
    // Files without a version use the generator's registered version.
    assert_eq!(older.generator.version, 0);
    assert!(older.materials.is_empty() && older.patch_contrast == 1.0);
    // Levels from before smooth ground are blocks, as they were drawn.
    assert_eq!(older.surface, VoxelSurface::Blocks);

    let mut smooth = VoxelTerrainComponent::default();
    smooth.surface = VoxelSurface::Smooth;
    let restored: VoxelTerrainComponent =
        serde_json::from_value(serde_json::to_value(&smooth).unwrap()).unwrap();
    assert_eq!(restored.surface, VoxelSurface::Smooth);
    assert_eq!(smooth.clone().surface, VoxelSurface::Smooth);
}

#[test]
fn the_inspector_shows_the_whole_world_description() {
    let terrain = VoxelTerrainComponent::default();
    let names: Vec<_> = terrain
        .get_properties()
        .iter()
        .map(|property| property.name)
        .collect();
    assert_eq!(
        names,
        [
            "enabled",
            "shape",
            "planet_radius",
            "plane_size",
            "voxel_size",
            "surface",
            "generator",
            "seed",
            "features",
            "gravity",
            "gravity_reach",
            "air",
            "air_density",
            "air_tint",
            "air_haze",
            "materials",
            "block_shapes",
            "patch_contrast",
            "voxel_contrast",
            "edge_darkening",
            "step_softness",
            "dune_speed",
            "dunes_moved",
            "editable",
            "block_events",
            "falling",
            "largest_piece",
            "most_pieces",
            "piece_lifetime"
        ]
    );
    // Bookkeeping stays serialized but internal; a world has no chunk
    // layout of its own.
    let json = serde_json::to_value(&terrain).unwrap();
    for key in ["generator_id", "generator_version", "source_revision"] {
        assert!(json.get(key).is_some(), "{key} is serialized");
    }
    for key in [
        "chunk_edge_voxels",
        "max_chunk_lod",
        "lod_scale",
        "domain_mode",
        "renderer_id",
        "material_ids",
    ] {
        assert!(json.get(key).is_none(), "{key} is gone");
    }
    assert!(
        json.get("generator").is_none(),
        "the generator reference is flattened"
    );
}

#[test]
fn voxel_terrain_hydrates_as_a_typed_scenedb_world_row() {
    let mut world = pulsar_scenedb::World::new();
    let entity = world.spawn();
    let mut terrain = VoxelTerrainComponent::default();
    terrain.generator.id = "test.generator".into();
    terrain.seed = 1234;
    terrain.materials = vec![voxel_component::VoxelMaterial {
        texture: voxel_component::VoxelMaterialPath("materials/lava.material".into()),
        emission: 2.0,
        ..voxel_component::VoxelMaterial::own(40, "Lava")
    }];
    let terrain_json = serde_json::to_value(&terrain).unwrap();
    assert!(
        pulsar_world_registry::hydrate_world_component_for_class(
            "VoxelTerrainComponent",
            &mut world,
            entity,
            &terrain_json,
        )
        .unwrap()
    );
    let hydrated = world
        .get::<VoxelTerrainComponent>(entity)
        .expect("typed SceneDB component");
    assert_eq!(hydrated.generator.id, "test.generator");
    assert_eq!(hydrated.seed, 1234);
    assert_eq!(hydrated.materials, terrain.materials);
}

/// The layer stack component serializes to the generator's settings JSON:
/// each preset is the generator's preset, and its layers are reflected.
#[test]
fn terrain_layers_component_is_the_generator_settings() {
    use helio_pass_voxel_planet::layers::TerrainLayers;
    for (component, stack) in [
        (VoxelTerrainLayersComponent::earth(), TerrainLayers::earth()),
        (VoxelTerrainLayersComponent::moon(), TerrainLayers::moon()),
        (
            VoxelTerrainLayersComponent::flat(2.0),
            TerrainLayers::flat_at(2.0),
        ),
        (
            VoxelTerrainLayersComponent::desert(),
            TerrainLayers::desert(),
        ),
    ] {
        let json = serde_json::to_value(&component).unwrap();
        let parsed: TerrainLayers = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(parsed, stack, "{json}");
        let restored: VoxelTerrainLayersComponent =
            serde_json::from_value(serde_json::to_value(&stack).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(&restored).unwrap(), json);
    }
    // Empty settings are the Earth preset, like the generator's, with its
    // caves where a world that saved none has them.
    let empty: VoxelTerrainLayersComponent = serde_json::from_str("{}").unwrap();
    let mut earth = VoxelTerrainLayersComponent::earth();
    assert!(earth.stack.volumes.caves.regions_in_metres);
    earth.stack.volumes.caves.regions_in_metres = false;
    assert_eq!(
        serde_json::to_value(empty).unwrap(),
        serde_json::to_value(earth).unwrap()
    );
    // A level saved before the caves' setting has the generator's old rule,
    // and is saved again as it was.
    let mut saved = serde_json::to_value(VoxelTerrainLayersComponent::moon()).unwrap();
    let caves = saved["volumes"]["caves"].as_object_mut().unwrap();
    caves
        .remove("regions_in_metres")
        .expect("a new world says so");
    let old: VoxelTerrainLayersComponent = serde_json::from_value(saved.clone()).unwrap();
    assert!(!old.stack.volumes.caves.regions_in_metres);
    let settings = serde_json::to_value(&old).unwrap();
    assert_eq!(settings, saved);
    let stack: TerrainLayers = serde_json::from_value(settings).unwrap();
    assert!(!stack.volumes.caves.regions_in_metres);
    // One property: the whole stack, edited (and undone) as one value.
    let properties = VoxelTerrainLayersComponent::default().get_properties();
    assert_eq!(
        properties.iter().map(|p| p.name).collect::<Vec<_>>(),
        ["stack"]
    );
}

/// A new layer starts from its kind's defaults (the generator's table).
#[test]
fn layers_take_their_kinds_defaults() {
    use helio_pass_voxel_planet::layers::{Layer, LayerKind};
    use voxel_component::{VoxelLayerKind, VoxelTerrainLayer};
    for kind in [
        "Hills",
        "Warp",
        "Continents",
        "Mountains",
        "Roughness",
        "Erosion",
        "Craters",
        "Basins",
        "Plateau",
    ] {
        let ours: VoxelLayerKind = serde_json::from_value(kind.into()).unwrap();
        let theirs: LayerKind = serde_json::from_value(kind.into()).unwrap();
        assert_eq!(
            serde_json::to_value(VoxelTerrainLayer::new(ours)).unwrap(),
            serde_json::to_value(Layer::new(theirs)).unwrap(),
            "{kind}"
        );
    }
    let craters = VoxelTerrainLayer::new(VoxelLayerKind::Craters);
    assert!(
        craters.ratio > 0.0 && craters.octaves > 4,
        "craters have depth: {craters:?}"
    );
}
