//! A terrain that names a rule graph is made of what the graph says, and is
//! made anew when the graph is saved (`voxel_component::rule_graph`).

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;

use std::time::{Duration, Instant};

use pulsar_scenedb::{Entity, World};
use voxel_component::rule_graph::{self, Node, NodeKind, Output, TerrainRuleGraph, VERSION};
use voxel_component::runtime::{VoxelTerrainRuntime, VoxelWorlds, wait_for_voxel_worlds};
use voxel_component::{VoxelTerrainComponent, VoxelTerrainLayersComponent};

fn graph_of(material: &str) -> String {
    let graph = TerrainRuleGraph {
        version: VERSION,
        output: Output {
            from: Some("only".into()),
            at: [0.0; 2],
        },
        nodes: [(
            "only".to_owned(),
            Node {
                at: [0.0; 2],
                kind: NodeKind::Material {
                    material: material.parse().unwrap(),
                },
            },
        )]
        .into(),
    };
    graph.to_text()
}

/// The material of the ground's top block at the middle of the world.
fn top(world: &World, entity: Entity) -> String {
    let runtime = VoxelTerrainRuntime::of(world, entity).expect("a runtime");
    assert_eq!(runtime.error(), None);
    let planet = runtime.world().expect("a built world");
    let ground = planet.surface_point(glam::DVec3::ZERO, 0.0);
    let (mut cell, _) = planet.grid().locate(ground);
    while planet.material(cell) == 0 {
        cell.k -= 1;
    }
    let id = planet.material(cell) & helio_voxel_world::terrain::material::ID;
    voxel_component::material_name(id).unwrap_or("?").to_owned()
}

#[test]
fn a_named_graph_decides_the_materials_and_a_save_shows() {
    let project = tempfile::tempdir().unwrap();
    engine_fs::virtual_fs::write_file(&project.path().join("Pulsar.toml"), b"# a test project\n")
        .unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.path().display().to_string());
    let file = project.path().join("Ground.terrainrules");
    engine_fs::virtual_fs::write_file(&file, graph_of("Sand").as_bytes()).unwrap();

    let mut world = World::new();
    let owner = world.spawn();
    let mut layers = VoxelTerrainLayersComponent::flat(0.0);
    layers.stack.rule_graph = "Ground.terrainrules".into();
    pulsar_world_registry::attach_value(&mut world, owner, layers).unwrap();
    let terrain = VoxelTerrainComponent::plane(64.0);
    let entity = pulsar_world_registry::attach_value(&mut world, owner, terrain).unwrap();

    let mut worlds = VoxelWorlds::default();
    let settle = |world: &mut World, worlds: &mut VoxelWorlds| {
        worlds.step(world);
        assert!(wait_for_voxel_worlds(world, Duration::from_secs(300)));
    };
    settle(&mut world, &mut worlds);
    assert_eq!(top(&world, entity), "Sand");

    // An idle editor viewport steps the scene only when the scene changed or
    // its content says it is settling. Saving a graph changes nothing in the
    // scene, so the terrain has to say so.
    let idle = |world: &mut World, worlds: &mut VoxelWorlds| {
        let give_up = Instant::now() + Duration::from_secs(300);
        while pulsar_world_registry::scene_settling(world) {
            assert!(Instant::now() < give_up, "the terrain never settled");
            worlds.step(world);
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    idle(&mut world, &mut worlds);
    let revision = world.revision();
    engine_fs::virtual_fs::write_file(&file, graph_of("Snow").as_bytes()).unwrap();
    assert!(rule_graph::file_changed(&file));
    assert_eq!(world.revision(), revision);
    assert!(pulsar_world_registry::scene_settling(&world));
    idle(&mut world, &mut worlds);
    assert_eq!(top(&world, entity), "Snow");
}
