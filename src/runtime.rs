//! What the voxel plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::game_hooks::AssetChangedRegistration;
use engine_backend::scene::level_streaming::sources::AreaReadyRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use helio_component::GroundMaterialNames;
use helio_voxel_world::terrain::material;
use pulsar_class::replication::{
    ReplicatedLogRegistration, ReplicatedStateRegistration, SavedLogRegistration,
    SharedStateRegistration,
};
use pulsar_world_registry::{SceneSubsystemRegistration, System};
use voxel_component::asteroids::field as asteroids;
use voxel_component::asteroids::turning;
use voxel_component::dunes;
use voxel_component::falling;
use voxel_component::online;
use voxel_component::runtime::VoxelWorlds;
use voxel_component::{
    AsteroidFieldComponent, VoxelStampComponent, VoxelTerrainComponent, VoxelTerrainLayersComponent,
};

/// Asteroids turn while the game runs, before physics asks where they are.
const ROCKS: System =
    System::new("pulsar.voxel.rocks", asteroids::run).before(&["pulsar.physics.step"]);

/// Storms move dunes while the game runs.
const DUNES: System = System::new("pulsar.voxel.dunes", dunes::run);

/// What hangs falls while the game runs, before physics takes it.
const FALLS: System =
    System::new("pulsar.voxel.falling", falling::run).before(&["pulsar.physics.step"]);

/// Everything the voxel plugin registers for a game.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<VoxelTerrainComponent>(ClassSpec {
            systems: &[FALLS, DUNES],
            ..ClassSpec::default()
        })
        .class::<VoxelTerrainLayersComponent>(ClassSpec::default())
        .class::<VoxelStampComponent>(ClassSpec::default())
        .class::<AsteroidFieldComponent>(ClassSpec {
            systems: &[ROCKS],
            ..ClassSpec::default()
        });

    // ── Materials ───────────────────────────────────────────────────────────

    // The terrain's material names in every ground-material list (a feature
    // spawn's surfaces, foliage's ground).
    p.add(GroundMaterialNames {
        origin: p.origin(),
        name: voxel_component::material_name,
        id: material::from_name,
    });

    // ── Level records ───────────────────────────────────────────────────────

    // A terrain's look was a JSON text: it is its material list now.
    p.add(pulsar_class::records::RecordMigrationRegistration {
        origin: p.origin(),
        name: "voxel.appearance_to_materials",
        description: voxel_component::records::APPEARANCE_MOVED,
        entries: Some(voxel_component::records::move_appearance),
        from_props: None,
        stale_props: &[],
        retired_fields: &[(
            "VoxelTerrainComponent",
            voxel_component::records::APPEARANCE,
        )],
    });

    // ── Scene ───────────────────────────────────────────────────────────────

    // The subsystem that keeps journals on their ground and skies on their
    // air, and steps every terrain's world.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: VoxelWorlds::NAME,
        install: |scene| scene.register_subsystem(VoxelWorlds::default()),
    });

    // A terrain rule graph that was saved is what its terrains are made by.
    p.add(AssetChangedRegistration {
        origin: p.origin(),
        name: "voxel.rule_graphs",
        on_changed: |_, path| usize::from(voxel_component::rule_graph::file_changed(path)),
    });

    // The editor tells of a graph file as it changes on disk.
    #[cfg(feature = "editor")]
    p.add(engine_fs::watchers::AssetChangeKind {
        origin: p.origin(),
        id: "voxel.rule_graph_files",
        kind_of: rule_graph_kind,
    });

    // How planets pull, for what falls, stands and looks for the way up.
    p.add(pulsar_gravity::GravityRegistration {
        origin: p.origin(),
        name: "voxel.planets",
        wells: voxel_component::gravity::wells,
    });

    // Where the terrains are solid, for what runs on them (fluids).
    p.add(pulsar_solids::SolidsRegistration {
        origin: p.origin(),
        name: "voxel.terrain",
        sources: voxel_component::solids::sources,
    });

    // Whether there is ground to stand on yet, for who waits to go somewhere.
    p.add(AreaReadyRegistration {
        origin: p.origin(),
        name: "voxel.ground",
        is_ready: voxel_component::area_ready::is_ready,
    });

    // The rocks of asteroid fields and what fell off terrains, for physics.
    p.add(pulsar_solids::loose::LooseRegistration {
        origin: p.origin(),
        name: "voxel.bodies",
        sources: voxel_component::bodies::sources,
    });

    // ── Multiplayer ─────────────────────────────────────────────────────────

    // What the servers dug and built, for each other and the players.
    p.add(ReplicatedLogRegistration {
        origin: p.origin(),
        class: "VoxelTerrainComponent",
        each: online::terrain::each,
        base: online::terrain::base,
        heads: online::terrain::heads,
        since: online::terrain::since,
        hear: online::terrain::hear,
        digest: online::terrain::digest,
    });
    p.add(ReplicatedLogRegistration {
        origin: p.origin(),
        class: "AsteroidFieldComponent",
        each: online::rocks::each,
        base: online::rocks::base,
        heads: online::rocks::heads,
        since: online::rocks::since,
        hear: online::rocks::hear,
        digest: online::rocks::digest,
    });
    // The same in a save: only what is new is written.
    p.add(SavedLogRegistration {
        origin: p.origin(),
        class: "VoxelTerrainComponent",
        field: "edits",
        heads: online::terrain::saved::heads,
        digest: online::terrain::saved::digest,
        rest: online::terrain::saved::rest,
        since: online::terrain::saved::since,
        check: online::terrain::saved::check,
        join: online::terrain::saved::join,
    });
    p.add(SavedLogRegistration {
        origin: p.origin(),
        class: "AsteroidFieldComponent",
        field: "edits",
        heads: online::rocks::saved::heads,
        digest: online::rocks::saved::digest,
        rest: online::rocks::saved::rest,
        since: online::rocks::saved::since,
        check: online::rocks::saved::check,
        join: online::rocks::saved::join,
    });
    // How long the rocks have been turning, for the other servers and, by the
    // same name, for the players of each.
    p.add(SharedStateRegistration {
        origin: p.origin(),
        name: turning::NAME,
        class: None,
        now: turning::now,
        hear: turning::hear,
    });
    p.add(ReplicatedStateRegistration {
        origin: p.origin(),
        name: turning::NAME,
        news: turning::news,
        hear: turning::hear_server,
    });
    // How far the wind moved its dunes.
    p.add(ReplicatedStateRegistration {
        origin: p.origin(),
        name: "voxel.dunes",
        news: dunes::news,
        hear: dunes::hear,
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

/// The asset update a changed file is, if it is a terrain rule graph.
#[cfg(feature = "editor")]
fn rule_graph_kind(path: &std::path::Path) -> Option<ui_types_common::AssetKind> {
    path.extension()?
        .eq_ignore_ascii_case(voxel_component::rule_graph::EXTENSION)
        .then(|| ui_types_common::AssetKind::Custom("pulsar.voxel.terrain_rules".to_owned()))
}

#[cfg(test)]
mod tests {
    use helio_component::GroundMaterialList;
    use helio_voxel_world::terrain::material;

    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_feature_and_settings() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.voxel"),
            "features: {:?}",
            features.ids()
        );
        assert!(
            pulsar_settings::project::rendering::groups()
                .iter()
                .any(|group| std::ptr::eq(*group, &helio_pass_voxel_planet::settings::VOXELS))
        );
    }

    /// A saved graph is published as an asset update, which is what the
    /// editor's worlds hear it by.
    #[cfg(feature = "editor")]
    #[test]
    fn a_graph_file_is_an_asset_update() {
        let kind = super::rule_graph_kind(std::path::Path::new("terrain/Hills.TerrainRules"));
        assert!(
            matches!(kind, Some(ui_types_common::AssetKind::Custom(_))),
            "{kind:?}"
        );
        assert!(super::rule_graph_kind(std::path::Path::new("terrain/hills.json")).is_none());
    }

    /// The plugin names the terrain's materials for every ground-material
    /// list (a spawn's surfaces, foliage's ground).
    #[test]
    fn material_lists_read_names_and_ids() {
        let list = GroundMaterialList::parse("Grass, dark_stone 63").unwrap();
        assert_eq!(list.0, [material::GRASS, material::DARK_STONE, 63]);
        assert_eq!(list.text(), "Grass, DarkStone, 63");
        assert_eq!(GroundMaterialList::parse(&list.text()).unwrap(), list);
        assert!(GroundMaterialList::parse("Grass, Cheese").is_err());
        assert_eq!(GroundMaterialList::parse(" ").unwrap().0, Vec::<u32>::new());
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.voxel"),
                "{summary:?}"
            );
        }
    }
}
