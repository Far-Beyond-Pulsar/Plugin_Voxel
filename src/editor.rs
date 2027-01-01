//! What the voxel plugin registers for the editor (the `editor` feature):
//! its tool modes, the sculpt stroke, the save hook, the generator
//! follow-up, the terrain's picking and camera framing, and the inspector's
//! editors of its feature and material lists.

use engine_backend::scene::pick::PickRegistration;
use ui_level_editor::extend::{
    CameraFraming, Interaction, PropertyFollowUp, SaveHook, StarterContent, ToolModeRegistration,
};
use voxel_editor::{ground_textures, level_editor};

// The terrain's feature and material lists edit as reflected lists (one card per entry).
// A type attachment (no origin): it stays with the types it hints.
ui_common::register_reflected_list_editor!(voxel_component::VoxelFeatureSpawn);
ui_common::register_reflected_list_editor!(voxel_component::VoxelFeatureGrowth);
ui_common::register_reflected_list_editor!(voxel_component::VoxelMaterial);
ui_common::register_reflected_list_editor!(voxel_component::VoxelBlockShape);
ui_common::register_reflected_list_editor!(voxel_component::VoxelBiome);
ui_common::register_reflected_list_editor!(voxel_component::VoxelLayerStrength);
ui_common::register_reflected_list_editor!(voxel_component::VoxelMaterialRule);

/// Everything the voxel plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Tool modes ──────────────────────────────────────────────────────────

    // Voxel Sculpt: strokes through the terrain component's `sculpt` method.
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "voxel.sculpt_mode",
        order: 20,
        make: level_editor::sculpt_mode,
    });

    // Terrain: a ready-made world in one click, and the level's terrains.
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "voxel.terrain_mode",
        order: 25,
        make: level_editor::terrain_mode,
    });

    // ── Asset editors ───────────────────────────────────────────────────────

    // `.terrainrules` files open in the rule graph editor.
    p.add(plugin_manager::PluginEditorProvider {
        origin: p.origin(),
        id: voxel_editor::rule_graph::PROVIDER,
        create: || std::sync::Arc::new(voxel_editor::rule_graph::RuleGraphProvider),
    });

    // ── Editing ─────────────────────────────────────────────────────────────

    // A sculpt stroke is one undo step once its last samples landed: the
    // editor polls it and finishes it before undo.
    p.add(Interaction {
        origin: p.origin(),
        id: "voxel.sculpt_stroke",
        in_progress: level_editor::stroke_in_progress,
        finish: level_editor::finish_stroke,
    });

    // A level save first writes the new edits into the files beside it.
    p.add(SaveHook {
        origin: p.origin(),
        id: "voxel.edits",
        before_save: level_editor::before_save,
    });

    // Choosing a terrain's generator attaches its settings.
    p.add(PropertyFollowUp {
        origin: p.origin(),
        class_name: level_editor::TERRAIN_CLASS,
        property: "generator",
        follow: level_editor::generator_changed,
    });

    // ── Content ─────────────────────────────────────────────────────────────

    // Tools > Starter Content: the ground textures the ready-made worlds
    // show, as scene materials of the project.
    p.add(StarterContent {
        origin: p.origin(),
        id: ground_textures::PACK,
        title: "Ground Textures (CC0 Poly Haven)",
        description: "Grass, soil, sand, rock, snow and moon dust, for voxel terrain and meshes",
        license: "CC0 1.0",
        license_url: "https://creativecommons.org/publicdomain/zero/1.0/",
        files: ground_textures::FILES,
        max_bytes: ground_textures::MAX_BYTES,
        destination: ground_textures::PROJECT_DIR,
        order: 10,
        install: ground_textures::install,
    });

    // ── Viewport ────────────────────────────────────────────────────────────

    // A click on its ground picks a voxel world, from however far.
    p.add(PickRegistration {
        origin: p.origin(),
        name: "voxel.terrain",
        shape: level_editor::terrain_shape,
        hit: Some(level_editor::terrain_hit),
        triangles: None,
        sub_objects: None,
    });

    // Framing a voxel world over its ground.
    p.add(CameraFraming {
        origin: p.origin(),
        id: "voxel.terrain",
        frame: level_editor::frame_terrain,
    });
}
