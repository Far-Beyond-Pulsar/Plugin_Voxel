//! What the voxel plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::subsystems::render::RenderFeatureRegistration;
use helio_pass_voxel_planet::bodies::VOXEL_BODIES;
use helio_pass_voxel_planet::engine::VOXEL_FRAME;
use pulsar_settings::project::rendering::SettingsGroupRegistration;
use pulsar_world_registry::ScenePayloadRegistration;

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The voxel feature (the chunk terrain at the G-buffer, its sun, GI
    // tracer, foliage ground and water terrain), configured from the
    // project's voxel settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: voxel_component::render_features,
        configure: voxel_component::configure_renderer,
    });

    // The scene materials the ground shows: the scene's shared instances,
    // whose rows every kind that takes them registers.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "voxel.ground_materials",
        register_columns: voxel_component::register_columns,
        derivation: None,
    });

    // The project's voxel settings (`project.voxels`).
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_pass_voxel_planet::settings::VOXELS,
    });

    // The scene's voxel worlds, handed to the voxel pass every frame.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: VOXEL_FRAME.key(),
        publish: voxel_component::runtime::publish_payload,
        settling: voxel_component::runtime::settling,
        // Its sun samples rotate over blocks of pixels for TSR to integrate.
        temporal: true,
    });

    // The rocks of asteroid fields and what fell off terrains, for the pass
    // that draws voxel bodies.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: VOXEL_BODIES.key(),
        publish: voxel_component::bodies::publish_payload,
        settling: voxel_component::bodies::settling,
        // Bodies fade between their levels of detail pixel by pixel.
        temporal: true,
    });
}
