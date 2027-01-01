//! Voxel terrain as a feature: the node that adds the chunk pass to preset
//! graphs.
//!
//! The terrain is a drawer of the G-buffer phase, after the other drawers:
//! it writes the G-buffer over theirs and traces GI's probe rays (made before
//! the phase). It draws the volumes the scene publishes
//! ([`crate::engine::VOXEL_FRAME`]), offers its ground to foliage
//! placement ([`helio_foliage_api::OfferedGrounds`]) and answers every ray
//! stream of the frame ([`tracer`]). Secondary views draw it from the frame's
//! world through their own node.

use std::sync::Arc;

use helio_feature_api::{
    pass_node, BuildEnv, Feature, FeatureRegistrar, NodeDescriptor, ParamDesc,
};
use helio_frame_api::lighting::indirect_occlusion;
use helio_frame_api::rays::stream::{RegisterRayTracer, Tracer};
use helio_frame_api::{FrameNode, Phase, Slot};

use crate::chunks::portals::{PortalPorts, VoxelPortalPass};
use crate::chunks::rays::{SharedRayLink, VoxelRayPass};
use crate::chunks::shadow::{VoxelShadowPass, VoxelShadowPorts};
use crate::chunks::{
    pass::{
        CapturePorts, ChunkNode, ChunkNodePorts, ChunkPass, FeedbackPorts, VoxelCapturePass,
        VoxelFeedbackPass,
    },
    Capacity, LightingConfig, ResidencyConfig,
};

/// The voxel feature's settings (a renderer config's `features`): with
/// them, graphs draw the voxel volumes the scene publishes; without them
/// the voxel node builds nothing.
#[derive(Clone, Debug, Default)]
pub struct VoxelSettings {
    /// How chunks stream (budgets, cache; the pixel angle follows the
    /// camera).
    pub residency: ResidencyConfig,
    /// What the world may hold (a change loads the worlds again).
    pub capacity: Capacity,
    /// How terrain surfaces are lit.
    pub lighting: LightingConfig,
}

impl VoxelSettings {
    /// The settings `settings` (of [`crate::settings::VOXELS`]) hold.
    pub fn from_settings(settings: &helio_settings::Resolved) -> Self {
        Self {
            residency: ResidencyConfig::from_settings(settings),
            capacity: Capacity::from_settings(settings),
            lighting: LightingConfig::from_settings(settings),
        }
    }
}

/// Voxel worlds ([`crate`]).
pub struct VoxelFeature;

/// Whether a graph built in `env` draws terrain, so traces it: with
/// [`VoxelSettings`], in the primary view (see the chunk node).
fn draws_terrain(env: &BuildEnv<'_>) -> bool {
    env.setting::<VoxelSettings>().is_some() && helio_frame_api::view::view_of(env).is_primary()
}

/// The voxel terrain's ray stream tracer (`chunks::rays`), as
/// [`VoxelFeature`] registers it; a host without features offers it to the
/// graph being built (`helio_frame_api::rays::stream::offer(env,
/// tracer())`). It needs no hardware ray tracing: wherever the terrain is
/// drawn, it is traced. Its passes reach the world through the graph's
/// [`SharedRayLink`], which the chunk pass publishes its cut to.
pub fn tracer() -> Tracer {
    let add = |surface: bool| -> helio_frame_api::rays::stream::TracerBuild {
        Arc::new(move |build, stream, id| {
            let link = build.env.shared(SharedRayLink::default).0.clone();
            let answers = helio_frame_api::rays::stream::answers(build.env, stream);
            let pass = VoxelRayPass::new(build.env.device, link, answers, *stream, id, surface);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        })
    };
    Tracer {
        name: "voxel",
        supported: Arc::new(draws_terrain),
        trace: add(false),
        surface: add(true),
        // Its walls stop every nearest-hit ray that meets them.
        way: helio_frame_api::rays::stream::no_way(),
    }
}

impl Feature for VoxelFeature {
    fn id(&self) -> &'static str {
        "helio.voxel"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_mats::MATERIALS);
        registrar.ray_tracer(tracer());
        registrar.ray_tracer(crate::bodies::tracer());
        registrar.node(crate::bodies::node());
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.voxel_chunks",
                "Voxel: Chunk Terrain",
                "Passes: Geometry",
                "The voxel volumes the scene publishes: residency, generation, the G-buffer \
                 and the cut ray streams walk. Builds nothing without VoxelSettings.",
                |build| {
                    let Some(settings) = build.env.setting::<VoxelSettings>().cloned() else {
                        return Ok(());
                    };
                    if !helio_frame_api::view::view_of(build.env).is_primary() {
                        return Ok(());
                    }
                    let mut pass = ChunkPass::new(settings.residency)
                        .with_capacity(settings.capacity)
                        .with_lighting(settings.lighting);
                    pass.set_sun_pages(
                        build
                            .env
                            .shared(helio_light_api::SunPagesSlot::default)
                            .clone(),
                    );
                    // The volumes the scene holds as this graph starts to build:
                    // their pipelines compile alongside the rest of the build
                    // (a first build only: a rebuild's pass inherits the
                    // running world and its compiled pipelines).
                    if let Some(hints) = build
                        .env
                        .setting::<helio_core::BuildHints>()
                        .filter(|hints| hints.first_build)
                    {
                        if let Some(frame) = hints.payloads.get(&crate::engine::VOXEL_FRAME) {
                            pass.precompile(build.env.device, build.env.queue, &frame);
                        }
                    }
                    // The pixels' sky rays stop where the frame's indirect
                    // diffuse resolves the sky's occlusion, or are not cast
                    // where it does so at the pixel (none: their own reach).
                    pass.set_sky_reach(indirect_occlusion::distance(build.env));
                    pass.set_ray_link(build.env.shared(SharedRayLink::default).0.clone());
                    build
                        .env
                        .shared(helio_foliage_api::OfferedGrounds::default)
                        .offer(pass.foliage_ground());
                    build.graph.add_pass(Box::new(ChunkNode::new(pass)));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<ChunkNodePorts>()
            // The world streams once a frame: views read it (and the sun's
            // occlusion by the terrain) from the frame's graph.
            .once_per_frame()
            .drawer(Phase::GBuffer, 40),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.voxel_shadows",
                "Voxel: Terrain in Lamp Shadows",
                "Passes: Scene Prep",
                "Draws the voxel terrain into the shadow maps of the local lights, which analytic \
                 light shadows from. Builds nothing without VoxelSettings or a shadow atlas.",
                |build| {
                    if !draws_terrain(build.env) {
                        return Ok(());
                    }
                    let Some(dirty) = build
                        .env
                        .shared_existing::<helio_light_api::ShadowDirtyBuffers>()
                        .cloned()
                    else {
                        return Ok(());
                    };
                    let control = build
                        .env
                        .shared(helio_light_api::ShadowAtlasControl::default)
                        .clone();
                    let link = build.env.shared(SharedRayLink::default).0.clone();
                    let pass = VoxelShadowPass::new(build.env.device, link, dirty, control);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<VoxelShadowPorts>()
            .once_per_frame()
            .drawer(Phase::ShadowCasters, 20),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.voxel_capture",
                "Voxel: Terrain in Views",
                "Passes: Geometry",
                "The voxel terrain in secondary views, drawn from the chunk node's world. \
                 Builds nothing in the primary view or without VoxelSettings.",
                |build| {
                    let view = helio_frame_api::view::view_of(build.env);
                    if view.is_primary() || build.env.setting::<VoxelSettings>().is_none() {
                        return Ok(());
                    }
                    let pass = VoxelCapturePass::new(
                        build.env.device,
                        [
                            build.env.frame.internal_width,
                            build.env.frame.internal_height,
                        ],
                        view,
                    )
                    .with_sky_reach(indirect_occlusion::distance(build.env));
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<CapturePorts>()
            // After the chunk node, which makes the world it reads.
            .drawer(Phase::GBuffer, 41),
        );
        registrar.node(
            NodeDescriptor::new(
                "helio.pass.voxel_portals",
                "Voxel: Terrain through Portals",
                "Passes: Geometry",
                "The voxel terrain through the frame's portal chains, traced from the chunk \
                 node's world where each chain shows it. A member only while the frame has \
                 portal chains; builds nothing in secondary views or without VoxelSettings.",
                |build| {
                    let view = helio_frame_api::view::view_of(build.env);
                    if !view.is_primary() || build.env.setting::<VoxelSettings>().is_none() {
                        return Ok(());
                    }
                    let pass = VoxelPortalPass::new(
                        build.env.device,
                        [
                            build.env.frame.internal_width,
                            build.env.frame.internal_height,
                        ],
                    );
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_param(ParamDesc::boolean("enabled", "Enabled", true))
            .with_ports::<PortalPorts>()
            // After the portals' aperture mask, with the other drawers'
            // occurrences.
            .drawer(Phase::GBuffer, helio_portal_api::OCCURRENCE_ORDER),
        );
        // The terrain's texture feedback (`helio_mats::feedback`): which mip of
        // each scene texture the terrain on screen is read at, noted from the
        // hits the chunk node published, for texture streaming. One pixel of
        // each 4x4 block, so it costs what the terrain's pixels cost.
        registrar.node(
            pass_node(
                "voxel_feedback",
                "Feedback: Voxel Textures",
                "Passes: Feedback",
                "The scene textures the voxel terrain on screen reads, and at which mip (texture streaming's demand), noted from the hits the chunk node traced. One pixel of each 4x4 block; draws nothing. Builds nothing without VoxelSettings.",
                |build| {
                    let layout = build
                        .env
                        .setting::<helio_mats::FeedbackLayout>()
                        .copied()
                        .unwrap_or_default();
                    // Off: no kind registers a feedback pass (`helio_mats::FeedbackLayout`).
                    if !layout.enabled || !draws_terrain(build.env) {
                        return Ok(());
                    }
                    build.graph.add_pass(Box::new(VoxelFeedbackPass::new(layout)));
                    Ok(())
                },
            )
            .with_ports::<FeedbackPorts>()
            .main_only()
            .in_slot(Slot::Feedback, 30),
        );
    }
}
