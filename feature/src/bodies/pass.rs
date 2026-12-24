//! The bodies' passes: the G-buffer drawer, and the tracer of the frame's ray
//! streams.

use std::sync::Arc;

use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{Answers, RayClass, Stream, SurfaceDetail, Tracer, TracerId};
use helio_frame_api::{gbuffer, FrameNode, Phase};

use super::{BodyWorld, Pipelines, Program, SharedBodies, View, VOXEL_BODIES};
use crate::chunks::scene;

const TARGETS: &[&str] = &[
    gbuffer::GROUP,
    gbuffer::SURFACE,
    gbuffer::SSS,
    gbuffer::EXTRA,
    gbuffer::VELOCITY,
];
const READS: &[&str] = &[
    gbuffer::GROUP,
    gbuffer::SURFACE,
    gbuffer::SSS,
    gbuffer::EXTRA,
    gbuffer::VELOCITY,
    helio_mats::MATERIAL_TEXTURES,
];

/// The G-buffer's targets this frame, in the order of
/// [`gbuffer::color_targets`].
fn target_views<'a>(
    resources: &'a helio_core::ResourceRegistry<'a>,
) -> Option<[&'a wgpu::TextureView; 8]> {
    const BY: &str = "VoxelBodies";
    let group = resources
        .read::<helio_core::ViewGroup<'_, 4>>(helio_core::ResourceKey::new(gbuffer::GROUP), BY)?;
    let read = |name| resources.read(helio_core::ResourceKey::new(name), BY);
    Some([
        group.views[0],
        group.views[1],
        group.views[2],
        group.views[3],
        read(gbuffer::SURFACE)?,
        read(gbuffer::SSS)?,
        read(gbuffer::EXTRA)?,
        read(gbuffer::VELOCITY)?,
    ])
}

/// Draws the bodies the scene publishes ([`VOXEL_BODIES`]) into the
/// G-buffer, over what is behind them.
pub struct BodiesPass {
    shared: SharedBodies,
    view: helio_core::ViewDescription,
    /// Brings up whole shapes at once (tests and tools).
    at_once: bool,
}

impl BodiesPass {
    pub fn new(shared: SharedBodies, view: helio_core::ViewDescription) -> Self {
        Self {
            shared,
            view,
            at_once: false,
        }
    }

    /// Without a frame's limit on the chunks brought up.
    pub fn at_once(mut self) -> Self {
        self.at_once = true;
        self
    }
}

impl RenderPass for BodiesPass {
    fn name(&self) -> &'static str {
        "VoxelBodies"
    }

    fn reads(&self) -> &'static [&'static str] {
        READS
    }

    fn writes(&self) -> &'static [&'static str] {
        TARGETS
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        for name in TARGETS {
            builder.read(name);
        }
        builder.read_optional(helio_mats::MATERIAL_TEXTURES);
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        // The chunks on the GPU, and where the bodies were.
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.view != self.view {
            return false;
        }
        let (world, idle) = {
            let mut previous = previous.shared.lock();
            (previous.world.take(), previous.idle.take())
        };
        let mut shared = self.shared.lock();
        (shared.world, shared.idle) = (world, idle);
        shared.world.is_some()
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _: &'a wgpu::TextureView,
        _: &'a wgpu::TextureView,
        _: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut shared = self.shared.lock();
        let shared = &mut *shared;
        let frame = ctx
            .scene_buffers
            .payload(&VOXEL_BODIES)
            .filter(|f| !f.is_empty());
        let Some(frame) = frame else {
            shared.clear();
            return Ok(());
        };
        let wanted = shared.wanted.clone();
        let world = shared.world(ctx.device, self.view);
        world.programs.want(Program::Draw);
        for program in wanted {
            world.programs.want(program);
        }
        world.update(
            ctx.queue,
            &frame,
            &View {
                camera: ctx.camera_data,
                camera_buffer: ctx.camera,
                origin: ctx.world_origin,
                size: [ctx.width, ctx.height],
                frame: ctx.frame_num,
            },
            self.at_once,
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = self.shared.lock();
        let Some(world) = shared.world.as_ref().filter(|w| !w.draws.is_empty()) else {
            return Ok(());
        };
        let Some(Pipelines::Draw([outside, inside])) = world.programs.ready(Program::Draw) else {
            return Ok(());
        };
        // With texture binding arrays the programs read the scene's
        // materials: without them there is nothing to bind.
        let materials = world.programs.scene.as_ref().map(|s| {
            scene::scene_materials(ctx)
                .and_then(|i| s.bind(&world.programs.device, &world.cache, i))
        });
        let materials = match materials {
            Some(None) => return Ok(()),
            Some(bound) => bound,
            None => None,
        };
        let Some(views) = target_views(ctx.registry) else {
            return Ok(());
        };
        let load = wgpu::LoadOp::Load;
        let store = wgpu::StoreOp::Store;
        let attachments = views.map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load, store },
            })
        });
        let depth = ctx.depth;
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("voxel bodies"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        world.draw(&mut pass, [outside, inside], materials.as_ref());
        Ok(())
    }
}

/// A stream's pass over the bodies in the consumer's node: its trace, or
/// (`surface`) its hits' surfaces.
pub struct BodyRayPass {
    shared: SharedBodies,
    answers: Arc<Answers>,
    stream: Stream,
    program: Program,
    frame: wgpu::Buffer,
    name: &'static str,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl BodyRayPass {
    pub fn new(
        device: &wgpu::Device,
        shared: SharedBodies,
        answers: Arc<Answers>,
        stream: Stream,
        id: TracerId,
        surface: bool,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let program = match (stream.class, stream.detail) {
            (RayClass::Nearest, SurfaceDetail::Diffuse) if surface => Program::SurfaceDiffuse,
            (RayClass::Nearest, SurfaceDetail::Full) if surface => Program::SurfaceFull,
            (RayClass::Nearest, _) => Program::Nearest,
            (RayClass::Occlusion, _) => Program::Occlusion,
        };
        let wanted = &mut shared.lock().wanted;
        if !wanted.contains(&program) {
            wanted.push(program);
        }
        let (name, writes) = if surface {
            ("VoxelBodySurfaces", stream.surfaces)
        } else {
            ("VoxelBodyRays", Some(stream.hits))
        };
        Self {
            answers,
            program,
            frame: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("voxel body ray frame"),
                contents: bytemuck::cast_slice(&[id.0, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            name: helio_frame_api::static_name(&format!("{name} {}", stream.name)),
            reads: helio_frame_api::static_names(&[stream.header, stream.rays, stream.hits]),
            writes: helio_frame_api::static_names(&writes.into_iter().collect::<Vec<_>>()),
            shared: shared.clone(),
            stream,
        }
    }
}

impl RenderPass for BodyRayPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let shared = self.shared.lock();
        let Some(world) = shared.world.as_ref().filter(|w| w.count > 0) else {
            return Ok(());
        };
        // A stream traces once everything it needs is compiled, so a hit
        // always gets its surface.
        let surface = match (self.stream.class, self.stream.detail) {
            (RayClass::Occlusion, _) => None,
            (_, SurfaceDetail::Diffuse) => Some(Program::SurfaceDiffuse),
            (_, SurfaceDetail::Full) => Some(Program::SurfaceFull),
        };
        let compiled = surface.is_none_or(|p| world.programs.ready(p).is_some());
        let (Some(Pipelines::Rays(pipeline)), true) =
            (world.programs.ready(self.program), compiled)
        else {
            self.answers.short();
            return Ok(());
        };
        let materials = match (&world.programs.scene, self.program) {
            (Some(s), Program::SurfaceFull) => {
                let bound = scene::scene_materials(ctx)
                    .and_then(|i| s.bind(&world.programs.device, &world.cache, i));
                let Some(bound) = bound else {
                    return Ok(());
                };
                Some(bound)
            }
            _ => None,
        };
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(header), Some(rays), Some(hits)) = (
            binding(self.stream.header),
            binding(self.stream.rays),
            binding(self.stream.hits),
        ) else {
            return Ok(());
        };
        let shades = Some(self.program) == surface;
        let mut buffers = vec![header, rays, hits, &self.frame];
        if shades {
            let Some(surfaces) = self.stream.surfaces.and_then(binding) else {
                return Ok(());
            };
            buffers.push(surfaces);
        }
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = world.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("voxel body rays"),
                layout: &world.programs.layouts.stream[usize::from(shades)],
                entries: &entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("voxel body rays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &group, &[]);
        if let Some((textures, shore)) = &materials {
            pass.set_bind_group(2, textures, &[]);
            pass.set_bind_group(3, shore, &[]);
        }
        // A trace meets every body whatever it looks like; a surface is
        // shaded by the look of the body hit.
        let looks = if shades { world.looks.len() } else { 1 };
        for look in &world.looks[..looks.min(world.looks.len())] {
            let Some(group) = &look.group else {
                continue;
            };
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups_indirect(header, 0);
        }
        Ok(())
    }
}

/// Whether a graph built in `env` draws the voxel worlds' bodies: where it
/// draws their terrain.
fn draws_bodies(env: &helio_feature_api::BuildEnv<'_>) -> bool {
    env.setting::<crate::VoxelSettings>().is_some()
        && helio_frame_api::view::view_of(env).is_primary()
}

/// The bodies' ray stream tracer: wherever they are drawn, they are traced.
pub fn tracer() -> Tracer {
    let add = |surface: bool| -> helio_frame_api::rays::stream::TracerBuild {
        Arc::new(move |build, stream, id| {
            let shared = build.env.shared(SharedBodies::default).clone();
            let answers = helio_frame_api::rays::stream::answers(build.env, stream);
            build.graph.add_pass(Box::new(BodyRayPass::new(
                build.env.device,
                shared,
                answers,
                *stream,
                id,
                surface,
            )));
            Ok(())
        })
    };
    Tracer {
        name: "voxel_bodies",
        supported: Arc::new(draws_bodies),
        trace: add(false),
        surface: add(true),
    }
}

/// The node that draws the bodies: before the terrain (40), which is then
/// not lit where they stand in front of it.
pub(crate) fn node() -> helio_feature_api::NodeDescriptor {
    helio_feature_api::pass_node(
        "voxel_bodies",
        "Voxel: Bodies",
        "Passes: Geometry",
        "The free voxel bodies the scene publishes (asteroids, pieces that broke off) in the G-buffer. Builds nothing without VoxelSettings, and records nothing without bodies.",
        |build| {
            if !draws_bodies(build.env) {
                return Ok(());
            }
            let view = helio_frame_api::view::view_of(build.env);
            let shared = build.env.shared(SharedBodies::default).clone();
            build.graph.add_pass(Box::new(BodiesPass::new(shared, view)));
            Ok(())
        },
    )
    .drawer(Phase::GBuffer, 30)
}
