//! The bodies' passes: the G-buffer drawer, and the tracer of the frame's ray
//! streams.

use std::sync::Arc;

use helio_core::graph::ports::{Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer::{self, GBufferTargets};
use helio_frame_api::rays::stream::{
    Answers, RayClass, Stream, StreamPorts, SurfaceDetail, Tracer, TracerId,
};
use helio_frame_api::{FrameNode, Phase};

use super::{BodiesFrame, Pipelines, Program, SharedBodies, View, VOXEL_BODIES};
use crate::chunks::scene::SceneMaterialPorts;

/// The ports of [`BodiesPass`].
#[derive(Clone, Copy)]
pub struct BodiesPorts {
    targets: GBufferTargets,
    depth: Port<Texture>,
    scene: SceneMaterialPorts,
    bodies: Opt<Value<BodiesFrame>>,
}

impl Ports for BodiesPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            targets: GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            scene: SceneMaterialPorts::declare(io),
            bodies: io.payload(VOXEL_BODIES),
        }
    }
}

/// Draws the bodies the scene publishes ([`VOXEL_BODIES`]) into the
/// G-buffer, over what is behind them.
pub struct BodiesPass {
    decls: Vec<PortDecl>,
    io: BodiesPorts,
    shared: SharedBodies,
    view: helio_core::ViewDescription,
    /// Brings up whole shapes at once (tests and tools).
    at_once: bool,
}

impl BodiesPass {
    pub fn new(shared: SharedBodies, view: helio_core::ViewDescription) -> Self {
        let (decls, io) = BodiesPorts::declared(Vec::new());
        Self {
            decls,
            io,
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

    fn needs_frame(&self) -> bool {
        self.shared.pending()
    }

    /// Without bodies, nor any about to come, those it held go.
    fn draws_nothing(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        let none = scene
            .scene_buffers()
            .and_then(|buffers| buffers.payload(&super::VOXEL_BODIES))
            .is_none_or(|frame| frame.is_empty());
        if none {
            self.shared.lock().clear();
        }
        none
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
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

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut shared = self.shared.lock();
        let shared = &mut *shared;
        let frame = ctx.try_value(self.io.bodies).filter(|f| !f.is_empty());
        let Some(frame) = frame else {
            shared.clear();
            return Ok(());
        };
        let wanted = shared.wanted.clone();
        let world = shared.world(ctx.device, self.view);
        world.programs.smooth = frame.smooth();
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
        let table = self.io.scene.read(ctx);
        let materials = world.programs.scene.as_ref().map(|s| {
            let table = table.as_ref()?;
            let views = table.table.view_refs();
            let inputs = table.inputs(&views);
            s.bind(&world.programs.device, &world.cache, inputs)
        });
        let materials = match materials {
            Some(None) => return Ok(()),
            Some(bound) => bound,
            None => None,
        };
        let views = self.io.targets.ports().map(|port| ctx.view(port));
        let load = wgpu::LoadOp::Load;
        let store = wgpu::StoreOp::Store;
        let attachments = views.each_ref().map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load, store },
            })
        });
        let depth = ctx.view(self.io.depth);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("voxel bodies"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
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
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    /// What a shaded surface's look reads.
    scene: Option<SceneMaterialPorts>,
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
        let name = if surface {
            "VoxelBodySurfaces"
        } else {
            "VoxelBodyRays"
        };
        let mut io = Io::default();
        let ports = stream.declare_tracer(&mut io);
        let scene =
            matches!(program, Program::SurfaceFull).then(|| SceneMaterialPorts::declare(&mut io));
        Self {
            answers,
            program,
            frame: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("voxel body ray frame"),
                contents: bytemuck::cast_slice(&[id.0, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            name: helio_frame_api::static_name(&format!("{name} {}", stream.name)),
            decls: io.into_ports(),
            ports,
            scene,
            shared: shared.clone(),
            stream,
        }
    }
}

impl RenderPass for BodyRayPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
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
                let table = self.scene.and_then(|ports| ports.read(ctx));
                let bound = table.as_ref().and_then(|table| {
                    let views = table.table.view_refs();
                    let inputs = table.inputs(&views);
                    s.bind(&world.programs.device, &world.cache, inputs)
                });
                let Some(bound) = bound else {
                    return Ok(());
                };
                Some(bound)
            }
            _ => None,
        };
        let ports = &self.ports;
        if !(ctx.written(ports.header) && ctx.written(ports.rays) && ctx.written(ports.hits)) {
            return Ok(());
        }
        let header = &ctx.buffer(ports.header);
        let shades = Some(self.program) == surface;
        let mut buffers = vec![
            header.clone(),
            ctx.buffer(ports.rays),
            ctx.buffer(ports.hits),
            self.frame.clone(),
        ];
        if shades {
            let Some(surfaces) = ports.surfaces else {
                return Ok(());
            };
            buffers.push(ctx.buffer(surfaces));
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
        // Solid blocks: nothing passes them.
        way: helio_frame_api::rays::stream::no_way(),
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
    .with_ports::<BodiesPorts>()
    .drawer(Phase::GBuffer, 30)
}
