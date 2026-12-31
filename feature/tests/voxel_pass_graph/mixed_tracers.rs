//! Ray streams over a scene of three kinds: the terrain, meshes and a kind
//! only this test knows ([`Sheets`]), each with its own tracer. A consumer
//! reads the streams' rows back and compares every ray with the scene's
//! layout, so a tracer that takes a farther hit, drops another's or answers
//! an occlusion ray for the others shows in the ray that met them.

use super::*;
use helio_core::graph::ports::Buffer;
use helio_core::{PassContext, PassIo, PrepareContext, Result as HelioResult};
use helio_feature_api::pass_node;
use helio_frame_api::rays::stream::{
    self, unpack_unit, Answers, RayClass, RegisterRayTracer, SceneHit, SceneRay, SceneSurface,
    Stream, StreamBuffers, StreamHeader, StreamPorts, Tracer, TracerId, MASK_ALL,
};

/// What a sheet lets through of an occlusion ray, and its colour.
const THROUGH: [f32; 3] = [0.5, 0.25, 1.0];
const SHEET_COLOUR: [f32; 3] = [0.1, 0.2, 0.9];
const MESH_COLOUR: [f32; 3] = [0.8, 0.3, 0.1];

/// A square level sheet: its centre (world) and half its width.
type Sheet = (glam::DVec3, f32);

/// The third kind: sheets no triangle and no voxel holds.
struct Sheets(Arc<Vec<Sheet>>);

const SHEET_TRACER: &str = "test_sheets";

impl Feature for Sheets {
    fn id(&self) -> &'static str {
        "test.sheets"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let sheets = self.0.clone();
        registrar.ray_tracer(Tracer {
            name: SHEET_TRACER,
            supported: Arc::new(|_| true),
            trace: Arc::new(move |build, stream, id| {
                let pass = SheetPass::new(build.env.device, *stream, id, sheets.clone());
                build.graph.add_pass(Box::new(pass));
                Ok(())
            }),
            // The trace pass writes its hits' surfaces.
            surface: Arc::new(|_, _, _| Ok(())),
            way: stream::no_way(),
        });
    }
}

struct SheetPass {
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    stream: Stream,
    id: TracerId,
    sheets: Arc<Vec<Sheet>>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    rows: wgpu::Buffer,
    /// What an occlusion stream binds for its surfaces.
    no_surfaces: wgpu::Buffer,
}

impl SheetPass {
    fn new(device: &wgpu::Device, stream: Stream, id: TracerId, sheets: Arc<Vec<Sheet>>) -> Self {
        assert!(sheets.len() <= 16);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sheet tracer"),
            entries: &[
                entry(0, storage(true)),
                entry(1, storage(true)),
                entry(2, storage(false)),
                entry(3, storage(false)),
                entry(4, wgpu::BufferBindingType::Uniform),
            ],
        });
        let vector = |[r, g, b]: [f32; 3]| format!("vec3<f32>({r:?}, {g:?}, {b:?})");
        let source = format!(
            "{}const THROUGH = {};\nconst COLOUR = {};\n",
            include_str!("sheet_tracer.wgsl"),
            vector(THROUGH),
            vector(SHEET_COLOUR),
        );
        let module = helio_core::shader::module_with(
            device,
            "Sheet tracer",
            source.as_str(),
            &[
                stream::SNIPPET,
                stream::SURFACE_SNIPPET,
                helio_frame_api::gbuffer::SURFACE_SNIPPET,
            ],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sheet tracer"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sheet tracer"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Sheet tracer"),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut io = Io::default();
        let ports = stream.declare_tracer(&mut io);
        Self {
            decls: io.into_ports(),
            ports,
            stream,
            id,
            sheets,
            layout,
            pipeline,
            rows: buffer(17 * 16, wgpu::BufferUsages::UNIFORM),
            no_surfaces: buffer(64, wgpu::BufferUsages::STORAGE),
        }
    }
}

impl RenderPass for SheetPass {
    fn name(&self) -> &'static str {
        "SheetTracer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let occlusion = u32::from(self.stream.class == RayClass::Occlusion);
        let mut rows = [[0u32; 4]; 17];
        rows[0] = [self.id.0, occlusion, self.sheets.len() as u32, 0];
        for (row, (centre, half)) in rows[1..].iter_mut().zip(self.sheets.iter()) {
            let p = (*centre - ctx.world_origin).as_vec3();
            *row = [p.x, p.y, p.z, *half].map(f32::to_bits);
        }
        ctx.write_buffer(&self.rows, 0, bytemuck::cast_slice(&rows));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let of = |port: Port<Buffer>| ctx.buffer(port);
        let header = of(self.ports.header);
        let buffers = [
            header.clone(),
            of(self.ports.rays),
            of(self.ports.hits),
            self.ports.surfaces.map_or(self.no_surfaces.clone(), of),
            self.rows.clone(),
        ];
        let entries: Vec<_> = buffers
            .iter()
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        // A test: a bind group a frame is fine here.
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sheet tracer"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Sheet tracer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

/// One stream of the consumer, with its buffers and who answers it.
struct Probed {
    buffers: StreamBuffers,
    answers: Arc<Answers>,
    tracers: Vec<(TracerId, &'static str)>,
}

/// What the consumer built: its nearest-hit stream and its occlusion stream.
type Built = Arc<Mutex<Option<Arc<[Probed; 2]>>>>;

/// A ray of the test in the world: its start, its direction and its reach.
type WorldRay = (glam::DVec3, glam::DVec3, f32);

/// The most rays the consumer writes.
const RAYS: u32 = 64;
/// The occlusion rows' own words: light 5, asked from a surface no tracer
/// owns.
const ASKED: (u32, u32) = (5, SceneHit::ORIGIN_SURFACE);

fn streams() -> [Stream; 2] {
    [
        Stream::new("mixed_nearest", RayClass::Nearest, RAYS),
        Stream::new("mixed_occlusion", RayClass::Occlusion, RAYS),
    ]
}

/// A consumer that writes the same rays into both streams every frame.
struct Consumer {
    rays: Arc<Vec<WorldRay>>,
    built: Built,
}

struct ConsumerIo([StreamPorts; 2]);

impl Ports for ConsumerIo {
    fn declare(io: &mut Io) -> Self {
        Self(streams().map(|stream| stream.declare_owner(io)))
    }
}

struct ConsumerPass {
    decls: Vec<PortDecl>,
    io: ConsumerIo,
    rays: Arc<Vec<WorldRay>>,
    probed: Arc<[Probed; 2]>,
}

impl Feature for Consumer {
    fn id(&self) -> &'static str {
        "test.mixed_consumer"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let (rays, built) = (self.rays.clone(), self.built.clone());
        registrar.node(
            pass_node(
                "mixed_consumer",
                "Mixed Consumer",
                "Passes: Test",
                "Two ray streams' consumer.",
                move |build| {
                    let probed = Arc::new(streams().map(|stream| {
                        Probed {
                            buffers: StreamBuffers::new(build.env.device, &stream),
                            answers: stream::answers(build.env, &stream),
                            tracers: stream::tracer_names(build.env)
                                .into_iter()
                                .filter_map(|name| Some((stream::id_of(build.env, name)?, name)))
                                .collect(),
                        }
                    }));
                    *built.lock().unwrap() = Some(probed.clone());
                    let (decls, io) = ConsumerIo::declared(Vec::new());
                    build.graph.add_pass(Box::new(ConsumerPass {
                        decls,
                        io,
                        rays: rays.clone(),
                        probed,
                    }));
                    for stream in streams() {
                        stream::trace(build, &stream)?;
                    }
                    Ok(())
                },
            )
            .with_ports::<ConsumerIo>()
            .once_per_frame()
            .in_slot(Slot::Geometry, 50),
        );
    }
}

impl RenderPass for ConsumerPass {
    fn name(&self) -> &'static str {
        "MixedConsumer"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rays: Vec<SceneRay> = self
            .rays
            .iter()
            .map(|(from, dir, reach)| {
                SceneRay::new(
                    (*from - ctx.world_origin).as_vec3().to_array(),
                    *reach,
                    dir.as_vec3().to_array(),
                    SceneRay::cone(0.0, 0.0, MASK_ALL),
                )
            })
            .collect();
        let rows = [SceneHit::default(), SceneHit::ask(ASKED.0, ASKED.1)];
        for (probed, row) in self.probed.iter().zip(rows) {
            probed.answers.begin();
            let buffers = &probed.buffers;
            ctx.write_buffer(&buffers.rays, 0, bytemuck::cast_slice(&rays));
            ctx.write_buffer(
                &buffers.hits,
                0,
                bytemuck::cast_slice(&vec![row; rays.len()]),
            );
            let header = StreamHeader::of(rays.len() as u32);
            ctx.write_buffer(&buffers.header, 0, bytemuck::bytes_of(&header));
        }
        Ok(())
    }

    fn execute(&mut self, _ctx: &mut PassContext) -> HelioResult<()> {
        Ok(())
    }

    fn publish(&self, io: &mut PassIo<'_>) {
        for (probed, ports) in self.probed.iter().zip(&self.io.0) {
            probed.buffers.publish(ports, io);
        }
    }
}

/// A layer of a column: whose it is and the heights it fills (m above the
/// ground). Sheets are as thin as nothing.
#[derive(Clone, Copy)]
enum Layer {
    Mesh(f64, f64),
    Sheet(f64),
    Voxels(f64, f64),
}

impl Layer {
    fn tracer(self) -> &'static str {
        match self {
            Self::Mesh(..) => helio_pass_mesh_rays::TRACER,
            Self::Sheet(_) => SHEET_TRACER,
            Self::Voxels(..) => "voxel",
        }
    }

    fn heights(self) -> (f64, f64) {
        match self {
            Self::Mesh(lo, hi) | Self::Voxels(lo, hi) => (lo, hi),
            Self::Sheet(y) => (y, y),
        }
    }
}

/// Three kinds of geometry stand over and under each other in eight columns,
/// every kind the nearest to some ray and behind each of the others for
/// another, whatever order their tracers run in. Down and up each column go
/// long rays, and down it one that ends in the air:
///
/// - a nearest-hit row names the tracer of the first layer on the ray's way,
///   its distance, the face it met and (meshes, sheets) its colour;
/// - an occlusion row lets nothing through past a mesh or a voxel, `THROUGH`
///   past a sheet alone, everything where the way is free, and keeps the
///   consumer's words. Of a ray a sheet alone dims, it holds the sheet's
///   distance.
///
/// A layer past a ray's end counts for neither. Without ray queries the
/// meshes trace nothing, and the rest has to hold without them.
#[test]
fn rays_meet_the_nearest_of_meshes_voxels_and_a_third_kind() {
    use Layer::{Mesh, Sheet, Voxels};
    let _gpu = gpu_serial();
    // A block of terrain floats over columns 6 and 7.
    let block = Voxels(2.5, 4.5);
    let columns: [&[Layer]; 8] = [
        &[],
        &[Mesh(1.5, 2.0)],
        &[Sheet(2.5)],
        &[Mesh(1.5, 2.0), Sheet(3.5)],
        &[Sheet(2.0), Mesh(3.0, 3.5)],
        &[Mesh(-1.0, -0.5), Sheet(-0.3)],
        &[Sheet(1.0), Mesh(1.5, 2.0), block],
        &[Mesh(1.5, 2.0), block, Mesh(4.8, 5.0), Sheet(5.5)],
    ];
    // (From, up or down, reach.)
    let ways = [(6.0, -1.0, 100.0), (0.3, 1.0, 100.0), (6.0, -1.0, 3.0)];

    let ground = flat_world(None).surface_point(glam::DVec3::Y, 0.0);
    let column = |k: usize| ground + glam::DVec3::X * (k as f64 - 4.0);
    let planet = flat_world(Some((
        (column(6) + column(7)) * 0.5 + glam::DVec3::Y * 3.5,
        1.0,
    )));
    let up = planet.grid().up(ground);
    assert!(up.dot(glam::DVec3::Y) > 0.999_999, "a level world: {up:?}");
    let mut sheets = Vec::new();
    let mut rays = Vec::new();
    for (k, layers) in columns.iter().enumerate() {
        for layer in *layers {
            if let Sheet(y) = layer {
                sheets.push((column(k) + up * *y, 0.4));
            }
        }
        for (from, way, reach) in ways {
            // Off the voxels' edges.
            let start = column(k) + glam::DVec3::new(0.03, 0.0, 0.03) + up * from;
            rays.push((start, up * way, reach));
        }
    }
    let built = Built::default();
    let features = voxel_features()
        .with(Sheets(Arc::new(sheets)))
        .with(Consumer {
            rays: Arc::new(rays),
            built: built.clone(),
        });
    let Some(mut editor) = editor_with(320, 180, features, None, &[]) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    editor.set_sky(up.as_vec3(), None);
    for (k, layers) in columns.iter().enumerate() {
        for layer in *layers {
            if let Mesh(lo, hi) = layer {
                spawn_box(
                    &mut editor.scene.world,
                    (column(k) + up * ((lo + hi) * 0.5)).as_vec3(),
                    Vec3::new(0.4, ((hi - lo) * 0.5) as f32, 0.4),
                    MESH_COLOUR,
                );
            }
        }
    }
    editor.scene.world.flush_gpu_mirror(&editor.queue);
    editor.show(Some(PlanetFrame::single(planet, up.as_vec3())));
    let camera = Camera::perspective_look_to(
        ground + glam::DVec3::Z * 8.0 + up * 2.5,
        Vec3::NEG_Z,
        up.as_vec3(),
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        10_000.0,
    );
    let meshes = helio_pass_mesh_rays::mesh_rays_supported(&editor.device);
    let mut tlas = meshes.then(|| {
        helio_mesh_host::ray_tracing::SceneDbRayTracing::partial(
            editor.device.clone(),
            editor.queue.clone(),
        )
    });
    editor.settle_gi(&camera, 8, |editor| {
        editor.scene.world.flush_gpu_mirror(&editor.queue);
        if let Some(tlas) = &mut tlas {
            tlas.prepare(&editor.scene.world).unwrap();
            tlas.publish(&mut editor.renderer);
        }
    });

    let probed = built.lock().unwrap().clone().expect("the consumer built");
    let [nearest, occlusion] = &*probed;
    eprintln!("mixed tracers: {:?}, meshes: {meshes}", nearest.tracers);
    let name_of = |id| {
        let named = nearest.tracers.iter().find(|(tracer, _)| *tracer == id);
        named.map_or("nobody", |(_, name)| *name)
    };
    for (name, there) in [
        (helio_pass_mesh_rays::TRACER, meshes),
        ("voxel", true),
        (SHEET_TRACER, true),
    ] {
        let traces = nearest.tracers.iter().any(|(_, tracer)| *tracer == name);
        assert_eq!(traces, there, "{name} in {:?}", nearest.tracers);
    }
    for stream in [nearest, occlusion] {
        assert!(stream.answers.complete(), "a tracer answered short");
    }
    let words = editor.read_words(&nearest.buffers.hits);
    let hits: &[SceneHit] = bytemuck::cast_slice(&words);
    let words = editor.read_words(nearest.buffers.surfaces.as_ref().unwrap());
    let surfaces: &[SceneSurface] = bytemuck::cast_slice(&words);
    let words = editor.read_words(&occlusion.buffers.hits);
    let shadows: &[SceneHit] = bytemuck::cast_slice(&words);

    let mut wrong = Vec::new();
    // Rays by the tracer they should meet first.
    let mut met = std::collections::BTreeMap::<&str, u32>::new();
    let mut row = 0;
    for (k, layers) in columns.iter().enumerate() {
        for (from, way, reach) in ways {
            // The layers on the ray's way, nearest first, the ground last.
            let mut on_way: Vec<(f64, Layer)> = layers
                .iter()
                .copied()
                .chain([Voxels(f64::MIN, 0.0)])
                .filter(|layer| meshes || !matches!(layer, Mesh(..)))
                .map(|layer| {
                    let (lo, hi) = layer.heights();
                    (if way < 0.0 { from - hi } else { lo - from }, layer)
                })
                .filter(|(t, _)| *t > 0.0 && *t < f64::from(reach))
                .collect();
            on_way.sort_by(|a, b| a.0.total_cmp(&b.0));

            let (hit, surface, shadow) = (hits[row], surfaces[row], shadows[row]);
            row += 1;
            let mut check = |right: bool, what: String| {
                if !right {
                    wrong.push(format!(
                        "column {k} from {from} m, way {way}, reach {reach}: {what}"
                    ));
                }
            };
            // The terrain's surface lies on its voxels' faces (0.1 m).
            let near = |t: f32, at: f64, layer: Layer| {
                let slack = if matches!(layer, Voxels(..)) {
                    0.11
                } else {
                    0.005
                };
                (f64::from(t) - at).abs() < slack
            };
            let found = (hit.t > 0.0).then(|| name_of(hit.tracer()));
            let first = on_way.first().copied();
            *met.entry(first.map_or("none", |(_, layer)| layer.tracer()))
                .or_default() += 1;
            check(
                found == first.map(|(_, layer)| layer.tracer()),
                format!(
                    "met {found:?} at {}, not {:?}",
                    hit.t,
                    first.map(|f| (f.1.tracer(), f.0))
                ),
            );
            if let Some((at, layer)) = first {
                check(
                    near(hit.t, at, layer),
                    format!("met at {}, not {at}", hit.t),
                );
                check(!hit.inside(), "met from its inside".into());
                let face = Vec3::from_array(unpack_unit(surface.face)).dot(up.as_vec3());
                check(
                    (face + way as f32).abs() < 0.01,
                    format!("face {face} along up"),
                );
                let colour = match layer {
                    Mesh(..) => Some(MESH_COLOUR),
                    Sheet(_) => Some(SHEET_COLOUR),
                    Voxels(..) => None,
                };
                let got = surface.base_color();
                if let Some(colour) = colour {
                    let off = (0..3)
                        .map(|c| (got[c] - colour[c]).abs())
                        .fold(0.0, f32::max);
                    check(off < 0.01, format!("colour {got:?}, not {colour:?}"));
                }
            }

            let blocked = on_way.iter().any(|(_, layer)| !matches!(layer, Sheet(_)));
            let sheets = on_way.len() as i32;
            let through = THROUGH.map(|c| if blocked { 0.0 } else { c.powi(sheets) });
            let got = shadow.through();
            check(
                (0..3).all(|c| (got[c] - through[c]).abs() < 0.005),
                format!("lets {got:?} through, not {through:?}"),
            );
            check(
                (shadow.c, shadow.a) == ASKED,
                format!("the consumer's words became {:?}", (shadow.c, shadow.a)),
            );
            let held = f64::from(shadow.t);
            check(
                match first {
                    None => held == 0.0,
                    Some((at, _)) if !blocked => (held + at).abs() < 0.005,
                    // A tracer may stop at the first thing that blocks.
                    Some((at, _)) => held > at - 0.11 && held < f64::from(reach),
                },
                format!(
                    "occlusion distance {held}, of {first:?}",
                    first = first.map(|f| f.0)
                ),
            );
        }
    }
    eprintln!("first on the {row} rays' ways: {met:?}");
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
