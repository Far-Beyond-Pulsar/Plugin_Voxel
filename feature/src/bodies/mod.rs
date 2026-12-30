//! Free-form voxel bodies, drawn ([`helio_voxel_world::body`]: asteroids,
//! boulders, pieces that broke off): any number of them, each turned any
//! way, sharing shapes.
//!
//! * A body is its hull in the G-buffer phase before the terrain (a rock
//!   covers half of what its box does), a walk of the pixel's ray in each of its fragments (shaders/bodies.wgsl), with the
//!   terrain's own chunk trees, materials and textures (chunk_tree.wgsl,
//!   chunk_look.wgsl): one draw for all bodies of a look, near ones first,
//!   so what they cover costs a depth test.
//! * Each is drawn whole at one level, the finest whose cells are no
//!   smaller than a pixel where it is nearest, dissolving into the next;
//!   cells of a pixel or so are lit as the surface they stand for.
//! * Shadows, GI and reflections find them as they find everything: a tracer
//!   of the frame's ray streams ([`tracer`]) walks the same chunks, through a
//!   tree of the bodies' boxes built each frame ([`bvh`]).
//! * Chunks are held once however many shapes hold them ([`storage`]), so a
//!   field of rocks costs its few shapes, and a dug rock the chunks it was
//!   dug in. A body whose new cells are not up yet shows the ones it had.
//!
//! * A scene whose bodies may come at any moment says so, and names the
//!   shapes of those about to ([`BodiesFrame::coming`]): their chunks and the
//!   programs are there when they come, or a tree would be gone until then.
//!
//! A scene without either compiles, holds and records nothing; one that had
//! some keeps the programs for the next.

mod bvh;
mod pass;
mod storage;

use std::sync::{Arc, Mutex, MutexGuard};

use bytemuck::Zeroable;
use glam::{DQuat, DVec3, Mat3, Mat4, Vec3};
use helio_core::compile::Compiling;
use helio_core::gpu_cache::GpuCache;
use helio_voxel_world::body::VoxelBody;
use rustc_hash::FxHashMap;
use wgpu::util::DeviceExt;

pub use crate::frame::{BodiesFrame, BodyInstance, BodyLook};
pub(crate) use pass::node;
pub use pass::{tracer, BodiesPass, BodyRayPass};

use crate::chunks::residency::SMOOTH_PIXELS;
use crate::chunks::scene;
use crate::shape::BlockShapes;
use storage::{Drawn, Storage, Table};

/// Where scene content publishes its voxel bodies.
pub const VOXEL_BODIES: helio_core::PayloadContract<BodiesFrame> =
    helio_core::PayloadContract::new("voxel.bodies");

/// Bodies a frame draws at most (a ray hit names one in 20 bits).
pub const MAX_BODIES: usize = 1 << 20;

/// How near its box an eye counts as in it (m): nearer, the box's near side
/// may cross the view's near plane.
const NEAR: f32 = 0.5;

/// The draw source of the bodies: their own over the chunk's tree and look,
/// `early` the depth test before the walk (`SHADER_EARLY_DEPTH_TEST`), and
/// `smooth` for frames with bodies of a smooth surface, where each body says
/// which it is: a frame of blocks alone does not pay for the question.
pub(crate) fn draw_source(early: bool, smooth: bool) -> String {
    let source = |rel: &str, embedded: &'static str| {
        helio_core::shader::hot::source_text(env!("CARGO_MANIFEST_DIR"), rel, embedded).into_owned()
    };
    // A hit is no nearer than the box's side it is seen through: with
    // reversed depth, less than or equal to it.
    debug_assert_eq!(
        helio_core::depth::NEARER_EQUAL,
        wgpu::CompareFunction::GreaterEqual
    );
    let text = [
        format!(
            "const DOMAIN_UNIT: f32 = {};\n{} SMOOTH: bool = false;\nconst SHAPES: bool = false;\n",
            crate::grid::DOMAIN_UNIT,
            if smooth { "var<private>" } else { "const" },
        ),
        helio_core::shader::hot::source_text(
            helio_voxel_world::wgsl::DIR,
            helio_voxel_world::wgsl::NOISE_PATH,
            helio_voxel_world::wgsl::NOISE,
        )
        .into_owned(),
        helio_voxel_world::wgsl::SMOOTH.to_owned(),
        helio_frame_api::rays::stream::SNIPPET.source.to_owned(),
        helio_frame_api::rays::stream::SURFACE_SNIPPET
            .source
            .to_owned(),
        helio_frame_api::gbuffer::SURFACE_SNIPPET.source.to_owned(),
        helio_frame_api::gbuffer::OUTPUT_SNIPPET.source.to_owned(),
        helio_frame_api::gbuffer::MOTION_SNIPPET.source.to_owned(),
        helio_mats::MATERIAL_ROW_SNIPPET.source.to_owned(),
        source(
            "shaders/chunk_tree.wgsl",
            include_str!("../../shaders/chunk_tree.wgsl"),
        ),
        source(
            "shaders/chunk_look.wgsl",
            include_str!("../../shaders/chunk_look.wgsl"),
        ),
        source(
            "shaders/bodies.wgsl",
            include_str!("../../shaders/bodies.wgsl"),
        ),
    ]
    .join("\n");
    // The frame's prelude, which the snippets ask for.
    helio_core::shader::resolve(&text)
        .replace("WCOUNT(1)", "")
        .replace("SCENE_MATERIALS", scene::STUB)
        .replace(
            "OF_BODY(body)",
            if smooth {
                "SMOOTH = (body.levels & BODY_SMOOTH) != 0u;"
            } else {
                ""
            },
        )
        .replace(
            "BODY_EARLY",
            if early {
                "@early_depth_test(less_equal)"
            } else {
                ""
            },
        )
}

/// `BODY_SMOOTH` of bodies.wgsl.
const SMOOTH_BODY: u32 = 1 << 31;

/// `Body` of bodies.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuBody {
    place: [f32; 4],
    turn: [f32; 4],
    prev_place: [f32; 4],
    prev_turn: [f32; 4],
    lo: [f32; 3],
    level: f32,
    hi: [f32; 3],
    first_level: u32,
    levels: u32,
    look: u32,
    space: u32,
    hull: u32,
}

/// `BodyLook` of bodies.wgsl.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuLook {
    index: u32,
    nodes: u32,
    screen: [f32; 2],
}

/// Where a body was a frame ago, and the cells it was drawn with.
struct Seen {
    position: DVec3,
    rotation: DQuat,
    scale: f64,
    shape: Arc<VoxelBody>,
    frame: u64,
}

/// A look's materials on the GPU.
struct Look {
    of: BodyLook,
    materials: wgpu::Buffer,
    frame: wgpu::Buffer,
    group: Option<wgpu::BindGroup>,
}

/// Bodies drawn by one call: rows of the bodies' buffer of one look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Draw {
    look: u32,
    /// The eye is in these bodies' boxes.
    inside: bool,
    first: u32,
    end: u32,
}

/// The view bodies are drawn for.
pub(super) struct View<'a> {
    pub camera: &'a helio_core::GpuCameraUniforms,
    pub camera_buffer: &'a wgpu::Buffer,
    /// The frame's origin in the world.
    pub origin: DVec3,
    pub size: [u32; 2],
    pub frame: u64,
}

/// The kernels of a ray stream (bodies.wgsl), and the raster programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Program {
    Draw,
    Nearest,
    Occlusion,
    SurfaceDiffuse,
    SurfaceFull,
}

/// What [`Program`] compiles to.
enum Pipelines {
    /// The boxes' near sides, and their far sides.
    Draw([wgpu::RenderPipeline; 2]),
    Rays(wgpu::ComputePipeline),
}

struct Layouts {
    bodies: wgpu::BindGroupLayout,
    /// A trace's stream, and a surface pass's.
    stream: [wgpu::BindGroupLayout; 2],
}

/// What bodies are drawn and traced with, compiled once for a view.
struct Programs {
    device: wgpu::Device,
    view: helio_core::ViewDescription,
    layouts: Arc<Layouts>,
    /// The programs' modules, each made by the first that compiles: without the
    /// scene materials' textures, and with them; for blocks alone, and for
    /// smooth bodies too.
    modules: [[Arc<std::sync::OnceLock<wgpu::ShaderModule>>; 2]; 2],
    scene: Option<scene::SceneState>,
    /// By program, and whether for smooth bodies too.
    compiled: FxHashMap<(Program, bool), Arc<Compiling<Pipelines>>>,
    /// The frame has smooth bodies.
    smooth: bool,
}

/// The bodies of a graph's frame on the GPU: written by the G-buffer pass,
/// read by it and the ray passes.
struct BodyWorld {
    programs: Programs,
    cache: GpuCache,
    storage: Storage,
    bodies: Table,
    nodes: Table,
    looks: Vec<Look>,
    seen: FxHashMap<u64, Seen>,
    draws: Vec<Draw>,
    /// Bodies written this frame.
    count: u32,
    camera: Option<wgpu::Buffer>,
    /// The groups of `looks` hold these buffers' versions.
    bound: Option<(u64, wgpu::Buffer)>,
}

impl BodyWorld {
    /// Whether chunks are still to come up (a frame has time for a few) or a
    /// program is being compiled: both move only while frames are drawn.
    fn pending(&self) -> bool {
        !self.storage.settled() || self.programs.compiled.values().any(|p| p.is_pending())
    }
}

/// A graph's bodies, made when the first come (none: nothing to draw or
/// trace).
#[derive(Clone, Default)]
pub struct SharedBodies(Arc<Mutex<Shared>>);

#[derive(Default)]
struct Shared {
    world: Option<BodyWorld>,
    /// The programs of the last world, while there is none: a scene may have
    /// no body for a frame (a level that starts playing), or until one breaks off.
    idle: Option<Programs>,
    /// The ray programs the graph's streams need.
    wanted: Vec<Program>,
}

impl Shared {
    /// Lets the bodies go, and keeps their programs.
    fn clear(&mut self) {
        if let Some(world) = self.world.take() {
            self.idle = Some(world.programs);
        }
    }

    /// The bodies, made if there are none.
    fn world(
        &mut self,
        device: &wgpu::Device,
        view: helio_core::ViewDescription,
    ) -> &mut BodyWorld {
        let idle = &mut self.idle;
        self.world.get_or_insert_with(|| {
            BodyWorld::new(idle.take().unwrap_or_else(|| Programs::new(device, view)))
        })
    }
}

impl SharedBodies {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether the bodies need further frames though nothing changes.
    fn pending(&self) -> bool {
        self.lock().world.as_ref().is_some_and(BodyWorld::pending)
    }

    /// Bodies drawn, chunks held and their bytes, whether every shape is up,
    /// and whether every program is compiled: for tests and tools.
    pub fn stats(&self) -> BodyStats {
        let shared = self.lock();
        let Some(world) = &shared.world else {
            return BodyStats::default();
        };
        BodyStats {
            bodies: world.count as usize,
            drawn: world.draws.iter().map(|d| (d.end - d.first) as usize).sum(),
            chunks: world.storage.held(),
            bytes: world.storage.bytes(),
            settled: world.storage.settled()
                && world
                    .programs
                    .compiled
                    .values()
                    .all(|p| p.ready().is_some()),
        }
    }
}

/// [`SharedBodies::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyStats {
    pub bodies: usize,
    /// In view.
    pub drawn: usize,
    pub chunks: usize,
    pub bytes: u64,
    pub settled: bool,
}

/// A body's box (finest cells of its frame) at levels up to `coarsest`:
/// whole cells of that level, so every level drawn is within it.
fn body_box(shape: &VoxelBody, coarsest: u32) -> Option<[Vec3; 2]> {
    let [lo, hi] = shape.bounds()?;
    let cell = f64::from(1u32 << coarsest.min(30));
    let side = shape.voxel() * cell;
    Some([
        ((lo / side).floor() * cell).as_vec3(),
        ((hi / side).ceil() * cell).as_vec3(),
    ])
}

/// The level of a body of finest cells `voxel` m wide whose pixels are
/// `pixel` m wide at its nearest: cells no wider than a pixel, and past
/// three quarters of the way to the next level the share of pixels that
/// show it already.
fn level_for(voxel: f32, pixel: f32, levels: u32, finest: u32) -> f32 {
    let wanted = (pixel / voxel).max(1.0).log2();
    let share = ((wanted.fract() - 0.75) * 4.0).max(0.0);
    (wanted.floor() + share).clamp(finest as f32, (levels - 1) as f32)
}

impl BodyWorld {
    fn new(programs: Programs) -> Self {
        let device = &programs.device.clone();
        Self {
            programs,
            cache: GpuCache::new(),
            storage: Storage::new(device),
            bodies: Table::new(device, "voxel bodies", 4096),
            nodes: Table::new(device, "voxel body boxes", 4096),
            looks: Vec::new(),
            seen: FxHashMap::default(),
            draws: Vec::new(),
            count: 0,
            camera: None,
            bound: None,
        }
    }

    /// Takes the frame's bodies: their shapes' chunks, where they are, how
    /// they look and which of them `view` sees.
    fn update(&mut self, queue: &wgpu::Queue, frame: &BodiesFrame, view: &View<'_>, all: bool) {
        // The shapes shown: each body's, and the one it had until its new
        // one is up.
        let shapes = frame.bodies.iter().flat_map(|b| {
            let before = self.seen.get(&b.id).map(|s| &s.shape);
            [Some(&b.shape), before].into_iter().flatten()
        });
        let device = &self.programs.device;
        self.storage
            .sync(device, queue, shapes, &frame.coming, view.frame, all);
        self.sync_looks(&frame.looks);

        let camera = view.camera;
        let eye = Vec3::from_slice(&camera.position_near[..3]);
        let proj = Mat4::from_cols_array(&camera.proj);
        let planes = helio_core::depth::frustum_planes(camera.view_proj);
        // A pixel's width a metre away (an orthographic view's: anywhere).
        let ortho = proj.w_axis.w != 0.0;
        let pixel = 2.0 / (proj.y_axis.y.abs() * view.size[1].max(1) as f32);

        struct Placed {
            row: GpuBody,
            bounds: [Vec3; 2],
            /// From the eye to its bounding sphere.
            distance: f32,
            shown: bool,
            inside: bool,
        }
        let mut placed: Vec<Placed> = Vec::with_capacity(frame.bodies.len());
        for body in frame.bodies.iter().take(MAX_BODIES) {
            if body.look as usize >= self.looks.len() || body.scale.is_nan() || body.scale <= 0.0 {
                continue;
            }
            let voxel = |shape: &VoxelBody| (shape.voxel() * body.scale) as f32;
            let place = |shape: &Arc<VoxelBody>| -> Option<(Drawn, [Vec3; 2], f32, f32)> {
                let drawn = self.storage.drawn(shape)?;
                let [lo, hi] = body_box(shape, 0)?;
                let side = voxel(shape);
                let at = (body.position - view.origin).as_vec3()
                    + body.rotation.as_quat() * ((lo + hi) * 0.5 * side);
                let distance = (at.distance(eye) - (hi - lo).length() * 0.5 * side).max(0.0);
                let width = pixel * if ortho { 1.0 } else { distance };
                // A smooth surface is as fine with cells twice as wide.
                let cell = if shape.is_smooth() {
                    side / SMOOTH_PIXELS as f32
                } else {
                    side
                };
                let level = level_for(cell, width, drawn.levels, 0);
                Some((drawn, [lo, hi], level, distance))
            };
            // The cells it is to show; while they are not up as fine as it
            // is drawn, the ones it had.
            let own = place(&body.shape).filter(|(d, _, level, _)| d.finest as f32 <= *level);
            let kept = || {
                let before = self.seen.get(&body.id)?;
                if Arc::ptr_eq(&before.shape, &body.shape) {
                    return None;
                }
                Some((before.shape.clone(), place(&before.shape)?))
            };
            let (shape, (drawn, _, level, distance)) = match own {
                Some(own) => (body.shape.clone(), own),
                None => match kept().or_else(|| Some((body.shape.clone(), place(&body.shape)?))) {
                    Some(kept) => kept,
                    None => continue,
                },
            };
            let level = level.max(drawn.finest as f32);
            let Some([lo, hi]) = body_box(&shape, level.ceil() as u32) else {
                continue;
            };
            let side = voxel(&shape);
            let at = (body.position - view.origin).as_vec3();
            let turn = body.rotation.as_quat();
            let before = self
                .seen
                .get(&body.id)
                .filter(|s| s.frame + 1 == view.frame);
            let (was, was_turn, was_side) = before
                .map_or((body.position, body.rotation, body.scale), |s| {
                    (s.position, s.rotation, s.scale)
                });
            let was = (was - view.origin).as_vec3();
            let row = GpuBody {
                place: at.extend(side).to_array(),
                turn: turn.to_array(),
                prev_place: was.extend((shape.voxel() * was_side) as f32).to_array(),
                prev_turn: was_turn.as_quat().to_array(),
                lo: lo.to_array(),
                level,
                hi: hi.to_array(),
                first_level: drawn.first_level,
                levels: drawn.levels | if shape.is_smooth() { SMOOTH_BODY } else { 0 },
                look: body.look,
                space: body.space,
                hull: drawn.first_corner,
            };
            let [centre, half] = [(lo + hi) * 0.5 * side, (hi - lo) * 0.5 * side];
            let centre = at + turn * centre;
            let axes = Mat3::from_quat(turn) * side;
            let bounds = self
                .storage
                .corners(&shape)
                .iter()
                .map(|corner| at + axes * *corner)
                .fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[lo, hi], c| {
                    [lo.min(c), hi.max(c)]
                });
            let radius = half.length();
            let sees = camera
                .coordinate_space()
                .is_none_or(|space| space == body.space);
            let in_view = planes.iter().all(|p| {
                Vec3::from_slice(&p[..3]).dot(centre) + p[3]
                    >= -radius * Vec3::from_slice(&p[..3]).length()
            });
            let from = turn.inverse() * (eye - centre);
            placed.push(Placed {
                row,
                bounds,
                distance,
                shown: sees && in_view,
                inside: from.abs().cmple(half + NEAR).all(),
            });
            self.seen.insert(
                body.id,
                Seen {
                    position: body.position,
                    rotation: body.rotation,
                    scale: body.scale,
                    shape,
                    frame: view.frame,
                },
            );
        }
        self.seen.retain(|_, s| s.frame == view.frame);

        // What the view sees first, near to far; then what only rays meet.
        placed.sort_by(|a, b| {
            (b.shown, a.distance)
                .partial_cmp(&(a.shown, b.distance))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.draws.clear();
        for (i, p) in placed.iter().enumerate().take_while(|(_, p)| p.shown) {
            let i = i as u32;
            match self.draws.last_mut() {
                Some(d) if d.look == p.row.look && d.inside == p.inside => d.end = i + 1,
                _ => self.draws.push(Draw {
                    look: p.row.look,
                    inside: p.inside,
                    first: i,
                    end: i + 1,
                }),
            }
        }
        self.count = placed.len() as u32;
        let rows: Vec<GpuBody> = placed.iter().map(|p| p.row).collect();
        let boxes: Vec<[Vec3; 2]> = placed.iter().map(|p| p.bounds).collect();
        let nodes = bvh::build(&boxes);
        let mut regrown =
            self.bodies
                .write(&self.programs.device, queue, bytemuck::cast_slice(&rows));
        regrown |= self
            .nodes
            .write(&self.programs.device, queue, bytemuck::cast_slice(&nodes));
        if regrown {
            self.bound = None;
        }
        for (index, look) in self.looks.iter().enumerate() {
            let row = GpuLook {
                index: index as u32,
                nodes: nodes.len() as u32,
                screen: view.size.map(|v| v as f32),
            };
            queue.write_buffer(&look.frame, 0, bytemuck::bytes_of(&row));
        }
        self.camera = Some(view.camera_buffer.clone());
        self.bind();
    }

    /// The looks' materials, made or written where they changed.
    fn sync_looks(&mut self, looks: &[BodyLook]) {
        let same = |a: &BodyLook, b: &BodyLook| {
            let appearance = match (&a.appearance, &b.appearance) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            appearance && (Arc::ptr_eq(&a.textures, &b.textures) || a.textures == b.textures)
        };
        self.looks.truncate(looks.len());
        for (i, look) in looks.iter().enumerate() {
            if self.looks.get(i).is_some_and(|held| same(&held.of, look)) {
                continue;
            }
            let own = crate::terrain::TerrainAppearance::default();
            let table = crate::engine::material_table(
                look.appearance.as_deref().unwrap_or(&own),
                &look.textures,
                &BlockShapes::default(),
            );
            let made = Look {
                of: look.clone(),
                materials: self.programs.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("voxel body materials"),
                        contents: bytemuck::bytes_of(&*table),
                        usage: wgpu::BufferUsages::UNIFORM,
                    },
                ),
                frame: self
                    .programs
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("voxel body look"),
                        contents: bytemuck::bytes_of(&GpuLook::zeroed()),
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    }),
                group: None,
            };
            match self.looks.get_mut(i) {
                Some(held) => *held = made,
                None => self.looks.push(made),
            }
        }
    }

    /// Group 0 of each look, where a buffer of it changed.
    fn bind(&mut self) {
        let Some(camera) = self.camera.clone() else {
            return;
        };
        let bound = (self.storage.version, camera.clone());
        let fresh = self.bound.as_ref() != Some(&bound);
        for look in &mut self.looks {
            if !fresh && look.group.is_some() {
                continue;
            }
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = [
                (0, &camera),
                (1, &look.frame),
                (7, &look.materials),
                (9, &self.bodies.buffer),
                (10, &self.storage.levels.buffer),
                (11, &self.storage.grid.buffer),
                (12, &self.nodes.buffer),
                (13, &self.storage.hulls.buffer),
            ]
            .into_iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
            entries.extend(self.storage.entries());
            look.group = Some(
                self.programs
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("voxel bodies"),
                        layout: &self.programs.layouts.bodies,
                        entries: &entries,
                    }),
            );
        }
        self.bound = Some(bound);
    }

    /// Records the draws of the bodies in view with `pipelines` (the hulls'
    /// near sides, and their far sides) and the scene's `materials`.
    fn draw(
        &self,
        pass: &mut helio_core::RenderCmds<'_>,
        pipelines: [&wgpu::RenderPipeline; 2],
        materials: Option<&(wgpu::BindGroup, wgpu::BindGroup)>,
    ) {
        for draw in &self.draws {
            let Some(group) = &self.looks[draw.look as usize].group else {
                continue;
            };
            pass.set_pipeline(pipelines[usize::from(draw.inside)]);
            pass.set_bind_group(0, group, &[]);
            if let Some((textures, shore)) = materials {
                pass.set_bind_group(2, textures, &[]);
                pass.set_bind_group(3, shore, &[]);
            }
            pass.draw(0..self.storage.most_corners, draw.first..draw.end);
        }
    }
}

impl Programs {
    fn new(device: &wgpu::Device, view: helio_core::ViewDescription) -> Self {
        Self {
            device: device.clone(),
            view,
            layouts: Arc::new(Layouts::new(device)),
            modules: Default::default(),
            scene: scene::SceneState::new(device),
            compiled: FxHashMap::default(),
            smooth: false,
        }
    }

    /// Starts compiling `program` for the frame's bodies if nothing has.
    fn want(&mut self, program: Program) {
        let smooth = self.smooth;
        if self.compiled.contains_key(&(program, smooth)) {
            return;
        }
        // Only what shows the scene's textures names their groups.
        let scene = self.scene.as_ref().filter(|_| program.textured());
        let module = self.modules[usize::from(smooth)][usize::from(scene.is_some())].clone();
        let layouts = self.layouts.clone();
        let scene = scene.map(|s| (s.layout.clone(), s.shore_params_layout.clone(), s.capacity));
        let view = self.view;
        let label = format!("voxel bodies {program:?}");
        // All that a program's pipelines are built from (`Compiling::shared`).
        let tables = scene.as_ref().map(|(_, _, capacity)| *capacity);
        let key = (program, smooth, tables, format!("{view:?}"));
        self.compiled.insert(
            (program, smooth),
            Compiling::shared(&self.device, key, label, move |device| {
                let module = module.get_or_init(|| {
                    let early = device
                        .features()
                        .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
                    let mut source = draw_source(early, smooth);
                    if let Some((_, _, capacity)) = &scene {
                        source = scene::scene_source(&source, *capacity);
                    }
                    helio_core::shader::module(device, "voxel bodies", source.as_str())
                });
                program.build(device, module, &layouts, scene.as_ref(), view)
            }),
        );
    }

    /// `program` for the frame's bodies. Until the one that knows smooth bodies
    /// is there, one that was there shows them as blocks.
    fn ready(&self, program: Program) -> Option<&Pipelines> {
        let of = |smooth| self.compiled.get(&(program, smooth))?.ready();
        of(self.smooth).or_else(|| of(false))
    }
}

/// The scene materials' layouts (groups 2 and 3) and table capacity.
type SceneLayouts = (wgpu::BindGroupLayout, wgpu::BindGroupLayout, u32);

impl Program {
    /// Whether it shows the scene materials' textures (groups 2 and 3).
    fn textured(self) -> bool {
        matches!(self, Self::Draw | Self::SurfaceFull)
    }

    fn build(
        self,
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        layouts: &Layouts,
        scene: Option<&SceneLayouts>,
        view: helio_core::ViewDescription,
    ) -> Pipelines {
        let layout = |stream: Option<&wgpu::BindGroupLayout>| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("voxel bodies"),
                bind_group_layouts: &[
                    Some(&layouts.bodies),
                    stream,
                    scene.map(|s| &s.0),
                    scene.map(|s| &s.1),
                ][..if scene.is_some() { 4 } else { 2 }],
                immediate_size: 0,
            })
        };
        let entry = match self {
            Self::Draw => {
                let layout = layout(None);
                return Pipelines::Draw(
                    [
                        ("body_outside", wgpu::Face::Back),
                        ("body_inside", wgpu::Face::Front),
                    ]
                    .map(|(entry, cull)| draw_pipeline(device, module, &layout, entry, cull, view)),
                );
            }
            Self::Nearest => "body_nearest",
            Self::Occlusion => "body_occlusion",
            Self::SurfaceDiffuse => "body_surface_diffuse",
            Self::SurfaceFull => "body_surface_full",
        };
        let surface = matches!(self, Self::SurfaceDiffuse | Self::SurfaceFull);
        let layout = layout(Some(&layouts.stream[usize::from(surface)]));
        Pipelines::Rays(helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            },
        ))
    }
}

fn draw_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry: &str,
    cull: wgpu::Face,
    view: helio_core::ViewDescription,
) -> wgpu::RenderPipeline {
    let clip = [(
        helio_frame_api::view::CLIP_CONSTANT,
        f64::from(u8::from(view.clipped)),
    )];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("body_vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            front_face: view.front_face(),
            cull_mode: Some(cull),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(helio_core::depth::NEARER_EQUAL),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &clip,
                ..Default::default()
            },
            targets: &helio_frame_api::gbuffer::color_targets(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let all = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let shade = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let cs = wgpu::ShaderStages::COMPUTE;
        let uniform = wgpu::BufferBindingType::Uniform;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let mut bodies = vec![
            entry(0, all, read),
            entry(1, shade, uniform),
            entry(7, shade, uniform),
            entry(9, all, read),
            entry(10, shade, read),
            entry(11, shade, read),
            entry(12, shade, read),
            entry(13, wgpu::ShaderStages::VERTEX, read),
        ];
        bodies.extend(Storage::bindings().map(|b| entry(b, shade, read)));
        let stream = |surface: bool| {
            let mut entries = vec![
                entry(0, cs, read),
                entry(1, cs, read),
                entry(2, cs, write),
                entry(3, cs, uniform),
            ];
            if surface {
                entries.push(entry(4, cs, write));
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel body rays"),
                entries: &entries,
            })
        };
        Self {
            bodies: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("voxel bodies"),
                entries: &bodies,
            }),
            stream: [stream(false), stream(true)],
        }
    }
}

#[cfg(test)]
mod tests;
