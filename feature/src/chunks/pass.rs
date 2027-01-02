//! Chunk trees in Helio's render graph: residency, primary visibility, sky
//! occlusion and the gbuffer, of the volumes the scene publishes
//! ([`VOXEL_FRAME`]), each placed by its transform, in one world. Direct light
//! is the frame's direct pass, its occlusion rays answered by the chunk trees
//! and the sun's occlusion pages ([`super::rays`]). It answers what each volume's owner
//! asks of the drawn world (picks, a save's chunks) into the owner's inbox.

use super::{
    residency, Capacity, CaptureState, CaptureView, ChunkWorld, FrameTimings, LightingConfig,
    ResidencyConfig, UpdateStats, VolumeId,
};
use crate::engine::{MaterialTextures, PlanetFrame, TerrainAppearance, VolumeFrame, VOXEL_FRAME};
use glam::{DVec3, Mat4, Vec2, Vec3};
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::Result as HelioResult;
use helio_core::{
    DebugViewDescriptor, DebugViewLegend, DebugViewLegendStop, PassContext, PassIo, PortReads,
    PrepareContext, RenderPass,
};
use helio_frame_api::gbuffer::{self, GBufferTargets};
use helio_frame_api::lighting::sky::SKY_FRAME;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::scene::SceneMaterialPorts;

/// The primary view's [`ChunkWorld`], for the passes of its frame that draw
/// from it ([`VoxelCapturePass`] in secondary views, [`VoxelFeedbackPass`]).
#[derive(Clone, Copy)]
pub struct VoxelWorldRef(NonNull<ChunkWorld>);

// SAFETY: readers get a shared reference only, and only in a frame in which
// the [`ChunkPass`] that owns the world published it (the column is written
// per frame; the pass keeps the world in place, boxed with itself, and does
// not mutate it while its readers record).
unsafe impl Send for VoxelWorldRef {}
// SAFETY: as for `Send`: threads get no more than `&ChunkWorld`, and
// `ChunkWorld` is `Sync`.
unsafe impl Sync for VoxelWorldRef {}

impl VoxelWorldRef {
    pub(super) fn world(&self) -> &ChunkWorld {
        // SAFETY: see the impls above.
        unsafe { self.0.as_ref() }
    }
}

// What the `Sync` impl above rests on.
const _: fn() = || {
    fn sync<T: Sync>() {}
    sync::<ChunkWorld>();
};

/// The frame's voxel world ([`VoxelWorldRef`]).
pub const VOXEL_WORLD: Contract<Value<VoxelWorldRef>> =
    Contract::<Value<VoxelWorldRef>>::value("voxel_world", "helio.voxel.world");

/// The ports of [`ChunkPass`].
#[derive(Clone, Copy)]
pub struct ChunkPorts {
    targets: GBufferTargets,
    depth: Port<Texture>,
    scene: SceneMaterialPorts,
    frame: Opt<Value<PlanetFrame>>,
    sky_frame: Opt<Buffer>,
    ground_queries: Opt<Buffer>,
    ground_hits: Port<Buffer>,
    maps: Port<Texture>,
    pages: Port<Buffer>,
    sun_frame: Port<Buffer>,
    world: Port<Value<VoxelWorldRef>>,
}

impl Ports for ChunkPorts {
    fn declare(io: &mut Io) -> Self {
        let maps = helio_light_api::SUN_OCCLUSION_MAPS;
        let pages = helio_light_api::SUN_OCCLUSION_PAGES;
        let sun_frame = helio_light_api::SUN_OCCLUSION_FRAME;
        Self {
            targets: GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            scene: SceneMaterialPorts::declare(io),
            frame: io.payload(VOXEL_FRAME),
            sky_frame: io.maybe("sky_frame", SKY_FRAME),
            ground_queries: io.maybe("ground_queries", helio_foliage_api::GROUND_QUERIES),
            ground_hits: io.modify(
                "ground_hits",
                helio_foliage_api::GROUND_HITS,
                Access::StorageReadWrite,
            ),
            maps: io.publish(maps.name, maps),
            pages: io.publish(pages.name, pages),
            sun_frame: io.publish(sun_frame.name, sun_frame),
            world: io.publish("voxel_world", VOXEL_WORLD),
        }
    }
}

/// A frame's volume as the world holds it: the host's id, the world's, the
/// recipe it was added for (fingerprint), the look shown, and its owner's
/// requests in hand.
struct HeldVolume {
    id: u64,
    volume: VolumeId,
    recipe: u64,
    /// The appearance shown (none: the generator's own) and the scene
    /// materials it shows.
    look: Option<Arc<TerrainAppearance>>,
    textures: Arc<[MaterialTextures]>,
    /// The newest pick request taken (answered here or not this camera's).
    picked: u64,
}

/// Frames to keep drawing after a volume's look changed, so temporal
/// history settles on it before an on-demand host goes idle.
const LOOK_SETTLE_FRAMES: u32 = 32;

pub struct ChunkPass {
    decls: Vec<PortDecl>,
    io: ChunkPorts,
    config: ResidencyConfig,
    capacity: Capacity,
    lighting: LightingConfig,
    debug_mode: u32,
    world: Option<ChunkWorld>,
    /// The frame's volumes the world holds.
    held: Vec<HeldVolume>,
    shown: Option<Arc<PlanetFrame>>,
    /// Frames left to draw after a look changed ([`LOOK_SETTLE_FRAMES`]).
    settling: u32,
    last_eye: [Option<(DVec3, std::time::Instant)>; 2],
    /// Stereo draws can share a head-centred residency viewpoint while tracing
    /// from each actual eye. Inter-eye distance must not become movement velocity.
    residency_eye: Option<DVec3>,
    stats: UpdateStats,
    /// Frames whose GPU times came back, until taken.
    timings: Vec<FrameTimings>,
    /// Generation's milliseconds last frame (`ResidencyConfig::frame_ms`).
    budget_ms: Option<f64>,
    /// The last frame's CPU milliseconds: prepare, execute.
    cpu_ms: [f64; 2],
    /// How far each pixel's sky rays walk (`set_sky_reach`).
    sky_reach: Option<f32>,
    /// The last frame's projection jitter (NDC).
    last_jitter: [Vec2; 2],
    xr_mode: bool,
    /// The terrain as the ground foliage grows on (`chunks::ground`): shared with a
    /// foliage placement pass ([`Self::foliage_ground`]), its tiling and its answers.
    planet_ground: std::sync::Arc<super::ground::PlanetGround>,
    foliage_ground: std::sync::Arc<helio_foliage_api::GroundLink>,
    /// Where the cut each draw leaves for ray streams goes, for the
    /// terrain's tracer passes of the graph (`chunks::rays`).
    rays: Arc<super::rays::RayLink>,
    /// The graph's sun pages ([`ChunkPass::set_sun_pages`]).
    sun_pages: helio_light_api::SunPagesSlot,
}

/// What of `generate_ms` a frame may take, for `frame_ms` (what it should
/// last), `interval` (seconds since the last one) and the share of the ground
/// in view still coarser than wanted.
///
/// Generation keeps its pace per second at any frame rate: `generate_ms` is a
/// 60th of a second's share, scaled to the frame (a 165 Hz frame generates
/// 0.36 of it, so a fast display does not spend half its frame generating).
/// A frame is as long as it lasts, not as it should: at 35 frames a second on
/// that display it is 1.7 of it. Up to twice, and up to twice that where all
/// of the ground in view is coarse: big blocks are gone sooner for some
/// frames a little longer.
pub fn generation_share(frame_ms: Option<f64>, interval: Option<f64>, coarse: f64) -> f64 {
    let seconds = match (frame_ms.map(|ms| ms / 1000.0), interval) {
        (Some(paced), Some(measured)) => Some(paced.max(measured)),
        (paced, measured) => paced.or(measured),
    };
    seconds.map_or(1.0, |s| (s * 60.0).clamp(0.25, 2.0)) * (1.0 + coarse)
}

impl ChunkPass {
    /// The most the pass's world may hold (default: [`Capacity::default`]).
    pub fn with_capacity(mut self, capacity: Capacity) -> Self {
        self.capacity = capacity;
        self
    }

    /// How its terrain is lit (default: [`LightingConfig::default`]).
    pub fn with_lighting(mut self, lighting: LightingConfig) -> Self {
        self.lighting = lighting;
        self
    }

    /// A pass drawing the volumes the scene publishes ([`VOXEL_FRAME`]),
    /// with residency settings `config` (its pixel angle follows the
    /// camera) and default pool capacities.
    pub fn new(config: ResidencyConfig) -> Self {
        let planet_ground = std::sync::Arc::new(super::ground::PlanetGround::default());
        let foliage_ground = std::sync::Arc::new(
            helio_foliage_api::GroundLink::answered_elsewhere(Box::new(planet_ground.clone())),
        );
        let (decls, io) = ChunkPorts::declared(Vec::new());
        Self {
            config,
            capacity: Capacity::default(),
            lighting: LightingConfig::default(),
            debug_mode: 0,
            world: None,
            held: Vec::new(),
            shown: None,
            settling: 0,
            last_eye: [None; 2],
            residency_eye: None,
            stats: UpdateStats::default(),
            timings: Vec::new(),
            budget_ms: None,
            cpu_ms: [0.0; 2],
            sky_reach: None,
            last_jitter: [Vec2::ZERO; 2],
            xr_mode: false,
            planet_ground,
            foliage_ground,
            rays: Arc::default(),
            sun_pages: Default::default(),
            decls,
            io,
        }
    }

    /// The graph's ray link (`chunks::rays::SharedRayLink`): each draw's cut
    /// is published there for the terrain's tracer passes.
    pub fn set_ray_link(&mut self, link: Arc<super::rays::RayLink>) {
        self.rays = link;
    }

    /// The graph's sun pages: the world traces the terrain into them, beside
    /// whatever else fills pages in the graph.
    pub fn set_sun_pages(&mut self, slot: helio_light_api::SunPagesSlot) {
        self.sun_pages = slot;
        if let Some(world) = &mut self.world {
            world.share_sun_pages(&self.sun_pages);
        }
    }

    /// The terrain as the ground foliage grows on: give it to a foliage placement pass
    /// (`FoliagePlacePass::set_grounds`); this pass answers its queries and reports where
    /// the terrain changed under it.
    pub fn foliage_ground(&self) -> std::sync::Arc<helio_foliage_api::GroundLink> {
        self.foliage_ground.clone()
    }

    /// How far each pixel's sky rays walk (metres): the distance at which
    /// the frame's indirect diffuse resolves occlusion
    /// (`helio_frame_api::lighting::indirect_occlusion`), so the two do not
    /// darken the same occluder twice; none: the terrain's own reach
    /// ([`LightingConfig::sky_range_cells`]).
    pub fn set_sky_reach(&mut self, reach: Option<f32>) {
        self.sky_reach = reach;
    }

    /// How far each pixel's sky rays walk ([`Self::set_sky_reach`]).
    pub fn sky_reach(&self) -> Option<f32> {
        self.sky_reach
    }

    /// Override the position used for residency/prefetch, without changing the
    /// frame's tracing eye. Use the head centre for both draws of a stereo pair.
    pub fn set_residency_eye(&mut self, eye: Option<DVec3>) {
        self.residency_eye = eye;
    }

    /// Whether residency settles, the ray kernels compile, picks
    /// wait or a new look settles: a host rendering on demand
    /// keeps drawing meanwhile.
    fn wants_frames(&self) -> bool {
        let asked = self.shown.as_ref().is_some_and(|frame| {
            frame.volumes.iter().any(|v| {
                let held = self.held.iter().find(|h| h.id == v.volume.id);
                v.requests
                    .picks
                    .iter()
                    .any(|r| held.is_none_or(|h| r.id > h.picked))
            })
        });
        asked
            || self.settling > 0
            || self.world.as_ref().is_some_and(ChunkWorld::picks_in_flight)
            || self
                .world
                .as_ref()
                .is_none_or(|w| !w.settled() || !w.ray_pipelines_ready())
                && self.shown.as_ref().is_some_and(|f| !f.volumes.is_empty())
    }

    /// Whether volumes' chunks are held.
    pub fn has_world(&self) -> bool {
        self.world.is_some()
    }

    /// The world's volume of host volume `id`, once it holds it.
    pub fn volume_of(&self, id: u64) -> Option<VolumeId> {
        self.held.iter().find(|h| h.id == id).map(|h| h.volume)
    }

    /// The volumes' chunks, for diagnostics (trace counts, a pixel's trace).
    pub fn world(&self) -> Option<&ChunkWorld> {
        self.world.as_ref()
    }

    /// Whether nothing is left to generate for the current eye. Ray streams
    /// traced through the terrain see it in full too: its cut is drawn and
    /// its ray kernels compiled (`chunks::rays::RayLink::complete`).
    pub fn settled(&self) -> bool {
        self.world.as_ref().is_some_and(ChunkWorld::settled)
            && (self.rays.wanted().is_empty() || self.rays.complete(self.rays.wanted()))
    }

    /// What the sun's occlusion pages did last frame (`ChunkWorld::sun_page_stats`).
    pub fn sun_page_stats(&self) -> Option<super::SunPageStats> {
        self.world.as_ref().and_then(ChunkWorld::sun_page_stats)
    }

    /// The last frame's residency.
    pub fn stats(&self) -> &UpdateStats {
        &self.stats
    }

    /// The last frame's CPU milliseconds in the pass: prepare (edits,
    /// results), execute (residency, draw).
    pub fn cpu_ms(&self) -> [f64; 2] {
        self.cpu_ms
    }

    /// GPU times of frames that came back since the last call.
    pub fn take_timings(&mut self) -> Vec<FrameTimings> {
        std::mem::take(&mut self.timings)
    }

    /// One line for a host's diagnostics ([`RenderPass::diagnostics`]).
    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        let gpu = self.timings.last();
        format!(
            "chunks settled={} detail_pages={} detail_capacity={} chunk_slots={} leaf_pages={} leaf_page_capacity={} grow_ms={:.2} out_of_details={} drawn_nodes={} drawn_chunks={} resident_chunks={} evicted={} fading={} waiting={} footprints={} chunks={} budget={} coarse={:.3} worst_px={:.2} worst={} plan_age={} plan_ms={:.1} scale={:.2} chunk_budget={} root_chunks={} out_of_slots={} out_of_leaves={} cpu_ms={:?} draw_ms={:?} shade_ms={:?} denoise_ms={:?} generate_ms={:?} {}",
            self.settled(),
            s.detail_pages.0,
            s.detail_pages.1,
            s.chunk_slots,
            s.leaf_pages.0,
            s.leaf_pages.1,
            s.grow_ms,
            s.out_of_details,
            s.drawn_nodes,
            s.drawn_chunks,
            s.resident_chunks,
            s.evicted_chunks,
            s.fading_nodes,
            s.requests,
            s.generated_footprints,
            s.generated_chunks,
            s.budget,
            s.coarse_share,
            s.worst_px,
            s.worst.map_or("-".to_string(), |w| format!(
                "{}/{}/{}/{}",
                w.face, w.level, w.cx, w.cy
            )),
            s.plan_age,
            s.plan_ms,
            s.scale,
            s.chunk_budget,
            s.root_chunks,
            s.out_of_slots,
            s.out_of_leaves,
            s.cpu_ms,
            gpu.map(|t| t.draw),
            gpu.map(|t| t.shade),
            gpu.map(|t| t.denoise),
            gpu.map(|t| t.generate),
            self.world.as_ref().map(ChunkWorld::memory).unwrap_or_default(),
        )
    }
}

/// GPU times kept for a host that does not take them.
const KEEP_TIMINGS: usize = 256;

/// Whether the scene publishes at least one voxel volume this frame
/// ([`VOXEL_FRAME`]): what the terrain's passes that only work on volumes ask
/// to be members ([`RenderPass::is_member`]).
pub(super) fn scene_has_volumes(scene: &helio_core::SceneContent<'_>) -> bool {
    scene
        .scene_buffers()
        .and_then(|buffers| buffers.payload(&VOXEL_FRAME))
        .is_some_and(|frame| !frame.volumes.is_empty())
}

impl RenderPass for ChunkPass {
    fn set_frame_inputs(&mut self, inputs: &helio_core::RenderFrameInputs<'_>) {
        self.xr_mode = inputs.xr_mode;
    }

    fn name(&self) -> &'static str {
        "VoxelChunks"
    }

    /// A member while the scene publishes voxel volumes ([`VOXEL_FRAME`], the
    /// payload `prepare` reads, so the pass joins on the frame it appears).
    /// Without it the pass holds no world and records nothing; what a frame
    /// without volumes tells the foliage ground and the ray streams is told
    /// here, since a pass that is not a member is not prepared.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        // The graph's lock asks with no scene: nothing is known yet.
        let Some(buffers) = scene.scene_buffers() else {
            return false;
        };
        if buffers.payload(&VOXEL_FRAME).is_some() {
            return true;
        }
        self.release_volumes();
        false
    }
    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        self.debug_mode = previous.debug_mode;
        // A world's pools are bounded by the capacity it was made with: with
        // another, the first frame makes a new world from the published
        // volumes (their edits are theirs, so none is lost).
        if self.capacity == previous.capacity {
            self.world = previous.world.take();
            if let Some(world) = &mut self.world {
                world.set_debug_mode(self.debug_mode);
                world.share_sun_pages(&self.sun_pages);
            }
            self.held = std::mem::take(&mut previous.held);
            self.shown = previous.shown.take();
            self.settling = previous.settling;
        } else {
            // The old world's memory goes before the new one is made.
            previous.world = None;
            previous.held.clear();
        }
        self.residency_eye = previous.residency_eye;
        self.world.is_some()
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn needs_frame(&self) -> bool {
        self.wants_frames()
    }
    fn diagnostics(&self) -> Option<String> {
        self.shown.as_ref()?;
        let mut line = self.stats_line();
        if let Some(world) = self.world.as_ref().filter(|_| !self.settled()) {
            let rays = self.rays.wanted().is_empty() || self.rays.complete(self.rays.wanted());
            line += &format!(" settling: {}; rays {rays}", world.settle_report());
        }
        Some(line)
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let started = std::time::Instant::now();
        let result = self.prepare_frame(ctx);
        self.cpu_ms[0] = started.elapsed().as_secs_f64() * 1e3;
        result
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        if let Some((maps, pages, sun_frame)) =
            self.world.as_ref().and_then(ChunkWorld::sun_occlusion)
        {
            io.publish_view(self.io.maps, maps);
            io.publish_buffer(self.io.pages, pages);
            io.publish_buffer(self.io.sun_frame, sun_frame);
        }
        if let Some(world) = &self.world {
            io.publish(self.io.world, VoxelWorldRef(NonNull::from(world)));
        }
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let started = std::time::Instant::now();
        let result = self.execute_frame(ctx);
        self.cpu_ms[1] = started.elapsed().as_secs_f64() * 1e3;
        result
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
        if let Some(world) = &mut self.world {
            world.set_debug_mode(mode);
        }
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        static VIEWS: &[DebugViewDescriptor] = &[
            DebugViewDescriptor {
                name: "Voxel Trace Cost",
                debug_mode: 32,
                description: "Voxel surfaces shaded by primary-ray traversal work; red is cheaper, yellow and white are more expensive",
            },
            DebugViewDescriptor {
                name: "Voxel Levels",
                debug_mode: 34,
                description: "Voxel surfaces coloured by the octree level drawing them (level 0 finest)",
            },
            DebugViewDescriptor {
                name: "Voxel Levels (Left Half)",
                debug_mode: 35,
                description: "Voxel levels over the left half of the view, shading on the right",
            },
        ];
        VIEWS
    }

    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        static STOPS: &[DebugViewLegendStop] = &[
            DebugViewLegendStop {
                label: "0",
                color: [0, 0, 0],
            },
            DebugViewLegendStop {
                label: "64",
                color: [255, 0, 0],
            },
            DebugViewLegendStop {
                label: "128",
                color: [255, 255, 0],
            },
            DebugViewLegendStop {
                label: "192+",
                color: [255, 255, 255],
            },
        ];

        (debug_mode == 32).then_some(DebugViewLegend {
            title: "Voxel trace cost",
            unit: "ray steps",
            stops: STOPS,
        })
    }
}

impl ChunkPass {
    /// Starts what the scene's volumes need before the graph draws: the world
    /// exists and holds the frame's volumes, so their pipelines (draw,
    /// generation, ray streams) compile while the rest of the graph builds
    /// instead of when its first frame meets them. The first frame finds
    /// each volume held and follows its edits as for any other.
    pub fn precompile(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &PlanetFrame) {
        self.adopt_volumes(device, queue, frame);
    }

    /// Makes the world if there is none and brings its volumes to what
    /// `frame` holds: each volume followed by its edits (any history, in
    /// place), placed by its transform; another recipe, the volume added
    /// again. Adding a volume starts its pipelines compiling.
    fn adopt_volumes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &PlanetFrame) {
        let debug_mode = self.debug_mode;
        let capacity = self.capacity;
        let world = self.world.get_or_insert_with(|| {
            let mut world = ChunkWorld::with_capacity(device, queue, capacity);
            world.set_plain_colour(false);
            world.set_debug_mode(debug_mode);
            world.share_sun_pages(&self.sun_pages);
            world
        });
        let mut held = Vec::with_capacity(frame.volumes.len());
        for v in &frame.volumes {
            let planet = &v.volume.planet;
            let recipe = planet.recipe_fingerprint();
            let at = self.held.iter().position(|h| h.id == v.volume.id);
            let synced = at
                .filter(|&n| self.held[n].recipe == recipe)
                .and_then(|n| world.sync_edits(self.held[n].volume, planet));
            if synced.is_some() {
                let mut h = self.held.swap_remove(at.unwrap());
                world.set_transform(h.volume, v.volume.transform);
                world.set_space(h.volume, v.volume.space);
                if h.look != v.appearance || h.textures != v.textures {
                    show_look(world, h.volume, v);
                    h.look = v.appearance.clone();
                    h.textures = v.textures.clone();
                    self.settling = LOOK_SETTLE_FRAMES;
                }
                held.push(h);
                continue;
            }
            if let Some(n) = at {
                world.remove_volume(self.held.swap_remove(n).volume);
            }
            let volume = world.add_volume(v.volume.id, planet, v.volume.transform);
            world.set_space(volume, v.volume.space);
            if v.appearance.is_some() || !v.textures.is_empty() {
                show_look(world, volume, v);
            }
            self.last_eye = [None; 2];
            held.push(HeldVolume {
                id: v.volume.id,
                volume,
                recipe,
                look: v.appearance.clone(),
                textures: v.textures.clone(),
                picked: 0,
            });
        }
        // Volumes the frame no longer shows go.
        for gone in std::mem::replace(&mut self.held, held) {
            world.remove_volume(gone.volume);
        }
    }

    /// No volumes published: the chunks and storage go, foliage grows on its
    /// own ground and the ray streams have no terrain to answer for.
    fn release_volumes(&mut self) {
        self.planet_ground.set_absent(true);
        self.shown = None;
        self.world = None;
        self.held.clear();
        self.rays.publish(None);
        self.rays.set_volumes(false);
    }

    fn prepare_frame(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The last frame was submitted: its results can be mapped.
        if let Some(world) = &mut self.world {
            world.set_plain_colour(false);
            helio_core::cpu_scope!("VoxelChunks: submitted");
            world.submitted();
            self.timings.extend(world.take_timings());
            let excess = self.timings.len().saturating_sub(KEEP_TIMINGS);
            self.timings.drain(..excess);
        }
        self.settling = self.settling.saturating_sub(1);
        // No volumes published: the chunks and storage go.
        let frame = ctx.try_value(self.io.frame);
        // Without volumes the scene has no voxel ground: foliage grows on its own.
        self.planet_ground
            .set_absent(frame.as_ref().is_none_or(|frame| frame.volumes.is_empty()));
        let Some(frame) = frame else {
            self.release_volumes();
            return Ok(());
        };
        self.rays.set_volumes(!frame.volumes.is_empty());
        self.adopt_volumes(ctx.device, ctx.queue, &frame);
        let world = self.world.as_mut().expect("adopt_volumes made the world");
        // Foliage tiles the volume the world follows the eye on (its
        // primary; a rebuilt graph's new pass too).
        if let Some(v) = primary_volume(world, &self.held, &frame) {
            self.planet_ground
                .set_volume(*v.volume.planet.grid(), v.volume.transform);
        }
        self.shown = Some(frame);
        Ok(())
    }

    fn execute_frame(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(world), Some(frame)) = (&mut self.world, self.shown.clone()) else {
            return Ok(());
        };
        let targets = self.io.targets.ports().map(|port| ctx.view(port));
        let gbuffer = targets.each_ref();
        let depth = ctx.view(self.io.depth);
        let camera = ctx.camera_data;
        let eye_index = if self.xr_mode && camera.jitter_frame[3].to_bits() == 2 {
            1
        } else {
            0
        };
        // The tracer starts every perspective ray at zero. Its matrices must
        // therefore be eye-relative, and its absolute ray origin must be the
        // SAME eye as the renderer camera (including OpenXR's predicted pose
        // and each eye's offset). Residency follows it too, unless the host
        // set a head-centred eye for a stereo pair.
        let at = Vec3::from_slice(&camera.position_near[..3]);
        let (trace_eye, view_proj, prev_view_proj) = trace_camera(camera, ctx.world_origin);
        let proj = Mat4::from_cols_array(&camera.proj);
        let jitter = Vec2::from_slice(&camera.jitter_frame[..2]);
        let jitter = [
            jitter,
            std::mem::replace(&mut self.last_jitter[eye_index], jitter),
        ];
        let now = std::time::Instant::now();
        let residency_eye = self.residency_eye.unwrap_or(trace_eye);
        let interval =
            self.last_eye[eye_index].map(|(_, at)| now.duration_since(at).as_secs_f64().max(1e-3));
        let velocity = match (self.last_eye[eye_index], interval) {
            (Some((eye, _)), Some(dt)) => (residency_eye - eye) / dt,
            _ => DVec3::ZERO,
        };
        self.last_eye[eye_index] = Some((residency_eye, now));
        // In view: the cone around the camera's forward reaching the
        // frustum's corners. A pixel's angle sets the cut's detail.
        let tan_y = 1.0 / f64::from(proj.y_axis.y);
        let view = residency::View {
            forward: glam::Vec3::from_slice(&camera.forward_far[..3])
                .as_dvec3()
                .normalize(),
            cos_half: frustum_cos_half(proj, Vec2::from_slice(&camera.jitter_frame[..2])),
        };
        self.config.plan.pixel_angle = 2.0 * tan_y / f64::from(ctx.height.max(1));
        let near = camera.position_near[3];
        let sky_frame = ctx.try_buffer(self.io.sky_frame);
        // Foliage's ground exchange, where a placement pass asks it.
        let queries = ctx.try_buffer(self.io.ground_queries);
        let hits = ctx.buffer(self.io.ground_hits);
        let scene = self.io.scene.read(ctx);
        let views = scene.as_ref().map(|scene| scene.table.view_refs());
        let scene_inputs = scene
            .as_ref()
            .zip(views.as_deref())
            .map(|(scene, views)| scene.inputs(views));
        // The graph traces ray streams through the terrain: its draws keep
        // a cut for them and their kernels compile.
        world.want_rays(self.rays.wanted());
        let mut cmds = ctx.graphics_cmds();
        let encoder = &mut cmds;
        // The frame's length: the setting when it gives one, else the host's
        // pace (its display's refresh, `frame_budget_ms`).
        let mut config = self.config;
        config.frame_ms = config
            .frame_ms
            .or_else(|| ctx.frame_budget_ms().map(f64::from));
        let share = generation_share(config.frame_ms, interval, self.stats.coarse_share);
        config.generate_ms = config.generate_ms.map(|ms| ms * share);
        // It grows into what the last measured frame left of `frame_ms` on
        // the GPU and the CPU (its own generation counted in), by half a
        // millisecond a frame at most (measurements lag), up to three times
        // that; it falls at once.
        if let (Some(base), Some(frame_ms)) = (config.generate_ms, config.frame_ms) {
            let busy = match (ctx.last_frame_gpu_ms(), ctx.last_frame_cpu_ms()) {
                (Some(g), Some(c)) => Some(f64::from(g.max(c))),
                (g, c) => g.or(c).map(f64::from),
            };
            let room = busy.map_or(base, |busy| {
                (self.timings.last().map_or(0.0, |t| t.generate) + (frame_ms - busy) * 0.8)
                    .clamp(base, 3.0 * base)
            });
            let budget = room.min(self.budget_ms.unwrap_or(base) + 0.5);
            self.budget_ms = Some(budget);
            config.generate_ms = Some(budget);
        }
        ctx.begin_gpu_scope(encoder, "VoxelChunks: generate");
        self.stats = {
            helio_core::cpu_scope!("VoxelChunks: update");
            if let Some(seconds) = interval {
                world.set_frame_seconds(seconds);
            }
            world.update(
                encoder,
                residency_eye,
                velocity,
                Some(view),
                ctx.frame_num,
                &config,
            )
        };
        ctx.end_gpu_scope(encoder, "VoxelChunks: generate");
        world.set_sky_reach(self.sky_reach);
        world.set_lighting(self.lighting);
        // The atmosphere's sun disk sizes the shadows' penumbrae.
        world.set_atmosphere_frame(sky_frame);
        // The sun's occlusion by the terrain, for what else the sun lights
        // (fine cells and meshes in this draw, the GI probes' hits,
        // volumetric fog): the pages its readers asked for and lack.
        {
            helio_core::cpu_scope!("VoxelChunks: sun occlusion");
            ctx.begin_gpu_scope(encoder, "VoxelChunks: sun occlusion");
            world.draw_sun_occlusion(encoder, ctx.frame_num, trace_eye, frame.sun);
            ctx.end_gpu_scope(encoder, "VoxelChunks: sun occlusion");
        }
        let draw_scope = helio_core::CpuScope::new("VoxelChunks: draw");
        world.draw_for_eye(
            encoder,
            ctx.frame_num,
            trace_eye,
            view_proj,
            prev_view_proj,
            jitter,
            near,
            frame.sun,
            [ctx.width, ctx.height],
            Some(&depth),
            eye_index,
            camera.coordinate_space(),
            ctx,
        );
        drop(draw_scope);
        let ground_scope = helio_core::CpuScope::new("VoxelChunks: foliage ground");
        // Foliage's ground: where the drawn terrain changed, and this frame's
        // questions (`chunks::ground`) answered against the cut just drawn
        // (the primary volume's, and the others' near the eye).
        self.foliage_ground
            .push_changes(world.take_ground_changes());
        if let Some(question) = self.foliage_ground.take_question() {
            let planet = primary_volume(world, &self.held, &frame).map(|v| &v.volume.planet);
            if let (Some(queries), Some(planet)) = (&queries, planet) {
                // An unanswered batch is asked again: the hits of a world
                // that cannot draw yet are no ground's.
                ctx.begin_gpu_scope(encoder, "VoxelChunks: foliage ground");
                let asked =
                    world.probe_ground(encoder, queries, &hits, &question.tiles, planet, at);
                ctx.end_gpu_scope(encoder, "VoxelChunks: foliage ground");
                if asked {
                    self.foliage_ground.answer(question.batch);
                }
            }
        }
        drop(ground_scope);
        self.rays.push_ground(world.take_lamp_changes());
        self.rays.publish(world.ray_cut_with_scene(scene_inputs));
        {
            helio_core::cpu_scope!("VoxelChunks: publish scene");
            ctx.begin_gpu_scope(encoder, "VoxelChunks: publish");
            world.publish_scene(encoder, gbuffer, &depth, scene_inputs);
            ctx.end_gpu_scope(encoder, "VoxelChunks: publish");
        }
        helio_core::cpu_scope!("VoxelChunks: picks");
        // Picks along rays from this camera's eye: each volume's, at the
        // view points they cross. Others' are another camera's.
        for (h, v) in self.held.iter_mut().zip(&frame.volumes) {
            let Some(answers) = &v.requests.answers else {
                continue;
            };
            if !answers.is_drawn() && world.has_ground(h.volume) {
                answers.set_drawn();
            }
            let fresh: Vec<_> = v
                .requests
                .picks
                .iter()
                .filter(|r| r.id > h.picked)
                .collect();
            let mine: Vec<(u64, [f32; 2])> = fresh
                .iter()
                .filter_map(|r| Some((r.id, pick_uv(r, trace_eye, view_proj)?)))
                .collect();
            let taken = world.copy_picks(encoder, &mine, answers);
            // Taken, or not this camera's: done here. Untaken ones wait.
            let first_waiting = mine.get(taken).map(|(id, _)| *id);
            for r in fresh {
                if first_waiting.is_none_or(|w| r.id < w) {
                    h.picked = h.picked.max(r.id);
                }
            }
        }
        Ok(())
    }
}

/// A host's (or a test's) handle to the graph's [`ChunkPass`]
/// (`graph.offered(VOXEL_CHUNKS)`), shared with the [`ChunkNode`] that runs it.
#[derive(Clone)]
pub struct SharedChunks(Arc<Mutex<ChunkPass>>);

impl SharedChunks {
    /// The pass; not to be held over a render.
    pub fn lock(&self) -> MutexGuard<'_, ChunkPass> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The graph's handle to its [`ChunkPass`].
pub const VOXEL_CHUNKS: Contract<Value<SharedChunks>> =
    Contract::<Value<SharedChunks>>::value("voxel_chunks", "helio.voxel.chunks");

/// [`ChunkPass`] as a graph runs it, offering [`VOXEL_CHUNKS`].
pub struct ChunkNode {
    decls: Vec<PortDecl>,
    offered: Port<Value<SharedChunks>>,
    pass: SharedChunks,
}

impl ChunkNode {
    pub fn new(pass: ChunkPass) -> Self {
        let mut io = Io::default();
        ChunkPorts::declare(&mut io);
        let offered = io.offer("voxel_chunks", VOXEL_CHUNKS);
        Self {
            decls: io.into_ports(),
            offered,
            pass: SharedChunks(Arc::new(Mutex::new(pass))),
        }
    }
}

/// The pins of a node running [`ChunkNode`].
pub struct ChunkNodePorts;

impl Ports for ChunkNodePorts {
    fn declare(io: &mut Io) -> Self {
        ChunkPorts::declare(io);
        io.offer("voxel_chunks", VOXEL_CHUNKS);
        Self
    }
}

impl RenderPass for ChunkNode {
    fn name(&self) -> &'static str {
        self.pass.lock().name()
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn offer(&self, io: &mut PassIo<'_>) {
        io.publish(self.offered, self.pass.clone());
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        self.pass.lock().publish(io);
    }
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.pass.lock().is_member(scene)
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.pass.lock().prepare(ctx)
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.pass.lock().execute(ctx)
    }
    fn set_frame_inputs(&mut self, inputs: &helio_core::RenderFrameInputs<'_>) {
        self.pass.lock().set_frame_inputs(inputs);
    }
    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        let mut old = previous.pass.lock();
        self.pass.lock().inherit_persistent_state(&mut *old)
    }
    fn needs_frame(&self) -> bool {
        self.pass.lock().needs_frame()
    }
    fn diagnostics(&self) -> Option<String> {
        self.pass.lock().diagnostics()
    }
    fn set_debug_mode(&mut self, mode: u32) {
        self.pass.lock().set_debug_mode(mode);
    }
    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        self.pass.lock().debug_views()
    }
    fn debug_view_legend(&self, debug_mode: u32) -> Option<DebugViewLegend> {
        self.pass.lock().debug_view_legend(debug_mode)
    }
}

/// The ports of [`VoxelCapturePass`].
#[derive(Clone, Copy)]
pub struct CapturePorts {
    targets: GBufferTargets,
    depth: Port<Texture>,
    scene: SceneMaterialPorts,
    frame: Opt<Value<PlanetFrame>>,
    world: Opt<Value<VoxelWorldRef>>,
}

impl Ports for CapturePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            targets: GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            scene: SceneMaterialPorts::declare(io),
            frame: io.payload(VOXEL_FRAME),
            world: io.maybe("voxel_world", VOXEL_WORLD),
        }
    }
}

/// Secondary-view G-buffer drawer (`ViewKind::Capture`): traces and shades voxel
/// terrain using the primary graph's shared [`ChunkWorld`] with its own
/// targets, denoiser history, winding (`mirrored`), clip plane, and space filter.
pub struct VoxelCapturePass {
    decls: Vec<PortDecl>,
    io: CapturePorts,
    view: helio_core::ViewDescription,
    state: CaptureState,
    last_jitter: Vec2,
    /// How far each pixel's sky rays walk ([`Self::with_sky_reach`]).
    sky_reach: Option<f32>,
}

impl VoxelCapturePass {
    pub fn new(device: &wgpu::Device, size: [u32; 2], view: helio_core::ViewDescription) -> Self {
        let (decls, io) = CapturePorts::declared(Vec::new());
        Self {
            decls,
            io,
            view,
            state: CaptureState::new(device, size),
            last_jitter: Vec2::ZERO,
            sky_reach: None,
        }
    }

    /// How far each pixel's sky rays walk, by this view's own indirect
    /// diffuse ([`ChunkPass::set_sky_reach`]).
    pub fn with_sky_reach(mut self, reach: Option<f32>) -> Self {
        self.sky_reach = reach;
        self
    }
}

impl RenderPass for VoxelCapturePass {
    fn name(&self) -> &'static str {
        "VoxelCapture"
    }

    /// A member while the scene publishes at least one voxel volume: the
    /// capture draws nothing otherwise (`execute`).
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene_has_volumes(scene)
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::graph::RenderSize) {
        self.state.resize(device, size.internal);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(world_ref) = ctx.try_value(self.io.world) else {
            return Ok(());
        };
        let Some(frame) = ctx.try_value(self.io.frame) else {
            return Ok(());
        };
        if frame.volumes.is_empty() {
            return Ok(());
        }
        let targets = self.io.targets.ports().map(|port| ctx.view(port));
        let gbuffer = targets.each_ref();
        let depth = ctx.view(self.io.depth);

        let camera = ctx.camera_data;
        let at = Vec3::from_slice(&camera.position_near[..3]);
        let (trace_eye, view_proj, prev_view_proj) = trace_camera(camera, ctx.world_origin);
        let jitter_now = Vec2::from_slice(&camera.jitter_frame[..2]);
        let jitter = [
            jitter_now,
            std::mem::replace(&mut self.last_jitter, jitter_now),
        ];
        let scene = self.io.scene.read(ctx);
        let views = scene.as_ref().map(|scene| scene.table.view_refs());
        let scene_inputs = scene
            .as_ref()
            .zip(views.as_deref())
            .map(|(scene, views)| scene.inputs(views));

        let mut cmds = ctx.graphics_cmds();
        let encoder = &mut cmds;
        world_ref.world().draw_capture(
            encoder,
            &mut self.state,
            &CaptureView {
                frame: ctx.frame_num,
                eye: trace_eye,
                eye_frame: at,
                view_proj,
                prev_view_proj,
                jitter,
                near: camera.position_near[3],
                sun: frame.sun,
                size: [ctx.width, ctx.height],
                mirrored: self.view.mirrored,
                clip_plane: camera.clip_plane,
                space: camera.coordinate_space(),
                sky_reach: self.sky_reach,
                scene_depth: Some(&depth),
            },
        );
        world_ref
            .world()
            .publish_capture(encoder, &self.state, gbuffer, &depth, scene_inputs);
        Ok(())
    }
}

/// The ports of [`VoxelFeedbackPass`].
#[derive(Clone, Copy)]
pub struct FeedbackPorts {
    depth: Port<Texture>,
    scene: SceneMaterialPorts,
    world: Opt<Value<VoxelWorldRef>>,
}

impl Ports for FeedbackPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            depth: io.read("depth", gbuffer::DEPTH),
            scene: SceneMaterialPorts::declare(io),
            world: io.maybe("voxel_world", VOXEL_WORLD),
        }
    }
}

/// The terrain's texture feedback (`helio_mats::feedback`), in the frame's
/// `Slot::Feedback` after the G-buffer: notes which mip of each scene texture
/// the terrain the frame shows is read at, for the host's texture residency.
/// Without it a texture only the terrain shows (`scene_materials.wgsl` reads
/// the materials' table itself) is never seen to be wanted.
///
/// It draws nothing and owns nothing: the primary graph's [`ChunkWorld`] (the
/// [`ChunkPass`] publishes it as [`VOXEL_WORLD`], as it does for the
/// capture views) holds the hits of the frame and the compiled `scene_demand`
/// kernel, and the materials' table holds the buffer to note in. A frame the
/// feedback does not run in (`helio_mats::feedback::PERIOD`), a world with no
/// drawable hits and a device without the scene materials record nothing and
/// do not count as a measurement. What it costs is one load of the hit's words
/// for a sixteenth of the pixels the terrain covers: it follows the pixels,
/// never the chunks or the world's extent.
pub struct VoxelFeedbackPass {
    decls: Vec<PortDecl>,
    io: FeedbackPorts,
    /// The resolution the table measures at (`helio_mats::FeedbackLayout`): the
    /// block of pixels one thread of `scene_demand` stands for.
    layout: helio_mats::FeedbackLayout,
}

impl VoxelFeedbackPass {
    pub fn new(layout: helio_mats::FeedbackLayout) -> Self {
        let (decls, io) = FeedbackPorts::declared(Vec::new());
        Self { decls, io, layout }
    }
}

impl RenderPass for VoxelFeedbackPass {
    fn name(&self) -> &'static str {
        "VoxelFeedback"
    }

    /// A member while the scene publishes voxel volumes: there is no voxel
    /// world to take feedback from otherwise (`execute`).
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene
            .scene_buffers()
            .is_some_and(|buffers| buffers.payload(&VOXEL_FRAME).is_some())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(world_ref) = ctx.try_value(self.io.world) else {
            return Ok(());
        };
        let Some(scene) = self.io.scene.read(ctx) else {
            return Ok(());
        };
        // Not a render the pass runs in (its cadence, off, or a multiview frame).
        let depth = ctx.texture(self.io.depth);
        if helio_mats::feedback::skips(depth.as_ref(), Some(&scene.table)) {
            return Ok(());
        }
        let views = scene.table.view_refs();
        let scene_inputs = Some(scene.inputs(&views));
        let recorded = {
            let mut cmds = ctx.graphics_cmds();
            world_ref.world().record_scene_demand(
                &mut cmds,
                &scene.table.demand,
                &scene.table.feedback,
                self.layout.divisor,
                scene_inputs,
            )
        };
        if recorded {
            helio_mats::feedback::note_drawn_at(Some(&scene.table), self.layout.divisor);
        }
        Ok(())
    }
}

/// Shade `volume` as `frame` says: the owner's look, or its terrain
/// generator's own.
fn show_look(world: &mut ChunkWorld, volume: VolumeId, frame: &VolumeFrame) {
    match &frame.appearance {
        Some(appearance) => world.set_appearance(volume, appearance, &frame.textures),
        None => {
            let own = frame.volume.planet.field().appearance();
            world.set_appearance(volume, &own, &frame.textures);
        }
    }
}

/// Where `request`'s ray crosses this camera's view (0..1 from the top
/// left), when it leaves this camera's eye (`trace_eye`, eye-relative
/// `view_proj`) and is in view.
fn pick_uv(
    request: &crate::engine::PickRequest,
    trace_eye: DVec3,
    view_proj: Mat4,
) -> Option<[f32; 2]> {
    let off = request.origin.distance(trace_eye);
    if !(off <= 0.05 + trace_eye.length() * 1.0e-7) {
        return None;
    }
    let d = request.direction.try_normalize()?.as_vec3();
    let clip = view_proj * d.extend(1.0);
    if !(clip.w > 0.0) {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    let uv = [ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5];
    uv.iter().all(|c| (0.0..=1.0).contains(c)).then_some(uv)
}

/// The frame's volume the world takes as its primary (`ChunkWorld::primary`:
/// the one the eye is nearest the surface of), `held` in the frame's order.
fn primary_volume<'a>(
    world: &ChunkWorld,
    held: &[HeldVolume],
    frame: &'a PlanetFrame,
) -> Option<&'a crate::engine::VolumeFrame> {
    let primary = world.primary()?;
    let at = held.iter().position(|h| h.volume == primary)?;
    frame.volumes.get(at)
}

/// The voxel shader unprojects a direction from zero (`pixel_ray`), unlike
/// mesh projection which accepts geometry relative to any origin. Pair that
/// eye-relative matrix with the active camera's absolute position: the
/// frame's world origin plus the camera's position in the frame.
///
/// The matrix is the projection of the view's turn alone. Taking the eye's
/// place back out of `view_proj` leaves what an f32 rounds off of it, 0.1 mm
/// a kilometre from the frame's origin: nothing where a point is drawn, but
/// `pixel_ray` unprojects a point 0.2 m away, so every ray turned with it, by
/// centimetres on hills 500 m off. The depth published there lay off the
/// terrain, and a pixel's sun ray no longer found the step it stood on
/// (stripes: each step in its neighbour's shade).
pub(super) fn trace_camera(
    camera: &helio_core::GpuCameraUniforms,
    world_origin: DVec3,
) -> (DVec3, Mat4, Mat4) {
    let at = Vec3::from_slice(&camera.position_near[..3]);
    let eye = world_origin + at.as_dvec3();
    let from_eye = Mat4::from_translation(at);
    let mut turn = Mat4::from_cols_array(&camera.view);
    turn.w_axis = glam::Vec4::W;
    (
        eye,
        Mat4::from_cols_array(&camera.proj) * turn,
        // Previous VP is rebased into the CURRENT frame coordinates by Helio.
        Mat4::from_cols_array(&camera.prev_view_proj) * from_eye,
    )
}

/// XR frusta are asymmetric: include the offset on each axis so chunks at the
/// wider edge of either eye are not rejected by the residency cone. The
/// projection's per-frame jitter (an NDC translation, `jitter`) is not part of
/// the frustum: it would change the view every frame, and a view that changes
/// is planned again and never settles.
fn frustum_cos_half(proj: Mat4, jitter: Vec2) -> f64 {
    let proj = Mat4::from_translation(-jitter.extend(0.0)) * proj;
    let tan_x = (1.0 + f64::from(proj.z_axis.x).abs()) / f64::from(proj.x_axis.x).abs();
    let tan_y = (1.0 + f64::from(proj.z_axis.y).abs()) / f64::from(proj.y_axis.y).abs();
    (tan_x * tan_x + tan_y * tan_y).sqrt().atan().cos()
}

#[cfg(test)]
mod stereo_tests {
    use super::*;

    #[test]
    fn voxel_rays_and_mesh_projection_agree_for_moving_stereo_eyes() {
        let origin = DVec3::new(6_371_200.0, -1024.0, 2048.0);
        let old_head = Vec3::new(7.0, 2.0, -3.0);
        // Keep the app's earlier input pose unchanged while rendering newer
        // translated/rotated eyes, as OpenXR's predicted display poses do.
        let landmarks = [
            Vec3::new(8.0, 1.0, -10.0),
            Vec3::new(4.0, 4.0, -12.0),
            Vec3::new(10.0, -1.0, -20.0),
        ];
        for motion in [Vec3::ZERO, Vec3::new(0.3, -0.6, 0.2)] {
            for yaw in [0.0, 0.6, -0.4] {
                let orientation = glam::Quat::from_rotation_y(yaw)
                    * glam::Quat::from_rotation_x(-0.2)
                    * glam::Quat::from_rotation_z(0.15);
                for side in [-1.0, 1.0] {
                    let at = old_head + motion + orientation * Vec3::X * (side * 0.032);
                    let pose = Mat4::from_rotation_translation(orientation, at);
                    let mut proj = helio_core::depth::perspective(1.4, 1.1, 0.05);
                    proj.z_axis.x = side * 0.15;
                    let view = pose.inverse();
                    let camera = helio_core::GpuCameraUniforms::new(
                        view,
                        proj,
                        at,
                        0.05,
                        1000.0,
                        0,
                        [0.0; 2],
                        proj * view,
                    );
                    let (eye, vp, _) = trace_camera(&camera, origin);
                    assert!(eye.distance(origin + at.as_dvec3()) < 1e-9);
                    let rays = super::super::ray_plane(vp, [128, 128]);
                    for point in landmarks {
                        // Rasterized foliage sees this fixed world landmark.
                        let ndc = (proj * view).project_point3(point);
                        let expected = (point - at).normalize();
                        // Mirror chunk_draw.wgsl::pixel_ray: it unprojects a
                        // POINT and normalizes it, assuming the eye is zero.
                        let ray = vp
                            .inverse()
                            .project_point3(Vec3::new(ndc.x, ndc.y, 0.5))
                            .normalize();
                        assert!(
                            ray.distance(expected) < 2e-4,
                            "shader ray drift: {ray:?} != {expected:?}"
                        );
                        let pixel =
                            Vec2::new((ndc.x + 1.0) * 64.0 - 0.5, (1.0 - ndc.y) * 64.0 - 0.5);
                        let plane_ray = (Vec3::from_slice(&rays[0])
                            + Vec3::from_slice(&rays[1]) * pixel.x
                            + Vec3::from_slice(&rays[2]) * pixel.y)
                            .normalize();
                        assert!(plane_ray.distance(expected) < 5e-4, "ray plane drift");
                        let world_point = origin + point.as_dvec3();
                        let distance = world_point.distance(eye);
                        assert!((eye + ray.as_dvec3() * distance).distance(world_point) < 0.005);
                    }
                }
            }
        }
    }

    /// The terrain a pixel's ray meets lies where the frame's camera draws
    /// it, wherever the eye is about the frame's origin: far better than the
    /// 1e-5 of its distance a sun ray's origin may lie off its surface
    /// (`scene_surface_offset`).
    #[test]
    fn rays_meet_what_the_camera_draws_far_from_the_origin() {
        let origin = DVec3::new(0.0, 6_371_328.0, 0.0);
        for at in [
            Vec3::new(0.0, -159.1, 0.0),
            Vec3::new(900.3, 1000.7, -870.9),
            Vec3::new(-1023.9, 511.3, 77.7),
        ] {
            for turn in 0..40 {
                let forward =
                    glam::Quat::from_rotation_y(turn as f32 * 0.157) * Vec3::new(0.0, -0.05, -1.0);
                let proj = helio_core::depth::perspective(1.05, 16.0 / 9.0, 0.1);
                let view = glam::camera::rh::view::look_to_mat4(at, forward.normalize(), Vec3::Y);
                let camera = helio_core::GpuCameraUniforms::new(
                    view,
                    proj,
                    at,
                    0.1,
                    1e7,
                    0,
                    [0.0; 2],
                    proj * view,
                );
                let (_, vp, _) = trace_camera(&camera, origin);
                let rays = super::super::ray_plane(vp, [2560, 1440]);
                let exact = (proj.as_dmat4() * {
                    let mut turn = view.as_dmat4();
                    turn.w_axis = glam::DVec4::W;
                    turn
                })
                .inverse();
                for (x, y) in [(0.0f32, 0.0f32), (31.0, 1290.0), (2559.0, 5.0)] {
                    let ndc = Vec2::new(
                        (x + 0.5) / 2560.0 * 2.0 - 1.0,
                        1.0 - (y + 0.5) / 1440.0 * 2.0,
                    );
                    let expected = exact.project_point3(ndc.extend(0.5).as_dvec3()).normalize();
                    let ray = vp.inverse().project_point3(ndc.extend(0.5)).normalize();
                    let off = (ray.as_dvec3() - expected).length();
                    assert!(off < 1e-6, "a pixel's ray is {off:.1e} off at {at}");
                    let plane = (Vec3::from_slice(&rays[0])
                        + Vec3::from_slice(&rays[1]) * x
                        + Vec3::from_slice(&rays[2]) * y)
                        .normalize();
                    let off = (plane.as_dvec3() - expected).length();
                    assert!(off < 1e-6, "the rays' plane is {off:.1e} off at {at}");
                }
            }
        }
    }

    #[test]
    fn voxel_previous_projection_uses_current_eye_after_origin_rebase() {
        let origin = DVec3::new(6_371_200.0, 0.0, 0.0);
        let old_origin = origin - DVec3::new(128.0, 0.0, 0.0);
        let at = Vec3::new(0.1, 1.4, 0.0);
        let old_at = Vec3::new(127.9, 1.8, 0.1);
        let proj = helio_core::depth::perspective(1.4, 1.1, 0.05);
        let old_vp = proj * Mat4::from_translation(-old_at);
        let rebased_previous = old_vp * Mat4::from_translation((origin - old_origin).as_vec3());
        let camera = helio_core::GpuCameraUniforms::new(
            Mat4::from_translation(-at),
            proj,
            at,
            0.05,
            1000.0,
            0,
            [0.0; 2],
            rebased_previous,
        );
        let (eye, _, previous) = trace_camera(&camera, origin);
        let landmark = origin + DVec3::new(1.0, 2.0, -8.0);
        let expected = old_vp.project_point3((landmark - old_origin).as_vec3());
        let actual = previous.project_point3((landmark - eye).as_vec3());
        assert!(actual.distance(expected) < 1e-5);
    }

    #[test]
    fn residency_cone_contains_all_asymmetric_frustum_corners() {
        for offset in [-0.45, 0.0, 0.45] {
            let mut proj = helio_core::depth::perspective(1.4, 1.1, 0.05);
            proj.z_axis.x = offset;
            proj.z_axis.y = 0.2;
            let inverse = proj.inverse();
            let cos_half = frustum_cos_half(proj, Vec2::ZERO);
            for x in [-1.0, 1.0] {
                for y in [-1.0, 1.0] {
                    let ray = inverse.project_point3(Vec3::new(x, y, 1.0)).normalize();
                    assert!(
                        f64::from(-ray.z) + 1e-7 >= cos_half,
                        "corner {ray:?} was culled"
                    );
                }
            }
        }
    }

    #[test]
    fn residency_cone_ignores_projection_jitter() {
        let proj = helio_core::depth::perspective(1.2, 16.0 / 9.0, 0.05);
        let still = frustum_cos_half(proj, Vec2::ZERO);
        for frame in 0..8 {
            let [x, y] = helio_core::temporal::r1_r2_jitter(frame);
            let jitter = Vec2::new(x * 2.0 / 1600.0, y * 2.0 / 900.0);
            let jittered = Mat4::from_translation(jitter.extend(0.0)) * proj;
            assert_eq!(frustum_cos_half(jittered, jitter), still);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::generation_share;

    #[test]
    fn a_slow_frame_on_a_fast_display_generates_for_as_long_as_it_lasts() {
        let (fast, slow) = (Some(1000.0 / 165.0), Some(1.0 / 35.0));
        // On pace: the display's frame.
        assert!((generation_share(fast, Some(1.0 / 165.0), 0.0) - 60.0 / 165.0).abs() < 1e-9);
        // Behind it: the frame's own length, as with no pace known.
        let behind = generation_share(fast, slow, 0.0);
        assert!((behind - 60.0 / 35.0).abs() < 1e-9);
        assert_eq!(behind, generation_share(None, slow, 0.0));
        // Back from a pause, twice at most; on coarse ground, twice that.
        assert_eq!(generation_share(fast, Some(5.0), 0.0), 2.0);
        assert_eq!(generation_share(fast, Some(5.0), 1.0), 4.0);
        assert_eq!(generation_share(None, None, 0.0), 1.0);
    }
}
