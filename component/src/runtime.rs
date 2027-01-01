//! The world of each voxel terrain, owned by its runtime.
//!
//! Every enabled terrain instance has a [`VoxelTerrainRuntime`], a
//! component SceneDB keeps beside the terrain (never saved): one world per
//! terrain, which every reader shares (block methods, the camera's ground,
//! the renderer). The world is built on the runtime's own worker thread,
//! never on the game or render thread: a journal that only grew extends a
//! copy of the world shown, one that parts from the one shown goes on from
//! where they part, got to by undoing or, where that takes longer, by building
//! that much anew. Either way the edits that are new are counted for block
//! events. Anything else (a new recipe, a loaded level) rebuilds it. A
//! loaded level's edits are read from their file first
//! ([`crate::edit_files`]). Until a build lands, readers see the last world built; a
//! source that does not build keeps it, and says why.
//!
//! [`VoxelWorlds`] is the scene subsystem that drives them: it keeps
//! journals on their ground and skies on their terrain
//! ([`crate::sync`]), asks each terrain's runtime for the world the
//! terrain describes, turns the edits a build applied into the terrain's
//! block events, and stamps sculpt samples whose picks were answered
//! ([`crate::sculpt`]). It steps the asteroid fields too
//! ([`crate::asteroids::field`]) and keeps the pieces that fell off terrains
//! ([`crate::falling`]).
//!
//! What the renderer draws is what the runtimes publish: every frame the
//! scene's voxel worlds go to the voxel pass as a payload
//! ([`helio_pass_voxel_planet::engine::VOXEL_FRAME`], [`publish_payload`],
//! which the plugin's root crate registers),
//! each with its look and what its runtime asks of the drawn world (picks
//! along rays). The pass answers into the runtime's
//! inbox.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use glam::{DVec3, Vec3};
use helio_voxel_data::{EditKey, VoxelBrushEdit, VoxelEditJournal};
use helio_voxel_world::edit_yield::EditYield;
use helio_voxel_world::fingerprint::grid_fingerprint;
use helio_voxel_world::frame::{
    MaterialTextures, PickHit, PickRequest, PlanetFrame, VolumeAnswers, VolumeFrame, VolumeRequests,
};
use helio_voxel_world::queries::WorldQueries;
use helio_voxel_world::terrain::{TerrainAppearance, material};
use helio_voxel_world::{Brush, Planet, VoxelVolume};
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

#[cfg(feature = "gpu")]
use crate::ground_look::GroundLooks;
use crate::shapes::{Blocks, Listed, block_shapes};
use crate::stamps::StampSync;
use crate::sync::VoxelWorldSync;
use crate::world::{WorldSource, block_brush, entity_source, is_generated, journal_planet};
use crate::{BlockData, BlockMaterialChange, VoxelTerrainComponent};

/// Worker threads answering a world's brick queries. They sleep until somebody
/// asks; what goes fast over the ground needs a new stretch of it at once.
fn query_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |cores| (cores.get() / 2).max(2))
}
/// Block events a terrain keeps for listeners that have not run yet (an
/// editor scene never ticks its components): past it the oldest go.
const MAX_PENDING_EVENTS: usize = 10_000;

/// The world a terrain describes: what it is made from and its journal.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldTarget {
    pub source: WorldSource,
    /// The shapes of blocks it lists: nothing of the ground follows from them,
    /// so a world takes others as it takes edits.
    pub shapes: Listed,
    /// How far the wind moved its dunes (m), in whole cells: its world takes
    /// this as it takes edits.
    pub dunes_moved: f64,
    pub edits: VoxelEditJournal,
}

/// A built world: the target it was built for (its edits read) and the world.
#[derive(Clone)]
pub struct BuiltWorld {
    pub target: WorldTarget,
    /// Its shaped blocks, with the numbers its cells have.
    pub blocks: Arc<Blocks>,
    pub planet: Arc<Planet>,
}

struct Request {
    target: WorldTarget,
    base: Option<Arc<BuiltWorld>>,
}

/// A build's outcome: the world and how it came from its base, or
/// why it has none.
type Built = Result<(BuiltWorld, Option<Applied>), Failed>;

/// Why a target has no world.
#[derive(Debug)]
struct Failed {
    reason: String,
    /// Whether building it again later may do: its edits' file was not there
    /// or not whole (a shared project's, still on its way).
    again: bool,
}

impl From<String> for Failed {
    fn from(reason: String) -> Self {
        Self {
            reason,
            again: false,
        }
    }
}

/// How long a build that may do later waits.
const AGAIN: Duration = Duration::from_secs(1);

/// How a world came from the one shown before.
pub(crate) struct Applied {
    /// The world with the edits that both have at the beginning.
    pub base: Arc<Planet>,
    /// The edits after those, in order.
    pub edits: Vec<AppliedEdit>,
}

pub(crate) struct AppliedEdit {
    pub key: EditKey,
    pub brush: Brush,
    /// The world shown before did not have it anywhere.
    pub new: bool,
}

/// Of which new edits block events tell ([`TerrainWorld::count`]).
#[derive(Clone, Copy)]
enum Counted {
    None,
    /// Those made here.
    Own,
    All,
}

struct Landed {
    target: WorldTarget,
    built: Built,
}

#[derive(Default)]
struct State {
    shown: Option<Arc<BuiltWorld>>,
    /// The target being built.
    building: Option<WorldTarget>,
    /// Why the terrain has no world for what it describes: the target that
    /// failed to build (not built again), or `None` when the terrain's
    /// description itself is invalid.
    rejected: Option<(Option<WorldTarget>, String)>,
    /// When the target that failed is worth building again.
    again: Option<Instant>,
    /// Since when builds fail for an edits' file that is not there or not
    /// whole. It stays while the build is tried again.
    late_since: Option<Instant>,
    /// The terrain describes other ground than the world shown has.
    other_ground: bool,
}

impl State {
    /// [`TerrainWorld::has_failed`].
    fn has_failed(&self) -> bool {
        match self.late_since {
            Some(since) => since.elapsed() >= crate::area_ready::LONGEST,
            // The one asked for after a failure may succeed.
            None => self.building.is_none() && self.rejected.is_some(),
        }
    }
}

/// What the runtime asks of the drawn world, and the answers in hand.
#[derive(Default)]
struct Asked {
    /// Picks not answered yet, published with every frame.
    picks: Vec<PickRequest>,
    /// Answered picks not yet taken, by id.
    answered: Vec<(u64, Option<PickHit>)>,
    next_pick: u64,
}

/// Job queued onto the shared [`Voxel world builder`] service.
struct SharedBuildJob {
    request: Request,
    reply: mpsc::Sender<Landed>,
}

/// Sender used by a [`TerrainWorld`] to schedule builds.
enum BuildTx {
    Dedicated(mpsc::Sender<Request>),
    Shared {
        tx: mpsc::Sender<SharedBuildJob>,
        reply: mpsc::Sender<Landed>,
    },
}

/// One shared background builder service shared by every voxel world in the process.
fn shared_builder() -> Option<mpsc::Sender<SharedBuildJob>> {
    static SHARED: OnceLock<Option<mpsc::Sender<SharedBuildJob>>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let (tx, inbox) = mpsc::channel::<SharedBuildJob>();
            let started = helio_tasks::spawn_service(
                helio_tasks::ServiceSpec::new("Voxel world builder", "voxel-world")
                    .owner("voxel")
                    .no_heartbeat(),
                move |ctx| {
                    while let Ok(job) = ctx.wait(|| inbox.recv()) {
                        ctx.set_phase("Building the world");
                        let built =
                            guarded(|| build(&job.request.target, job.request.base.as_deref()));
                        ctx.set_phase("Waiting for a request");
                        let _ = job.reply.send(Landed {
                            target: job.request.target,
                            built,
                        });
                    }
                },
            );
            if let Err(error) = started {
                tracing::error!("Voxel world builder not started: {error}");
                return None;
            }
            Some(tx)
        })
        .clone()
}

/// One terrain's world and the worker that builds it. Readers share it
/// through the terrain's [`VoxelTerrainRuntime`].
pub struct TerrainWorld {
    state: Mutex<State>,
    requests: BuildTx,
    results: Mutex<mpsc::Receiver<Landed>>,
    /// Brick queries over the world shown, made with the first world built.
    queries: OnceLock<Arc<WorldQueries>>,
    /// What the drawn world is asked, and its inbox.
    asked: Mutex<Asked>,
    answers: Arc<VolumeAnswers>,
    strokes: Mutex<crate::sculpt::Strokes>,
    /// What the edits of the worlds shown changed, in order, as each count
    /// ends.
    counts: Mutex<VecDeque<mpsc::Receiver<Vec<EditYield>>>>,
    /// How the ground is drawn (`crate::ground_look`), and whether some of
    /// it is still being worked out.
    look: Mutex<GroundLook>,
    look_settling: std::sync::atomic::AtomicBool,
    /// The world shown as solid ground for other plugins.
    solids: Arc<crate::solids::TerrainSolids>,
    /// The places somebody waits to go to.
    areas: crate::area_ready::Areas,
    /// What fell off it.
    fallen: Arc<crate::falling::Fallen>,
    /// [`crate::rule_graph::revision`] as of the world last asked for. A
    /// saved graph changes nothing in the scene, so this is how the host
    /// learns that the terrain needs a step.
    graphs: std::sync::atomic::AtomicU64,
    /// Brick walks wait for their bricks instead of answering later (tests).
    wait_for_bricks: std::sync::atomic::AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl TerrainWorld {
    fn new() -> Self {
        let (reply, results) = mpsc::channel();
        let requests = match shared_builder() {
            Some(tx) => BuildTx::Shared { tx, reply },
            None => {
                // Disconnected channel so `want` reports `BUILDER_STOPPED`.
                let (tx, _) = mpsc::channel();
                BuildTx::Dedicated(tx)
            }
        };
        Self::with_tx(requests, results)
    }

    /// A terrain's world whose builds `build` makes, on its own thread.
    #[cfg(test)]
    fn built_by(
        build: impl Fn(&WorldTarget, Option<&BuiltWorld>) -> Built + Send + 'static,
    ) -> Self {
        let (requests, inbox) = mpsc::channel::<Request>();
        let (outbox, results) = mpsc::channel();
        // Ends with the runtime (its sender dropped). A build has no bound
        // (a new recipe bakes its maps), so it names its phase instead of
        // beating.
        let started = helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new("Voxel world builder", "voxel-world")
                .owner("voxel")
                .no_heartbeat(),
            move |ctx| {
                while let Ok(request) = ctx.wait(|| inbox.recv()) {
                    ctx.set_phase("Building the world");
                    let built = guarded(|| build(&request.target, request.base.as_deref()));
                    ctx.set_phase("Waiting for a request");
                    let landed = Landed {
                        target: request.target,
                        built,
                    };
                    if outbox.send(landed).is_err() {
                        return;
                    }
                }
            },
        );
        // Without a thread the terrain has no world and says why (its
        // requests find the builder gone): the scene goes on.
        if let Err(error) = started {
            tracing::error!("Voxel world builder not started: {error}");
        }
        Self::over(requests, results)
    }

    /// A terrain's world over its builder's channels.
    #[cfg(test)]
    fn over(requests: mpsc::Sender<Request>, results: mpsc::Receiver<Landed>) -> Self {
        Self::with_tx(BuildTx::Dedicated(requests), results)
    }

    fn with_tx(requests: BuildTx, results: mpsc::Receiver<Landed>) -> Self {
        Self {
            state: Mutex::default(),
            requests,
            results: Mutex::new(results),
            queries: OnceLock::new(),
            asked: Mutex::default(),
            answers: Arc::default(),
            strokes: Mutex::default(),
            counts: Mutex::default(),
            look: Mutex::default(),
            look_settling: Default::default(),
            solids: Arc::default(),
            areas: Default::default(),
            fallen: Arc::default(),
            graphs: crate::rule_graph::revision().into(),
            wait_for_bricks: Default::default(),
        }
    }

    /// How the terrain's ground is drawn.
    pub fn look(&self) -> GroundLook {
        lock(&self.look).clone()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_look(&self, look: GroundLook) {
        *lock(&self.look) = look;
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_look_settling(&self, settling: bool) {
        self.look_settling
            .store(settling, std::sync::atomic::Ordering::Relaxed);
    }

    /// The terrain's sculpt strokes.
    pub(crate) fn strokes(&self) -> MutexGuard<'_, crate::sculpt::Strokes> {
        lock(&self.strokes)
    }

    /// Whether brick walks wait for their bricks ([`Self::set_wait_for_bricks`]).
    pub fn waits_for_bricks(&self) -> bool {
        self.wait_for_bricks
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Make brick walks (sculpt samples near the last stamp) wait for the
    /// bricks they cross instead of leaving the sample to the renderer's
    /// pick: for tests, which want an answer now.
    pub fn set_wait_for_bricks(&self, wait: bool) {
        self.wait_for_bricks
            .store(wait, std::sync::atomic::Ordering::Relaxed);
    }

    /// Ask the drawn world for the surface along a ray from a camera's eye
    /// (world frame): the renderer whose camera is at `origin` answers a
    /// frame or two later ([`Self::pick_answer`]).
    pub fn request_pick(&self, origin: DVec3, direction: DVec3) -> u64 {
        let mut asked = lock(&self.asked);
        asked.next_pick += 1;
        let id = asked.next_pick;
        asked.picks.push(PickRequest {
            id,
            origin,
            direction,
        });
        id
    }

    /// Pick `id`'s answer once it came (`Some(None)`: nothing drawn along
    /// the ray), taken.
    pub fn pick_answer(&self, id: u64) -> Option<Option<PickHit>> {
        self.take_answers();
        let mut asked = lock(&self.asked);
        let at = asked
            .answered
            .iter()
            .position(|(answered, _)| *answered == id)?;
        Some(asked.answered.swap_remove(at).1)
    }

    /// Stop asking pick `id` (no answer in time).
    pub fn forget_pick(&self, id: u64) {
        let mut asked = lock(&self.asked);
        asked.picks.retain(|p| p.id != id);
        asked.answered.retain(|(answered, _)| *answered != id);
    }

    /// Move the pass's answers into what is asked.
    fn take_answers(&self) {
        let answers = self.answers.take();
        if answers.is_empty() {
            return;
        }
        let mut asked = lock(&self.asked);
        for result in answers {
            if asked.picks.iter().any(|p| p.id == result.id) {
                asked.picks.retain(|p| p.id != result.id);
                asked.answered.push((result.id, result.hit));
            }
        }
    }

    /// What the drawn world is asked this frame, and where it answers (the
    /// voxel pass reads it with the frame payload and answers into it).
    pub fn volume_requests(&self) -> VolumeRequests {
        self.take_answers();
        let asked = lock(&self.asked);
        VolumeRequests {
            picks: asked.picks.clone(),
            answers: Some(self.answers.clone()),
        }
    }

    /// Whether the terrain's ground is still to be drawn for the first time:
    /// its first world is being built, or no renderer has ground of it yet.
    pub(crate) fn is_undrawn(&self) -> bool {
        !self.answers.is_drawn() && (self.world().is_some() || !self.has_failed())
    }

    /// The world shown: the last one built.
    pub fn world(&self) -> Option<Arc<Planet>> {
        lock(&self.state).shown.as_ref().map(|b| b.planet.clone())
    }

    /// The last world built, with what it was built for.
    pub fn shown(&self) -> Option<Arc<BuiltWorld>> {
        lock(&self.state).shown.clone()
    }

    /// Why the terrain's latest description has no world (the world shown
    /// is an older one, if any).
    pub fn error(&self) -> Option<String> {
        lock(&self.state)
            .rejected
            .as_ref()
            .map(|(_, error)| error.clone())
    }

    /// Whether the terrain's latest description has no world and none is
    /// expected ([`Self::error`] says why). A world whose edits' file is late is
    /// expected for [`LONGEST`](crate::area_ready::LONGEST), since the file may
    /// never come. It is still tried again after that.
    pub(crate) fn has_failed(&self) -> bool {
        lock(&self.state).has_failed()
    }

    /// Whether a world with other ground is to take the place of the one shown.
    /// Edits do not count: a place where somebody digs would never be ready.
    pub(crate) fn is_replacing(&self) -> bool {
        let state = lock(&self.state);
        state.other_ground && !state.has_failed()
    }

    /// Whether a world is being built.
    pub fn building(&self) -> bool {
        lock(&self.state).building.is_some()
    }

    /// Whether what the edits of a world shown changed is still counted.
    fn counting(&self) -> bool {
        !lock(&self.counts).is_empty()
    }

    /// Whether anything is still on its way: a world building, its edits
    /// counted, its ground's look worked out, sculpt samples or requests
    /// waiting on the renderer.
    pub fn settling(&self) -> bool {
        let asked = !lock(&self.asked).picks.is_empty()
            || self
                .look_settling
                .load(std::sync::atomic::Ordering::Relaxed);
        asked || self.building() || self.counting() || self.strokes().waiting()
    }

    /// Brick queries over the world shown (exact cells and ray walks near
    /// a focus, answered by worker threads); `None` before the first world.
    pub fn queries(&self) -> Option<&WorldQueries> {
        self.shared_queries().map(Arc::as_ref)
    }

    /// [`Self::queries`], for whoever keeps them.
    pub(crate) fn shared_queries(&self) -> Option<&Arc<WorldQueries>> {
        self.queries.get()
    }

    /// The world shown as solid ground ([`crate::solids`]).
    pub(crate) fn solids(&self) -> &Arc<crate::solids::TerrainSolids> {
        &self.solids
    }

    /// The places somebody waits to go to ([`crate::area_ready`]).
    pub(crate) fn areas(&self) -> &crate::area_ready::Areas {
        &self.areas
    }

    /// What fell off the terrain ([`crate::falling`]).
    pub fn fallen(&self) -> &Arc<crate::falling::Fallen> {
        &self.fallen
    }

    /// Ask for the world `target` describes, unless it is shown, being built
    /// (the next step asks again if it changed meanwhile) or failed.
    fn want(&self, target: WorldTarget) {
        let mut state = lock(&self.state);
        let shown = state.shown.as_ref();
        state.other_ground = shown.is_some_and(|b| b.target.source != target.source);
        if state.shown.as_ref().is_some_and(|b| b.target == target) {
            state.rejected = None;
            state.late_since = None;
            return;
        }
        if state.building.is_some()
            || state
                .rejected
                .as_ref()
                .is_some_and(|(t, _)| t.as_ref() == Some(&target))
        {
            return;
        }
        state.building = Some(target.clone());
        let base = state.shown.clone();
        let send_err = match &self.requests {
            BuildTx::Dedicated(tx) => tx.send(Request { target, base }).is_err(),
            BuildTx::Shared { tx, reply } => tx
                .send(SharedBuildJob {
                    request: Request { target, base },
                    reply: reply.clone(),
                })
                .is_err(),
        };
        if send_err {
            state.building = None;
            state.rejected = Some((None, BUILDER_STOPPED.into()));
        }
    }

    /// The terrain's description is invalid: the world shown stays.
    fn reject(&self, error: String) {
        let mut state = lock(&self.state);
        state.late_since = None;
        state.rejected = Some((None, error));
    }

    /// Take the builds that landed, and start counting what those of their new
    /// edits changed that `counted` says. Returns whether any landed.
    fn receive(&self, counted: Counted) -> bool {
        let (landed, stopped) = {
            let results = lock(&self.results);
            let mut landed = Vec::new();
            loop {
                match results.try_recv() {
                    Ok(result) => landed.push(result),
                    Err(mpsc::TryRecvError::Empty) => break (landed, false),
                    Err(mpsc::TryRecvError::Disconnected) => break (landed, true),
                }
            }
        };
        if landed.is_empty() && !stopped {
            return false;
        }
        let mut state = lock(&self.state);
        // A builder that ended with a build in hand never lands it: the
        // terrain says so and shows the world it has, not "building" for
        // good.
        if landed.is_empty() {
            if state.building.take().is_some() {
                state.late_since = None;
                state.rejected = Some((None, BUILDER_STOPPED.into()));
            }
            return false;
        }
        for result in landed {
            state.building = None;
            state.again = None;
            match result.built {
                Ok((world, applied)) => {
                    state.rejected = None;
                    state.late_since = None;
                    match self.queries.get() {
                        Some(queries) => queries.publish(world.planet.clone()),
                        None => {
                            let queries = WorldQueries::new(world.planet.clone(), query_threads());
                            let _ = self.queries.set(Arc::new(queries));
                        }
                    }
                    self.fallen.landed(&world, applied.as_ref());
                    if let Some(applied) = applied {
                        self.count(applied, |key| match counted {
                            Counted::None => false,
                            Counted::Own => world.target.edits.is_own(key),
                            Counted::All => true,
                        });
                    }
                    state.shown = Some(Arc::new(world));
                }
                Err(failed) => {
                    state.again = failed.again.then(|| Instant::now() + AGAIN);
                    let since = state.late_since;
                    state.late_since = failed.again.then(|| since.unwrap_or_else(Instant::now));
                    state.rejected = Some((Some(result.target), failed.reason));
                }
            }
        }
        true
    }

    /// Whether the target that failed is due to be asked for again (it may be
    /// from here on).
    fn again(&self) -> bool {
        let mut state = lock(&self.state);
        let due = state.again.is_some_and(|at| at <= Instant::now());
        if due {
            state.again = None;
            state.rejected = None;
        }
        due
    }

    /// Count what those of the new edits change that `counts` says, each where
    /// it is among the others, off this thread and the builder's: a world is
    /// shown, and the next one built, without waiting for it.
    fn count(&self, applied: Applied, counts: impl Fn(EditKey) -> bool) {
        let Applied { base, edits } = applied;
        let counts = |edit: &AppliedEdit| edit.new && counts(edit.key);
        let Some(last) = edits.iter().rposition(counts) else {
            return;
        };
        let edits: Vec<(Brush, bool)> = edits[..=last]
            .iter()
            .map(|edit| (edit.brush, counts(edit)))
            .collect();
        let (reply, counted) = mpsc::channel();
        lock(&self.counts).push_back(counted);
        let job = helio_tasks::JobSpec::new("Voxel edits counted").owner("voxel");
        helio_tasks::submit(job, move |_| {
            let mut planet = (*base).clone();
            // The build applied these: they apply.
            let mut yields = Vec::new();
            for run in edits.chunk_by(|(_, a), (_, b)| a == b) {
                let brushes = run.iter().map(|(brush, _)| *brush);
                if run[0].1 {
                    let counted = brushes.map_while(|brush| planet.apply_counted(brush).ok());
                    yields.extend(counted.map(|(_, counted)| counted));
                } else if planet.apply_all(&brushes.collect::<Vec<_>>()).is_err() {
                    break;
                }
            }
            let _ = reply.send(yields);
        });
    }

    /// What edits changed, in order, as far as it is counted.
    fn counted(&self) -> Vec<EditYield> {
        let mut counts = lock(&self.counts);
        let mut yields = Vec::new();
        while let Some(next) = counts.front() {
            match next.try_recv() {
                Ok(counted) => yields.extend(counted),
                Err(mpsc::TryRecvError::Empty) => break,
                // Its job died: reported by its host.
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
            counts.pop_front();
        }
        yields
    }
}

/// Why a terrain whose builder is gone has no world for what it describes.
const BUILDER_STOPPED: &str = "the voxel world builder stopped";

/// `build`'s result, or the panic it ended in as the reason the world was
/// not built: the terrain's builder goes on to its next request, and the
/// terrain reports the failure like any world that does not build (the
/// world shown stays). Nothing a build left half done is read again: it
/// works on its own copy of the world, and the caches copies share hold
/// whole entries only.
fn guarded<T>(build: impl FnOnce() -> Result<T, Failed>) -> Result<T, Failed> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)).unwrap_or_else(|panic| {
        let reason = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".into());
        tracing::error!("Voxel world builder panicked: {reason}");
        Err(format!("the voxel world could not be built: {reason}").into())
    })
}

/// As many edits are undone whatever it costs.
const UNDO_ANYWAY: usize = 64;
/// Undoing an edit takes as long as building with so many (measured: 3.8 ms
/// and 0.1 ms).
const UNDO_COST: usize = 32;

/// The world `target` describes: `base` as it was where the edits of the two
/// part, with the target's applied from there, or one built anew.
fn build(target: &WorldTarget, base: Option<&BuiltWorld>) -> Built {
    let started = Instant::now();
    let mut target = target.clone();
    if !base.is_some_and(|base| target.edits.read_from(&base.target.edits)) {
        crate::edit_files::read(&mut target.edits).map_err(|reason| Failed {
            reason,
            again: true,
        })?;
    }
    let edits = &target.edits;
    let names = edits.block_names();
    let blocks = Blocks::new(&target.shapes, names.iter().map(|(_, name)| *name));
    let shared = base
        .filter(|base| base.target.source == target.source)
        .and_then(|base| {
            let alike = edits.common(&base.target.edits)?;
            // From the first edit whose blocks have another number now, all are
            // made again.
            let is_other =
                |(_, name): &&(EditKey, u32)| blocks.number(*name) != base.blocks.number(*name);
            let other = names.iter().find(is_other);
            let other = other.and_then(|(key, _)| edits.find(*key));
            Some((base, other.map_or(alike, |other| alike.min(other))))
        });
    let brush = |edit: &VoxelBrushEdit| block_brush(&blocks, edit);
    let (mut planet, how, applied) = match shared {
        Some((base, alike)) => {
            let undone = base.target.edits.len() - alike;
            let cheap = undone <= UNDO_ANYWAY || undone.saturating_mul(UNDO_COST) <= edits.len();
            let (mut planet, how) = if cheap && undone <= base.planet.edits().undoable() {
                let mut planet = (*base.planet).clone();
                for _ in 0..undone {
                    planet.undo().ok_or_else(|| {
                        "the voxel world's latest edits could not be undone".to_owned()
                    })?;
                }
                (planet, "changed")
            } else {
                let mut planet = Planet::new(target.source.grown())?;
                let before: Vec<Brush> = edits.iter_from(0).take(alike).map(brush).collect();
                planet.apply_all(&before)?;
                (planet, "rebuilt")
            };
            // Edits that others' came before are new only once.
            let applied = |n: usize| {
                let (key, edit) = (edits.key(n)?, edits.get(n)?);
                Some(AppliedEdit {
                    key,
                    brush: brush(edit),
                    new: !base.target.edits.has(key, edit),
                })
            };
            let applied: Vec<_> = (alike..edits.len()).filter_map(applied).collect();
            let from = Arc::new(planet.clone());
            let brushes: Vec<Brush> = applied.iter().map(|edit| edit.brush).collect();
            planet.apply_all(&brushes)?;
            let applied = (!applied.is_empty()).then_some(Applied {
                base: from,
                edits: applied,
            });
            (planet, how, applied)
        }
        None => (
            journal_planet(target.source.grown(), edits, &blocks)?,
            "rebuilt",
            None,
        ),
    };
    planet.set_shapes(block_shapes(blocks.entries()));
    planet.set_dunes_moved(target.dunes_moved);
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    if ms >= 20.0 {
        tracing::warn!("VOXEL_WORLD {how} in {ms:.1} ms ({} edits)", edits.len());
    }
    Ok((
        BuiltWorld {
            target,
            blocks: Arc::new(blocks),
            planet: Arc::new(planet),
        },
        applied,
    ))
}

/// A terrain instance's world and its builder: a component SceneDB keeps on
/// the terrain's entity while the terrain is enabled. Never saved; a copy
/// of the scene (play in editor) builds its own.
pub struct VoxelTerrainRuntime(Arc<TerrainWorld>);

impl VoxelTerrainRuntime {
    /// The runtime of terrain instance `entity`, once the scene has stepped
    /// with it.
    pub fn of(world: &World, entity: Entity) -> Option<Arc<TerrainWorld>> {
        world
            .get::<VoxelTerrainRuntime>(entity)
            .map(|runtime| runtime.0.clone())
    }
}

/// `metres` in whole cells of `cell` metres: a world that shows no less is
/// not built again for less.
fn whole_cells(metres: f64, cell: f64) -> f64 {
    let whole = (metres / cell).floor() * cell;
    if whole.is_finite() { whole } else { 0.0 }
}

/// The world a terrain instance describes, or why it has none.
pub fn entity_target(
    world: &World,
    entity: Entity,
    component: &VoxelTerrainComponent,
) -> Result<WorldTarget, String> {
    let source = entity_source(world, entity, component)?;
    // Of the edits, those on its grid (the scene step puts the terrain's
    // journal on it: `sync::sync_edit_journals`).
    let mut edits = component.edits.clone();
    edits.on_grid(grid_fingerprint(&source.recipe.grid()?));
    Ok(WorldTarget {
        shapes: Listed::new(&component.materials, &component.block_shapes),
        dunes_moved: whole_cells(component.dunes_moved, source.recipe.voxel_size_m),
        edits,
        source,
    })
}

/// Queue the block events of edits shown in `entity`'s world.
fn queue_events(world: &mut World, entity: Entity, yields: Vec<EditYield>) {
    let mut broken = Vec::new();
    let mut placed = Vec::new();
    let mut changed = Vec::new();
    for counted in yields {
        for c in counted.changes {
            let block = |material: u32| BlockData {
                x: c.centre.x,
                y: c.centre.y,
                z: c.centre.z,
                material,
                count: c.count,
            };
            if c.before != material::AIR {
                broken.push(block(c.before));
            }
            if c.after != material::AIR {
                placed.push(block(c.after));
            }
            if c.before != material::AIR && c.after != material::AIR {
                changed.push(BlockMaterialChange {
                    x: c.centre.x,
                    y: c.centre.y,
                    z: c.centre.z,
                    previous_material: c.before,
                    material: c.after,
                    count: c.count,
                });
            }
        }
    }
    if broken.is_empty() && placed.is_empty() && changed.is_empty() {
        return;
    }
    let Some(mut component) = world.get_mut::<VoxelTerrainComponent>(entity) else {
        return;
    };
    fn keep<T>(pending: &mut Vec<T>, new: Vec<T>) {
        pending.extend(new);
        let excess = pending.len().saturating_sub(MAX_PENDING_EVENTS);
        pending.drain(..excess);
    }
    keep(&mut component.pending_block_broken, broken);
    keep(&mut component.pending_block_placed, placed);
    keep(&mut component.pending_block_material_changed, changed);
}

/// How a terrain's ground is drawn.
#[derive(Clone, Default)]
pub struct GroundLook {
    /// None: the terrain generator's own look.
    pub appearance: Option<Arc<TerrainAppearance>>,
    pub textures: Arc<[MaterialTextures]>,
}

/// Every terrain's runtime.
pub(crate) fn runtimes(world: &World) -> Vec<(Entity, Arc<TerrainWorld>)> {
    world
        .query::<&VoxelTerrainRuntime>()
        .map(|(entity, runtime)| (entity, runtime.0.clone()))
        .collect()
}

/// The scene subsystem that steps every voxel terrain's runtime
/// ([`Self::step`]); hosts install it into each scene they step
/// (`pulsar_world_registry::install_scene_subsystems`).
#[derive(Default)]
pub struct VoxelWorlds {
    sync: Option<VoxelWorldSync>,
    stamps: Option<StampSync>,
    #[cfg(feature = "gpu")]
    looks: GroundLooks,
    /// The scene revision the terrains were last read at.
    revision: Option<u64>,
    /// And the rule graphs' ([`crate::rule_graph::revision`]).
    graphs: u64,
}

impl VoxelWorlds {
    pub const NAME: &'static str = "pulsar.voxel.worlds";

    /// Keep journals and skies with their terrains, take the worlds that
    /// landed, queue the block events of the edits counted since, and ask
    /// each terrain's runtime for the world it now describes. Cheap on a
    /// frame where neither the scene nor a build changed. Returns whether a
    /// world is still being built or its edits counted.
    pub fn step(&mut self, world: &mut World) -> bool {
        self.sync
            .get_or_insert_with(|| VoxelWorldSync::new(world))
            .poll(world);
        self.stamps
            .get_or_insert_with(|| StampSync::new(world))
            .poll(world);
        let runtimes = runtimes(world);
        let shared_out = pulsar_class::replication::is_shared_out(world);
        let mut landed = false;
        for (entity, runtime) in &runtimes {
            let terrain = world.get::<VoxelTerrainComponent>(*entity);
            let counted = match terrain.is_some_and(|terrain| terrain.block_events) {
                false => Counted::None,
                // Else every server would do what the game does for a block.
                true if shared_out => Counted::Own,
                true => Counted::All,
            };
            landed |= runtime.receive(counted) | runtime.again();
            runtime.fallen.receive();
            queue_events(world, *entity, runtime.counted());
        }
        landed |= crate::asteroids::field::receive(world);
        #[cfg(feature = "gpu")]
        {
            landed |= self.looks.receive();
        }
        let graphs = crate::rule_graph::revision();
        if landed || self.revision != Some(world.revision()) || self.graphs != graphs {
            self.graphs = graphs;
            self.want(world);
            crate::asteroids::field::want(world);
            #[cfg(feature = "gpu")]
            self.looks.step(world);
            self.revision = Some(world.revision());
        }
        // Sculpt samples whose picks came back stamp, in order.
        for (entity, runtime) in &runtimes {
            if runtime.strokes().due() {
                crate::sculpt::resolve_strokes(world, *entity, runtime);
            }
        }
        world
            .query::<&VoxelTerrainRuntime>()
            .any(|(_, runtime)| runtime.0.building() || runtime.0.counting())
            || crate::asteroids::field::settling(world)
    }

    /// Give every enabled terrain a runtime and ask it for its world; drop
    /// the runtimes of terrains that are gone or disabled.
    fn want(&self, world: &mut World) {
        let terrains: Vec<(Entity, Result<WorldTarget, String>)> = world
            .query::<&VoxelTerrainComponent>()
            .filter(|(entity, c)| {
                c.enabled
                    && is_generated(c)
                    && pulsar_scene_model::attachments::is_enabled(world, *entity)
            })
            .map(|(entity, c)| (entity, entity_target(world, entity, c)))
            .collect();
        let orphans: Vec<Entity> = world
            .query::<&VoxelTerrainRuntime>()
            .map(|(entity, _)| entity)
            .filter(|entity| !terrains.iter().any(|(terrain, _)| terrain == entity))
            .collect();
        for entity in orphans {
            world.remove::<VoxelTerrainRuntime>(entity);
        }
        for (entity, target) in terrains {
            let runtime = match VoxelTerrainRuntime::of(world, entity) {
                Some(runtime) => runtime,
                None => {
                    let runtime = Arc::new(TerrainWorld::new());
                    world.insert(entity, VoxelTerrainRuntime(runtime.clone()));
                    runtime
                }
            };
            runtime
                .graphs
                .store(self.graphs, std::sync::atomic::Ordering::Release);
            match target {
                Ok(target) => runtime.want(target),
                Err(error) => runtime.reject(error),
            }
            // Without a place, the object is on its way out.
            if let (Some(terrain), Ok((at, _))) = (
                world.get::<VoxelTerrainComponent>(entity),
                crate::world::owner_transform(world, entity),
            ) {
                let object = pulsar_scene_model::attachments::owner_of(world, entity);
                let at = pulsar_solids::Placement {
                    position: at.position,
                    rotation: at.rotation,
                };
                let shown = runtime.shown();
                runtime
                    .fallen
                    .follow(terrain, object.unwrap_or(entity), at, shown);
            }
        }
    }
}

impl pulsar_scenedb::Subsystem for VoxelWorlds {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_a(&mut self, world: &mut World, _witness: &pulsar_scenedb::phase::SimulateA) {
        self.step(world);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// The scene's voxel worlds as the voxel pass draws them
/// ([`helio_pass_voxel_planet::engine::VOXEL_FRAME`]): every enabled, shown terrain with a built world,
/// its look and its requests, and the direction towards the scene's sun.
/// `None` when it has none.
fn publish_frame(world: &World, problems: &mut Vec<String>) -> Option<Arc<PlanetFrame>> {
    let mut volumes = Vec::new();
    for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
        if !terrain.enabled || !pulsar_scene_model::attachments::is_enabled(world, entity) {
            continue;
        }
        let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
        if !is_shown(world, owner) {
            continue;
        }
        let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
            continue;
        };
        if let Some(error) = runtime.error() {
            problems.push(format!("voxel terrain {}: {error}", entity.bits()));
        }
        let transform = match crate::world::terrain_transform(world, entity) {
            Ok(transform) => transform,
            Err(error) => {
                if runtime.error().is_none() {
                    problems.push(format!("voxel terrain {}: {error}", entity.bits()));
                }
                continue;
            }
        };
        let Some(built) = runtime.shown() else {
            continue;
        };
        let GroundLook {
            appearance,
            textures,
        } = runtime.look();
        volumes.push(VolumeFrame {
            volume: VoxelVolume::new(entity.bits(), built.planet.clone(), transform)
                .in_space(pulsar_scene_model::frames::space_of(world, owner)),
            appearance,
            textures,
            requests: runtime.volume_requests(),
        });
    }
    if volumes.is_empty() {
        return None;
    }
    Some(Arc::new(PlanetFrame {
        volumes,
        sun: scene_sun(world).unwrap_or(Vec3::new(0.35, 0.75, 0.45).normalize()),
    }))
}

/// Direction towards the scene's directional light, which the deferred
/// lighting multiplies by the terrain's traced visibility: the opposite of
/// the direction it travels, its owner's rotation of -Y. The light must be
/// lit the way the scene join lights it: enabled, and its owner shown.
pub fn scene_sun(world: &World) -> Option<Vec3> {
    let owner = scene_sun_owner(world)?;
    let transform = pulsar_scene_model::hierarchy_transform::world_transform_of(world, owner)?;
    let rotation = glam::Quat::from_euler(
        glam::EulerRot::YXZ,
        transform.rotation[1].to_radians(),
        transform.rotation[0].to_radians(),
        transform.rotation[2].to_radians(),
    );
    (rotation * Vec3::Y).try_normalize()
}

/// The object whose light is the scene's sun ([`scene_sun`]).
pub fn scene_sun_owner(world: &World) -> Option<Entity> {
    // The level's suns by name (`crate::others`): voxel links no light type.
    crate::others::suns(world).into_iter().find_map(|sun| {
        let owner = pulsar_scene_model::attachments::owner_of(world, sun)?;
        is_shown(world, owner).then_some(owner)
    })
}

/// The scene's voxel worlds as the frame payload under
/// [`helio_pass_voxel_planet::engine::VOXEL_FRAME`]
/// (`publish_frame`, type-erased for the scene's payload publishers).
pub fn publish_payload(
    world: &World,
    problems: &mut Vec<String>,
) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
    publish_frame(world, problems).map(|frame| frame as Arc<dyn std::any::Any + Send + Sync>)
}

/// Whether any terrain is still settling: a world building, sculpt samples
/// and requests waiting on the renderer ([`TerrainWorld::settling`]), or a
/// rule graph saved since the terrain's world was asked for. A host that
/// idles (the editor's viewport) steps the scene again while this is true.
pub fn settling(world: &World) -> bool {
    let graphs = crate::rule_graph::revision();
    world.query::<&VoxelTerrainRuntime>().any(|(_, runtime)| {
        runtime.0.settling()
            || runtime.0.graphs.load(std::sync::atomic::Ordering::Acquire) != graphs
    })
}

/// Step `world`'s voxel terrains until every world they describe is built
/// (or failed), or `timeout` passes: for tools and tests that read a world
/// right after describing it. Returns whether they all landed.
pub fn wait_for_voxel_worlds(world: &mut World, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let mut worlds = VoxelWorlds::default();
    loop {
        if !worlds.step(world) {
            // One more step: a landed world may have queued events that
            // changed the scene, and so its target.
            if !worlds.step(world) {
                return true;
            }
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::VoxelBlockForm;
    use helio_voxel_data::{VoxelBrushOp, VoxelBrushShape};
    use helio_voxel_world::layers::TerrainLayers;
    use helio_voxel_world::{PlanetRecipe, TerrainSource};

    fn target(seed: u64) -> WorldTarget {
        WorldTarget {
            source: WorldSource {
                recipe: PlanetRecipe {
                    terrain: TerrainSource {
                        seed,
                        ..TerrainSource::default()
                    },
                    ..PlanetRecipe::default()
                },
                features: Default::default(),
            },
            shapes: Listed::default(),
            dunes_moved: 0.0,
            edits: VoxelEditJournal::default(),
        }
    }

    /// Take what lands until nothing is building ([`TerrainWorld::receive`]).
    fn land(world: &TerrainWorld, counted: Counted) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while world.building() {
            world.receive(counted);
            assert!(Instant::now() < deadline, "the build never landed");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Dunes that moved are the same world, changed; less than a cell is no
    /// change.
    #[test]
    fn moved_dunes_change_the_world_and_keep_its_edits() {
        let mut target = target(3);
        target.source.recipe.terrain = TerrainLayers::desert().source(3);
        target.edits.extend(
            1,
            vec![VoxelBrushEdit {
                center: [0.0, 6_371_000.0, 0.0],
                radius: 1.0,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: 0.0,
            }],
        );
        let (still, _) = build(&target, None).unwrap();
        target.dunes_moved = whole_cells(12.34, 0.1);
        assert_eq!(target.dunes_moved, whole_cells(12.31, 0.1));
        let started = Instant::now();
        let (moved, counted) = build(&target, Some(&still)).unwrap();
        eprintln!("moved in {:?}", started.elapsed());
        assert!(counted.is_none(), "no edit is counted again");
        assert!(moved.planet.drift() > 0 && still.planet.drift() == 0);
        assert_eq!(moved.planet.edits().len(), 1);
        assert_eq!(
            moved.planet.recipe_fingerprint(),
            still.planet.recipe_fingerprint()
        );
    }

    /// A build that panics is a world that did not build: the terrain says
    /// why and stops waiting, the target is not built again, and the
    /// builder takes the next one.
    #[test]
    fn a_build_that_panics_is_reported_and_the_builder_goes_on() {
        let builds = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = builds.clone();
        let world = TerrainWorld::built_by(move |target, _| {
            counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match target.source.recipe.terrain.seed {
                1 => panic!("the ground gave way"),
                seed => Err(format!("seed {seed} refused").into()),
            }
        });
        world.want(target(1));
        assert!(world.building());
        land(&world, Counted::All);
        let error = world.error().expect("the panic is the terrain's error");
        assert!(error.contains("the ground gave way"), "{error}");
        assert!(!world.settling() && world.world().is_none());
        // The same description is not built again.
        world.want(target(1));
        assert!(!world.building());
        // Another is, by the same builder.
        world.want(target(2));
        land(&world, Counted::All);
        assert_eq!(world.error().as_deref(), Some("seed 2 refused"));
        assert_eq!(builds.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// Edits whose file is late are waited for, also between two tries, but not
    /// for ever.
    #[test]
    fn a_world_whose_edits_are_late_has_not_failed_yet() {
        let world = TerrainWorld::built_by(|_, _| {
            Err(Failed {
                reason: "no file".into(),
                again: true,
            })
        });
        world.want(target(1));
        land(&world, Counted::All);
        let first = lock(&world.state).late_since;
        assert!(first.is_some() && world.error().is_some() && !world.has_failed());
        // The next try fails too: it is as late as before.
        lock(&world.state).rejected = None;
        world.want(target(1));
        assert!(world.building() && !world.has_failed());
        land(&world, Counted::All);
        assert_eq!(lock(&world.state).late_since, first);
        let long_ago = Instant::now().checked_sub(crate::area_ready::LONGEST);
        lock(&world.state).late_since = Some(long_ago.expect("the clock runs for longer"));
        assert!(world.has_failed());
    }

    /// Other ground on its way is told apart from edits, and ends when it does
    /// not build.
    #[test]
    fn other_ground_is_on_its_way_until_it_is_there_or_fails() {
        let world =
            TerrainWorld::built_by(|target, base| match target.source.recipe.terrain.seed {
                3 => Err("refused".to_owned().into()),
                _ => build(target, base),
            });
        world.want(target(1));
        assert!(!world.is_replacing(), "there is no ground to replace");
        land(&world, Counted::All);
        world.want(target(1));
        assert!(!world.is_replacing());
        world.want(target(2));
        assert!(world.is_replacing());
        land(&world, Counted::All);
        world.want(target(2));
        assert!(!world.is_replacing(), "it is there");
        world.want(target(3));
        assert!(world.is_replacing());
        land(&world, Counted::All);
        assert!(!world.is_replacing(), "it does not come");
        world.want(target(4));
        assert!(world.is_replacing(), "the next one may");
    }

    /// A builder that is gone with a build in hand is reported: the terrain
    /// does not stay "building" for good.
    #[test]
    fn a_builder_that_is_gone_is_reported() {
        let (requests, inbox) = mpsc::channel();
        let (outbox, results) = mpsc::channel::<Landed>();
        let world = TerrainWorld::over(requests, results);
        world.want(target(1));
        assert!(world.building() && !world.receive(Counted::All));
        assert!(world.building(), "nothing landed yet, the builder lives");
        // The builder ends without landing the build.
        drop(outbox);
        assert!(!world.receive(Counted::All));
        assert!(!world.building() && !world.settling());
        assert_eq!(world.error().as_deref(), Some(BUILDER_STOPPED));
        // Asked again with the builder's inbox gone too: the same answer.
        drop(inbox);
        world.want(target(2));
        assert!(!world.building());
        assert_eq!(world.error().as_deref(), Some(BUILDER_STOPPED));
    }

    /// A world is shown before what its edits changed is counted, and the
    /// counts come after it, in order: a drag's next world does not wait
    /// for the blocks of the last.
    #[test]
    fn a_world_shows_before_its_edits_are_counted() {
        let world = TerrainWorld::built_by(build);
        world.want(target(1));
        land(&world, Counted::All);
        let first = world.world().expect("built");
        let ground = first.surface_point(DVec3::Y, 0.0);
        let mut dug = target(1);
        // Big enough that counting them takes a while.
        let radii: Vec<f64> = (0..200).map(|n| 1.6 + f64::from(n % 5) * 0.1).collect();
        dug.edits.extend(
            0,
            radii.iter().enumerate().map(|(n, &radius)| VoxelBrushEdit {
                center: (ground + DVec3::X * n as f64 * 4.0).to_array(),
                radius,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: 0.0,
            }),
        );
        world.want(dug.clone());
        land(&world, Counted::All);
        assert!(world.shown().is_some_and(|shown| shown.target == dug));
        let mut counted = world.counted();
        assert!(counted.is_empty() && world.settling(), "still counted");
        let deadline = Instant::now() + Duration::from_secs(60);
        while world.settling() {
            assert!(Instant::now() < deadline, "never counted");
            std::thread::sleep(Duration::from_millis(1));
            counted.extend(world.counted());
        }
        let mut replay = (*first).clone();
        let expected: Vec<EditYield> = dug
            .edits
            .iter_from(0)
            .map(|edit| {
                replay
                    .apply_counted(crate::world::planet_brush(edit))
                    .unwrap()
                    .1
            })
            .collect();
        assert_eq!(counted, expected);

        // Nobody is told of these: they are not counted.
        dug.edits.extend(
            0,
            [VoxelBrushEdit {
                center: (ground - DVec3::X * 4.0).to_array(),
                radius: 1.6,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: 0.0,
            }],
        );
        world.want(dug.clone());
        land(&world, Counted::None);
        assert!(world.shown().is_some_and(|shown| shown.target == dug));
        assert!(!world.settling());
    }

    /// A shape that comes in before others takes its number, and theirs change:
    /// the world made on from the one before is the one made of all edits.
    /// Undone, they have their old numbers again.
    #[test]
    fn a_shape_that_comes_before_others_changes_their_numbers() {
        let world = TerrainWorld::built_by(build);
        let mut ours = target(1);
        ours.edits.on_grid(7);
        world.want(ours.clone());
        land(&world, Counted::None);
        let ground = world.world().expect("built").surface_point(DVec3::Y, 0.0);
        let none = Blocks::default();
        let block = |x: f64, form| VoxelBrushEdit {
            center: (ground + DVec3::X * x + DVec3::Y * 3.0).to_array(),
            radius: 1.0,
            shape: VoxelBrushShape::Cube,
            op: VoxelBrushOp::Add,
            material: none.shaped(&[], material::STONE, form, 0, false).unwrap(),
            height: 0.0,
        };
        let (post, slab, stairs) = (
            block(0.0, VoxelBlockForm::Post),
            block(8.0, VoxelBlockForm::Slab),
            block(16.0, VoxelBlockForm::Stairs),
        );
        ours.edits.write([slab, stairs], || 9);
        world.want(ours.clone());
        land(&world, Counted::None);
        let before = world.shown().unwrap();
        let number = |world: &BuiltWorld, edit: &VoxelBrushEdit| {
            let (cell, _) = world.planet.grid().locate(DVec3::from(edit.center));
            let number = world.planet.material(cell);
            assert_eq!(number, world.blocks.number(edit.material));
            number
        };
        let last = number(&before, &slab);
        assert_eq!(number(&before, &stairs), last - 1);

        let mut theirs = target(1);
        theirs.edits.on_grid(7);
        theirs.edits.write([post], || 5);
        let mut pieces = Vec::new();
        theirs
            .edits
            .entries_since(|_| 0, |piece| pieces.push(piece));
        let pieces = pieces.iter().map(|piece| helio_voxel_data::Entries {
            author: piece.author,
            first: piece.first,
            count: piece.count,
            bytes: &piece.bytes[..],
        });
        assert_eq!(ours.edits.merge(pieces).unwrap(), 0);
        let post_key = ours.edits.key(0).unwrap();
        let of = |form: VoxelBlockForm| form.placed(0, false);
        let check = |target: &WorldTarget, all: &[(VoxelBrushEdit, VoxelBlockForm)]| {
            world.want(target.clone());
            land(&world, Counted::None);
            let shown = world.shown().unwrap();
            assert!(shown.target == *target);
            for (n, (edit, form)) in all.iter().enumerate() {
                let number = number(&shown, edit);
                assert_eq!(number, last - n as u32);
                assert_eq!(shown.planet.shapes().of(number), of(*form));
            }
            let recipe = target.source.grown();
            let anew = journal_planet(recipe, &target.edits, &shown.blocks).unwrap();
            assert_eq!(shown.planet.edits().hash(), anew.edits().hash());
        };
        let slab = (slab, VoxelBlockForm::Slab);
        let stairs = (stairs, VoxelBlockForm::Stairs);
        check(&ours, &[(post, VoxelBlockForm::Post), slab, stairs]);
        assert!(ours.edits.remove(&[post_key]));
        check(&ours, &[slab, stairs]);
        // The list of the level changes: its shape has the number it says.
        ours.shapes.shapes = world.shown().unwrap().blocks.entries()[1..].to_vec();
        ours.shapes.shapes[0].block.0 = last;
        check(&ours, &[stairs, slab]);
    }

    /// Edits that others' come before are counted once, where they are; those
    /// of others only where that is asked. Undoing is not how a long way back
    /// is gone.
    #[test]
    fn own_edits_are_counted_wherever_others_come_between() {
        let world = TerrainWorld::built_by(build);
        let mut ours = target(1);
        ours.edits.on_grid(7);
        world.want(ours.clone());
        land(&world, Counted::Own);
        let ground = world.world().expect("built").surface_point(DVec3::Y, 0.0);
        let dig = |x: f64| VoxelBrushEdit {
            center: (ground + DVec3::X * x).to_array(),
            radius: 1.6,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        let count = |target: &WorldTarget| {
            world.want(target.clone());
            land(&world, Counted::Own);
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut counted = world.counted();
            while world.settling() {
                assert!(Instant::now() < deadline, "never counted");
                std::thread::sleep(Duration::from_millis(1));
                counted.extend(world.counted());
            }
            counted.len()
        };
        let mut theirs = ours.clone();
        // Of two edits made at once, the one with the lower name comes first.
        theirs.edits.write([dig(0.0), dig(4.0)], || 5);
        ours.edits
            .write((0..100).map(|n| dig(f64::from(n) * 4.0 + 8.0)), || 9);
        assert_eq!(count(&ours), 100);
        let mut pieces = Vec::new();
        theirs
            .edits
            .entries_since(|_| 0, |piece| pieces.push(piece));
        let pieces = pieces.iter().map(|piece| helio_voxel_data::Entries {
            author: piece.author,
            first: piece.first,
            count: piece.count,
            bytes: &piece.bytes[..],
        });
        // One of ours is new with them, and their first comes before all.
        ours.edits.write([dig(-4.0)], || unreachable!());
        assert_eq!(ours.edits.merge(pieces).unwrap(), 0);
        assert_eq!(count(&ours), 1, "the one that was not counted yet");
        let shown = world.shown().unwrap();
        assert!(shown.target == ours);
        let anew = journal_planet(ours.source.grown(), &ours.edits, &Blocks::default()).unwrap();
        assert_eq!(shown.planet.edits().hash(), anew.edits().hash());
        for n in -1..102 {
            let at = ground + DVec3::X * f64::from(n) * 4.0 - DVec3::Y;
            let solid = |planet: &Planet| planet.solid_point(at, helio_voxel_world::Matter::All);
            assert_eq!(solid(&shown.planet), solid(&anew), "{n}");
        }
    }
}
