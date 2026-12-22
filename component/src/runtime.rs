//! The world of each voxel terrain, owned by its runtime.
//!
//! Every enabled terrain instance has a [`VoxelTerrainRuntime`], a
//! component SceneDB keeps beside the terrain (never saved): one world per
//! terrain, which every reader shares (block methods, the camera's ground,
//! the renderer). The world is built on the runtime's own worker thread,
//! never on the game or render thread: a journal that only grew extends a
//! copy of the world shown (its new edits counted for block events), one
//! whose latest edits were undone undoes them in a copy, anything else (a
//! new recipe, a loaded level) rebuilds it, restoring the chunks a save kept
//! of its edits. Until a build lands, readers see the last world built; a
//! source that does not build keeps it, and says why.
//!
//! [`VoxelWorlds`] is the scene subsystem that drives them: it keeps
//! journals on their ground and skies on their terrain
//! ([`crate::sync`]), asks each terrain's runtime for the world the
//! terrain describes, turns the edits a build applied into the terrain's
//! block events, and stamps sculpt samples whose picks were answered
//! ([`crate::sculpt`]).
//!
//! What the renderer draws is what the runtimes publish: every frame the
//! scene's voxel worlds go to the voxel pass as a payload
//! ([`helio_pass_voxel_planet::engine::VOXEL_FRAME`], [`publish_payload`],
//! which the plugin's root crate registers),
//! each with its look and what its runtime asks of the drawn world (picks
//! along rays, a save's kept chunks). The pass answers into the runtime's
//! inbox.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use glam::{DVec3, Vec3};
use helio_pass_voxel_planet::chunks::KeptChunks;
use helio_pass_voxel_planet::edit_yield::EditYield;
use helio_pass_voxel_planet::engine::{
    PickHit, PickRequest, PlanetFrame, VolumeAnswer, VolumeAnswers, VolumeFrame, VolumeRequests,
};
use helio_pass_voxel_planet::queries::WorldQueries;
use helio_pass_voxel_planet::snapshot::grid_fingerprint;
use helio_pass_voxel_planet::terrain::{TerrainAppearance, material};
use helio_pass_voxel_planet::{Brush, Planet, VoxelVolume};
use helio_voxel_data::VoxelEditJournal;
use pulsar_scenedb::{Entity, World};

use crate::sync::VoxelWorldSync;
use crate::world::{WorldSource, entity_source, is_generated, journal_planet, planet_brush};
use crate::{BlockData, BlockMaterialChange, VoxelTerrainComponent};

/// Worker threads answering a world's brick queries.
const QUERY_THREADS: usize = 2;
/// Block events a terrain keeps for listeners that have not run yet (an
/// editor scene never ticks its components): past it the oldest go.
const MAX_PENDING_EVENTS: usize = 10_000;

/// The world a terrain describes: what it is made from and its journal.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldTarget {
    pub source: WorldSource,
    pub edits: VoxelEditJournal,
}

/// A built world: the target it was built for, the world, and the chunks a
/// save kept of its edits (restored by copy when it is drawn).
#[derive(Clone)]
pub struct BuiltWorld {
    pub target: WorldTarget,
    pub planet: Arc<Planet>,
    pub kept: Option<Arc<KeptChunks>>,
}

struct Request {
    target: WorldTarget,
    base: Option<Arc<BuiltWorld>>,
}

/// A build's outcome: the world and the edits it applied to its base, or
/// why it has none.
type Built = Result<(BuiltWorld, Applied), String>;

/// The edits a build applied, in order, and the world they were applied to:
/// what they changed is counted from it once the world is shown
/// ([`TerrainWorld::count`]).
type Applied = Option<(Arc<Planet>, Vec<Brush>)>;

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
}

/// What the runtime asks of the drawn world, and the answers in hand.
#[derive(Default)]
struct Asked {
    /// Picks not answered yet, published with every frame.
    picks: Vec<PickRequest>,
    /// Answered picks not yet taken, by id.
    answered: Vec<(u64, Option<PickHit>)>,
    next_pick: u64,
    /// A save's request for the kept chunks, and the answer: the world
    /// they are valid for and the chunks.
    keep: Option<u64>,
    next_keep: u64,
    kept: Option<(u64, Arc<Planet>, KeptChunks)>,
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
    queries: OnceLock<WorldQueries>,
    /// What the drawn world is asked, and its inbox.
    asked: Mutex<Asked>,
    answers: Arc<VolumeAnswers>,
    strokes: Mutex<crate::sculpt::Strokes>,
    /// What the edits of the worlds shown changed, in order, as each count
    /// ends.
    counts: Mutex<VecDeque<mpsc::Receiver<Vec<EditYield>>>>,
    /// Cached parse of `VoxelTerrainComponent::appearance_parameters`.
    appearance: Mutex<Option<(String, Result<Option<TerrainAppearance>, String>)>>,
    /// The world shown as solid ground for other plugins.
    solids: Arc<crate::solids::TerrainSolids>,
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
            appearance: Mutex::default(),
            solids: Arc::default(),
            wait_for_bricks: Default::default(),
        }
    }

    /// Cached parse of `VoxelTerrainComponent::appearance_parameters`.
    pub(crate) fn parsed_appearance(&self, raw: &str) -> Result<Option<TerrainAppearance>, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let mut cache = lock(&self.appearance);
        if let Some((cached_raw, cached_res)) = cache.as_ref()
            && cached_raw == trimmed
        {
            return cached_res.clone();
        }
        let parsed = serde_json::from_str::<TerrainAppearance>(trimmed)
            .map(Some)
            .map_err(|e| format!("invalid terrain appearance JSON: {e}"));
        *cache = Some((trimmed.to_owned(), parsed.clone()));
        parsed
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
        for answer in answers {
            match answer {
                VolumeAnswer::Pick(result) => {
                    if asked.picks.iter().any(|p| p.id == result.id) {
                        asked.picks.retain(|p| p.id != result.id);
                        asked.answered.push((result.id, result.hit));
                    }
                }
                VolumeAnswer::Kept { id, planet, chunks } => {
                    if asked.keep == Some(id) {
                        asked.kept = Some((id, planet, chunks));
                    }
                }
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
            keep: asked.keep,
            answers: Some(self.answers.clone()),
        }
    }

    /// The drawn world's resident edited chunks for a save, with the
    /// journal they are valid for, waiting up to `timeout` for the renderer
    /// to pack them (`None`: nothing draws the terrain, or no answer in
    /// time). Call it off the render thread, holding no scene lock: frames
    /// must keep coming to answer.
    pub fn kept_chunks(&self, timeout: Duration) -> Option<(VoxelEditJournal, KeptChunks)> {
        let deadline = Instant::now() + timeout;
        let ask = |asked: &mut Asked| {
            asked.next_keep += 1;
            asked.keep = Some(asked.next_keep);
            asked.kept = None;
        };
        ask(&mut lock(&self.asked));
        loop {
            self.take_answers();
            let answer = {
                let mut asked = lock(&self.asked);
                match asked.kept.take() {
                    Some((_, planet, chunks)) => {
                        // For the world shown; another world since: ask again.
                        let built = self.shown().filter(|b| Arc::ptr_eq(&b.planet, &planet));
                        match built {
                            Some(built) => {
                                asked.keep = None;
                                Some((built.target.edits.clone(), chunks))
                            }
                            None => {
                                ask(&mut asked);
                                None
                            }
                        }
                    }
                    None => None,
                }
            };
            if answer.is_some() {
                return answer;
            }
            if Instant::now() >= deadline {
                lock(&self.asked).keep = None;
                return None;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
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

    /// Whether a world is being built.
    pub fn building(&self) -> bool {
        lock(&self.state).building.is_some()
    }

    /// Whether what the edits of a world shown changed is still counted.
    fn counting(&self) -> bool {
        !lock(&self.counts).is_empty()
    }

    /// Whether anything is still on its way: a world building, its edits
    /// counted, sculpt samples or requests waiting on the renderer.
    pub fn settling(&self) -> bool {
        let asked = {
            let asked = lock(&self.asked);
            asked.keep.is_some() || !asked.picks.is_empty()
        };
        asked || self.building() || self.counting() || self.strokes().waiting()
    }

    /// Brick queries over the world shown (exact cells and ray walks near
    /// a focus, answered by worker threads); `None` before the first world.
    pub fn queries(&self) -> Option<&WorldQueries> {
        self.queries.get()
    }

    /// The world shown as solid ground ([`crate::solids`]).
    pub(crate) fn solids(&self) -> &Arc<crate::solids::TerrainSolids> {
        &self.solids
    }

    /// Ask for the world `target` describes, unless it is shown, being built
    /// (the next step asks again if it changed meanwhile) or failed.
    fn want(&self, target: WorldTarget) {
        let mut state = lock(&self.state);
        if state.shown.as_ref().is_some_and(|b| b.target == target) {
            state.rejected = None;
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
        lock(&self.state).rejected = Some((None, error));
    }

    /// Take the builds that landed. Returns whether any did.
    fn receive(&self) -> bool {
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
                state.rejected = Some((None, BUILDER_STOPPED.into()));
            }
            return false;
        }
        for result in landed {
            state.building = None;
            match result.built {
                Ok((world, applied)) => {
                    state.rejected = None;
                    match self.queries.get() {
                        Some(queries) => queries.publish(world.planet.clone()),
                        None => {
                            let _ = self
                                .queries
                                .set(WorldQueries::new(world.planet.clone(), QUERY_THREADS));
                        }
                    }
                    state.shown = Some(Arc::new(world));
                    if let Some((base, brushes)) = applied {
                        self.count(base, brushes);
                    }
                }
                Err(error) => state.rejected = Some((Some(result.target), error)),
            }
        }
        true
    }

    /// Count what `brushes` change, applied to `base` in order, off this
    /// thread and the builder's: a world is shown, and the next one built,
    /// without waiting for it.
    fn count(&self, base: Arc<Planet>, brushes: Vec<Brush>) {
        let (reply, counted) = mpsc::channel();
        lock(&self.counts).push_back(counted);
        let job = helio_tasks::JobSpec::new("Voxel edits counted").owner("voxel");
        helio_tasks::submit(job, move |_| {
            let mut planet = (*base).clone();
            // The build applied these: they apply.
            let counted = brushes
                .into_iter()
                .map_while(|brush| planet.apply_counted(brush).ok())
                .map(|(_, counted)| counted);
            let _ = reply.send(counted.collect());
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
fn guarded<T>(build: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)).unwrap_or_else(|panic| {
        let reason = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".into());
        tracing::error!("Voxel world builder panicked: {reason}");
        Err(format!("the voxel world could not be built: {reason}"))
    })
}

/// The world `target` describes: `base` extended by the edits appended to
/// its journal, or with its latest edits undone, or built anew.
fn build(target: &WorldTarget, base: Option<&BuiltWorld>) -> Built {
    let started = Instant::now();
    let base = base.filter(|b| b.target.source == target.source);
    let edits = &target.edits;
    let (planet, how, kept, applied) = match base {
        Some(base) if edits.starts_with(&base.target.edits) => {
            let mut planet = (*base.planet).clone();
            let brushes: Vec<Brush> = edits
                .iter_from(base.target.edits.len())
                .map(planet_brush)
                .collect();
            for brush in &brushes {
                planet.apply(*brush)?;
            }
            let applied = Some((base.planet.clone(), brushes));
            (planet, "extended", base.kept.clone(), applied)
        }
        // An undo removes the latest edits: undone in the world while it
        // still can (`Edits::undoable`), not rebuilt from every edit.
        Some(base)
            if base.target.edits.starts_with(edits)
                && base.target.edits.len() - edits.len() <= base.planet.edits().undoable() =>
        {
            let mut planet = (*base.planet).clone();
            for _ in edits.len()..base.target.edits.len() {
                planet
                    .undo()
                    .ok_or("the voxel world's latest edits could not be undone")?;
            }
            (planet, "undone", base.kept.clone(), None)
        }
        // A new world: the chunks a save kept of these edits restore by
        // copy (the drawn world follows extended and undone ones).
        _ => {
            let kept = edits.kept_chunks().and_then(|kept| {
                KeptChunks::from_bytes(&kept.bytes)
                    .map_err(|e| tracing::warn!("Voxel kept chunks not loaded: {e}"))
                    .ok()
            });
            let planet = journal_planet(target.source.grown(), edits)?;
            (planet, "rebuilt", kept.map(Arc::new), None)
        }
    };
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    if ms >= 20.0 {
        tracing::warn!("VOXEL_WORLD {how} in {ms:.1} ms ({} edits)", edits.len());
    }
    Ok((
        BuiltWorld {
            target: target.clone(),
            planet: Arc::new(planet),
            kept,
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
    Ok(WorldTarget { source, edits })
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

/// The scene subsystem that steps every voxel terrain's runtime
/// ([`Self::step`]); hosts install it into each scene they step
/// (`pulsar_world_registry::install_scene_subsystems`).
#[derive(Default)]
pub struct VoxelWorlds {
    sync: Option<VoxelWorldSync>,
    /// The scene revision the terrains were last read at.
    revision: Option<u64>,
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
        let runtimes: Vec<(Entity, Arc<TerrainWorld>)> = world
            .query::<&VoxelTerrainRuntime>()
            .map(|(entity, runtime)| (entity, runtime.0.clone()))
            .collect();
        let mut landed = false;
        for (entity, runtime) in &runtimes {
            landed |= runtime.receive();
            queue_events(world, *entity, runtime.counted());
        }
        if landed || self.revision != Some(world.revision()) {
            self.want(world);
            self.revision = Some(world.revision());
        }
        // Sculpt samples whose picks came back stamp, in order.
        for (entity, runtime) in &runtimes {
            if runtime.strokes().waiting() {
                crate::sculpt::resolve_strokes(world, *entity, runtime);
            }
        }
        world
            .query::<&VoxelTerrainRuntime>()
            .any(|(_, runtime)| runtime.0.building() || runtime.0.counting())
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
            match target {
                Ok(target) => runtime.want(target),
                Err(error) => runtime.reject(error),
            }
        }
    }
}

impl pulsar_scenedb::Subsystem for VoxelWorlds {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_a(&mut self, world: &mut World, _witness: &pulsar_scenedb::gpu::SimulateA) {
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
/// ([`helio_pass_voxel_planet::engine::VOXEL_FRAME`]): every enabled, visible terrain with a built world,
/// its look and its requests, and the direction towards the scene's sun.
/// `None` when it has none.
fn publish_frame(world: &World, problems: &mut Vec<String>) -> Option<Arc<PlanetFrame>> {
    let mut volumes = Vec::new();
    for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
        if !terrain.enabled || !pulsar_scene_model::attachments::is_enabled(world, entity) {
            continue;
        }
        let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
        if world
            .get::<pulsar_scene_model::Visibility>(owner)
            .is_some_and(|v| !v.visible)
        {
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
        // No appearance JSON: the terrain generator's own materials.
        let appearance = match runtime.parsed_appearance(&terrain.appearance_parameters) {
            Ok(appearance) => appearance,
            Err(error) => {
                problems.push(format!("voxel terrain {}: {error}", entity.bits()));
                None
            }
        };
        volumes.push(VolumeFrame {
            volume: VoxelVolume::new(entity.bits(), built.planet.clone(), transform)
                .in_space(pulsar_scene_model::frames::space_of(world, owner)),
            kept: built.kept.clone(),
            appearance,
            smoothing: terrain.smoothness,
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
/// lit the way the scene join lights it: enabled, and its owner visible.
pub fn scene_sun(world: &World) -> Option<Vec3> {
    // The level's suns by name (`crate::others`): voxel links no light type.
    let owner = crate::others::suns(world).into_iter().find_map(|sun| {
        let owner = pulsar_scene_model::attachments::owner_of(world, sun)?;
        world
            .get::<pulsar_scene_model::Visibility>(owner)
            .is_none_or(|visibility| visibility.visible)
            .then_some(owner)
    })?;
    let transform = pulsar_scene_model::hierarchy_transform::world_transform_of(world, owner)?;
    let rotation = glam::Quat::from_euler(
        glam::EulerRot::YXZ,
        transform.rotation[1].to_radians(),
        transform.rotation[0].to_radians(),
        transform.rotation[2].to_radians(),
    );
    (rotation * Vec3::Y).try_normalize()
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

/// Whether any terrain is still settling: a world building, or sculpt
/// samples and requests waiting on the renderer ([`TerrainWorld::settling`]).
pub fn settling(world: &World) -> bool {
    world
        .query::<&VoxelTerrainRuntime>()
        .any(|(_, runtime)| runtime.0.settling())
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
    use helio_pass_voxel_planet::{PlanetRecipe, TerrainSource};
    use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};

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
            edits: VoxelEditJournal::default(),
        }
    }

    /// Take what lands until nothing is building.
    fn land(world: &TerrainWorld) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while world.building() {
            world.receive();
            assert!(Instant::now() < deadline, "the build never landed");
            std::thread::sleep(Duration::from_millis(1));
        }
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
                seed => Err(format!("seed {seed} refused")),
            }
        });
        world.want(target(1));
        assert!(world.building());
        land(&world);
        let error = world.error().expect("the panic is the terrain's error");
        assert!(error.contains("the ground gave way"), "{error}");
        assert!(!world.settling() && world.world().is_none());
        // The same description is not built again.
        world.want(target(1));
        assert!(!world.building());
        // Another is, by the same builder.
        world.want(target(2));
        land(&world);
        assert_eq!(world.error().as_deref(), Some("seed 2 refused"));
        assert_eq!(builds.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// A builder that is gone with a build in hand is reported: the terrain
    /// does not stay "building" for good.
    #[test]
    fn a_builder_that_is_gone_is_reported() {
        let (requests, inbox) = mpsc::channel();
        let (outbox, results) = mpsc::channel::<Landed>();
        let world = TerrainWorld::over(requests, results);
        world.want(target(1));
        assert!(world.building() && !world.receive());
        assert!(world.building(), "nothing landed yet, the builder lives");
        // The builder ends without landing the build.
        drop(outbox);
        assert!(!world.receive());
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
        land(&world);
        let first = world.world().expect("built");
        let ground = first.surface_point(DVec3::Y, 0.0);
        let mut dug = target(1);
        // Big enough that counting them takes a while.
        let radii: Vec<f64> = (0..200).map(|n| 1.6 + f64::from(n % 5) * 0.1).collect();
        dug.edits
            .extend(radii.iter().enumerate().map(|(n, &radius)| VoxelBrushEdit {
                center: (ground + DVec3::X * n as f64 * 4.0).to_array(),
                radius,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: 0.0,
            }));
        world.want(dug.clone());
        land(&world);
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
            .listed()
            .map(|edit| replay.apply_counted(planet_brush(edit)).unwrap().1)
            .collect();
        assert_eq!(counted, expected);
    }
}
