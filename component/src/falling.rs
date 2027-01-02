//! What falls when a dig leaves it hanging on nothing.
//!
//! While the game runs, [`run`] looks around every dig made here, on a job
//! (`Planet::loose_after`), and adds what hangs on nothing to the terrain's
//! edits as a [`VoxelBrushOp::Fell`]: that takes it out of the ground, on
//! every machine and in the level's file, for one more edit. When the world
//! with that edit is shown, the piece is a body where the ground had it, and
//! physics takes it from there ([`pulsar_solids::loose`]). A handful of voxels
//! is a [`Shard`]: it drops and is gone.
//!
//! A dig meets the pieces that lie around too, and one under a piece at rest
//! has it fall again. The terrain keeps its pieces with where they lie
//! ([`FallenPiece`]); a loaded one makes their shapes again from its edits.
//!
//! Where several servers edit one terrain, each looks around its own digs. Of
//! two that cut a piece loose only together, the one whose dig comes later in
//! the terrain's edits looks again when the other's arrives: so one of them
//! does, whoever hears of the other first. What takes a piece out is an edit
//! like any other, and edits that come before it may leave it nothing to take:
//! then the piece is in the ground, or another edit's.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, mpsc};

use glam::{DQuat, DVec3, IVec3};
use helio_voxel_data::{EditKey, VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape, VoxelEditJournal};
use helio_voxel_world::body::VoxelBody;
use helio_voxel_world::edits::BrushOp;
use helio_voxel_world::fall::{Loose, MAX_LOOSE};
#[cfg(feature = "gpu")]
use helio_voxel_world::frame::BodiesFrame;
use helio_voxel_world::{Brush, Planet, Surface, VolumeTransform};
use pulsar_gravity::Gravity;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::loose::{LooseBody, LooseId, LooseMoved, LooseSource, PlacedLoose};
use pulsar_solids::{Met, Placement, Ray, Region};
use pulsar_world_registry::SystemContext;

use crate::VoxelTerrainComponent;
use crate::bodies::{Bodies, Body, Motion, Shape, meets};
#[cfg(feature = "gpu")]
use crate::runtime::GroundLook;
use crate::runtime::{Applied, BuiltWorld, TerrainWorld, runtimes};
use crate::world::{append_edits, block_brush, planet_brush};

/// A piece of fewer voxels is a shard.
const LEAST_PIECE: u64 = 8;
/// Seconds a shard is seen.
const SHARD_SECONDS: f64 = 1.5;
const MAX_SHARDS: usize = 256;
/// The most pieces one look around takes out of the ground, the largest first.
const MAX_FOUND: usize = 256;
/// Seconds after which a piece that never came to rest is gone: it fell off
/// the world.
const FALLS_SECONDS: f64 = 300.0;

/// The newest digs made here that are looked around again when others' edits
/// come before them.
const MOST_AGAIN: usize = 64;

/// Which of a terrain's edits took a piece out of the ground.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum FellBy {
    /// Its number: for those in the level's edit file, which has no names, and
    /// before which none comes.
    At(u32),
    Named(EditKey),
}

impl FellBy {
    fn of(edits: &VoxelEditJournal, key: EditKey) -> Option<Self> {
        let at = edits.place(key)?;
        let filed = edits.filed().is_some_and(|filed| at < filed.edits);
        Some(match filed {
            true => Self::At(at as u32),
            false => Self::Named(key),
        })
    }

    fn find(self, edits: &VoxelEditJournal) -> Option<usize> {
        match self {
            Self::At(at) => Some(at as usize),
            Self::Named(key) => edits.place(key),
        }
    }
}

/// A piece that fell off a terrain, as the terrain keeps it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FallenPiece {
    pub edit: FellBy,
    /// What was dug of it since, in its own frame: centres and radii, metres.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<[f32; 4]>,
    /// One of its voxels: which it is of what the cuts left.
    pub part: [i32; 3],
    /// Where its frame is in the terrain's.
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub rests: bool,
}

/// A terrain's settings of what falls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Rules {
    on: bool,
    /// Voxels; what is larger holds.
    largest: u64,
    most: usize,
    /// Seconds; 0: for ever.
    lifetime: f64,
    /// The ground's, and so what falls off it.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    surface: Surface,
}

impl Rules {
    fn of(terrain: &VoxelTerrainComponent) -> Self {
        Self {
            on: terrain.falling,
            largest: u64::from(terrain.largest_piece).clamp(1, MAX_LOOSE),
            most: terrain.most_pieces as usize,
            lifetime: f64::from(terrain.piece_lifetime.max(0.0)),
            surface: terrain.surface.into(),
        }
    }
}

/// A piece as it was in the ground, ready to fall.
struct Fell {
    brush: Brush,
    shape: Arc<Shape>,
    at: Placement,
}

impl Fell {
    /// To ask before it falls. None when it has no voxels.
    fn new(planet: &Planet, piece: &Loose, brush: Brush) -> Option<Self> {
        let (body, at) = planet.loose_body(piece);
        let shape = Arc::new(Shape::new(body)?);
        // Physics asks for them at once.
        shape.cells();
        // And the picture: it is seen whole in the frame it leaves the ground.
        shape.body.make_trees();
        Some(Self {
            brush,
            shape,
            at: placement(at),
        })
    }
}

fn placement(at: VolumeTransform) -> Placement {
    Placement {
        position: at.position,
        rotation: at.rotation,
    }
}

/// What a look around found.
struct Found {
    /// The hash of the edits of the world it was found in.
    edits: Option<u64>,
    pieces: Vec<Fell>,
}

/// What is known of a body beside where it is.
#[derive(Clone)]
struct Piece {
    /// The edit that took it out of the ground.
    of: EditKey,
    cuts: Vec<[f32; 4]>,
    born: f64,
    /// When it last began to fall.
    falls: f64,
    rests: bool,
    /// Physics may have it: the ground it asks is without it.
    out: bool,
}

/// A dig to look around.
struct Dig {
    key: EditKey,
    edit: VoxelBrushEdit,
    /// The edit that it takes for something to hang, itself or another's.
    with: EditKey,
}

/// Pieces made from a terrain's edits, by the edit.
type Made = Vec<(EditKey, FallenPiece, Shape)>;

#[derive(Default)]
struct State {
    rules: Rules,
    bodies: Bodies,
    /// By the bodies' numbers.
    pieces: Vec<Piece>,
    /// Bodies physics is not told of, and when each fell.
    shards: Bodies,
    shards_born: Vec<f64>,

    /// The game runs: the terrain's edits as it has seen them.
    seen: Option<VoxelEditJournal>,
    /// Digs to look around, and what looks around some.
    digs: Vec<Dig>,
    search: Option<mpsc::Receiver<Found>>,
    /// What was found last, and the last edit that takes it out: nothing is
    /// looked for until that is made.
    found: Option<(EditKey, Found)>,
    /// What edits took out that nobody looked for here, on its way. `None`:
    /// nothing any more.
    making: VecDeque<mpsc::Receiver<Vec<(EditKey, Option<Fell>)>>>,

    /// The terrain's pieces as it has them, and those being made again.
    kept: Vec<FallenPiece>,
    restoring: Option<mpsc::Receiver<Made>>,
    /// The terrain does not have them as they are.
    changed: bool,
}

/// The pieces of one terrain.
#[derive(Default)]
pub struct Fallen(Mutex<State>);

fn job(name: &'static str) -> helio_tasks::JobSpec {
    helio_tasks::JobSpec::new(name).owner("voxel")
}

impl State {
    fn forget_pieces(&mut self) {
        self.bodies.keep_first(0);
        self.pieces.clear();
    }

    /// Piece `n` is no more.
    fn remove(&mut self, n: usize) {
        self.bodies.remove(n);
        self.changed = true;
    }

    fn there(&self) -> impl Iterator<Item = usize> + '_ {
        let list = self.bodies.list().iter().enumerate();
        list.filter(|(_, b)| b.shape.is_some()).map(|(n, _)| n)
    }

    /// `body` broke off the edit `of`.
    fn begin(&mut self, of: EditKey, fell: Fell) {
        let now = self.bodies.now;
        let motion = Motion::still(&fell.shape, &fell.at, now);
        let small = fell.shape.voxels < LEAST_PIECE;
        let body = Body::new(fell.shape, 1.0, motion);
        if small {
            self.shatter(body);
            return;
        }
        self.bodies.add(body);
        self.pieces.push(Piece {
            of,
            cuts: Vec::new(),
            born: now,
            falls: now,
            rests: false,
            out: false,
        });
        self.changed = true;
        self.keep_most();
    }

    fn shatter(&mut self, body: Body) {
        if self.shards.list().len() < MAX_SHARDS {
            self.shards.add(body);
            self.shards_born.push(self.bodies.now);
        }
    }

    /// Only so many pieces are kept: the oldest go.
    fn keep_most(&mut self) {
        let there: Vec<usize> = self.there().collect();
        let over = there.len().saturating_sub(self.rules.most);
        for &n in &there[..over] {
            self.remove(n);
        }
    }

    /// The game went on by `seconds`.
    fn advance(&mut self, seconds: f64, gravity: &Gravity) {
        self.bodies.now += seconds;
        let now = self.bodies.now;
        let gone: Vec<usize> = self
            .there()
            .filter(|&n| {
                let piece = &self.pieces[n];
                let old = self.rules.lifetime > 0.0 && now - piece.born > self.rules.lifetime;
                old || (!piece.rests && now - piece.falls > FALLS_SECONDS)
            })
            .collect();
        for n in gone {
            self.remove(n);
        }
        if !self.pieces.is_empty() && self.bodies.len() == 0 {
            self.forget_pieces();
        }
        if self.shards_born.is_empty() {
            return;
        }
        let at = self.bodies.at();
        self.shards.put(at);
        for (n, born) in self.shards_born.iter().enumerate() {
            let left = 1.0 - (now - born) / SHARD_SECONDS;
            if left <= 0.0 {
                continue;
            }
            let pull = |centre: DVec3| at.rotation.inverse() * gravity.at(at.to_world(centre));
            self.shards.drop_by(n, seconds, pull, left.sqrt());
        }
        if self.shards_born.iter().all(|b| now - b >= SHARD_SECONDS) {
            self.shards_born.clear();
            self.shards.keep_first(0);
        }
    }

    /// Takes the ball `cut` (the terrain's frame) out of the pieces it meets.
    fn dig(&mut self, centre: DVec3, radius: f64) {
        let mut met = Vec::new();
        let ball = Region::around(centre, DVec3::splat(radius));
        self.bodies.meeting(&ball, |n| met.push(n));
        for n in met {
            let (Some(at), Some(shape)) = (self.bodies.origin(n), &self.bodies.list()[n].shape)
            else {
                continue;
            };
            let local = at.to_local(centre);
            if !meets(&shape.body, local, radius) {
                continue;
            }
            let [x, y, z] = local.as_vec3().to_array();
            let cut = [x, y, z, radius as f32];
            let Some(parts) = self.bodies.cut(n, 1, |body| cut_out(body, cut)) else {
                continue;
            };
            self.changed = true;
            let now = self.bodies.now;
            let piece = &mut self.pieces[n];
            piece.cuts.push(cut);
            (piece.falls, piece.rests) = (now, false);
            let piece = piece.clone();
            self.pieces.extend(parts.clone().map(|_| piece.clone()));
            for part in std::iter::once(n).chain(parts) {
                let body = &self.bodies.list()[part];
                let small = |shape: &&Arc<Shape>| shape.voxels < LEAST_PIECE;
                if let Some(shape) = body.shape.as_ref().filter(small) {
                    let shard = Body::new(shape.clone(), body.scale, self.bodies.motion(body));
                    self.remove(part);
                    self.shatter(shard);
                }
            }
        }
        self.keep_most();
    }

    /// The ground changed within `reach` of `centre`: what lies there falls,
    /// if it can.
    fn wake(&mut self, centre: DVec3, reach: f64) {
        let mut met = Vec::new();
        let around = Region::around(centre, DVec3::splat(reach));
        self.bodies.meeting(&around, |n| met.push(n));
        for n in met {
            let piece = &mut self.pieces[n];
            if piece.rests {
                (piece.falls, piece.rests) = (self.bodies.now, false);
            }
        }
    }

    /// The pieces as the terrain, whose edits are `edits`, keeps them.
    fn record(&self, edits: &VoxelEditJournal) -> Vec<FallenPiece> {
        self.there()
            .filter_map(|n| {
                let piece = &self.pieces[n];
                let shape = self.bodies.list()[n].shape.as_ref()?;
                let at = self.bodies.origin(n)?;
                Some(FallenPiece {
                    edit: FellBy::of(edits, piece.of)?,
                    cuts: piece.cuts.clone(),
                    part: shape.body.any_voxel()?.to_array(),
                    position: at.position.to_array(),
                    rotation: at.rotation.to_array(),
                    rests: piece.rests,
                })
            })
            .collect()
    }
}

/// How far from its centre an edit reaches.
fn reach(radius: f64, height: f64) -> f64 {
    radius * 3f64.sqrt() + height
}

/// Whether the ball `cut` took a voxel of `body`.
fn cut_out(body: &mut VoxelBody, cut: [f32; 4]) -> bool {
    let [x, y, z, radius] = cut.map(f64::from);
    !body.ball(DVec3::new(x, y, z), radius, None).is_empty()
}

/// What hangs on nothing around `digs`, of at most `largest` voxels each.
fn look_around(planet: &Planet, digs: &[VoxelBrushEdit], largest: u64) -> Vec<Fell> {
    let mut pieces: Vec<Loose> = Vec::new();
    for dig in digs {
        for piece in planet.loose_after(&planet_brush(dig), largest) {
            if !pieces.contains(&piece) {
                pieces.push(piece);
            }
        }
    }
    pieces.sort_by_key(|piece| std::cmp::Reverse(piece.cells));
    pieces.truncate(MAX_FOUND);
    let fell = |piece: &Loose| Fell::new(planet, piece, planet.fell_brush(piece));
    pieces.iter().filter_map(fell).collect()
}

/// What `brush` takes out of `planet`.
fn felled(planet: &Planet, brush: &Brush) -> Option<Fell> {
    let (cell, _) = planet.grid().locate(DVec3::from_array(brush.center));
    Fell::new(planet, &planet.loose_at(cell, MAX_LOOSE)?, *brush)
}

/// The bodies of `kept`, from the world and the edits they fell off.
fn make_again(world: &BuiltWorld, kept: &[FallenPiece]) -> Result<Made, String> {
    let edits = &world.target.edits;
    let found = |piece: &'_ FallenPiece| piece.edit.find(edits);
    let mut wanted: Vec<(usize, &FallenPiece)> = (kept.iter())
        .filter_map(|piece| Some((found(piece)?, piece)))
        .collect();
    wanted.sort_by_key(|(at, _)| *at);
    let mut planet = Planet::new(world.target.source.grown())?;
    let mut made = Made::new();
    let mut applied = 0;
    for of in wanted.chunk_by(|(a, _), (b, _)| a == b) {
        let at = of[0].0;
        let (Some(key), Some(edit)) = (edits.key(at), edits.get(at)) else {
            continue;
        };
        if edit.op != VoxelBrushOp::Fell {
            continue;
        }
        let before: Vec<Brush> = edits
            .iter_from(applied)
            .take(at - applied)
            .map(|edit| block_brush(&world.blocks, edit))
            .collect();
        planet.apply_all(&before)?;
        applied = at;
        let (cell, _) = planet.grid().locate(DVec3::from_array(edit.center));
        let Some(piece) = planet.loose_at(cell, MAX_LOOSE) else {
            continue;
        };
        let (whole, _) = planet.loose_body(&piece);
        for &(_, piece) in of {
            let mut body = whole.clone();
            for cut in &piece.cuts {
                cut_out(&mut body, *cut);
            }
            let part = IVec3::from_array(piece.part);
            let mut parts = if piece.cuts.is_empty() {
                vec![body]
            } else {
                body.split()
            };
            parts.retain(|body| body.material(part).is_some());
            if let Some(shape) = parts.pop().and_then(Shape::new) {
                made.push((key, piece.clone(), shape));
            }
        }
    }
    Ok(made)
}

impl Fallen {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// How many pieces there are.
    pub fn len(&self) -> usize {
        self.state().bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether pieces are on their way: looked for, or being made.
    pub fn settling(&self) -> bool {
        let state = self.state();
        state.search.is_some() || state.restoring.is_some() || !state.making.is_empty()
    }

    /// The terrain is at `at` with `object`, and says `terrain`.
    pub(crate) fn follow(
        &self,
        terrain: &VoxelTerrainComponent,
        object: Entity,
        at: Placement,
        shown: Option<Arc<BuiltWorld>>,
    ) {
        let state = &mut *self.state();
        state.rules = Rules::of(terrain);
        state.bodies.put(at);
        state.bodies.set_forces(1.0, 0.0);
        state.bodies.object = Some(object);
        let Some(shown) = shown.filter(|_| state.kept != terrain.fallen) else {
            return;
        };
        // Another level's pieces, or this one's as it was loaded.
        state.kept.clone_from(&terrain.fallen);
        state.changed = false;
        state.forget_pieces();
        state.restoring = None;
        if state.kept.is_empty() {
            return;
        }
        let (reply, made) = mpsc::channel();
        state.restoring = Some(made);
        let kept = state.kept.clone();
        helio_tasks::submit(job("Voxel pieces made again"), move |_| {
            match make_again(&shown, &kept) {
                Ok(made) => drop(reply.send(made)),
                Err(error) => tracing::error!("a terrain's fallen pieces: {error}"),
            }
        });
    }

    /// `world` is shown now, which came from the one before by `applied`. None:
    /// it is that one with fewer edits, or was made anew.
    pub(crate) fn landed(&self, world: &BuiltWorld, applied: Option<&Applied>) {
        let edits = &world.target.edits;
        let state = &mut *self.state();
        // Those whose edit was undone are in the ground again.
        let undone: Vec<usize> = state
            .there()
            .filter(|&n| edits.find(state.pieces[n].of).is_none())
            .collect();
        for n in undone {
            state.remove(n);
        }
        let Some(Applied {
            base,
            edits: applied,
        }) = applied
        else {
            return;
        };
        let voxel = base.grid().voxel_size();
        for edit in applied.iter().filter(|edit| edit.new) {
            let brush = &edit.brush;
            if brush.op != BrushOp::Paint {
                let reach = reach(brush.radius, brush.height) + voxel;
                state.wake(DVec3::from_array(brush.center), reach);
            }
        }
        // A scene that does not run has what it kept.
        let fells = applied.iter().any(|edit| edit.brush.op == BrushOp::Fell);
        if state.seen.is_none() || !fells {
            return;
        }
        let same = |found: &Found| {
            let brushes = found.pieces.iter().map(|fell| &fell.brush);
            applied.iter().all(|edit| edit.new)
                && found.edits == edits.prefix_hash(edits.len() - applied.len())
                && brushes.eq(applied.iter().map(|edit| &edit.brush))
        };
        if let Some((_, found)) = state.found.take_if(|(_, found)| same(found)) {
            for (edit, fell) in applied.iter().zip(found.pieces) {
                state.begin(edit.key, fell);
            }
            return;
        }
        // Others' edits, or found in a world that has changed since.
        let (reply, made) = mpsc::channel();
        state.making.push_back(made);
        let mut planet = (**base).clone();
        let applied: Vec<_> = (applied.iter())
            .map(|edit| (edit.key, edit.brush, edit.new))
            .collect();
        helio_tasks::submit(job("Voxel pieces that fell"), move |_| {
            let mut fallen = Vec::new();
            for (key, brush, new) in applied {
                if brush.op == BrushOp::Fell {
                    // One that is not new took its piece out then. Whether there
                    // is something to take still is all there is to ask.
                    let (cell, _) = planet.grid().locate(DVec3::from_array(brush.center));
                    if new {
                        fallen.push((key, felled(&planet, &brush)));
                    } else if planet.loose_at(cell, MAX_LOOSE).is_none() {
                        fallen.push((key, None));
                    }
                }
                // The world shown applied it.
                if planet.apply(brush).is_err() {
                    break;
                }
            }
            let _ = reply.send(fallen);
        });
    }

    /// Takes what jobs made. Whether anything came.
    pub(crate) fn receive(&self) -> bool {
        let state = &mut *self.state();
        let mut came = false;
        while let Some(next) = state.making.front() {
            match next.try_recv() {
                Ok(made) => made.into_iter().for_each(|(key, fell)| match fell {
                    Some(fell) => state.begin(key, fell),
                    None => state.take_back(key),
                }),
                Err(mpsc::TryRecvError::Empty) => break,
                // Its job died: reported by its host.
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
            came = true;
            state.making.pop_front();
        }
        let Some(restoring) = &state.restoring else {
            return came;
        };
        match restoring.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return came,
            Err(mpsc::TryRecvError::Disconnected) => {}
            Ok(made) => {
                let now = state.bodies.now;
                // Numbers of old levels become names.
                state.changed = true;
                for (of, kept, shape) in made {
                    let at = Placement {
                        position: DVec3::from_array(kept.position),
                        rotation: DQuat::from_array(kept.rotation).normalize(),
                    };
                    let motion = Motion::still(&shape, &at, now);
                    state.bodies.add(Body::new(Arc::new(shape), 1.0, motion));
                    state.pieces.push(Piece {
                        of,
                        cuts: kept.cuts,
                        born: now,
                        falls: now,
                        rests: kept.rests,
                        out: true,
                    });
                }
            }
        }
        state.restoring = None;
        true
    }

    /// The game went on by `seconds` over a terrain with the edits `edits`,
    /// which shows `shown`: the edits that take out what hangs on nothing.
    /// `decides`: what falls is decided here, and not by a server.
    fn step(
        &self,
        decides: bool,
        edits: &VoxelEditJournal,
        shown: Option<&Arc<BuiltWorld>>,
        seconds: f64,
        gravity: &Gravity,
    ) -> Vec<VoxelBrushEdit> {
        let state = &mut *self.state();
        state.advance(seconds, gravity);
        // What hung when the game began was made so.
        let Some(seen) = state.seen.replace(edits.clone()) else {
            return Vec::new();
        };
        if seen != *edits {
            let new = edits.new_since(&seen);
            let looks = state.rules.on && decides;
            for (key, edit) in &new {
                if edit.op != VoxelBrushOp::Remove || !edits.is_own(*key) {
                    continue;
                }
                state.dig_pieces(edit, shown);
                if looks {
                    let (key, edit) = (*key, *edit);
                    let with = key;
                    state.digs.push(Dig { key, edit, with });
                }
            }
            if let Some(shown) = shown.filter(|_| looks) {
                state.dig_again(edits, &new, shown.planet.grid().voxel_size());
            }
        }
        if let Some(search) = &state.search {
            match search.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return Vec::new(),
                Err(mpsc::TryRecvError::Disconnected) => state.search = None,
                Ok(found) => {
                    state.search = None;
                    return state.take_out(found);
                }
            }
        }
        let Some(shown) = shown.filter(|_| !state.digs.is_empty()) else {
            return Vec::new();
        };
        // Digs undone meanwhile left nothing hanging.
        let there = |key: EditKey| edits.find(key).is_some();
        state.digs.retain(|dig| there(dig.key) && there(dig.with));
        let has = |key: EditKey| shown.target.edits.find(key).is_some();
        let waits = |(key, _): &(EditKey, Found)| there(*key) && !has(*key);
        let seen = |dig: &Dig| has(dig.key) && has(dig.with);
        if state.digs.is_empty()
            || state.found.as_ref().is_some_and(waits)
            || !state.digs.iter().all(seen)
        {
            return Vec::new();
        }
        let digs: Vec<_> = state.digs.drain(..).map(|dig| dig.edit).collect();
        let (reply, found) = mpsc::channel();
        state.search = Some(found);
        let (shown, largest) = (shown.clone(), state.rules.largest);
        helio_tasks::submit(job("Voxel pieces looked for"), move |_| {
            let edits = &shown.target.edits;
            let _ = reply.send(Found {
                edits: edits.prefix_hash(edits.len()),
                pieces: look_around(&shown.planet, &digs, largest),
            });
        });
        Vec::new()
    }

    /// The terrain's newest edit, `key`, is the last of those [`Self::step`]
    /// asked for.
    fn asked(&self, key: Option<EditKey>) {
        let state = &mut *self.state();
        if let (Some((of, _)), Some(key)) = (&mut state.found, key) {
            *of = key;
        }
    }

    /// The pieces to keep on a terrain with the edits `edits`, when it does
    /// not have them.
    fn to_keep(&self, edits: &VoxelEditJournal) -> Option<Vec<FallenPiece>> {
        let state = &mut *self.state();
        if state.restoring.is_some() || !std::mem::take(&mut state.changed) {
            return None;
        }
        let kept = state.record(edits);
        (kept != state.kept).then(|| {
            state.kept.clone_from(&kept);
            kept
        })
    }

    /// Adds them to `frame`, looking as the terrain does.
    #[cfg(feature = "gpu")]
    pub(crate) fn publish(&self, frame: &mut BodiesFrame, look: GroundLook, space: u32) {
        let state = self.state();
        state.bodies.publish(frame, look.clone(), space);
        state.shards.publish(frame, look, space);
        // Any dig of a game may drop one: what draws them is ready before it
        // begins. Those found are out of the ground as soon as the world
        // without them is there.
        if state.rules.on {
            frame.expect(state.rules.surface);
        }
        let found = state.found.iter().flat_map(|(_, found)| &found.pieces);
        frame
            .coming
            .extend(found.map(|fell| fell.shape.body.clone()));
    }
}

impl State {
    /// The edit `of` takes nothing out of the ground any more.
    fn take_back(&mut self, of: EditKey) {
        #[expect(
            clippy::needless_collect,
            reason = "removing a piece changes what the filter reads"
        )]
        let gone: Vec<usize> = (self.there())
            .filter(|&n| self.pieces[n].of == of)
            .collect();
        gone.into_iter().for_each(|n| self.remove(n));
    }

    /// Look again around the digs made here that others' among `new` come
    /// before, near enough that both cut the same piece loose.
    fn dig_again(
        &mut self,
        edits: &VoxelEditJournal,
        new: &[(EditKey, VoxelBrushEdit)],
        voxel: f64,
    ) {
        let cuts =
            |edit: &VoxelBrushEdit| matches!(edit.op, VoxelBrushOp::Remove | VoxelBrushOp::Fell);
        let others: Vec<_> = new
            .iter()
            .filter(|(key, edit)| cuts(edit) && !edits.is_own(*key))
            .collect();
        let Some((first, _)) = others.first() else {
            return;
        };
        // Across the largest piece, were it twice as long as a cube.
        let across = 2.0 * (self.rules.largest as f64).cbrt() * voxel;
        let own = edits.since(Some(*first));
        let own = own.filter(|(key, edit)| edit.op == VoxelBrushOp::Remove && edits.is_own(*key));
        for (key, edit) in own.take(MOST_AGAIN) {
            let near = |other: &VoxelBrushEdit| {
                let apart = DVec3::from_array(edit.center) - DVec3::from_array(other.center);
                let reaches = [&edit, other].map(|edit| reach(edit.radius, edit.height));
                apart.length() <= reaches[0] + reaches[1] + across
            };
            let before = others.iter().take_while(|(other, _)| *other < key);
            if let Some((with, _)) = before.filter(|(_, other)| near(other)).last() {
                let with = *with;
                self.digs.push(Dig { key, edit, with });
            }
        }
    }

    /// The dig of a terrain, on its pieces.
    fn dig_pieces(&mut self, dig: &VoxelBrushEdit, shown: Option<&Arc<BuiltWorld>>) {
        let mut radius = dig.radius;
        if dig.shape == VoxelBrushShape::Cube
            && let Some(shown) = shown
        {
            // One block's holds a voxel of a piece that lies askew.
            radius = radius.max(shown.planet.grid().voxel_size() * 0.87);
        }
        self.dig(DVec3::from_array(dig.center), radius);
    }

    /// The edits that take `found` out of the ground.
    fn take_out(&mut self, found: Found) -> Vec<VoxelBrushEdit> {
        let edits: Vec<_> = found
            .pieces
            .iter()
            .map(|Fell { brush, .. }| VoxelBrushEdit {
                center: brush.center,
                radius: brush.radius,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Fell,
                material: 0,
                height: 0.0,
            })
            .collect();
        let newest = self.seen.as_ref().and_then(VoxelEditJournal::last_key);
        if let (false, Some(seen)) = (edits.is_empty(), newest) {
            // Its key is known once they are made ([`Fallen::asked`]).
            self.found = Some((seen, found));
        }
        edits
    }
}

impl LooseSource for Fallen {
    fn near(&self, region: &Region, out: &mut Vec<LooseId>) {
        let state = self.state();
        let local = state.bodies.at().around(region);
        state.bodies.meeting(&local, |n| {
            if state.pieces[n].out {
                out.push(state.bodies.id(n));
            }
        });
    }

    fn falling(&self, out: &mut Vec<LooseId>) {
        let state = self.state();
        let falls = |n: &usize| state.pieces[*n].out && !state.pieces[*n].rests;
        out.extend(state.there().filter(falls).map(|n| state.bodies.id(n)));
    }

    fn body(&self, id: LooseId) -> Option<LooseBody> {
        let (mut body, shape) = self.state().bodies.loose(id)?;
        body.cells = shape.cells();
        Some(body)
    }

    fn changes(&self, cursor: u64, out: &mut Vec<LooseId>) -> u64 {
        self.state().bodies.changes(cursor, out)
    }

    fn raycast(&self, ray: &Ray) -> Option<(LooseId, Met)> {
        self.state().bodies.met(ray)
    }

    fn moved(&self, bodies: &[LooseMoved]) {
        let state = &mut *self.state();
        state.bodies.moved(bodies);
        for moved in bodies {
            let Some(n) = state.bodies.named(moved.id) else {
                continue;
            };
            let piece = &mut state.pieces[n];
            if moved.rests != piece.rests {
                (piece.falls, piece.rests) = (state.bodies.now, moved.rests);
                state.changed |= moved.rests;
            }
        }
    }
}

/// What hangs falls while the game runs: the terrains' system.
pub fn run(ctx: &mut SystemContext<'_>) {
    let terrains = runtimes(ctx.world);
    if terrains.is_empty() {
        return;
    }
    let gravity = Gravity::of(ctx.world, ctx.runtime.scope_mut());
    for (entity, terrain) in terrains {
        step(
            ctx.world,
            entity,
            &terrain,
            ctx.delta_seconds.into(),
            &gravity,
        );
    }
}

/// Goes on by `seconds` with the pieces of the terrain `entity`.
fn step(
    world: &mut World,
    entity: Entity,
    terrain: &TerrainWorld,
    seconds: f64,
    gravity: &Gravity,
) {
    let edits = |world: &World| {
        let terrain = world.get::<VoxelTerrainComponent>(entity);
        terrain.map(|terrain| terrain.edits.clone())
    };
    let Some(mut now) = edits(world) else {
        return;
    };
    let fallen = terrain.fallen();
    let decides = pulsar_class::replication::has_authority(world);
    let fells = fallen.step(decides, &now, terrain.shown().as_ref(), seconds, gravity);
    if !fells.is_empty() {
        if let Err(error) = append_edits(world, entity, fells) {
            tracing::warn!("what a dig left hanging stays there: {error}");
        }
        now = edits(world).unwrap_or(now);
        fallen.asked(now.last_key());
    }
    if let Some(kept) = fallen.to_keep(&now)
        && let Some(mut terrain) = world.get_mut::<VoxelTerrainComponent>(entity)
    {
        terrain.fallen = kept;
    }
}

/// The terrains' pieces for physics, asked after the ground was
/// ([`crate::solids::sources`]): one is given it once the ground it is given
/// is without the piece.
pub(crate) fn sources(world: &World, out: &mut Vec<PlacedLoose>) {
    for (component, terrain) in runtimes(world) {
        let fallen = terrain.fallen();
        let mut state = fallen.state();
        let Some(object) = state.bodies.object.filter(|_| !state.pieces.is_empty()) else {
            continue;
        };
        state.pieces.iter_mut().for_each(|piece| piece.out = true);
        drop(state);
        out.push(PlacedLoose {
            component,
            object,
            source: fallen.clone(),
        });
    }
}

/// Whether any terrain's pieces are on their way.
pub(crate) fn settling(world: &World) -> bool {
    let terrains = runtimes(world);
    terrains
        .iter()
        .any(|(_, terrain)| terrain.fallen().settling())
}

#[cfg(test)]
mod tests;
