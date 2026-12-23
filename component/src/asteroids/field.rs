//! A field's rocks as the scene has them now: a runtime SceneDB keeps on the
//! component's entity while it is enabled (never saved; a copy of the scene
//! has its own).
//!
//! A rock nothing is near turns as its [`Motion`] says, which costs nothing
//! until it is asked for. One that physics took in is where physics left it,
//! and goes on from there when it is let go. Shapes are built on a job; until
//! they are there the field shows the rocks it had.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak, mpsc};

use glam::{DMat3, DQuat, DVec3, IVec3};
use helio_voxel_world::body::VoxelBody;
use helio_voxel_world::body::rock::RockRecipe;
#[cfg(feature = "gpu")]
use helio_voxel_world::frame::{BodiesFrame, BodyInstance, BodyLook};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::loose::{
    LooseBody, LooseId, LooseMoved, LooseSource, PlacedLoose, SolidCells, Weight,
};
use pulsar_solids::{ChangeLog, Everything, Placement, Region};
use pulsar_world_registry::SystemContext;

use super::layout::{Layout, Placed};
use super::{AsteroidFieldComponent, RockEdit};
use crate::materials::density;
#[cfg(feature = "gpu")]
use crate::runtime::GroundLook;

/// The most pieces dug off a field's rocks it keeps: past it the oldest go.
const MAX_PIECES: usize = 256;
/// A piece of fewer voxels is dust.
const LEAST_PIECE: u64 = 8;

/// A shape, and what is worked out from it once.
struct Shape {
    body: Arc<VoxelBody>,
    /// Its middle (of mass), metres in the shape's frame, its mass and its
    /// inertia about the middle.
    centre: DVec3,
    mass: f64,
    inertia: DMat3,
    /// The farthest it reaches from its middle, metres.
    reach: f64,
    cells: OnceLock<Arc<SolidCells>>,
}

impl Shape {
    /// None when nothing is left of it.
    fn new(body: VoxelBody) -> Option<Self> {
        let weight = body.mass(|material| density(material.into()))?;
        let [lo, hi] = body.bounds()?;
        let far = (lo - weight.centre).abs().max((hi - weight.centre).abs());
        Some(Self {
            body: Arc::new(body),
            centre: weight.centre,
            mass: weight.mass,
            inertia: weight.inertia,
            reach: far.length(),
            cells: OnceLock::new(),
        })
    }

    fn cells(&self) -> Arc<SolidCells> {
        let cells = self.cells.get_or_init(|| {
            Arc::new(SolidCells {
                cells: self.body.shell(),
            })
        });
        cells.clone()
    }
}

/// The shapes in use, by what they are made from: a copy of a scene has the
/// shapes of the scene.
fn shape_of(recipe: &RockRecipe) -> Option<Arc<Shape>> {
    static SHAPES: Mutex<Vec<(RockRecipe, Weak<Shape>)>> = Mutex::new(Vec::new());
    let shapes = || SHAPES.lock().unwrap_or_else(|p| p.into_inner());
    let known = shapes()
        .iter()
        .find(|(of, _)| of == recipe)
        .and_then(|(_, shape)| shape.upgrade());
    if known.is_some() {
        return known;
    }
    let shape = Arc::new(Shape::new(VoxelBody::rock(*recipe))?);
    let mut shapes = shapes();
    shapes.retain(|(_, shape)| shape.strong_count() > 0);
    shapes.push((*recipe, Arc::downgrade(&shape)));
    Some(shape)
}

/// How a rock goes from the time `since` on, in the field's frame.
#[derive(Clone, Copy, Debug)]
struct Motion {
    since: f64,
    /// Of its middle.
    centre: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    spin: DVec3,
}

/// A rock slower than this that is let go of is still, metres a second: a
/// field does not drift apart.
const STILL: f64 = 0.05;

impl Motion {
    /// The same motion told from `now` on, for a rock that loses `drag` of its
    /// speed in a second.
    fn at(&self, now: f64, drag: f64) -> Self {
        let seconds = now - self.since;
        // How long it would have taken at its first speed.
        let (left, slowed) = if drag > 0.0 {
            let left = (-drag * seconds).exp();
            (left, (1.0 - left) / drag)
        } else {
            (1.0, seconds)
        };
        Self {
            since: now,
            centre: self.centre + self.velocity * slowed,
            rotation: (DQuat::from_scaled_axis(self.spin * seconds) * self.rotation).normalize(),
            velocity: self.velocity * left,
            spin: self.spin,
        }
    }
}

struct Rock {
    /// As the field made it.
    natural: Arc<Shape>,
    shape: Option<Arc<Shape>>,
    scale: f64,
    motion: Motion,
    /// Physics has it: it is where that left it.
    simulated: bool,
    /// Where it is in [`State::grid`].
    cell: IVec3,
}

/// A rock at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockAt {
    pub rock: u32,
    pub material: u8,
}

struct Built {
    layout: Layout,
    shapes: Vec<Arc<Shape>>,
    rocks: Vec<Placed>,
}

#[derive(Default)]
struct State {
    /// What is being built, and where it comes.
    building: Option<(Layout, mpsc::Receiver<Built>)>,
    layout: Option<Layout>,
    rocks: Vec<Rock>,
    /// How many of them the field made; the rest are pieces of those.
    natural: usize,
    edits: Vec<RockEdit>,
    /// Which set of rocks these are: physics may still speak of the last.
    epoch: u32,
    /// Seconds the game has run.
    now: f64,
    at: Placement,
    falls: bool,
    drag: f32,
    object: Option<Entity>,
    /// The rocks by where their middle is, in cells of `side` metres.
    grid: HashMap<IVec3, Vec<u32>>,
    side: f64,
    reach: f64,
    changes: ChangeLog<LooseId>,
    #[cfg(feature = "gpu")]
    look: GroundLook,
    #[cfg(feature = "gpu")]
    look_settling: bool,
}

/// The rocks of one component.
pub struct Field {
    /// Names its bodies to the renderer.
    serial: u32,
    state: Mutex<State>,
}

/// A component's field, on its entity.
pub struct AsteroidFieldRuntime(Arc<Field>);

impl State {
    /// Where rock `n`'s shape's frame is in the world, and the rock's shape.
    fn placed(&self, n: usize) -> Option<(Placement, &Arc<Shape>, f64)> {
        let rock = self.rocks.get(n)?;
        let shape = rock.shape.as_ref()?;
        let Motion {
            centre, rotation, ..
        } = self.motion(rock);
        let origin = Placement {
            position: centre - rotation * (shape.centre * rock.scale),
            rotation,
        };
        Some((self.at.then(&origin), shape, rock.scale))
    }

    fn motion(&self, rock: &Rock) -> Motion {
        if rock.simulated {
            rock.motion
        } else {
            rock.motion.at(self.now, self.drag.into())
        }
    }

    /// The game went on by `seconds`: rocks that drift are where they are now.
    fn advance(&mut self, seconds: f64) {
        self.now += seconds;
        for n in 0..self.rocks.len() {
            let rock = &self.rocks[n];
            if rock.simulated || rock.motion.velocity == DVec3::ZERO {
                continue;
            }
            let mut motion = self.motion(rock);
            if motion.velocity.length() < STILL {
                motion.velocity = DVec3::ZERO;
            }
            self.rocks[n].motion = motion;
            self.moved_in_grid(n);
        }
    }

    fn cell(&self, centre: DVec3) -> IVec3 {
        (centre / self.side).floor().as_ivec3()
    }

    fn put_in_grid(&mut self, n: usize) {
        let cell = self.cell(self.motion(&self.rocks[n]).centre);
        self.rocks[n].cell = cell;
        self.grid.entry(cell).or_default().push(n as u32);
    }

    /// Rock `n` may be in another cell now.
    fn moved_in_grid(&mut self, n: usize) {
        let (was, is) = (
            self.rocks[n].cell,
            self.cell(self.motion(&self.rocks[n]).centre),
        );
        if was == is {
            return;
        }
        if let Some(cell) = self.grid.get_mut(&was) {
            cell.retain(|&other| other != n as u32);
            if cell.is_empty() {
                self.grid.remove(&was);
            }
        }
        self.put_in_grid(n);
    }

    fn sort_grid(&mut self) {
        self.grid.clear();
        let shapes = self.rocks.iter().filter_map(|rock| {
            let shape = rock.shape.as_ref()?;
            Some(shape.reach * rock.scale)
        });
        self.reach = shapes.fold(0.0, f64::max);
        self.side = (self.reach * 2.0).max(16.0);
        for n in 0..self.rocks.len() {
            self.put_in_grid(n);
        }
    }

    /// The rocks whose reach meets a box of the field's frame.
    fn meeting(&self, region: &Region, mut each: impl FnMut(usize)) {
        let mut look = |n: usize| {
            let rock = &self.rocks[n];
            let Some(shape) = &rock.shape else { return };
            let centre = self.motion(rock).centre;
            let nearest = centre.clamp(region.min, region.max);
            if centre.distance(nearest) <= shape.reach * rock.scale {
                each(n);
            }
        };
        let (least, most) = (region.min - self.reach, region.max + self.reach);
        // Counted before they are cells: a region may have no end.
        let cells = ((most - least) / self.side + 1.0).element_product();
        if !cells.is_finite() || cells > self.grid.len() as f64 {
            (0..self.rocks.len()).for_each(look);
            return;
        }
        let (lo, hi) = (self.cell(least), self.cell(most));
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let there = self.grid.get(&IVec3::new(x, y, z));
                    there.into_iter().flatten().for_each(|&n| look(n as usize));
                }
            }
        }
    }

    fn take(&mut self, built: Built) {
        self.rocks = built
            .rocks
            .iter()
            .map(|placed| {
                let shape = &built.shapes[placed.shape];
                Rock {
                    natural: shape.clone(),
                    shape: Some(shape.clone()),
                    scale: placed.scale,
                    motion: Motion {
                        since: self.now,
                        centre: placed.position,
                        rotation: placed.rotation,
                        velocity: DVec3::ZERO,
                        spin: placed.spin,
                    },
                    simulated: false,
                    cell: IVec3::ZERO,
                }
            })
            .collect();
        self.natural = self.rocks.len();
        self.layout = Some(built.layout);
        self.start_again();
        let edits = std::mem::take(&mut self.edits);
        self.edit(&edits);
    }

    /// Makes the rocks what `edits` say: goes on from the ones made, or
    /// starts again from the rocks as they were when they are not among them.
    fn edit(&mut self, edits: &[RockEdit]) {
        if self.edits == edits {
            return;
        }
        let made = self.edits.len();
        let new = if edits.starts_with(&self.edits) {
            &edits[made..]
        } else {
            let touched: Vec<usize> = self.edits.iter().map(|edit| edit.rock as usize).collect();
            self.rocks.truncate(self.natural);
            for n in touched {
                self.make_whole(n);
            }
            self.start_again();
            edits
        };
        // A stroke is many edits of a few rocks: each is shaped once.
        let mut by_rock: Vec<(usize, Vec<RockEdit>)> = Vec::new();
        for edit in new {
            let n = edit.rock as usize;
            match by_rock.iter_mut().find(|(rock, _)| *rock == n) {
                Some((_, of)) => of.push(*edit),
                None => by_rock.push((n, vec![*edit])),
            }
        }
        for (n, edits) in by_rock {
            self.shape(n, &edits);
        }
        self.edits = edits.to_vec();
    }

    /// Gives rock `n` back what was dug of it.
    fn make_whole(&mut self, n: usize) {
        let now = self.now;
        let Some(rock) = self.rocks.get(n) else {
            return;
        };
        let part = Part::of(rock, self.motion(rock));
        let rock = &mut self.rocks[n];
        if rock.shape.is_some() {
            rock.motion = part.motion(&rock.natural, now);
        }
        rock.shape = Some(rock.natural.clone());
        rock.simulated = false;
    }

    /// Other rocks are at the numbers they had.
    fn start_again(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.sort_grid();
        self.changes.push(LooseId::EVERYTHING);
    }

    /// Rock `n`, as physics names it.
    fn id(&self, n: usize) -> LooseId {
        LooseId(u64::from(self.epoch) << 32 | n as u64)
    }

    /// The rock physics names `id`, if it is still there.
    fn named(&self, id: LooseId) -> Option<usize> {
        let n = (id.0 & u64::from(u32::MAX)) as usize;
        (id.0 >> 32 == u64::from(self.epoch) && n < self.rocks.len()).then_some(n)
    }

    /// The field is at `at` now. What physics has stays where it is.
    fn put(&mut self, at: Placement) {
        let was = std::mem::replace(&mut self.at, at);
        for n in 0..self.rocks.len() {
            if !self.rocks[n].simulated {
                continue;
            }
            let motion = &mut self.rocks[n].motion;
            let turn = at.rotation.inverse() * was.rotation;
            motion.centre = at.to_local(was.to_world(motion.centre));
            motion.rotation = (turn * motion.rotation).normalize();
            motion.velocity = turn * motion.velocity;
            motion.spin = turn * motion.spin;
            self.moved_in_grid(n);
        }
    }

    fn shape(&mut self, n: usize, edits: &[RockEdit]) {
        let Some(rock) = self.rocks.get(n) else {
            return;
        };
        let Some(shape) = &rock.shape else { return };
        let mut body = (*shape.body).clone();
        let mut changed = false;
        for edit in edits {
            let centre = DVec3::from(edit.centre.map(f64::from));
            let material = (edit.material != 0).then_some(edit.material);
            changed |= !body.ball(centre, edit.radius.into(), material).is_empty();
        }
        if !changed {
            return;
        }
        let mut pieces = body.split().into_iter();
        let largest = pieces.next().and_then(Shape::new).map(Arc::new);
        let whole = Part::of(rock, self.motion(rock));
        for piece in pieces.filter(|piece| piece.voxels() >= LEAST_PIECE) {
            let Some(shape) = Shape::new(piece).map(Arc::new) else {
                continue;
            };
            let motion = whole.motion(&shape, self.now);
            self.rocks.push(Rock {
                natural: shape.clone(),
                shape: Some(shape),
                scale: whole.scale,
                motion,
                simulated: false,
                cell: IVec3::ZERO,
            });
            self.put_in_grid(self.rocks.len() - 1);
        }
        let now = self.now;
        let rock = &mut self.rocks[n];
        if let Some(shape) = &largest {
            rock.motion = whole.motion(shape, now);
        }
        rock.shape = largest;
        rock.simulated = false;
        self.moved_in_grid(n);
        if let Some(shape) = &self.rocks[n].shape {
            self.reach = self.reach.max(shape.reach * self.rocks[n].scale);
        }
        self.changes.push(self.id(n));
        self.forget_pieces();
    }

    /// Only so many pieces are kept: the oldest become nothing.
    fn forget_pieces(&mut self) {
        let pieces: Vec<usize> = (self.natural..self.rocks.len())
            .filter(|&n| self.rocks[n].shape.is_some())
            .collect();
        let over = pieces.len().saturating_sub(MAX_PIECES);
        for &n in &pieces[..over] {
            self.rocks[n].shape = None;
            self.changes.push(self.id(n));
        }
    }
}

/// How a rock goes, for the parts it is cut into: they go on as they went in
/// it.
struct Part {
    /// Of the shape's frame, in the field's.
    origin: DVec3,
    centre: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    spin: DVec3,
    scale: f64,
}

impl Part {
    fn of(rock: &Rock, motion: Motion) -> Self {
        let middle = rock.shape.as_ref().map_or(DVec3::ZERO, |s| s.centre);
        Self {
            origin: motion.centre - motion.rotation * (middle * rock.scale),
            centre: motion.centre,
            rotation: motion.rotation,
            velocity: motion.velocity,
            spin: motion.spin,
            scale: rock.scale,
        }
    }

    fn motion(&self, shape: &Shape, now: f64) -> Motion {
        let centre = self.origin + self.rotation * (shape.centre * self.scale);
        Motion {
            since: now,
            centre,
            rotation: self.rotation,
            velocity: self.velocity + self.spin.cross(centre - self.centre),
            spin: self.spin,
        }
    }
}

impl Field {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            serial: NEXT.fetch_add(1, Ordering::Relaxed),
            state: Mutex::default(),
        }
    }

    /// The field of the component `entity`, once the scene has stepped with
    /// it.
    pub fn of(world: &World, entity: Entity) -> Option<Arc<Self>> {
        world
            .get::<AsteroidFieldRuntime>(entity)
            .map(|runtime| runtime.0.clone())
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether its rocks or their look are not what it says yet.
    pub fn settling(&self) -> bool {
        let state = self.state();
        #[cfg(feature = "gpu")]
        if state.look_settling {
            return true;
        }
        state.building.is_some()
    }

    /// The rocks and the pieces dug off them.
    pub fn len(&self) -> usize {
        let state = self.state();
        state.rocks.iter().filter(|r| r.shape.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_look(&self, look: GroundLook) {
        self.state().look = look;
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_look_settling(&self, settling: bool) {
        self.state().look_settling = settling;
    }

    /// Takes what `component` says now, placed at `at` with `object`.
    fn follow(
        &self,
        component: &AsteroidFieldComponent,
        layout: Layout,
        object: Entity,
        at: Placement,
    ) {
        let state = &mut *self.state();
        let forces = (component.falls, component.drag.max(0.0));
        if state.at != at {
            state.put(at);
        }
        if (state.falls, state.drag) != forces {
            (state.falls, state.drag) = forces;
            state.changes.push(LooseId::EVERYTHING);
        }
        state.object = Some(object);
        let wanted = state.building.as_ref().map(|(layout, _)| layout);
        if wanted.or(state.layout.as_ref()) == Some(&layout) {
            // The edits of rocks still being built are made on them.
            match state.building {
                Some(_) => state.edits.clone_from(&component.edits),
                None => state.edit(&component.edits),
            }
            return;
        }
        state.edits.clone_from(&component.edits);
        let (reply, built) = mpsc::channel();
        state.building = Some((layout.clone(), built));
        let job = helio_tasks::JobSpec::new("Asteroid field").owner("voxel");
        helio_tasks::submit(job, move |_| {
            let shapes: Vec<Arc<Shape>> = layout.recipes().iter().filter_map(shape_of).collect();
            let rocks = layout.rocks();
            // A recipe's rock always has voxels (`Layout`'s sizes).
            if shapes.len() == layout.shapes as usize {
                let _ = reply.send(Built {
                    layout,
                    shapes,
                    rocks,
                });
            }
        });
    }

    /// Takes the rocks that were built. Whether any were.
    fn receive(&self) -> bool {
        let state = &mut *self.state();
        let Some((layout, built)) = &state.building else {
            return false;
        };
        match built.try_recv() {
            Ok(built) => {
                state.building = None;
                state.take(built);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                tracing::error!("an asteroid field's rocks could not be built");
                state.layout = Some(layout.clone());
                state.building = None;
                false
            }
        }
    }

    /// The game went on by `seconds`.
    pub(super) fn advance(&self, seconds: f32) {
        self.state().advance(seconds.into());
    }

    /// Makes those of `edits` that are of pieces, which a level does not save,
    /// at once, and leaves those of the field's own rocks.
    pub(super) fn edit_pieces(&self, edits: &mut Vec<RockEdit>) {
        let state = &mut *self.state();
        edits.retain(|edit| {
            let own = (edit.rock as usize) < state.natural;
            if !own {
                state.shape(edit.rock as usize, &[*edit]);
            }
            own
        });
    }

    /// What a ball at `centre` of the world does to the rocks it meets.
    pub fn edits_at(&self, centre: DVec3, radius: f64, material: u8) -> Vec<RockEdit> {
        let state = self.state();
        let mut edits = Vec::new();
        let ball = Region::around(state.at.to_local(centre), DVec3::splat(radius));
        state.meeting(&ball, |n| {
            let Some((at, shape, scale)) = state.placed(n) else {
                return;
            };
            let (centre, radius) = (at.to_local(centre) / scale, radius / scale);
            if meets(&shape.body, centre, radius) {
                edits.push(RockEdit {
                    rock: n as u32,
                    centre: centre.as_vec3().to_array(),
                    radius: radius as f32,
                    material,
                });
            }
        });
        edits.sort_by_key(|edit| edit.rock);
        edits
    }

    /// The rock at a point of the world.
    pub fn at(&self, point: DVec3) -> Option<RockAt> {
        let state = self.state();
        let mut found = None;
        let local = state.at.to_local(point);
        state.meeting(&Region::around(local, DVec3::ZERO), |n| {
            let Some((at, shape, scale)) = state.placed(n) else {
                return;
            };
            let voxel = (at.to_local(point) / scale / shape.body.voxel()).floor();
            if let Some(material) = shape.body.material(voxel.as_ivec3()) {
                found = Some(RockAt {
                    rock: n as u32,
                    material,
                });
            }
        });
        found
    }

    /// The first rock a ray of the world meets within `reach` metres, and how
    /// far; `way` is of unit length.
    pub fn raycast(&self, from: DVec3, way: DVec3, reach: f64) -> Option<(f64, RockAt)> {
        let state = self.state();
        let mut near: Vec<(f64, usize)> = (0..state.rocks.len())
            .filter_map(|n| {
                let (at, shape, scale) = state.placed(n)?;
                let to = at.to_world(shape.centre * scale) - from;
                let (along, size) = (to.dot(way), shape.reach * scale);
                let aside = (to.length_squared() - along * along).max(0.0);
                let half = (size * size - aside).max(0.0).sqrt();
                let enters = (along - half).max(0.0);
                (aside <= size * size && along + half >= 0.0 && enters <= reach)
                    .then_some((enters, n))
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut first: Option<(f64, RockAt)> = None;
        for (enters, n) in near {
            if first.is_some_and(|(distance, _)| distance <= enters) {
                break;
            }
            let Some((at, shape, scale)) = state.placed(n) else {
                continue;
            };
            let hit = shape.body.raycast(
                at.to_local(from) / scale,
                at.rotation.inverse() * way,
                first.map_or(reach, |(distance, _)| distance) / scale,
            );
            if let Some(hit) = hit {
                let rock = RockAt {
                    rock: n as u32,
                    material: hit.material,
                };
                first = Some((hit.distance * scale, rock));
            }
        }
        first
    }

    /// Adds its rocks to `frame`, in the authored space `space`.
    #[cfg(feature = "gpu")]
    fn publish(&self, frame: &mut BodiesFrame, space: u32) {
        let state = self.state();
        let look = frame.looks.len() as u32;
        frame.looks.push(BodyLook {
            appearance: state.look.appearance.clone(),
            textures: state.look.textures.clone(),
        });
        let rocks = (0..state.rocks.len()).filter_map(|n| {
            let (at, shape, scale) = state.placed(n)?;
            Some(BodyInstance {
                id: u64::from(self.serial) << 32 | n as u64,
                shape: shape.body.clone(),
                look,
                position: at.position,
                rotation: at.rotation,
                scale,
                space,
            })
        });
        frame.bodies.extend(rocks);
    }
}

/// Whether a ball reaches a voxel of `body`'s box: a dig beside a rock is no
/// edit of it.
fn meets(body: &VoxelBody, centre: DVec3, radius: f64) -> bool {
    body.bounds()
        .is_some_and(|[lo, hi]| centre.distance(centre.clamp(lo, hi)) <= radius)
}

impl LooseSource for Field {
    fn near(&self, region: &Region, out: &mut Vec<LooseId>) {
        let state = self.state();
        let local = state.at.around(region);
        state.meeting(&local, |n| out.push(state.id(n)));
    }

    fn body(&self, id: LooseId) -> Option<LooseBody> {
        let state = self.state();
        let n = state.named(id)?;
        let (at, shape, scale) = state.placed(n)?;
        let (turn, motion) = (state.at.rotation, state.motion(&state.rocks[n]));
        // Density stays: mass goes by the cube of the size, inertia by its
        // fifth power.
        let (volume, spread) = (scale.powi(3), scale.powi(5));
        let (falls, drag) = (state.falls, state.drag);
        let (velocity, spin) = (turn * motion.velocity, turn * motion.spin);
        let (shape, voxel) = (shape.clone(), shape.body.voxel() * scale);
        // Its cells may take a while to list: nobody waits for them.
        drop(state);
        Some(LooseBody {
            at,
            velocity: velocity.as_vec3(),
            spin: spin.as_vec3(),
            gravity: if falls { 1.0 } else { 0.0 },
            // They go on turning.
            damping: [drag, 0.0],
            weight: Weight {
                mass: (shape.mass * volume) as f32,
                centre: (shape.centre * scale).as_vec3(),
                inertia: (shape.inertia * spread).as_mat3(),
            },
            cells: shape.cells(),
            cell: voxel as f32,
        })
    }

    fn changes(&self, cursor: u64, out: &mut Vec<LooseId>) -> u64 {
        self.state().changes.since(cursor, out)
    }

    fn moved(&self, bodies: &[LooseMoved]) {
        let state = &mut *self.state();
        let (field, now) = (state.at, state.now);
        for moved in bodies {
            let Some(n) = state.named(moved.id) else {
                continue;
            };
            let rock = &mut state.rocks[n];
            let Some(shape) = &rock.shape else { continue };
            let at = field.sees(&moved.at);
            let back = field.rotation.inverse();
            rock.motion = Motion {
                since: now,
                centre: at.to_world(shape.centre * rock.scale),
                rotation: at.rotation,
                velocity: back * moved.velocity.as_dvec3(),
                spin: back * moved.spin.as_dvec3(),
            };
            rock.simulated = !moved.left;
            state.moved_in_grid(n);
        }
    }
}

/// The scene's fields.
pub(crate) fn fields(world: &World) -> Vec<(Entity, Arc<Field>)> {
    world
        .query::<&AsteroidFieldRuntime>()
        .map(|(entity, runtime)| (entity, runtime.0.clone()))
        .collect()
}

/// Takes the rocks that were built. Whether any were.
pub(crate) fn receive(world: &World) -> bool {
    let fields = fields(world);
    fields.iter().filter(|(_, field)| field.receive()).count() > 0
}

/// Gives every enabled field a runtime and tells it what it says; drops those
/// of fields that are gone or disabled.
pub(crate) fn want(world: &mut World) {
    let enabled: Vec<_> =
        pulsar_scene_model::attachments::enabled_components::<AsteroidFieldComponent>(world)
            .filter(|(_, _, field)| field.enabled)
            .filter_map(|(entity, object, field)| {
                // Without a place, the object is on its way out.
                let (at, scale) = crate::world::owner_transform(world, entity).ok()?;
                let at = Placement {
                    position: at.position,
                    rotation: at.rotation,
                };
                Some((entity, object, field.clone(), at, scale))
            })
            .collect();
    let gone: Vec<Entity> = fields(world)
        .into_iter()
        .map(|(entity, _)| entity)
        .filter(|entity| !enabled.iter().any(|(field, ..)| field == entity))
        .collect();
    for entity in gone {
        world.remove::<AsteroidFieldRuntime>(entity);
    }
    for (entity, object, component, at, scale) in enabled {
        let field = Field::of(world, entity).unwrap_or_else(|| {
            let field = Arc::new(Field::new());
            world.insert(entity, AsteroidFieldRuntime(field.clone()));
            field
        });
        field.follow(&component, component.layout(scale), object, at);
    }
}

/// The rocks turn while the game runs: the fields' system.
pub fn run(ctx: &mut SystemContext<'_>) {
    for (_, field) in fields(ctx.world) {
        field.advance(ctx.delta_seconds);
    }
}

/// The fields' rocks for physics ([`pulsar_solids::loose`]).
pub fn loose(world: &World, out: &mut Vec<PlacedLoose>) {
    for (component, field) in fields(world) {
        let Some(object) = field.state().object else {
            continue;
        };
        out.push(PlacedLoose {
            component,
            object,
            source: field,
        });
    }
}

/// The scene's rocks as the frame payload under
/// `helio_pass_voxel_planet::bodies::VOXEL_BODIES`. None when it has none.
#[cfg(feature = "gpu")]
pub fn publish_payload(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
    let mut frame = BodiesFrame::default();
    for (entity, field) in fields(world) {
        let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
        if pulsar_scene_model::shown::is_shown(world, owner) {
            field.publish(
                &mut frame,
                pulsar_scene_model::frames::space_of(world, owner),
            );
        }
    }
    let any = !frame.bodies.is_empty();
    any.then(|| Arc::new(frame) as Arc<dyn std::any::Any + Send + Sync>)
}

/// Whether any field's rocks or look are still being made.
pub fn settling(world: &World) -> bool {
    fields(world).iter().any(|(_, field)| field.settling())
}
