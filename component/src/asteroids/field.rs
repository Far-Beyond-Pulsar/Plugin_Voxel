//! A field's rocks as the scene has them now: a runtime SceneDB keeps on the
//! component's entity while it is enabled (never saved; a copy of the scene
//! has its own).
//!
//! The rocks are [`Bodies`]: one nothing is near only turns, one that physics
//! took in is where physics left it. Shapes are built on a job; until they are
//! there the field shows the rocks it had.

use std::sync::{Arc, Mutex, MutexGuard, Weak, mpsc};

use glam::DVec3;
use helio_voxel_world::body::VoxelBody;
use helio_voxel_world::body::rock::RockRecipe;
#[cfg(feature = "gpu")]
use helio_voxel_world::frame::BodiesFrame;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::loose::{LooseBody, LooseId, LooseMoved, LooseSource, PlacedLoose};
use pulsar_solids::{Met, Placement, Ray, Region};
use pulsar_world_registry::SystemContext;

use super::journal::{Difference, RockEdits, new_author};
use super::layout::{Layout, Placed};
use super::turning::AGAIN;
use super::{AsteroidFieldComponent, RockEdit};
use crate::bodies::{Bodies, Body, Motion, Shape, meets};
#[cfg(feature = "gpu")]
use crate::runtime::GroundLook;

/// The most pieces dug off a field's rocks it keeps: past it the oldest go.
const MAX_PIECES: usize = 256;
/// A piece of fewer voxels is dust.
const LEAST_PIECE: u64 = 8;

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
    /// The rocks, then the pieces dug off them.
    bodies: Bodies,
    /// The rocks' shapes as the field made them.
    natural: Vec<Arc<Shape>>,
    edits: RockEdits,
    /// The rock each piece was dug off, wherever it is by now.
    pieces: Vec<usize>,
    /// Who digs here, and how often they have.
    writer: Option<(u32, u32)>,
    /// Since when the rocks turn, in the bodies' time; `None`: since they
    /// were built.
    began: Option<f64>,
    /// For how long they turned when that was said last, and what players were
    /// told ([`super::turning`]).
    said: Option<f64>,
    told: Option<f64>,
    #[cfg(feature = "gpu")]
    look: GroundLook,
    #[cfg(feature = "gpu")]
    look_settling: bool,
}

/// The rocks of one component.
#[derive(Default)]
pub struct Field(Mutex<State>);

/// A component's field, on its entity.
pub struct AsteroidFieldRuntime(Arc<Field>);

impl State {
    fn take(&mut self, built: Built) {
        let shape = |placed: &Placed| built.shapes[placed.shape].clone();
        self.natural = built.rocks.iter().map(shape).collect();
        let since = *self.began.get_or_insert(self.bodies.now);
        let rocks = built.rocks.iter().map(|placed| {
            let motion = Motion {
                since,
                centre: placed.position,
                rotation: placed.rotation,
                velocity: DVec3::ZERO,
                spin: placed.spin,
            };
            Body::new(shape(placed), placed.scale, motion).anchored()
        });
        self.bodies.replace(rocks.collect());
        self.pieces.clear();
        self.layout = Some(built.layout);
        let edits = std::mem::take(&mut self.edits);
        self.edit(&edits);
    }

    /// Makes the rocks what `edits` say. Those whose edits are the same stay as
    /// they are, and one with others in between starts again from the rock as
    /// it was.
    fn edit(&mut self, edits: &RockEdits) {
        for Difference { rock, anew, edits } in edits.differences(&self.edits) {
            let n = rock as usize;
            let Some(natural) = self.natural.get(n) else {
                continue;
            };
            if anew {
                self.bodies.reshape(n, natural.clone());
                self.forget_pieces_of(n);
            }
            // A stroke is many edits of a few rocks: each is shaped once.
            self.shape(n, &edits);
        }
        self.edits = edits.clone();
    }

    fn forget_pieces_of(&mut self, rock: usize) {
        let first = self.natural.len();
        for n in (first..)
            .zip(&self.pieces)
            .filter(|(_, of)| **of == rock)
            .map(|(n, _)| n)
        {
            if self.bodies.list()[n].shape.is_some() {
                self.bodies.remove(n);
            }
        }
    }

    fn shape(&mut self, n: usize, edits: &[RockEdit]) {
        let new = self.bodies.cut(n, LEAST_PIECE, |body| {
            let mut changed = false;
            for edit in edits {
                let centre = DVec3::from(edit.centre.map(f64::from));
                let material = (edit.material != 0).then_some(edit.material);
                changed |= !body.ball(centre, edit.radius.into(), material).is_empty();
            }
            changed
        });
        let first = self.natural.len();
        let rock = n.checked_sub(first).map_or(n, |piece| self.pieces[piece]);
        let new = new.into_iter().flatten().map(|_| rock);
        self.pieces.extend(new);
        // Only so many pieces are kept: the oldest become nothing.
        let list = self.bodies.list().iter().enumerate();
        let pieces: Vec<usize> = list
            .skip(first)
            .filter(|(_, piece)| piece.shape.is_some())
            .map(|(n, _)| n)
            .collect();
        let over = pieces.len().saturating_sub(MAX_PIECES);
        for &n in &pieces[..over] {
            self.bodies.remove(n);
        }
    }
}

impl Field {
    /// The field of the component `entity`, once the scene has stepped with
    /// it.
    pub fn of(world: &World, entity: Entity) -> Option<Arc<Self>> {
        world
            .get::<AsteroidFieldRuntime>(entity)
            .map(|runtime| runtime.0.clone())
    }

    /// [`Self::of`], made when the scene has not stepped yet.
    pub(crate) fn on(world: &mut World, entity: Entity) -> Arc<Self> {
        Self::of(world, entity).unwrap_or_else(|| {
            let field = Arc::new(Self::default());
            world.insert(entity, AsteroidFieldRuntime(field.clone()));
            field
        })
    }

    /// For how long its rocks turn, once they are built.
    pub(crate) fn age(&self) -> Option<f64> {
        let state = self.state();
        state.layout.as_ref()?;
        Some(state.bodies.now - state.began?)
    }

    /// Its rocks have been turning for `age` seconds.
    pub(crate) fn turn_since(&self, age: f64) {
        let state = &mut *self.state();
        if state.layout.is_some()
            && let Some(began) = state.began
        {
            let late = age - (state.bodies.now - began);
            state.bodies.advance(late);
        } else {
            state.began = Some(state.bodies.now - age);
        }
    }

    /// Whether how long they turn was not said, or not lately.
    pub(super) fn is_time_to_say(&self) -> bool {
        let Some(age) = self.age() else {
            return false;
        };
        let said = self.state().said;
        said.is_none_or(|said| !(said..said + AGAIN).contains(&age))
    }

    /// What is said of how long they turn: what is so `now`, or what was said
    /// last.
    pub(super) fn say(&self, now: bool) -> Option<f64> {
        let age = self.age()?;
        let said = &mut self.state().said;
        if now {
            *said = Some(age);
        }
        *said
    }

    /// Players are told `age`. Whether that is news to them.
    pub(super) fn tell(&self, age: f64) -> bool {
        self.state().told.replace(age) != Some(age)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0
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
        self.state().bodies.len()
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
        let gravity = if component.falls { 1.0 } else { 0.0 };
        state.bodies.put(at);
        state.bodies.set_forces(gravity, component.drag.max(0.0));
        state.bodies.object = Some(object);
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
        self.state().bodies.advance(seconds.into());
    }

    /// Makes those of `edits` that are of pieces, which a level does not save,
    /// at once, and leaves those of the field's own rocks.
    pub(super) fn edit_pieces(&self, edits: &mut Vec<RockEdit>) {
        let state = &mut *self.state();
        edits.retain(|edit| {
            let own = (edit.rock as usize) < state.natural.len();
            if !own {
                state.shape(edit.rock as usize, &[*edit]);
            }
            own
        });
    }

    /// Adds `edits`, made here, after all others of `journal`.
    pub(super) fn write(&self, journal: &mut RockEdits, edits: Vec<RockEdit>) {
        let state = &mut *self.state();
        // Of a journal that has less than was written here, the rest may be
        // elsewhere, under the numbers that would be next.
        let goes_on = |(author, count): &(u32, u32)| journal.heads().of(*author) == *count;
        let author = state.writer.filter(goes_on).map(|(author, _)| author);
        let author = author.unwrap_or_else(|| new_author(journal.heads(), crate::draw));
        journal.write(author, edits);
        state.writer = Some((author, journal.heads().of(author)));
    }

    /// What a ball at `centre` of the world does to the rocks it meets.
    pub fn edits_at(&self, centre: DVec3, radius: f64, material: u8) -> Vec<RockEdit> {
        let bodies = &self.state().bodies;
        let mut edits = Vec::new();
        let ball = Region::around(bodies.at().to_local(centre), DVec3::splat(radius));
        bodies.meeting(&ball, |n| {
            let Some((at, shape, scale)) = bodies.placed(n) else {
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
        let bodies = &self.state().bodies;
        let mut found = None;
        let local = bodies.at().to_local(point);
        bodies.meeting(&Region::around(local, DVec3::ZERO), |n| {
            let Some((at, shape, scale)) = bodies.placed(n) else {
                return;
            };
            if let Some(material) = shape.body.material_at(at.to_local(point) / scale) {
                found = Some(RockAt {
                    rock: n as u32,
                    material,
                });
            }
        });
        found
    }

    /// The first rock a line of the world meets, and how far along it.
    pub fn first_rock(&self, ray: &Ray) -> Option<(f64, RockAt)> {
        let met = self.state().bodies.raycast(ray)?;
        let (rock, material) = (met.body as u32, met.material);
        Some((met.at.distance, RockAt { rock, material }))
    }

    /// Adds its rocks to `frame`, in the authored space `space`.
    #[cfg(feature = "gpu")]
    pub(crate) fn publish(&self, frame: &mut BodiesFrame, space: u32) {
        let state = self.state();
        state.bodies.publish(frame, state.look.clone(), space);
    }
}

impl LooseSource for Field {
    fn near(&self, region: &Region, out: &mut Vec<LooseId>) {
        self.state().bodies.near(region, out);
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
        self.state().bodies.moved(bodies);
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
        let field = Field::on(world, entity);
        field.follow(&component, component.layout(scale), object, at);
    }
}

/// The rocks turn while the game runs: the fields' system.
pub fn run(ctx: &mut SystemContext<'_>) {
    for (_, field) in fields(ctx.world) {
        field.advance(ctx.delta_seconds);
    }
}

/// The fields' rocks for physics.
pub(crate) fn sources(world: &World, out: &mut Vec<PlacedLoose>) {
    for (component, field) in fields(world) {
        let Some(object) = field.state().bodies.object else {
            continue;
        };
        out.push(PlacedLoose {
            component,
            object,
            source: field,
        });
    }
}

/// Whether any field's rocks or look are still being made.
pub fn settling(world: &World) -> bool {
    fields(world).iter().any(|(_, field)| field.settling())
}
