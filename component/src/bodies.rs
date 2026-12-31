//! Voxel bodies that are no objects: the rocks of an asteroid field
//! ([`crate::asteroids::field`]), the pieces that fell off a terrain
//! ([`crate::falling`]).
//!
//! [`Bodies`] keeps where each of one component's is, in the component's
//! frame. One that nothing is near goes as its [`Motion`] says, which costs
//! nothing until it is asked for. One that physics took in is where physics
//! left it, and goes on from there when it is let go. It answers physics
//! ([`pulsar_solids::loose`]) and gives the renderer what to draw
//! ([`publish_payload`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use glam::{DMat3, DQuat, DVec3, IVec3};
use helio_voxel_world::body::VoxelBody;
use helio_voxel_world::body::tree::BodyChunk;
#[cfg(feature = "gpu")]
use helio_voxel_world::frame::{BodiesFrame, BodyInstance, BodyLook};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::loose::{LooseBody, LooseId, LooseMoved, PlacedLoose, Skin, SolidCells, Weight};
use pulsar_solids::{ChangeLog, Everything, Met, Placement, Ray, Region};

use crate::materials::density;
#[cfg(feature = "gpu")]
use crate::runtime::GroundLook;

/// A shape, and what is worked out from it once.
pub(crate) struct Shape {
    pub body: Arc<VoxelBody>,
    /// Its middle (of mass), metres in the shape's frame, its mass and its
    /// inertia about the middle.
    pub centre: DVec3,
    mass: f64,
    inertia: DMat3,
    pub voxels: u64,
    /// The farthest it reaches from its middle, metres.
    pub reach: f64,
    /// What physics has of it, and what each part of its skin was made from.
    cells: OnceLock<(Arc<SolidCells>, Vec<SkinPart>)>,
    /// Of the shape it was cut from: the parts that are the same.
    known: HashMap<SkinPart, Arc<Skin>>,
}

/// A chunk of a shape: the same content at the same place has the same skin.
type SkinPart = (IVec3, BodyChunk);

impl Shape {
    /// None when nothing is left of it.
    pub fn new(body: VoxelBody) -> Option<Self> {
        Self::cut_from(body, None)
    }

    /// [`Self::new`] of what is left of `whole`.
    pub fn cut_from(body: VoxelBody, whole: Option<&Self>) -> Option<Self> {
        let weight = body.mass(|material| density(material.into()))?;
        let [lo, hi] = body.bounds()?;
        let far = (lo - weight.centre).abs().max((hi - weight.centre).abs());
        Some(Self {
            voxels: body.voxels(),
            body: Arc::new(body),
            centre: weight.centre,
            mass: weight.mass,
            inertia: weight.inertia,
            reach: far.length(),
            cells: OnceLock::new(),
            known: whole.map(Self::parts).unwrap_or_default(),
        })
    }

    pub fn cells(&self) -> Arc<SolidCells> {
        let (cells, _) = self.cells.get_or_init(|| {
            let parts: Vec<SkinPart> = if self.body.is_smooth() {
                let keys = self.body.chunks(0);
                keys.filter_map(|key| Some((key, self.body.chunk(0, key)?)))
                    .collect()
            } else {
                Vec::new()
            };
            let new: Vec<IVec3> = parts
                .iter()
                .filter(|part| !self.known.contains_key(part))
                .map(|(key, _)| *key)
                .collect();
            let mut made = self.body.skin(&new).into_iter();
            let skin = parts.iter().map(|part| {
                let known = self.known.get(part).cloned();
                known.unwrap_or_else(|| {
                    let (vertices, triangles) = made.next().unwrap_or_default();
                    Arc::new(Skin {
                        vertices,
                        triangles,
                    })
                })
            });
            let cells = SolidCells {
                skin: skin.collect(),
                cells: self.body.shell(),
            };
            (Arc::new(cells), parts)
        });
        cells.clone()
    }

    /// The parts of its skin that were made.
    fn parts(&self) -> HashMap<SkinPart, Arc<Skin>> {
        let Some((cells, parts)) = self.cells.get() else {
            return self.known.clone();
        };
        parts
            .iter()
            .cloned()
            .zip(cells.skin.iter().cloned())
            .collect()
    }
}

/// How a body goes from the time `since` on, in its component's frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Motion {
    pub since: f64,
    /// Of its middle.
    pub centre: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub spin: DVec3,
}

/// A body slower than this that is let go of is still, metres a second: a
/// field does not drift apart.
const STILL: f64 = 0.05;

impl Motion {
    /// The same motion told from `now` on, for a body that loses `drag` of its
    /// speed in a second.
    pub fn at(&self, now: f64, drag: f64) -> Self {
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

    /// The motion of a shape whose frame is at `origin`, at rest.
    pub fn still(shape: &Shape, origin: &Placement, now: f64) -> Self {
        Self {
            since: now,
            centre: origin.to_world(shape.centre),
            rotation: origin.rotation,
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
        }
    }
}

pub(crate) struct Body {
    /// None once nothing is left of it.
    pub shape: Option<Arc<Shape>>,
    pub scale: f64,
    /// Of its middle, or of `pivot`.
    motion: Motion,
    /// A point of its shape's frame that it turns about instead of its middle,
    /// wherever that comes to be when it is cut: so the frame goes as it did,
    /// and where the body is does not depend on when it was cut.
    pivot: Option<DVec3>,
    /// Physics has it: it is where that left it.
    pub simulated: bool,
    /// Where it is in [`Bodies::grid`].
    cell: IVec3,
}

impl Body {
    pub fn new(shape: Arc<Shape>, scale: f64, motion: Motion) -> Self {
        Self {
            shape: Some(shape),
            scale,
            motion,
            pivot: None,
            simulated: false,
            cell: IVec3::ZERO,
        }
    }

    /// Its frame goes on as it does now, whatever is cut out of it, until
    /// physics takes it in.
    pub fn anchored(mut self) -> Self {
        self.pivot = self.shape.as_ref().map(|shape| shape.centre);
        self
    }

    /// The farthest it reaches from its place in [`Bodies::grid`].
    fn reach(&self) -> f64 {
        self.shape.as_ref().map_or(0.0, |shape| {
            let arm = self.pivot.map_or(0.0, |pivot| pivot.distance(shape.centre));
            (shape.reach + arm) * self.scale
        })
    }
}

/// One component's bodies.
pub(crate) struct Bodies {
    /// Names them to the renderer.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    serial: u32,
    list: Vec<Body>,
    /// Which set of bodies these are: physics may still speak of the last.
    epoch: u32,
    /// Seconds the game has run.
    pub now: f64,
    at: Placement,
    /// The share of gravity they feel, and of their speed that they lose in a
    /// second.
    forces: (f32, f32),
    pub object: Option<Entity>,
    /// The bodies by where their middle is, in cells of `side` metres.
    grid: HashMap<IVec3, Vec<u32>>,
    side: f64,
    reach: f64,
    changes: ChangeLog<LooseId>,
}

impl Default for Bodies {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            serial: NEXT.fetch_add(1, Ordering::Relaxed),
            list: Vec::new(),
            epoch: 0,
            now: 0.0,
            at: Placement::IDENTITY,
            forces: (0.0, 0.0),
            object: None,
            grid: HashMap::new(),
            side: 16.0,
            reach: 0.0,
            changes: ChangeLog::default(),
        }
    }
}

impl Bodies {
    /// Every body, those of which nothing is left too.
    pub fn list(&self) -> &[Body] {
        &self.list
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.list.iter().filter(|b| b.shape.is_some()).count()
    }

    pub fn at(&self) -> Placement {
        self.at
    }

    /// Where body `n`'s shape's frame is in the component's.
    pub fn origin(&self, n: usize) -> Option<Placement> {
        let body = self.list.get(n)?;
        let shape = body.shape.as_ref()?;
        let Motion {
            centre, rotation, ..
        } = self.motion(body);
        Some(Placement {
            position: centre - rotation * (shape.centre * body.scale),
            rotation,
        })
    }

    /// Where body `n`'s shape's frame is in the world, its shape and its size.
    pub fn placed(&self, n: usize) -> Option<(Placement, &Arc<Shape>, f64)> {
        let origin = self.origin(n)?;
        let body = &self.list[n];
        Some((self.at.then(&origin), body.shape.as_ref()?, body.scale))
    }

    /// How `body`'s middle goes.
    pub fn motion(&self, body: &Body) -> Motion {
        if body.simulated {
            return body.motion;
        }
        let mut motion = body.motion.at(self.now, self.forces.1.into());
        if let (Some(pivot), Some(shape)) = (body.pivot, &body.shape) {
            let arm = motion.rotation * ((shape.centre - pivot) * body.scale);
            motion.centre += arm;
            motion.velocity += motion.spin.cross(arm);
        }
        motion
    }

    /// The game went on by `seconds`: bodies that drift are where they are
    /// now.
    pub fn advance(&mut self, seconds: f64) {
        self.now += seconds;
        for n in 0..self.list.len() {
            let body = &self.list[n];
            if body.simulated || body.motion.velocity == DVec3::ZERO {
                continue;
            }
            let mut motion = self.motion(body);
            if motion.velocity.length() < STILL {
                motion.velocity = DVec3::ZERO;
            }
            self.list[n].motion = motion;
            self.moved_in_grid(n);
        }
    }

    /// Body `n` fell for `seconds` with the pull there, and is `scale` of its
    /// size now.
    pub fn drop_by(&mut self, n: usize, seconds: f64, pull: impl Fn(DVec3) -> DVec3, scale: f64) {
        let body = &mut self.list[n];
        let gained = pull(body.motion.centre) * seconds;
        body.motion.centre += (body.motion.velocity + gained * 0.5) * seconds;
        body.motion.velocity += gained;
        body.scale = scale;
    }

    fn cell(&self, centre: DVec3) -> IVec3 {
        (centre / self.side).floor().as_ivec3()
    }

    fn put_in_grid(&mut self, n: usize) {
        let cell = self.cell(self.grid_place(n));
        self.list[n].cell = cell;
        self.grid.entry(cell).or_default().push(n as u32);
        self.reach = self.reach.max(self.list[n].reach());
    }

    /// The point of body `n` that says which cell it is in: one that stays
    /// where it is while the body only turns.
    fn grid_place(&self, n: usize) -> DVec3 {
        let body = &self.list[n];
        match body.pivot {
            Some(_) if !body.simulated => body.motion.centre,
            _ => self.motion(body).centre,
        }
    }

    /// Body `n` may be in another cell now.
    fn moved_in_grid(&mut self, n: usize) {
        let (was, is) = (self.list[n].cell, self.cell(self.grid_place(n)));
        if was == is {
            self.reach = self.reach.max(self.list[n].reach());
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
        self.reach = self.list.iter().map(Body::reach).fold(0.0, f64::max);
        self.side = (self.reach * 2.0).max(16.0);
        for n in 0..self.list.len() {
            self.put_in_grid(n);
        }
    }

    /// The bodies whose reach meets a box of the component's frame.
    pub fn meeting(&self, region: &Region, mut each: impl FnMut(usize)) {
        let mut look = |n: usize| {
            let body = &self.list[n];
            let Some(shape) = &body.shape else { return };
            let centre = self.motion(body).centre;
            let nearest = centre.clamp(region.min, region.max);
            if centre.distance(nearest) <= shape.reach * body.scale {
                each(n);
            }
        };
        let (least, most) = (region.min - self.reach, region.max + self.reach);
        // Counted before they are cells: a region may have no end.
        let cells = ((most - least) / self.side + 1.0).element_product();
        if !cells.is_finite() || cells > self.grid.len() as f64 {
            (0..self.list.len()).for_each(look);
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

    /// Other bodies are at the numbers these had.
    pub fn replace(&mut self, list: Vec<Body>) {
        self.list = list;
        self.start_again();
    }

    /// Keeps the first `count`, as they were before something was done to
    /// them.
    pub fn keep_first(&mut self, count: usize) {
        self.list.truncate(count);
        self.start_again();
    }

    fn start_again(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.sort_grid();
        self.changes.push(LooseId::EVERYTHING);
    }

    /// Adds a body; its number.
    pub fn add(&mut self, body: Body) -> usize {
        self.list.push(body);
        self.put_in_grid(self.list.len() - 1);
        self.list.len() - 1
    }

    /// Nothing is left of body `n`.
    pub fn remove(&mut self, n: usize) {
        self.list[n].shape = None;
        self.list[n].simulated = false;
        self.changes.push(self.id(n));
    }

    /// Body `n`, as physics names it.
    pub fn id(&self, n: usize) -> LooseId {
        LooseId(u64::from(self.epoch) << 32 | n as u64)
    }

    /// The body physics names `id`, if it is still there.
    pub fn named(&self, id: LooseId) -> Option<usize> {
        let n = (id.0 & u64::from(u32::MAX)) as usize;
        (id.0 >> 32 == u64::from(self.epoch) && n < self.list.len()).then_some(n)
    }

    /// The component is at `at` now. What physics has stays where it is.
    pub fn put(&mut self, at: Placement) {
        if self.at == at {
            return;
        }
        let was = std::mem::replace(&mut self.at, at);
        for n in 0..self.list.len() {
            if !self.list[n].simulated {
                continue;
            }
            let motion = &mut self.list[n].motion;
            let turn = at.rotation.inverse() * was.rotation;
            motion.centre = at.to_local(was.to_world(motion.centre));
            motion.rotation = (turn * motion.rotation).normalize();
            motion.velocity = turn * motion.velocity;
            motion.spin = turn * motion.spin;
            self.moved_in_grid(n);
        }
    }

    /// What moves them from now on: the share of gravity they feel and of
    /// their speed that they lose in a second.
    pub fn set_forces(&mut self, gravity: f32, drag: f32) {
        if self.forces != (gravity, drag) {
            self.forces = (gravity, drag);
            self.changes.push(LooseId::EVERYTHING);
        }
    }

    /// Body `n` has the shape `shape` where it had another of the same frame.
    pub fn reshape(&mut self, n: usize, shape: Arc<Shape>) {
        let now = self.now;
        let Some(body) = self.list.get(n) else {
            return;
        };
        let part = Part::of(body, self.motion(body));
        let body = &mut self.list[n];
        if body.shape.is_some() && body.pivot.is_none() {
            body.motion = part.motion(&shape, now);
        }
        body.shape = Some(shape);
        body.simulated = false;
        self.moved_in_grid(n);
        self.changes.push(self.id(n));
    }

    /// Changes the voxels of body `n` with `edit`, which says whether any did.
    /// What came apart are bodies of their own, `least` voxels each or more,
    /// that go on as they went in it; the largest stays `n`. Their numbers;
    /// None when nothing changed.
    pub fn cut(
        &mut self,
        n: usize,
        least: u64,
        edit: impl FnOnce(&mut VoxelBody) -> bool,
    ) -> Option<std::ops::Range<usize>> {
        let shape = &self.list.get(n)?.shape.clone()?;
        let mut body = (*shape.body).clone();
        if !edit(&mut body) {
            return None;
        }
        let whole = Part::of(&self.list[n], self.motion(&self.list[n]));
        let mut pieces = body.split().into_iter();
        let cut = |body| Shape::cut_from(body, Some(shape)).map(Arc::new);
        let largest = pieces.next().and_then(cut);
        let first = self.list.len();
        for piece in pieces.filter(|piece| piece.voxels() >= least) {
            if let Some(shape) = cut(piece) {
                let motion = whole.motion(&shape, self.now);
                self.add(Body::new(shape, whole.scale, motion));
            }
        }
        match largest {
            Some(shape) => self.reshape(n, shape),
            None => self.remove(n),
        }
        Some(first..self.list.len())
    }

    /// The first body a line of the world meets, and where.
    pub fn raycast(&self, ray: &Ray) -> Option<BodyMet> {
        let Ray { from, way, reach } = *ray;
        let mut near: Vec<(f64, usize)> = (0..self.list.len())
            .filter_map(|n| {
                let (at, shape, scale) = self.placed(n)?;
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
        let mut first: Option<BodyMet> = None;
        for (enters, n) in near {
            if first.is_some_and(|first| first.at.distance <= enters) {
                break;
            }
            let Some((at, shape, scale)) = self.placed(n) else {
                continue;
            };
            let hit = shape.body.raycast(
                at.to_local(from) / scale,
                at.rotation.inverse() * way,
                first.map_or(reach, |first| first.at.distance) / scale,
            );
            if let Some(hit) = hit {
                first = Some(BodyMet {
                    body: n,
                    material: hit.material,
                    at: Met {
                        distance: hit.distance * scale,
                        normal: at.rotation * hit.normal,
                    },
                });
            }
        }
        first
    }

    /// Adds them to `frame` with the look `look`, in the authored space
    /// `space`.
    #[cfg(feature = "gpu")]
    pub fn publish(&self, frame: &mut BodiesFrame, look: GroundLook, space: u32) {
        let before = frame.bodies.len();
        let look_at = frame.looks.len() as u32;
        let bodies = (0..self.list.len()).filter_map(|n| {
            let (at, shape, scale) = self.placed(n)?;
            Some(BodyInstance {
                id: u64::from(self.serial) << 32 | n as u64,
                shape: shape.body.clone(),
                look: look_at,
                position: at.position,
                rotation: at.rotation,
                scale,
                space,
            })
        });
        frame.bodies.extend(bodies);
        if frame.bodies.len() > before {
            frame.looks.push(BodyLook {
                appearance: look.appearance,
                textures: look.textures,
            });
        }
    }
}

/// What a [`pulsar_solids::loose::LooseSource`] of bodies answers.
impl Bodies {
    pub fn met(&self, ray: &Ray) -> Option<(LooseId, Met)> {
        let met = self.raycast(ray)?;
        Some((self.id(met.body), met.at))
    }

    pub fn near(&self, region: &Region, out: &mut Vec<LooseId>) {
        self.meeting(&self.at.around(region), |n| out.push(self.id(n)));
    }

    /// Body `id` as physics takes it in, and its shape: to list its cells may
    /// take a while, which nobody should wait for ([`Shape::cells`]).
    pub fn loose(&self, id: LooseId) -> Option<(LooseBody, Arc<Shape>)> {
        let n = self.named(id)?;
        let (at, shape, scale) = self.placed(n)?;
        let (turn, motion) = (self.at.rotation, self.motion(&self.list[n]));
        // Density stays: mass goes by the cube of the size, inertia by its
        // fifth power.
        let (volume, spread) = (scale.powi(3), scale.powi(5));
        let (gravity, drag) = self.forces;
        let body = LooseBody {
            at,
            velocity: (turn * motion.velocity).as_vec3(),
            spin: (turn * motion.spin).as_vec3(),
            gravity,
            // They go on turning.
            damping: [drag, 0.0],
            weight: Weight {
                mass: (shape.mass * volume) as f32,
                centre: (shape.centre * scale).as_vec3(),
                inertia: (shape.inertia * spread).as_mat3(),
            },
            cells: Arc::default(),
            cell: (shape.body.voxel() * scale) as f32,
        };
        Some((body, shape.clone()))
    }

    pub fn changes(&self, cursor: u64, out: &mut Vec<LooseId>) -> u64 {
        self.changes.since(cursor, out)
    }

    pub fn moved(&mut self, bodies: &[LooseMoved]) {
        for moved in bodies {
            let Some(n) = self.named(moved.id) else {
                continue;
            };
            let at = self.at.sees(&moved.at);
            let (back, now) = (self.at.rotation.inverse(), self.now);
            let body = &mut self.list[n];
            let Some(shape) = &body.shape else { continue };
            body.motion = Motion {
                since: now,
                centre: at.to_world(shape.centre * body.scale),
                rotation: at.rotation,
                velocity: back * moved.velocity.as_dvec3(),
                spin: back * moved.spin.as_dvec3(),
            };
            body.pivot = None;
            body.simulated = !moved.left;
            self.moved_in_grid(n);
        }
    }
}

/// Where a line meets a body ([`Bodies::raycast`]).
#[derive(Clone, Copy, Debug)]
pub struct BodyMet {
    pub body: usize,
    /// What it is made of there.
    pub material: u8,
    pub at: Met,
}

/// How a body goes, for the parts it is cut into: they go on as they went in
/// it.
struct Part {
    /// Of the shape's frame, in the component's.
    origin: DVec3,
    centre: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    spin: DVec3,
    scale: f64,
}

impl Part {
    fn of(body: &Body, motion: Motion) -> Self {
        let middle = body.shape.as_ref().map_or(DVec3::ZERO, |s| s.centre);
        Self {
            origin: motion.centre - motion.rotation * (middle * body.scale),
            centre: motion.centre,
            rotation: motion.rotation,
            velocity: motion.velocity,
            spin: motion.spin,
            scale: body.scale,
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

/// Whether a ball reaches a voxel of `body`'s box: a dig beside a body is no
/// edit of it.
pub(crate) fn meets(body: &VoxelBody, centre: DVec3, radius: f64) -> bool {
    body.bounds()
        .is_some_and(|[lo, hi]| centre.distance(centre.clamp(lo, hi)) <= radius)
}

/// Whether any of the scene's bodies or their look are still being made.
pub fn settling(world: &World) -> bool {
    crate::asteroids::field::settling(world) || crate::falling::settling(world)
}

/// The scene's bodies for physics (`LooseRegistration::sources`).
pub fn sources(world: &World, out: &mut Vec<PlacedLoose>) {
    crate::asteroids::field::sources(world, out);
    crate::falling::sources(world, out);
}

/// The scene's bodies as the frame payload under
/// `helio_pass_voxel_planet::bodies::VOXEL_BODIES`. None when it has none and
/// none may come.
#[cfg(feature = "gpu")]
pub fn publish_payload(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
    let mut frame = BodiesFrame::default();
    let mut shown = |entity: Entity, publish: &dyn Fn(&mut BodiesFrame, u32)| {
        let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
        if pulsar_scene_model::shown::is_shown(world, owner) {
            publish(
                &mut frame,
                pulsar_scene_model::frames::space_of(world, owner),
            );
        }
    };
    for (entity, field) in crate::asteroids::field::fields(world) {
        shown(entity, &|frame, space| field.publish(frame, space));
    }
    for (entity, terrain) in crate::runtime::runtimes(world) {
        shown(entity, &|frame, space| {
            terrain.fallen().publish(frame, terrain.look(), space);
        });
    }
    (!frame.is_empty()).then(|| Arc::new(frame) as Arc<dyn std::any::Any + Send + Sync>)
}
