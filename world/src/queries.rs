//! The world's CPU queries, off the frame.
//!
//! What a voxel world is at a cell depends on its features: a tree's trunk
//! and crown are evaluated from the placements around the cell, so a query
//! that counts them (`Matter::All`) costs tens of microseconds a cell, a
//! player's collision capsule ten milliseconds and a ray through a forest
//! tens. [`WorldQueries`] keeps those off the frame:
//!
//! * **Bricks** of [`QUERY_BRICK`]^3 base cells (each cell solid or not,
//!   with and without its features, and its material) are sampled by
//!   worker threads ([`Planet::sample_brick`]: exactly the cells' own
//!   queries, columns and features evaluated once a brick) around the
//!   points the host keeps in focus ([`WorldQueries::focus`]: a camera, the
//!   players, physics bodies; a worker lists a focus's bricks, the caller
//!   only says where it is), nearest first from a queue sorted by distance.
//!   Bricks over everything the world holds are not sampled.
//! * **Reads** ([`WorldQueries::solid`], [`WorldQueries::material`],
//!   [`WorldQueries::raycast`]) are synchronous and exact over the resident
//!   bricks, and [`Resident::Pending`] where a brick is not resident yet
//!   (which asks for it): a host treats that as not loaded, as streaming
//!   engines treat unloaded collision.
//! * **Asks** ([`WorldQueries::ask`], [`WorldQueries::watch`]) answer what
//!   bricks do not hold (a ray past them, the ground under an aircraft)
//!   against the latest snapshot on the workers, a frame or so later.
//! * **Changes** never block a read: [`WorldQueries::edit`] (brushes) and
//!   [`WorldQueries::publish`] (a snapshot) only queue. A worker rebuilds
//!   the resident bricks a change touches aside (copies with the brushes
//!   applied, or an undo's bricks sampled again), on every core, then swaps
//!   them all in at once: a read sees the world before the change or after
//!   it, never part of it, and waits at most for the swap of the bricks'
//!   pointers. Bricks are immutable and shared (`Arc`), so a read holding
//!   one finishes on it. Changes show in order, a few milliseconds after
//!   they are made ([`WorldQueries::editing`] counts those not shown).
//!   Publishing any snapshot works out what changed from the edit
//!   histories, so hosts only hand over their planets; a snapshot holding
//!   brushes reads do not show yet shows them first, so it never shows
//!   part of an edit either.

use crate::edits::{apply_depths, meets, Brush, BrushOp, Cube, FaceBrush, Meets};
use crate::eye::Made;
use crate::grid::{Cell, Grid, VolumeMap, VolumePoints, BRICK};
use crate::planet::{within, Matter, Planet, RayHit, Seen, Walked};
use crate::shape::BlockShape;
use crate::skin::{self, Samples, Skin};
use crate::smooth::{self, Corners, FAR};
use crate::terrain::material;
use glam::{DVec3, IVec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::hash_map::Entry;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Edge of a query brick, in base cells.
pub const QUERY_BRICK: i32 = 16;
/// The grid level whose cells are as wide as a brick.
const BRICK_LEVEL: u32 = QUERY_BRICK.ilog2();
const CELLS: usize = (QUERY_BRICK * QUERY_BRICK * QUERY_BRICK) as usize;
const WORDS: usize = CELLS / 64;
/// A cell of each brick that a skin reads ([`skin::REACH`]), from the brick's
/// first: its own, then of those around it.
const ENDS: [[i32; 3]; 27] = {
    let ends = [0, -1, QUERY_BRICK];
    let mut all = [[0; 3]; 27];
    let mut n = 0;
    while n < 27 {
        all[n] = [ends[n % 3], ends[n / 3 % 3], ends[n / 9]];
        n += 1;
    }
    all
};

/// A brick's place: its face and its cell indices over [`QUERY_BRICK`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BrickKey {
    pub face: u8,
    pub i: i32,
    pub j: i32,
    pub k: i32,
}

impl BrickKey {
    pub fn of(cell: Cell) -> Self {
        Self {
            face: cell.face,
            i: cell.i.div_euclid(QUERY_BRICK),
            j: cell.j.div_euclid(QUERY_BRICK),
            k: cell.k.div_euclid(QUERY_BRICK),
        }
    }

    /// Its first cell.
    pub fn origin(&self) -> [i32; 3] {
        [
            self.i * QUERY_BRICK,
            self.j * QUERY_BRICK,
            self.k * QUERY_BRICK,
        ]
    }

    /// `cell`'s index in it (`Planet::sample_brick`'s order).
    fn index(cell: Cell) -> usize {
        let (i, j, k) = (
            cell.i.rem_euclid(QUERY_BRICK),
            cell.j.rem_euclid(QUERY_BRICK),
            cell.k.rem_euclid(QUERY_BRICK),
        );
        ((j * QUERY_BRICK + i) * QUERY_BRICK + k) as usize
    }

    /// Whether it is all open air, over everything that stands or hangs around
    /// there: told by one height, where its cells would take one for each of
    /// their columns.
    fn is_open(&self, planet: &Planet) -> bool {
        let grid = planet.grid();
        let on_face = 0..grid.cells().div_euclid(QUERY_BRICK);
        if BRICK_LEVEL >= grid.levels() || !on_face.contains(&self.i) || !on_face.contains(&self.j)
        {
            // Beside a face's cells: only over the whole world.
            let diagonal = f64::from(QUERY_BRICK) * grid.voxel_size();
            return grid.radial(self.center(planet)) - diagonal > planet.outer_radius();
        }
        // A smooth world's samples know the surface from some cells away.
        let near = if grid.is_smooth() {
            grid.brush_margin(BRICK_LEVEL) as i32
        } else {
            0
        };
        let open = planet.open_from(BRICK_LEVEL, self.face, self.i, self.j, Matter::All);
        self.origin()[2] >= open.saturating_add(near)
    }

    /// Its middle, planet-centred.
    fn center(&self, planet: &Planet) -> DVec3 {
        let half = QUERY_BRICK / 2;
        let [i, j, k] = self.origin();
        planet
            .grid()
            .cell_center(Cell::new(self.face, i + half, j + half, k + half))
    }
}

/// A brick's cells.
pub struct Brick {
    /// Solid with the features, and without them (the ground).
    all: [u64; WORDS],
    ground: [u64; WORDS],
    /// Each cell's material as `Planet::sample_kind` gives it (0 on a solid
    /// cell: the terrain's rule), when any is not 0.
    materials: Option<Box<[u8]>>,
    /// A smooth world's distances ([`crate::smooth`]) with the features and
    /// without them, where the surface is near the brick (else its cells are
    /// far on their side of it).
    distances: Option<Box<[[i8; 2]]>>,
    /// The query tick it was last read or wanted at (eviction).
    used: AtomicU64,
}

impl Brick {
    fn air(tick: u64) -> Self {
        Self {
            all: [0; WORDS],
            ground: [0; WORDS],
            materials: None,
            distances: None,
            used: AtomicU64::new(tick),
        }
    }

    fn sample(planet: &Planet, key: BrickKey, tick: u64) -> Self {
        if key.is_open(planet) {
            return Self::air(tick);
        }
        let cells = planet.sample_brick(key.face, key.origin(), QUERY_BRICK, true);
        let mut brick = Self::air(tick);
        for (index, cell) in cells.iter().enumerate() {
            brick.set(index, cell.all > 0, cell.ground > 0, cell.material);
        }
        if cells
            .iter()
            .any(|c| [c.all, c.ground].iter().any(|d| i32::from(d.abs()) != FAR))
        {
            brick.distances = Some(cells.iter().map(|c| [c.all, c.ground]).collect());
        }
        brick
    }

    fn set(&mut self, index: usize, solid: bool, ground: bool, material: u32) {
        let (word, bit) = (index / 64, 1u64 << (index % 64));
        self.all[word] = if solid {
            self.all[word] | bit
        } else {
            self.all[word] & !bit
        };
        self.ground[word] = if ground {
            self.ground[word] | bit
        } else {
            self.ground[word] & !bit
        };
        if material != 0 || self.materials.is_some() {
            let material = u8::try_from(material).expect("voxel material id fits in u8");
            self.materials
                .get_or_insert_with(|| vec![0; CELLS].into_boxed_slice())[index] = material;
        }
    }

    fn solid(&self, index: usize, matter: Matter) -> bool {
        let words = match matter {
            Matter::All => &self.all,
            Matter::Ground => &self.ground,
        };
        words[index / 64] & (1 << (index % 64)) != 0
    }

    /// Whether it is all open or all solid blocks, with no surface near:
    /// which of them, or `None`.
    fn all_one(&self, matter: Matter) -> Option<bool> {
        let words = match matter {
            Matter::All => &self.all,
            Matter::Ground => &self.ground,
        };
        let one = words[0];
        let solid = one != 0;
        let is_one = self.distances.is_none()
            && (one == 0 || one == u64::MAX)
            && words.iter().all(|word| *word == one)
            // Its blocks may have other shapes than a cube's.
            && (!solid || self.materials.is_none());
        is_one.then_some(solid)
    }

    /// Cell `index`'s distance to the surface of `matter`.
    fn distance(&self, index: usize, matter: Matter) -> i32 {
        match &self.distances {
            Some(distances) => i32::from(distances[index][usize::from(matter == Matter::Ground)]),
            None if self.solid(index, matter) => FAR,
            None => -FAR,
        }
    }

    fn raw_material(&self, index: usize) -> u32 {
        self.materials.as_ref().map_or(0, |m| u32::from(m[index]))
    }

    fn copy(&self) -> Self {
        Self {
            all: self.all,
            ground: self.ground,
            materials: self.materials.clone(),
            distances: self.distances.clone(),
            used: AtomicU64::new(self.used.load(Ordering::Relaxed)),
        }
    }

    /// `stamps` applied to its cells, as the planet applies its recent
    /// brushes: over everything else, in order. A brush is tested against
    /// the whole brick, then its eight 8^3 octants (`edits::meets`, exact
    /// where it is certain), and cell by cell only where its surface
    /// crosses: a brush costs its surface, not its volume.
    fn apply(&mut self, grid: &Grid, key: BrickKey, stamps: &Stamps) {
        let lo = key.origin();
        if grid.is_smooth() {
            self.apply_depths(grid, key, stamps);
            return;
        }
        for fb in stamps.faces.iter().filter(|fb| fb.face() == key.face) {
            match meets(
                fb,
                Cube::brick([key.i, key.j, key.k].map(i64::from), 1),
                grid,
                &stamps.map,
            ) {
                Meets::Outside => {}
                Meets::Contains => self.fill(fb),
                Meets::Crosses => {
                    for octant in 0..8 {
                        let at = [0, 1, 2].map(|a| lo[a] + 8 * ((octant >> a) & 1));
                        match meets(
                            fb,
                            Cube::brick(at.map(|v| i64::from(v / 8)), 0),
                            grid,
                            &stamps.map,
                        ) {
                            Meets::Outside => {}
                            how => self.stamp_octant(
                                fb,
                                key.face,
                                at,
                                how == Meets::Contains,
                                &stamps.points,
                            ),
                        }
                    }
                }
            }
        }
    }

    /// [`Self::apply`] in a smooth world: every cell keeps its depth in the
    /// brushes near it.
    fn apply_depths(&mut self, grid: &Grid, key: BrickKey, stamps: &Stamps) {
        let [i0, j0, k0] = key.origin();
        let points = &stamps.points;
        let half = QUERY_BRICK / 2;
        let near: Vec<FaceBrush> = stamps
            .faces
            .iter()
            .filter(|fb| fb.face() == key.face)
            .filter(|fb| {
                // Its middle is under 16 cells from any of its cells, the
                // reach of a brush's depth.
                let [i, j, k] = [i0 + half, j0 + half, k0 + half];
                let point = || points.point(key.face, i, j, k, 0);
                fb.depth(points.sample_half([i, j, k], 0), point, 0, grid) > -smooth::EDIT_FAR
            })
            .copied()
            .collect();
        if near.is_empty() {
            return;
        }
        let mut distances: Box<[[i8; 2]]> = (0..CELLS)
            .map(|c| [Matter::All, Matter::Ground].map(|m| self.distance(c, m) as i8))
            .collect();
        for j in j0..j0 + QUERY_BRICK {
            for i in i0..i0 + QUERY_BRICK {
                let column = points.column(key.face, i, j, 0);
                for k in k0..k0 + QUERY_BRICK {
                    let index = BrickKey::index(Cell::new(key.face, i, j, k));
                    let sample = points.sample_half([i, j, k], 0);
                    let mut material = self.raw_material(index);
                    let edited = |distance: i8, material: u32| {
                        let point = || points.at(column, k, 0);
                        let brushes = near.iter().copied();
                        let distance = i32::from(distance);
                        let (distance, material) =
                            apply_depths(brushes, sample, point, 0, grid, distance, material);
                        (distance.clamp(-FAR, FAR) as i8, material)
                    };
                    let [all, ground] = distances[index];
                    let all = edited(all, material);
                    material = all.1;
                    let ground = edited(ground, 0).0;
                    distances[index] = [all.0, ground];
                    self.set(index, all.0 > 0, ground > 0, material);
                }
            }
        }
        self.distances = Some(distances);
    }

    /// Brush `fb` over every cell.
    fn fill(&mut self, fb: &FaceBrush) {
        match fb.op() {
            0 => {
                self.all = [0; WORDS];
                self.ground = [0; WORDS];
                self.materials = None;
            }
            1 => {
                self.all = [!0; WORDS];
                self.ground = [!0; WORDS];
                self.materials = (fb.material() != 0).then(|| {
                    let mat = u8::try_from(fb.material()).expect("voxel material id fits in u8");
                    vec![mat; CELLS].into_boxed_slice()
                });
            }
            _ => (0..CELLS).for_each(|index| self.stamp(index, fb)),
        }
    }

    /// Brush `fb` over the 8^3 cells from `at`: all of them (`whole`), or
    /// those whose centres it holds.
    fn stamp_octant(
        &mut self,
        fb: &FaceBrush,
        face: u8,
        at: [i32; 3],
        whole: bool,
        points: &VolumePoints,
    ) {
        for j in at[1]..at[1] + 8 {
            for i in at[0]..at[0] + 8 {
                let mut column = None;
                for k in at[2]..at[2] + 8 {
                    let center = points.sample_half([i, j, k], 0);
                    let held = whole
                        || fb.contains(center, || {
                            points.at(
                                *column.get_or_insert_with(|| points.column(face, i, j, 0)),
                                k,
                                0,
                            )
                        });
                    if held {
                        self.stamp(BrickKey::index(Cell::new(face, i, j, k)), fb);
                    }
                }
            }
        }
    }

    /// Brush `fb` over cell `index`: removed, added, or painted if solid.
    fn stamp(&mut self, index: usize, fb: &FaceBrush) {
        match fb.op() {
            0 => self.set(index, false, false, 0),
            1 => self.set(index, true, true, fb.material()),
            _ if self.solid(index, Matter::All) => {
                let ground = self.solid(index, Matter::Ground);
                self.set(index, true, ground, fb.material());
            }
            _ => {}
        }
    }
}

/// Brushes resolved for applying to many bricks: every brush's face
/// brushes in order, and the grid's volume maps.
struct Stamps {
    faces: Vec<FaceBrush>,
    map: VolumeMap,
    points: VolumePoints,
}

impl Stamps {
    fn new(grid: &Grid, brushes: &[Brush]) -> Self {
        Self {
            faces: brushes
                .iter()
                .flat_map(|b| b.resolve(grid).unwrap_or_default())
                .collect(),
            map: grid.volume_map(),
            points: grid.volume_points(),
        }
    }
}

/// Where brushes may reach: the bricks they can touch.
struct Reach {
    /// Columns of bricks touched at any height: face, i, j (`BrickKey`).
    columns: FxHashSet<(u8, i32, i32)>,
    /// Each brush's centre and the farthest a touched brick's middle can be
    /// from it, and a ball holding them all.
    brushes: Vec<(DVec3, f64)>,
    all: (DVec3, f64),
    /// The world with its dunes elsewhere: bricks that hold the ground of
    /// either are touched where there may be dunes.
    dunes: Option<Arc<Planet>>,
}

impl Reach {
    fn new(grid: &Grid, brushes: &[Brush]) -> Self {
        let brick_m = f64::from(QUERY_BRICK) * grid.voxel_size();
        let brushes: Vec<(DVec3, f64)> = brushes
            .iter()
            .map(|brush| {
                // A cube brush reaches sqrt(3) radii (and its height) from its
                // centre; a brick sqrt(3) halves from its middle.
                let margin = (1 + grid.brush_margin(0)) as f64 * grid.voxel_size();
                let reach = brush.radius.max(brush.height) * 1.7321 + brick_m * 0.8661 + margin;
                (DVec3::from_array(brush.center), reach)
            })
            .collect();
        let middle = brushes.iter().map(|(c, _)| *c).sum::<DVec3>() / brushes.len().max(1) as f64;
        let radius = brushes
            .iter()
            .map(|(c, r)| c.distance(middle) + r)
            .fold(-1.0, f64::max);
        Self {
            columns: FxHashSet::default(),
            brushes,
            all: (middle, radius),
            dunes: None,
        }
    }

    fn touches(&self, planet: &Planet, key: &BrickKey) -> bool {
        if self.columns.contains(&(key.face, key.i, key.j)) {
            return true;
        }
        if (self.dunes.as_ref()).is_some_and(|moved| dunes_reach(planet, moved, key)) {
            return true;
        }
        if self.brushes.is_empty() {
            return false;
        }
        let c = key.center(planet);
        c.distance(self.all.0) <= self.all.1
            && self.brushes.iter().any(|(p, r)| c.distance(*p) <= *r)
    }
}

/// Whether brick `key` holds the ground of `old` or `new`, worlds of one
/// recipe with their dunes at two places, where dunes may lie.
fn dunes_reach(old: &Planet, new: &Planet, key: &BrickKey) -> bool {
    let tile = [key.i, key.j];
    if !new.dunes().on_tile(key.face, 0, QUERY_BRICK, tile) {
        return false;
    }
    let grid = new.grid();
    let [i, j, k] = key.origin();
    // The ground between the columns asked for stays within a dune's slope.
    let (mut low, mut high) = (i32::MAX, i32::MIN);
    for n in 0..5 {
        let side = QUERY_BRICK - 1;
        let [a, b] = [
            [0, 0],
            [side, 0],
            [0, side],
            [side, side],
            [side / 2, side / 2],
        ][n];
        for world in [old, new] {
            let height = world.column_height(key.face, i + a, j + b, 0);
            let top = crate::terrain::top_cells(grid, height, 0);
            (low, high) = (low.min(top), high.max(top));
        }
    }
    let margin = QUERY_BRICK / 2;
    k <= high + margin + new.features_above() && low - margin <= k + QUERY_BRICK
}

/// A read over resident bricks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Resident<T> {
    Ready(T),
    /// A brick it needs is not resident yet; it was asked for.
    Pending,
}

impl<T> Resident<T> {
    pub fn ready(self) -> Option<T> {
        match self {
            Resident::Ready(v) => Some(v),
            Resident::Pending => None,
        }
    }
}

/// A question the workers answer against the latest snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Query {
    /// The first solid cell along a ray (`Planet::long_ray`).
    Ray {
        origin: DVec3,
        direction: DVec3,
        max: f64,
        matter: Matter,
    },
    /// Height above the ground directly below (`Planet::ground_height_of`).
    Height { at: DVec3, matter: Matter },
    /// The point `clearance` over the ground under `at`
    /// (`Planet::surface_point_of`).
    Surface {
        at: DVec3,
        clearance: f64,
        matter: Matter,
    },
    /// Height over the ground and clearance of an eye (`Planet::eye_height`,
    /// `Planet::eye_clearance`), making the ground they need: what a frame
    /// that found it not made asks for.
    Eye { at: DVec3 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    Ray(Option<RayHit>),
    Height(f64),
    Surface(DVec3),
    Eye { height: f64, clearance: f64 },
}

impl Query {
    fn answer(&self, planet: &Planet) -> Answer {
        match *self {
            Query::Ray {
                origin,
                direction,
                max,
                matter,
            } => Answer::Ray(planet.long_ray(origin, direction, max, matter)),
            Query::Height { at, matter } => Answer::Height(planet.ground_height_of(at, matter)),
            Query::Surface {
                at,
                clearance,
                matter,
            } => Answer::Surface(planet.surface_point_of(at, clearance, matter)),
            Query::Eye { at } => Answer::Eye {
                height: planet.eye_height(at, Matter::Ground, Made::Wait).metres,
                clearance: planet.eye_clearance(at, Made::Wait).metres,
            },
        }
    }
}

/// A ticket for an [`WorldQueries::ask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(u64);

impl Ticket {
    /// The ticket as a number (what a script holds), and back.
    pub fn id(self) -> u64 {
        self.0
    }
    pub fn of(id: u64) -> Self {
        Self(id)
    }
}

/// Answers kept for tickets not collected yet: past it the oldest go (a
/// script that asks and never collects).
const ANSWERS_KEPT: u64 = 4096;

/// A region kept resident.
#[derive(Clone, Copy, Debug)]
struct Focus {
    center: DVec3,
    radius: f64,
    /// Its bricks, as of the last time they were listed (where).
    listed_at: Option<DVec3>,
}

/// A change of the world reads see, queued.
enum Change {
    /// Brushes made (`edit`), applied over it.
    Edit(Vec<Brush>),
    /// A snapshot (`publish`): its history continued, undone, or another
    /// world.
    Publish(Arc<Planet>),
}

/// Work and results shared with the workers.
struct State {
    /// The world reads see: a snapshot, and brushes shown ahead of it
    /// (`edit`), its history continued from its end. Bricks sampled from an
    /// older snapshot have these applied.
    planet: Arc<Planet>,
    pending: Vec<Brush>,
    /// Bumped when that world is replaced rather than continued (an undo,
    /// another world): bricks sampled before are dropped.
    epoch: u64,
    /// Changes not shown yet, in order; whether a worker is making one, and
    /// the bricks inserted meanwhile (it rebuilds those it touches too).
    changes: VecDeque<Change>,
    changing: bool,
    inserted: Vec<BrickKey>,
    foci: FxHashMap<u64, Focus>,
    /// Bricks the foci (or reads) want and are not resident, nearest first
    /// when taken; and those taken by a worker.
    wanted: Wanted,
    sampling: FxHashSet<BrickKey>,
    /// Foci whose bricks a worker is to list (they moved), and how many
    /// listings are asked for or under way: a focus is not loaded before
    /// its bricks are known.
    listing: FxHashSet<u64>,
    listings: usize,
    /// Bricks a newer snapshot must re-sample (they hold edits it now
    /// includes, or changed under them).
    stale: FxHashSet<BrickKey>,
    asks: VecDeque<(Ticket, Query)>,
    answers: FxHashMap<Ticket, Answer>,
    /// Each watch's query and generation (bumped as it or the snapshot
    /// changes), the generation a worker took, and its latest answer.
    watches: FxHashMap<u64, (Query, u64)>,
    watch_taken: FxHashMap<u64, u64>,
    watched: FxHashMap<u64, (Query, Answer)>,
    next_ticket: u64,
    /// The bricks sampled so far, and those left the last time those over
    /// budget went ([`sample`]).
    came: usize,
    kept: usize,
    stop: bool,
}

/// Fresh wanted bricks searched one by one before they are sorted in with
/// the rest.
const FRESH_WANTED: usize = 64;

/// The bricks wanted and not resident, taken nearest a focus first.
///
/// A focus lists thousands of bricks and the workers take them one at a
/// time, under the lock reads ask through: finding the nearest by going
/// through all of them for every brick made loading a focus quadratic, and
/// most of its time. They are kept sorted by distance instead, sorted again
/// when a focus is listed (the distances changed); the few a read adds in
/// between are looked through as they are until there are enough to sort
/// in. Entries of bricks no longer wanted are skipped when met.
///
/// Where no focus tells them apart they are taken in the order they were first
/// asked for: who goes fast asks for what it comes to first before what is
/// further on. Asking again does not change it: whoever asks for thousands is
/// always in the middle of doing so, and those asked for again already would
/// come last, the first ones again and again. A brick a read asked for that
/// nobody has asked for since is one that it passed, or needs no more: those
/// wait until nothing else does.
#[derive(Default)]
struct Wanted {
    set: FxHashMap<BrickKey, Ask>,
    /// How many were asked for so far.
    asks: u64,
    /// Farthest first (the nearest is popped), as of the last sort.
    sorted: Vec<Place>,
    fresh: Vec<BrickKey>,
    resort: bool,
    /// Those nobody asks for any more, the last one passed at the end.
    passed: Vec<BrickKey>,
}

/// How long after a read asked for a brick it is still taken to need it:
/// readers ask again every frame or step until they have it.
const NEEDED: Duration = Duration::from_millis(100);

/// A wanted brick's distance, its turn and the brick.
type Place = (f64, u64, BrickKey);

/// How a brick is wanted.
#[derive(Clone, Copy)]
struct Ask {
    /// The place in the order they were asked for.
    turn: u64,
    /// When a read last asked for it. `None`: it is wanted until it is there.
    last: Option<Instant>,
}

impl Ask {
    fn is_passed(&self, now: Instant) -> bool {
        self.last.is_some_and(|last| now - last > NEEDED)
    }
}

impl Wanted {
    fn len(&self) -> usize {
        self.set.len()
    }

    /// `key` is wanted until it is there.
    fn insert(&mut self, key: BrickKey) {
        self.ask(key, None);
    }

    /// A read at `now` wants `key`. False where it was wanted already.
    fn read(&mut self, key: BrickKey, now: Instant) -> bool {
        self.ask(key, Some(now))
    }

    fn ask(&mut self, key: BrickKey, last: Option<Instant>) -> bool {
        let turn = self.asks;
        match self.set.entry(key) {
            Entry::Vacant(entry) => _ = entry.insert(Ask { turn, last }),
            Entry::Occupied(mut entry) => {
                let ask = entry.get_mut();
                let back = last.is_some_and(|now| ask.is_passed(now));
                ask.last = ask.last.and(last);
                if !back {
                    return false;
                }
                ask.turn = turn;
            }
        }
        self.asks += 1;
        self.fresh.push(key);
        true
    }

    fn clear(&mut self) {
        *self = Self::default();
    }

    /// Take the wanted brick nearest by `distance` that `resident` does not
    /// say is there already (those are dropped).
    fn take_nearest(
        &mut self,
        distance: impl Fn(&BrickKey) -> f64,
        resident: impl Fn(&BrickKey) -> bool,
    ) -> Option<BrickKey> {
        let now = Instant::now();
        let before = |a: &Place, b: &Place| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if self.resort || self.fresh.len() > FRESH_WANTED {
            self.sorted.clear();
            self.passed.clear();
            for (key, ask) in &self.set {
                if ask.is_passed(now) {
                    self.passed.push(*key);
                } else {
                    self.sorted.push((distance(key), ask.turn, *key));
                }
            }
            self.sorted.sort_unstable_by(|a, b| before(b, a));
            self.passed.sort_unstable_by_key(|key| self.set[key].last);
            self.fresh.clear();
            self.resort = false;
        }
        loop {
            // The bricks that are still wanted there, those passed by put aside.
            let (set, passed) = (&self.set, &mut self.passed);
            let mut is_next = |key: &BrickKey| match set.get(key) {
                Some(ask) if ask.is_passed(now) => {
                    passed.push(*key);
                    false
                }
                ask => ask.is_some(),
            };
            while self.sorted.last().is_some_and(|(.., key)| !is_next(key)) {
                self.sorted.pop();
            }
            self.fresh.retain(&mut is_next);
            let fresh = self
                .fresh
                .iter()
                .map(|key| (distance(key), self.set[key].turn, *key))
                .min_by(before);
            let first = self.sorted.last().copied().into_iter().chain(fresh);
            let key = match first.min_by(before) {
                Some((.., key)) => key,
                None => loop {
                    let key = self.passed.pop()?;
                    if self.set.contains_key(&key) {
                        break key;
                    }
                },
            };
            self.set.remove(&key);
            if !resident(&key) {
                return Some(key);
            }
        }
    }
}

impl State {
    /// The length of the edit history reads see.
    fn visible(&self) -> usize {
        self.planet.edits().len() + self.pending.len()
    }

    /// Brush `index` of the history reads see (`None`: sealed).
    fn brush(&self, index: usize) -> Option<Brush> {
        match index.checked_sub(self.planet.edits().len()) {
            Some(ahead) => self.pending.get(ahead).copied(),
            None => self.planet.edits().brush(index),
        }
    }
}

struct PoolWake {
    seq: Mutex<u64>,
    cond: Condvar,
}

impl PoolWake {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            seq: Mutex::new(0),
            cond: Condvar::new(),
        })
    }

    fn wake(&self, all: bool) {
        let mut seq = self.seq.lock().expect("pool wake");
        *seq = seq.wrapping_add(1);
        if all {
            self.cond.notify_all();
        } else {
            self.cond.notify_one();
        }
    }
}

struct PoolShared {
    wake: Arc<PoolWake>,
    volumes: RwLock<Vec<Arc<Shared>>>,
    stop: AtomicBool,
    cursor: AtomicUsize,
}

struct QueryPool {
    shared: Arc<PoolShared>,
    workers: Vec<helio_tasks::Service>,
}

impl QueryPool {
    fn new(threads: usize) -> Self {
        let shared = Arc::new(PoolShared {
            wake: PoolWake::new(),
            volumes: RwLock::new(Vec::new()),
            stop: AtomicBool::new(false),
            cursor: AtomicUsize::new(0),
        });
        let workers = (0..threads.max(1))
            .map(|n| {
                let shared = shared.clone();
                helio_tasks::spawn_service(
                    helio_tasks::ServiceSpec::new(
                        format!("Voxel volume queries {n}"),
                        format!("voxel-volume-queries-{n}"),
                    )
                    .owner("voxel")
                    .role(helio_tasks::Role::Compute)
                    .pool("voxel-queries"),
                    move |ctx| pool_work(&shared, ctx),
                )
                .expect("spawn a voxel volume query worker")
            })
            .collect();
        Self { shared, workers }
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake.wake(true);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    pool: Option<Arc<PoolWake>>,
    bricks: RwLock<FxHashMap<BrickKey, Arc<Brick>>>,
    /// `State::planet`, for reads: they never wait for the workers'
    /// bookkeeping.
    planet: RwLock<Arc<Planet>>,
    tick: AtomicU64,
    /// Resident bricks kept at most (about 1 KiB each, 17 with materials).
    budget: usize,
}

impl Shared {
    fn notify_one(&self) {
        match &self.pool {
            Some(wake) => wake.wake(false),
            None => self.work.notify_one(),
        }
    }

    fn notify_all(&self) {
        match &self.pool {
            Some(wake) => wake.wake(true),
            None => self.work.notify_all(),
        }
    }
}

/// See the module doc.
pub struct WorldQueries {
    shared: Arc<Shared>,
    workers: Vec<helio_tasks::Service>,
}

/// How far past a focus its bricks are kept.
const KEEP_MARGIN: f64 = 1.5;

impl WorldQueries {
    fn new_shared(planet: Arc<Planet>, pool: Option<Arc<PoolWake>>) -> Arc<Shared> {
        Arc::new(Shared {
            planet: RwLock::new(planet.clone()),
            state: Mutex::new(State {
                planet,
                pending: Vec::new(),
                epoch: 0,
                changes: VecDeque::new(),
                changing: false,
                inserted: Vec::new(),
                foci: Default::default(),
                wanted: Default::default(),
                listing: Default::default(),
                listings: 0,
                sampling: Default::default(),
                stale: Default::default(),
                asks: VecDeque::new(),
                answers: Default::default(),
                watches: Default::default(),
                watch_taken: Default::default(),
                watched: Default::default(),
                next_ticket: 1,
                came: 0,
                kept: 0,
                stop: false,
            }),
            work: Condvar::new(),
            pool,
            bricks: RwLock::new(Default::default()),
            tick: AtomicU64::new(1),
            budget: 16_384,
        })
    }

    /// Queries over `planet` served by a shared [`PoolWake`] pool (no
    /// dedicated worker threads spawned).
    fn with_pool(planet: Arc<Planet>, pool: Arc<PoolWake>) -> Self {
        Self {
            shared: Self::new_shared(planet, Some(pool)),
            workers: Vec::new(),
        }
    }

    /// Queries over `planet` on `threads` workers (at least one).
    pub fn new(planet: Arc<Planet>, threads: usize) -> Self {
        let shared = Self::new_shared(planet, None);
        let workers = (0..threads.max(1))
            .map(|n| {
                let shared = shared.clone();
                helio_tasks::spawn_service(
                    helio_tasks::ServiceSpec::new(
                        format!("Voxel world queries {n}"),
                        format!("voxel-queries-{n}"),
                    )
                    .owner("voxel")
                    .role(helio_tasks::Role::Compute)
                    .pool("voxel-queries"),
                    move |ctx| work(&shared, ctx),
                )
                .expect("spawn a voxel query worker")
            })
            .collect();
        Self { shared, workers }
    }

    /// The snapshot queries are answered against.
    pub fn planet(&self) -> Arc<Planet> {
        self.shared.planet.read().expect("planet").clone()
    }

    /// Answer against `planet` from now on (queued after the changes made
    /// before, shown in a few milliseconds): bricks its edits changed from
    /// the previous snapshot's (brushes appended or undone) are rebuilt
    /// aside and swapped in at once, and sampled again from it later;
    /// another world (a new recipe, a rebuilt history) drops them all.
    pub fn publish(&self, planet: Arc<Planet>) {
        let mut state = self.shared.state.lock().expect("queries");
        let latest = state.changes.iter().rev().find_map(|change| match change {
            Change::Publish(planet) => Some(planet),
            Change::Edit(_) => None,
        });
        if Arc::ptr_eq(latest.unwrap_or(&state.planet), &planet) {
            return;
        }
        // A snapshot still waiting last in line is replaced: the newer one
        // holds what it does.
        match state.changes.back_mut() {
            Some(Change::Publish(waiting)) => *waiting = planet,
            _ => state.changes.push_back(Change::Publish(planet)),
        }
        self.shared.notify_one();
    }

    /// Show `brushes` (ahead of a snapshot that includes them, which then
    /// samples the bricks they touched again): queued after the changes made
    /// before, and shown together, in a few milliseconds.
    pub fn edit(&self, brushes: &[Brush]) {
        if brushes.is_empty() {
            return;
        }
        let mut state = self.shared.state.lock().expect("queries");
        state.changes.push_back(Change::Edit(brushes.to_vec()));
        self.shared.notify_one();
    }

    /// Changes ([`Self::edit`], [`Self::publish`]) reads do not show yet (0:
    /// they show every one made).
    pub fn editing(&self) -> usize {
        let state = self.shared.state.lock().expect("queries");
        state.changes.len() + usize::from(state.changing)
    }

    /// Keep the bricks within `radius` of `center` resident (focus `id`,
    /// replacing its last place): sampled nearest first, kept while any
    /// focus is near. Call as what it follows moves.
    pub fn focus(&self, id: u64, center: DVec3, radius: f64) {
        self.shared.tick.fetch_add(1, Ordering::Relaxed);
        let mut state = self.shared.state.lock().expect("queries");
        let brick_m = f64::from(QUERY_BRICK) * state.planet.grid().voxel_size();
        let focus = state.foci.entry(id).or_insert(Focus {
            center,
            radius,
            listed_at: None,
        });
        focus.center = center;
        focus.radius = radius;
        let moved = focus
            .listed_at
            .is_none_or(|at| at.distance(center) > brick_m * 0.5);
        // Its bricks are listed by a worker (tens of thousands of points
        // located on the grid: milliseconds), not by the thread that asks.
        if moved {
            focus.listed_at = Some(center);
            if state.listing.insert(id) {
                state.listings += 1;
            }
            self.shared.notify_all();
        }
    }

    /// Stop keeping focus `id`'s bricks.
    pub fn unfocus(&self, id: u64) {
        let mut state = self.shared.state.lock().expect("queries");
        state.foci.remove(&id);
        if state.listing.remove(&id) {
            state.listings -= 1;
        }
    }

    /// Bricks wanted and not resident yet, and foci whose bricks are not
    /// listed yet (0: every focus is loaded).
    pub fn loading(&self) -> usize {
        let state = self.shared.state.lock().expect("queries");
        state.wanted.len() + state.sampling.len() + state.listings
    }

    /// Whether every brick within `radius` of `center` is resident; those
    /// that are not are asked for. A body waits on this for the space it
    /// moves in, not a whole focus.
    pub fn resident_within(&self, center: DVec3, radius: f64) -> bool {
        let keys = region(&self.planet(), center, radius);
        let mut missing: Vec<BrickKey> = keys.into_iter().collect();
        self.want_missing(&mut missing, usize::MAX);
        missing.is_empty()
    }

    /// Take the resident bricks out of `keys` and ask for the first `at_once`
    /// of the others. For whoever waits for the same bricks for many frames:
    /// listing them ([`region`]) costs far more than this does. Where nothing
    /// is in focus, bricks are made about in the order they are asked for, so a
    /// long list asked for whole keeps everybody else waiting.
    pub fn want_missing(&self, keys: &mut Vec<BrickKey>, at_once: usize) {
        {
            let bricks = self.shared.bricks.read().expect("bricks");
            keys.retain(|key| !bricks.contains_key(key));
        }
        if !keys.is_empty() {
            self.want(&keys[..keys.len().min(at_once)]);
        }
    }

    /// Bricks resident.
    pub fn resident(&self) -> usize {
        self.shared.bricks.read().expect("bricks").len()
    }

    /// Whether base cell `cell` is solid `matter`.
    pub fn solid(&self, cell: Cell, matter: Matter) -> Resident<bool> {
        self.read(cell, |brick, index| brick.solid(index, matter))
    }

    /// Whether point `p` (the world's own frame) is in solid `matter`: in a
    /// solid block, or under a smooth world's surface.
    pub fn solid_point(&self, p: DVec3, matter: Matter) -> Resident<bool> {
        let planet = self.planet();
        let grid = planet.grid();
        let (cell, at) = grid.locate(p);
        if !grid.is_smooth() {
            return self.read(cell, |brick, index| {
                let shape = planet.shapes().of(brick.raw_material(index));
                brick.solid(index, matter) && shape.holds(within(cell, at))
            });
        }
        let mut corners: Corners = [0; 8];
        let mut pending = false;
        for (corner, sample) in corners.iter_mut().zip(smooth::corner_cells(cell)) {
            match self.read(sample, |brick, index| brick.distance(index, matter)) {
                Resident::Ready(d) => *corner = d,
                Resident::Pending => pending = true,
            }
        }
        if pending {
            return Resident::Pending;
        }
        Resident::Ready(smooth::holds(&corners, cell, at))
    }

    /// Base cell `cell`'s material (`Planet::material`: `material::AIR` for
    /// air, the terrain's own where no edit or feature set one).
    pub fn material(&self, cell: Cell) -> Resident<u32> {
        match self.read(cell, |brick, index| {
            (brick.solid(index, Matter::All), brick.raw_material(index))
        }) {
            Resident::Ready((false, _)) => Resident::Ready(material::AIR),
            Resident::Ready((true, m)) if m != 0 => Resident::Ready(m),
            Resident::Ready((true, _)) => Resident::Ready(self.planet().terrain_material(cell)),
            Resident::Pending => Resident::Pending,
        }
    }

    fn read<T>(&self, cell: Cell, f: impl FnOnce(&Brick, usize) -> T) -> Resident<T> {
        let key = BrickKey::of(cell);
        if let Some(brick) = self.shared.bricks.read().expect("bricks").get(&key) {
            brick
                .used
                .store(self.shared.tick.load(Ordering::Relaxed), Ordering::Relaxed);
            return Resident::Ready(f(brick, BrickKey::index(cell)));
        }
        self.want(&[key]);
        Resident::Pending
    }

    /// The surface of `matter` in brick `key` ([`crate::skin`]), `None` where
    /// it has none: what a body collides with.
    pub fn skin(&self, key: BrickKey, matter: Matter) -> Resident<Option<Skin>> {
        let planet = self.planet();
        let (grid, shapes) = (*planet.grid(), planet.shapes());
        let (first, face) = (IVec3::from_array(key.origin()), key.face);
        let cell = |at: IVec3| {
            let [i, j, k] = (first + at).to_array();
            let cell = Cell::new(key.face, i, j, k);
            let size = 0..grid.cells();
            if grid.is_smooth() || size.contains(&i) && size.contains(&j) {
                return cell;
            }
            // A block touches its neighbour on another face, not the cell its
            // own face would have there.
            let inside = |v: i32| v.clamp(0, grid.cells() - 1);
            let from = Cell::new(key.face, inside(i), inside(j), k);
            let axis = usize::from(from.i == i);
            grid.neighbour(from, axis, (i - from.i) + (j - from.j))
        };
        let mut missing = FxHashSet::default();
        // Most bricks a body comes by are air, deep in the ground or not there
        // yet: all told without a look at the cells. A block's faces are all its
        // own brick's, so what is around air does not matter there.
        {
            let bricks = self.shared.bricks.read().expect("bricks");
            let tick = self.shared.tick.load(Ordering::Relaxed);
            let mut one = None;
            let mut plain = true;
            for at in ENDS.iter().map(|at| IVec3::from_array(*at)) {
                let outside = at.to_array().iter().filter(|a| **a != 0).count();
                if !grid.is_smooth() && (outside > 1 || (outside > 0 && one == Some(false))) {
                    continue;
                }
                let key = BrickKey::of(cell(at));
                match bricks.get(&key) {
                    Some(brick) => {
                        brick.used.store(tick, Ordering::Relaxed);
                        let its = brick.all_one(matter);
                        plain &= its.is_some() && (outside == 0 || its == one);
                        if outside == 0 {
                            one = its;
                        }
                    }
                    None => {
                        missing.insert(key);
                        if !grid.is_smooth() && outside == 0 {
                            break;
                        }
                    }
                }
            }
            if missing.is_empty() && plain {
                return Resident::Ready(None);
            }
        }
        if !missing.is_empty() {
            self.want(&missing.into_iter().collect::<Vec<_>>());
            return Resident::Pending;
        }
        let samples = {
            let bricks = self.shared.bricks.read().expect("bricks");
            let tick = self.shared.tick.load(Ordering::Relaxed);
            let mut last: Option<(BrickKey, Option<&Arc<Brick>>)> = None;
            Samples::read(grid.is_smooth(), |at| {
                let cell = cell(at);
                let key = BrickKey::of(cell);
                if last.is_none_or(|(k, _)| k != key) {
                    let brick = bricks.get(&key);
                    match brick {
                        Some(brick) => brick.used.store(tick, Ordering::Relaxed),
                        None => _ = missing.insert(key),
                    }
                    last = Some((key, brick));
                }
                let (brick, index) = (last?.1?, BrickKey::index(cell));
                let mut shape = shapes.of(brick.raw_material(index));
                // Across a face's edge the axes turn: a shape there is left
                // open to this brick, which closes its own side.
                if cell.face != face && !shape.is_cube() {
                    shape = BlockShape::NONE;
                }
                Some((brick.distance(index, matter), shape))
            })
        };
        match samples {
            Some(samples) => Resident::Ready(skin::skin(&grid, key, &samples)),
            None => {
                self.want(&missing.into_iter().collect::<Vec<_>>());
                Resident::Pending
            }
        }
    }

    /// The first solid `matter` cell along a ray, exactly as
    /// `Planet::raycast_of`, over the resident bricks: `Pending` when the
    /// ray reaches one that is not resident before a hit (and it is asked
    /// for).
    pub fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max: f64,
        matter: Matter,
    ) -> Resident<Option<RayHit>> {
        let planet = self.planet();
        let bricks = self.shared.bricks.read().expect("bricks");
        let tick = self.shared.tick.load(Ordering::Relaxed);
        let mut last: Option<(BrickKey, Arc<Brick>)> = None;
        // The brick a read missed.
        let mut missing = None;
        let mut read = |cell: Cell| {
            let key = BrickKey::of(cell);
            if last.as_ref().is_none_or(|(k, _)| *k != key) {
                let Some(brick) = bricks.get(&key) else {
                    missing = Some(key);
                    return None;
                };
                brick.used.store(tick, Ordering::Relaxed);
                last = Some((key, brick.clone()));
            }
            let (_, brick) = last.as_ref().expect("set above");
            let index = BrickKey::index(cell);
            Some((brick.distance(index, matter), brick.raw_material(index)))
        };
        let smooth = planet.grid().is_smooth();
        let walked = planet.walk_cells(origin, direction, max, |cell, _| {
            if !smooth {
                let (distance, material) = read(cell)?;
                return Some(match distance > 0 {
                    true => Seen::block(planet.shapes().of(material)),
                    false => Seen::Clear,
                });
            }
            let mut corners = [0; 8];
            for (corner, sample) in corners.iter_mut().zip(smooth::corner_cells(cell)) {
                *corner = read(sample)?.0;
            }
            Some(Seen::of(corners))
        });
        drop(bricks);
        match walked {
            Walked::Hit(hit) => Resident::Ready(Some(hit)),
            Walked::Miss => Resident::Ready(None),
            Walked::Stopped(_) => {
                self.want(&[missing.expect("a read missed")]);
                Resident::Pending
            }
        }
    }

    fn want(&self, keys: &[BrickKey]) {
        let mut state = self.shared.state.lock().expect("queries");
        let bricks = self.shared.bricks.read().expect("bricks");
        let now = Instant::now();
        let mut added = false;
        for key in keys {
            if !bricks.contains_key(key) && !state.sampling.contains(key) {
                added |= state.wanted.read(*key, now);
            }
        }
        drop(bricks);
        if added {
            self.shared.notify_one();
        }
    }

    /// Ask the workers `query` against the latest snapshot.
    pub fn ask(&self, query: Query) -> Ticket {
        let mut state = self.shared.state.lock().expect("queries");
        let ticket = Ticket(state.next_ticket);
        state.next_ticket += 1;
        state.asks.push_back((ticket, query));
        self.shared.notify_one();
        ticket
    }

    /// The answer to `ticket`, once (`None` while it is worked on).
    pub fn answer(&self, ticket: Ticket) -> Option<Answer> {
        self.shared
            .state
            .lock()
            .expect("queries")
            .answers
            .remove(&ticket)
    }

    /// Keep `query` answered as watch `id` (replacing its last query): the
    /// workers answer the latest one whenever it or the snapshot changes.
    pub fn watch(&self, id: u64, query: Query) {
        let mut state = self.shared.state.lock().expect("queries");
        let generation = match state.watches.get(&id) {
            Some((q, _)) if *q == query => return,
            Some((_, g)) => g + 1,
            None => 1,
        };
        state.watches.insert(id, (query, generation));
        self.shared.notify_one();
    }

    /// Watch `id`'s latest answer and the query it answers (`None` until
    /// the first is in).
    pub fn watched(&self, id: u64) -> Option<(Query, Answer)> {
        self.shared
            .state
            .lock()
            .expect("queries")
            .watched
            .get(&id)
            .copied()
    }

    /// Stop answering watch `id`.
    pub fn unwatch(&self, id: u64) {
        let mut state = self.shared.state.lock().expect("queries");
        state.watches.remove(&id);
        state.watch_taken.remove(&id);
        state.watched.remove(&id);
    }
}

/// What [`evict`] needs of the state, taken so that it runs without its lock:
/// going over every resident brick takes long enough that a read waiting for
/// the lock on the game or render thread would hold its frame up.
struct Kept {
    planet: Arc<Planet>,
    /// The foci's centres and radii.
    foci: Vec<(DVec3, f64)>,
}

impl Kept {
    fn of(state: &State) -> Self {
        Self {
            planet: state.planet.clone(),
            foci: state.foci.values().map(|f| (f.center, f.radius)).collect(),
        }
    }
}

/// Drop resident bricks over budget no focus wants, least recently used
/// first. Reads of the bricks go on while they are gone over.
fn evict(shared: &Shared, kept: &Kept, tick: u64) {
    let Kept { planet, foci } = kept;
    let brick_m = f64::from(QUERY_BRICK) * planet.grid().voxel_size();
    let (mut far, over) = {
        let bricks = shared.bricks.read().expect("bricks");
        if bricks.len() <= shared.budget {
            return;
        }
        let far: Vec<(u64, BrickKey)> = bricks
            .iter()
            .filter(|(key, _)| {
                let c = key.center(planet);
                !foci
                    .iter()
                    .any(|&(center, radius)| c.distance(center) <= radius * KEEP_MARGIN + brick_m)
            })
            .map(|(key, brick)| (brick.used.load(Ordering::Relaxed), *key))
            .collect();
        (far, bricks.len() - shared.budget)
    };
    far.sort_unstable_by_key(|(used, _)| *used);
    let mut bricks = shared.bricks.write().expect("bricks");
    for (_, key) in far.into_iter().take(over) {
        // One read since it was gone over stays.
        if bricks
            .get(&key)
            .is_some_and(|brick| brick.used.load(Ordering::Relaxed) < tick)
        {
            bricks.remove(&key);
        }
    }
}

/// [`WorldQueries`] of placed volumes (`crate::volume`), read by world
/// positions: each volume's bricks are its own world's (in its frame); a
/// point or ray is moved into each volume it can meet by its transform, and
/// the nearest hit wins. A host keeps it in step with the scene's volumes
/// ([`Self::set_volume`] every frame a volume moves or is edited). All
/// placed volumes share one fixed pool of worker threads.
#[derive(Default)]
pub struct VolumeQueries {
    pool: Option<QueryPool>,
    volumes: Vec<QueriedVolume>,
    threads: usize,
}

struct QueriedVolume {
    id: u64,
    transform: crate::volume::VolumeTransform,
    bounds: Option<f64>,
    queries: WorldQueries,
}

impl VolumeQueries {
    /// Volumes' queries served by a shared pool of `threads` workers.
    pub fn new(threads: usize) -> Self {
        Self {
            pool: None,
            volumes: Vec::new(),
            threads,
        }
    }

    #[cfg(test)]
    fn worker_count(&self) -> usize {
        self.pool.as_ref().map_or(0, |p| p.workers.len())
            + self
                .volumes
                .iter()
                .map(|v| v.queries.workers.len())
                .sum::<usize>()
    }

    /// Volume `id` is `planet` placed by `transform` (published to its
    /// queries when it changed; added when new).
    pub fn set_volume(
        &mut self,
        id: u64,
        planet: Arc<Planet>,
        transform: crate::volume::VolumeTransform,
    ) {
        let bounds = crate::volume::bounding_radius(&planet);
        match self.volumes.iter_mut().find(|v| v.id == id) {
            Some(v) => {
                v.transform = transform;
                v.bounds = bounds;
                v.queries.publish(planet);
            }
            None => {
                let pool = self
                    .pool
                    .get_or_insert_with(|| QueryPool::new(self.threads));
                let queries = WorldQueries::with_pool(planet, pool.shared.wake.clone());
                pool.shared
                    .volumes
                    .write()
                    .expect("pool volumes")
                    .push(queries.shared.clone());
                self.volumes.push(QueriedVolume {
                    id,
                    transform,
                    bounds,
                    queries,
                });
                pool.shared.wake.wake(true);
            }
        }
    }

    /// Stop querying volume `id`.
    pub fn remove_volume(&mut self, id: u64) {
        let Some(pos) = self.volumes.iter().position(|v| v.id == id) else {
            return;
        };
        let removed = self.volumes.swap_remove(pos);
        removed.queries.shared.state.lock().expect("queries").stop = true;
        if let Some(pool) = &self.pool {
            pool.shared
                .volumes
                .write()
                .expect("pool volumes")
                .retain(|s| !Arc::ptr_eq(s, &removed.queries.shared));
        }
    }

    /// Volume `id`'s queries (in its own frame) and where it is.
    pub fn volume(&self, id: u64) -> Option<(&WorldQueries, crate::volume::VolumeTransform)> {
        self.volumes
            .iter()
            .find(|v| v.id == id)
            .map(|v| (&v.queries, v.transform))
    }

    /// Whether world point `p` lies within volume `v`'s bounds widened by
    /// `margin`.
    fn near(v: &QueriedVolume, p: DVec3, margin: f64) -> bool {
        v.bounds
            .is_none_or(|r| p.distance(v.transform.position) <= r + margin)
    }

    /// Keep the bricks within `radius` of world point `center` resident in
    /// every volume they reach (focus `id`).
    pub fn focus(&self, id: u64, center: DVec3, radius: f64) {
        for v in &self.volumes {
            if Self::near(v, center, radius) {
                v.queries.focus(id, v.transform.to_local(center), radius);
            } else {
                v.queries.unfocus(id);
            }
        }
    }

    /// Stop keeping focus `id`'s bricks.
    pub fn unfocus(&self, id: u64) {
        for v in &self.volumes {
            v.queries.unfocus(id);
        }
    }

    /// Bricks wanted and not resident yet, over every volume.
    pub fn loading(&self) -> usize {
        self.volumes.iter().map(|v| v.queries.loading()).sum()
    }

    /// Whether world point `p` is solid `matter` in any volume (`Pending`
    /// while a volume holding it has not sampled it).
    pub fn solid_at(&self, p: DVec3, matter: Matter) -> Resident<bool> {
        let mut pending = false;
        for v in self.volumes.iter().filter(|v| Self::near(v, p, 0.0)) {
            let local = v.transform.to_local(p);
            match v.queries.solid_point(local, matter) {
                Resident::Ready(true) => return Resident::Ready(true),
                Resident::Ready(false) => {}
                Resident::Pending => pending = true,
            }
        }
        if pending {
            Resident::Pending
        } else {
            Resident::Ready(false)
        }
    }

    /// The first solid `matter` cell along a world ray, over every volume
    /// it can meet ([`WorldQueries::raycast`] in each one's frame): the
    /// nearest hit, `Pending` while a volume the ray enters before it has
    /// not sampled its bricks.
    pub fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max: f64,
        matter: Matter,
    ) -> Resident<Option<crate::volume::VolumeHit>> {
        let dir = direction.normalize();
        // The volumes the ray meets, nearest entry first.
        let mut met: Vec<(f64, usize)> = self
            .volumes
            .iter()
            .enumerate()
            .filter_map(|(n, v)| match v.bounds {
                None => Some((0.0, n)),
                Some(r) => crate::volume::ray_ball(origin, dir, v.transform.position, r)
                    .filter(|&(enter, leave)| leave >= 0.0 && enter <= max)
                    .map(|(enter, _)| (enter.max(0.0), n)),
            })
            .collect();
        met.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<crate::volume::VolumeHit> = None;
        for (enter, n) in met {
            let limit = best.map_or(max, |b| b.hit.distance);
            if enter > limit {
                break;
            }
            let v = &self.volumes[n];
            let t = &v.transform;
            match v
                .queries
                .raycast(t.to_local(origin), t.dir_to_local(dir), limit, matter)
            {
                Resident::Pending => return Resident::Pending,
                Resident::Ready(Some(hit)) if hit.distance <= limit => {
                    best = Some(crate::volume::VolumeHit {
                        index: n,
                        id: v.id,
                        hit,
                        normal: t.dir_to_world(hit.normal),
                    });
                }
                Resident::Ready(_) => {}
            }
        }
        Resident::Ready(best)
    }
}

impl Drop for WorldQueries {
    fn drop(&mut self) {
        self.shared.state.lock().expect("queries").stop = true;
        self.shared.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Have focus `id`'s bricks listed by a worker ([`listed`]).
fn list_focus(state: &mut State, id: u64) {
    if state.foci.contains_key(&id) && state.listing.insert(id) {
        state.listings += 1;
    }
}

/// Focus `id`'s bricks around `center` (its place when a worker took the
/// listing: [`region`], made with no lock held) are wanted, those not
/// resident; bricks over budget that no focus keeps go. A focus that moved
/// on meanwhile was asked to be listed again by the move.
fn listed(shared: &Shared, id: u64, keys: FxHashSet<BrickKey>) {
    let tick = shared.tick.load(Ordering::Relaxed);
    let mut state = shared.state.lock().expect("queries");
    state.listings -= 1;
    if state.foci.contains_key(&id) {
        let state = &mut *state;
        let bricks = shared.bricks.read().expect("bricks");
        for key in keys {
            if !bricks.contains_key(&key) && !state.sampling.contains(&key) {
                state.wanted.insert(key);
            }
        }
        // The foci moved: distances are other than the queue's.
        state.wanted.resort = true;
    }
    let keep = Kept::of(&state);
    drop(state);
    shared.notify_all();
    evict(shared, &keep, tick);
}

/// The most bricks [`boxed`] lists for a box deeper than halfway to a planet's
/// middle.
const DEEP_BRICKS: f64 = 16384.0;

/// The bricks that may reach into the box from `min` to `max` of the planet's
/// frame, those over its highest top left out. Some may lie a little beside it.
/// None for a box so deep in a planet that it would take more than
/// [`DEEP_BRICKS`]: the columns meet in the middle, where nobody can tell them
/// apart.
pub fn boxed(planet: &Planet, min: DVec3, max: DVec3) -> Vec<BrickKey> {
    let grid = planet.grid();
    if !grid.is_plane() && too_deep(grid, min, max) {
        return Vec::new();
    }
    let corners = [0, 1, 2, 3, 4, 5, 6, 7].map(|n| {
        let pick = |axis: usize| if n >> axis & 1 == 1 { max } else { min }[axis];
        grid.locate(DVec3::new(pick(0), pick(1), pick(2)))
    });
    let face = corners[0].0.face;
    let (mut low, mut high) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for (_, at) in corners {
        low = low.min(DVec3::from_array(at));
        high = high.max(DVec3::from_array(at));
    }
    // A cell of what is around a brick is its own too.
    let (low_at, high_at) = (low - 1.0, high + 1.0);
    let last = f64::from(grid.cells());
    let one_face = corners.iter().all(|(cell, _)| cell.face == face);
    if !one_face || low_at.x.min(low_at.y) < 0.0 || high_at.x.max(high_at.y) >= last {
        // Over a face's edge.
        return region(planet, (min + max) * 0.5, (max - min).length() * 0.5)
            .into_iter()
            .collect();
    }
    // Planes through the middle bound a face's columns, so the box's corners
    // are the ends of it there, and its highest. Its lowest is where it comes
    // closest to the middle.
    let mut lowest = low_at.z;
    if !grid.is_plane() {
        let closest = DVec3::ZERO.clamp(min, max).length();
        lowest = (closest - grid.radius()) / grid.voxel_size() - 1.0;
    }
    let top = (planet.outer_radius() - grid.radius()) / grid.voxel_size() + 1.0;
    let bricks = |from: f64, to: f64| {
        let brick = |at: f64| (at.floor() as i32).div_euclid(QUERY_BRICK);
        brick(from)..=brick(to)
    };
    let mut keys = Vec::new();
    for i in bricks(low_at.x, high_at.x) {
        for j in bricks(low_at.y, high_at.y) {
            for k in bricks(lowest, high_at.z.min(top)) {
                keys.push(BrickKey { face, i, j, k });
            }
        }
    }
    keys
}

/// Whether the box from `min` to `max` comes nearer a planet's middle than half
/// its radius and crosses more than [`DEEP_BRICKS`] bricks there, told without
/// listing them.
fn too_deep(grid: &Grid, min: DVec3, max: DVec3) -> bool {
    let closest = DVec3::ZERO.clamp(min, max).length();
    if closest >= grid.radius() * 0.5 {
        // A column is at least half as wide as at the surface.
        return false;
    }
    let brick = f64::from(QUERY_BRICK) * grid.voxel_size();
    let across = (max - min).length();
    // A column is as much narrower as it is nearer the middle, and a face has
    // only so many.
    let width = brick * closest / grid.radius();
    let on_face = f64::from(grid.cells() / QUERY_BRICK) + 1.0;
    let columns = (across / width + 2.0).min(on_face);
    let layers = across / brick + 2.0;
    columns * columns * layers > DEEP_BRICKS
}

/// The bricks whose cells come within `radius` of `center`: those of a
/// lattice of points finer than a brick, located on the grid, so faces'
/// edges are crossed like anywhere else (none above the world).
pub fn region(planet: &Planet, center: DVec3, radius: f64) -> FxHashSet<BrickKey> {
    let grid = planet.grid();
    let brick_m = f64::from(QUERY_BRICK) * grid.voxel_size();
    let up = grid.up(center);
    let a = up.any_orthonormal_vector();
    let b = up.cross(a);
    let step = brick_m * 0.5;
    let n = (radius / step).ceil() as i32;
    let mut keys = FxHashSet::default();
    for x in -n..=n {
        for y in -n..=n {
            for z in -n..=n {
                let offset = (a * f64::from(x) + b * f64::from(y) + up * f64::from(z)) * step;
                if offset.length() > radius + step {
                    continue;
                }
                let p = center + offset;
                if grid.radial(p) > planet.outer_radius() + brick_m {
                    continue;
                }
                keys.insert(BrickKey::of(grid.locate(p).0));
            }
        }
    }
    keys
}

/// The edit histories' difference between `old` and `new`, as brushes:
/// those appended or undone. `None` when it is not that (another world, a
/// history rebuilt, brushes since sealed).
pub fn changed_brushes(old: &Planet, new: &Planet) -> Option<Vec<Brush>> {
    if old.recipe_fingerprint() != new.recipe_fingerprint()
        || old.shapes() != new.shapes()
        || dunes_moved(old, new)
    {
        return None;
    }
    let (a, b) = (old.edits(), new.edits());
    let (shorter, longer) = if b.len() >= a.len() { (a, b) } else { (b, a) };
    if longer.prefix_hash(shorter.len()) != Some(shorter.hash()) {
        return None;
    }
    (shorter.len()..longer.len())
        .map(|i| longer.brush(i))
        .collect()
}

/// Whether the wind carried the dunes of the one world further than those of
/// the other, as far as their finest cells tell.
fn dunes_moved(old: &Planet, new: &Planet) -> bool {
    new.dunes().moved_since(&old.dunes(), 0)
}

/// The balls (centre, metres, in the world's frame) that hold every solid cell
/// one world has and the other does not. `None` when it is not known: another
/// world, or a history that parted too long ago.
pub fn changed_places(old: &Planet, new: &Planet) -> Option<Vec<(DVec3, f64)>> {
    if old.shapes() != new.shapes() {
        return None;
    }
    let grid = new.grid();
    let ball = |brush: Brush| {
        // A box brush reaches its corners.
        let reach = brush.radius * 3f64.sqrt() + brush.height + grid.voxel_size();
        // Paint changes a block's form where its materials have one.
        let changes = brush.op != BrushOp::Paint || !new.shapes().all_cubes();
        changes.then_some((DVec3::from_array(brush.center), reach))
    };
    if let Some(brushes) = changed_brushes(old, new) {
        return Some(brushes.into_iter().filter_map(ball).collect());
    }
    if old.recipe_fingerprint() != new.recipe_fingerprint() || dunes_moved(old, new) {
        return None;
    }
    let baked = new.edits().baked_changes_since(old.edits().baked_state())?;
    let side = f64::from(BRICK);
    let columns = baked.restated.iter().chain(&baked.world);
    let columns = columns.filter(|c| c.key.level == 0).map(|c| {
        let [low, high] = c.bricks.map(f64::from);
        let across = [f64::from(c.key.ci), f64::from(c.key.cj)];
        let middle = [across[0] + 0.5, across[1] + 0.5, (low + high + 1.0) * 0.5];
        let centre = grid.position(c.key.face, middle.map(|v| v * side));
        let half = DVec3::new(0.5, 0.5, (high + 1.0 - low) * 0.5).length();
        (centre, (half * side + 1.0) * grid.voxel_size())
    });
    let (a, b) = (old.edits(), new.edits());
    let brushes = (a.sealed_len()..a.len())
        .filter_map(|n| a.brush(n))
        .chain((b.sealed_len()..b.len()).filter_map(|n| b.brush(n)))
        .chain((a.large.len()..b.large.len()).map(|id| b.large.resolved(id as u32).brush));
    Some(columns.chain(brushes.filter_map(ball)).collect())
}

/// Where `new` may differ from `old` with the brushes `ahead` over it,
/// worlds of one recipe whose histories part after what `old` has sealed:
/// under any brush since, and in the columns baked since. `None` when `new`
/// does not know that state (another world, or too long ago).
fn changed_since(old: &Planet, new: &Arc<Planet>, ahead: &[Brush]) -> Option<Reach> {
    if old.recipe_fingerprint() != new.recipe_fingerprint() {
        return None;
    }
    let (a, b) = (old.edits(), new.edits());
    let baked = b.baked_changes_since(a.baked_state())?;
    let brushes: Vec<Brush> = (a.sealed_len()..a.len())
        .filter_map(|i| a.brush(i))
        .chain((b.sealed_len()..b.len()).filter_map(|i| b.brush(i)))
        // Large brushes are not baked at the levels they are large at.
        .chain((a.large.len()..b.large.len()).map(|id| b.large.resolved(id as u32).brush))
        .chain(ahead.iter().copied())
        .collect();
    let mut reach = Reach::new(new.grid(), &brushes);
    reach.dunes = dunes_moved(old, new).then(|| new.clone());
    let side = QUERY_BRICK / BRICK;
    reach.columns = baked
        .restated
        .iter()
        .chain(&baked.world)
        .filter(|c| c.key.level == 0)
        .map(|c| {
            let (i, j) = (c.key.ci.div_euclid(side), c.key.cj.div_euclid(side));
            (c.key.face, i, j)
        })
        .collect();
    Some(reach)
}

enum Job {
    /// The next change, against the world reads see (its snapshot and the
    /// brushes shown ahead of it).
    Change(Change, Arc<Planet>, Vec<Brush>),
    Watch(u64, Query, u64, Arc<Planet>),
    Ask(Ticket, Query, Arc<Planet>),
    /// A focus's bricks listed around where it is, on a world.
    List(u64, DVec3, f64, Arc<Planet>),
    /// A brick sampled from a snapshot, the brushes shown ahead of it
    /// applied, for a world of an epoch.
    Brick(BrickKey, Arc<Planet>, Vec<Brush>, u64),
}

/// How a change rebuilds the bricks it touches.
enum Rebuild {
    /// Brushes applied over them.
    Apply(Stamps),
    /// Sampled again from a snapshot (an undo).
    Sample(Arc<Planet>),
}

impl Rebuild {
    fn build(&self, grid: &Grid, key: BrickKey, old: &Brick, tick: u64) -> Brick {
        match self {
            Rebuild::Apply(stamps) => {
                let mut brick = old.copy();
                brick.apply(grid, key, stamps);
                brick
            }
            Rebuild::Sample(planet) => Brick::sample(planet, key, tick),
        }
    }
}

/// Makes `change` of the world `base` and `pending` (shown ahead of it):
/// works out the bricks it rebuilds and how the world reads see changes,
/// then [`rebuild`]s them.
fn make_change(shared: &Shared, change: Change, base: Arc<Planet>, pending: Vec<Brush>) {
    let grid = *base.grid();
    match change {
        Change::Edit(brushes) => {
            let how = Rebuild::Apply(Stamps::new(&grid, &brushes));
            rebuild(
                shared,
                &base,
                &Reach::new(&grid, &brushes),
                &Reach::new(&grid, &[]),
                &how,
                |state| {
                    state.pending.extend(brushes);
                },
            );
        }
        Change::Publish(planet) => {
            let (base_len, held) = (base.edits().len(), planet.edits().len());
            let visible = base_len + pending.len();
            let changed = changed_brushes(&base, &planet);
            // Whether it holds the brushes shown ahead of `base` as far as
            // its history goes (a host may have dropped one), and the
            // brushes it holds past them.
            let continued = held >= base_len
                && (base_len..held.min(visible))
                    .all(|i| planet.edits().brush(i) == Some(pending[i - base_len]));
            let extras = changed.as_ref().filter(|_| continued).and_then(|_| {
                (visible..held)
                    .map(|i| planet.edits().brush(i))
                    .collect::<Option<Vec<Brush>>>()
            });
            match (changed, extras) {
                (Some(changed), None) if !continued => {
                    // An undo (or a history that went another way from the
                    // brushes shown ahead): the bricks it and those brushes
                    // (void now) touched are sampled from it.
                    let touched: Vec<Brush> = changed.iter().chain(&pending).copied().collect();
                    resample(shared, &base, planet, &Reach::new(&grid, &touched));
                }
                (Some(changed), Some(extras)) => {
                    // Its history continued: what it holds past what reads
                    // show is applied first; the bricks its new brushes
                    // touched are sampled from it later.
                    let how = Rebuild::Apply(Stamps::new(&grid, &extras));
                    rebuild(
                        shared,
                        &base,
                        &Reach::new(&grid, &extras),
                        &Reach::new(&grid, &changed),
                        &how,
                        |state| {
                            let shown = (held - base_len).min(state.pending.len());
                            state.pending.drain(..shown);
                            state.planet = planet;
                            adopted(shared, state);
                        },
                    );
                }
                _ => {
                    // More edits at once than its history lists one by one
                    // (sealed since): where they were made is sampled from it.
                    if let Some(touched) = changed_since(&base, &planet, &pending) {
                        resample(shared, &base, planet, &touched);
                        return;
                    }
                    // Another world: every brick goes.
                    let mut state = shared.state.lock().expect("queries");
                    shared.bricks.write().expect("bricks").clear();
                    state.stale.clear();
                    state.wanted.clear();
                    state.planet = planet;
                    state.pending.clear();
                    state.epoch += 1;
                    adopted(shared, &mut state);
                    let foci: Vec<u64> = state.foci.keys().copied().collect();
                    for id in foci {
                        list_focus(&mut state, id);
                    }
                    state.changing = false;
                    shared.notify_all();
                }
            }
        }
    }
}

/// `planet` replaces the world reads see: the bricks `touched` reaches are
/// sampled from it, the others stand.
fn resample(shared: &Shared, base: &Planet, planet: Arc<Planet>, touched: &Reach) {
    let how = Rebuild::Sample(planet.clone());
    let nothing = Reach::new(base.grid(), &[]);
    rebuild(shared, base, touched, &nothing, &how, |state| {
        state.planet = planet;
        state.pending.clear();
        state.epoch += 1;
        adopted(shared, state);
    });
}

/// A snapshot became the world reads see: watches are answered again.
fn adopted(shared: &Shared, state: &mut State) {
    *shared.planet.write().expect("planet") = state.planet.clone();
    for (_, generation) in state.watches.values_mut() {
        *generation += 1;
    }
}

/// Rebuilds the resident bricks `rebuilt` reaches aside (`how`, in parallel,
/// no lock held), then swaps them all in under the locks with `commit`'s
/// change of the world reads see: a read sees the world before or after,
/// never a part. Bricks samplers inserted meanwhile (from the world before)
/// are rebuilt too, before the swap. Bricks `stale` reaches are sampled
/// again later.
fn rebuild(
    shared: &Shared,
    base: &Planet,
    rebuilt: &Reach,
    stale: &Reach,
    how: &Rebuild,
    commit: impl FnOnce(&mut State),
) {
    let tick = shared.tick.load(Ordering::Relaxed);
    // The resident keys are copied under the lock and tested without it
    // (a brick inserted meanwhile is in `State::inserted`).
    let resident: Vec<BrickKey> = shared
        .bricks
        .read()
        .expect("bricks")
        .keys()
        .copied()
        .collect();
    let touched: Vec<BrickKey> = resident
        .iter()
        .filter(|key| rebuilt.touches(base, key))
        .copied()
        .collect();
    let mut resampled: Vec<BrickKey> = resident
        .into_iter()
        .filter(|key| stale.touches(base, key))
        .collect();
    let mut todo: Vec<(BrickKey, Arc<Brick>)> = {
        let bricks = shared.bricks.read().expect("bricks");
        touched
            .into_iter()
            .filter_map(|key| Some((key, bricks.get(&key)?.clone())))
            .collect()
    };
    let mut built: FxHashMap<BrickKey, (Arc<Brick>, Arc<Brick>)> = FxHashMap::default();
    for attempt in 0.. {
        built.extend(
            todo.par_iter()
                .map(|(key, old)| {
                    (
                        *key,
                        (
                            old.clone(),
                            Arc::new(how.build(base.grid(), *key, old, tick)),
                        ),
                    )
                })
                .collect::<Vec<_>>(),
        );
        let mut state = shared.state.lock().expect("queries");
        let mut bricks = shared.bricks.write().expect("bricks");
        let mut inserted = std::mem::take(&mut state.inserted);
        inserted.sort_unstable_by_key(|k| (k.face, k.i, k.j, k.k));
        inserted.dedup();
        resampled.extend(inserted.iter().filter(|key| stale.touches(base, key)));
        todo = inserted
            .into_iter()
            .filter(|key| rebuilt.touches(base, key))
            .filter_map(|key| {
                let now = bricks.get(&key)?;
                built
                    .get(&key)
                    .is_none_or(|(old, _)| !Arc::ptr_eq(old, now))
                    .then(|| (key, now.clone()))
            })
            .collect();
        if !todo.is_empty() && attempt < 3 {
            continue;
        }
        // Still racing samplers: those bricks go, and are sampled again
        // with the change shown.
        for (key, _) in todo.drain(..) {
            bricks.remove(&key);
            state.wanted.insert(key);
        }
        for (key, (old, new)) in built.drain() {
            if bricks.get(&key).is_some_and(|now| Arc::ptr_eq(now, &old)) {
                bricks.insert(key, new);
            }
        }
        drop(bricks);
        state.stale.extend(resampled.drain(..));
        commit(&mut state);
        state.changing = false;
        shared.notify_all();
        return;
    }
}

fn execute_job(shared: &Shared, job: Job) {
    match job {
        Job::Change(change, base, pending) => make_change(shared, change, base, pending),
        Job::Watch(id, query, generation, planet) => {
            let answer = query.answer(&planet);
            let mut state = shared.state.lock().expect("queries");
            if state
                .watches
                .get(&id)
                .is_some_and(|(_, g)| *g == generation)
            {
                state.watched.insert(id, (query, answer));
            }
        }
        Job::Ask(ticket, query, planet) => {
            let answer = query.answer(&planet);
            let mut state = shared.state.lock().expect("queries");
            state.answers.insert(ticket, answer);
            if state.answers.len() as u64 > ANSWERS_KEPT {
                let oldest = ticket.0.saturating_sub(ANSWERS_KEPT);
                state.answers.retain(|kept, _| kept.0 > oldest);
            }
        }
        Job::List(id, center, radius, planet) => {
            listed(shared, id, region(&planet, center, radius))
        }
        Job::Brick(key, planet, pending, epoch) => sample(shared, key, &planet, &pending, epoch),
    }
}

fn work(shared: &Shared, ctx: &helio_tasks::TaskContext) {
    loop {
        let job = {
            let mut state = shared.state.lock().expect("queries");
            loop {
                if state.stop {
                    return;
                }
                if let Some(job) = take(&mut state, shared) {
                    break job;
                }
                state = ctx.wait(|| shared.work.wait(state).expect("queries"));
            }
        };
        execute_job(shared, job);
    }
}

fn pool_work(pool: &PoolShared, ctx: &helio_tasks::TaskContext) {
    loop {
        let seen = *pool.wake.seq.lock().expect("pool wake");
        if pool.stop.load(Ordering::Acquire) {
            return;
        }
        let volumes = pool.volumes.read().expect("pool volumes").clone();
        if !volumes.is_empty() {
            let start = pool.cursor.fetch_add(1, Ordering::Relaxed) % volumes.len();
            let mut taken = None;
            for offset in 0..volumes.len() {
                let shared = &volumes[(start + offset) % volumes.len()];
                let mut state = shared.state.lock().expect("queries");
                if !state.stop {
                    if let Some(job) = take(&mut state, shared) {
                        taken = Some((shared.clone(), job));
                        break;
                    }
                }
            }
            if let Some((shared, job)) = taken {
                execute_job(&shared, job);
                continue;
            }
        }
        let seq = pool.wake.seq.lock().expect("pool wake");
        if *seq == seen && !pool.stop.load(Ordering::Acquire) {
            drop(ctx.wait(|| pool.wake.cond.wait(seq).expect("pool wake")));
        }
    }
}

/// Samples brick `key` from `planet` with `pending` (shown ahead of it)
/// applied, and inserts it once it holds exactly what reads show: edits
/// shown while it was sampled are applied first (no lock held); a world
/// replaced meanwhile (`epoch`) drops it.
fn sample(shared: &Shared, key: BrickKey, planet: &Planet, pending: &[Brush], epoch: u64) {
    let grid = planet.grid();
    let mut brick = Brick::sample(planet, key, shared.tick.load(Ordering::Relaxed));
    if !pending.is_empty() {
        brick.apply(grid, key, &Stamps::new(grid, pending));
    }
    let mut have = planet.edits().len() + pending.len();
    loop {
        let mut state = shared.state.lock().expect("queries");
        if state.epoch != epoch {
            // Sampled from a world since replaced: wanted from the new one.
            state.sampling.remove(&key);
            state.wanted.insert(key);
            return;
        }
        let shown = state.visible();
        if shown == have {
            state.sampling.remove(&key);
            if !std::ptr::eq(&*state.planet, planet) {
                state.stale.insert(key);
            }
            if state.changing {
                state.inserted.push(key);
            }
            let kept = {
                let mut bricks = shared.bricks.write().expect("bricks");
                bricks.insert(key, Arc::new(brick));
                bricks.len()
            };
            // With no focus that moves, this is what tells old from new.
            state.came += 1;
            if state.came.is_multiple_of(shared.budget / 16) {
                shared.tick.fetch_add(1, Ordering::Relaxed);
            }
            // It goes over all of them, so many go at once: again when a
            // quarter of the budget came since.
            if kept > state.kept.max(shared.budget) + shared.budget / 4 {
                // Others leave it to this one.
                state.kept = kept;
                let keep = Kept::of(&state);
                drop(state);
                evict(shared, &keep, shared.tick.load(Ordering::Relaxed));
                let left = shared.bricks.read().expect("bricks").len();
                shared.state.lock().expect("queries").kept = left;
            }
            return;
        }
        let Some(newer) = (have..shown)
            .map(|i| state.brush(i))
            .collect::<Option<Vec<Brush>>>()
        else {
            // Shown brushes since sealed: sampled again.
            state.sampling.remove(&key);
            state.wanted.insert(key);
            return;
        };
        drop(state);
        brick.apply(grid, key, &Stamps::new(grid, &newer));
        have = shown;
    }
}

/// The next job: the next change, watches, then asks, then the wanted
/// brick nearest a focus, then stale bricks.
fn take(state: &mut State, shared: &Shared) -> Option<Job> {
    if !state.changing {
        if let Some(change) = state.changes.pop_front() {
            // Edits made one after another show together.
            let change = match change {
                Change::Edit(mut brushes) => {
                    while let Some(Change::Edit(more)) = state.changes.front_mut() {
                        brushes.append(more);
                        state.changes.pop_front();
                    }
                    Change::Edit(brushes)
                }
                publish => publish,
            };
            state.changing = true;
            state.inserted.clear();
            return Some(Job::Change(
                change,
                state.planet.clone(),
                state.pending.clone(),
            ));
        }
    }
    let planet = state.planet.clone();
    // A focus that moved: its bricks, before any is taken.
    if let Some(id) = state.listing.iter().next().copied() {
        state.listing.remove(&id);
        match state.foci.get(&id) {
            Some(focus) => return Some(Job::List(id, focus.center, focus.radius, planet)),
            None => state.listings -= 1,
        }
    }
    let due = state
        .watches
        .iter()
        .find(|(id, (_, generation))| state.watch_taken.get(id) != Some(generation))
        .map(|(id, (query, generation))| (*id, *query, *generation));
    if let Some((id, query, generation)) = due {
        // One worker takes each generation.
        state.watch_taken.insert(id, generation);
        return Some(Job::Watch(id, query, generation, planet));
    }
    if let Some((ticket, query)) = state.asks.pop_front() {
        return Some(Job::Ask(ticket, query, planet));
    }
    let key = {
        let resident = shared.bricks.read().expect("bricks");
        let foci = &state.foci;
        state.wanted.take_nearest(
            |key| {
                let c = key.center(&planet);
                foci.values()
                    .map(|f| c.distance(f.center))
                    .fold(f64::INFINITY, f64::min)
            },
            |key| resident.contains_key(key),
        )
    };
    let nearest = |keys: &FxHashSet<BrickKey>| {
        keys.iter()
            .map(|key| {
                let c = key.center(&planet);
                let d = state
                    .foci
                    .values()
                    .map(|f| c.distance(f.center))
                    .fold(f64::INFINITY, f64::min);
                (d, *key)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, key)| key)
    };
    let key = key.or_else(|| {
        let k = nearest(&state.stale)?;
        state.stale.remove(&k);
        Some(k)
    })?;
    state.sampling.insert(key);
    Some(Job::Brick(key, planet, state.pending.clone(), state.epoch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_recipe::FeatureRecipe;
    use crate::layers::TerrainLayers;
    use crate::{BrushShape, PlanetRecipe};

    fn earth() -> Planet {
        Planet::new(PlanetRecipe {
            voxel_size_m: 0.1,
            terrain: TerrainLayers::earth().source(7),
            features: FeatureRecipe::earth().grow(0.1, 7),
            ..Default::default()
        })
        .unwrap()
    }

    /// A brick on steep ground holds the slope beside its middle column, not
    /// only the ground under it: resident bricks are the world's own cells.
    #[test]
    fn bricks_on_steep_ground_are_the_worlds_cells() {
        let planet = Planet::new(PlanetRecipe {
            radius_m: 1_737_000.0,
            terrain: TerrainLayers::moon().source(7),
            ..Default::default()
        })
        .unwrap();
        let mut steep = 0;
        for n in 0..6000 {
            let (z, a) = (
                1.0 - (f64::from(n) + 0.5) / 3000.0,
                f64::from(n) * 2.399_963,
            );
            let s = (1.0 - z * z).sqrt();
            let foot = planet.surface_point(DVec3::new(s * a.cos(), z, s * a.sin()), 0.0);
            let (c, _) = planet.grid().locate(foot);
            let top = planet.column_top(c.face, c.i, c.j, 0);
            let rise = planet.column_top(c.face, c.i + 8, c.j, 0) - top;
            if rise < 8 {
                continue;
            }
            steep += 1;
            let mut key = BrickKey::of(Cell::new(c.face, c.i + 8, c.j, top));
            for _ in 0..4 {
                let brick = Brick::sample(&planet, key, 0);
                let cells = planet.sample_brick(key.face, key.origin(), QUERY_BRICK, true);
                for (index, cell) in cells.iter().enumerate() {
                    assert_eq!(
                        brick.solid(index, Matter::All),
                        cell.kind() == 1,
                        "{key:?} cell {index}, a rise of {rise}"
                    );
                }
                key.k += 1;
            }
        }
        assert!(steep >= 20, "{steep} steep places");
    }

    /// A point 1.7 m over the ground in a forest: 10 cells along its face's `i`
    /// and 5 along its `j` from a tree's trunk.
    fn forest(planet: &Planet) -> DVec3 {
        let grid = planet.grid();
        (0..64)
            .find_map(|t| {
                let a = f64::from(t) * 0.37;
                let dir = DVec3::new(a.cos(), 0.8 + 0.1 * (a * 1.3).sin(), a.sin()).normalize();
                let above = dir * planet.outer_radius();
                let ground = planet.surface_point_of(above, 0.0, Matter::Ground);
                let crown = planet.surface_point_of(above, 0.0, Matter::All).length();
                if crown - ground.length() < 5.0 {
                    return None;
                }
                // Its trunk, within a crown's reach.
                let (c, _) = grid.locate(ground);
                let trunk = (-40..40)
                    .flat_map(|dj| (-40..40).map(move |di| (c.i + di, c.j + dj)))
                    .find(|&(i, j)| {
                        let cell = Cell::new(c.face, i, j, planet.terrain_top(c.face, i, j) + 15);
                        planet.solid_of(cell, Matter::All) && !planet.solid_of(cell, Matter::Ground)
                    })?;
                let beside = grid.cell_center(Cell::new(c.face, trunk.0 + 10, trunk.1 + 5, c.k));
                Some(planet.surface_point_of(beside, 1.7, Matter::Ground))
            })
            .expect("a forest")
    }

    /// Until every change shows and every brick is resident.
    fn settle(queries: &WorldQueries) {
        let started = Instant::now();
        while queries.editing() > 0 || queries.loading() > 0 {
            assert!(
                started.elapsed() < Duration::from_secs(120),
                "bricks still loading: {}",
                queries.loading()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn ready<T: Copy + std::fmt::Debug>(read: impl Fn() -> Resident<T>) -> T {
        let started = Instant::now();
        loop {
            if let Resident::Ready(v) = read() {
                return v;
            }
            assert!(
                started.elapsed() < Duration::from_secs(60),
                "never resident"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Two placed volumes, a turned Earth and a block over its ground, read
    /// by world positions: rays and solid points are the exact casts'
    /// (`Volumes`, each in its frame), the block's hits nearer than the
    /// ground's, once their bricks are resident.
    #[test]
    fn volume_reads_are_the_volumes_exact_answers() {
        use crate::volume::{VolumeTransform, Volumes, VoxelVolume};
        let earth = Arc::new(earth());
        let place = VolumeTransform::new(
            DVec3::new(-4.0e6, 9.0e6, 2.5e5),
            glam::DQuat::from_axis_angle(DVec3::new(1.0, -0.3, 0.6).normalize(), 0.9),
        );
        let ground = earth.surface_point(DVec3::new(0.3, 0.9, -0.2).normalize(), 0.0);
        let up = ground.normalize();
        let mut block = Planet::new(PlanetRecipe {
            shape: crate::grid::Shape::Plane,
            plane_size_m: 12.8,
            terrain: TerrainLayers::flat_at(1.0).source(3),
            ..Default::default()
        })
        .unwrap();
        block
            .apply(crate::Brush {
                center: [0.0, 2.0, 0.0],
                radius: 1.0,
                shape: BrushShape::Cube,
                op: BrushOp::Add,
                material: material::PLANKS,
                height: 0.0,
            })
            .unwrap();
        let block_place = VolumeTransform::new(
            place.to_world(ground + up * 6.0),
            place.rotation * glam::DQuat::from_rotation_arc(DVec3::Y, up),
        );
        let volumes = Volumes::new(vec![
            VoxelVolume::new(1, earth.clone(), place),
            VoxelVolume::new(2, Arc::new(block), block_place),
        ]);
        let mut queries = VolumeQueries::new(4);
        for v in &volumes.volumes {
            queries.set_volume(v.id, v.planet.clone(), v.transform);
        }
        let eye = place.to_world(ground + up * 14.0 + up.any_orthonormal_vector() * 9.0);
        queries.focus(1, eye, 24.0);
        let started = Instant::now();
        while queries.loading() > 0 {
            assert!(
                started.elapsed() < Duration::from_secs(120),
                "bricks still loading"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let target = place.to_world(ground + up * 2.0);
        let mut by_volume = [0; 3];
        for n in 0..64 {
            let a = f64::from(n) * 0.61;
            let aim = target
                + place.dir_to_world(up.any_orthonormal_vector() * (a.cos() * 7.0))
                + place.dir_to_world(up.cross(up.any_orthonormal_vector()) * (a.sin() * 7.0));
            let dir = (aim - eye).normalize();
            let exact = volumes.raycast(eye, dir, 22.0, Matter::All);
            let read = ready(|| queries.raycast(eye, dir, 22.0, Matter::All));
            assert_eq!(
                read.map(|h| (h.id, h.hit.cell)),
                exact.map(|h| (h.id, h.hit.cell)),
                "ray {n}"
            );
            by_volume[exact.map_or(0, |h| h.id as usize)] += 1;
            if let Some(h) = exact {
                // Just inside the hit cell: solid there.
                let inside = eye + dir * (h.hit.distance + 0.02);
                assert_eq!(
                    ready(|| queries.solid_at(inside, Matter::All)),
                    volumes.solid(inside, Matter::All)
                );
            }
        }
        assert!(by_volume[1] > 4 && by_volume[2] > 4, "{by_volume:?}");
    }

    /// Around a focus in a forest, every read is the planet's own answer:
    /// cells with and without their features, materials and rays.
    #[test]
    fn reads_over_bricks_are_the_planets_answers() {
        let planet = Arc::new(earth());
        let eye = forest(&planet);
        let queries = WorldQueries::new(planet.clone(), 4);
        queries.focus(1, eye, 6.0);
        settle(&queries);
        assert!(queries.resident() > 50, "{} bricks", queries.resident());
        let (cell, _) = planet.grid().locate(eye);
        let mut features = 0;
        for di in -20..20 {
            for dk in -30..10 {
                let c = Cell::new(cell.face, cell.i + di, cell.j + di / 2, cell.k + dk);
                let all = queries.solid(c, Matter::All).ready().expect("resident");
                assert_eq!(all, planet.solid_of(c, Matter::All), "{c:?}");
                assert_eq!(
                    queries.solid(c, Matter::Ground).ready(),
                    Some(planet.solid_of(c, Matter::Ground)),
                    "{c:?}"
                );
                assert_eq!(
                    queries.material(c).ready(),
                    Some(planet.material(c)),
                    "{c:?}"
                );
                features += u32::from(all != planet.solid_of(c, Matter::Ground));
            }
        }
        assert!(features > 0, "the forest has features");
        let up = planet.grid().up(eye);
        let side = up.any_orthonormal_vector();
        for n in 0..32 {
            let a = f64::from(n) * 0.4;
            let d = (side * a.cos() + up.cross(side) * a.sin() - up * 0.3).normalize();
            for matter in [Matter::All, Matter::Ground] {
                let read = queries
                    .raycast(eye, d, 5.0, matter)
                    .ready()
                    .expect("within the focus");
                assert_eq!(
                    read,
                    planet.raycast_of(eye, d, 5.0, matter),
                    "ray {n} {matter:?}"
                );
            }
        }
        // Past the focus a ray is pending, and asked: answered later.
        let far = eye + side * 40.0;
        assert_eq!(
            queries.solid(planet.grid().locate(far).0, Matter::All),
            Resident::Pending
        );
        let c = planet.grid().locate(far).0;
        assert_eq!(
            ready(|| queries.solid(c, Matter::All)),
            planet.solid_of(c, Matter::All)
        );
    }

    /// A snapshot far ahead of the last (more edits than its history lists
    /// one by one) samples the bricks they touched again and keeps the rest.
    #[test]
    fn a_snapshot_many_edits_ahead_keeps_the_bricks_they_did_not_touch() {
        let mut planet = Planet::new(PlanetRecipe {
            shape: crate::grid::Shape::Plane,
            plane_size_m: 512.0,
            terrain: TerrainLayers::earth().source(7),
            ..Default::default()
        })
        .unwrap();
        let ground = planet.surface_point(DVec3::ZERO, 0.0);
        let dig = |at: DVec3, radius: f64| Brush {
            center: at.to_array(),
            radius,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        planet.apply(dig(ground + DVec3::X * 2.0, 0.4)).unwrap();
        let queries = WorldQueries::new(Arc::new(planet.clone()), 4);
        queries.focus(1, ground, 6.0);
        settle(&queries);
        let resident = |queries: &WorldQueries| queries.shared.bricks.read().unwrap().clone();
        let before = resident(&queries);
        // Shown ahead and never in a snapshot: void in the next one.
        queries.edit(&[dig(ground - DVec3::X * 2.0, 0.4)]);
        // A hundred small digs far off, three here and one large.
        for n in 0..100 {
            planet
                .apply(dig(
                    ground + DVec3::new(100.0 + f64::from(n) * 0.3, 0.0, 0.0),
                    0.2,
                ))
                .unwrap();
        }
        for n in 0..3 {
            planet
                .apply(dig(ground + DVec3::Z * f64::from(n), 0.3))
                .unwrap();
        }
        planet.apply(dig(ground - DVec3::Z * 34.0, 17.0)).unwrap();
        for n in 0..100 {
            planet
                .apply(dig(
                    ground + DVec3::new(140.0 + f64::from(n) * 0.3, 0.0, 0.0),
                    0.2,
                ))
                .unwrap();
        }
        queries.publish(Arc::new(planet.clone()));
        let started = Instant::now();
        while queries.editing() > 0 {
            assert!(started.elapsed() < Duration::from_secs(120));
            std::thread::sleep(Duration::from_millis(1));
        }
        let after = resident(&queries);
        let kept = before
            .iter()
            .filter(|(key, brick)| after.get(key).is_some_and(|now| Arc::ptr_eq(now, brick)))
            .count();
        assert_eq!(after.len(), before.len());
        assert!(kept * 2 > before.len(), "{kept} of {} kept", before.len());
        for (key, brick) in &after {
            let cells = planet.sample_brick(key.face, key.origin(), QUERY_BRICK, true);
            for (index, cell) in cells.iter().enumerate() {
                assert_eq!(
                    brick.solid(index, Matter::All),
                    cell.kind() == 1,
                    "{key:?} {index}"
                );
            }
        }
    }

    /// A snapshot whose dunes the wind moved samples the bricks that hold
    /// their ground again, after edits too, and keeps the rest.
    #[test]
    fn a_snapshot_with_moved_dunes_keeps_the_bricks_they_did_not_reach() {
        let mut planet = Planet::new(PlanetRecipe {
            shape: crate::grid::Shape::Plane,
            plane_size_m: 5_000.0,
            terrain: dune_sea().source(7),
            ..Default::default()
        })
        .unwrap();
        let ground = planet.surface_point(DVec3::ZERO, 0.0);
        planet
            .apply(Brush {
                center: ground.to_array(),
                radius: 0.6,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
        let queries = WorldQueries::new(Arc::new(planet.clone()), 4);
        queries.focus(1, ground, 6.0);
        settle(&queries);
        let resident = |queries: &WorldQueries| queries.shared.bricks.read().unwrap().clone();
        let mut before = resident(&queries);
        for metres in [0.4, 3.0, 11.0] {
            planet.set_dunes_moved(metres);
            let started = Instant::now();
            queries.publish(Arc::new(planet.clone()));
            while queries.editing() > 0 {
                assert!(started.elapsed() < Duration::from_secs(120));
                std::thread::sleep(Duration::from_millis(1));
            }
            let after = resident(&queries);
            let kept = before
                .iter()
                .filter(|(key, brick)| after.get(key).is_some_and(|now| Arc::ptr_eq(now, brick)))
                .count();
            eprintln!(
                "{metres} m: {kept} of {} bricks kept, {:.1} ms",
                before.len(),
                started.elapsed().as_secs_f64() * 1e3
            );
            assert_eq!(after.len(), before.len());
            assert!(kept * 2 > before.len() && kept < before.len());
            for (key, brick) in &after {
                let cells = planet.sample_brick(key.face, key.origin(), QUERY_BRICK, true);
                for (index, cell) in cells.iter().enumerate() {
                    assert_eq!(
                        brick.solid(index, Matter::All),
                        cell.kind() == 1,
                        "{key:?} {index}"
                    );
                }
            }
            before = after;
        }
    }

    /// Dunes everywhere, 5 m high.
    fn dune_sea() -> TerrainLayers {
        use crate::layers::{Layer, LayerKind};
        let mut stack = TerrainLayers::desert();
        stack.layers = vec![Layer {
            height_m: 5.0,
            scale_km: 0.05,
            coverage: 1.0,
            ratio3: 1.0,
            ..Layer::new(LayerKind::Dunes)
        }];
        stack
    }

    /// An edit shows once made (before its snapshot), as a whole; the
    /// snapshot that holds it re-samples its bricks to the planet's own
    /// cells.
    #[test]
    fn edits_show_before_and_settle_on_their_snapshot() {
        let mut planet = earth();
        let eye = forest(&planet);
        let queries = WorldQueries::new(Arc::new(planet.clone()), 2);
        queries.focus(1, eye, 4.0);
        settle(&queries);
        let up = planet.grid().up(eye);
        let ground = planet.surface_point_of(eye, 0.0, Matter::Ground) - up * 0.3;
        let dig = Brush {
            center: ground.to_array(),
            radius: 0.8,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        let block = Brush {
            center: (eye + up.any_orthonormal_vector() * 1.0).to_array(),
            radius: 0.3,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: 9,
            height: 0.0,
        };
        let (dug, built) = (
            planet.grid().locate(ground).0,
            planet.grid().locate(DVec3::from_array(block.center)).0,
        );
        assert!(planet.solid(dug) && !planet.solid(built));
        queries.edit(&[dig]);
        queries.edit(&[block]);
        settle(&queries);
        assert_eq!(queries.solid(dug, Matter::All), Resident::Ready(false));
        assert_eq!(queries.solid(built, Matter::All), Resident::Ready(true));
        assert_eq!(queries.material(built), Resident::Ready(9));
        planet.apply(dig).unwrap();
        planet.apply(block).unwrap();
        let exact = |queries: &WorldQueries, planet: &Planet| {
            let (cell, _) = planet.grid().locate(eye);
            for di in -12..12 {
                for dk in -20..12 {
                    let c = Cell::new(cell.face, cell.i + di, cell.j, cell.k + dk);
                    assert_eq!(
                        queries.solid(c, Matter::All).ready(),
                        Some(planet.solid(c)),
                        "{c:?}"
                    );
                    assert_eq!(
                        queries.material(c).ready(),
                        Some(planet.material(c)),
                        "{c:?}"
                    );
                }
            }
        };
        // Bricks edited ahead of the snapshot are already its cells.
        exact(&queries, &planet);
        queries.publish(Arc::new(planet.clone()));
        settle(&queries);
        exact(&queries, &planet);
        // A snapshot with a brush never shown (another editor's) shows it.
        let pit = Brush {
            center: (ground - up.any_orthonormal_vector() * 1.5).to_array(),
            radius: 0.6,
            shape: BrushShape::Cube,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        planet.apply(pit).unwrap();
        queries.publish(Arc::new(planet.clone()));
        settle(&queries);
        exact(&queries, &planet);
    }

    /// While edits and an undo are made, every read sees the world before or
    /// after each one, never part of one: a ray through a block across
    /// several bricks hits its front or nothing new, never a brick behind.
    #[test]
    fn a_change_shows_whole_or_not_at_all() {
        use std::sync::atomic::AtomicBool;
        let planet = Arc::new(earth());
        let eye = forest(&planet);
        let up = planet.grid().up(eye);
        let ahead = up.any_orthonormal_vector();
        let side = up.cross(ahead);
        // A 2.4 m block 3.5 m ahead, through the eye's height: two bricks
        // and more deep.
        let block = Brush {
            center: (eye + ahead * 3.5).to_array(),
            radius: 1.2,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: 9,
            height: 0.0,
        };
        let mut built = (*planet).clone();
        built.apply(block).unwrap();
        let built = Arc::new(built);
        let rays: Vec<DVec3> = (0..24)
            .map(|n| {
                let a = f64::from(n) / 24.0 - 0.5;
                (ahead + side * (a * 0.5) - up * (0.05 + 0.1 * (f64::from(n) * 0.7).sin().abs()))
                    .normalize()
            })
            .collect();
        let answers: Vec<_> = rays
            .iter()
            .map(|d| {
                (
                    planet.raycast_of(eye, *d, 6.0, Matter::All),
                    built.raycast_of(eye, *d, 6.0, Matter::All),
                )
            })
            .collect();
        assert!(
            answers.iter().filter(|(a, b)| a != b).count() > 8,
            "the block changes most rays"
        );
        let queries = Arc::new(WorldQueries::new(planet.clone(), 3));
        queries.focus(1, eye, 7.0);
        settle(&queries);
        let stop = Arc::new(AtomicBool::new(false));
        let probe = {
            let (queries, stop, rays, answers) =
                (queries.clone(), stop.clone(), rays.clone(), answers.clone());
            std::thread::spawn(move || {
                let (mut reads, mut seen_after) = (0, false);
                while !stop.load(Ordering::Relaxed) {
                    for (d, (before, after)) in rays.iter().zip(&answers) {
                        let read = queries
                            .raycast(eye, *d, 6.0, Matter::All)
                            .ready()
                            .expect("resident");
                        assert!(
                            read == *before || read == *after,
                            "a ray saw part of a change: {read:?}, before {before:?}, after {after:?}"
                        );
                        seen_after |= before != after && read == *after;
                        reads += 1;
                    }
                }
                (reads, seen_after)
            })
        };
        for _ in 0..3 {
            queries.edit(&[block]);
            settle(&queries);
            queries.publish(built.clone());
            settle(&queries);
            // An undo.
            queries.publish(planet.clone());
            settle(&queries);
        }
        stop.store(true, Ordering::Relaxed);
        let (reads, seen_after) = probe.join().unwrap();
        assert!(
            reads > 100 && seen_after,
            "{reads} reads, the block seen {seen_after}"
        );
        for (d, (before, _)) in rays.iter().zip(&answers) {
            assert_eq!(
                queries.raycast(eye, *d, 6.0, Matter::All),
                Resident::Ready(*before)
            );
        }
    }

    /// Asks and watches are answered off the frame, against the latest
    /// snapshot.
    #[test]
    fn asks_and_watches_are_answered() {
        let planet = Arc::new(earth());
        let eye = forest(&planet);
        let queries = WorldQueries::new(planet.clone(), 2);
        let up = planet.grid().up(eye);
        let ray = Query::Ray {
            origin: eye,
            direction: up.any_orthonormal_vector(),
            max: 100.0,
            matter: Matter::All,
        };
        let ticket = queries.ask(ray);
        let answer = ready(|| {
            queries
                .answer(ticket)
                .map_or(Resident::Pending, Resident::Ready)
        });
        assert_eq!(answer, ray.answer(&planet));
        queries.watch(
            7,
            Query::Height {
                at: eye,
                matter: Matter::Ground,
            },
        );
        let (query, height) = ready(|| {
            queries
                .watched(7)
                .map_or(Resident::Pending, Resident::Ready)
        });
        assert_eq!(
            height,
            Answer::Height(planet.ground_height_of(eye, Matter::Ground))
        );
        assert_eq!(
            query,
            Query::Height {
                at: eye,
                matter: Matter::Ground
            }
        );
        let higher = eye + up * 10.0;
        queries.watch(
            7,
            Query::Height {
                at: higher,
                matter: Matter::Ground,
            },
        );
        let height = ready(|| match queries.watched(7) {
            Some((Query::Height { at, .. }, answer)) if at == higher => Resident::Ready(answer),
            _ => Resident::Pending,
        });
        assert_eq!(
            height,
            Answer::Height(planet.ground_height_of(higher, Matter::Ground))
        );
    }

    #[test]
    fn volume_queries_shares_one_worker_pool_across_volumes() {
        use crate::volume::VolumeTransform;
        let slab = Arc::new(
            Planet::new(PlanetRecipe {
                shape: crate::grid::Shape::Plane,
                plane_size_m: 12.8,
                terrain: TerrainLayers::flat_at(1.0).source(3),
                ..Default::default()
            })
            .unwrap(),
        );
        let mut queries = VolumeQueries::new(2);
        assert_eq!(queries.worker_count(), 0);
        for n in 0..6u64 {
            let pos = DVec3::new((n as f64) * 30.0, 0.0, 0.0);
            queries.set_volume(n + 1, slab.clone(), VolumeTransform::from_position(pos));
        }
        assert_eq!(queries.worker_count(), 2);

        for n in 0..6u64 {
            let center = DVec3::new((n as f64) * 30.0, 2.0, 0.0);
            queries.focus(n + 1, center, 4.0);
        }
        let started = Instant::now();
        while queries.loading() > 0 {
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "pooled volumes still loading: {}",
                queries.loading()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        for n in 0..6u64 {
            let origin = DVec3::new((n as f64) * 30.0, 4.0, 0.0);
            let hit = ready(|| queries.raycast(origin, DVec3::NEG_Y, 10.0, Matter::All))
                .expect("slab hit");
            assert_eq!(hit.id, n + 1);
        }
        queries.remove_volume(3);
        assert_eq!(queries.worker_count(), 2);
        assert!(queries.volume(3).is_none());
        let hit =
            ready(|| queries.raycast(DVec3::new(150.0, 4.0, 0.0), DVec3::NEG_Y, 10.0, Matter::All))
                .expect("remaining slab hit");
        assert_eq!(hit.id, 6);
    }

    /// The nearest a focus come first; with none, those asked for first; at the
    /// end those that nobody asks for any more.
    #[test]
    fn wanted_bricks_come_in_the_order_they_are_needed() {
        let key = |i: i32| BrickKey {
            face: 0,
            i,
            j: 0,
            k: 0,
        };
        let take = |wanted: &mut Wanted, distance: fn(&BrickKey) -> f64| {
            std::iter::from_fn(|| wanted.take_nearest(distance, |_| false))
                .map(|key| key.i)
                .collect::<Vec<_>>()
        };
        let far = |_: &BrickKey| f64::INFINITY;
        let now = Instant::now();
        let mut wanted = Wanted::default();
        for i in 0..200 {
            assert!(wanted.read(key(i), now));
        }
        // It is taken from while they are asked for again: the first stay first.
        for i in 0..100 {
            assert!(!wanted.read(key(i), now));
        }
        let taken = take(&mut wanted, far);
        assert_eq!(taken, (0..200).collect::<Vec<_>>());

        let Some(long_ago) = now.checked_sub(NEEDED * 2) else {
            return;
        };
        for i in 0..100 {
            wanted.read(key(i), long_ago);
        }
        for i in 100..200 {
            wanted.read(key(i), Instant::now());
        }
        // Asked for again after a while, it is needed again.
        assert!(wanted.read(key(50), Instant::now()));
        let taken = take(&mut wanted, far);
        assert_eq!(taken[..100], (100..200).collect::<Vec<_>>());
        assert_eq!((taken[100], taken.len()), (50, 200));

        for i in 0..200 {
            wanted.insert(key(i));
        }
        let near = take(&mut wanted, |key| -f64::from(key.i));
        assert_eq!(near, (0..200).rev().collect::<Vec<_>>());
    }

    /// Who flies on for hours asks for ever more bricks: those behind go, with no
    /// focus either.
    #[test]
    fn bricks_over_the_budget_go() {
        let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
        let foot = planet.surface_point(DVec3::Z, 0.0);
        let high = foot + planet.grid().up(foot) * 9000.0;
        let first = BrickKey::of(planet.grid().locate(high).0);
        let queries = WorldQueries::new(planet, 2);
        let budget = queries.shared.budget;
        let row = |n: i32| -> Vec<_> {
            let brick = |i| BrickKey {
                i: first.i + i % 100,
                j: first.j + n * 10 + i / 100,
                ..first
            };
            (0..1000).map(brick).collect()
        };
        let rows = budget as i32 / 1000 * 3 / 2;
        for n in 0..rows {
            queries.want(&row(n));
            while queries.loading() > 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(queries.resident() <= budget + budget / 4 + 1);
        let bricks = queries.shared.bricks.read().unwrap();
        let there = |n: i32| row(n).iter().filter(|key| bricks.contains_key(key)).count();
        assert_eq!((there(0), there(rows - 1)), (0, 1000));
    }

    /// A brick told to be open has no cell in it, and those high over the ground
    /// are told, whatever hangs or was built there.
    #[test]
    fn open_bricks_have_no_cells() {
        let mut planet = earth();
        let foot = forest(&planet);
        let up = planet.grid().up(foot);
        planet
            .apply(Brush {
                center: (foot + up * 90.0).into(),
                radius: 1.0,
                height: 0.0,
                op: BrushOp::Add,
                material: material::STONE,
                shape: BrushShape::Sphere,
            })
            .unwrap();
        let (mut open, mut high) = (0, 0);
        for aside in [-8.0, 0.0, 8.0, 500.0] {
            let place = foot + up.any_orthonormal_vector() * aside;
            let ground = planet.surface_point_of(place, 0.0, Matter::Ground);
            for n in 0..90 {
                let over = f64::from(n) * 1.6;
                let at = ground + up * over;
                let key = BrickKey::of(planet.grid().locate(at).0);
                high += u32::from(over > 100.0);
                if !key.is_open(&planet) {
                    continue;
                }
                open += u32::from(over > 100.0);
                let cells = planet.sample_brick(key.face, key.origin(), QUERY_BRICK, true);
                assert!(cells.iter().all(|c| c.all <= 0), "{key:?}, {over} m up");
            }
        }
        assert_eq!(open, high);
    }

    /// The bricks of a box are those whose cells are in it, on a face's middle
    /// and over its edges.
    #[test]
    fn a_box_has_the_bricks_in_it() {
        let planet = earth();
        for way in [
            DVec3::new(0.1, 1.0, 0.3),
            DVec3::new(-0.6, 0.2, 1.0),
            DVec3::new(1.0, 1.0, 0.2),
            DVec3::new(1.0, 1.0, 1.0),
        ] {
            let at = planet.surface_point(way.normalize(), 1.0);
            let half = DVec3::new(3.0, 1.0, 7.0);
            let boxed: FxHashSet<_> = boxed(&planet, at - half, at + half).into_iter().collect();
            for x in -6..=6 {
                for y in -6..=6 {
                    for z in -20..=20 {
                        let p = IVec3::new(x, y, z).as_dvec3() / DVec3::new(6.0, 6.0, 20.0);
                        let key = BrickKey::of(planet.grid().locate(at + p * half).0);
                        assert!(boxed.contains(&key), "{key:?} at {p} of {way}");
                    }
                }
            }
        }
    }

    /// A box at a planet's middle, or a few metres beside it, where its columns
    /// meet, lists a limited number of bricks.
    #[test]
    fn a_box_near_the_middle_of_a_planet_is_bounded() {
        let planet = earth();
        let half = DVec3::splat(3.0);
        for at in [DVec3::ZERO, DVec3::new(5.0, 2.0, 1.0), DVec3::Y * 1000.0] {
            let keys = boxed(&planet, at - half, at + half);
            assert!(keys.len() <= DEEP_BRICKS as usize, "{} at {at}", keys.len());
        }
        // Halfway down and at the ground it is listed as ever.
        let ground = planet.surface_point(DVec3::Y, 0.0);
        for at in [ground, ground * 0.6] {
            assert!(!boxed(&planet, at - half, at + half).is_empty(), "{at}");
        }
        // What a very large or fast body asks for near the ground is listed
        // whole, however many bricks that is: with none it would fall through.
        let half = DVec3::splat(40.0);
        let keys = boxed(&planet, ground - half, ground + half);
        assert!(keys.len() > DEEP_BRICKS as usize, "{}", keys.len());
        let under = BrickKey::of(planet.grid().locate(ground - DVec3::Y * 0.05).0);
        assert!(keys.contains(&under));
    }

    #[test]
    fn evicting_does_not_wait_for_the_state_reads_ask_through() {
        let planet = Arc::new(earth());
        let shared = WorldQueries::new_shared(planet.clone(), None);
        let over = shared.budget + 100;
        {
            let mut bricks = shared.bricks.write().expect("bricks");
            let brick = Arc::new(Brick::sample(
                &planet,
                BrickKey {
                    face: 0,
                    i: 0,
                    j: 0,
                    k: 0,
                },
                0,
            ));
            for i in 0..over as i32 {
                let key = BrickKey {
                    face: 0,
                    i,
                    j: 0,
                    k: 0,
                };
                bricks.insert(key, brick.clone());
            }
        }
        let keep = Kept::of(&shared.state.lock().expect("queries"));
        // Held as a read on the game thread holds it: eviction goes on.
        let state = shared.state.lock().expect("queries");
        let (done, finished) = std::sync::mpsc::channel();
        let other = shared.clone();
        std::thread::spawn(move || {
            evict(&other, &keep, 1);
            done.send(()).expect("the test waits");
        });
        finished
            .recv_timeout(Duration::from_secs(30))
            .expect("eviction waited for the state lock");
        drop(state);
        assert_eq!(shared.bricks.read().expect("bricks").len(), shared.budget);
    }
}
