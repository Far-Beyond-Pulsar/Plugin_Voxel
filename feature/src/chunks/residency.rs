//! Chunk residency (`docs/chunk-octree.md`): which nodes of the chunk
//! octree are drawn, generated next and released, for a moving eye.
//!
//! One rule decides: a footprint is refined while its cells project larger
//! than `lod_pixels` pixels, from the eye or from where it will be
//! `prefetch_seconds` ahead ([`OUT_OF_VIEW`] times that out of view), and
//! stays refined until they fall under [`COARSEN`] of that. Every node of a
//! footprint switches with it: a coarse cell's ground, rounded, may lie one
//! level finer in the node above or below. A footprint beyond the horizon
//! is not refined.
//!
//! One budget bounds it: when the chunks the rule wants pass it, the pixels
//! a cell may cover grow, everywhere alike, until they fit ([`Scale`]).
//! Nothing is requested past it, and what the cut left goes first.
//!
//! A footprint is refined once every chunk of its children is generated, so
//! detail arrives as whole footprints replacing their parent and nothing is
//! ever missing. What an edit makes a surface keeps showing what it was
//! (rock or air) until its chunk comes.
//!
//! Plans walk the whole cut, on a [`Worker`] thread: pure CPU logic over
//! footprints, ranges and edits. The GPU work lives in `chunks`.

use super::classify::{Class, EditView, Footprint, Kind, NodeKey, Ranges};
use super::{tile_distance, Eye, CHUNK};
use crate::grid::Grid;
use glam::DVec3;
use rustc_hash::FxHashMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanConfig {
    /// Radians a pixel spans.
    pub pixel_angle: f64,
    /// Refine while a cell would cover more pixels than this
    /// ([`SMOOTH_PIXELS`] times it in a smooth world).
    pub lod_pixels: f64,
    /// Planes: footprints farther than this are not refined (spheres
    /// refine up to the horizon).
    pub max_distance: f64,
    /// Also refine for where the eye will be this far ahead.
    pub prefetch_seconds: f64,
}

/// A smooth world's cells may cover this many times the pixels: its surface
/// is straight across a cell at most, where a block's faces show at one.
pub const SMOOTH_PIXELS: f64 = 2.0;

/// A refined footprint coarsens under this share of the pixels it was
/// refined at.
const COARSEN: f64 = 0.8;

/// Out of view (past the view cone widened by [`VIEW_GUARD`] radians), cells
/// may cover this many times the pixels: a level coarser, a quarter of the
/// chunks.
const OUT_OF_VIEW: f64 = 2.0;
const VIEW_GUARD: f64 = 0.35;

/// Levels under a measured footprint whose ranges may be estimated: a
/// margin of two of its cells is eight cells three levels down.
const GUESS_LEVELS: u8 = 3;

/// Frames a node must be out of the cut before it is evicted: longer than a
/// plan's lag (one still fading out is kept past it: `ChunkWorld::update`).
const IDLE_FRAMES: u64 = 32;

/// Frames nodes out of the cut are kept, for a cut that comes back.
pub const RELEASE_FRAMES: u64 = 300;

/// Nodes released for their age a plan at most: a flight's trail goes over
/// some frames, not in one.
const MAX_RELEASE: usize = 4096;

/// Nodes a plan refines at most, and those it coarsens: what one frame draws
/// anew. A fast flight coarsens tens of thousands at once; the footprints
/// past this keep what they are drawn as until the next plans. Each way has
/// its own, so ground that coarsens behind the eye holds none back in view.
const MAX_SWITCHES: usize = 2048;

/// Requests a plan lists at most (more than a frame generates).
pub const MAX_REQUESTS: usize = 4096;

/// A node's chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Chunk {
    /// Not generated.
    None,
    /// Generated, and found to hold nothing: drawn as air, still refined
    /// (its descendants may hold ground its coarse cells rounded away).
    Air,
    Resident,
}

/// A node of a footprint.
#[derive(Clone, Copy, Debug)]
struct Layer {
    cz: i32,
    kind: Kind,
    /// Uniform at its level, but a finer level holds something in it (a
    /// cave its cells cannot show): refined with its footprint.
    split: bool,
    chunk: Chunk,
    /// What the last plan draws it as (none: not drawn).
    drawn: Option<Kind>,
}

impl Layer {
    fn new(cz: i32) -> Self {
        Self {
            cz,
            kind: Kind::Empty,
            split: false,
            chunk: Chunk::None,
            drawn: None,
        }
    }

    /// Whether its children take its place where its footprint is refined.
    fn refines(&self) -> bool {
        self.kind == Kind::Mixed || self.split
    }

    /// Whether something may be drawn in its place now: its chunk, or the
    /// rock or air it was before an edit.
    fn shows(&self) -> bool {
        self.kind != Kind::Mixed
            || self.chunk != Chunk::None
            || matches!(self.drawn, Some(Kind::Solid | Kind::Empty))
    }
}

const NONE: u32 = u32::MAX;

/// A footprint the planner knows: a root, or a child of one that was
/// refined or wanted to be.
#[derive(Clone)]
struct Branch {
    fp: Footprint,
    parent: u32,
    children: [u32; 4],
    ranges: Ranges,
    /// Measured on the GPU (else estimated from the parent's quarter over
    /// it, or the parent's whole ranges while it is estimated too).
    exact: bool,
    /// Measured: each quarter's ranges (32x32 columns, x then y: a child's;
    /// none past a face's edge).
    quarters: [Option<Ranges>; 4],
    /// Levels under the nearest measured ancestor (0: measured, or a root):
    /// an estimate's margin doubles at each.
    guess: u8,
    /// What its nodes hold (none: to classify).
    class: Option<Class>,
    /// Its nodes: a root's, or those under its parent's that refine; by
    /// layer.
    layers: Vec<Layer>,
    /// Its children are in the cut, in its place.
    open: bool,
    /// The last plan's frame it was in the cut or wanted.
    used: u64,
}

/// How coarse a budget makes the cut: cells may cover this many times
/// `lod_pixels` (1 or more), so that the chunks wanted fit. Every plan
/// counts what each footprint would add by how coarse it is; the scale is
/// the least at which the sum fits, and falls back slowly.
#[derive(Clone, Debug)]
struct Scale {
    value: f64,
    /// Chunks wanted by footprints whose cells cover `2^(n / STEPS)` times
    /// `lod_pixels`.
    wanted: [u32; Self::BUCKETS],
    /// Chunks in the cut whatever the scale: the roots'.
    base: u32,
}

impl Scale {
    const STEPS: f64 = 8.0;
    const BUCKETS: usize = 128;

    fn new() -> Self {
        Self {
            value: 1.0,
            wanted: [0; Self::BUCKETS],
            base: 0,
        }
    }

    /// A footprint whose cells cover `error` times `lod_pixels` would add
    /// `chunks`.
    fn count(&mut self, error: f64, chunks: u32) {
        if error >= 1.0 {
            let n = (error.log2() * Self::STEPS) as usize;
            self.wanted[n.min(Self::BUCKETS - 1)] += chunks;
        }
    }

    /// The next plan's scale, for `budget` chunks, from this one's counts.
    fn settle(&mut self, budget: usize) {
        let mut sum = self.base as usize;
        let mut fits = 0;
        for n in (0..Self::BUCKETS).rev() {
            sum += self.wanted[n] as usize;
            if sum > budget {
                fits = n + 1;
                break;
            }
        }
        let least = 2f64.powf(fits as f64 / Self::STEPS);
        self.value = least.max(self.value * 0.98).max(1.0);
        self.wanted = [0; Self::BUCKETS];
        self.base = 0;
    }
}

/// Where the eye looks: nodes in view are generated first, and finer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub forward: DVec3,
    /// Cosine of the half-angle of the cone around `forward` in view.
    pub cos_half: f64,
}

/// One frame's decisions.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// Nodes drawn now and not by the last plan (or drawn as something
    /// else), and the reverse: the change of the cut, whose drawn nodes
    /// cover the world once each (air left out).
    pub added: Vec<(NodeKey, Kind)>,
    pub removed: Vec<NodeKey>,
    /// Nodes to generate, most wanted first, those of a footprint together
    /// (at most `MAX_REQUESTS`).
    pub requests: Vec<NodeKey>,
    /// Nodes waiting to be generated in all.
    pub waiting: usize,
    /// Footprints that would be refined or coarsened now wait for the next
    /// plan (`MAX_SWITCHES`).
    pub held_back: bool,
    /// Footprints the plan visited.
    pub visits: usize,
    /// Drawn footprints in view whose cells project larger than wanted, as
    /// a share of them (the refinement still to come).
    pub coarse_share: f64,
    /// Pixels the largest cell of a drawn footprint in view covers (above
    /// the finest level), and that footprint.
    pub worst_px: f64,
    pub worst: Option<Footprint>,
}

impl Plan {
    /// Whether the plan leaves nothing to the next ones: no footprint held
    /// back, and all it waits for asked for. (Nodes that find no room wait
    /// for chunks out of the cut to be idle for [`IDLE_FRAMES`].)
    fn at_rest(&self) -> bool {
        !self.held_back && self.requests.len() == self.waiting
    }
}

/// How many nodes the plans of a job may still change in the cut, each way
/// (`MAX_SWITCHES`).
#[derive(Clone, Copy, Debug)]
struct Switches {
    refined: usize,
    coarsened: usize,
}

impl Switches {
    const JOB: Self = Self {
        refined: MAX_SWITCHES,
        coarsened: MAX_SWITCHES,
    };
}

/// A plan's eyes, view and lists, for its visits.
struct Visit<'a> {
    grid: &'a Grid,
    /// The eye now, and where it will be.
    eyes: [Eye; 2],
    view: Option<View>,
    /// The view cone's cosine, widened by [`VIEW_GUARD`].
    guarded: f64,
    frame: u64,
    scale: &'a mut Scale,
    /// What the plan may still change in the cut, and whether it would have
    /// changed more.
    switches: &'a mut Switches,
    held_back: bool,
    /// Nodes to generate, by how much.
    wanted: Vec<(f64, NodeKey)>,
    visits: usize,
    /// Drawn footprints in view, and those of them too coarse.
    shown: usize,
    coarse: usize,
    worst: Option<(f64, Footprint)>,
}

/// A footprint as the plan's eyes see it.
#[derive(Clone, Copy)]
struct Seen {
    /// Its cells cover this many times what is wanted of them, before the
    /// budget's scale.
    error: f64,
    /// The pixels they cover from the eye now.
    pixels: f64,
    in_view: bool,
}

/// The planner of a volume: its footprints as a tree, whose cut is walked
/// whole at every plan.
pub struct Planner {
    config: PlanConfig,
    edits: Arc<EditView>,
    root_level: u32,
    /// The planet's height range in base layers.
    range: (i32, i32),
    /// Spheres: the radius of the lowest ground, whose horizon hides what
    /// lies beyond it (none when that ground reaches the centre).
    occluder: Option<f64>,
    /// Footprints along a face edge, by level.
    tiles: Vec<i32>,
    branches: Vec<Branch>,
    free: Vec<u32>,
    index: FxHashMap<Footprint, u32>,
    roots: Vec<u32>,
    /// Chunks resident.
    held: usize,
    /// What the plan changes of what nodes are drawn as: before it, now.
    changes: FxHashMap<NodeKey, [Option<Kind>; 2]>,
    /// Chunks of nodes the tree lost, to evict.
    orphans: Vec<NodeKey>,
}

/// The quarters of a footprint, as [`Branch::children`] and
/// [`Branch::quarters`] order them.
const QUARTERS: [(i32, i32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

impl Planner {
    /// Roots: the coarsest level's footprints, each with every node from
    /// the planet's centre (a plane's lowest ground) to its highest, and as
    /// deep and high as the edits reach; `range`: the height range in base
    /// layers, their estimate.
    pub fn new(
        volume: u16,
        grid: &Grid,
        range: (i32, i32),
        config: PlanConfig,
        edits: Arc<EditView>,
    ) -> Self {
        let root_level = grid.levels() - 1;
        let occluder = (!grid.is_plane())
            .then(|| grid.radius() + f64::from(range.0) * f64::from(grid.layer_mm()) * 1e-3)
            .filter(|r| *r > 0.0);
        let ranges = Ranges((range.0 >> root_level) - 1, (range.1 >> root_level) + 1);
        let mut planner = Self {
            config,
            edits,
            root_level,
            range,
            occluder,
            tiles: (0..=root_level).map(|l| tiles_at(grid, l)).collect(),
            branches: Vec::new(),
            free: Vec::new(),
            index: FxHashMap::default(),
            roots: Vec::new(),
            held: 0,
            changes: FxHashMap::default(),
            orphans: Vec::new(),
        };
        let n = planner.tiles[root_level as usize];
        for &face in grid.faces() {
            for cx in 0..n {
                for cy in 0..n {
                    let fp = Footprint {
                        volume,
                        face,
                        level: root_level,
                        cx,
                        cy,
                    };
                    let root = planner.add_branch(fp, NONE, ranges, 0);
                    planner.roots.push(root);
                }
            }
        }
        planner.place_roots(grid);
        planner
    }

    pub fn config(&self) -> &PlanConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: PlanConfig) {
        self.config = config;
    }

    /// The edits changed: roots cover them, and the footprints
    /// [`Event::Edited`] names are classified again.
    pub fn set_edits(&mut self, grid: &Grid, edits: Arc<EditView>) {
        self.edits = edits;
        self.place_roots(grid);
    }

    /// The roots' nodes for the planet and its edits.
    fn place_roots(&mut self, grid: &Grid) {
        // Base layers they span: the centre (or the lowest ground) to the
        // highest ground, widened by the edits'.
        let bottom = if grid.is_plane() {
            self.range.0
        } else {
            -(grid.radius() / grid.voxel_size()).ceil() as i32
        };
        let (mut lo, mut hi) = (bottom.min(self.range.0), self.range.1);
        for (a, b) in [self.edits.reach, self.edits.bricks.layers]
            .into_iter()
            .flatten()
        {
            lo = lo.min(a);
            hi = hi.max(b);
        }
        let cz = |k: i32| (k >> self.root_level).div_euclid(CHUNK);
        let layers: Vec<i32> = (cz(lo)..=cz(hi)).collect();
        for root in self.roots.clone() {
            self.set_layers(root, &layers);
        }
    }

    fn add_branch(&mut self, fp: Footprint, parent: u32, ranges: Ranges, guess: u8) -> u32 {
        let branch = Branch {
            fp,
            parent,
            children: [NONE; 4],
            ranges,
            exact: false,
            quarters: [None; 4],
            guess,
            class: None,
            layers: Vec::new(),
            open: false,
            used: 0,
        };
        let i = match self.free.pop() {
            Some(i) => {
                self.branches[i as usize] = branch;
                i
            }
            None => {
                self.branches.push(branch);
                self.branches.len() as u32 - 1
            }
        };
        self.index.insert(fp, i);
        i
    }

    /// Branch `i`'s nodes are those of layers `wanted` (ascending): the
    /// others go, new ones are classified at its next visit.
    fn set_layers(&mut self, i: u32, wanted: &[i32]) {
        let b = &self.branches[i as usize];
        if b.layers.iter().map(|l| l.cz).eq(wanted.iter().copied()) {
            return;
        }
        let old = std::mem::take(&mut self.branches[i as usize].layers);
        let mut layers: Vec<Layer> = wanted.iter().map(|&cz| Layer::new(cz)).collect();
        for l in old {
            match layers.iter_mut().find(|n| n.cz == l.cz) {
                Some(kept) => *kept = l,
                None => self.drop_layer(self.branches[i as usize].fp, l),
            }
        }
        let b = &mut self.branches[i as usize];
        b.layers = layers;
        b.class = None;
    }

    /// Node `l` of `fp` goes, with its chunk.
    fn drop_layer(&mut self, fp: Footprint, l: Layer) {
        let key = fp.node(l.cz);
        if l.chunk == Chunk::Resident {
            self.held -= 1;
            self.orphans.push(key);
        }
        change(&mut self.changes, key, l.drawn, None);
    }

    /// What branch `i`'s nodes hold, from its ranges and the edits, if that
    /// changed; its children's nodes follow.
    fn classify(&mut self, i: u32) {
        let b = &mut self.branches[i as usize];
        if b.class.is_some() {
            return;
        }
        let class = self.edits.classify(b.fp, b.ranges);
        for l in &mut b.layers {
            l.kind = self.edits.kind(b.fp, &class, l.cz);
            l.split = false;
        }
        let (parent, mixed) = (b.parent, class.mixed.clone());
        b.class = Some(class);
        // What its finer levels hold in nodes uniform at its own.
        for child in b.children {
            if child == NONE {
                continue;
            }
            let layers: Vec<i32> = self.branches[child as usize]
                .layers
                .iter()
                .filter(|l| l.refines())
                .map(|l| l.cz >> 1)
                .collect();
            for cz in layers {
                self.split(i, cz);
            }
        }
        self.place_children(i);
        // What it holds beside its nodes, its ancestors did not know of.
        if parent != NONE {
            for (a, z) in mixed {
                for cz in a..=z {
                    if !self.branches[i as usize].layers.iter().any(|l| l.cz == cz) {
                        self.cover(parent, cz >> 1);
                    }
                }
            }
            if self.branches[i as usize].class.is_none() {
                self.classify(i);
            }
        }
    }

    /// Branch `i`'s node of layer `cz` refines whatever its own cells show.
    fn split(&mut self, i: u32, cz: i32) {
        if let Some(l) = self.branches[i as usize]
            .layers
            .iter_mut()
            .find(|l| l.cz == cz)
        {
            l.split |= l.kind != Kind::Mixed;
        }
    }

    /// Branch `i` has a node of layer `cz`, which refines: a finer level
    /// holds something there. (Past a root's nodes there is nothing.)
    fn cover(&mut self, i: u32, cz: i32) {
        let b = &self.branches[i as usize];
        if !b.layers.iter().any(|l| l.cz == cz) {
            if b.parent == NONE {
                return;
            }
            self.cover(b.parent, cz >> 1);
        }
        if self.branches[i as usize].class.is_none() {
            self.classify(i);
        }
        self.split(i, cz);
        self.place_children(i);
    }

    /// The nodes of branch `i`'s children: those under its own that refine.
    fn place_children(&mut self, i: u32) {
        let b = &self.branches[i as usize];
        let children = b.children;
        if children == [NONE; 4] {
            return;
        }
        let layers = b.children_layers();
        for child in children {
            if child != NONE {
                self.set_layers(child, &layers);
            }
        }
    }

    /// Branch `i`'s children on the face, each made if it is not there:
    /// estimated from the measured quarter of its columns over each (a
    /// coarse footprint spans all its children's relief: one on the Moon
    /// 200 m across holds crater walls tens of metres over the plain beside
    /// them), else from its ranges.
    fn make_children(&mut self, i: u32) {
        let b = &self.branches[i as usize];
        let fp = b.fp;
        let tiles = self.tiles[fp.level as usize - 1];
        for (q, (a, c)) in QUARTERS.into_iter().enumerate() {
            let b = &self.branches[i as usize];
            let child = Footprint {
                level: fp.level - 1,
                cx: fp.cx * 2 + a,
                cy: fp.cy * 2 + c,
                ..fp
            };
            if b.children[q] != NONE || child.cx >= tiles || child.cy >= tiles {
                continue;
            }
            let (ranges, guess) = b.estimate(q);
            // (Those before it may have split a node.)
            let layers = b.children_layers();
            let n = self.add_branch(child, i, ranges, guess);
            self.branches[i as usize].children[q] = n;
            self.set_layers(n, &layers);
            self.classify(n);
        }
    }

    /// The branches under `i`.
    fn children(&self, i: u32) -> impl Iterator<Item = u32> + use<> {
        self.branches[i as usize]
            .children
            .into_iter()
            .filter(|&c| c != NONE)
    }

    /// Whether `layers` of `fp` cannot be seen from `eye`, `distance` away:
    /// below its horizon over the lowest ground (spheres; an eye under that
    /// ground sees past it), or past `max_distance` (planes). Conservative:
    /// their nearest point against the horizon distances of the eye and of
    /// their top.
    fn beyond(&self, grid: &Grid, fp: Footprint, top: i32, eye: &Eye, distance: f64) -> bool {
        let Some(r) = self.occluder else {
            return distance > self.config.max_distance;
        };
        let over = |radius: f64| (radius * radius - r * r).max(0.0).sqrt();
        let e = eye.position.length();
        let top = grid.radius() + f64::from(top) * grid.level_size(fp.level);
        e > r && distance > over(e) + over(top)
    }

    /// How branch `i` looks from the plan's eyes: by its nearest band of
    /// nodes a surface crosses (none: it has none, or is hidden).
    fn look(&self, i: u32, v: &Visit) -> Option<Seen> {
        let b = &self.branches[i as usize];
        let mixed = &b.class.as_ref()?.mixed;
        let mut near = [f64::INFINITY; 2];
        let mut in_view = false;
        for &(a, z) in mixed {
            let layers = (a * CHUNK, (z + 1) * CHUNK);
            for (eye, near) in v.eyes.iter().zip(&mut near) {
                let d = tile_distance(v.grid, b.fp, layers, eye);
                if !self.beyond(v.grid, b.fp, layers.1, eye, d) {
                    *near = near.min(d);
                }
            }
            in_view = in_view || v.sees(b.fp, layers);
        }
        if near == [f64::INFINITY; 2] {
            return None;
        }
        let cell = v.grid.level_size(b.fp.level) / self.config.pixel_angle;
        let pixels = self.config.lod_pixels
            * if v.grid.is_smooth() {
                SMOOTH_PIXELS
            } else {
                1.0
            };
        let error = cell / near[0].min(near[1]).max(1e-3) / pixels;
        Some(Seen {
            error: if in_view { error } else { error / OUT_OF_VIEW },
            pixels: cell / near[0].max(1e-3),
            in_view,
        })
    }

    /// Plan for an eye at `eye` moving at `velocity`: walk the cut from the
    /// roots, refining and coarsening it. `scale`: the budget's, for this
    /// plan, and what it wants for the next's. `switches`: what the job's
    /// plans may still change in the cut.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        grid: &Grid,
        eye: DVec3,
        velocity: DVec3,
        view: Option<View>,
        frame: u64,
        scale: &mut Scale,
        switches: &mut Switches,
    ) -> Plan {
        let guarded = view.map_or(-1.0, |v| {
            (v.cos_half.clamp(-1.0, 1.0).acos() + VIEW_GUARD)
                .min(std::f64::consts::PI)
                .cos()
        });
        let mut v = Visit {
            grid,
            eyes: [
                Eye::new(grid, eye),
                Eye::new(grid, eye + velocity * self.config.prefetch_seconds),
            ],
            view,
            guarded,
            frame,
            scale,
            switches,
            held_back: false,
            wanted: Vec::new(),
            visits: 0,
            shown: 0,
            coarse: 0,
            worst: None,
        };
        for root in self.roots.clone() {
            self.classify(root);
            v.scale.base += self.branches[root as usize].chunks();
            self.visit(root, &mut v);
        }
        let mut plan = Plan {
            waiting: v.wanted.len(),
            held_back: v.held_back,
            visits: v.visits,
            coarse_share: v.coarse as f64 / v.shown.max(1) as f64,
            worst_px: v.worst.map_or(0.0, |w| w.0),
            worst: v.worst.map(|w| w.1),
            ..Plan::default()
        };
        plan.requests = requests(v.wanted);
        for (key, [before, now]) in self.changes.drain() {
            if before != now {
                if before.is_some() {
                    plan.removed.push(key);
                }
                if let Some(kind) = now {
                    plan.added.push((key, kind));
                }
            }
        }
        plan
    }

    /// Visit branch `i`, in the cut: draw it, or its children in its place.
    /// Whether a surface under it waits for its chunk.
    fn visit(&mut self, i: u32, v: &mut Visit) -> bool {
        v.visits += 1;
        self.classify(i);
        let seen = self.look(i, v);
        let b = &mut self.branches[i as usize];
        b.used = v.frame;
        let (level, open, estimate) = (b.fp.level, b.open, !b.exact && b.guess >= GUESS_LEVELS);
        // Kept refined down to `COARSEN` of what refined it.
        let error = seen.map_or(0.0, |s| s.error) / if open { COARSEN } else { 1.0 };
        let mut refine = false;
        if level > 0 && error > 1.0 && !estimate {
            self.make_children(i);
            v.scale.count(error, self.children_chunks(i));
            refine = error > v.scale.value;
        }
        let whole = self.branches[i as usize].layers.iter().all(Layer::shows);
        let ready = refine && self.children(i).all(|c| self.ready(i, c));
        // A footprint that would change more nodes than the plan may stays as
        // it is drawn. One that stays open has its children looked at, so a
        // large coarsening goes on from below, a part a plan.
        let held_back = if ready && !open {
            let left = &mut v.switches.refined;
            let held_back = *left == 0;
            *left = left.saturating_sub(self.children_nodes(i));
            held_back
        } else if open && !ready && whole {
            let left = &mut v.switches.coarsened;
            // (And its own, drawn in their place.)
            let drawn = self.drawn_under(i, *left) + self.branches[i as usize].layers.len();
            let held_back = drawn > *left;
            if !held_back {
                *left -= drawn;
            }
            held_back
        } else {
            false
        };
        v.held_back |= held_back;
        if refine && (!ready || held_back) {
            self.request_children(i, error, seen.is_some_and(|s| s.in_view), v);
        }
        let stays = open && !whole;
        let b = &mut self.branches[i as usize];
        b.open = if held_back { open } else { ready || stays };
        let waits = if b.open {
            // What its nodes were before an edit split them, their children
            // are until their chunks come.
            for n in 0..b.layers.len() {
                let (fp, l) = (
                    self.branches[i as usize].fp,
                    self.branches[i as usize].layers[n],
                );
                if !l.refines() {
                    continue;
                }
                if let Some(kind @ (Kind::Solid | Kind::Empty)) = l.drawn {
                    for c in self.children(i) {
                        let child = &mut self.branches[c as usize];
                        for k in child.layers.iter_mut().filter(|k| k.cz >> 1 == l.cz) {
                            if k.drawn.is_none() {
                                change(&mut self.changes, child.fp.node(k.cz), None, Some(kind));
                                k.drawn = Some(kind);
                            }
                        }
                    }
                }
                change(&mut self.changes, fp.node(l.cz), l.drawn, None);
                self.branches[i as usize].layers[n].drawn = None;
            }
            let mut waits = false;
            for c in self.children(i) {
                waits |= self.visit(c, v);
            }
            waits
        } else {
            if open {
                for c in self.children(i) {
                    self.leave(c, v.frame);
                }
            }
            if let Some(s) = seen.filter(|s| s.in_view) {
                v.shown += 1;
                if level > 0 {
                    v.coarse += usize::from(s.error > 1.5);
                    if v.worst.is_none_or(|w| s.pixels > w.0) {
                        v.worst = Some((s.pixels, self.branches[i as usize].fp));
                    }
                }
            }
            !self.branches[i as usize]
                .layers
                .iter()
                .all(|l| l.kind != Kind::Mixed || l.chunk != Chunk::None)
        };
        // Its own chunks: drawn, or kept for when it coarsens.
        let b = &mut self.branches[i as usize];
        for l in &mut b.layers {
            let key = b.fp.node(l.cz);
            let missing = l.kind == Kind::Mixed && l.chunk == Chunk::None;
            if missing && (!b.open || stays) {
                let first = if refine { 0.0 } else { f64::INFINITY };
                v.wanted.push((first, key));
            }
            if l.kind != Kind::Mixed && l.chunk == Chunk::Resident {
                // An edit left it nothing to draw.
                l.chunk = Chunk::None;
                self.held -= 1;
                self.orphans.push(key);
            }
            if b.open && l.refines() {
                continue;
            }
            let kind = match (l.kind, l.chunk) {
                (Kind::Mixed, Chunk::Resident) => Some(Kind::Mixed),
                (Kind::Mixed, Chunk::Air) => Some(Kind::Empty),
                (Kind::Mixed, Chunk::None) => l.drawn.filter(|k| *k != Kind::Mixed),
                // Rock an edit added where there was air (a mound's inside)
                // stays air until its surface comes: drawn at once, its
                // boxes covered the view meanwhile.
                (kind, _) => match l.drawn {
                    Some(was @ (Kind::Solid | Kind::Empty)) if waits => Some(was),
                    _ => Some(kind),
                },
            };
            change(&mut self.changes, key, l.drawn, kind);
            l.drawn = kind;
        }
        waits
    }

    /// Whether child `c` of `i` may take its place: each of its nodes has
    /// something to show (what `i` shows in its place, where that is
    /// uniform).
    fn ready(&self, i: u32, c: u32) -> bool {
        let (parent, child) = (&self.branches[i as usize], &self.branches[c as usize]);
        child.open
            || child.layers.iter().all(|l| {
                l.shows()
                    || parent.layers.iter().any(|p| {
                        p.cz == l.cz >> 1 && matches!(p.drawn, Some(Kind::Solid | Kind::Empty))
                    })
            })
    }

    /// How many nodes are drawn under branch `i`, counted until they are more
    /// than `most`.
    fn drawn_under(&self, i: u32, most: usize) -> usize {
        let mut drawn = 0;
        for c in self.children(i) {
            let b = &self.branches[c as usize];
            drawn += b.layers.iter().filter(|l| l.drawn.is_some()).count();
            if b.open && drawn <= most {
                drawn += self.drawn_under(c, most - drawn);
            }
            if drawn > most {
                break;
            }
        }
        drawn
    }

    /// Nodes of branch `i`'s children in all.
    fn children_nodes(&self, i: u32) -> usize {
        self.children(i)
            .map(|c| self.branches[c as usize].layers.len())
            .sum()
    }

    /// Chunks branch `i`'s children take in all.
    fn children_chunks(&self, i: u32) -> u32 {
        self.children(i)
            .map(|c| self.branches[c as usize].chunks())
            .sum()
    }

    /// The chunks branch `i`, `error` times too coarse, waits for: its
    /// children's, and further down what they would want once drawn (an eye
    /// that dropped from orbit), while their ranges are measured or near
    /// enough to be. `in_view`: whether branch `i` is, and with it all its
    /// children count as in view: they take its place together or not at
    /// all. (By their own places, ground beside the eye whose children lie
    /// partly behind it stayed coarse until everything in view was fine.)
    fn request_children(&mut self, i: u32, error: f64, in_view: bool, v: &mut Visit) {
        for c in self.children(i) {
            self.classify(c);
            let seen = self.look(c, v);
            let b = &mut self.branches[c as usize];
            b.used = v.frame;
            for l in &b.layers {
                if l.kind == Kind::Mixed && l.chunk == Chunk::None {
                    // In view first, by what they need.
                    let first = if in_view { error * 1e6 } else { error };
                    v.wanted.push((first, b.fp.node(l.cz)));
                }
            }
            let (deeper, in_view) = seen.map_or((0.0, false), |s| (s.error, s.in_view));
            if b.fp.level > 0 && (b.exact || b.guess < GUESS_LEVELS) && deeper > 1.0 {
                self.make_children(c);
                v.scale.count(deeper, self.children_chunks(c));
                if deeper > v.scale.value {
                    self.request_children(c, deeper, in_view, v);
                }
            }
        }
    }

    /// Branch `i` out of the cut, with those under it.
    fn leave(&mut self, i: u32, frame: u64) {
        let b = &mut self.branches[i as usize];
        b.used = frame;
        for l in &mut b.layers {
            change(&mut self.changes, b.fp.node(l.cz), l.drawn, None);
            l.drawn = None;
        }
        if std::mem::take(&mut b.open) {
            for c in self.children(i) {
                self.leave(c, frame);
            }
        }
    }

    /// Chunks to evict for a plan of `frame`: those of nodes the tree lost,
    /// of footprints out of the cut for [`RELEASE_FRAMES`] (the footprints
    /// go too), and `need` more, longest out of it first (never one in it in
    /// the last [`IDLE_FRAMES`]: it may still be fading out).
    fn evict(&mut self, frame: u64, need: usize) -> Vec<NodeKey> {
        let mut evicted = std::mem::take(&mut self.orphans);
        let mut idle: Vec<(u64, u32, u32)> = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.used + IDLE_FRAMES < frame && b.parent != NONE)
            .filter(|(_, b)| need > 0 || b.used + RELEASE_FRAMES < frame)
            .map(|(i, b)| (b.used, b.fp.level, i as u32))
            .collect();
        // Those under a footprint left it when it did, or before.
        idle.sort_unstable();
        for (used, _, i) in idle {
            let old = used + RELEASE_FRAMES < frame;
            if !(old && evicted.len() < MAX_RELEASE || evicted.len() < need) {
                break;
            }
            let b = &mut self.branches[i as usize];
            for l in &mut b.layers {
                if l.chunk == Chunk::Resident {
                    self.held -= 1;
                    evicted.push(b.fp.node(l.cz));
                }
                l.chunk = Chunk::None;
            }
            if b.children == [NONE; 4] {
                let (fp, parent) = (b.fp, b.parent);
                for c in &mut self.branches[parent as usize].children {
                    if *c == i {
                        *c = NONE;
                    }
                }
                self.index.remove(&fp);
                // Not idle again until it is taken.
                self.branches[i as usize].parent = NONE;
                self.branches[i as usize].layers = Vec::new();
                self.free.push(i);
            }
        }
        evicted
    }

    /// Node `key`, if the tree has it.
    fn layer(&mut self, key: NodeKey) -> Option<&mut Layer> {
        let i = *self.index.get(&key.footprint())?;
        self.branches[i as usize]
            .layers
            .iter_mut()
            .find(|l| l.cz == key.cz)
    }

    fn set_chunk(&mut self, key: NodeKey, chunk: Chunk) {
        let Some(l) = self.layer(key) else {
            // The tree lost it while it was generated.
            if chunk == Chunk::Resident {
                self.orphans.push(key);
            }
            return;
        };
        let was = std::mem::replace(&mut l.chunk, chunk);
        self.held += usize::from(chunk == Chunk::Resident);
        self.held -= usize::from(was == Chunk::Resident);
    }

    pub fn apply(&mut self, event: Event) {
        match event {
            Event::Generated(key) => self.set_chunk(key, Chunk::Resident),
            Event::Emptied(key) => self.set_chunk(key, Chunk::Air),
            Event::Stale(key) => self.set_chunk(key, Chunk::None),
            Event::Measured(fp, quarters) => {
                let (Some(&i), Some(ranges)) = (self.index.get(&fp), Ranges::hull(&quarters))
                else {
                    return;
                };
                let b = &mut self.branches[i as usize];
                if b.ranges != ranges || !b.exact {
                    b.class = None;
                }
                b.ranges = ranges;
                b.quarters = quarters;
                b.exact = true;
                b.guess = 0;
                self.estimate_children(i);
                self.classify(i);
            }
            Event::Edited(face, boxes) => {
                for root in self.roots.clone() {
                    if self.branches[root as usize].fp.face == face {
                        self.edited(root, &boxes);
                    }
                }
            }
        }
    }

    /// The branches under `i` estimated from it are again.
    fn estimate_children(&mut self, i: u32) {
        for (q, c) in self.branches[i as usize].children.into_iter().enumerate() {
            if c == NONE || self.branches[c as usize].exact {
                continue;
            }
            let (ranges, guess) = self.branches[i as usize].estimate(q);
            let b = &mut self.branches[c as usize];
            b.guess = guess;
            if b.ranges != ranges {
                b.ranges = ranges;
                b.class = None;
                self.estimate_children(c);
            }
        }
    }

    /// Edits changed the nodes in `boxes`: the branches over them from `i`
    /// down are classified again, and those of their nodes found to hold
    /// nothing are generated again (they show air meanwhile).
    fn edited(&mut self, i: u32, boxes: &[NodeBox]) {
        let b = &mut self.branches[i as usize];
        if !boxes.iter().any(|x| x.under(b.fp)) {
            return;
        }
        b.class = None;
        for l in &mut b.layers {
            if l.chunk == Chunk::Air && boxes.iter().any(|x| x.contains(&b.fp.node(l.cz))) {
                l.chunk = Chunk::None;
            }
        }
        for c in self.children(i) {
            self.edited(c, boxes);
        }
    }
}

impl Branch {
    /// Its children's layers: those under its nodes that refine.
    fn children_layers(&self) -> Vec<i32> {
        self.layers
            .iter()
            .filter(|l| l.refines())
            .flat_map(|l| [l.cz * 2, l.cz * 2 + 1])
            .collect()
    }

    /// Chunks its nodes take (those found to hold nothing take none).
    fn chunks(&self) -> u32 {
        self.layers
            .iter()
            .filter(|l| l.kind == Kind::Mixed && l.chunk != Chunk::Air)
            .count() as u32
    }

    /// Its child `q`'s ranges and guess, estimated from it.
    fn estimate(&self, q: usize) -> (Ranges, u8) {
        (
            self.quarters[q].unwrap_or(self.ranges).child(),
            if self.exact {
                1
            } else {
                self.guess.saturating_add(1)
            },
        )
    }
}

impl Visit<'_> {
    /// Whether layers `layers` of `fp` lie in the view cone, widened
    /// (generous for their extent: anything beside them is near them; all
    /// of them without a view).
    fn sees(&self, fp: Footprint, layers: (i32, i32)) -> bool {
        let Some(view) = self.view else {
            return true;
        };
        let offset = self.eyes[0].toward(self.grid, fp, layers);
        let length = offset.length();
        let size = self.grid.level_size(fp.level) * f64::from(CHUNK) * 1.5;
        length < size || offset.dot(view.forward) > self.guarded * length - size
    }
}

/// Note that node `key`, drawn as `from`, is drawn as `to` (air is not
/// drawn).
fn change(
    changes: &mut FxHashMap<NodeKey, [Option<Kind>; 2]>,
    key: NodeKey,
    from: Option<Kind>,
    to: Option<Kind>,
) {
    let [from, to] = [from, to].map(|k| k.filter(|k| *k != Kind::Empty));
    if from != to {
        changes.entry(key).or_insert([from, to])[1] = to;
    }
}

/// `wanted`, most wanted first, a footprint's nodes together where its most
/// wanted one is; [`MAX_REQUESTS`] at most.
fn requests(mut wanted: Vec<(f64, NodeKey)>) -> Vec<NodeKey> {
    if wanted.len() > MAX_REQUESTS {
        wanted.select_nth_unstable_by(MAX_REQUESTS, |a, b| b.0.total_cmp(&a.0));
        wanted.truncate(MAX_REQUESTS);
    }
    wanted.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut order: FxHashMap<Footprint, usize> = FxHashMap::default();
    let mut groups: Vec<Vec<NodeKey>> = Vec::new();
    for (_, key) in wanted {
        let n = *order.entry(key.footprint()).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        if !groups[n].contains(&key) {
            groups[n].push(key);
        }
    }
    groups.concat()
}

/// Footprints along a face edge at `level`.
pub fn tiles_at(grid: &Grid, level: u32) -> i32 {
    ((grid.cells() >> level) + CHUNK - 1) / CHUNK
}

/// What happened to nodes since the worker's last plan.
#[derive(Clone, Debug)]
pub enum Event {
    /// Queued for generation: drawn from the next plan.
    Generated(NodeKey),
    /// Generated and found to hold nothing.
    Emptied(NodeKey),
    /// Its chunk dropped: wanted again before it is drawn.
    Stale(NodeKey),
    /// A footprint's ranges by quarter (`Branch::quarters`).
    Measured(Footprint, [Option<Ranges>; 4]),
    /// Edits changed what the nodes of `face` in these boxes hold.
    Edited(u8, Arc<[NodeBox]>),
}

/// Nodes of one level: footprints `x` by `y` and layers `z` (inclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeBox {
    pub level: u32,
    pub x: [i32; 2],
    pub y: [i32; 2],
    pub z: [i32; 2],
}

impl NodeBox {
    pub fn contains(&self, k: &NodeKey) -> bool {
        k.level == self.level
            && (self.x[0]..=self.x[1]).contains(&k.cx)
            && (self.y[0]..=self.y[1]).contains(&k.cy)
            && (self.z[0]..=self.z[1]).contains(&k.cz)
    }

    /// Whether its footprints are `fp` or under it.
    fn under(&self, fp: Footprint) -> bool {
        let Some(up) = fp.level.checked_sub(self.level) else {
            return false;
        };
        let over = |r: [i32; 2], c: i32| (r[0] >> up..=r[1] >> up).contains(&c);
        over(self.x, fp.cx) && over(self.y, fp.cy)
    }
}

/// A volume's plan the worker made, and the nodes it evicted.
pub struct Planned {
    /// The volume planned.
    pub volume: u16,
    pub plan: Plan,
    pub evicted: Vec<NodeKey>,
    /// What the plan was made for.
    pub made_for: PlannedFor,
}

/// A job's plans, a volume each (the volumes the job held).
pub struct Plans {
    pub volumes: Vec<Planned>,
    /// Events up to this number had reached the planners.
    pub events_seen: u64,
    /// The frame whose eye they were made for, and the worker's
    /// milliseconds on them.
    pub frame: u64,
    pub ms: f64,
    /// How many times `lod_pixels` the budget lets cells cover ([`Scale`]),
    /// and whether the next plan for the same eyes would be the same (the
    /// scale is, and every plan [`Plan::at_rest`]).
    pub scale: f64,
    pub steady: bool,
}

/// What a volume's plan was made for: the eye and the view (in the
/// volume's frame), and the version of the edits it classified with
/// (`EditView::version`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedFor {
    pub eye: DVec3,
    pub view: Option<View>,
    pub edits: u64,
}

/// A volume's part of a plan: its eye moving at `velocity` and view (in
/// its frame), what happened to its nodes since its last plan, and its edits
/// when they changed.
pub struct VolumeJob {
    pub volume: u16,
    pub eye: DVec3,
    pub velocity: DVec3,
    pub view: Option<View>,
    pub events: Vec<Event>,
    pub edits: Option<Arc<EditView>>,
}

/// A volume coming or going.
enum Change {
    Add {
        volume: u16,
        grid: Grid,
        range: (i32, i32),
        config: PlanConfig,
        edits: Arc<EditView>,
    },
    Remove(u16),
    /// The settings or the view's pixel angle changed.
    Config {
        volume: u16,
        config: PlanConfig,
    },
}

struct Job {
    events_seen: u64,
    frame: u64,
    budget: usize,
    changes: Vec<Change>,
    volumes: Vec<VolumeJob>,
}

/// A volume's planner on the worker.
struct Planning {
    grid: Grid,
    planner: Planner,
}

/// The planners of a world's volumes on their own thread: a job at a time
/// (every volume's plan), the latest plans taken without waiting.
pub struct Worker {
    jobs: std::sync::mpsc::Sender<Job>,
    results: std::sync::Mutex<std::sync::mpsc::Receiver<Plans>>,
    busy: bool,
    /// The planner's thread ended (it panicked): no plan comes any more.
    stopped: bool,
    /// Volumes added or removed since the last job.
    changes: Vec<Change>,
    /// Events submitted so far.
    events_sent: u64,
    /// The volumes of the job under way.
    planning: Vec<u16>,
}

impl Worker {
    pub fn spawn() -> Self {
        let (jobs, inbox) = std::sync::mpsc::channel::<Job>();
        let (outbox, results) = std::sync::mpsc::channel();
        // Ends when the world drops its job sender.
        helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new("Voxel residency planner", "chunk residency")
                .owner("voxel"),
            move |ctx| {
                let mut planning: FxHashMap<u16, Planning> = FxHashMap::default();
                let mut scale = Scale::new();
                while let Ok(job) = ctx.wait(|| inbox.recv()) {
                    for change in job.changes {
                        match change {
                            Change::Add {
                                volume,
                                grid,
                                range,
                                config,
                                edits,
                            } => {
                                planning.insert(
                                    volume,
                                    Planning {
                                        grid,
                                        planner: Planner::new(volume, &grid, range, config, edits),
                                    },
                                );
                            }
                            Change::Remove(volume) => {
                                planning.remove(&volume);
                            }
                            Change::Config { volume, config } => {
                                if let Some(p) = planning.get_mut(&volume) {
                                    p.planner.set_config(config);
                                }
                            }
                        }
                    }
                    let started = std::time::Instant::now();
                    let mut volumes = Vec::with_capacity(job.volumes.len());
                    let mut switches = Switches::JOB;
                    for v in job.volumes {
                        let Some(p) = planning.get_mut(&v.volume) else {
                            continue;
                        };
                        if let Some(edits) = v.edits {
                            p.planner.set_edits(&p.grid, edits);
                        }
                        for event in v.events {
                            p.planner.apply(event);
                        }
                        let plan = p.planner.plan(
                            &p.grid,
                            v.eye,
                            v.velocity,
                            v.view,
                            job.frame,
                            &mut scale,
                            &mut switches,
                        );
                        volumes.push(Planned {
                            volume: v.volume,
                            plan,
                            evicted: Vec::new(),
                            made_for: PlannedFor {
                                eye: v.eye,
                                view: v.view,
                                edits: p.planner.edits.version,
                            },
                        });
                    }
                    let made_at = scale.value;
                    scale.settle(job.budget);
                    fit(&mut planning, &mut volumes, job.budget, job.frame);
                    let at_rest = volumes.iter().all(|v: &Planned| v.plan.at_rest());
                    let plans = Plans {
                        volumes,
                        events_seen: job.events_seen,
                        frame: job.frame,
                        ms: started.elapsed().as_secs_f64() * 1e3,
                        scale: made_at,
                        steady: scale.value == made_at && at_rest,
                    };
                    if outbox.send(plans).is_err() {
                        break;
                    }
                }
            },
        )
        .expect("chunk residency thread");
        Self::over(jobs, results)
    }

    /// The planners' side of their thread's channels.
    fn over(jobs: std::sync::mpsc::Sender<Job>, results: std::sync::mpsc::Receiver<Plans>) -> Self {
        Self {
            jobs,
            results: std::sync::Mutex::new(results),
            busy: false,
            stopped: false,
            changes: Vec::new(),
            events_sent: 0,
            planning: Vec::new(),
        }
    }

    /// A worker whose thread is gone: what a planner that panicked leaves
    /// (tests of the world's recovery).
    pub(super) fn gone() -> Self {
        let (jobs, _) = std::sync::mpsc::channel();
        let (_, results) = std::sync::mpsc::channel();
        let mut worker = Self::over(jobs, results);
        worker.stop();
        worker
    }

    /// Plan volume `volume` (of `grid`, its height range `range` in base
    /// layers, its edits `edits`) from the next job on.
    pub fn add_volume(
        &mut self,
        volume: u16,
        grid: Grid,
        range: (i32, i32),
        config: PlanConfig,
        edits: Arc<EditView>,
    ) {
        self.changes.push(Change::Add {
            volume,
            grid,
            range,
            config,
            edits,
        });
    }

    /// Volume `volume` plans with `config` from the next job on.
    pub fn set_config(&mut self, volume: u16, config: PlanConfig) {
        self.changes.push(Change::Config { volume, config });
    }

    /// Stop planning volume `volume` (its nodes' bookkeeping dropped).
    pub fn remove_volume(&mut self, volume: u16) {
        self.changes.push(Change::Remove(volume));
    }

    /// Whether a job is under way (a submit now would be dropped: callers
    /// keep their events until it is not).
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// Whether a plan for volume `volume` is still to come.
    pub fn plans(&self, volume: u16) -> bool {
        self.planning.contains(&volume)
    }

    /// Plan every volume of `volumes` for `frame`, their chunks `budget` in
    /// all at most, unless a job is under way.
    pub fn submit(&mut self, frame: u64, budget: usize, volumes: Vec<VolumeJob>) {
        if self.busy {
            return;
        }
        self.events_sent += volumes.iter().map(|v| v.events.len()).sum::<usize>() as u64;
        self.planning.extend(volumes.iter().map(|v| v.volume));
        let sent = self.jobs.send(Job {
            events_seen: self.events_sent,
            frame,
            budget,
            changes: std::mem::take(&mut self.changes),
            volumes,
        });
        self.busy = true;
        if sent.is_err() {
            self.stop();
        }
    }

    /// The planners' thread is gone: said once, and busy from now on
    /// (nothing is submitted to it; the world starts another,
    /// `ChunkWorld::restart_planner`).
    fn stop(&mut self) {
        if !self.stopped {
            log::error!("VOXEL error: the residency planner's thread ended");
        }
        self.stopped = true;
        self.busy = true;
        self.planning.clear();
    }

    /// The finished plans, if any.
    pub fn poll(&mut self) -> Option<Plans> {
        let results = self
            .results
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match results.try_recv() {
            Ok(plans) => {
                self.busy = false;
                self.planning.clear();
                Some(plans)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.stop();
                None
            }
        }
    }

    /// Whether the planners' thread ended: the plans in hand are the last
    /// (the cut drawn stays, nothing refines or is released any more).
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Events submitted so far.
    pub fn events_sent(&self) -> u64 {
        self.events_sent
    }
}

/// The volumes' requests and evictions within `budget` chunks in all: idle
/// chunks make room for what is wanted, and what still does not fit waits
/// for the scale to coarsen the cut.
fn fit(
    planning: &mut FxHashMap<u16, Planning>,
    volumes: &mut [Planned],
    budget: usize,
    frame: u64,
) {
    let held: usize = planning.values().map(|p| p.planner.held).sum();
    let wanted: usize = volumes.iter().map(|v| v.plan.requests.len()).sum();
    let mut need = (held + wanted).saturating_sub(budget);
    for v in &mut *volumes {
        let Some(p) = planning.get_mut(&v.volume) else {
            continue;
        };
        v.evicted = p.planner.evict(frame, need);
        need = need.saturating_sub(v.evicted.len());
    }
    let held: usize = planning.values().map(|p| p.planner.held).sum();
    let mut room = budget.saturating_sub(held);
    for v in volumes {
        v.plan.requests.truncate(room);
        room -= v.plan.requests.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A planner thread that is gone (it panicked) is reported, not waited
    /// for: the worker stays busy, so nothing more is submitted to it, and
    /// says it stopped, so the world keeps no events for it.
    #[test]
    fn a_planner_thread_that_is_gone_is_reported() {
        let (jobs, inbox) = std::sync::mpsc::channel();
        let (outbox, results) = std::sync::mpsc::channel::<Plans>();
        let mut worker = Worker::over(jobs, results);
        assert!(worker.poll().is_none() && !worker.stopped() && !worker.busy());
        worker.submit(1, 100, Vec::new());
        assert!(worker.busy() && !worker.stopped());
        // The thread ends with the job in hand: no plan comes.
        drop(outbox);
        assert!(worker.poll().is_none());
        assert!(worker.stopped() && worker.busy());
        assert!(worker.poll().is_none() && worker.busy(), "and stays so");

        // A thread already gone when a job is sent.
        let (jobs, inbox_gone) = std::sync::mpsc::channel();
        let (_outbox, results) = std::sync::mpsc::channel::<Plans>();
        drop(inbox_gone);
        let mut worker = Worker::over(jobs, results);
        worker.submit(1, 100, Vec::new());
        assert!(worker.stopped() && worker.busy());
        drop(inbox);
    }

    fn no_edits(grid: &Grid) -> EditView {
        EditView {
            grid: *grid,
            faces: Default::default(),
            index: Default::default(),
            recent_index: Default::default(),
            reach: None,
            large_reach: None,
            large_faces: 0,
            large_brushes: 0,
            large_prefix: 0,
            recent_counts: Vec::new(),
            baked: Default::default(),
            bricks: Default::default(),
            version: 0,
        }
    }

    /// A world generated as planned: an Earth whose ground undulates within
    /// 200 m of its datum, its planner, and what its plans drew.
    struct Sim {
        grid: Grid,
        planning: FxHashMap<u16, Planning>,
        scale: Scale,
        frame: u64,
        budget: usize,
        /// Chunks generated a plan at most.
        pace: usize,
        resident: std::collections::HashSet<NodeKey>,
        drawn: FxHashMap<NodeKey, Kind>,
        /// A cave `(footprint of level 0, layers)`, seen at levels 0 and 1.
        cave: Option<(Footprint, (i32, i32))>,
    }

    impl Sim {
        fn new() -> Self {
            let grid = Grid::new(6_371_000.0, 0.1).unwrap();
            let config = super::super::ResidencyConfig::default().plan;
            let planner = Planner::new(0, &grid, (-2000, 2000), config, Arc::new(no_edits(&grid)));
            Self {
                grid,
                planning: FxHashMap::from_iter([(0, Planning { grid, planner })]),
                scale: Scale::new(),
                frame: 0,
                budget: usize::MAX,
                pace: usize::MAX,
                resident: Default::default(),
                drawn: FxHashMap::default(),
                cave: None,
            }
        }

        fn planner(&mut self) -> &mut Planner {
            &mut self.planning.get_mut(&0).unwrap().planner
        }

        /// `x` and `y` cells from a point of face 2, `up` metres high.
        fn at(&self, x: f64, y: f64, up: f64) -> DVec3 {
            let cells = f64::from(self.grid.cells());
            self.grid
                .position(2, [cells * 0.47 + x, cells * 0.53 + y, up * 10.0])
        }

        /// The ground of base column (`i`, `j`), in layers.
        fn ground(i: f64, j: f64) -> f64 {
            1000.0 * (i / 7000.0).sin() * (j / 9000.0).cos() + 300.0 * (i / 900.0 + j / 700.0).sin()
        }

        /// The layers of `fp`'s ground by quarter, at 9 by 9 columns, widened
        /// by what the ground does between.
        fn measure(&self, fp: Footprint) -> [Option<Ranges>; 4] {
            let half = f64::from(CHUNK / 2) * f64::from(1u32 << fp.level);
            std::array::from_fn(|q| {
                let (a, b) = QUARTERS[q];
                let (i, j) = (
                    f64::from(fp.cx * 2 + a) * half,
                    f64::from(fp.cy * 2 + b) * half,
                );
                let step = half / 8.0;
                let heights = (0..81).map(|n| {
                    Self::ground(i + f64::from(n % 9) * step, j + f64::from(n / 9) * step)
                });
                let (lo, hi) =
                    heights.fold((f64::MAX, f64::MIN), |(lo, hi), h| (lo.min(h), hi.max(h)));
                let slack = (step * 0.6).min(1300.0);
                let (mut lo, hi) = ((lo - slack).max(-1300.0), (hi + slack).min(1300.0));
                if let Some((at, layers)) = self.cave {
                    if fp.level < 2 && at.cx >> fp.level == fp.cx && at.cy >> fp.level == fp.cy {
                        lo = lo.min(f64::from(layers.0));
                    }
                }
                let cell = |h: f64| (h as i32) >> fp.level;
                Some(Ranges(cell(lo), cell(hi) + 1))
            })
        }

        /// Plan for `eye`, and generate what it asks for.
        fn step(&mut self, eye: DVec3, velocity: DVec3, view: Option<View>) -> Plan {
            self.frame += 1;
            let grid = self.grid;
            let (frame, budget) = (self.frame, self.budget);
            let mut scale = self.scale.clone();
            let mut switches = Switches::JOB;
            let plan =
                self.planner()
                    .plan(&grid, eye, velocity, view, frame, &mut scale, &mut switches);
            scale.settle(budget);
            self.scale = scale;
            let mut volumes = [Planned {
                volume: 0,
                plan,
                evicted: Vec::new(),
                made_for: PlannedFor {
                    eye,
                    view,
                    edits: 0,
                },
            }];
            fit(&mut self.planning, &mut volumes, budget, frame);
            let [Planned { plan, evicted, .. }] = volumes;
            for k in &plan.removed {
                assert!(self.drawn.remove(k).is_some(), "{k:?} was not drawn");
            }
            for (k, kind) in &plan.added {
                assert!(self.drawn.insert(*k, *kind).is_none(), "{k:?} drawn twice");
            }
            for k in evicted {
                assert!(self.resident.remove(&k), "{k:?} was not resident");
            }
            for (k, kind) in &self.drawn {
                assert!(*kind != Kind::Mixed || self.resident.contains(k), "{k:?}");
            }
            for &k in plan.requests.iter().take(self.pace) {
                self.resident.insert(k);
                self.planner().apply(Event::Generated(k));
                let measured = self.measure(k.footprint());
                self.planner()
                    .apply(Event::Measured(k.footprint(), measured));
            }
            assert!(self.resident.len() <= self.budget);
            let held = self.planner().held;
            assert_eq!(held, self.resident.len());
            plan
        }

        fn settle(&mut self, eye: DVec3, view: Option<View>) -> Plan {
            for _ in 0..2000 {
                let before = self.scale.value;
                let plan = self.step(eye, DVec3::ZERO, view);
                if plan.requests.is_empty() && plan.at_rest() && self.scale.value == before {
                    return plan;
                }
            }
            panic!("did not settle");
        }

        /// The drawn nodes over node `key` or of it.
        fn over(&self, key: NodeKey) -> Vec<NodeKey> {
            std::iter::successors(Some(key), |k| {
                (k.level + 1 < self.grid.levels()).then(|| k.parent())
            })
            .filter(|k| self.drawn.contains_key(k))
            .collect()
        }

        /// The base node holding the ground `x`, `y` cells from the point.
        fn ground_node(&self, x: f64, y: f64) -> NodeKey {
            let cells = f64::from(self.grid.cells());
            let (i, j) = (cells * 0.47 + x, cells * 0.53 + y);
            NodeKey {
                volume: 0,
                face: 2,
                level: 0,
                cx: i as i32 / CHUNK,
                cy: j as i32 / CHUNK,
                cz: (Self::ground(i, j).floor() as i32).div_euclid(CHUNK),
            }
        }

        /// The ground is drawn once everywhere: near the point and far.
        fn assert_covers_once(&self) {
            for n in 0..400 {
                let r = 2f64.powf(f64::from(n) * 0.05);
                let (s, c) = (f64::from(n) * 2.4).sin_cos();
                let node = self.ground_node(r * c, r * s);
                let over = self.over(node);
                assert_eq!(over.len(), 1, "{node:?}: {over:?}");
                assert_eq!(self.drawn[&over[0]], Kind::Mixed);
            }
        }
    }

    /// Cells of a pixel or less at every distance, each point drawn once,
    /// and the planet's core as coarse rock.
    #[test]
    fn a_settled_cut_draws_cells_of_a_pixel_once_over_each_point() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        let plan = sim.settle(eye, None);
        assert!(sim
            .drawn
            .iter()
            .any(|(k, kind)| k.level == 0 && *kind == Kind::Mixed));
        assert!(sim
            .drawn
            .iter()
            .any(|(k, kind)| k.level > 10 && *kind == Kind::Solid));
        assert_eq!(plan.coarse_share, 0.0);
        assert!(plan.worst_px <= 1.0, "{}", plan.worst_px);
        sim.assert_covers_once();
    }

    /// A flight at the pace a GPU generates: every plan, and one that jumps
    /// to orbit, draws the ground once; out of the cut long enough, chunks
    /// go.
    #[test]
    fn a_flight_never_leaves_a_hole() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        sim.settle(eye, None);
        sim.pace = 60;
        for n in 0..240 {
            let x = f64::from(n) * 40.0;
            let (eye, ahead) = (sim.at(x, 0.0, 150.0), sim.at(x + 10.0, 0.0, 150.0));
            let view = View {
                forward: (ahead - eye).normalize(),
                cos_half: 0.6f64.cos(),
            };
            sim.step(eye, (ahead - eye) * 240.0, Some(view));
            sim.assert_covers_once();
        }
        let up = eye.normalize() * (sim.grid.radius() + 400_000.0);
        sim.step(up, DVec3::ZERO, None);
        sim.assert_covers_once();
        let near = sim.resident.len();
        sim.pace = usize::MAX;
        while sim.step(up, DVec3::ZERO, None).held_back {}
        for _ in 0..RELEASE_FRAMES + 10 {
            sim.step(up, DVec3::ZERO, None);
        }
        assert!(
            sim.resident.len() * 2 < near,
            "{} of {near}",
            sim.resident.len()
        );
    }

    /// An eye that jumps from the ground to orbit and back changes the cut a
    /// part a plan, the ground drawn once all the while, and ends as fine as
    /// wanted and no finer.
    #[test]
    fn a_large_switch_goes_over_some_plans() {
        let mut sim = Sim::new();
        let near = sim.at(0.0, 0.0, 150.0);
        sim.settle(near, None);
        let fine = sim.drawn.len();
        let high = near.normalize() * (sim.grid.radius() + 400_000.0);
        for eye in [high, near] {
            let (mut plans, mut most) = (0, 0);
            let settled = loop {
                let plan = sim.step(eye, DVec3::ZERO, None);
                sim.assert_covers_once();
                most = most.max(plan.added.len() + plan.removed.len());
                plans += 1;
                assert!(plans < 200, "does not end");
                if !plan.held_back && plan.requests.is_empty() {
                    break plan;
                }
            };
            let drawn = sim.drawn.len();
            assert!(settled.worst_px <= 1.0, "{}", settled.worst_px);
            if eye == high {
                assert!(drawn * 2 < fine, "{drawn} of {fine}");
            } else {
                assert!(drawn.abs_diff(fine) * 50 < fine, "{drawn}, not {fine}");
            }
            assert!(most <= 2 * MAX_SWITCHES + MAX_SWITCHES / 8, "{most}");
            assert!(plans > 2, "{plans} plans: nothing to spread");
        }
    }

    /// The chunks never pass the budget, whatever is asked (`step` checks
    /// every plan); the cut then settles coarser, everywhere alike, and is
    /// as fine as wanted again once there is room.
    #[test]
    fn a_budget_coarsens_the_whole_cut_alike() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        sim.settle(eye, None);
        let wanted = sim.resident.len();
        let mut sim = Sim::new();
        sim.budget = wanted / 3;
        let plan = sim.settle(eye, None);
        sim.assert_covers_once();
        assert!(
            sim.resident.len() * 10 > sim.budget * 7,
            "{}",
            sim.resident.len()
        );
        assert!(
            plan.worst_px > 1.2 && plan.worst_px < 2.5,
            "{}",
            plan.worst_px
        );
        for n in 0..200 {
            let eye = sim.at(f64::from(n) * 300.0, 0.0, 150.0);
            sim.step(eye, DVec3::ZERO, None);
            if sim.scale.value < 8.0 {
                sim.assert_covers_once();
            }
        }
        sim.budget = usize::MAX;
        let plan = sim.settle(eye, None);
        assert_eq!(sim.scale.value, 1.0);
        assert!(plan.worst_px <= 1.0);
    }

    /// After a drop from orbit the ground in view gets fine from the coarsest
    /// down: none of it waits for the rest because some of its children are
    /// out of view (those come with the others, or it stays coarse).
    #[test]
    fn ground_partly_out_of_view_does_not_wait() {
        let mut sim = Sim::new();
        let eye = sim.at(3.0, 5.0, 150.0);
        let ahead = sim.at(1000.0, 700.0, 100.0);
        let view = View {
            forward: (ahead - eye).normalize(),
            cos_half: 0.6f64.cos(),
        };
        sim.settle(
            eye.normalize() * (sim.grid.radius() + 400_000.0),
            Some(view),
        );
        sim.pace = 60;
        let mut worst = Vec::new();
        loop {
            let plan = sim.step(eye, DVec3::ZERO, Some(view));
            worst.push(plan.worst_px);
            if plan.requests.is_empty() && !plan.held_back {
                break;
            }
        }
        let half = worst[worst.len() / 2];
        assert!(half < 2.5, "{half} pixels halfway through {}", worst.len());
    }

    /// Where the eye goes is refined ahead of it.
    #[test]
    fn prefetch_refines_ahead_of_a_moving_eye() {
        let mut sim = Sim::new();
        let (here, there) = (sim.at(0.0, 0.0, 150.0), sim.at(20_000.0, 0.0, 150.0));
        sim.settle(here, None);
        let node = sim.ground_node(20_000.0, 0.0);
        assert_ne!(sim.over(node), [node]);
        for _ in 0..40 {
            sim.step(here, (there - here) * 2.0, None);
        }
        assert_eq!(sim.over(node), [node]);
    }

    /// Out of view, cells are twice as coarse.
    #[test]
    fn what_the_eye_does_not_see_is_a_level_coarser() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        let ahead = sim.at(1000.0, 0.0, 150.0);
        let view = View {
            forward: (ahead - eye).normalize(),
            cos_half: 0.6f64.cos(),
        };
        sim.settle(eye, Some(view));
        let level = |x: f64| sim.over(sim.ground_node(x, 0.0))[0].level;
        assert_eq!(level(20_000.0) + 1, level(-20_000.0));
    }

    /// An edit in rock or air shows what was there until its chunk comes,
    /// at the level the eye wants, never a coarse ancestor; one in a node
    /// found to hold nothing generates it again.
    #[test]
    fn an_edited_node_stands_in_as_it_was() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        sim.settle(eye, None);
        sim.pace = 0;
        let grid = sim.grid;
        // A ball under the ground, in rock drawn coarse.
        let node = sim.ground_node(0.0, 0.0);
        let half = |c: i32| (c * CHUNK + CHUNK / 2) * 2;
        let deep = node.cz - 40;
        let ball = crate::edits::FaceBrush {
            flags: u32::from(node.face) | crate::edits::SHAPE_CUBE << 6,
            radius_half: 40,
            k_lo: half(deep) - 40,
            k_hi: half(deep) + 40,
            center: [half(node.cx), half(node.cy), half(deep), 40],
            ball: [0; 4],
        };
        let rock = sim.over(NodeKey { cz: deep, ..node });
        assert!(rock.len() == 1 && rock[0].level > 1 && sim.drawn[&rock[0]] == Kind::Solid);
        let mut view = no_edits(&grid);
        view.version = 1;
        view.faces.set_recent(vec![ball]);
        view.recent_index = super::super::classify::BrushIndex::new(&[ball], 0, false);
        sim.planner().set_edits(&grid, Arc::new(view));
        let boxes: Arc<[NodeBox]> = (0..3)
            .map(|level| {
                let one = |c: i32| [c >> level; 2];
                NodeBox {
                    level,
                    x: one(node.cx),
                    y: one(node.cy),
                    z: one(deep),
                }
            })
            .collect();
        sim.planner().apply(Event::Edited(node.face, boxes));
        let dug = NodeKey { cz: deep, ..node };
        let plan = sim.step(eye, DVec3::ZERO, None);
        assert_eq!(sim.over(dug), [dug], "drawn at the level the eye wants");
        assert_eq!(sim.drawn[&dug], Kind::Solid, "as the rock it was");
        assert!(plan.requests.contains(&dug));
        sim.pace = usize::MAX;
        sim.settle(eye, None);
        assert_eq!(sim.drawn[&dug], Kind::Mixed);
        sim.assert_covers_once();

        // Found to hold nothing: air, until an edit touches it.
        sim.resident.remove(&dug);
        sim.planner().apply(Event::Emptied(dug));
        sim.settle(eye, None);
        assert!(sim.over(dug).is_empty());
        let one = |c: i32| [c, c];
        let touched = [NodeBox {
            level: 0,
            x: one(dug.cx),
            y: one(dug.cy),
            z: one(dug.cz),
        }];
        sim.planner()
            .apply(Event::Edited(dug.face, Arc::new(touched)));
        sim.pace = 0;
        let plan = sim.step(eye, DVec3::ZERO, None);
        assert!(plan.requests.contains(&dug) && sim.over(dug).is_empty());
    }

    /// A cave only the finest levels show, deep under the ground, is drawn
    /// where they are, and the rock around it once.
    #[test]
    fn a_cave_its_parents_do_not_show_is_drawn() {
        let mut sim = Sim::new();
        let eye = sim.at(0.0, 0.0, 150.0);
        let node = sim.ground_node(0.0, 0.0);
        let deep = node.cz - 20;
        sim.cave = Some((node.footprint(), (deep * CHUNK + 8, deep * CHUNK + 40)));
        sim.settle(eye, None);
        let cave = NodeKey { cz: deep, ..node };
        assert_eq!(sim.over(cave), [cave]);
        assert_eq!(sim.drawn[&cave], Kind::Mixed);
        let beside = NodeKey {
            cx: node.cx + 1,
            ..cave
        };
        assert_eq!(sim.over(beside).len(), 1);
        assert_eq!(sim.drawn[&sim.over(beside)[0]], Kind::Solid);
        sim.assert_covers_once();
    }

    /// Children are estimated from the measured quarter over each: a wall
    /// under one quarter makes its child tall, not the others.
    #[test]
    fn children_are_estimated_from_their_quarter() {
        let mut sim = Sim::new();
        let planner = sim.planner();
        let root = planner.roots[0];
        let fp = planner.branches[root as usize].fp;
        let (plain, wall) = (Ranges(-3, 2), Ranges(-3, 40));
        planner.apply(Event::Measured(
            fp,
            [Some(plain), Some(plain), Some(wall), None],
        ));
        planner.make_children(root);
        let ranges: Vec<Ranges> = planner
            .children(root)
            .map(|c| planner.branches[c as usize].ranges)
            .collect();
        // A quarter that measured nothing: the whole.
        let expected = [plain.child(), plain.child(), wall.child(), wall.child()];
        assert_eq!(ranges[..], expected[..ranges.len()]);
        assert!(ranges.len() > 2);
    }

    /// What a plan costs (`--ignored --nocapture`): a cruise and a descent
    /// at ten plans a second, everything generated at once.
    #[test]
    #[ignore]
    fn plan_cost() {
        for name in ["cruise", "descent"] {
            let mut sim = Sim::new();
            let path = |t: f64, sim: &Sim| match name {
                "cruise" => sim.at(30_000.0 * t, 0.0, 400.0),
                _ => {
                    let h = 2.0 * 200_000.0f64.powf(1.0 - t / 20.0);
                    sim.at(30.0 * h, 0.0, h + 130.0)
                }
            };
            let (mut ms, mut visits) = (Vec::new(), 0);
            for n in 0..200 {
                let t = f64::from(n) * 0.1;
                let (eye, ahead) = (path(t, &sim), path(t + 0.1, &sim));
                let view = View {
                    forward: ((ahead - eye).normalize() - eye.normalize() * 0.15).normalize(),
                    cos_half: 0.6f64.cos(),
                };
                let grid = sim.grid;
                let mut scale = Scale::new();
                sim.step(eye, (ahead - eye) * 10.0, Some(view));
                sim.frame += 5;
                let frame = sim.frame;
                let started = std::time::Instant::now();
                let plan = sim.planner().plan(
                    &grid,
                    eye,
                    (ahead - eye) * 10.0,
                    Some(view),
                    frame,
                    &mut scale,
                    &mut { Switches::JOB },
                );
                ms.push(started.elapsed().as_secs_f64() * 1e3);
                for k in &plan.removed {
                    sim.drawn.remove(k);
                }
                sim.drawn.extend(plan.added.iter().copied());
                visits += plan.visits;
            }
            ms.sort_by(f64::total_cmp);
            eprintln!(
                "plan_cost {name}: ms p50 {:.2} p95 {:.2} max {:.2}; {} branches, {} resident, {} drawn; {} visits a plan",
                ms[ms.len() / 2],
                ms[ms.len() * 95 / 100],
                ms[ms.len() - 1],
                sim.planner().index.len(),
                sim.resident.len(),
                sim.drawn.len(),
                visits / ms.len(),
            );
        }
    }
}
