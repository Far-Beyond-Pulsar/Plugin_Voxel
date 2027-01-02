//! The drawn cut of the chunk octree and its GPU chunk table, kept up to
//! date by the nodes that change: a frame costs what changed, not what is
//! resident (`docs/chunk-octree.md`).
//!
//! The table holds an entry for every drawn node and every ancestor of
//! one, key `(face | level << 8, cx, cy, cz)`, value `(slot, state, kind |
//! under | lo << 8, hi)`: the node's chunk slot (-1: none), whether a pixel
//! shows it (`choice`), what it holds (`KIND_*`; an ancestor's is its drawn
//! self's if it is drawn too, else `KIND_ANCESTOR`), whether a strict
//! ancestor is drawn (`UNDER_DRAWN`) and its content: the
//! box of its cells anything non-empty may occupy, `x | y << 7 | z << 14`
//! for its low and high corners ([lo, hi); lo > hi: nothing), and a Solid
//! node's material in bits 24..32 of the high corner's word
//! (what its rock shows: `DrawnSet::set_rock`). A drawn
//! Mixed chunk's content is its occupied layers over its footprint, a
//! Solid node's its whole box, an ancestor's the union of its
//! children's (rounded out to its cells). Empty nodes have no entry: a
//! refined ancestor whose child has none is air there.
//!
//! A switch between levels fades: for [`FADE_SECONDS`] both sides are drawn
//! and each pixel shows one, by a dither `r` in [0, 1024) that moves each
//! frame (TSR blends them). Fades are timed on a clock of [`FADE_TICKS`] a
//! fade ([`fade_ticks`]), so they last as long at any frame rate. A node's
//! `state` says which side it is (`choice`): 1 drawn, 0 an ancestor; else
//! fading since tick `start`, `2 + (start << 2) + incoming + 2 coarse`
//! (start modulo 2^20): an incoming node shows
//! where r < q, an outgoing one where r >= q, with q rising from 0 to 1024
//! over the fade, so each point is shown once; where a node does not show,
//! the other level does (finer under the coarse side, coarser over the
//! fine side).
//!
//! The table is open addressing with linear probing over a fixed power of
//! two of entries (an empty key's x is -1), mirrored on the CPU; deletion
//! shifts the probe run back, so lookups never meet a tombstone. Only
//! changed entries are uploaded.

use super::classify::{Kind, NodeKey};
use super::cut::{
    self, child_number, Cut, Drawn, Entry, Fade, CAME, CAME_UNDER, GONE, GONE_UNDER, SNAPPED,
};
use super::tops::Tops;
use crate::grid::Grid;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// A drawn chunk, as the cull and the seed need it.
#[derive(Clone, Copy, Debug)]
pub struct DrawnChunk {
    pub slot: u32,
}

/// A drawn node's chunk: its slot and occupied layers [lo, hi) (the whole
/// chunk until read back).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeChunk {
    pub slot: u32,
    pub z: (f64, f64),
}

const NONE: u32 = u32::MAX;
/// Entries a lookup looks at before it gives up (`find_entry` of
/// chunk_draw.wgsl). The table grows where an entry would be further from its
/// place, so every one is found. A half full table of a million entries has
/// runs of 40 to 60; most lookups end within two.
pub(super) const PROBES: u32 = 256;

const EMPTY: [i32; 4] = [-1, 0, 0, 0];

/// `KIND_*`: a table entry's kind (`chunk_draw.wgsl`).
pub const KIND_MIXED: i32 = 0;
pub const KIND_SOLID: i32 = 1;
pub const KIND_ANCESTOR: i32 = 3;
/// A bit of an entry's kind word: a strict ancestor of the node is drawn
/// (during a switch, a coarse node fading over its finer side). Only then
/// can a search climbing from an ancestor entry meet a node shown over it
/// (`place_at`), so the draw climbs only then.
pub const UNDER_DRAWN: i32 = 16;

/// Seconds a switch between levels fades over.
pub const FADE_SECONDS: f64 = 0.25;
/// Ticks of the fade clock a switch fades over.
pub const FADE_TICKS: u64 = 1024;
/// Frames a fade takes at least, however slow they are: one drawn over fewer
/// is a pop.
const FADE_MIN_FRAMES: u64 = 4;

/// How far the fade clock moves in a frame `seconds` after the last.
pub fn fade_ticks(seconds: f64) -> u64 {
    ((seconds / FADE_SECONDS * FADE_TICKS as f64) as u64).clamp(1, FADE_TICKS / FADE_MIN_FRAMES)
}

/// A box of a node's cells, [lo, hi) per axis; lo > hi on x when empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Content {
    pub lo: [i32; 3],
    pub hi: [i32; 3],
}

impl Content {
    const NOTHING: Self = Self {
        lo: [64; 3],
        hi: [0; 3],
    };
    const FULL: Self = Self {
        lo: [0; 3],
        hi: [64; 3],
    };

    pub fn is_empty(&self) -> bool {
        (0..3).any(|a| self.lo[a] >= self.hi[a])
    }

    fn union(self, o: Self) -> Self {
        if o.is_empty() {
            return self;
        }
        if self.is_empty() {
            return o;
        }
        Self {
            lo: [0, 1, 2].map(|a| self.lo[a].min(o.lo[a])),
            hi: [0, 1, 2].map(|a| self.hi[a].max(o.hi[a])),
        }
    }

    /// A child's content (child `n`: bit 0 x, 1 y, 2 z) in its parent's
    /// cells, rounded out.
    fn in_parent(self, n: usize) -> Self {
        if self.is_empty() {
            return Self::NOTHING;
        }
        let at = [(n & 1) as i32, ((n >> 1) & 1) as i32, ((n >> 2) & 1) as i32];
        Self {
            lo: [0, 1, 2].map(|a| at[a] * 32 + self.lo[a].div_euclid(2)),
            hi: [0, 1, 2].map(|a| at[a] * 32 + (self.hi[a] + 1).div_euclid(2)),
        }
    }

    fn packed(&self) -> (i32, i32) {
        let pack = |c: [i32; 3]| c[0] | (c[1] << 7) | (c[2] << 14);
        if self.is_empty() {
            return (pack(Self::NOTHING.lo), pack(Self::NOTHING.hi));
        }
        (pack(self.lo), pack(self.hi))
    }
}

impl Drawn {
    fn content(&self) -> Content {
        match (self.kind, self.chunk) {
            (Kind::Mixed, Some(c)) => Content {
                lo: [0, 0, c.z.0.floor() as i32],
                hi: [64, 64, c.z.1.ceil() as i32],
            },
            (Kind::Mixed, None) | (Kind::Empty, _) => Content::NOTHING,
            (Kind::Solid, _) => Content::FULL,
        }
    }

    fn kind_code(&self) -> i32 {
        match self.kind {
            Kind::Mixed | Kind::Empty => KIND_MIXED,
            Kind::Solid => KIND_SOLID,
        }
    }
}

impl Fade {
    /// The state of an entry fading so.
    fn state(&self) -> i32 {
        2 + (((self.start & START_MASK) as i32) << 2)
            + i32::from(self.incoming)
            + 2 * i32::from(self.coarse)
    }
}

/// Fade starts are kept modulo this.
const START_MASK: u64 = (1 << 20) - 1;

/// What a pixel with dither `r` does at a node of `state` at tick `now`: 1
/// shows it, 0 looks finer, 2 coarser (`chunk_draw.wgsl`'s `choice`).
#[cfg(test)]
fn choice(state: i32, r: i32, now: u64) -> i32 {
    if state < 2 {
        return state;
    }
    let f = state - 2;
    let elapsed = now.wrapping_sub((f >> 2) as u64) & START_MASK;
    let q = (elapsed * 1024 / FADE_TICKS).min(1024) as i32;
    if (r < q) == (f & 1 != 0) {
        1
    } else if f & 2 != 0 {
        0
    } else {
        2
    }
}

pub fn key_hash(k: [i32; 4]) -> u32 {
    let mut h = (k[0] as u32).wrapping_mul(0x9E37_79B1);
    h = (h ^ k[1] as u32).wrapping_mul(0x85EB_CA77);
    h = (h ^ k[2] as u32).wrapping_mul(0xC2B2_AE3D);
    h = (h ^ k[3] as u32).wrapping_mul(0x27D4_EB2F);
    h ^ (h >> 15)
}

pub struct DrawnSet {
    /// Drawn chunks with a slot (the cull's list).
    pub list: Vec<DrawnChunk>,
    /// Index in `list` by slot.
    position: Vec<u32>,
    /// The drawn nodes and their ancestors.
    pub(super) cut: Cut,
    /// Nodes drawn, nodes with an entry in the table, nodes fading.
    drawn: usize,
    entries: usize,
    fading: usize,
    /// The coarsest nodes with an entry.
    roots: FxHashSet<u32>,
    /// Nodes to settle, by level.
    touched: Vec<Vec<u32>>,
    /// Fades in the order they end: their start, node and its key. One that
    /// ended before (`snap`) is no longer its node's.
    ending: VecDeque<(u64, u32, NodeKey)>,
    /// Each volume's grid (`ChunkWorld`'s volume indices).
    grids: Vec<Option<Grid>>,
    /// How high the cut stands about the eyes that asked.
    pub(super) tops: std::sync::Mutex<Tops>,
    /// Entries: key then value.
    table: Vec<[i32; 4]>,
    mask: u32,
    max_entries: usize,
    /// The most entries a lookup looks at to find one, since the table was
    /// last filled.
    longest: u32,
    rebuilt: bool,
    /// Entries changed since the last upload.
    dirty: Vec<u32>,
    /// Bumped whenever `list` changes (its slots are uploaded then).
    version: u64,
    /// Materials of uniform nodes about to be added (`set_rock`).
    rocks: FxHashMap<NodeKey, u8>,
}

impl DrawnSet {
    /// `slots` chunk slots, a table of `entries` (a power of two); each
    /// volume's nodes up to its coarsest level ([`Self::set_volume`]).
    pub fn new(slots: usize, entries: usize) -> Self {
        assert!(entries.is_power_of_two());
        Self {
            list: Vec::new(),
            position: vec![NONE; slots],
            cut: Cut::default(),
            drawn: 0,
            entries: 0,
            fading: 0,
            roots: FxHashSet::default(),
            touched: Vec::new(),
            ending: VecDeque::new(),
            grids: Vec::new(),
            tops: Default::default(),
            table: vec![EMPTY; 2 * entries],
            mask: entries as u32 - 1,
            max_entries: (1 << 20).max(entries),
            longest: 0,
            rebuilt: false,
            dirty: Vec::new(),
            version: 0,
            rocks: FxHashMap::default(),
        }
    }

    /// Cap automatic open-addressed table growth (`max_entries` is a power of two).
    pub fn set_max_table_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries.max(self.table.len() / 2);
    }

    /// Whether the backing table was reallocated and rehashed since the last call.
    pub fn take_table_rebuilt(&mut self) -> bool {
        std::mem::take(&mut self.rebuilt)
    }

    /// What Solid node `key`, added by the next update, shows
    /// where a ray hits it (a ray meets such rock where an edit uncovers
    /// it before its chunk is generated).
    pub fn set_rock(&mut self, key: NodeKey, material: u8) {
        self.rocks.insert(key, material);
    }

    /// `slots` chunk slots (no fewer than before) and a table of
    /// `entries` (a power of two); whether the table grew (its entries
    /// placed again: upload it whole).
    pub fn grow(&mut self, slots: usize, entries: usize) -> bool {
        self.position.resize(slots, NONE);
        if entries <= self.table.len() / 2 {
            return false;
        }
        self.rehash_table(entries);
        true
    }

    /// Whether the open-addressed table is at or above a 50% load factor.
    pub fn needs_table_growth(&self) -> bool {
        self.entries * 2 >= self.table.len() / 2
    }

    /// Double the open-addressed table up to `max_entries` (a power of two),
    /// returning whether it grew (its entries placed again: upload it whole).
    pub fn grow_table(&mut self, max_entries: usize) -> bool {
        let cap = self.table.len() / 2;
        let next = (cap * 2).min(max_entries);
        if !next.is_power_of_two() || next <= cap {
            return false;
        }
        self.rehash_table(next);
        true
    }

    fn rehash_table(&mut self, entries: usize) {
        let old = std::mem::replace(&mut self.table, vec![EMPTY; 2 * entries]);
        self.mask = entries as u32 - 1;
        self.longest = 0;
        for pair in old.chunks_exact(2) {
            if pair[0][0] != -1 {
                self.insert_slot(pair[0], pair[1]);
            }
        }
        self.dirty.clear();
        self.rebuilt = true;
    }

    pub fn mask(&self) -> u32 {
        self.mask
    }

    /// Volume `volume`'s nodes are `grid`'s, up to its coarsest level.
    pub fn set_volume(&mut self, volume: u16, grid: Grid) {
        let v = usize::from(volume);
        if self.grids.len() <= v {
            self.grids.resize(v + 1, None);
        }
        self.grids[v] = Some(grid);
        // More levels: nodes over what were the coarsest.
        for id in self.cut.raise(volume, grid.levels() - 1) {
            for child in self.cut.under(id) {
                self.roots.remove(&child);
            }
            self.touch(id);
        }
        self.settle_entries();
    }

    pub(super) fn grid(&self, volume: u16) -> Option<Grid> {
        self.grids.get(usize::from(volume)).copied().flatten()
    }

    fn top_level(&self, volume: u16) -> u32 {
        self.grid(volume).map_or(0, |g| g.levels() - 1)
    }

    /// Volume `volume`'s coarsest nodes with anything drawn in them.
    pub(super) fn roots(&self, volume: u16) -> impl Iterator<Item = u32> + '_ {
        self.roots
            .iter()
            .copied()
            .filter(move |&id| self.cut[id].key.volume == volume)
    }

    /// Changes whenever the drawn chunks do.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The whole table (its first upload).
    pub fn table(&self) -> &[[i32; 4]] {
        &self.table
    }

    /// At tick `now` of the fade clock: nodes `removed` stop being drawn,
    /// drawn nodes that `changed` take their chunks again, nodes `added` are
    /// drawn as their kind with the chunk `chunk_of` gives. A node replaced
    /// by finer or coarser ones fades out as they fade in. A fade goes on
    /// when a chunk under it changes (every new chunk does, when its layers
    /// are read back a frame or two after it is first drawn).
    pub fn update(
        &mut self,
        added: &[(NodeKey, Kind)],
        removed: &[NodeKey],
        changed: &FxHashSet<NodeKey>,
        now: u64,
        mut chunk_of: impl FnMut(NodeKey) -> Option<NodeChunk>,
    ) {
        while let Some(&(start, id, key)) = self.ending.front() {
            if now < start + FADE_TICKS {
                break;
            }
            self.ending.pop_front();
            let node = &self.cut[id];
            if node.key == key && node.fade.is_some_and(|f| f.start == start) {
                self.end_fade(id);
            }
        }
        // What this update marks, to be cleared after it.
        let mut marked: Vec<u32> = Vec::new();
        // A switch the plan changes again, or one of whose nodes lost its
        // chunk, ends at once (with every switch it overlaps).
        if self.fading > 0 {
            let lost: Vec<NodeKey> = changed
                .iter()
                .copied()
                .filter(|&k| {
                    let fades = |id| self.cut[id].fade.is_some();
                    self.cut.find(k).is_some_and(fades) && chunk_of(k).is_none()
                })
                .collect();
            for key in added.iter().map(|a| &a.0).chain(removed).chain(&lost) {
                self.snap(*key, &mut marked);
            }
        }
        let mut gone: Vec<u32> = Vec::with_capacity(removed.len());
        for &key in removed {
            let Some(id) = self.cut.find(key) else {
                continue;
            };
            if self.cut[id].drawn.is_some() && self.mark(id, GONE, &mut marked) {
                gone.push(id);
            }
        }
        let mut came: Vec<(u32, Kind)> = Vec::with_capacity(added.len());
        for &(key, kind) in added {
            let id = self.cut.make(key, self.top_level(key.volume));
            if self.mark(id, CAME, &mut marked) {
                came.push((id, kind));
            } else if let Some(c) = came.iter_mut().find(|c| c.0 == id) {
                // Added twice: as the last says.
                c.1 = kind;
            }
        }
        for &id in &gone {
            self.mark_over(id, GONE_UNDER, &mut marked);
        }
        // A node drawn as something else is removed, then added.
        for &(id, _) in &came {
            if self.cut[id].marks & GONE == 0 {
                self.mark_over(id, CAME_UNDER, &mut marked);
            }
        }
        let is_under =
            |cut: &Cut, id: u32, mark: u8| cut.over(id).any(|a| cut[a].marks & mark != 0);
        for &id in &gone {
            if self.cut[id].marks & CAME != 0 {
                self.drop_node(id);
                continue;
            }
            // Finer nodes came under it, or a coarser one over it.
            let coarse = self.cut[id].marks & CAME_UNDER != 0;
            if coarse || is_under(&self.cut, id, CAME) {
                self.start_fade(
                    id,
                    Fade {
                        start: now,
                        incoming: false,
                        coarse,
                    },
                );
                self.touch(id);
            } else {
                self.drop_node(id);
            }
        }
        for &key in changed {
            let Some(id) = self.cut.find(key) else {
                continue;
            };
            let Some(old) = self.cut[id].drawn else {
                continue;
            };
            let chunk = chunk_of(key);
            if old.chunk.map(|c| c.slot) != chunk.map(|c| c.slot) {
                self.unlist(old.chunk);
                self.list(chunk);
            }
            self.cut[id].drawn = Some(Drawn { chunk, ..old });
            self.touch(id);
        }
        for (id, kind) in came {
            let node = &self.cut[id];
            if node.drawn.is_some() {
                continue;
            }
            let (key, marks) = (node.key, node.marks);
            let coarse = marks & GONE_UNDER != 0;
            if marks & GONE == 0 && (coarse || is_under(&self.cut, id, GONE)) {
                self.start_fade(
                    id,
                    Fade {
                        start: now,
                        incoming: true,
                        coarse,
                    },
                );
            }
            let chunk = if kind == Kind::Mixed {
                chunk_of(key)
            } else {
                None
            };
            let rock = self.rocks.get(&key).copied().unwrap_or(0);
            self.add_node(id, Drawn { kind, chunk, rock });
        }
        self.rocks.clear();
        for id in marked {
            self.cut[id].marks = 0;
        }
        self.settle_entries();
    }

    /// Marks `id`; whether it was not yet.
    fn mark(&mut self, id: u32, mark: u8, marked: &mut Vec<u32>) -> bool {
        let marks = &mut self.cut[id].marks;
        if *marks == 0 {
            marked.push(id);
        }
        let new = *marks & mark == 0;
        *marks |= mark;
        new
    }

    /// Marks every node over `id`.
    fn mark_over(&mut self, id: u32, mark: u8, marked: &mut Vec<u32>) {
        let mut at = self.cut[id].over;
        while at != cut::NONE && self.mark(at, mark, marked) {
            at = self.cut[at].over;
        }
    }

    fn start_fade(&mut self, id: u32, fade: Fade) {
        self.ending.push_back((fade.start, id, self.cut[id].key));
        if self.cut[id].fade.replace(fade).is_none() {
            self.fading += 1;
            self.count_fade(id, true);
        }
    }

    /// Counts a fade of `id` that started or ended into the nodes over it.
    fn count_fade(&mut self, id: u32, started: bool) {
        let mut at = self.cut[id].over;
        while at != cut::NONE {
            let node = &mut self.cut[at];
            if started {
                node.fades_under += 1;
            } else {
                node.fades_under -= 1;
            }
            at = node.over;
        }
    }

    /// The fade of `id` ends: an outgoing node leaves.
    fn end_fade(&mut self, id: u32) {
        let Some(fade) = self.cut[id].fade.take() else {
            return;
        };
        self.fading -= 1;
        self.count_fade(id, false);
        if fade.incoming {
            self.touch(id);
        } else {
            self.drop_node(id);
        }
    }

    /// End the fades overlapping `key` now, and those overlapping them.
    fn snap(&mut self, key: NodeKey, marked: &mut Vec<u32>) {
        // One not there has none under it either.
        let Some(first) = self.cut.find_at_or_over(key, self.top_level(key.volume)) else {
            return;
        };
        let mut work = vec![(first, self.cut[first].key == key)];
        let mut hit: Vec<u32> = Vec::new();
        while let Some((from, under)) = work.pop() {
            let mut at = from;
            while at != cut::NONE && self.mark(at, SNAPPED, marked) {
                if self.cut[at].fade.is_some() {
                    hit.push(at);
                }
                at = self.cut[at].over;
            }
            if under && self.cut[from].fades_under > 0 {
                let mut down = vec![from];
                while let Some(d) = down.pop() {
                    for c in self.cut.under(d) {
                        if self.cut[c].fade.is_some() {
                            hit.push(c);
                        }
                        if self.cut[c].fades_under > 0 {
                            down.push(c);
                        }
                    }
                }
            }
            for id in hit.drain(..) {
                self.end_fade(id);
                work.push((id, true));
            }
        }
    }

    /// Whether `node` is drawn.
    pub fn holds(&self, node: NodeKey) -> bool {
        self.cut
            .find(node)
            .is_some_and(|id| self.cut[id].drawn.is_some())
    }

    /// Whether `node` is drawn or an ancestor of a drawn node.
    pub fn in_cut(&self, node: NodeKey) -> bool {
        self.cut
            .find(node)
            .is_some_and(|id| self.cut[id].entry.is_some())
    }

    /// Drawn nodes of volume `volume`.
    pub fn nodes_of(&self, volume: u16) -> Vec<NodeKey> {
        self.cut
            .iter()
            .filter(|n| n.key.volume == volume && n.drawn.is_some())
            .map(|n| n.key)
            .collect()
    }

    /// `node`'s drawn state (diagnostics): drawn, its entry's state (1
    /// drawn, 0 an ancestor, else fading) and its fade (start, incoming,
    /// coarse side).
    pub fn describe(&self, node: NodeKey) -> (bool, Option<i32>, Option<(u64, bool, bool)>) {
        let Some(node) = self.cut.find(node).map(|id| &self.cut[id]) else {
            return (false, None, None);
        };
        (
            node.drawn.is_some(),
            node.entry.map(|e| e.value[1]),
            node.fade.map(|f| (f.start, f.incoming, f.coarse)),
        )
    }

    /// Nodes drawn.
    pub fn node_count(&self) -> usize {
        self.drawn
    }

    /// Drawn nodes fading in or out.
    pub fn fading(&self) -> usize {
        self.fading
    }

    fn drop_node(&mut self, id: u32) {
        if let Some(d) = self.cut[id].drawn.take() {
            self.drawn -= 1;
            self.unlist(d.chunk);
            self.touch(id);
            self.tell_under(id);
        }
    }

    fn add_node(&mut self, id: u32, drawn: Drawn) {
        self.drawn += 1;
        self.list(drawn.chunk);
        self.cut[id].drawn = Some(drawn);
        self.touch(id);
        self.tell_under(id);
    }

    /// `id` is to be settled.
    fn touch(&mut self, id: u32) {
        let node = &mut self.cut[id];
        if std::mem::replace(&mut node.touched, true) {
            return;
        }
        let level = node.key.level as usize;
        if self.touched.len() <= level {
            self.touched.resize_with(level + 1, Vec::new);
        }
        self.touched[level].push(id);
    }

    /// Tells the nodes under `id`, drawn from now on or no longer, whether a
    /// strict ancestor of them is (`UNDER_DRAWN`): down to those drawn
    /// themselves, whose own nodes under them know of one anyway.
    fn tell_under(&mut self, id: u32) {
        let mut down = vec![id];
        while let Some(d) = down.pop() {
            let node = &self.cut[d];
            let drawn = node.drawn.is_some() || node.under_drawn;
            for c in self.cut.under(d) {
                let child = &mut self.cut[c];
                if child.under_drawn == drawn {
                    continue;
                }
                child.under_drawn = drawn;
                if child.drawn.is_none() {
                    down.push(c);
                }
                self.touch(c);
            }
        }
    }

    /// Recompute the touched entries, finest first, and their ancestors
    /// while they change; a node with nothing drawn at or under it leaves.
    fn settle_entries(&mut self) {
        let mut tops = std::mem::take(
            self.tops
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let mut level = 0;
        while level < self.touched.len() {
            let mut settle = std::mem::take(&mut self.touched[level]);
            for id in settle.drain(..) {
                self.settle(id, &mut tops);
            }
            // (Its room is kept; settling a level touches none of it.)
            self.touched[level] = settle;
            level += 1;
        }
        *self
            .tops
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = tops;
    }

    fn settle(&mut self, id: u32, tops: &mut Tops) {
        let node = &mut self.cut[id];
        node.touched = false;
        let (key, over, old, drawn) = (node.key, node.over, node.entry, node.drawn);
        let node = &self.cut[id];
        let below = self
            .cut
            .under(id)
            .map(|c| &self.cut[c])
            .filter_map(|c| c.entry.map(|e| e.content.in_parent(child_number(c.key))))
            .reduce(Content::union);
        let new = (drawn.is_some() || below.is_some()).then(|| {
            let content = drawn
                .map_or(Content::NOTHING, |d| d.content())
                .union(below.unwrap_or(Content::NOTHING));
            let (lo, hi) = content.packed();
            let under = if node.under_drawn { UNDER_DRAWN } else { 0 };
            let value = match drawn {
                Some(d) => [
                    d.chunk.map_or(-1, |c| c.slot as i32),
                    node.fade.map_or(1, |f| f.state()),
                    d.kind_code() | under | (lo << 8),
                    hi | (i32::from(d.rock) << 24),
                ],
                None => [-1, 0, KIND_ANCESTOR | under | (lo << 8), hi],
            };
            Entry { content, value }
        });
        if new == old && new.is_some() {
            return;
        }
        // What the kept tops need know: the drawn nodes themselves (an
        // ancestor's box only holds theirs).
        if tops.any() && (drawn.is_some() || new.is_none()) {
            if let (Some(d), Some(grid)) = (drawn, self.grid(key.volume)) {
                tops.raise(&grid, key, d.content());
            }
            if old.is_some() {
                tops.lower();
            }
        }
        self.cut[id].entry = new;
        match new {
            Some(e) => {
                self.entries += usize::from(old.is_none());
                if over == cut::NONE {
                    self.roots.insert(id);
                }
                self.put(key.table_key(), e.value);
            }
            None => {
                self.roots.remove(&id);
                self.cut.leave(id);
                if old.is_some() {
                    self.entries -= 1;
                    self.take(key.table_key());
                }
            }
        }
        if over != cut::NONE {
            self.touch(over);
        }
    }

    /// Lists a drawn node's chunk (the cull's list), and takes it off.
    fn list(&mut self, chunk: Option<NodeChunk>) {
        if let Some(c) = chunk {
            self.version += 1;
            self.position[c.slot as usize] = self.list.len() as u32;
            self.list.push(DrawnChunk { slot: c.slot });
        }
    }

    fn unlist(&mut self, chunk: Option<NodeChunk>) {
        if let Some(c) = chunk {
            self.remove(c.slot);
        }
    }

    fn remove(&mut self, slot: u32) {
        let at = self.position[slot as usize];
        if at == NONE {
            return;
        }
        self.version += 1;
        self.list.swap_remove(at as usize);
        self.position[slot as usize] = NONE;
        if let Some(moved) = self.list.get(at as usize) {
            self.position[moved.slot as usize] = at;
        }
    }

    /// Set entry `key`'s value, adding the entry if absent.
    fn put(&mut self, key: [i32; 4], value: [i32; 4]) {
        while self.needs_table_growth() && self.grow_table(self.max_entries) {}
        let i = self.insert_slot(key, value);
        while self.longest > PROBES && self.grow_table(self.max_entries) {}
        if !self.rebuilt {
            self.dirty.push(i);
        }
    }

    fn insert_slot(&mut self, key: [i32; 4], value: [i32; 4]) -> u32 {
        let cap = self.mask as usize + 1;
        let mut i = key_hash(key) & self.mask;
        for probe in 1..=cap as u32 {
            let cur = self.table[2 * i as usize];
            if cur[0] == -1 || cur == key {
                self.longest = self.longest.max(probe);
                self.table[2 * i as usize] = key;
                self.table[2 * i as usize + 1] = value;
                return i;
            }
            i = (i + 1) & self.mask;
        }
        panic!("chunk_table saturated ({} entries)", self.entries);
    }

    /// Remove entry `key` (present).
    fn take(&mut self, key: [i32; 4]) {
        // Find the entry, then shift the run after it back.
        let cap = self.mask as usize + 1;
        let mut i = key_hash(key) & self.mask;
        let mut found = false;
        for _ in 0..cap {
            if self.table[2 * i as usize] == key {
                found = true;
                break;
            }
            if self.table[2 * i as usize][0] == -1 {
                break;
            }
            i = (i + 1) & self.mask;
        }
        assert!(found, "chunk_table missing key {key:?}");
        let mut j = i;
        for _ in 0..cap {
            j = (j + 1) & self.mask;
            let k = self.table[2 * j as usize];
            if k[0] == -1 {
                break;
            }
            let home = key_hash(k) & self.mask;
            // The entry at j may move to i unless its home lies in (i, j].
            let stays = if i <= j {
                i < home && home <= j
            } else {
                i < home || home <= j
            };
            if !stays {
                self.table[2 * i as usize] = k;
                self.table[2 * i as usize + 1] = self.table[2 * j as usize + 1];
                self.dirty.push(i);
                i = j;
            }
        }
        self.table[2 * i as usize] = EMPTY;
        self.dirty.push(i);
    }

    pub fn contains(&self, slot: u32) -> bool {
        self.position[slot as usize] != NONE
    }

    /// The entries changed since the last call, each as its index, key
    /// and value (`chunk_table.wgsl`).
    pub fn take_changes(&mut self) -> Vec<[i32; 4]> {
        let mut dirty = std::mem::take(&mut self.dirty);
        dirty.sort_unstable();
        dirty.dedup();
        dirty
            .into_iter()
            .flat_map(|i| {
                [
                    [i as i32, 0, 0, 0],
                    self.table[2 * i as usize],
                    self.table[2 * i as usize + 1],
                ]
            })
            .collect()
    }

    /// Entry `key`'s value (as the GPU lookup finds it).
    #[cfg(test)]
    fn find(&self, key: [i32; 4]) -> Option<[i32; 4]> {
        let mut i = key_hash(key) & self.mask;
        loop {
            let k = self.table[2 * i as usize];
            if k[0] == -1 {
                return None;
            }
            if k == key {
                return Some(self.table[2 * i as usize + 1]);
            }
            i = (i + 1) & self.mask;
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in super::super) fn rng(mut state: u64) -> impl FnMut() -> u64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// A grid whose coarsest level is `top`.
    fn grid_up_to(top: u32) -> Grid {
        (0..24)
            .filter_map(|n| {
                let size = f64::from(64u32 << n) * 0.1;
                Grid::plane(crate::grid::Shape::Plane, size, 0.1).ok()
            })
            .find(|grid| grid.levels() == top + 1)
            .expect("a plane of so many levels")
    }

    fn node(level: u32, cx: i32, cy: i32, cz: i32) -> NodeKey {
        NodeKey {
            volume: 0,
            face: 0,
            level,
            cx,
            cy,
            cz,
        }
    }

    /// The eight possible children of `key` (whether or not on its face).
    fn children(key: NodeKey) -> impl Iterator<Item = (usize, NodeKey)> {
        (0..8usize).filter(move |_| key.level > 0).map(move |n| {
            (
                n,
                NodeKey {
                    volume: key.volume,
                    face: key.face,
                    level: key.level - 1,
                    cx: key.cx * 2 + (n & 1) as i32,
                    cy: key.cy * 2 + ((n >> 1) & 1) as i32,
                    cz: key.cz * 2 + (n >> 2) as i32,
                },
            )
        })
    }

    /// A random cut of a level-`top` root: refined with probability 2/3
    /// each, a third of leaves Empty (not drawn), the rest Mixed.
    pub(in super::super) fn random_cut(
        top: u32,
        next: &mut impl FnMut() -> u64,
    ) -> Vec<(NodeKey, Kind)> {
        let mut drawn = Vec::new();
        let mut open = vec![node(top, 0, 0, 0)];
        while let Some(k) = open.pop() {
            if k.level > 0 && !next().is_multiple_of(3) {
                open.extend(children(k).map(|c| c.1));
            } else if !next().is_multiple_of(3) {
                drawn.push((
                    k,
                    if next().is_multiple_of(4) {
                        Kind::Solid
                    } else {
                        Kind::Mixed
                    },
                ));
            }
        }
        drawn
    }

    fn diff(a: &[(NodeKey, Kind)], b: &[(NodeKey, Kind)]) -> (Vec<(NodeKey, Kind)>, Vec<NodeKey>) {
        (
            a.iter().filter(|x| !b.contains(x)).copied().collect(),
            b.iter().filter(|x| !a.contains(x)).map(|x| x.0).collect(),
        )
    }

    /// The shown node over level-0 cell `p` for dither `r`, searched as the
    /// draw does: coarser while no entry says otherwise, finer through
    /// ancestors; a refined node without an entry for the child: air.
    fn search(
        set: &DrawnSet,
        p: [i32; 3],
        from: u32,
        r: i32,
        frame: u64,
    ) -> Option<Option<NodeKey>> {
        let at = |l: u32| node(l, p[0] >> l, p[1] >> l, p[2] >> l);
        let state = |l: u32| set.find(at(l).table_key()).map(|v| v[1]);
        let under = |l: u32| {
            set.find(at(l).table_key())
                .is_some_and(|v| v[2] & UNDER_DRAWN != 0)
        };
        let mut level = from;
        // Up to an entry.
        while state(level).is_none() {
            if level >= set.top_level(0) {
                return Some(None);
            }
            level += 1;
        }
        // An ancestor found climbing: a coarser node fading in over it may
        // show here (its finer side has no node over this point), when one
        // over it is drawn.
        if state(level) == Some(0) && under(level) {
            for l in level + 1..=set.top_level(0) {
                match state(l) {
                    Some(0) => continue,
                    Some(s) => {
                        if choice(s, r, frame) == 1 {
                            return Some(Some(at(l)));
                        }
                        break;
                    }
                    None => break,
                }
            }
        }
        // Up past ancestors (over the hidden fine side of a switch), down
        // through them; a missing node below is air.
        let mut way = 0;
        for _ in 0..64 {
            let Some(s) = state(level) else {
                return if way < 0 { Some(None) } else { None };
            };
            let go = if s == 0 && way > 0 {
                2
            } else {
                choice(s, r, frame)
            };
            match go {
                1 => return Some(Some(at(level))),
                0 if level > 0 && way <= 0 => {
                    way = -1;
                    level -= 1;
                }
                2 if level < set.top_level(0) && way >= 0 => {
                    way = 1;
                    level += 1;
                }
                _ => return None,
            }
        }
        None
    }

    /// Random cuts of a level-3 root, a new one every few frames: at every
    /// frame, for every dither and starting level, the search finds the one
    /// node shown over each finest cell (none where it is Empty), and each
    /// drawn node's entry carries its state.
    #[test]
    fn fades_show_every_cell_once() {
        let mut next = rng(0x2545_F491_4F6C_DD1D);
        let mut set = DrawnSet::new(1 << 14, 1 << 14);
        set.set_volume(0, grid_up_to(3));
        let mut last: Vec<(NodeKey, Kind)> = Vec::new();
        let mut slot = 0u32;
        let mut frame = 0;
        for round in 0..200 {
            let drawn = random_cut(3, &mut next);
            let (added, removed) = diff(&drawn, &last);
            set.update(&added, &removed, &Default::default(), frame, |_| {
                slot = (slot + 1) % (1 << 14);
                Some(NodeChunk {
                    slot,
                    z: (0.0, 64.0),
                })
            });
            last = drawn;
            for _ in 0..(next() % 20) {
                frame += fade_ticks(1.0 / 64.0);
                set.update(&[], &[], &Default::default(), frame, |_| None);
                for r in [0, 1, 511, 512, 1023] {
                    for _ in 0..40 {
                        let p = [
                            (next() % 8) as i32,
                            (next() % 8) as i32,
                            (next() % 8) as i32,
                        ];
                        // Nodes shown over p by their state.
                        let shown: Vec<NodeKey> = set
                            .nodes_of(0)
                            .into_iter()
                            .filter(|k| {
                                (0..3).all(|a| {
                                    [p[0], p[1], p[2]][a] >> k.level == [k.cx, k.cy, k.cz][a]
                                }) && choice(set.find(k.table_key()).unwrap()[1], r, frame) == 1
                            })
                            .collect();
                        assert!(shown.len() <= 1, "round {round}: {shown:?}");
                        // Each entry knows whether a strict ancestor is drawn.
                        for key in set.cut.iter().map(|n| n.key) {
                            let under = set.find(key.table_key()).unwrap()[2] & UNDER_DRAWN != 0;
                            let over = std::iter::successors(Some(key), |k| {
                                (k.level < 3).then(|| k.parent())
                            });
                            assert_eq!(
                                under,
                                over.skip(1).any(|a| set.holds(a)),
                                "round {round} {key:?}"
                            );
                        }
                        for from in 0..=3 {
                            let chain: Vec<_> = (0..=3u32)
                                .map(|l| {
                                    let k = node(l, p[0] >> l, p[1] >> l, p[2] >> l);
                                    (
                                        l,
                                        set.find(k.table_key())
                                            .map(|v| (v[1], choice(v[1], r, frame))),
                                        set.describe(k),
                                    )
                                })
                                .collect();
                            assert_eq!(
                                search(&set, p, from, r, frame),
                                Some(shown.first().copied()),
                                "round {round} frame {frame} r {r} at {p:?} from {from}: {chain:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A chunk's layers are read back a frame or two after it is first drawn:
    /// the fade it came in with goes on to its end, and with it the coarser
    /// node it replaces. One whose chunk is gone ends at once.
    #[test]
    fn a_chunk_read_back_does_not_end_its_fade() {
        let coarse = node(1, 0, 0, 0);
        let finer: Vec<(NodeKey, Kind)> = children(coarse).map(|c| (c.1, Kind::Mixed)).collect();
        let chunk = |k: NodeKey| {
            Some(NodeChunk {
                slot: (k.level * 8) + (k.cx + 2 * k.cy + 4 * k.cz) as u32,
                z: (0.0, 64.0),
            })
        };
        let switched = || {
            let mut set = DrawnSet::new(64, 64);
            set.set_volume(0, grid_up_to(1));
            set.update(&[(coarse, Kind::Mixed)], &[], &Default::default(), 0, chunk);
            set.update(&finer, &[coarse], &Default::default(), 0, chunk);
            assert_eq!(set.fading(), 9);
            set
        };
        let chunk_at = |set: &DrawnSet, k: NodeKey| {
            let id = set.cut.find(k).expect("a node drawn");
            set.cut[id].drawn.expect("drawn").chunk.expect("a chunk")
        };
        let read_back: FxHashSet<NodeKey> = [finer[3].0].into_iter().collect();

        let mut set = switched();
        let step = fade_ticks(1.0 / 60.0);
        let mut now = step;
        set.update(&[], &[], &read_back, now, |k| {
            chunk(k).map(|c| NodeChunk {
                z: (10.0, 20.0),
                ..c
            })
        });
        assert_eq!(chunk_at(&set, finer[3].0).z, (10.0, 20.0));
        while now + step < FADE_TICKS {
            assert_eq!(set.fading(), 9, "at tick {now}");
            now += step;
            set.update(&[], &[], &Default::default(), now, chunk);
        }
        set.update(&[], &[], &Default::default(), FADE_TICKS, chunk);
        assert_eq!((set.fading(), set.node_count()), (0, 8));

        let mut set = switched();
        set.update(&[], &[], &read_back, step, |_| None);
        assert_eq!((set.fading(), set.node_count()), (0, 8));
    }

    /// A fade lasts a quarter of a second at any frame rate, and four frames
    /// at least.
    #[test]
    fn a_fade_lasts_as_long_at_any_frame_rate() {
        for rate in [30.0, 60.0, 144.0, 240.0] {
            let frames = FADE_TICKS.div_ceil(fade_ticks(1.0 / rate));
            let seconds = frames as f64 / rate;
            assert!(
                (seconds - FADE_SECONDS).abs() <= 1.5 / rate,
                "{rate}: {seconds} s"
            );
        }
        assert_eq!(FADE_TICKS.div_ceil(fade_ticks(1.0)), 4);
        assert_eq!(fade_ticks(0.0), 1);
    }

    /// A volume's nodes reach up a level more than when they were drawn: the
    /// nodes over them join, and once nothing is drawn all of them leave.
    #[test]
    fn a_volume_of_more_levels_takes_its_nodes_along() {
        let mut set = DrawnSet::new(64, 64);
        set.set_volume(0, grid_up_to(1));
        let low = [node(1, 0, 0, 0), node(1, 3, 0, 0)];
        let solid = low.map(|k| (k, Kind::Solid));
        set.update(&solid, &[], &Default::default(), 0, |_| None);
        assert_eq!(set.roots(0).count(), 2);
        set.set_volume(0, grid_up_to(3));
        let roots: Vec<NodeKey> = set.roots(0).map(|id| set.cut[id].key).collect();
        assert_eq!(roots, [node(3, 0, 0, 0)]);
        for key in [node(2, 0, 0, 0), node(2, 1, 0, 0), roots[0]] {
            assert!(set.in_cut(key) && !set.holds(key), "{key:?}");
            assert!(set.find(key.table_key()).is_some(), "{key:?}");
        }
        set.update(&[], &low, &Default::default(), 1, |_| None);
        assert_eq!((set.cut.iter().count(), set.roots(0).count()), (0, 0));
        assert_eq!((set.entries, set.drawn, set.fading), (0, 0, 0));
    }

    /// Every entry's content is the union of what is drawn under it.
    #[test]
    fn ancestors_hold_the_content_of_their_subtrees() {
        let mut next = rng(0x9E37_79B9_7F4A_7C15);
        let mut set = DrawnSet::new(1 << 14, 1 << 14);
        set.set_volume(0, grid_up_to(3));
        let mut last: Vec<(NodeKey, Kind)> = Vec::new();
        let mut slot = 0u32;
        for round in 0..100 {
            let drawn = random_cut(3, &mut next);
            let (added, removed) = diff(&drawn, &last);
            let layers: FxHashMap<NodeKey, (f64, f64)> = drawn
                .iter()
                .map(|d| (d.0, ((next() % 30) as f64, 34.0 + (next() % 30) as f64)))
                .collect();
            // Frames FADE_TICKS apart: no fade under way.
            set.update(
                &added,
                &removed,
                &drawn.iter().map(|d| d.0).collect(),
                round * FADE_TICKS,
                |k| {
                    slot = (slot + 1) % (1 << 14);
                    Some(NodeChunk {
                        slot,
                        z: layers[&k],
                    })
                },
            );
            set.update(
                &[],
                &[],
                &Default::default(),
                (round + 1) * FADE_TICKS,
                |_| None,
            );
            last = drawn.clone();
            // The expected content of every node over the cut, in level-0 cells.
            for (key, e) in set.cut.iter().map(|n| (&n.key, n.entry.unwrap())) {
                let scale = 1 << key.level;
                let mut want: Option<([i32; 3], [i32; 3])> = None;
                for (k, kind) in &drawn {
                    let mut p = *k;
                    while p.level < key.level {
                        p = p.parent();
                    }
                    if p != *key {
                        continue;
                    }
                    let s = 1 << k.level;
                    let z = if *kind == Kind::Mixed {
                        (layers[k].0 as i32, layers[k].1 as i32)
                    } else {
                        (0, 64)
                    };
                    let lo = [k.cx * 64 * s, k.cy * 64 * s, k.cz * 64 * s + z.0 * s];
                    let hi = [
                        k.cx * 64 * s + 64 * s,
                        k.cy * 64 * s + 64 * s,
                        k.cz * 64 * s + z.1 * s,
                    ];
                    want = Some(want.map_or((lo, hi), |(a, b)| {
                        (
                            [0, 1, 2].map(|i| a[i].min(lo[i])),
                            [0, 1, 2].map(|i| b[i].max(hi[i])),
                        )
                    }));
                }
                let (lo, hi) = want.expect("an entry has something drawn under it");
                let origin = [
                    key.cx * 64 * scale,
                    key.cy * 64 * scale,
                    key.cz * 64 * scale,
                ];
                for a in 0..3 {
                    // Rounded out to the node's cells, never inside.
                    assert!(
                        origin[a] + e.content.lo[a] * scale <= lo[a]
                            && origin[a] + e.content.hi[a] * scale >= hi[a],
                        "round {round} {key:?} axis {a}: {:?} vs {lo:?}..{hi:?}",
                        e.content
                    );
                    assert!(
                        lo[a] - (origin[a] + e.content.lo[a] * scale) < scale * 2
                            && origin[a] + e.content.hi[a] * scale - hi[a] < scale * 2,
                        "round {round} {key:?} axis {a}: loose"
                    );
                }
            }
        }
    }

    #[test]
    fn the_table_finds_every_drawn_chunk_after_nodes_come_and_go_and_it_grows() {
        // A small table so probe runs collide and wrap.
        let mut set = DrawnSet::new(4096, 1024);
        set.set_volume(0, grid_up_to(0));
        let mut next = rng(0x2545_F491_4F6C_DD1D);
        let at = |n: i32| node(0, n, n / 3, n % 5);
        let mut last: Vec<(NodeKey, Kind)> = Vec::new();
        for round in 0..200 {
            let drawn: Vec<(NodeKey, Kind)> = (0..300)
                .filter(|_| next().is_multiple_of(2))
                .map(|n| (at(n), Kind::Mixed))
                .collect();
            let changed: FxHashSet<NodeKey> = drawn
                .iter()
                .filter(|_| next().is_multiple_of(7))
                .map(|d| d.0)
                .collect();
            let (added, removed) = diff(&drawn, &last);
            // Halfway, the slots and the table grow (entries placed again).
            if round == 100 {
                assert!(set.grow(8192, 4096));
                assert!(!set.grow(8192, 2048));
            }
            set.update(&added, &removed, &changed, round, |k| {
                Some(NodeChunk {
                    slot: k.cx as u32,
                    z: (0.0, 64.0),
                })
            });
            last = drawn.clone();
            set.take_changes();
            assert_eq!(set.list.len(), drawn.len(), "round {round}");
            for (k, _) in &drawn {
                assert_eq!(
                    set.find(k.table_key()).map(|v| (v[0], v[1])),
                    Some((k.cx, 1)),
                    "round {round}"
                );
            }
            for n in 0..300 {
                if !drawn.iter().any(|d| d.0 == at(n)) {
                    assert_eq!(set.find(at(n).table_key()), None);
                }
            }
        }
    }

    /// Every entry of `set` is where a lookup of the GPU finds it.
    fn assert_found(set: &DrawnSet) {
        let mut entries = 0;
        for (at, pair) in set.table.chunks_exact(2).enumerate() {
            if pair[0] == EMPTY {
                continue;
            }
            entries += 1;
            let home = key_hash(pair[0]) & set.mask;
            let from_home = (at as u32).wrapping_sub(home) & set.mask;
            assert!(from_home < PROBES, "{:?} is {from_home} away", pair[0]);
            assert!(from_home < set.longest);
            let between = (0..from_home).map(|n| (home + n) & set.mask);
            for i in between {
                assert_ne!(set.table[2 * i as usize], EMPTY, "a hole before {at}");
            }
        }
        assert_eq!(entries, set.entries);
    }

    #[test]
    fn entries_that_share_a_place_are_still_within_the_gpus_reach() {
        // Far from half full, but all of one place: the table grows until
        // the lookup's reach holds them.
        let mut set = DrawnSet::new(64, 4096);
        set.set_volume(0, grid_up_to(0));
        let crowded: Vec<(NodeKey, Kind)> = (0..)
            .map(|n| node(0, n % 4096, n / 4096, 0))
            .filter(|k| key_hash(k.table_key()) & 4095 == 77)
            .take(PROBES as usize + 40)
            .map(|k| (k, Kind::Solid))
            .collect();
        set.update(&crowded, &[], &Default::default(), 1, |_| None);
        assert!(set.table.len() / 2 > 4096);
        assert!(set.take_table_rebuilt());
        assert_found(&set);
        // Some go: what is left closes up behind them.
        let gone: Vec<NodeKey> = crowded.iter().step_by(3).map(|k| k.0).collect();
        set.update(&[], &gone, &Default::default(), 10_000, |_| None);
        assert_found(&set);
    }

    #[test]
    fn a_table_as_full_as_it_gets_is_within_the_gpus_reach() {
        // Three levels of wide ground, as a view's cut is.
        let mut set = DrawnSet::new(64, 1 << 10);
        set.set_volume(0, grid_up_to(3));
        for level in 0..3 {
            let ground: Vec<(NodeKey, Kind)> = (0..150 * 150)
                .map(|n| {
                    (
                        node(level, 300 * level as i32 + n % 150, n / 150, 0),
                        Kind::Solid,
                    )
                })
                .collect();
            set.update(&ground, &[], &Default::default(), 1, |_| None);
            assert_found(&set);
        }
        assert!(set.entries > 60_000 && set.longest > 8, "{}", set.longest);
    }

    #[test]
    fn table_grows_independently_when_uniform_nodes_pass_half_load() {
        let mut set = DrawnSet::new(64, 64);
        set.set_volume(0, grid_up_to(6));
        let drawn: Vec<(NodeKey, Kind)> =
            (0..40).map(|n| (node(0, n, 0, 0), Kind::Solid)).collect();
        set.update(&drawn, &[], &Default::default(), 1, |_| None);
        assert!(set.take_table_rebuilt());
        assert!(!set.needs_table_growth());
        for (k, _) in &drawn {
            assert_eq!(set.find(k.table_key()).map(|v| v[1]), Some(1));
        }
    }

    /// What a large switch of levels costs: 2048 footprints refined at once,
    /// on a wide plane. A report.
    #[test]
    #[ignore = "a measurement to read, not a check"]
    fn switch_cost() {
        let grid = Grid::plane(crate::grid::Shape::Plane, 6553.6, 0.1).unwrap();
        let face = grid.faces()[0];
        let key = |level: u32, cx: i32, cy: i32| NodeKey {
            volume: 0,
            face,
            level,
            cx,
            cy,
            cz: 0,
        };
        let coarse: Vec<NodeKey> = (0..160 * 160)
            .map(|n| key(1, 200 + n % 160, 200 + n / 160))
            .collect();
        let mut set = DrawnSet::new(1 << 18, 1 << 19);
        set.set_volume(0, grid);
        let mut slot = 0;
        let mut chunk = |_: NodeKey| {
            slot = (slot + 1) % (1 << 18);
            Some(NodeChunk {
                slot,
                z: (0.0, 9.0),
            })
        };
        let all: Vec<_> = coarse.iter().map(|k| (*k, Kind::Mixed)).collect();
        set.update(&all, &[], &FxHashSet::default(), 0, &mut chunk);
        for (n, some) in coarse.chunks(2048).take(6).enumerate() {
            let fine: Vec<_> = some
                .iter()
                .flat_map(|k| {
                    children(*k)
                        .filter(|(c, _)| *c < 4)
                        .map(|c| (c.1, Kind::Mixed))
                })
                .collect();
            let began = std::time::Instant::now();
            set.update(
                &fine,
                some,
                &FxHashSet::default(),
                1 + n as u64 * 100,
                &mut chunk,
            );
            let switched = began.elapsed();
            eprintln!("SWITCH {} for {}: {switched:.2?}", some.len(), fine.len());
        }
    }
}
