//! The drawn cut's nodes, linked: every drawn node and every ancestor of
//! one, each with its parent and children at hand. A switch of levels asks of
//! thousands of nodes what is drawn, fading or changed over and under them;
//! along the links each answer is a step, where a map from keys costs a
//! lookup for every node on the way.

use super::classify::{Kind, NodeKey};
use super::drawn::{Content, NodeChunk};
use rustc_hash::FxHashMap;

/// No node.
pub(super) const NONE: u32 = u32::MAX;

/// A node of the cut, drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Drawn {
    pub kind: Kind,
    pub chunk: Option<NodeChunk>,
    /// A Solid node's material.
    pub rock: u8,
}

/// A node fading in or out from tick `start`, on the coarse side of its
/// switch or the fine side.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fade {
    pub start: u64,
    pub incoming: bool,
    pub coarse: bool,
}

/// What the table holds of a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Entry {
    pub content: Content,
    pub value: [i32; 4],
}

/// `Node::marks`: what an update found of a node.
pub(super) const CAME: u8 = 1;
pub(super) const GONE: u8 = 2;
/// One that came, or went, is strictly under it.
pub(super) const CAME_UNDER: u8 = 4;
pub(super) const GONE_UNDER: u8 = 8;
/// Its own fade and those over it are ended.
pub(super) const SNAPPED: u8 = 16;

#[derive(Debug)]
pub(super) struct Node {
    pub key: NodeKey,
    /// Its parent (`NONE`: it is one of the coarsest).
    pub over: u32,
    pub under: [u32; 8],
    pub drawn: Option<Drawn>,
    pub fade: Option<Fade>,
    /// Nodes fading strictly under it.
    pub fades_under: u32,
    /// Its entry in the table, once settled.
    pub entry: Option<Entry>,
    /// Whether a strict ancestor is drawn.
    pub under_drawn: bool,
    /// To be settled.
    pub touched: bool,
    pub marks: u8,
}

/// Which of its parent's children a node is: bit 0 x, 1 y, 2 z.
pub(super) fn child_number(key: NodeKey) -> usize {
    ((key.cx & 1) | (key.cy & 1) << 1 | (key.cz & 1) << 2) as usize
}

#[derive(Debug, Default)]
pub(super) struct Cut {
    nodes: Vec<Node>,
    free: Vec<u32>,
    index: FxHashMap<NodeKey, u32>,
}

impl std::ops::Index<u32> for Cut {
    type Output = Node;
    fn index(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }
}

impl std::ops::IndexMut<u32> for Cut {
    fn index_mut(&mut self, id: u32) -> &mut Node {
        &mut self.nodes[id as usize]
    }
}

impl Cut {
    pub fn find(&self, key: NodeKey) -> Option<u32> {
        self.index.get(&key).copied()
    }

    /// Node `key`, or the nearest over it, no coarser than level `top`.
    pub fn find_at_or_over(&self, mut key: NodeKey, top: u32) -> Option<u32> {
        loop {
            if let Some(id) = self.find(key) {
                return Some(id);
            }
            if key.level >= top {
                return None;
            }
            key = key.parent();
        }
    }

    /// Node `key`, made with every node over it up to level `top` if it is
    /// not there.
    pub fn make(&mut self, key: NodeKey, top: u32) -> u32 {
        if let Some(id) = self.find(key) {
            return id;
        }
        let over = if key.level < top {
            self.make(key.parent(), top)
        } else {
            NONE
        };
        let node = Node {
            key,
            over: NONE,
            under: [NONE; 8],
            drawn: None,
            fade: None,
            fades_under: 0,
            entry: None,
            under_drawn: false,
            touched: false,
            marks: 0,
        };
        let id = match self.free.pop() {
            Some(id) => {
                self[id] = node;
                id
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() as u32 - 1
            }
        };
        self.index.insert(key, id);
        if over != NONE {
            self.link(id, over);
        }
        id
    }

    /// Puts `id`, one of the coarsest until now, under `over`.
    fn link(&mut self, id: u32, over: u32) {
        let n = child_number(self[id].key);
        self[over].under[n] = id;
        self[id].over = over;
        self[id].under_drawn = self[over].drawn.is_some() || self[over].under_drawn;
    }

    /// Volume `volume`'s nodes reach up to level `top` now: its coarsest
    /// below that get the nodes over them. Their new parents.
    pub fn raise(&mut self, volume: u16, top: u32) -> Vec<u32> {
        #[expect(
            clippy::needless_collect,
            reason = "the loop adds nodes to the index being read"
        )]
        let low: Vec<u32> = self
            .index
            .values()
            .copied()
            .filter(|&id| {
                let node = &self[id];
                node.key.volume == volume && node.over == NONE && node.key.level < top
            })
            .collect();
        low.into_iter()
            .map(|id| {
                let over = self.make(self[id].key.parent(), top);
                self.link(id, over);
                over
            })
            .collect()
    }

    /// Node `id`, with nothing under it, leaves.
    pub fn leave(&mut self, id: u32) {
        let (key, over) = (self[id].key, self[id].over);
        debug_assert!(self[id].under == [NONE; 8] && self[id].drawn.is_none());
        if over != NONE {
            self[over].under[child_number(key)] = NONE;
        }
        self[id].fade = None;
        self.index.remove(&key);
        self.free.push(id);
    }

    /// The strict ancestors of `id`, the nearest first.
    pub fn over(&self, id: u32) -> impl Iterator<Item = u32> + '_ {
        let some = |id: u32| (id != NONE).then_some(id);
        std::iter::successors(some(self[id].over), move |&at| some(self[at].over))
    }

    /// The children of `id` that are there.
    pub fn under(&self, id: u32) -> impl Iterator<Item = u32> {
        self[id].under.into_iter().filter(|&c| c != NONE)
    }

    /// Every node.
    pub fn iter(&self) -> impl Iterator<Item = &Node> {
        self.index.values().map(|&id| &self[id])
    }
}
