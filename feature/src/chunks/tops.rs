//! How high the drawn cut stands about an eye, ring by ring: where a rising
//! ray meets nothing more (`clear_from` of `chunk_draw.wgsl`). Most rays
//! toward the sun, and up, so end within a few chunks of the ground instead
//! of climbing the air above it to the volume's ceiling, which a mountain or
//! a crater's rim elsewhere on the planet sets.
//!
//! The rings are about the eye's vertical, each twice as wide as the one
//! inside it, the last without an end. A ring's top is the height along the
//! vertical no drawn cell within its radius of that vertical stands higher
//! than. On a sphere that is at most a cell's radial height, and less the
//! farther away it is: the ground falls away, down to the far side of the
//! planet, which is about the same vertical and a diameter below.
//!
//! Finding the tops walks the octree's content boxes (`drawn::Content`) from
//! the coarsest nodes to such as are small beside their ring. That is some
//! hundred nodes, so what was found is kept: for eyes within its `slack`, and
//! raised by the nodes drawn since. Nodes that left only leave it higher than
//! it need be, until it is found again.

use super::classify::{Kind, NodeKey};
use super::cut::Entry;
use super::drawn::{Content, DrawnSet};
use super::CHUNK;
use crate::grid::Grid;
use glam::DVec3;
use std::collections::BinaryHeap;

/// The rings.
pub const TOPS: usize = 12;
/// The first ring's radius in base cells.
pub const FIRST_TOP: f64 = 64.0;
/// How far an eye moves (base cells) before the tops about it are found
/// again, at the least; an eighth of its height over the ground when higher.
const SLACK: f64 = 16.0;
/// Questions tops are kept for once nodes left the cut.
const KEPT: u32 = 64;
/// Eyes whose tops are kept of a volume (a world's views).
const EYES: usize = 4;

/// The ring holding what is `away` from the eye's vertical, the first's
/// radius `first`.
fn ring(away: f64, first: f64) -> usize {
    let n = (away / first).log2().ceil().max(0.0);
    (n as usize).min(TOPS - 1)
}

/// The tops found about one eye.
#[derive(Clone, Copy, Debug)]
struct Found {
    volume: u16,
    eye: DVec3,
    up: DVec3,
    /// How far (m) an eye may be from `eye` and they still hold.
    slack: f64,
    /// Heights (m) along the vertical, as radial ones; below everything
    /// where nothing stands.
    tops: [f64; TOPS],
    /// Nodes left the cut since, and the questions answered.
    lowered: bool,
    asked: u32,
}

/// A node to look at.
struct Open {
    id: u32,
    /// No higher than this it stands.
    top: f64,
    /// No nearer than this ring.
    ring: usize,
    /// How it stands, once it is the highest left.
    standing: Option<Standing>,
}

impl PartialEq for Open {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}

impl Eq for Open {}

impl PartialOrd for Open {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Open {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.top.total_cmp(&o.top)
    }
}

/// A node's content as the rings see it.
#[derive(Clone, Copy)]
struct Standing {
    /// Its top's height (m) along the eye's vertical, as a radial height.
    top: f64,
    /// Its ring.
    ring: usize,
    /// Its top may be its whole ring's: it is no wider than that is, or than
    /// the eye may move.
    small: bool,
}

/// The radial height (m) of the top of what `key` holds: a cell over it, for
/// the walks' rounding.
fn top_of(grid: &Grid, key: NodeKey, content: Content) -> f64 {
    let cells = f64::from(key.cz) * f64::from(CHUNK) + f64::from(content.hi[2]);
    (cells * f64::from(1u32 << key.level) + 1.0) * grid.voxel_size()
}

impl Found {
    fn about(volume: u16, eye: DVec3, grid: &Grid, slack: f64) -> Self {
        Self {
            volume,
            eye,
            up: grid.up(eye),
            slack,
            tops: [f64::NEG_INFINITY; TOPS],
            lowered: false,
            asked: 0,
        }
    }

    fn standing(&self, grid: &Grid, key: NodeKey, content: Content) -> Standing {
        let cell = f64::from(1u32 << key.level);
        let place = |n: i32, c: i32| (f64::from(n) * f64::from(CHUNK) + f64::from(c)) * cell;
        let at = |c: [i32; 3]| {
            [
                place(key.cx, c[0]),
                place(key.cy, c[1]),
                place(key.cz, c[2]),
            ]
        };
        let (lo, hi) = (at(content.lo), at(content.hi));
        // A ball about its content: from the middle along the grid's axes,
        // whose cells are nowhere wider than at a face's middle.
        let middle = grid.position(key.face, [0, 1, 2].map(|a| (lo[a] + hi[a]) / 2.0));
        let wide = if grid.is_plane() {
            grid.voxel_size()
        } else {
            grid.delta() * grid.layer_radius(hi[2]).max(0.0)
        };
        let half =
            0.5 * ((hi[0] - lo[0] + hi[1] - lo[1]) * wide + (hi[2] - lo[2]) * grid.voxel_size());
        // The ball's top along the vertical, for an eye whose vertical leans
        // by what it moved.
        let mut top = top_of(grid, key, content);
        if !grid.is_plane() {
            let lean = 2.0 * self.slack * (middle.length() + half) / self.eye.length().max(1.0);
            top = top.min(middle.dot(self.up) + half + lean - grid.radius());
        }
        let to = middle - self.eye;
        // An eye beside this one is over ground beside this one's by as much,
        // and its vertical leans by what it moved on the sphere: across the
        // whole of it, by twice that.
        let away = (to - self.up * to.dot(self.up)).length() - half - 3.0 * self.slack;
        let first = FIRST_TOP * grid.voxel_size();
        let ring = ring(away.max(0.0), first);
        Standing {
            top,
            ring,
            small: ring == TOPS - 1 || half <= (first * f64::from(1u32 << ring)).max(self.slack),
        }
    }

    fn raise(&mut self, s: &Standing) {
        for top in &mut self.tops[s.ring..] {
            *top = top.max(s.top);
        }
    }
}

/// The tops kept, of the eyes that asked last.
#[derive(Debug, Default)]
pub(super) struct Tops {
    found: Vec<Found>,
}

impl Tops {
    /// Whether any are kept (else nothing need be told of changed nodes).
    pub fn any(&self) -> bool {
        !self.found.is_empty()
    }

    /// Node `key` is drawn with `content`.
    pub fn raise(&mut self, grid: &Grid, key: NodeKey, content: Content) {
        if content.is_empty() {
            return;
        }
        // No ring is lower than the first: most nodes about it stand under it.
        let top = top_of(grid, key, content);
        let under = |f: &Found| f.volume == key.volume && f.tops[0] < top;
        for f in self.found.iter_mut().filter(|f| under(f)) {
            let s = f.standing(grid, key, content);
            f.raise(&s);
        }
    }

    /// Nodes left the cut, or hold less.
    pub fn lower(&mut self) {
        for f in &mut self.found {
            f.lowered = true;
        }
    }
}

impl DrawnSet {
    /// How high volume `volume`'s drawn cells stand about `eye` (its frame):
    /// ring by ring, metres over the eye.
    pub fn tops(&self, volume: u16, eye: DVec3) -> [f32; TOPS] {
        let Some(grid) = self.grid(volume) else {
            return [f32::MAX; TOPS];
        };
        let mut kept = self
            .tops
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let holds = |f: &Found| f.volume == volume && f.eye.distance(eye) <= f.slack;
        kept.found
            .retain(|f| !(holds(f) && f.lowered && f.asked >= KEPT));
        if !kept.found.iter().any(holds) {
            let high = kept
                .found
                .iter()
                .rev()
                .find(|f| f.volume == volume)
                .map_or(0.0, |f| grid.height(eye) - f.tops[0]);
            let least = SLACK * grid.voxel_size();
            // A ring nothing stands in says nothing of the height.
            let slack = if high.is_finite() { high / 8.0 } else { 0.0 };
            let (found, _) = self.find_tops(volume, &grid, eye, slack.max(least));
            let mut of_volume = (0..kept.found.len()).filter(|&n| kept.found[n].volume == volume);
            if let (Some(oldest), Some(_)) = (of_volume.next(), of_volume.nth(EYES - 2)) {
                kept.found.remove(oldest);
            }
            kept.found.push(found);
        }
        let height = grid.height(eye);
        let f = kept
            .found
            .iter_mut()
            .find(|f| holds(f))
            .expect("found above");
        f.asked += 1;
        f.tops.map(|top| (top - height).max(-1e30) as f32)
    }

    /// The tops about `eye` from the whole cut, and the nodes looked at.
    fn find_tops(&self, volume: u16, grid: &Grid, eye: DVec3, slack: f64) -> (Found, usize) {
        let mut found = Found::about(volume, eye, grid, slack);
        let mut looked = 0;
        let mut open = BinaryHeap::new();
        // A node's content is its parent's too: no higher and no nearer.
        let put = |open: &mut BinaryHeap<Open>, id: u32, over: f64, under: f64, ring: usize| {
            let node = &self.cut[id];
            if let Some(Entry { content, .. }) = node.entry.filter(|e| !e.content.is_empty()) {
                let top = top_of(grid, node.key, content).min(under);
                if top > over {
                    open.push(Open {
                        id,
                        top,
                        ring,
                        standing: None,
                    });
                }
            }
        };
        // Most of a planet's coarsest nodes are its core's rock, under all of
        // the ground about the eye: once that is found, they are not looked at.
        let is_rock = |id: &u32| self.cut[*id].drawn.is_some_and(|d| d.kind == Kind::Solid);
        let (rock, ground): (Vec<u32>, Vec<u32>) = self.roots(volume).partition(is_rock);
        for roots in [ground, rock] {
            let lowest = found.tops[0];
            for id in roots {
                put(&mut open, id, lowest, f64::INFINITY, 0);
            }
            // The highest first: the first node that stands for a ring is its top,
            // and that of every ring past it until one farther in was higher.
            while let Some(mut o) = open.pop() {
                let node = &self.cut[o.id];
                let Some(s) = o.standing else {
                    looked += 1;
                    let content = node.entry.expect("put for its content").content;
                    let mut s = found.standing(grid, node.key, content);
                    (s.top, s.ring) = (s.top.min(o.top), s.ring.max(o.ring));
                    if s.top > found.tops[s.ring] {
                        (o.top, o.ring, o.standing) = (s.top, s.ring, Some(s));
                        open.push(o);
                    }
                    continue;
                };
                if s.top <= found.tops[s.ring] {
                    continue;
                }
                if s.small || node.drawn.is_some() {
                    found.raise(&s);
                    if s.ring == 0 {
                        break;
                    }
                }
                if !s.small {
                    for child in self.cut.under(o.id) {
                        put(&mut open, child, found.tops[0], s.top, s.ring);
                    }
                }
            }
            open.clear();
        }
        (found, looked)
    }
}

#[cfg(test)]
mod tests {
    use super::super::drawn::tests::{random_cut, rng};
    use super::super::drawn::NodeChunk;
    use super::*;
    use rustc_hash::{FxHashMap, FxHashSet};

    /// Every drawn cell's height over the eye against its ring's top, and the
    /// highest of them.
    fn check(
        grid: &Grid,
        cut: &[(NodeKey, Kind)],
        layers: &FxHashMap<NodeKey, f64>,
        eye: DVec3,
        tops: [f32; TOPS],
    ) -> f64 {
        assert!(tops.windows(2).all(|w| w[0] <= w[1]), "{tops:?}");
        let up = grid.up(eye);
        let mut highest = f64::MIN;
        for &(key, kind) in cut {
            let hi = if kind == Kind::Solid {
                64.0
            } else {
                layers[&key]
            };
            let s = f64::from(1u32 << key.level);
            for corner in 0..4 {
                let index = [
                    f64::from(key.cx * 64 + 64 * (corner & 1)) * s,
                    f64::from(key.cy * 64 + 64 * (corner >> 1)) * s,
                    (f64::from(key.cz * 64) + hi) * s,
                ];
                let p = grid.position(key.face, index) - eye;
                let height = p.dot(up);
                let away = (p - up * height).length();
                highest = highest.max(height);
                let n = ring(away, FIRST_TOP * grid.voxel_size());
                assert!(
                    height <= f64::from(tops[n]),
                    "{key:?} stands {height} m over the eye, {away} m off: {tops:?}"
                );
            }
        }
        highest
    }

    /// The far side of a planet is about the eye's vertical too, a diameter
    /// below: it stands for no ring but by that.
    #[test]
    fn the_far_side_of_a_planet_stands_under_every_ring() {
        let grid = Grid::new(6_371_000.0, 0.1).unwrap();
        let level = grid.levels() - 3;
        let near = NodeKey {
            volume: 0,
            face: 0,
            level: 0,
            cx: (grid.cells() / 128) as i32,
            cy: (grid.cells() / 128) as i32,
            cz: 0,
        };
        let far = NodeKey {
            face: 1,
            level,
            cx: 2,
            cy: 2,
            ..near
        };
        let up = |face| grid.up(grid.position(face, [f64::from(grid.cells()) / 2.0; 3]));
        assert!(up(0).dot(up(1)) < -0.9, "the faces are no opposite ones");
        let mut set = DrawnSet::new(1 << 10, 1 << 11);
        set.set_volume(0, grid);
        let mut slot = 0;
        set.update(
            &[(near, Kind::Mixed), (far, Kind::Mixed)],
            &[],
            &FxHashSet::default(),
            0,
            |_| {
                slot += 1;
                let z = (0.0, 40.0);
                Some(NodeChunk { slot, z })
            },
        );
        let middle = f64::from(grid.cells()) / 2.0;
        let eye = grid.position(0, [middle + 32.0, middle + 32.0, 60.0]);
        let tops = set.tops(0, eye);
        // Forty cells of ground, the eye at sixty.
        assert!((-2.1..-1.5).contains(&tops[0]), "{tops:?}");
        assert!(tops[TOPS - 1] < 0.0, "{tops:?}");
    }

    /// No drawn cell stands over the top of its ring, seen from eyes low,
    /// high and beside the cut's middle, nor from eyes moved a little since,
    /// nor once the cut changed. The last ring's top is what stands there,
    /// and a part of the nodes is looked at.
    #[test]
    fn no_drawn_cell_stands_over_its_ring_s_top() {
        let mut next = rng(0x9e37_79b9);
        for grid in [
            Grid::new(1040.0, 0.1).unwrap(),
            Grid::plane(crate::grid::Shape::Plane, 1638.4, 0.1).unwrap(),
        ] {
            // Four levels of nodes of a whole face.
            let (top, finest) = (grid.levels() - 1, grid.levels() - 4);
            let face = grid.faces()[0];
            let mut cuts = 0;
            while cuts < 6 {
                let mut cut = || -> Vec<(NodeKey, Kind)> {
                    random_cut(top - finest, &mut next)
                        .into_iter()
                        .map(|(k, kind)| {
                            let level = k.level + finest;
                            (NodeKey { face, level, ..k }, kind)
                        })
                        .collect()
                };
                let (cut, then) = (cut(), cut());
                if cut.is_empty() || then.is_empty() {
                    continue;
                }
                cuts += 1;
                let layers: FxHashMap<NodeKey, f64> = cut
                    .iter()
                    .chain(&then)
                    .map(|(k, _)| (*k, (1 + next() % 64) as f64))
                    .collect();
                let mut slot = 0;
                let mut chunk = |k: NodeKey| {
                    slot += 1;
                    Some(NodeChunk {
                        slot,
                        z: (0.0, layers[&k]),
                    })
                };
                let cells = f64::from(64u32 << top);
                let at =
                    |i: f64, j: f64, k: f64| grid.position(face, [i * cells, j * cells, k * cells]);
                for (i, j, k) in [(0.5, 0.5, 0.1), (0.2, 0.7, 2.0), (0.9, 0.1, 0.5)] {
                    let eye = at(i, j, k);
                    let mut set = DrawnSet::new(1 << 16, 1 << 17);
                    set.set_volume(0, grid);
                    set.update(&cut, &[], &FxHashSet::default(), 0, &mut chunk);
                    let (found, looked) = set.find_tops(0, &grid, eye, 1.6);
                    assert!(looked < 2 * cut.len() + 64, "{looked} of {}", cut.len());
                    let tops = set.tops(0, eye);
                    let highest = check(&grid, &cut, &layers, eye, tops);
                    // The coarsest cells' rounding, and the ground's fall.
                    let off = f64::from(tops[TOPS - 1]) - highest;
                    assert!(off < 400.0, "{off} m over the highest cell");
                    let moved = eye + grid.up(eye).any_orthonormal_vector() * 1.5;
                    check(&grid, &cut, &layers, moved, set.tops(0, moved));
                    assert_eq!(
                        set.tops.lock().unwrap().found.len(),
                        1,
                        "kept for {found:?}"
                    );
                    // Other nodes instead: raised at once.
                    let gone: Vec<NodeKey> = cut
                        .iter()
                        .map(|c| c.0)
                        .filter(|k| !then.iter().any(|t| t.0 == *k))
                        .collect();
                    set.update(&then, &gone, &FxHashSet::default(), 1, &mut chunk);
                    check(&grid, &then, &layers, moved, set.tops(0, moved));
                }
            }
        }
    }
}
