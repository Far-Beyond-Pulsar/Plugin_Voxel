//! The tree of the bodies' boxes that rays find them by (`BodyNode` of
//! bodies.wgsl), built each frame on the CPU: four boxes a node, side by side
//! so a ray meets them at once, split where the boxes are least likely to be
//! met for nothing (the surface area heuristic over bins). A ray over a field
//! of 500 rocks reads about ten nodes where a tree of two reads near fifty.

use glam::Vec3;

/// `NONE` of bodies.wgsl: no child.
const NONE: u32 = u32::MAX;
/// A child that is a body, not a node (`BODY_LEAF`).
const LEAF: u32 = 1 << 31;
/// How deep a tree gets: with three children waiting a level, what
/// `BODY_STACK` of bodies.wgsl holds. Balanced, 4^10 bodies.
const DEPTH: u32 = 10;
const BINS: usize = 12;

/// `BodyNode` of bodies.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Node {
    /// Each child's box, an axis at a time.
    pub lo: [[f32; 4]; 3],
    pub hi: [[f32; 4]; 3],
    pub child: [u32; 4],
}

impl Node {
    /// No children: boxes no ray meets.
    const EMPTY: Self = Self {
        lo: [[1e30; 4]; 3],
        hi: [[-1e30; 4]; 3],
        child: [NONE; 4],
    };

    fn set(&mut self, i: usize, [lo, hi]: [Vec3; 2], child: u32) {
        for axis in 0..3 {
            self.lo[axis][i] = lo[axis];
            self.hi[axis][i] = hi[axis];
        }
        self.child[i] = child;
    }
}

type Box3 = [Vec3; 2];

fn union(a: Box3, b: Box3) -> Box3 {
    [a[0].min(b[0]), a[1].max(b[1])]
}

const NOTHING: Box3 = [Vec3::INFINITY, Vec3::NEG_INFINITY];

fn area([lo, hi]: Box3) -> f32 {
    let d = (hi - lo).max(Vec3::ZERO);
    d.x * d.y + d.y * d.z + d.z * d.x
}

/// The tree over `boxes`, its root first (no boxes: no nodes).
pub(super) fn build(boxes: &[Box3]) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(boxes.len() / 2 + 1);
    let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
    if !order.is_empty() {
        add(&mut nodes, boxes, &mut order, DEPTH);
    }
    nodes
}

/// Adds the node over `order` and those under it, at most `depth` deep.
fn add(nodes: &mut Vec<Node>, boxes: &[Box3], order: &mut [u32], depth: u32) -> u32 {
    let all = |order: &[u32]| {
        let boxes = order.iter().map(|i| boxes[*i as usize]);
        boxes.fold(NOTHING, union)
    };
    let at = nodes.len();
    nodes.push(Node::EMPTY);
    // What a level less holds: past it, halves only.
    let fits = 4usize.saturating_pow(depth.saturating_sub(1));
    let balanced = order.len() > fits;
    let whole = all(order);
    let mut groups: Vec<(&mut [u32], Box3)> = vec![(order, whole)];
    while groups.len() < 4 {
        // The group most is met of, or the largest.
        let size = |(group, bounds): &(&mut [u32], Box3)| {
            let n = group.len() as f32;
            if balanced {
                n
            } else {
                n * area(*bounds)
            }
        };
        let most = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.0.len() > 1)
            .max_by(|a, b| size(a.1).total_cmp(&size(b.1)))
            .map(|(i, _)| i);
        let Some(i) = most else {
            break;
        };
        let (group, _) = groups.swap_remove(i);
        let half = split(boxes, group, balanced);
        let (left, right) = group.split_at_mut(half);
        let [a, b] = [all(left), all(right)];
        groups.extend([(left, a), (right, b)]);
    }
    for (i, (group, bounds)) in groups.into_iter().enumerate() {
        let child = match *group {
            [body] => body | LEAF,
            _ => add(nodes, boxes, group, depth - 1),
        };
        nodes[at].set(i, bounds, child);
    }
    at as u32
}

/// Orders `order` (two or more) into two parts; where the second starts.
fn split(boxes: &[Box3], order: &mut [u32], balanced: bool) -> usize {
    let centre = |i: &u32| {
        let [lo, hi] = boxes[*i as usize];
        lo + hi
    };
    let [lo, hi] = order.iter().fold(NOTHING, |b, i| union(b, [centre(i); 2]));
    let spread = hi - lo;
    if !balanced {
        let scale = Vec3::splat(BINS as f32) / spread.max(Vec3::splat(1e-6));
        let bin = |i: &u32| {
            let at = ((centre(i) - lo) * scale).as_uvec3();
            at.min(glam::UVec3::splat(BINS as u32 - 1))
        };
        let mut bins = [[(0usize, NOTHING); BINS]; 3];
        for i in &*order {
            let at = bin(i);
            for axis in 0..3 {
                let held = &mut bins[axis][at[axis] as usize];
                *held = (held.0 + 1, union(held.1, boxes[*i as usize]));
            }
        }
        // The cut whose sides are met the least, by how many they hold.
        let mut best = (f32::INFINITY, 0, 0);
        for (axis, bins) in bins.iter().enumerate() {
            let join = |a: (usize, Box3), b: &(usize, Box3)| (a.0 + b.0, union(a.1, b.1));
            for cut in 1..BINS {
                let [a, b] =
                    [&bins[..cut], &bins[cut..]].map(|side| side.iter().fold((0, NOTHING), join));
                let cost = a.0 as f32 * area(a.1) + b.0 as f32 * area(b.1);
                if a.0 > 0 && b.0 > 0 && cost < best.0 {
                    best = (cost, axis, cut);
                }
            }
        }
        if best.2 > 0 {
            let (_, axis, cut) = best;
            let mut half = 0;
            for i in 0..order.len() {
                if (bin(&order[i])[axis] as usize) < cut {
                    order.swap(i, half);
                    half += 1;
                }
            }
            return half;
        }
    }
    // Halves across the axis the centres are spread most along.
    let axis = spread.max_position();
    let half = order.len() / 2;
    order.select_nth_unstable_by(half, |a, b| centre(a)[axis].total_cmp(&centre(b)[axis]));
    half
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bodies whose boxes hold `p`, by a walk as bodies.wgsl's, the nodes
    /// it read and the most it had waiting.
    fn walk(nodes: &[Node], p: Vec3) -> (Vec<u32>, usize, usize) {
        let (mut found, mut visited, mut deepest) = (vec![], 0, 0);
        let mut stack: Vec<u32> = if nodes.is_empty() { vec![] } else { vec![0] };
        while let Some(at) = stack.pop() {
            let node = &nodes[at as usize];
            visited += 1;
            for i in 0..4 {
                let inside = (0..3).all(|k| (node.lo[k][i]..=node.hi[k][i]).contains(&p[k]));
                match node.child[i] {
                    _ if !inside => {}
                    body if body & LEAF != 0 => found.push(body & !LEAF),
                    child => stack.push(child),
                }
            }
            deepest = deepest.max(stack.len());
        }
        found.sort_unstable();
        (found, visited, deepest)
    }

    #[test]
    fn a_walk_finds_what_a_search_of_every_box_does() {
        let at = |i: u32, k: u32| (i.wrapping_mul(2654435761).rotate_left(k * 9) % 1000) as f32;
        for count in [1, 2, 4, 5, 300] {
            let boxes: Vec<Box3> = (0..count)
                .map(|i| {
                    let lo = Vec3::new(at(i, 0), at(i, 1), at(i, 2));
                    [lo, lo + 10.0 + at(i, 3) * 0.2]
                })
                .collect();
            let nodes = build(&boxes);
            let mut read = 0;
            for q in 1000..1200 {
                let p = Vec3::new(at(q, 0), at(q, 1), at(q, 2));
                let (found, visited, _) = walk(&nodes, p);
                read += visited;
                let holds = |[lo, hi]: Box3| p.cmpge(lo).all() && p.cmple(hi).all();
                let all: Vec<u32> = (0..count).filter(|&b| holds(boxes[b as usize])).collect();
                assert_eq!(found, all, "of {count}");
            }
            // Far fewer nodes than boxes a point.
            assert!(read / 200 < 25, "of {count}: {}", read / 200);
        }
        assert!(build(&[]).is_empty());
    }

    /// Whatever the boxes, a walk that meets them all never has more waiting
    /// than `BODY_STACK` holds: boxes all in one place, and each a hundredth
    /// further than the last (which the heuristic would take off one by one).
    #[test]
    fn no_tree_is_deeper_than_the_walks_stack() {
        let same = vec![[Vec3::ZERO, Vec3::ONE]; 5000];
        let far = |i: i32| Vec3::splat(1.01f32.powi(i.min(5000)));
        let line: Vec<Box3> = (0..5000).map(|i| [Vec3::ZERO, far(i)]).collect();
        for boxes in [same, line] {
            let (found, _, deepest) = walk(&build(&boxes), Vec3::splat(0.5));
            assert_eq!(found.len(), boxes.len());
            assert!(deepest <= 3 * DEPTH as usize + 1, "{deepest}");
        }
    }
}
