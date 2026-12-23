//! The tree of the bodies' boxes that rays find them by (`BodyNode` of
//! bodies.wgsl): built each frame on the CPU, walked without a stack.

use glam::Vec3;

/// `BodyNode` of bodies.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Node {
    pub lo: [f32; 3],
    /// The node after everything under this one.
    pub skip: u32,
    pub hi: [f32; 3],
    /// The box a leaf holds (`u32::MAX`: a node over others).
    pub body: u32,
}

/// The tree over `boxes`, in depth-first order.
pub(super) fn build(boxes: &[[Vec3; 2]]) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(boxes.len() * 2);
    let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
    if !order.is_empty() {
        add(&mut nodes, boxes, &mut order);
    }
    nodes
}

fn add(nodes: &mut Vec<Node>, boxes: &[[Vec3; 2]], order: &mut [u32]) {
    let of = |i: &u32| boxes[*i as usize];
    let union = |a: [Vec3; 2], b: [Vec3; 2]| [a[0].min(b[0]), a[1].max(b[1])];
    let all = order.iter().map(of).reduce(union).unwrap_or_default();
    let at = nodes.len();
    nodes.push(Node {
        lo: all[0].to_array(),
        skip: 0,
        hi: all[1].to_array(),
        body: if order.len() == 1 { order[0] } else { u32::MAX },
    });
    if order.len() > 1 {
        // Halves across the axis the centres are spread most along.
        let centre = |i: &u32| {
            let [lo, hi] = of(i);
            lo + hi
        };
        let spread = order
            .iter()
            .map(|i| [centre(i); 2])
            .reduce(union)
            .map_or(Vec3::ZERO, |[lo, hi]| hi - lo);
        let axis = spread.max_position();
        let half = order.len() / 2;
        order.select_nth_unstable_by(half, |a, b| centre(a)[axis].total_cmp(&centre(b)[axis]));
        let (left, right) = order.split_at_mut(half);
        add(nodes, boxes, left);
        add(nodes, boxes, right);
    }
    nodes[at].skip = nodes.len() as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A walk as bodies.wgsl's (a box met: the next node, else the one it
    /// skips to) finds exactly the boxes a point is in.
    #[test]
    fn a_walk_finds_what_a_search_of_every_box_does() {
        let at = |i: u32, k: u32| (i.wrapping_mul(2654435761).rotate_left(k * 9) % 1000) as f32;
        let boxes: Vec<[Vec3; 2]> = (0..300)
            .map(|i| {
                let lo = Vec3::new(at(i, 0), at(i, 1), at(i, 2));
                [lo, lo + 10.0 + at(i, 3) * 0.2]
            })
            .collect();
        let nodes = build(&boxes);
        assert_eq!(nodes.len(), 2 * boxes.len() - 1);
        let inside = |lo: Vec3, hi: Vec3, p: Vec3| p.cmpge(lo).all() && p.cmple(hi).all();
        let mut visited = 0;
        for q in 1000..1200 {
            let p = Vec3::new(at(q, 0), at(q, 1), at(q, 2));
            let mut found = vec![];
            let mut i = 0;
            while i < nodes.len() {
                let n = &nodes[i];
                visited += 1;
                if !inside(n.lo.into(), n.hi.into(), p) {
                    i = n.skip as usize;
                    continue;
                }
                if n.body != u32::MAX {
                    found.push(n.body);
                }
                i += 1;
            }
            found.sort_unstable();
            let all: Vec<u32> = (0..300)
                .filter(|&b| inside(boxes[b as usize][0], boxes[b as usize][1], p))
                .collect();
            assert_eq!(found, all);
        }
        // Far fewer nodes than boxes a point.
        assert!(visited / 200 < 100, "{}", visited / 200);
        assert!(build(&[]).is_empty());
    }
}
