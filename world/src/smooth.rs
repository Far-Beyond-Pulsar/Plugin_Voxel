//! Smooth ground: each sample keeps its signed distance to the surface.
//!
//! A smooth world's cells ([`crate::grid::Surface::Smooth`]) are the same
//! cells as a block world's, but a sample sits on its cell's lowest corner,
//! so a cell has eight of them and the surface inside it is where their
//! trilinear blend is zero. A distance is stored in 64ths of its level's
//! cell ([`CELL`]), positive in solid, never 0, and held to [`FAR`]: past two
//! cells from the surface only the sign matters.
//!
//! The sign is decided by the integer tests a block world uses (the height,
//! the cliffs' displacement) or by the shape's own depth (caves, brushes);
//! the magnitude is f32, mirrored in `shaders/smooth.wgsl` to a unit or two.

use crate::grid::Cell;
use glam::DVec3;

/// Units of a level cell.
pub const CELL: i32 = 64;
/// The largest magnitude of a sample's distance (about two cells).
pub const FAR: i32 = 127;
/// How deep a sample under the ground still takes the surface's material:
/// every corner of the cells it crosses lies within.
pub const SKIN: i32 = 112;
/// The largest magnitude of an edit's depth (16 cells): one level coarser it
/// halves, so an edit is exact in the levels it shows in.
pub const EDIT_FAR: i32 = 1023;

/// `distance` in whole units under `far`, its sign the given side's.
#[inline]
pub fn signed(distance: f32, solid: bool, far: i32) -> i32 {
    let far = far as f32;
    let q = (distance + 0.5).floor().clamp(-far, far) as i32;
    if solid {
        q.max(1)
    } else {
        q.min(-1)
    }
}

/// Units of a distance per millimetre of height, over ground of slope
/// `(di, dj)`: the height differences (mm) of the samples two level cells
/// apart on each axis. `cell` is the level cell (mm). The nearest point of
/// sloping ground is nearer than the one straight below.
#[inline]
pub fn height_scale(di: i32, dj: i32, cell: i32) -> f32 {
    let across = 0.5 / cell as f32;
    let (gi, gj) = (di as f32 * across, dj as f32 * across);
    CELL as f32 / (cell as f32 * (1.0 + gi * gi + gj * gj).sqrt())
}

/// The distance of a sample at height `z` over ground at `height` (mm).
#[inline]
pub fn ground(height: i32, z: i32, scale: f32) -> i32 {
    let over = height.wrapping_sub(z);
    signed(over as f32 * scale, over > 0, FAR)
}

/// Two distances' intersection with a carved shape of `depth` (positive
/// inside it).
#[inline]
pub fn carve(distance: i32, depth: f32) -> i32 {
    distance.min(-signed(depth, depth > 0.0, FAR))
}

/// A cell's eight corner distances: bit 0 of the index is `+i`, bit 1 `+j`,
/// bit 2 `+k`.
pub type Corners = [i32; 8];

/// The samples at `cell`'s corners, in [`Corners`]' order.
pub fn corner_cells(cell: Cell) -> [Cell; 8] {
    std::array::from_fn(|c| {
        let (x, y, z) = ((c & 1) as i32, (c >> 1 & 1) as i32, (c >> 2) as i32);
        Cell::new(cell.face, cell.i + x, cell.j + y, cell.k + z)
    })
}

/// The corners' blend at `p`, in the cell's own `[0, 1]` coordinates.
pub fn blend(corners: &Corners, p: DVec3) -> f64 {
    let at = |c: usize| f64::from(corners[c]);
    let across = |c: usize| at(c) + (at(c + 1) - at(c)) * p.x;
    let along = |c: usize| across(c) + (across(c + 2) - across(c)) * p.y;
    along(0) + (along(4) - along(0)) * p.z
}

/// Whether the point at grid coordinates `at` in `cell` is in the solid.
pub fn holds(corners: &Corners, cell: Cell, at: [f64; 3]) -> bool {
    let low = DVec3::new(cell.i.into(), cell.j.into(), cell.k.into());
    blend(
        corners,
        (DVec3::from_array(at) - low).clamp(DVec3::ZERO, DVec3::ONE),
    ) >= 0.0
}

/// The blend's gradient at `p`: into the solid.
pub fn gradient(corners: &Corners, p: DVec3) -> DVec3 {
    let face = |axis: usize, side: usize| {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let at = |a: usize, b: usize| f64::from(corners[side << axis | a << u | b << v]);
        let (pu, pv) = (p[u], p[v]);
        let low = at(0, 0) + (at(1, 0) - at(0, 0)) * pu;
        let high = at(0, 1) + (at(1, 1) - at(0, 1)) * pu;
        low + (high - low) * pv
    };
    DVec3::from_array([0, 1, 2].map(|axis| face(axis, 1) - face(axis, 0)))
}

/// Where the segment from `a` to `b` (cell coordinates) first meets the
/// solid, as a share of it: 0 where it starts inside.
pub fn cross(corners: &Corners, a: DVec3, b: DVec3) -> Option<f64> {
    if corners.iter().all(|&c| c < 0) {
        return None;
    }
    let at = |s: f64| blend(corners, a.lerp(b, s));
    let start = at(0.0);
    if start >= 0.0 {
        return Some(0.0);
    }
    // Along the segment the blend is a cubic: through its values at 0, 1/3,
    // 2/3 and 1.
    let (p1, p2, end) = (at(1.0 / 3.0), at(2.0 / 3.0), at(1.0));
    let c1 = -5.5 * start + 9.0 * p1 - 4.5 * p2 + end;
    let c2 = 9.0 * start - 22.5 * p1 + 18.0 * p2 - 4.5 * end;
    let c3 = -4.5 * start + 13.5 * p1 - 13.5 * p2 + 4.5 * end;
    let cubic = |s: f64| start + s * (c1 + s * (c2 + s * c3));
    // It turns at most twice: the first stretch between turns ending in the
    // solid holds the crossing.
    let (qa, qb, qc) = (3.0 * c3, 2.0 * c2, c1);
    let disc = qb * qb - 4.0 * qa * qc;
    let mut ends = [1.0f64; 3];
    if disc > 0.0 {
        let q = -0.5 * (qb + disc.sqrt().copysign(qb));
        let roots = [q / qa, qc / q].map(|s| if s > 0.0 && s < 1.0 { s } else { 1.0 });
        ends = [roots[0].min(roots[1]), roots[0].max(roots[1]), 1.0];
    }
    let mut from = 0.0;
    for to in ends {
        if cubic(to) >= 0.0 {
            let (mut out, mut inside) = (from, to);
            for _ in 0..40 {
                let mid = 0.5 * (out + inside);
                if cubic(mid) >= 0.0 {
                    inside = mid;
                } else {
                    out = mid;
                }
            }
            return Some(inside);
        }
        from = to;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The crossing is the first point of the segment where the blend
    /// reaches the solid, to the step of a fine march along it.
    #[test]
    fn a_crossing_is_the_first_meeting_with_the_solid() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        const STEPS: u32 = 4096;
        let (mut crossed, mut passed) = (0, 0);
        for _ in 0..4000 {
            let corners: Corners =
                std::array::from_fn(|_| signed((next() * 200.0 - 120.0) as f32, next() < 0.4, FAR));
            let mut point = || DVec3::new(next(), next(), next());
            let (a, b) = (point(), point());
            let at = |s: f64| blend(&corners, a.lerp(b, s));
            let marched = (0..=STEPS)
                .map(|n| f64::from(n) / f64::from(STEPS))
                .find(|&s| at(s) >= 0.0);
            match (cross(&corners, a, b), marched) {
                (Some(s), Some(m)) => {
                    assert!(s <= m + 1e-9 && at(s) > -1e-6, "{corners:?}: {s} for {m}");
                    // Earlier only where the march stepped over a graze.
                    assert!(
                        m - s < 1.5 / f64::from(STEPS) || at(m - 1.0 / f64::from(STEPS)) > -0.2
                    );
                    crossed += 1;
                }
                (None, None) => passed += 1,
                (Some(s), None) => assert!(at(s).abs() < 1e-3, "{corners:?}: only a graze at {s}"),
                (None, Some(m)) => panic!("{corners:?}: missed the solid at {m}"),
            }
        }
        assert!(crossed > 500 && passed > 500, "{crossed} {passed}");
    }

    /// The gradient is the blend's slope along each axis.
    #[test]
    fn the_gradient_is_the_blends_slope() {
        let corners: Corners = [3, -7, 20, 5, -60, 12, 127, -127];
        let p = DVec3::new(0.3, 0.7, 0.45);
        let g = gradient(&corners, p);
        for axis in 0..3 {
            let mut step = DVec3::ZERO;
            step[axis] = 1e-4;
            let slope = (blend(&corners, p + step) - blend(&corners, p - step)) / 2e-4;
            assert!(
                (slope - g[axis]).abs() < 1e-6,
                "axis {axis}: {slope} {}",
                g[axis]
            );
        }
    }

    /// Ground of any slope: the distance is the one to the slope's plane.
    #[test]
    fn a_slope_is_as_far_as_its_plane() {
        let cell = 100;
        for slope in [0.0f32, 0.5, 1.0, 3.0] {
            let di = (slope * 2.0 * cell as f32) as i32;
            let scale = height_scale(di, 0, cell);
            let d = ground(1000, 940, scale) as f32 / CELL as f32;
            let plane = 0.6 / (1.0 + slope * slope).sqrt();
            assert!(
                (d - plane).abs() < 1.0 / CELL as f32,
                "{slope}: {d} {plane}"
            );
        }
        assert_eq!(ground(1000, 1000, height_scale(0, 0, 100)), -1, "0 is air");
        assert_eq!(ground(1_000_000, 0, height_scale(0, 0, 100)), FAR);
    }
}
