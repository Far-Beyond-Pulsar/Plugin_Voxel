//! What of the world a view, or a rect of its texels, can show.

use glam::{Mat4, Vec3};

/// `view_proj` of a view `size` texels a side narrowed to its texels from
/// `x0`, `y0` to `x1`, `y1` (y down).
pub(super) fn narrowed(view_proj: Mat4, [x0, y0, x1, y1]: [u32; 4], size: u32) -> Mat4 {
    let size = size as f32;
    let scale = [x1 - x0, y1 - y0].map(|d| size / d as f32);
    let centre = [x0 + x1, y0 + y1].map(|c| c as f32 / size - 1.0);
    Mat4::from_scale(Vec3::new(scale[0], scale[1], 1.0))
        * Mat4::from_translation(Vec3::new(-centre[0], centre[1], 0.0))
        * view_proj
}

/// Whether a ball may show in a view of `planes`
/// (`helio_core::depth::frustum_planes`): not wholly out of one of them.
pub(super) fn sees_ball(planes: &[[f32; 4]; 6], centre: Vec3, radius: f32) -> bool {
    planes
        .iter()
        .all(|p| Vec3::from_slice(p).dot(centre) + p[3] >= -radius * 1.01)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u32 = 1024;
    const PAGE: u32 = 128;
    /// Half the view's side (m).
    const HALF: f32 = 4000.0;

    /// A view straight along its rays, as the sun's pages are traced.
    fn sun_view() -> Mat4 {
        let look = glam::camera::rh::view::look_to_mat4(
            Vec3::new(300.0, 5000.0, -200.0),
            Vec3::NEG_Y,
            Vec3::Z,
        );
        helio_core::depth::orthographic(-HALF, HALF, -HALF, HALF, 0.0, 9000.0) * look
    }

    /// A view narrowed to a page sees every ball a ray of the page hits, and
    /// not one well beside it.
    #[test]
    fn a_narrowed_view_sees_the_balls_over_its_texels() {
        let view = sun_view();
        let back = view.inverse();
        let texel = 2.0 * HALF / SIZE as f32;
        let (mut hit, mut culled) = (0, 0);
        for page in 0..64 {
            let [x, y] = [page % 8 * PAGE, page / 8 * PAGE];
            let rect = [x, y, x + PAGE, y + PAGE];
            let planes =
                helio_core::depth::frustum_planes(narrowed(view, rect, SIZE).to_cols_array());
            // Balls all over the view, of 20 to 900 m.
            for n in 0..256 {
                let c = [n % 16, n / 16].map(|k| (k as f32 + 0.5) * 64.0);
                let radius = 20.0 + 880.0 * (n * 37 % 256) as f32 / 255.0;
                let ndc = Vec3::new(
                    c[0] / 512.0 - 1.0,
                    1.0 - c[1] / 512.0,
                    0.2 + 0.6 * (n * 11 % 256) as f32 / 255.0,
                );
                let seen = sees_ball(&planes, back.project_point3(ndc), radius);
                let off = [0, 1].map(|a| c[a] - c[a].clamp(rect[a] as f32, rect[a + 2] as f32));
                let gap = off[0].hypot(off[1]) * texel;
                if gap < radius {
                    assert!(seen, "{rect:?} misses the ball at {c:?}, {radius} m");
                    hit += 1;
                } else if gap > radius * 1.5 {
                    assert!(!seen, "{rect:?} sees the ball at {c:?}, {radius} m");
                    culled += 1;
                }
            }
        }
        assert!(hit > 500 && culled > 10_000, "{hit} {culled}");
    }
}
