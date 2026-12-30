//! The surface of a query brick as triangles, for what collides with it.
//!
//! A block world's is the faces of its solid cells that touch air, those in
//! one plane merged into rectangles (of half cells where a block has another
//! shape than a cube: [`crate::shape`]); a smooth world's is where its samples'
//! blend is zero, a vertex a cell ([surface nets][nets]). Both are placed by
//! the grid itself, so bricks meet on any face of a planet. Triangles face out
//! of the solid.
//!
//! Every face belongs to one brick: that of its solid cell (blocks) or of the
//! lower sample of the edge it crosses (smooth). A brick is read with the cells
//! around it, so it needs no neighbour's skin. Two faces of a planet may both
//! end on their last samples, so smooth bricks there go one further.
//!
//! [nets]: https://0fps.net/2012/07/12/smooth-voxel-terrain-part-2/

use crate::grid::Grid;
use crate::queries::{BrickKey, QUERY_BRICK};
use crate::shape::BlockShape;
use crate::smooth::{self, Corners};
use glam::{DVec3, IVec3, Vec3};
use rustc_hash::FxHashMap;

/// The cells a skin is made from, on each axis from the brick's first: the
/// brick and those around it, two past its end.
pub(crate) const REACH: std::ops::Range<i32> = -1..QUERY_BRICK + 2;
const SIDE: i32 = REACH.end - REACH.start;

/// Those cells' distances to the surface, positive in the solid. A block
/// world is not asked about the cells that touch the brick at an edge only.
pub(crate) struct Samples {
    distances: Vec<i8>,
    /// Their blocks' shapes, where one is not a cube.
    shapes: Option<Vec<BlockShape>>,
}

impl Samples {
    /// Reads them, `None` where one is not known.
    pub(crate) fn read(
        smooth: bool,
        mut cell: impl FnMut(IVec3) -> Option<(i32, BlockShape)>,
    ) -> Option<Self> {
        const CELLS: usize = (SIDE * SIDE * SIDE) as usize;
        let first = cell(IVec3::ZERO);
        let mut known = first.is_some();
        let mut distances = vec![first.map_or(0, |(distance, _)| distance) as i8; CELLS];
        let mut shapes: Option<Vec<BlockShape>> = None;
        for z in REACH {
            for y in REACH {
                for x in REACH {
                    let outside = [x, y, z]
                        .iter()
                        .filter(|a| !(0..QUERY_BRICK).contains(*a))
                        .count();
                    if !smooth && (outside > 1 || [x, y, z].contains(&(QUERY_BRICK + 1))) {
                        continue;
                    }
                    let at = IVec3::new(x, y, z);
                    let Some((distance, shape)) = cell(at) else {
                        known = false;
                        continue;
                    };
                    distances[Self::index(at)] = distance as i8;
                    if distance > 0 && !shape.is_cube() {
                        shapes.get_or_insert_with(|| vec![BlockShape::CUBE; CELLS])
                            [Self::index(at)] = shape;
                    }
                }
            }
        }
        known.then_some(Self { distances, shapes })
    }

    fn index(at: IVec3) -> usize {
        ((at.z + 1) * SIDE * SIDE + (at.y + 1) * SIDE + at.x + 1) as usize
    }

    fn at(&self, at: IVec3) -> i32 {
        i32::from(self.distances[Self::index(at)])
    }

    fn solid(&self, at: IVec3) -> bool {
        self.at(at) > 0
    }

    /// Whether half cell `at` (from the brick's first) is filled.
    fn filled(&self, at: IVec3) -> bool {
        let cell = at.div_euclid(IVec3::splat(2));
        let half = (at - 2 * cell).to_array().map(|v| v as usize);
        let shapes = self.shapes.as_ref();
        self.solid(cell) && shapes.is_none_or(|shapes| shapes[Self::index(cell)].has(half))
    }

    /// Whether nothing of a surface can be in them.
    fn uniform(&self) -> bool {
        self.shapes.is_none()
            && (self.distances.iter().all(|d| *d > 0) || self.distances.iter().all(|d| *d <= 0))
    }
}

/// Triangles in the volume's own frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    /// What the vertices are relative to: the brick's middle.
    pub origin: DVec3,
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

const AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

/// The quads of a brick, by the grid's indices.
struct Quads<'a> {
    grid: &'a Grid,
    face: u8,
    /// The brick's first cell.
    low: DVec3,
    /// The grid's indices are left-handed here.
    mirrored: bool,
    skin: Skin,
}

impl<'a> Quads<'a> {
    fn new(grid: &'a Grid, key: BrickKey) -> Self {
        let low = IVec3::from_array(key.origin()).as_dvec3();
        let at = |p: DVec3| grid.position(key.face, p.to_array());
        let middle = low + DVec3::splat(f64::from(QUERY_BRICK) * 0.5);
        let origin = at(middle);
        let [a, b, up] = [DVec3::X, DVec3::Y, DVec3::Z].map(|step| at(middle + step) - origin);
        Self {
            grid,
            face: key.face,
            low,
            mirrored: a.cross(b).dot(up) < 0.0,
            skin: Skin {
                origin,
                vertices: Vec::new(),
                triangles: Vec::new(),
            },
        }
    }

    /// The vertex at `at`, in cells from the brick's first.
    fn vertex(&mut self, at: DVec3) -> u32 {
        let place = self.grid.position(self.face, (self.low + at).to_array());
        self.skin
            .vertices
            .push((place - self.skin.origin).as_vec3());
        self.skin.vertices.len() as u32 - 1
    }

    /// Corners in order around the outward axis, or against it (`!out`).
    fn quad(&mut self, [a, b, c, d]: [u32; 4], out: bool) {
        self.skin.triangles.extend(if out != self.mirrored {
            [[a, b, c], [a, c, d]]
        } else {
            [[a, c, b], [a, d, c]]
        });
    }
}

/// The surface of brick `key` with the cells around it, or none in it.
pub(crate) fn skin(grid: &Grid, key: BrickKey, samples: &Samples) -> Option<Skin> {
    if samples.uniform() {
        return None;
    }
    let mut quads = Quads::new(grid, key);
    if grid.is_smooth() {
        // Past a face's last sample the next face's own begin.
        let last = |first: i32| i64::from(first + QUERY_BRICK) == i64::from(grid.cells());
        let [i, j, _] = key.origin();
        let end = IVec3::splat(QUERY_BRICK) + IVec3::new(last(i).into(), last(j).into(), 0);
        net(&mut quads, samples, end);
    } else {
        match samples.shapes {
            Some(_) => faces::<{ 2 * QUERY_BRICK as usize }>(&mut quads, |at| samples.filled(at)),
            None => faces::<{ QUERY_BRICK as usize }>(&mut quads, |at| samples.solid(at)),
        }
    }
    (!quads.skin.triangles.is_empty()).then_some(quads.skin)
}

/// The faces between what is `solid` in the brick and air, a plane at a time,
/// the brick `N` steps across.
fn faces<const N: usize>(quads: &mut Quads, solid: impl Fn(IVec3) -> bool) {
    let step = f64::from(QUERY_BRICK) / N as f64;
    let mut corners = FxHashMap::<IVec3, u32>::default();
    for axis in 0..3 {
        let (n, u, v) = (AXES[axis], AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]);
        for layer in 0..N as i32 {
            for out in [false, true] {
                let beyond = if out { n } else { -n };
                // A bit a cell along u, a row along v.
                let mut open = [0u64; N];
                for (y, row) in open.iter_mut().enumerate() {
                    for x in 0..N as i32 {
                        let cell = n * layer + u * x + v * y as i32;
                        let shows = solid(cell) && !solid(cell + beyond);
                        *row |= u64::from(shows) << x;
                    }
                }
                let plane = n * (layer + i32::from(out));
                for y in 0..N {
                    while open[y] != 0 {
                        // The run of faces from the row's first, and the rows
                        // over it that have them all.
                        let x = open[y].trailing_zeros();
                        let wide = (!(open[y] >> x)).trailing_zeros();
                        let run = ((1u64 << wide) - 1) << x;
                        let mut end = y;
                        while end < N && open[end] & run == run {
                            open[end] &= !run;
                            end += 1;
                        }
                        let (x0, x1) = (x as i32, (x + wide) as i32);
                        let (y0, y1) = (y as i32, end as i32);
                        let around = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| {
                            let at = plane + u * x + v * y;
                            *corners
                                .entry(at)
                                .or_insert_with(|| quads.vertex(at.as_dvec3() * step))
                        });
                        quads.quad(around, out);
                    }
                }
            }
        }
    }
}

/// The surface of smooth samples: across every edge between a solid sample and
/// air, the quad of the vertices of the four cells around it, for edges from
/// samples below `end`.
fn net(quads: &mut Quads, samples: &Samples, end: IVec3) {
    let mut vertices = FxHashMap::<IVec3, u32>::default();
    for axis in 0..3 {
        let (n, u, v) = (AXES[axis], AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]);
        for z in 0..end.z {
            for y in 0..end.y {
                for x in 0..end.x {
                    let low = IVec3::new(x, y, z);
                    let out = samples.solid(low);
                    if out == samples.solid(low + n) {
                        continue;
                    }
                    let around = [low - u - v, low - v, low, low - u].map(|cell| {
                        *vertices.entry(cell).or_insert_with(|| {
                            let corners: Corners = std::array::from_fn(|c| {
                                let c = c as i32;
                                samples.at(cell + IVec3::new(c & 1, c >> 1 & 1, c >> 2))
                            });
                            quads.vertex(cell.as_dvec3() + net_vertex(&corners))
                        })
                    });
                    quads.quad(around, out);
                }
            }
        }
    }
}

/// Where the vertex of a cell of these corners is, in its own [0, 1]
/// coordinates: on its surface, by the middle of where that crosses its edges.
pub(crate) fn net_vertex(corners: &Corners) -> DVec3 {
    let (mut sum, mut count) = (DVec3::ZERO, 0.0);
    for (axis, along) in AXES.iter().enumerate() {
        for low in (0..8usize).filter(|c| c >> axis & 1 == 0) {
            let (a, b) = (f64::from(corners[low]), f64::from(corners[low | 1 << axis]));
            if (a > 0.0) != (b > 0.0) {
                let at = IVec3::new(low as i32 & 1, low as i32 >> 1 & 1, low as i32 >> 2);
                sum += at.as_dvec3() + along.as_dvec3() * (a / (a - b));
                count += 1.0;
            }
        }
    }
    let mut at = sum / count;
    for _ in 0..3 {
        let slope = smooth::gradient(corners, at);
        let steep = slope.length_squared();
        if steep < 1.0 {
            break;
        }
        at = (at - slope * (smooth::blend(corners, at) / steep)).clamp(DVec3::ZERO, DVec3::ONE);
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edits::{Brush, BrushOp, BrushShape};
    use crate::queries::{region, Resident, WorldQueries};
    use crate::shape::BlockShapes;
    use crate::{Matter, Planet, PlanetRecipe, Surface};
    use std::sync::Arc;

    fn recipe(surface: Surface) -> PlanetRecipe {
        PlanetRecipe {
            surface,
            ..PlanetRecipe::default()
        }
    }

    /// Bricks over the ground at `at`, with a hole dug in it, and in the hole
    /// heaps of blocks of other shapes than cubes when `shaped`.
    fn ground(surface: Surface, shaped: bool, at: DVec3) -> (Arc<Planet>, Vec<BrickKey>) {
        let mut planet = Planet::new(recipe(surface)).unwrap();
        let top = planet.surface_point_of(at, 0.0, Matter::Ground);
        planet
            .apply(Brush {
                center: top.to_array(),
                radius: 1.0,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
        if shaped {
            let forms = [
                BlockShape::STAIRS,
                BlockShape::SLAB,
                BlockShape::POST.turned(2),
                BlockShape::STAIRS.turned(1).flipped(),
            ];
            let ids = (100..).zip(forms);
            planet.set_shapes(BlockShapes::new(ids.clone()));
            let (a, b) = planet.grid().up(top).any_orthonormal_pair();
            for (material, _) in ids {
                let side = f64::from(material - 100) - 1.5;
                planet
                    .apply(Brush {
                        center: (top + a * side * 0.5 + b * side * 0.2).to_array(),
                        radius: 0.4,
                        shape: BrushShape::Sphere,
                        op: BrushOp::Add,
                        material,
                        height: 0.0,
                    })
                    .unwrap();
            }
        }
        let keys = region(&planet, top, 5.0).into_iter().collect();
        (Arc::new(planet), keys)
    }

    fn skins(planet: &Arc<Planet>, keys: &[BrickKey]) -> Vec<Skin> {
        let queries = WorldQueries::new(planet.clone(), 4);
        let start = std::time::Instant::now();
        loop {
            let got: Vec<_> = keys.iter().map(|k| queries.skin(*k, Matter::All)).collect();
            if got.iter().all(|s| *s != Resident::Pending) {
                return got
                    .into_iter()
                    .filter_map(|s| s.ready().flatten())
                    .collect();
            }
            assert!(start.elapsed().as_secs() < 60, "bricks never came");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Every meeting of the ray with the triangles: how far, and the
    /// triangle's normal.
    fn meetings(skins: &[Skin], from: DVec3, along: DVec3) -> Vec<(f64, DVec3)> {
        let mut met = Vec::new();
        for skin in skins {
            for triangle in &skin.triangles {
                let [a, b, c] =
                    triangle.map(|v| skin.origin + skin.vertices[v as usize].as_dvec3() - from);
                let n = (b - a).cross(c - a);
                let facing = n.dot(along);
                let t = a.dot(n) / facing;
                let p = along * t;
                let inside = [(a, b), (b, c), (c, a)]
                    .iter()
                    .all(|(a, b)| (*b - *a).cross(p - *a).dot(n) >= 0.0);
                if facing != 0.0 && t > 0.0 && inside {
                    met.push((t, n.normalize()));
                }
            }
        }
        met.sort_by(|a, b| a.0.total_cmp(&b.0));
        met
    }

    /// Rays through the hole and the ground around it meet the triangles
    /// where they meet the world, from outside, on a face and across a cube
    /// edge.
    #[test]
    fn rays_meet_a_skin_where_they_meet_the_world() {
        for (surface, shaped) in [
            (Surface::Blocks, false),
            (Surface::Blocks, true),
            (Surface::Smooth, false),
        ] {
            for at in [DVec3::new(0.2, 1.0, 0.1), DVec3::new(1.0, 1.0, 0.13)] {
                let (planet, keys) = ground(surface, shaped, at.normalize());
                let skins = skins(&planet, &keys);
                assert!(!skins.is_empty());
                let voxel = planet.grid().voxel_size();
                let top = planet.surface_point_of(at.normalize(), 0.0, Matter::Ground);
                let up = planet.grid().up(top);
                let (a, b) = up.any_orthonormal_pair();
                let (mut far, mut missed, mut inward) = (0.0f64, 0, 0);
                let mut cast = 0;
                for n in 0..400i32 {
                    let (x, y) = (f64::from(n % 20) - 9.5, f64::from(n / 20) - 9.5);
                    let aim = top + (a * x + b * y) * (0.13 + 0.001 * x);
                    let from = top + up * 2.0 + a * (0.31 * y) - b * 0.17;
                    let along = (aim - up * 0.5 - from).normalize();
                    let hit = planet.raycast_of(from, along, 5.0, Matter::All);
                    // It starts in the ground beside it.
                    if hit.is_some_and(|hit| hit.distance == 0.0) {
                        continue;
                    }
                    cast += 1;
                    let mut met = meetings(&skins, from, along);
                    met.retain(|(t, _)| *t < 5.0);
                    match (hit, met.first()) {
                        (Some(hit), Some((t, normal))) => {
                            inward += usize::from(normal.dot(along) > 0.0);
                            if surface == Surface::Blocks {
                                far = far.max((hit.distance - t).abs());
                                continue;
                            }
                            // A ray that skims one may miss the other: how far
                            // apart the surfaces are, not the hits.
                            let place = from + along * *t;
                            let solid =
                                |by: f64| planet.solid_point(place + *normal * by, Matter::All);
                            let mut by = 0.0;
                            while solid(by) || !solid(-by) {
                                by += voxel * 0.05;
                            }
                            far = far.max(by);
                        }
                        (None, None) => {}
                        _ => missed += 1,
                    }
                }
                eprintln!("{surface:?} {at}: {far:.4} m apart, {missed} of {cast} missed, {inward} inward");
                assert!(cast > 200);
                assert_eq!((missed, inward), (0, 0), "{surface:?} {at}");
                // A net's triangles cut across the curves of its cells.
                let most = if surface == Surface::Blocks {
                    1e-3
                } else {
                    voxel * 0.5
                };
                assert!(far < most, "{surface:?} {at}: {far}");
            }
        }
    }
}
