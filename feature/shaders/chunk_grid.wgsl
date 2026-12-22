// The grid as a ray meets it, from the eye: one description of where every
// cell of every level is (`docs/chunk-octree.md`, "One coordinate frame").
// Composed after `chunk_draw.wgsl`'s parameters.
//
// On a face, cells of constant i or j lie between planes through the
// planet's centre (equal angles), and layers between spheres about it, so a
// ray meets their sides exactly: the root of a linear function of t (a
// plane) or of a quadratic (a sphere). Everything is measured from the eye,
// whose place in the grid the CPU gives from f64 (`FaceEye`: its cell, a
// whole number, and where in it): a side n cells from the eye's is at the
// angle n - frac cells from it, so its distance errs by a few parts in 10^7
// of itself on a planet of any size, and two boxes that share a side
// compute one number for it, bit for bit. No chunk has a frame of its own:
// there is nothing to agree about between neighbours, levels or faces.
//
// Cells here are base cells (level 0) of a face; `cell_size` is a level's.

const HALF_PI: f32 = 1.5707964;
const QUARTER_PI: f32 = 0.78539816;
// Past any distance a ray travels.
const NEVER: f32 = 1e30;
// The one face of a plane world (`grid::PLANE_FACE`).
const PLANE_FACE: i32 = 2;

// The eye on one face's grid (`FaceEye` of chunks/mod.rs). For each index,
// in the plane of its axis and the face's normal: the cosine and the sine of
// the eye's angle from the normal, its distance from the centre line, and
// where in its cell it is (cells, [0, 1)); a plane's: only the last.
struct FaceEye {
    i: vec4<f32>,
    j: vec4<f32>,
    // The eye's cell; w: where in its layer (f32 bits; past [0, 1) for an
    // eye too high for its layer's number).
    cell: vec4<i32>,
}

// A ray on a face's grid. In each index' plane: its origin and direction
// across the eye's direction (toward growing indices) and along it (the
// origin's from the centre line: `py`); a plane's across alone.
struct GridRay {
    cell: vec3<i32>,
    frac: vec3<f32>,
    px: vec2<f32>,
    py: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    // Half the growth of its squared distance from the centre along it, and
    // that distance squared at its origin less the eye's; a plane's: its
    // climb, and its origin's height over the eye.
    b: f32,
    c: f32,
}

// The ray org + t dir (eye-relative, the volume's frame) on `face`.
fn grid_ray(face: i32, org: vec3<f32>, dir: vec3<f32>) -> GridRay {
    let eye = params.faces[face];
    let n = vec3<f32>(face_n(face));
    let a = vec3<f32>(face_a(face));
    let b = vec3<f32>(face_b(face));
    let o = vec2<f32>(dot(a, org), dot(b, org));
    let d = vec2<f32>(dot(a, dir), dot(b, dir));
    let on = dot(n, org);
    let dn = dot(n, dir);
    let frac = vec3<f32>(eye.i.w, eye.j.w, bitcast<f32>(eye.cell.w));
    if PLANE_WORLD { return GridRay(eye.cell.xyz, frac, o, vec2<f32>(0.0), d, vec2<f32>(0.0), dn, on); }
    let c = vec2<f32>(eye.i.x, eye.j.x);
    let s = vec2<f32>(eye.i.y, eye.j.y);
    let radius = params.up.w;
    return GridRay(eye.cell.xyz, frac, o * c - on * s, vec2<f32>(eye.i.z, eye.j.z) + o * s + on * c, d * c - dn * s, d * s + dn * c,
        radius * dot(params.up.xyz, dir) + dot(org, dir), 2.0 * radius * dot(params.up.xyz, org) + dot(org, org));
}

// atan2(x, y) for x across and y along, precise to an ulp or two of the
// angle however small (the language's own promises 4096).
fn grid_angle(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let ax = abs(x);
    let ay = abs(y);
    let low = min(ax, ay);
    let high = max(ax, ay);
    // Past an eighth turn's half: from an eighth turn on.
    let past = low > 0.41421356 * high;
    let r = select(low, low - high, past) / max(select(high, low + high, past), vec2<f32>(1e-30));
    let z = r * r;
    var a = (((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z - 3.33329491539e-1) * z * r + r;
    a = select(a, a + QUARTER_PI, past);
    a = select(a, HALF_PI - a, ax > ay);
    a = select(a, 2.0 * HALF_PI - a, y < vec2<f32>(0.0));
    return select(a, -a, x < vec2<f32>(0.0));
}

struct SinCos {
    s: vec2<f32>,
    c: vec2<f32>,
}

// The sines and cosines of angles within half a turn, as precise (the
// language's own promises 2^-11).
fn grid_sincos(a: vec2<f32>) -> SinCos {
    let q = round(a * 0.63661977);
    // A quarter turn in two parts.
    let x = (a - q * HALF_PI) + q * 4.3711388e-8;
    let z = x * x;
    let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * x + x;
    let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z - 0.5 * z + 1.0;
    let turn = vec2<i32>(q) & vec2<i32>(3);
    let odd = (turn & vec2<i32>(1)) == vec2<i32>(1);
    let sine = select(s, c, odd);
    let cosine = select(c, s, odd);
    return SinCos(select(sine, -sine, turn >= vec2<i32>(2)), select(cosine, -cosine, (turn == vec2<i32>(1)) | (turn == vec2<i32>(2))));
}

// A level's cell (m).
fn cell_size(level: i32) -> f32 {
    return params.planet.y * f32(1u << u32(level));
}

// Where the ray is at time t: cells from the eye's cell.
fn grid_at(ray: GridRay, t: f32) -> vec3<f32> {
    let x = ray.px + t * ray.dx;
    if PLANE_WORLD { return ray.frac + vec3<f32>(x, ray.c + t * ray.b) / params.planet.y; }
    let radius = params.up.w;
    let over = ray.c + t * (2.0 * ray.b + t);
    let height = over / (sqrt(max(radius * radius + over, 0.0)) + radius);
    return ray.frac + vec3<f32>(grid_angle(x, ray.py + t * ray.dy) / params.planet.w, height / params.planet.y);
}

// When a ray in a box leaves it, by which axis, and on its high side.
struct GridExit {
    t: f32,
    axis: u32,
    up: bool,
}

// Where the ray, in cells [lo, hi) of its face at time t, leaves them. Only
// the sides ahead of it count: along a ray a face's index moves one way (its
// planes hold the centre line, which the ray passes once), its height falls
// until its closest approach to the centre and then rises. A ray rounded a
// hair out of the box so leaves it all the same, at t at the earliest: it is
// in one box or the next at every t, never between two.
fn grid_exit(ray: GridRay, lo: vec3<i32>, hi: vec3<i32>, t: f32) -> GridExit {
    var far: vec3<f32>;
    var up: vec3<bool>;
    if PLANE_WORLD {
        let o = vec3<f32>(ray.px, ray.c);
        let d = vec3<f32>(ray.dx, ray.b);
        up = d > vec3<f32>(0.0);
        let side = (vec3<f32>(select(lo, hi, up) - ray.cell) - ray.frac) * params.planet.y;
        far = select((side - o) / d, vec3<f32>(NEVER), d == vec3<f32>(0.0));
    } else {
        let on = ray.dx * ray.py - ray.px * ray.dy > vec2<f32>(0.0);
        let side = grid_sincos((vec2<f32>(select(lo.xy, hi.xy, on) - ray.cell.xy) - ray.frac.xy) * params.planet.w);
        // Its distance past the side's plane, at its origin and by t.
        let f0 = ray.px * side.c - ray.py * side.s;
        let f1 = ray.dx * side.c - ray.dy * side.s;
        let ahead = select((f1 < vec2<f32>(0.0)), (f1 > vec2<f32>(0.0)), on);
        let across = select(vec2<f32>(NEVER), -f0 / f1, ahead);
        // The layers' spheres, by the eye's height over each.
        let radius = params.up.w;
        let y = (vec2<f32>(vec2<i32>(ray.cell.z) - vec2<i32>(lo.z, hi.z)) + ray.frac.z) * params.planet.y;
        let c = ray.c + y * (2.0 * radius - y);
        let disc = ray.b * ray.b - c;
        let root = sqrt(max(disc, vec2<f32>(0.0)));
        let falls = ray.b + t < 0.0 && disc.x >= 0.0 && y.x < radius;
        // The low sphere's nearer root; the high one's farther.
        let down = c.x / (root.x - ray.b);
        let above = select(-c.y / max(ray.b + root.y, 1e-30), root.y - ray.b, ray.b < 0.0);
        far = vec3<f32>(across, select(above, down, falls));
        up = vec3<bool>(on, !falls);
    }
    let axis = select(select(2u, 1u, far.y <= far.z), 0u, far.x <= far.y && far.x <= far.z);
    return GridExit(max(far[axis], t), axis, up[axis]);
}

// When the ray enters cells [lo, hi) of its face grown by `grow` cells on
// every side (early where it cannot be told: a box it enters from under).
fn grid_enter(ray: GridRay, lo: vec3<i32>, hi: vec3<i32>, grow: f32) -> f32 {
    if PLANE_WORLD {
        let o = vec3<f32>(ray.px, ray.c);
        let d = vec3<f32>(ray.dx, ray.b);
        let up = d > vec3<f32>(0.0);
        let side = (vec3<f32>(select(hi, lo, up) - ray.cell) - ray.frac + select(vec3<f32>(grow), vec3<f32>(-grow), up)) * params.planet.y;
        let near = select((side - o) / d, vec3<f32>(-NEVER), d == vec3<f32>(0.0));
        return max(near.x, max(near.y, near.z));
    }
    let on = ray.dx * ray.py - ray.px * ray.dy > vec2<f32>(0.0);
    let side = grid_sincos((vec2<f32>(select(hi.xy, lo.xy, on) - ray.cell.xy) - ray.frac.xy + select(vec2<f32>(grow), vec2<f32>(-grow), on)) * params.planet.w);
    let f0 = ray.px * side.c - ray.py * side.s;
    let f1 = ray.dx * side.c - ray.dy * side.s;
    let ahead = select((f1 < vec2<f32>(0.0)), (f1 > vec2<f32>(0.0)), on);
    let near = select(vec2<f32>(-NEVER), -f0 / f1, ahead);
    let y = (f32(ray.cell.z - hi.z) + ray.frac.z - grow) * params.planet.y;
    let c = ray.c + y * (2.0 * params.up.w - y);
    let disc = ray.b * ray.b - c;
    let outer = select(-NEVER, c / max(sqrt(max(disc, 0.0)) - ray.b, 1e-30), c > 0.0 && ray.b < 0.0);
    return max(outer, max(near.x, near.y));
}

// Where a ray beside a plane at time t comes in over its edge (t itself when
// it is only rounded out of it), or NEVER.
fn plane_enter(ray: GridRay, t: f32) -> GridExit {
    let up = ray.dx > vec2<f32>(0.0);
    let n = vec2<i32>(i32(params.table.y));
    let still = ray.dx == vec2<f32>(0.0);
    let first = -vec2<f32>(ray.cell.xy) - ray.frac.xy;
    let beside = still & ((ray.px < first * params.planet.y) | (ray.px >= (first + vec2<f32>(n)) * params.planet.y));
    let near = select(((first + vec2<f32>(select(n, vec2<i32>(0), up))) * params.planet.y - ray.px) / ray.dx, vec2<f32>(-NEVER), still);
    let far = select(((first + vec2<f32>(select(vec2<i32>(0), n, up))) * params.planet.y - ray.px) / ray.dx, vec2<f32>(NEVER), still);
    let axis = select(1u, 0u, near.x >= near.y);
    let enter = max(near[axis], t);
    return GridExit(select(enter, NEVER, any(beside) || enter >= min(far.x, far.y)), axis, up[axis]);
}

// A place on the grid: a face, the base cell there and the point itself
// (cells from the eye's cell). Not `ok`: off a plane's edge.
struct Spot {
    face: i32,
    cell: vec3<i32>,
    at: vec3<f32>,
    ok: bool,
}

// Where the ray org + t dir is at time t.
fn grid_spot(org: vec3<f32>, dir: vec3<f32>, t: f32) -> Spot {
    var face = PLANE_FACE;
    if !PLANE_WORLD {
        // The face it is over: the largest of its planet-centred coordinates.
        let c = params.up.xyz * params.up.w + org + dir * t;
        let a = abs(c);
        if a.x >= a.y && a.x >= a.z {
            face = select(1, 0, c.x > 0.0);
        } else if a.y >= a.z {
            face = select(3, 2, c.y > 0.0);
        } else {
            face = select(5, 4, c.z > 0.0);
        }
    }
    let ray = grid_ray(face, org, dir);
    let at = grid_at(ray, t);
    return on_face(Spot(face, ray.cell + vec3<i32>(floor(at)), at, true), org, dir, t);
}

// `spot` of ray org + t dir at t, on the face across the edge its cell is
// past, if it is.
fn on_face(spot: Spot, org: vec3<f32>, dir: vec3<f32>, t: f32) -> Spot {
    let n = i32(params.table.y);
    if all(spot.cell.xy >= vec2<i32>(0)) && all(spot.cell.xy < vec2<i32>(n)) { return spot; }
    if PLANE_WORLD { return Spot(spot.face, spot.cell, spot.at, false); }
    let across = across_edge(spot.face, spot.cell, n);
    return Spot(across.w, across.xyz, grid_at(grid_ray(across.w, org, dir), t), true);
}

// A cell past an edge of `face` (n cells to an edge) as a cell of the face
// across it (w). The faces are equal-angle: across the edge an index runs on
// mirrored, and along it cells meet exactly on the edge. Past a corner
// (rounding there), across the edge it is farther past.
fn across_edge(face: i32, cell: vec3<i32>, n: i32) -> vec4<i32> {
    let past = max(-cell.xy, cell.xy - (n - 1));
    let by_a = past.x >= past.y;
    // The index across the edge and the one along it.
    let x = select(cell.y, cell.x, by_a);
    let y = clamp(select(cell.x, cell.y, by_a), 0, n - 1);
    let high = x >= n;
    let normal = face_n(face);
    let along = select(face_a(face), face_b(face), by_a);
    let toward = select(face_b(face), face_a(face), by_a);
    let next = face_with_normal(select(-toward, toward, high));
    var out = vec2<i32>(0);
    for (var k = 0u; k < 2u; k++) {
        let axis = select(face_b(next), face_a(next), k == 0u);
        if all(axis == along) {
            out[k] = y;
        } else if all(axis == -along) {
            out[k] = n - 1 - y;
        } else if all(axis == normal) {
            out[k] = select(n + x, 2 * n - 1 - x, high);
        } else {
            out[k] = select(-1 - x, x - n, high);
        }
    }
    return vec4<i32>(out, cell.z, next);
}

// Cube faces' bases: normal, a, b (`grid::FACE_BASIS`). Computed, not
// looked up: naga copies a constant array indexed by a variable into a
// local one at every lookup (the trace's 576 bytes of local memory and a
// tenth of its instructions).
fn face_n(face: i32) -> vec3<i32> {
    let s = 1 - 2 * (face & 1);
    return vec3<i32>(select(0, s, face < 2), select(0, s, (face >> 1u) == 1), select(0, s, face >= 4));
}
fn face_a(face: i32) -> vec3<i32> {
    return vec3<i32>(select(select(1, -1, face == 5), 0, face < 2), 0, select(0, 2 * face - 1, face < 2));
}
fn face_b(face: i32) -> vec3<i32> {
    let side = (face >> 1u) == 1;
    return vec3<i32>(0, select(1, 0, side), select(0, 2 * face - 5, side));
}

fn face_with_normal(n: vec3<i32>) -> i32 {
    if n.x != 0 { return select(1, 0, n.x > 0); }
    if n.y != 0 { return select(3, 2, n.y > 0); }
    return select(5, 4, n.z > 0);
}

// Eye-relative point `p` in the cells of chunk `key`, continuous.
fn cell_point(key: vec4<i32>, p: vec3<f32>) -> vec3<f32> {
    let level = key_level(key.x);
    let ray = grid_ray(key.x & 7, p, vec3<f32>(0.0));
    return (vec3<f32>(ray.cell - (key.yzw << vec3<u32>(u32(level + 6)))) + grid_at(ray, 0.0)) / f32(1u << u32(level));
}

// Where a ray from eye-relative `org` along `dir` leaves cell `c` of chunk
// `key` (`c` may lie past its sides), a hundredth of a cell past its face.
fn cell_exit(key: vec4<i32>, c: vec3<i32>, org: vec3<f32>, dir: vec3<f32>) -> f32 {
    let level = u32(key_level(key.x));
    let lo = (key.yzw * 64 + c) << vec3<u32>(level);
    return grid_exit(grid_ray(key.x & 7, org, dir), lo, lo + vec3<i32>(1 << level), 0.0).t + 0.01 * cell_size(i32(level));
}

// A cell's axes: the grid's derivatives at its centre (m0..m2: metres of
// the volume's frame a cell along each index) and their inverse's rows
// (i0..i2: cells a metre), which take cell-space normals out.
struct CellAxes {
    m0: vec3<f32>,
    m1: vec3<f32>,
    m2: vec3<f32>,
    i0: vec3<f32>,
    i1: vec3<f32>,
    i2: vec3<f32>,
}

// The axes of cell `cell` of chunk `slot`.
fn cell_axes(slot: u32, cell: vec3<i32>) -> CellAxes {
    let key = chunk_keys[slot];
    let level = key_level(key.x);
    let size = cell_size(level);
    let face = key.x & 7;
    let n = vec3<f32>(face_n(face));
    let a = vec3<f32>(face_a(face));
    let b = vec3<f32>(face_b(face));
    if PLANE_WORLD { return CellAxes(a * size, b * size, n * size, a / size, b / size, n / size); }
    let span = f32(1u << u32(level));
    let centre = (vec3<f32>(key.yzw * 64 + cell) + 0.5) * span;
    let angle = grid_sincos(centre.xy * params.planet.w - QUARTER_PI);
    let u = angle.s / angle.c;
    let w = n + a * u.x + b * u.y;
    let len = length(w);
    let up = w / len;
    let radius = params.planet.x + centre.z * params.planet.y;
    let step = (1.0 + u * u) * (radius * params.planet.w * span / len);
    let mx = (a - up * dot(up, a)) * step.x;
    let my = (b - up * dot(up, b)) * step.y;
    let mz = up * size;
    let det = dot(mx, cross(my, mz));
    return CellAxes(mx, my, mz, cross(my, mz) / det, cross(mz, mx) / det, cross(mx, my) / det);
}

// The centre of the cell `cell` that point `o` (its chunk's cells),
// eye-relative at `position`, is in, by the cell's axes.
fn cell_centre(axes: CellAxes, cell: vec3<i32>, o: vec3<f32>, position: vec3<f32>) -> vec3<f32> {
    let d = vec3<f32>(cell) + 0.5 - o;
    return position + axes.m0 * d.x + axes.m1 * d.y + axes.m2 * d.z;
}

// The unit direction index `axis` grows in at eye-relative `p`.
fn grid_axis(p: vec3<f32>, axis: u32) -> vec3<f32> {
    let spot = grid_spot(p, vec3<f32>(0.0), 0.0);
    let n = vec3<f32>(face_n(spot.face));
    let along = select(vec3<f32>(face_b(spot.face)), vec3<f32>(face_a(spot.face)), axis == 0u);
    if PLANE_WORLD { return select(along, n, axis == 2u); }
    let up = normalize(params.up.xyz * params.up.w + p);
    if axis == 2u { return up; }
    return normalize(along - up * dot(up, along));
}
