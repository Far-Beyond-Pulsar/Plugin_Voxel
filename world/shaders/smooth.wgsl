// Smooth ground (`smooth.rs`): a sample keeps its signed distance to the
// surface in 64ths of its level's cell, solid over 0, never 0; a cell's
// surface is where the trilinear blend of its eight corners is zero. The
// signs are the CPU's exactly, the magnitudes to a unit or two.

const SMOOTH_CELL: i32 = 64;
const SMOOTH_FAR: i32 = 127;
const SMOOTH_SKIN: i32 = 112;
const SMOOTH_EDIT_FAR: i32 = 1023;

// `distance` in whole units under `far`, its sign the given side's
// (`smooth::signed`).
fn smooth_signed(distance: f32, solid: bool, far: i32) -> i32 {
    let q = i32(clamp(floor(distance + 0.5), -f32(far), f32(far)));
    return select(min(q, -1), max(q, 1), solid);
}

// Units of a distance per millimetre of height over ground whose samples
// two level cells (`cell` mm each) apart differ by `d` mm along each axis
// (`smooth::height_scale`).
fn smooth_height_scale(d: vec2<i32>, cell: i32) -> f32 {
    let g = vec2<f32>(d) * (0.5 / f32(cell));
    return f32(SMOOTH_CELL) / (f32(cell) * sqrt(1.0 + dot(g, g)));
}

// The distance of a sample at height `z` over ground at `height` (mm)
// (`smooth::ground`).
fn smooth_ground(height: i32, z: i32, scale: f32) -> i32 {
    let over = height - z;
    return smooth_signed(f32(over) * scale, over > 0, SMOOTH_FAR);
}

// Two distances' intersection with a carved shape of `depth`, positive
// inside it (`smooth::carve`).
fn smooth_carve(distance: i32, depth: f32) -> i32 {
    return min(distance, -smooth_signed(depth, depth > 0.0, SMOOTH_FAR));
}

// A cell's corner distances, `lo` its floor's and `hi` its ceiling's, each
// in the order (x, y) = (0, 0), (1, 0), (0, 1), (1, 1).
struct SmoothCell { lo: vec4<f32>, hi: vec4<f32> }

// The corners' blend at `p`, in the cell's own [0, 1] coordinates
// (`smooth::blend`).
fn smooth_blend(c: SmoothCell, p: vec3<f32>) -> f32 {
    let layer = mix(c.lo, c.hi, p.z);
    let row = mix(layer.xz, layer.yw, p.x);
    return mix(row.x, row.y, p.y);
}

// The blend's gradient at `p`: into the solid (`smooth::gradient`).
fn smooth_gradient(c: SmoothCell, p: vec3<f32>) -> vec3<f32> {
    let layer = mix(c.lo, c.hi, p.z);
    let up = c.hi - c.lo;
    let rise = mix(up.xz, up.yw, p.x);
    return vec3<f32>(
        mix(layer.y - layer.x, layer.w - layer.z, p.y),
        mix(layer.z - layer.x, layer.w - layer.y, p.x),
        mix(rise.x, rise.y, p.y));
}

// Where the segment from `a` to `b` (cell coordinates) first meets the
// solid, as a share of it: 0 where it starts inside, 2 where it does not
// (`smooth::cross`).
fn smooth_cross(c: SmoothCell, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let start = smooth_blend(c, a);
    if start >= 0.0 { return 0.0; }
    // Along the segment the blend is a cubic: through its values at 0, 1/3,
    // 2/3 and 1.
    let along = b - a;
    let p1 = smooth_blend(c, a + along * (1.0 / 3.0));
    let p2 = smooth_blend(c, a + along * (2.0 / 3.0));
    let end = smooth_blend(c, b);
    let c1 = -5.5 * start + 9.0 * p1 - 4.5 * p2 + end;
    let c2 = 9.0 * start - 22.5 * p1 + 18.0 * p2 - 4.5 * end;
    let c3 = -4.5 * start + 13.5 * p1 - 13.5 * p2 + 4.5 * end;
    // It turns at most twice: the first stretch between turns ending in the
    // solid holds the crossing.
    var ends = vec3<f32>(1.0);
    let disc = c2 * c2 - 3.0 * c3 * c1;
    if disc > 0.0 {
        let q = -(c2 + select(-1.0, 1.0, c2 >= 0.0) * sqrt(disc));
        let r = vec2<f32>(q / (3.0 * c3), c1 / q);
        let turns = select(vec2<f32>(1.0), r, r > vec2<f32>(0.0) & r < vec2<f32>(1.0));
        ends = vec3<f32>(min(turns.x, turns.y), max(turns.x, turns.y), 1.0);
    }
    let at_ends = start + ends * (c1 + ends * (c2 + ends * c3));
    var from_s = 0.0;
    var to_s = ends.x;
    var from_f = start;
    var to_f = at_ends.x;
    if to_f < 0.0 {
        from_s = ends.x; from_f = at_ends.x;
        to_s = ends.y; to_f = at_ends.y;
        if to_f < 0.0 {
            from_s = ends.y; from_f = at_ends.y;
            to_s = 1.0; to_f = end;
            if to_f < 0.0 { return 2.0; }
        }
    }
    // The stretch is monotonic: false position, the stale end's value
    // halved (Illinois), closes on the crossing. The estimate is the answer,
    // not an end: one that rounds to the air's side leaves the solid end
    // where it was.
    var s = to_s;
    for (var n = 0; n < 5; n++) {
        s = mix(from_s, to_s, clamp(from_f / (from_f - to_f), 0.0, 1.0));
        let f = start + s * (c1 + s * (c2 + s * c3));
        if f >= 0.0 {
            to_s = s; to_f = f;
            from_f *= 0.5;
        } else {
            from_s = s; from_f = f;
            to_f *= 0.5;
        }
    }
    return s;
}
