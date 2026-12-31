
// Ground stamps over the program's ground (`ground_stamps.rs`, bit for bit).
// The index is at the end of `terrain_tables`: the last vec4 is the footer
// (start, magic, lists' start, primitives' start).

const STAMP_CELLS: array<u32, 8> = array<u32, 8>(10u, 12u, 14u, 16u, 18u, 20u, 24u, 30u);
const STAMP_KEEPS_OFF: u32 = 1u;
const STAMP_RECTANGLE: u32 = 2u;
const STAMP_FLAT: u32 = 4u;

struct StampCursor { at: array<u32, 8>, end: array<u32, 8> }

fn stamp_footer() -> vec4<u32> {
    return terrain_tables[arrayLength(&terrain_tables) - 1u];
}

// The lists of the cells around `p`.
fn stamp_around(p: vec3<i32>) -> StampCursor {
    var cursor: StampCursor;
    let base = stamp_footer().x;
    let head = terrain_tables[base];
    for (var g = 0u; g < 8u; g++) {
        if (head.y & (1u << g)) == 0u { continue; }
        let cell = p >> vec3<u32>(STAMP_CELLS[g]);
        var slot = hash3(cell.x, cell.y, cell.z, g * 0x9e3779b9u) & head.x;
        loop {
            let key = terrain_tables[base + 1u + slot * 2u];
            if key.w == 0u { break; }
            if key.w == g + 1u && all(bitcast<vec3<i32>>(key.xyz) == cell) {
                let list = terrain_tables[base + 2u + slot * 2u];
                cursor.at[g] = list.x;
                cursor.end[g] = list.x + list.y;
                break;
            }
            slot = (slot + 1u) & head.x;
        }
    }
    return cursor;
}

// The next primitive in laying order (its first vec4's index), 0 when done.
fn stamp_next(cursor: ptr<function, StampCursor>) -> u32 {
    let footer = stamp_footer();
    var best = 0xffffffffu;
    var source = 0u;
    for (var g = 0u; g < 8u; g++) {
        let at = (*cursor).at[g];
        if at >= (*cursor).end[g] { continue; }
        let prim = terrain_tables[footer.x + footer.z + (at >> 2u)][at & 3u];
        if prim < best { best = prim; source = g; }
    }
    if best == 0xffffffffu { return 0u; }
    (*cursor).at[source] += 1u;
    return footer.x + footer.w + best * 7u;
}

fn stamp_isqrt(value: u32) -> u32 {
    var x = value;
    var root = 0u;
    var bit = 1u << 30u;
    while bit != 0u {
        if x >= root + bit {
            x -= root + bit;
            root = (root >> 1u) + bit;
        } else {
            root >>= 1u;
        }
        bit >>= 2u;
    }
    return root;
}

fn stamp_length(x: i32, y: i32) -> i32 {
    return i32(stamp_isqrt(u32(x * x) + u32(y * y)));
}

fn stamp_dot(a: vec3<i32>, b: vec3<i32>) -> i32 {
    return mul_shr_signed(a.x, b.x, 30u) + mul_shr_signed(a.y, b.y, 30u) + mul_shr_signed(a.z, b.z, 30u);
}

// How far outside the primitive at `at` the point `p` is, in its local units;
// 0x7fffffff far from it.
fn stamp_distance(at: u32, p: vec3<i32>) -> i32 {
    let centre = terrain_tables[at];
    let axis_u = terrain_tables[at + 1u];
    let axis_v = terrain_tables[at + 2u];
    let ends = bitcast<vec4<i32>>(terrain_tables[at + 3u]);
    let shift = axis_u.w & 0xffu;
    let shape = terrain_tables[at + 4u];
    let reach = terrain_tables[at + 6u].x;
    let d = p - bitcast<vec3<i32>>(centre.xyz);
    if any(vec3<u32>(abs(d)) > vec3<u32>(reach)) { return 0x7fffffff; }
    let a = stamp_dot(d, bitcast<vec3<i32>>(axis_u.xyz)) >> shift;
    let b = stamp_dot(d, bitcast<vec3<i32>>(axis_v.xyz)) >> shift;
    if (centre.w & STAMP_RECTANGLE) != 0u {
        let x = abs(a) - ends.x;
        let y = abs(b) - ends.y;
        if x <= 0 && y <= 0 { return max(x, y); }
        return stamp_length(max(x, 0), max(y, 0));
    }
    let e = ends.zw - ends.xy;
    let q = vec2<i32>(a, b) - ends.xy;
    let long = e.x * e.x + e.y * e.y;
    var t = 0;
    if long != 0 {
        let dot_ = clamp(q.x * e.x + q.y * e.y, 0, long);
        if long < 32768 { t = dot_ * 32768 / long; } else { t = min(dot_ / (long >> 15u), 32768); }
    }
    let off = q - ((e * t) >> vec2<u32>(15u));
    return stamp_length(off.x, off.y) - i32(shape.x);
}

// The share of a primitive a point `d` outside it takes, Q15.
fn stamp_weight(border: i32, d: i32) -> i32 {
    if d <= 0 { return 32768; }
    if d >= border { return 0; }
    let t = (u32(d) * 32768u) / u32(border);
    let t2 = (t * t) >> 15u;
    return 32768 - i32((t2 * (3u * 32768u - 2u * t)) >> 15u);
}

fn stamp_target(at: u32, p: vec3<i32>) -> i32 {
    let target_ = bitcast<i32>(terrain_tables[at + 4u].z);
    if (terrain_tables[at].w & STAMP_FLAT) == 0u { return target_; }
    let middle = terrain_tables[at + 5u];
    let s = terrain_tables[at + 1u].w >> 8u;
    let d = p - bitcast<vec3<i32>>(middle.xyz);
    let k = bitcast<i32>(middle.w);
    let units = mul_shr_signed(d.x, mul_shr_signed(d.x, k, s), 30u)
        + mul_shr_signed(d.y, mul_shr_signed(d.y, k, s), 30u)
        + mul_shr_signed(d.z, mul_shr_signed(d.z, k, s), 30u);
    return target_ + units * 25 / 2;
}

fn stamp_height(p: vec3<i32>, natural: i32) -> i32 {
    var height = natural;
    var cursor = stamp_around(p);
    var stamp = 0xffffffffu;
    var weight = 0;
    var target_ = 0;
    loop {
        let at = stamp_next(&cursor);
        if at == 0u { break; }
        let of_stamp = terrain_tables[at + 2u].w;
        if of_stamp != stamp {
            if weight > 0 { height += mul_shr_signed(target_ - height, weight, 15u); }
            stamp = of_stamp;
            weight = 0;
        }
        let d = stamp_distance(at, p);
        if d == 0x7fffffff { continue; }
        let here = stamp_weight(i32(terrain_tables[at + 4u].y), d);
        if here > weight {
            weight = here;
            target_ = stamp_target(at, p);
        }
    }
    if weight > 0 { height += mul_shr_signed(target_ - height, weight, 15u); }
    return height;
}

fn terrain_column_nodes(p: vec3<i32>, level: u32, display: bool) -> vec2<i32> {
    var column = unstamped_terrain_column_nodes(p, level, display);
    column.x = stamp_height(p, column.x);
    return column;
}

fn column_ground_material(rules: u32, p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> u32 {
    let footer = stamp_footer();
    let head = terrain_tables[footer.x];
    var q = vec3<i32>(p.x, 0, p.z);
    if head.w == 0u {
        let up = unit_q30(p);
        let r = bitcast<i32>(head.z);
        q = vec3<i32>(mul_shr_signed(up.x, r, 30u), mul_shr_signed(up.y, r, 30u), mul_shr_signed(up.z, r, 30u));
    }
    var material = 0u;
    var cursor = stamp_around(q);
    loop {
        let at = stamp_next(&cursor);
        if at == 0u { break; }
        let top = terrain_tables[at + 4u].w;
        if (top & 0xffu) != 0u && depth < i32(top >> 16u) && stamp_distance(at, q) <= 0 {
            material = top & 0xffu;
        }
    }
    if material != 0u { return material; }
    return unstamped_column_ground_material(rules, p, surface, top_height, depth, slope, layer);
}

fn stamps_keep_off(p: vec3<i32>) -> bool {
    var cursor = stamp_around(p);
    loop {
        let at = stamp_next(&cursor);
        if at == 0u { break; }
        if (terrain_tables[at].w & STAMP_KEEPS_OFF) != 0u && stamp_distance(at, p) <= 0 { return true; }
    }
    return false;
}
