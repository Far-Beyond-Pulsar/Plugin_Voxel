// Relief: the ground as rivers wear it; mirror of src/relief.rs, whose tiles
// are the program's regions (`terrain_region`). The lookups' constants lie in
// `terrain.maps` (`planet_maps::MAP_HEADER`).
const RELIEF_TILE: i32 = 128;
const RELIEF_RING: i32 = 2;
const RELIEF_SIDE: i32 = 132;
const RELIEF_BLEND: i32 = 8;
const RELIEF_HEIGHT_MASK: u32 = 0x7ffffu;
const RELIEF_HEIGHT_BIAS: i32 = 262144;
const RELIEF_TO_SHIFT: u32 = 19u;
const RELIEF_FLOW_SHIFT: u32 = 22u;
const RELIEF_FLOOR_SHIFT: u32 = 28u;
const RELIEF_BED_SHIFT: u32 = 31u;
const RELIEF_STEP_MAX: i32 = 4096;
const RELIEF_STREAM_REACH: i32 = 2000;
const RELIEF_STREAM_BULGE: i32 = 720;
const RELIEF_HALF_MAX: i32 = 1500;
const RELIEF_TILE_WORDS: u32 = 17424u;

// A stream curve's points a quarter apart (`CURVE`).
const RELIEF_CURVE = array<vec3<i32>, 4>(vec3<i32>(10, 9, 3), vec3<i32>(32, 8, 8), vec3<i32>(54, 3, 9), vec3<i32>(64, 0, 0));

// What the relief gives a column (`relief::Ground`).
struct ReliefGround {
    height: i32,
    ground: i32, // valley floor share (Q16)
    channel: bool,
    slope: vec3<i32>,
    stream: i32,
    bed: i32,
    flow: i32,
}

// A face's ground before it is mixed with another's (`relief::Patch`).
struct ReliefPatch {
    height: i32,
    ground: i32,
    bed: i32,
    slope: vec2<i32>,
}

// The tile level columns of reference level `level` read (`Reads::level`).
fn relief_level(level: u32) -> u32 {
    let h = terrain.maps;
    return u32(max(h[1].y - max(i32(level) - h[0].z, 0), h[1].x));
}

fn relief_norm(x: u32, bits: u32) -> u32 {
    if bits > 30u { return x >> (bits - 30u); }
    return x << (30u - bits);
}

fn relief_ratio(c: i32, pn: u32, bits: u32, r: u32) -> i32 {
    let m = i32(mul_shr(relief_norm(min(u32(abs(c)), pn + pn / 4u), bits), r, 30u));
    return select(m, -m, c < 0);
}

// `p` on `face`'s tangent plane in Q30 (`on_face`).
fn relief_on(p: vec3<i32>, face: u32) -> vec2<i32> {
    let half = terrain.maps[2].x;
    var n = vec3<i32>(half, p.x, -p.z);
    if half <= 0 {
        n = vec3<i32>(dot(face_axis(face, 0u), p), dot(face_axis(face, 1u), p), dot(face_axis(face, 2u), p));
    }
    let pn = u32(max(n.x, 1));
    let bits = 32u - countLeadingZeros(pn);
    let r = landform_recip_q30(relief_norm(pn, bits));
    return vec2<i32>(relief_ratio(n.y, pn, bits, r), relief_ratio(n.z, pn, bits, r));
}

// Texels (Q16) inside the face's edge (`inside_q16`).
fn relief_inside(o: vec2<i32>, level: u32) -> i32 {
    let e = i32(Q30) - max(abs(o.x), abs(o.y));
    let most = (2 * RELIEF_BLEND) << 16u;
    if level <= 8u { return clamp(e >> (8u - level), -most, most); }
    let s = level - 8u;
    return clamp(e, -(most >> s), most >> s) << s;
}

// A face's weight (`weight_q8`).
fn relief_weight(inside: i32) -> i32 {
    return clamp((RELIEF_BLEND << 16u) + inside, 0, (2 * RELIEF_BLEND) << 16u) >> 8u;
}

// The texel whose centre is at or before a coordinate, and how far past
// (`lattice_at`).
fn relief_lattice(c: i32, level: u32) -> vec2<i32> {
    let at = bitcast<u32>(c + i32(Q30 + Q30 / 4u)) - (Q30 >> (7u + level));
    let n = u32(RELIEF_TILE) << level;
    return vec2<i32>(i32(mul_shr(at, n, 31u)) - i32(n >> 3u), i32(((at * n) & 0x7fffffffu) >> 15u));
}

// A tile's region key (`region_key`).
fn relief_key(level: u32, face: u32, x: i32, y: i32) -> vec2<u32> {
    return vec2<u32>(level | (face << 5u) | (u32(x + 1) << 8u), u32(y + 1));
}

// The sixteen texels around `o` (`Relief::texels`), or their stream nodes
// (`plane` 1): the first centre and how far past it.
fn relief_texels(o: vec2<i32>, face: u32, level: u32, plane: u32, w: ptr<function, array<u32, 16>>) -> vec4<i32> {
    let x = relief_lattice(o.x, level);
    let y = relief_lattice(o.y, level);
    let c = vec2<i32>(x.x + (x.y >> 15u), y.x + (y.y >> 15u)) >> vec2<u32>(7u);
    let slot = u32(max(terrain_region(relief_key(level, face, c.x, c.y)), 0));
    let at = (y.x - 1 - c.y * RELIEF_TILE + RELIEF_RING) * RELIEF_SIDE + x.x - 1 - c.x * RELIEF_TILE + RELIEF_RING;
    for (var k = 0; k < 16; k++) {
        (*w)[k] = terrain_region_word(slot, plane * RELIEF_TILE_WORDS + u32(at + (k >> 2u) * RELIEF_SIDE + (k & 3)));
    }
    return vec4<i32>(x.x, y.x, x.y, y.y);
}

// Six times the cubic B-spline's weights at `t` (Q16), and its derivative's
// (`spline_q16`).
fn relief_spline(t: i32) -> vec4<i32> {
    let t2 = i32((u32(t) * u32(t)) >> 16u);
    let t3 = i32((u32(t2) * u32(t)) >> 16u);
    let one = 65536;
    return vec4<i32>(one - 3 * t + 3 * t2 - t3, 4 * one - 6 * t2 + 3 * t3, one + 3 * t + 3 * t2 - 3 * t3, t3);
}

fn relief_spline_slope(t: i32) -> vec4<i32> {
    let t2 = i32((u32(t) * u32(t)) >> 16u);
    let one = 65536;
    return vec4<i32>(-3 * (one - 2 * t + t2), 9 * t2 - 12 * t, 3 * one + 6 * t - 9 * t2, 3 * t2);
}

// The splines over sixteen texels (`Relief::patch`).
fn relief_patch(w: ptr<function, array<u32, 16>>, past: vec2<i32>, rough: u32) -> ReliefPatch {
    let wx = relief_spline(past.x);
    let wy = relief_spline(past.y);
    let dx = relief_spline_slope(past.x);
    let dy = relief_spline_slope(past.y);
    let base = i32((*w)[5] & RELIEF_HEIGHT_MASK);
    var z = vec3<i32>(0);
    var ground = 0;
    var bed = 0;
    for (var j = 0; j < 4; j++) {
        let t = vec4<u32>((*w)[j * 4], (*w)[j * 4 + 1], (*w)[j * 4 + 2], (*w)[j * 4 + 3]);
        let d = clamp((vec4<i32>(t & vec4<u32>(RELIEF_HEIGHT_MASK)) - vec4<i32>(base)) >> vec4<u32>(rough), vec4<i32>(-RELIEF_STEP_MAX), vec4<i32>(RELIEF_STEP_MAX));
        let row = dot(d, wx);
        z += vec3<i32>(mul_shr_signed(row, wy[j], 20u), mul_shr_signed(dot(d, dx), wy[j], 20u), mul_shr_signed(row, dy[j], 20u));
        ground += mul_shr_signed(dot(vec4<i32>((t >> vec4<u32>(RELIEF_FLOOR_SHIFT)) & vec4<u32>(7u)), wx), wy[j], 12u);
        bed += mul_shr_signed(dot(vec4<i32>(t >> vec4<u32>(RELIEF_BED_SHIFT)), wx), wy[j], 12u);
    }
    let s = 31u - rough;
    let span = (1 << 30u) / terrain.maps[0].w;
    var out: ReliefPatch;
    out.height = (((base - RELIEF_HEIGHT_BIAS) * 125) >> 1u) + mul_shr_signed(z.x, 910222, s);
    out.ground = clamp(ground / 4032, 0, 65536);
    out.bed = clamp(bed / 576, 0, 65536);
    out.slope = vec2<i32>(mul_shr_signed(mul_shr_signed(z.y, 910222, s), span, 12u + rough), mul_shr_signed(mul_shr_signed(z.z, 910222, s), span, 12u + rough));
    return out;
}

// A slope along a face's axes as a vector along the ground (`along`).
fn relief_along(face: u32, o: vec2<i32>, s: vec2<i32>) -> vec3<i32> {
    if terrain.maps[2].x > 0 { return vec3<i32>(s.x, 0, -s.y); }
    return face_axis(face, 1u) * s.x + face_axis(face, 2u) * s.y
        - face_axis(face, 0u) * (mul_shr_signed(s.x, o.x, 30u) + mul_shr_signed(s.y, o.y, 30u));
}

fn relief_mix(a: i32, b: i32, first: i32, share: i32) -> i32 {
    return a + mul_shr_signed(b - first, share, 16u);
}

// The ground at domain point `p` for a column of reference level `level`
// (`Relief::sample`).
fn relief_ground(p: vec3<i32>, level: u32) -> ReliefGround {
    let plane = terrain.maps[2].x > 0;
    let tile = relief_level(level);
    let rough = u32(terrain.maps[1].y) - tile;
    var face = 0u;
    if !plane { face = map_face(p); }
    let own = relief_on(p, face);
    var words: array<u32, 16>;
    let at = relief_texels(own, face, tile, 0u, &words);
    var g = relief_patch(&words, at.zw, rough);
    let inside = relief_inside(own, tile);
    var slope = relief_along(face, own, g.slope);
    if !plane && inside < (RELIEF_BLEND << 16u) {
        let first = g;
        let first_slope = slope;
        var total = relief_weight(inside);
        var near_face = vec2<u32>(0u);
        var near_weight = vec2<i32>(0);
        for (var k = 0u; k < 2u; k++) {
            let c = own[k];
            if relief_inside(vec2<i32>(c, 0), tile) >= (RELIEF_BLEND << 16u) { continue; }
            let axis = face_axis(face, k + 1u);
            let f = map_face_of_normal(select(-axis, axis, c > 0));
            let w = relief_weight(relief_inside(relief_on(p, f), tile));
            near_face[k] = f;
            near_weight[k] = w;
            total += w;
        }
        for (var k = 0u; k < 2u; k++) {
            if near_weight[k] == 0 { continue; }
            let f = near_face[k];
            let o = relief_on(p, f);
            var others: array<u32, 16>;
            let past = relief_texels(o, f, tile, 0u, &others).zw;
            let n = relief_patch(&others, past, rough);
            let share = (near_weight[k] << 16u) / total;
            g.height = relief_mix(g.height, n.height, first.height, share);
            g.ground = relief_mix(g.ground, n.ground, first.ground, share);
            g.bed = relief_mix(g.bed, n.bed, first.bed, share);
            let s = relief_along(f, o, n.slope) - first_slope;
            slope += vec3<i32>(mul_shr_signed(s.x, share, 16u), mul_shr_signed(s.y, share, 16u), mul_shr_signed(s.z, share, 16u));
        }
    }
    var out: ReliefGround;
    out.height = g.height;
    out.ground = g.ground;
    out.channel = false;
    out.slope = slope;
    out.stream = 0x7fffffff;
    out.bed = 0;
    let here = 5 + (at.z >> 15u) + 4 * (at.w >> 15u);
    out.flow = i32((words[here] >> RELIEF_FLOW_SHIFT) & 63u);
    // Rivers wider than a texel: their beds are the tiles'.
    if g.bed > 24576 {
        out.height -= (terrain.maps[1].w * relief_smooth(min(g.bed - 24576, 16384) >> 2u)) >> 12u;
        out.channel = g.bed >= 32768;
    }
    if rough == 0u {
        var flows = 0u;
        for (var k = 0; k < 16; k++) { flows |= (words[k] >> RELIEF_FLOW_SHIFT) & 63u; }
        if flows != 0u {
            var nodes: array<u32, 16>;
            _ = relief_texels(own, face, tile, 1u, &nodes);
            relief_streams(&words, &nodes, at.zw, level, &out);
        }
    }
    return out;
}

// A share easing in and out (`smooth_q12`).
fn relief_smooth(x: i32) -> i32 {
    return (((x * x) >> 12u) * (12288 - 2 * x)) >> 12u;
}

// A stream's pull on the ground around it (`ease`).
fn relief_ease(d: i32, start: i32, end: i32) -> i32 {
    return relief_smooth((clamp(end - d, 0, end - start) << 12u) / max(end - start, 1));
}

// Half a stream's width by its flow class (`stream_width`).
fn relief_stream_width(source: i32, flow: i32) -> i32 {
    let root = vec4<i32>(256, 304, 362, 431);
    let k = flow - 1;
    return ((source * root[k & 3]) >> 8u) << u32(min(k >> 2u, 12));
}

// The way a texel's stream runs at its node.
fn relief_way(node: u32) -> vec2<i32> {
    return (vec2<i32>(i32(node << 8u), i32(node)) >> vec2<u32>(24u)) << vec2<u32>(5u);
}

// A texel's stream node, in 1/4096 texels from the sixteen's first centre.
fn relief_node(k: i32, node: u32) -> vec2<i32> {
    let o = vec2<i32>(i32(node << 24u), i32(node << 16u)) >> vec2<u32>(24u);
    return (vec2<i32>(k & 3, k >> 2u) << vec2<u32>(12u)) + (o << vec2<u32>(4u));
}

fn relief_texel_height(w: u32) -> i32 {
    return ((i32(w & RELIEF_HEIGHT_MASK) - RELIEF_HEIGHT_BIAS) * 125) >> 1u;
}

// The eight neighbours (`AROUND`).
fn relief_around(k: u32) -> vec2<i32> {
    let n = i32(select(k, k + 1u, k > 3u));
    return vec2<i32>(n % 3 - 1, n / 3 - 1);
}

// The streams among sixteen texels shape the ground `past` their sixth
// (`streams`).
fn relief_streams(w: ptr<function, array<u32, 16>>, nodes: ptr<function, array<u32, 16>>, past: vec2<i32>, level: u32, out: ptr<function, ReliefGround>) {
    let texel = terrain.maps[0].w;
    let source = terrain.maps[1].z;
    let cell = ((8 << min(level, 16u)) << 12u) / texel;
    let at = vec2<i32>(4096) + (past >> vec2<u32>(4u));
    var most = 0;
    var sum = 0;
    var lift = 0;
    for (var k = 0; k < 16; k++) {
        let word = (*w)[k];
        let flow = i32((word >> RELIEF_FLOW_SHIFT) & 63u);
        if flow == 0 { continue; }
        let to = vec2<i32>(k & 3, k >> 2u) + relief_around((word >> RELIEF_TO_SHIFT) & 7u);
        // One leaving the sixteen is a texel or more away.
        if any(to < vec2<i32>(0)) || any(to > vec2<i32>(3)) { continue; }
        let k1 = to.y * 4 + to.x;
        let a = relief_node(k, (*nodes)[k]);
        let b = relief_node(k1, (*nodes)[k1]);
        let wide = RELIEF_STREAM_BULGE + RELIEF_STREAM_REACH;
        if any(at < min(a, b) - wide) || any(at > max(a, b) + wide) { continue; }
        // The curve that leaves and arrives along the nodes' ways, in four
        // straight pieces: the nearest point's distance and share of it.
        let wa = relief_way((*nodes)[k]);
        let wb = relief_way((*nodes)[k1]);
        var near = 0x7fffffff;
        var t = 0;
        var q = vec2<i32>(0);
        var start = a;
        for (var n = 0; n < 4; n++) {
            let c = RELIEF_CURVE[n];
            let end = (a * (64 - c.x) + b * c.x + wa * c.y - wb * c.z) >> vec2<u32>(6u);
            let e = end - start;
            let d = at - start;
            let ee = max((e.x * e.x + e.y * e.y) >> 10u, 1);
            let s = clamp(d.x * e.x + d.y * e.y, 0, ee << 10u) / ee;
            let off = (d << vec2<u32>(4u)) + (past & vec2<i32>(15)) - ((e * s) >> vec2<u32>(6u));
            let away = (off.x >> 4u) * (off.x >> 4u) + (off.y >> 4u) * (off.y >> 4u);
            if away < near {
                near = away;
                t = ((n << 10u) + s) >> 2u;
                q = off;
            }
            start = end;
        }
        if max(abs(q.x), abs(q.y)) >= (RELIEF_STREAM_REACH << 4u) { continue; }
        let unit = unit_q30(vec3<i32>(q, 0));
        let dist = mul_shr_signed(q.x, unit.x, 30u) + mul_shr_signed(q.y, unit.y, 30u);
        // The channel widens toward the larger stream it joins.
        let own = relief_stream_width(source, flow);
        let next = relief_stream_width(source, clamp(i32(((*w)[k1] >> RELIEF_FLOW_SHIFT) & 63u), flow, flow + 4));
        let half = min(own + (((next - own) * t) >> 10u), RELIEF_HALF_MAX);
        let z0 = relief_texel_height(word);
        let z = z0 + mul_shr_signed(relief_texel_height((*w)[k1]) - z0, t, 10u);
        if dist < (*out).stream {
            (*out).stream = dist;
            (*out).bed = z;
        }
        let shown = clamp((half << 12u) / max(cell, 1) - 4096, 0, 4096);
        let depth = max(min(terrain.maps[1].w, (half * texel) >> 11u), 200);
        var bed = z;
        if dist < (half << 4u) {
            let r = (dist << 8u) / max(half, 1);
            bed -= (((depth * (4096 - ((r * r) >> 12u))) >> 12u) * shown) >> 12u;
            (*out).channel = (*out).channel || shown > 0;
        } else {
            bed += ((dist - (half << 4u)) * texel) >> 16u;
        }
        let ease = relief_ease(dist, half << 4u, RELIEF_STREAM_REACH << 4u);
        most = max(most, ease);
        let share = (ease * ease) >> 12u;
        sum += share;
        lift += (clamp(bed - (*out).height, -60000, 60000) * share) >> 2u;
    }
    if (*out).stream != 0x7fffffff { (*out).stream = mul_shr_signed((*out).stream, texel, 16u); }
    if sum > 0 {
        let by = (lift / sum) * 4 + (lift % sum) * 4 / sum;
        (*out).height += (by * most) >> 12u;
    }
}

// The drainage at domain point `p` for a column of reference level `level`
// (`Relief::drainage`): the water carried, flags, the nearest stream's
// distance (domain units) and bed (mm).
fn terrain_drainage(p: vec3<i32>, level: u32) -> vec4<i32> {
    if terrain.maps[1].z == 0 { return vec4<i32>(0, 0, 0x7fffffff, 0); }
    let g = relief_ground(p, level);
    return vec4<i32>(g.flow, select(0, 1, g.height < 0) | select(0, 2, g.channel), g.stream, g.bed);
}
