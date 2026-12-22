// Planet maps: the climate; mirror of src/planet_maps.rs. The maps' header
// is `terrain.maps` (`planet_maps::MAP_HEADER` rows), their words the
// engine's `terrain_tables`.
const MAP_FLAG_CLIMATE: i32 = 1;
const MAP_GHOST: i32 = 1;

fn map_word(i: u32) -> u32 {
    return terrain_tables[i >> 2u][i & 3u];
}

// The face of domain point `p`: its largest component's.
fn map_face(p: vec3<i32>) -> u32 {
    let a = abs(p);
    if a.x >= a.y && a.x >= a.z { return select(0u, 1u, p.x < 0); }
    if a.y >= a.z { return select(2u, 3u, p.y < 0); }
    return select(4u, 5u, p.z < 0);
}

// The face whose normal is the signed axis `v` (`planet_maps::face_of_normal`).
fn map_face_of_normal(v: vec3<i32>) -> u32 {
    if v.x != 0 { return select(0u, 1u, v.x < 0); }
    if v.y != 0 { return select(2u, 3u, v.y < 0); }
    return select(4u, 5u, v.z < 0);
}

// Slot (face) and Q16 texel coordinates of domain point `p`
// (`planet_maps::coords`).
fn map_coords(p: vec3<i32>) -> vec3<i32> {
    let half = terrain.maps[2].x;
    var slot = 0u;
    var pn = half;
    var pa = p.x;
    var pb = -p.z;
    if half <= 0 {
        slot = map_face(p);
        pn = dot(face_axis(slot, 0u), p);
        pa = dot(face_axis(slot, 1u), p);
        pb = dot(face_axis(slot, 2u), p);
    }
    let n = u32(max(pn, 1));
    let bits = 32u - countLeadingZeros(n);
    let r = landform_recip_q30(map_norm(n, n, bits));
    let side = u32(terrain.maps[0].y) << 15u;
    return vec3<i32>(i32(slot), map_texel(pa, n, bits, r, side), map_texel(pb, n, bits, r, side));
}

fn map_norm(x: u32, n: u32, bits: u32) -> u32 {
    let c = min(x, n);
    if bits > 30u { return c >> (bits - 30u); }
    return c << (30u - bits);
}

fn map_texel(c: i32, n: u32, bits: u32, r: u32, side: u32) -> i32 {
    let m = i32(min(mul_shr(map_norm(u32(abs(c)), n, bits), r, 30u), Q30));
    let u = select(m, -m, c < 0);
    return i32(mul_shr(bitcast<u32>(u + i32(Q30)), side, 30u));
}

// Climate at domain point `p`, height `height` (mm): temperature (1/128 °C)
// and moisture (Q16) (`planet_maps::climate`).
fn terrain_climate(p: vec3<i32>, height: i32) -> vec2<i32> {
    let h = terrain.maps;
    let fall = div_floor(height, 1000) * h[2].w / 1000;
    if (h[0].x & MAP_FLAG_CLIMATE) == 0 {
        return vec2<i32>(h[2].y - fall, h[2].z);
    }
    let c = map_coords(p);
    let n = h[0].y;
    let s = n + 2 * MAP_GHOST;
    let f = c.yz - vec2<i32>(32768);
    let i = clamp(f >> vec2<u32>(16u), vec2<i32>(-1), vec2<i32>(n - 1));
    let w = clamp(f - (i << vec2<u32>(16u)), vec2<i32>(0), vec2<i32>(65536)) >> vec2<u32>(8u);
    let at = u32(c.x) * u32(s * s) + u32((i.y + 1) * s + i.x + 1);
    let w00 = map_word(at);
    let w10 = map_word(at + 1u);
    let w01 = map_word(at + u32(s));
    let w11 = map_word(at + u32(s) + 1u);
    let t = vec4<i32>(bitcast<i32>(w00 << 16u) >> 16u, bitcast<i32>(w10 << 16u) >> 16u, bitcast<i32>(w01 << 16u) >> 16u, bitcast<i32>(w11 << 16u) >> 16u);
    let m = vec4<i32>(vec4<u32>(w00, w10, w01, w11) >> vec4<u32>(16u));
    let ta = t.x + (((t.y - t.x) * w.x) >> 8u);
    let tb = t.z + (((t.w - t.z) * w.x) >> 8u);
    let ma = m.x + (((m.y - m.x) * w.x) >> 8u);
    let mb = m.z + (((m.w - m.z) * w.x) >> 8u);
    return vec2<i32>(ta + (((tb - ta) * w.y) >> 8u) - fall, ma + (((mb - ma) * w.y) >> 8u));
}
