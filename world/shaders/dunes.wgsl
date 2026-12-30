// Dunes of the terrain stack; mirror of src/dunes.rs.
const DUNE_WAVES: i32 = 2;
const DUNE_MEAN: i32 = 24600;
const DUNE_RESOLVED_SHIFT: u32 = 6u;
const DUNE_COVERED: i32 = 250;
const DUNE_SHORTEST_SLIP: i32 = 2048;
const DUNE_BEND: i32 = 39322;
const DUNE_STEEPEST: i32 = 1146880;
const DUNE_FADE: i32 = 10;

struct DuneWind { along: vec3<i32>, across: vec3<i32> }

fn dune_on_slope(slope: i32) -> i32 {
    return min(DUNE_STEEPEST - min(slope, DUNE_STEEPEST), DUNE_FADE * NOISE_ONE) / DUNE_FADE;
}

fn dune_on_moisture(wet: i32, wettest: i32) -> i32 {
    return clamp((wettest - wet) * 16, 0, NOISE_ONE);
}

fn dune_bare(sand: i32) -> i32 {
    return NOISE_ONE - clamp(min(sand, 1024) * 64, 0, NOISE_ONE / 8 * 7);
}

fn dune_cross(a: vec3<i32>, b: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(
        mul_shr_signed(a.y, b.z, 30u) - mul_shr_signed(a.z, b.y, 30u),
        mul_shr_signed(a.z, b.x, 30u) - mul_shr_signed(a.x, b.z, 30u),
        mul_shr_signed(a.x, b.y, 30u) - mul_shr_signed(a.y, b.x, 30u));
}

// `dunes::wind`.
fn dune_wind(plane: bool, pole: i32, heading: i32, up: vec3<i32>) -> DuneWind {
    var east = vec3<i32>(1073741824, 0, 0);
    if !plane {
        let axis = (vec3<i32>(pole << 22u, pole << 12u, pole << 2u) >> vec3<u32>(22u)) << vec3<u32>(21u);
        east = unit_q30(dune_cross(axis, up));
    }
    let north = dune_cross(up, east);
    let c = sin_turns(heading + 16384);
    let s = sin_turns(heading);
    var out: DuneWind;
    out.along = vec3<i32>(
        mul_shr_signed(east.x, c, 16u) + mul_shr_signed(north.x, s, 16u),
        mul_shr_signed(east.y, c, 16u) + mul_shr_signed(north.y, s, 16u),
        mul_shr_signed(east.z, c, 16u) + mul_shr_signed(north.z, s, 16u));
    out.across = dune_cross(up, out.along);
    return out;
}

// The angle of (x, y) in Q16 turns (`dunes::turns`).
fn dune_turns(x: i32, y: i32) -> i32 {
    let ax = abs(x);
    let ay = abs(y);
    let q = (min(ax, ay) << 14u) / max(max(ax, ay), 1);
    var t = (q >> 1u) + ((((q * (16384 - q)) >> 14u) * 2847) >> 14u);
    if ay > ax { t = 16384 - t; }
    if x < 0 { t = 32768 - t; }
    if y < 0 { t = -t; }
    return t & 0xffff;
}

// `dunes::profile`.
fn dune_profile(t: i32, slip: i32) -> i32 {
    let rise = NOISE_ONE - slip;
    if t < rise {
        let u = (t << 14u) / rise;
        return ((((u * u) >> 14u) * (32768 - u)) >> 14u) << 2u;
    }
    let v = (((NOISE_ONE - t) << 14u) / slip) << 2u;
    let w = select(v - NOISE_ONE / 16, (v * v) >> 14u, v < NOISE_ONE / 8);
    return w + w / 15;
}

// `dunes::carried`.
fn dune_carried(carry: i32, shift: u32, level: u32) -> i32 {
    let first = u32(carry >> 16u);
    let cell = max(level + 20u, first) - first;
    let whole = ((carry & 0xffff) >> cell) << cell;
    return select(whole, whole << (first - min(shift, first) + 1u), shift < first);
}

fn dune_fade_in(x: i32) -> i32 {
    return mul16(mul16(x, x), 3 * NOISE_ONE - 2 * x);
}

fn dune_dot(f: vec3<i32>, d: vec3<i32>) -> i32 {
    return mul_shr_signed(f.x, d.x, 30u) + mul_shr_signed(f.y, d.y, 30u) + mul_shr_signed(f.z, d.z, 30u);
}

// One size of dunes (`dunes::octave`): height of the layer's, Q16.
fn dune_octave(s: u32, seed: u32, p: vec3<i32>, wind: DuneWind, supply: i32, drift: i32) -> i32 {
    let c = p >> vec3<u32>(s);
    let mask = (1 << s) - 1;
    let f = vec3<i32>(landform_lattice_q16(p.x, mask, s), landform_lattice_q16(p.y, mask, s), landform_lattice_q16(p.z, mask, s));
    let w = vec3<i32>(fade(f.x), fade(f.y), fade(f.z));
    let along0 = dune_dot(f, wind.along);
    let aside0 = dune_dot(f, wind.across);
    let along_step = wind.along >> vec3<u32>(14u);
    let aside_step = wind.across >> vec3<u32>(14u);
    let bend = mul16(noise(p, s + 1u, seed ^ 0x3C6EF372u), DUNE_BEND) - drift;
    var cosv: array<i32, 8>;
    var sinv: array<i32, 8>;
    for (var index = 0; index < 8; index++) {
        let k = vec3<i32>(index & 1, (index >> 1u) & 1, index >> 2u);
        let corner = c + k;
        let h = hash3(corner.x, corner.y, corner.z, seed);
        let along = along0 - dot(k, along_step);
        let aside = aside0 - dot(k, aside_step);
        let stretch = ((i32((h >> 16u) & 0xffu) - 128) * 102) >> 7u;
        let turn = i32(h >> 24u) - 128;
        let phase = ((along * (256 * DUNE_WAVES + stretch) + aside * turn) >> 8u) + i32(h & 0xffffu) + bend;
        cosv[index] = sin_turns(phase + 16384);
        sinv[index] = sin_turns(phase);
    }
    let x = trilerp_q16(cosv, w);
    let y = trilerp_q16(sinv, w);
    let v = unit_q30(vec3<i32>(x, y, 0));
    if all(v == vec3<i32>(0)) { return 0; }
    let r = mul_shr_signed(x, v.x, 30u) + mul_shr_signed(y, v.y, 30u);
    let full = dune_fade_in(clamp(r + (r >> 2u) - (NOISE_ONE - supply), 0, NOISE_ONE));
    let slip = max(mul16(full, i32(seed & 0xffffu)), DUNE_SHORTEST_SLIP);
    return mul16(full, dune_profile(dune_turns(v.x >> 14u, v.y >> 14u), slip));
}
