// The terrain-stack interpreter of `helio.terrain`; mirror of src/landform.rs.
const LANDFORM_WARP: u32 = 6u; // leading domain-warp slots (two per axis)

struct LandformOctave { shift: u32, amplitude: i32, seed: u32, kind: u32 } // kind | layer << 8
struct StackLayer { kind: u32, mask: u32, a: i32, b: i32 }
// `landform::PackedRule`: material, speck share, patch shift and threshold;
// height and slope ranges; depth and moisture ranges; erosion range, band
// period and parity; temperature range, river beds (0 any, 1 only, 2
// never) and dunes (the same).
struct MaterialRule { head: vec4<i32>, height_slope: vec4<i32>, depth_moisture: vec4<i32>, surface_bands: vec4<i32>, climate: vec4<i32> }
struct TerrainConstants {
    header: vec4<i32>, // octave count, layer mm, soil depth (cells), seed
    levels: vec4<i32>, // the pole (`dunes::pack_pole`), continents layer + 1, pad, low-basin height (mm)
    shape: vec4<i32>,  // ridge display layer + 1, steep slope (cells), ridge display flag, plane (+Y up)
    style: vec4<i32>,  // material style, Layered surface / soil / rock ids
    stack: vec4<i32>,  // layer count, erosion amplitude sum, domain radius, warp octaves
    materials: vec4<i32>, // rules style: rule count, fallback material; coarsest erosion or dune octave's shift (-1: none); how far the wind carried the dunes (`dunes::carry`; -1: no waves)
    // Planet maps (`planet_maps::MAP_HEADER`): lookups and the climate.
    maps: array<vec4<i32>, 4>,
    layers: array<StackLayer, 8>,
    octaves: array<LandformOctave, 64>,
    rules: array<MaterialRule, 16>,
    biomes: BiomeTable,
    ridge_suffix: array<vec4<i32>, 66>, // signed conditional suffix means
    // Per-level column programs (`landform::LandformPlan`): each level's
    // first op and count (`first | count << 16`), node words in use, ops.
    plan_lists: array<vec4<u32>, 8>,
    plan_nodes: array<vec4<u32>, 8>,
    plan_ops: array<vec4<u32>, 232>,
}

// Octave kinds (`landform::CONTINENT` ...).
const LF_CONTINENT: u32 = 0u;
const LF_REGION: u32 = 1u;
const LF_RIDGE: u32 = 2u;
const LF_HILLS: u32 = 3u;
const LF_WARP: u32 = 4u;
const LF_EROSION: u32 = 8u;
const LF_CRATER: u32 = 9u;
const LF_BASIN: u32 = 10u;
const LF_DUNE: u32 = 11u;
// Layer kinds (`StackLayer::CONTINENTS` ...).
const LAYER_CONTINENTS: u32 = 2u;
const LAYER_MOUNTAINS: u32 = 3u;
const LAYER_HILLS: u32 = 4u;
const LAYER_CRATERS: u32 = 7u;
const LAYER_BASINS: u32 = 8u;
const LAYER_PLATEAU: u32 = 9u;
const LAYER_CLIFFS: u32 = 10u;
const LAYER_RIVERS: u32 = 11u;
const LAYER_DUNES: u32 = 12u;
// Surface words of a river's channel, of sediment and of dunes
// (`landform::RIVER_BED`, `landform::ALLUVIUM`, `landform::DUNE_SAND`).
const RIVER_BED: u32 = 0x80u;
const ALLUVIUM: u32 = 0x81u;
const DUNE_SAND: u32 = 0x7fu;

// `landform::terrace`: terraces of `step` height units, rising over the last
// `riser_q10` / 1024 of each step.
fn landform_terrace(h: i32, step: i32, riser_q10: i32) -> i32 {
    var q = h / step;
    if h % step < 0 { q -= 1; }
    let f = h - q * step;
    let riser = max((step * riser_q10) >> 10u, 1);
    let t = (max(f - (step - riser), 0) << 10u) / riser;
    return q * step + ((min(t, 1024) * step) >> 10u);
}

// Masks are always evaluated; other detail finer than about four level
// cells is omitted (`landform::resolved`).
fn landform_resolved(o: LandformOctave, level: u32) -> bool {
    let kind = o.kind & 0xffu;
    return kind <= LF_REGION || kind == LF_BASIN || kind == LF_DUNE || o.shift >= level + 5u; // landform::RESOLVED_SHIFT
}

fn landform_layer_count() -> u32 { return min(u32(max(terrain.stack.x, 0)), 8u); }

override RIDGE_DISPLAY_GENERATION: bool = false;

fn ridge_suffix_knot(row: u32, knot: u32) -> i32 {
    let index = row * 33u + knot;
    return terrain.ridge_suffix[index >> 2u][index & 3u];
}

fn ridge_suffix_mean(row: u32, incoming: i32) -> i32 {
    let weight = clamp(incoming, FINE_ONE / 4, FINE_ONE - 1);
    let delta = weight - FINE_ONE / 4;
    // (.75 * 2^24)/32 = 3*2^17 exactly. Last interval reaches weight1.
    let step = 393216;
    let knot = min(u32(delta / step), 31u);
    let remainder = delta - i32(knot) * step;
    let fraction = (remainder << 7u) / 3;
    let lo = ridge_suffix_knot(row, knot);
    let hi = ridge_suffix_knot(row, knot + 1u);
    return lo + mul_fine(hi - lo, fraction);
}

fn ridge_display_support(shift: u32, effective_level: u32) -> i32 {
    if shift >= effective_level + 5u { return FINE_ONE; }
    if shift == effective_level + 4u { return FINE_ONE / 2; }
    return 0;
}

const LANDFORM_GRAD_SHIFT: u32 = 18u; // landform::GRAD_SHIFT
const LANDFORM_RIDGE_STEEPEST: i32 = 0x1fffffff; // landform::RIDGE_STEEPEST
const LANDFORM_STRIPES: i32 = 2;

fn landform_per_span(d: i32, shift: u32) -> i32 {
    if shift >= LANDFORM_GRAD_SHIFT { return d >> (shift - LANDFORM_GRAD_SHIFT); }
    return d << (LANDFORM_GRAD_SHIFT - shift);
}

fn landform_per_span3(d: vec3<i32>, shift: u32) -> vec3<i32> {
    return vec3<i32>(landform_per_span(d.x, shift), landform_per_span(d.y, shift), landform_per_span(d.z, shift));
}

fn mul_fine3(v: vec3<i32>, b: i32) -> vec3<i32> {
    return vec3<i32>(mul_fine(v.x, b), mul_fine(v.y, b), mul_fine(v.z, b));
}

// Q24 weight of a clamp's derivative inside (lo, hi) (`soft_inside`).
fn soft_inside(x: i32, lo: i32, hi: i32) -> i32 {
    return min(clamp((x - lo) * 8, 0, FINE_ONE), clamp((hi - x) * 8, 0, FINE_ONE));
}

// Continents base (`continent_base`).
fn landform_base(c: i32, floor: i32, lowland: i32) -> i32 {
    if c < 0 {
        let t = min(-c, FINE_ONE);
        return mul_fine(floor, t) + mul_fine(lowland / 8, FINE_ONE - t);
    }
    return mul_fine(lowland, min(c * 2, FINE_ONE));
}

// Land weight and deep-sea fade (`land_masks`).
fn landform_land(c: i32) -> vec2<i32> {
    return vec2<i32>(clamp(c * 3, 0, FINE_ONE), clamp(FINE_ONE + c * 2, FINE_ONE / 8, FINE_ONE));
}

// `landform_land` of ground a Rivers layer wears to height `h`
// (`relief_masks`).
fn landform_relief_masks(h: i32) -> vec2<i32> {
    return vec2<i32>(clamp(h, 0, 1 << 17u) << 7u, max(FINE_ONE + clamp(h, -(1 << 21u), 0) * 8, FINE_ONE / 8));
}

fn landform_masked(mask: u32, x: i32, lw: vec2<i32>) -> i32 {
    if mask == 1u { return mul_fine(x, lw.x); }
    if mask == 2u { return mul_fine(x, lw.y); }
    return x;
}

// Per-layer accumulators (`Accumulators`), reset by every height evaluation.
var<private> lf_value: array<i32, 8>;
var<private> lf_region: array<i32, 8>;
var<private> lf_weight: array<i32, 8>;
var<private> lf_dvalue: array<vec3<i32>, 8>;
var<private> lf_dregion: array<vec3<i32>, 8>;
var<private> lf_dweight: array<vec3<i32>, 8>;
// How strong the biomes make each layer here (Q8, `biome_strengths`).
var<private> lf_strength: array<i32, 8>;

// Continents value and gradient, FINE_ONE (all land) without them.
fn landform_continent() -> vec4<i32> {
    let ci = terrain.levels.y - 1;
    if ci < 0 { return vec4<i32>(FINE_ONE, 0, 0, 0); }
    let l = u32(ci) & 7u;
    return vec4<i32>(lf_value[l], lf_dvalue[l]);
}

// Steering gradient of the continents and mountains w.r.t. the warped point
// (`steering`).
fn landform_steering() -> vec3<i32> {
    let cd = landform_continent();
    let c = cd.x;
    let dc = cd.yzw;
    let lw = landform_land(c);
    let dland = mul_fine3(dc * 3, soft_inside(c * 3, 0, FINE_ONE));
    let dwet = mul_fine3(dc * 2, soft_inside(FINE_ONE + c * 2, FINE_ONE / 8, FINE_ONE));
    var g = vec3<i32>(0);
    for (var l = 0u; l < landform_layer_count(); l++) {
        let layer = terrain.layers[l];
        var x = 0;
        var dx = vec3<i32>(0);
        if layer.kind == LAYER_CONTINENTS {
            if c < 0 {
                dx = mul_fine3(mul_fine3(-dc, soft_inside(-c, 0, FINE_ONE)), layer.a - layer.b / 8);
            } else {
                dx = mul_fine3(mul_fine3(dc * 2, soft_inside(c * 2, 0, FINE_ONE)), layer.b);
            }
            x = landform_base(c, layer.a, layer.b);
        } else if layer.kind == LAYER_MOUNTAINS {
            let m = (lf_region[l] - (layer.a << 8u)) * 3;
            let region = clamp(m, 0, FINE_ONE);
            let dregion = mul_fine3(lf_dregion[l] * 3, soft_inside(m, 0, FINE_ONE));
            x = mul_shr_signed(mul_fine(lf_value[l], region), lf_strength[l], 8u);
            let d = mul_fine3(lf_dvalue[l], region) + mul_fine3(dregion, lf_value[l]);
            dx = vec3<i32>(mul_shr_signed(d.x, lf_strength[l], 8u), mul_shr_signed(d.y, lf_strength[l], 8u), mul_shr_signed(d.z, lf_strength[l], 8u));
        } else {
            continue;
        }
        if layer.mask == 1u {
            g += mul_fine3(dx, lw.x) + mul_fine3(dland, x);
        } else if layer.mask == 2u {
            g += mul_fine3(dx, lw.y) + mul_fine3(dwet, x);
        } else {
            g += dx;
        }
    }
    return g;
}

fn trilerp_q16(v: array<i32, 8>, w: vec3<i32>) -> i32 {
    let y0 = lerp_q16(lerp_q16(v[0], v[1], w.x), lerp_q16(v[2], v[3], w.x), w.y);
    let y1 = lerp_q16(lerp_q16(v[4], v[5], w.x), lerp_q16(v[6], v[7], w.x), w.y);
    return lerp_q16(y0, y1, w.z);
}

fn landform_lattice_q16(v: i32, mask: i32, s: u32) -> i32 {
    if s >= 16u { return (v & mask) >> (s - 16u); }
    return (v & mask) << (16u - s);
}

// Across the slope of `g` and the slope itself (`level_slope`).
fn landform_level_slope(g: vec3<i32>, up: vec3<i32>) -> vec4<i32> {
    let t = vec3<i32>(
        mul_shr_signed(up.y, g.z, 30u) - mul_shr_signed(up.z, g.y, 30u),
        mul_shr_signed(up.z, g.x, 30u) - mul_shr_signed(up.x, g.z, 30u),
        mul_shr_signed(up.x, g.y, 30u) - mul_shr_signed(up.y, g.x, 30u));
    let tn = unit_q30(t);
    return vec4<i32>(tn, mul_shr_signed(t.x, tn.x, 30u) + mul_shr_signed(t.y, tn.y, 30u) + mul_shr_signed(t.z, tn.z, 30u));
}

// One erosion octave (`erosion_octave`): `.x` height, `.yzw` gradient.
fn landform_erosion(saturation_slope: i32, o: LandformOctave, p: vec3<i32>, g: vec3<i32>, up: vec3<i32>) -> vec4<i32> {
    let across = landform_level_slope(g, up);
    let tn = across.xyz;
    if all(tn == vec3<i32>(0)) { return vec4<i32>(0); }
    let slope = u32(across.w);
    let saturation = u32(max(saturation_slope, 1));
    let strength = i32(((min(slope, saturation) >> 5u) << 16u) / max(saturation >> 5u, 1u));
    let s = o.shift;
    let c = p >> vec3<u32>(s);
    let mask = (1 << s) - 1;
    let f = vec3<i32>(landform_lattice_q16(p.x, mask, s), landform_lattice_q16(p.y, mask, s), landform_lattice_q16(p.z, mask, s));
    let w = vec3<i32>(fade(f.x), fade(f.y), fade(f.z));
    let along0 = mul_shr_signed(f.x, tn.x, 30u) + mul_shr_signed(f.y, tn.y, 30u) + mul_shr_signed(f.z, tn.z, 30u);
    let step = tn >> vec3<u32>(14u);
    var cosv: array<i32, 8>;
    var sinv: array<i32, 8>;
    for (var index = 0; index < 8; index++) {
        let k = vec3<i32>(index & 1, (index >> 1u) & 1, index >> 2u);
        let corner = c + k;
        let along = along0 - dot(k, step);
        let phase = along * LANDFORM_STRIPES + i32(hash3(corner.x, corner.y, corner.z, o.seed) & 0xffffu);
        cosv[index] = mul16(abs(sin_turns((phase >> 1u) + 16384)), 102944) - NOISE_ONE;
        sinv[index] = sin_turns(phase);
    }
    let value = scale_q16(mul16(trilerp_q16(cosv, w), strength), o.amplitude);
    let m = scale_q16(mul16(trilerp_q16(sinv, w), strength), o.amplitude);
    let magnitude = landform_per_span(-((m * 3217) >> 8u), s);
    return vec4<i32>(value, mul_shr_signed(magnitude, tn.x, 30u), mul_shr_signed(magnitude, tn.y, 30u), mul_shr_signed(magnitude, tn.z, 30u));
}

const LANDFORM_CRATER_RADIUS: i32 = 157286; // landform::CRATER_RADIUS_Q19
const LANDFORM_REACH: i32 = 67108864; // squared ejecta reach in crater radii (Q24)

// 2^60 / d for d in [2^29, 2^30) (`recip_q30`).
fn landform_recip_q30(d: u32) -> u32 {
    var y = 3031741621u - mul_shr(d, 2021161080u, 30u);
    for (var step = 0u; step < 4u; step++) {
        y = mul_shr(y, 2u * Q30 - mul_shr(d, y, 30u), 30u);
    }
    return y;
}

// r2 / rad2 in Q24 (`squared_ratio`).
fn landform_squared_ratio(r2: u32, rad2: u32) -> u32 {
    let bits = 32u - countLeadingZeros(rad2);
    return mul_shr(r2, landform_recip_q30(rad2 << (30u - bits)), 6u + bits);
}

// Polynomial smooth minimum over a width `k` (`smooth_min`).
fn landform_smooth_min(a: i32, b: i32, k: i32) -> i32 {
    let m = min(a, b);
    let gap = abs(a - b);
    if k <= 0 || gap >= k { return m; }
    let n = (k - gap) << 8u;
    let q = ((n / k) << 8u) + ((n % k) << 8u) / k;
    return m - scale_q16(mul16(q, q), k) / 4;
}

// One crater octave (`crater_octave`): height (mm), freshest ejecta.
fn landform_crater(layer: StackLayer, o: LandformOctave, p: vec3<i32>, up: vec3<i32>) -> vec2<i32> {
    let s = o.shift;
    let density = o.seed & 0xffffu;
    let radius_domain = u32(terrain.stack.z);
    let c0 = p >> vec3<u32>(s);
    var height = 0;
    var ejecta = 0u;
    for (var index = 0; index < 27; index++) {
        let cell = c0 + vec3<i32>(index % 3 - 1, (index / 3) % 3 - 1, index / 9 - 1);
        let a = hash3(cell.x, cell.y, cell.z, o.seed);
        if (a & 0xffffu) >= density { continue; }
        let b = hash3(cell.x, cell.y, cell.z, o.seed ^ 0x6C8E9CF5u);
        let jitter = vec3<i32>(i32(b & 1023u), i32((b >> 10u) & 1023u), i32((b >> 20u) & 1023u));
        let centre = (cell << vec3<u32>(s)) + (jitter << vec3<u32>(s - 10u));
        // Only centres within half a cell of the surface.
        if terrain.shape.w != 0 {
            if abs(centre.y) >= (1 << (s - 1u)) { continue; }
        } else {
            let ac = vec3<u32>(abs(centre));
            let len2 = mul_shr(ac.x, ac.x, 30u) + mul_shr(ac.y, ac.y, 30u) + mul_shr(ac.z, ac.z, 30u);
            let r2 = mul_shr(radius_domain, radius_domain, 30u);
            if u32(abs(i32(len2) - i32(r2))) >= (radius_domain >> (30u - s)) { continue; }
        }
        // Squared horizontal distance in Q28 lattice cells from Q(19 + e)
        // offsets, exact for coarse lattices (`crater_octave`).
        let e = select(0u, s - 19u, s >= 19u);
        var d = centre - p;
        if s < 19u { d = d << vec3<u32>(19u - s); }
        if max(max(abs(d.x), abs(d.y)), abs(d.z)) >= (1 << (19u + e)) { continue; }
        let along = mul_shr_signed(d.x, up.x, 20u + e) + mul_shr_signed(d.y, up.y, 20u + e) + mul_shr_signed(d.z, up.z, 20u + e);
        let ad = vec3<u32>(abs(d));
        let len2 = mul_shr(ad.x, ad.x, 10u + 2u * e) + mul_shr(ad.y, ad.y, 10u + 2u * e) + mul_shr(ad.z, ad.z, 10u + 2u * e);
        let aa = mul_shr(u32(abs(along)), u32(abs(along)), 30u);
        let r2 = select(0u, len2 - aa, len2 > aa);
        let size = 36045 + i32(((a >> 16u) * 29491u) >> 16u);
        let radius = max(mul16(LANDFORM_CRATER_RADIUS, size), 1);
        let rad2 = max(mul_shr(u32(radius), u32(radius), 10u), 1u);
        if r2 >= 4u * rad2 { continue; }
        let x2 = i32(landform_squared_ratio(r2, rad2));
        let depth = scale_q16(size, o.amplitude);
        let rim = scale_q16(layer.a, depth);
        let bowl = mul_fine(x2, depth + rim) - depth;
        let t = (LANDFORM_REACH - x2) / 3;
        let ejecta_height = mul_fine(mul_fine(mul_fine(t, t), t), rim);
        height += landform_smooth_min(bowl, ejecta_height, rim / 4);
        if (hash3(cell.x, cell.y, cell.z, o.seed ^ 0x1B873593u) & 0xffffu) < u32(layer.b) {
            ejecta = max(ejecta, 255u - u32((x2 >> 16u) * 255 / (LANDFORM_REACH >> 16u)));
        }
    }
    return vec2<i32>(height, i32(ejecta));
}

fn landform_noise(p: vec3<i32>, o: LandformOctave, gradient: bool) -> vec4<i32> {
    if gradient { return noise_fine_grad(p, o.shift, o.seed); }
    return vec4<i32>(noise_fine(p, o.shift, o.seed), 0, 0, 0);
}

// One ridge octave (noise `nd`) into layer `l`'s chain (`height_parts`),
// weighted by `gain`; `tracked` carries gradients.
fn landform_ridge(l: u32, o: LandformOctave, nd: vec4<i32>, tracked: bool, gain: i32) {
    let n = nd.x;
    let r = clamp(FINE_ONE - abs(n), 0, FINE_ONE - 1);
    let rr = mul_fine(r, r);
    let v = mul_fine(rr, lf_weight[l]);
    if tracked {
        // The crest's sign flip is softened over |n| < 1/4.
        let steepest = vec3<i32>(LANDFORM_RIDGE_STEEPEST >> (max(LANDFORM_GRAD_SHIFT, o.shift) - o.shift));
        let d = clamp(nd.yzw, -steepest, steepest);
        let dr = mul_fine3(landform_per_span3(-d, o.shift), clamp(n * 4, -FINE_ONE, FINE_ONE));
        let sum = mul_fine3(mul_fine3(dr, r) * 2, lf_weight[l]) + mul_fine3(lf_dweight[l], rr);
        let dv = clamp(sum, vec3<i32>(-LANDFORM_RIDGE_STEEPEST), vec3<i32>(LANDFORM_RIDGE_STEEPEST));
        lf_dweight[l] = mul_fine3(dv * 2, soft_inside(v * 2, FINE_ONE / 4, FINE_ONE - 1));
        lf_dvalue[l] += mul_fine3(dv, o.amplitude);
    }
    lf_weight[l] = clamp(v * 2, FINE_ONE / 4, FINE_ONE - 1);
    if gain == FINE_ONE {
        lf_value[l] += mul_fine(o.amplitude, v);
    } else {
        lf_value[l] += mul_fine(mul_fine(o.amplitude, v), gain);
    }
}

// ---- Two-rate field (`landform::MACRO_GAP`, docs/two-rate-field.md) ----
// Octaves MACRO_GAP shifts or more above a column's level (erosion and
// craters excepted) are evaluated at nodes (the columns of the level whose
// indices are multiples of 16) and interpolated; a column evaluates the
// finer ones. The engine places and interpolates the nodes
// (`terrain_node`, `generation_node_word`). A node's words
// (`landform::Node`): value[8] 0, region[8] 8, dvalue[8] 16 (x3),
// dregion[8] 40 (x3), the macro ridges' noise and gradient[10] 64 (x4),
// the macro warp 104 (x3), its Jacobian rows 107 (3 x3).
const MACRO_GAP: u32 = 15u;
const MACRO_RIDGES: u32 = 10u;
const TERRAIN_NODE_WORDS: u32 = 116u;
// The node being evaluated (`terrain_node`).
var<private> lf_macro: array<i32, 116>;

fn landform_macro_class(o: LandformOctave, level: u32) -> bool {
    let kind = o.kind & 0xffu;
    return o.shift >= level + MACRO_GAP && kind != LF_EROSION && kind != LF_CRATER && kind != LF_DUNE;
}

// Per-level column programs (`landform::LandformPlan`, `OP_*`, `NODE_*`).
const PLAN_LEVELS: u32 = 32u;
const OP_INDEX: u32 = 63u;
const OP_MACRO: u32 = 64u;
const OP_DISPLAY: u32 = 128u;
const OP_DISPLAY_ONLY: u32 = 256u;
const OP_REGION_DONE: u32 = 512u;
const OP_RANK_SHIFT: u32 = 10u;
const OP_STEER: u32 = 16384u;
const NODE_REGION_SHIFT: u32 = 8u;
const NODE_DVALUE_SHIFT: u32 = 16u;
const NODE_WARP: u32 = 0x1000000u;
const NODE_ANY: u32 = 0x80000000u;

// `level`'s first op and op count.
fn landform_plan_list(level: u32) -> vec2<u32> {
    let l = min(level, PLAN_LEVELS - 1u);
    let e = terrain.plan_lists[l >> 2u][l & 3u];
    return vec2<u32>(e & 0xffffu, e >> 16u);
}

// The node words `level`'s columns read (0: no nodes).
fn landform_plan_nodes(level: u32) -> u32 {
    let l = min(level, PLAN_LEVELS - 1u);
    return terrain.plan_nodes[l >> 2u][l & 3u];
}

fn landform_plan_op(n: u32) -> u32 {
    return (terrain.plan_ops[n >> 3u][(n >> 1u) & 3u] >> ((n & 1u) * 16u)) & 0xffffu;
}

// Whether any octave of `level` is a macro one (`landform::has_macro`).
fn landform_has_macro(level: u32) -> bool {
    return (landform_plan_nodes(level) & NODE_ANY) != 0u;
}

fn landform_macro_add3(slot: u32, v: vec3<i32>) {
    lf_macro[slot] += v.x;
    lf_macro[slot + 1u] += v.y;
    lf_macro[slot + 2u] += v.z;
}

// A column's interpolated node words `slot..slot + 3`.
fn landform_macro3(slot: u32) -> vec3<i32> {
    return vec3<i32>(generation_node_word(slot), generation_node_word(slot + 1u), generation_node_word(slot + 2u));
}

// The node at domain point `node` of `level` into `lf_macro`
// (`landform::macro_node`): the whole warp places the octaves, its macro
// octaves' part is carried.
fn landform_macro_node(node: vec3<i32>, level: u32, erosion: bool) {
    for (var slot = 0u; slot < TERRAIN_NODE_WORDS; slot++) { lf_macro[slot] = 0; }
    var warp = vec3<i32>(0);
    let warps = min(u32(max(terrain.stack.w, 0)), LANDFORM_WARP);
    for (var index = 0u; index < warps; index++) {
        let o = terrain.octaves[index];
        let nd = landform_noise(node, o, erosion);
        let n = mul_fine(o.amplitude, nd.x);
        let axis = min(o.kind - LF_WARP, 2u);
        warp[axis] += n;
        if o.shift >= level + MACRO_GAP {
            lf_macro[104u + axis] += n;
            if erosion {
                let m = mul_fine3(nd.yzw, o.amplitude);
                var jac = vec3<i32>(0);
                if o.shift <= 24u { jac = m << vec3<u32>(24u - o.shift); } else { jac = m >> vec3<u32>(o.shift - 24u); }
                landform_macro_add3(107u + axis * 3u, jac);
            }
        }
    }
    let q = node + warp;
    var ridges = 0u;
    let count = min(u32(max(terrain.header.x, 0)), 64u);
    for (var index = LANDFORM_WARP; index < count; index++) {
        let o = terrain.octaves[index];
        if !landform_resolved(o, level) || !landform_macro_class(o, level) { continue; }
        let l = (o.kind >> 8u) & 7u;
        let kind = o.kind & 0xffu;
        if kind <= LF_REGION {
            let nd = landform_noise(q, o, erosion);
            let v = mul_fine(nd.x, o.amplitude << 8u);
            let dv = mul_fine3(landform_per_span3(nd.yzw, o.shift), o.amplitude << 8u);
            if kind == LF_CONTINENT {
                lf_macro[l] += v;
                landform_macro_add3(16u + l * 3u, dv);
            } else {
                lf_macro[8u + l] += v;
                landform_macro_add3(40u + l * 3u, dv);
            }
        } else if kind == LF_RIDGE {
            if ridges < MACRO_RIDGES {
                let nd = landform_noise(q, o, erosion);
                let at = 64u + ridges * 4u;
                lf_macro[at] = nd.x;
                lf_macro[at + 1u] = nd.y;
                lf_macro[at + 2u] = nd.z;
                lf_macro[at + 3u] = nd.w;
            }
            ridges += 1u;
        } else if kind == LF_HILLS {
            lf_macro[l] += mul_fine(o.amplitude, noise_fine(q, o.shift, o.seed));
        } else if kind == LF_BASIN {
            lf_macro[l] += noise_fine(node, o.shift, o.seed);
        } else {
            lf_macro[l] += scale_q16(noise(node, o.shift, o.seed), o.amplitude);
        }
    }
}

// Whether columns of `level` read nodes (`landform::has_macro`).
fn terrain_has_nodes(level: u32) -> bool {
    return landform_has_macro(level);
}

// The node at domain point `p` of `level`; its words by `terrain_node_word`.
fn terrain_node(p: vec3<i32>, level: u32) {
    landform_macro_node(p, level, terrain.materials.z >= i32(level) + 5);
}

fn terrain_node_word(slot: u32) -> i32 {
    return lf_macro[slot];
}

// What the warp adds to a gradient `g` of the warped point, seen from the
// column's: J^T g.
fn landform_unwarp(g: vec3<i32>, jx: vec3<i32>, jy: vec3<i32>, jz: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(
        mul_fine(g.x, jx.x) + mul_fine(g.y, jy.x) + mul_fine(g.z, jz.x),
        mul_fine(g.x, jx.y) + mul_fine(g.y, jy.y) + mul_fine(g.z, jz.y),
        mul_fine(g.x, jx.z) + mul_fine(g.y, jy.z) + mul_fine(g.z, jz.z));
}

// Set while columns are read as caves are dug by them (`TerrainField::still`):
// dunes are level sand.
var<private> terrain_still: bool = false;

// No cave under dunes: they would bury its entrance, and uncover it.
fn terrain_cave_gate(surface: u32, height: i32) -> i32 {
    return select(256, 0, surface == DUNE_SAND);
}

// Height and surface word (`height_parts`). The false mode preserves the
// canonical operation order. Only generation compiles the display
// capability; climate, shade and verify_field stay exact.
//
// Compilers inline every call: each octave reaches one fine-noise site and
// one ridge site, and generation evaluates this once per column
// (`terrain_column_nodes`). Three inlined copies took 22 s to compile.
// The level's program (`landform_plan_list`) runs its ops; levels with
// nodes read the words in use (`landform_plan_nodes`) of the column's
// blend (`generation_node_word`).
fn landform_column(p: vec3<i32>, level: u32, display: bool) -> vec2<i32> {
    // Erosion follows the larger terrain's slope (`height_parts`), where its
    // coarsest octave is resolved (`landform_resolved`).
    let erosion = terrain.materials.z >= i32(level) + 5;
    let nodes = landform_plan_nodes(level);
    var warp = vec3<i32>(0);
    var jx = vec3<i32>(0);
    var jy = vec3<i32>(0);
    var jz = vec3<i32>(0);
    if (nodes & NODE_WARP) != 0u {
        warp = landform_macro3(104u);
        if erosion {
            jx = landform_macro3(107u);
            jy = landform_macro3(110u);
            jz = landform_macro3(113u);
        }
    }
    let warps = min(u32(max(terrain.stack.w, 0)), LANDFORM_WARP);
    for (var index = 0u; index < warps; index++) {
        let o = terrain.octaves[index];
        if nodes != 0u && o.shift >= level + MACRO_GAP { continue; }
        let nd = landform_noise(p, o, erosion);
        let n = mul_fine(o.amplitude, nd.x);
        var jac = vec3<i32>(0);
        if erosion {
            let m = mul_fine3(nd.yzw, o.amplitude);
            if o.shift <= 24u { jac = m << vec3<u32>(24u - o.shift); } else { jac = m >> vec3<u32>(o.shift - 24u); }
        }
        let axis = min(o.kind - LF_WARP, 2u);
        if axis == 0u { warp.x += n; jx += jac; } else if axis == 1u { warp.y += n; jy += jac; } else { warp.z += n; jz += jac; }
    }
    let q = p + warp;
    var up = vec3<i32>(0, 1073741824, 0);
    if terrain.shape.w == 0 { up = unit_q30(p); }
    lf_strength = biome_strengths(p, bitcast<u32>(terrain.header.w));
    // The macro octaves' sums come first; their ridges join the chains in
    // table order below.
    for (var l = 0u; l < 8u; l++) {
        lf_value[l] = 0;
        lf_region[l] = 0;
        lf_weight[l] = FINE_ONE - 1;
        lf_dvalue[l] = vec3<i32>(0);
        lf_dregion[l] = vec3<i32>(0);
        lf_dweight[l] = vec3<i32>(0);
        if ((nodes >> l) & 1u) != 0u { lf_value[l] = generation_node_word(l); }
        if erosion && ((nodes >> (NODE_DVALUE_SHIFT + l)) & 1u) != 0u { lf_dvalue[l] = landform_macro3(16u + l * 3u); }
        if ((nodes >> (NODE_REGION_SHIFT + l)) & 1u) != 0u {
            lf_region[l] = generation_node_word(8u + l);
            if erosion { lf_dregion[l] = landform_macro3(40u + l * 3u); }
        }
    }
    // The ground a Rivers layer wears, and its slope: gullies run down it.
    let worn = terrain.maps[1].z != 0 && landform_layer_count() != 0u && terrain.layers[0].kind == LAYER_RIVERS;
    var ground: ReliefGround;
    if worn { ground = relief_ground(p, level); }
    var eroded = 0;
    var deroded = vec3<i32>(0);
    var ejecta = 0;
    var ridge_gain = FINE_ONE;
    var ridge_row = 0u;
    // Steering reads only continents and mountains (`OP_STEER` ops change
    // them): the erosion octaves between share one.
    var steer = vec3<i32>(0);
    var steered = false;
    // How much sand lies about, the wind, and the dunes' sand so far: its
    // depth (mm), and how much of it smaller dunes may ride on.
    var supply = -1;
    var wind: DuneWind;
    var sand = 0;
    var ridden = NOISE_ONE;
    let plan = landform_plan_list(level);
    for (var n = 0u; n < plan.y; n++) {
        let op = landform_plan_op(plan.x + n);
        let o = terrain.octaves[op & OP_INDEX];
        let l = (o.kind >> 8u) & 7u;
        let kind = o.kind & 0xffu;
        let shown = RIDGE_DISPLAY_GENERATION && display && (op & OP_DISPLAY) != 0u;
        if (op & OP_DISPLAY_ONLY) != 0u && !shown { continue; }
        if (op & OP_STEER) != 0u { steered = false; }
        // A macro ridge's noise comes from the nodes.
        let from_macro = (op & OP_MACRO) != 0u;
        var macro_nd = vec4<i32>(0);
        if from_macro {
            let at = 64u + ((op >> OP_RANK_SHIFT) & 15u) * 4u;
            macro_nd = vec4<i32>(generation_node_word(at), generation_node_word(at + 1u), generation_node_word(at + 2u), generation_node_word(at + 3u));
        }
        // Outside a mountain range (its mask and the mask's slope zero:
        // m <= 0) its ridges change neither the height nor the steering:
        // the layer's value only ever reaches them times the mask.
        if kind == LF_RIDGE && (op & OP_REGION_DONE) != 0u && terrain.layers[l].kind == LAYER_MOUNTAINS && (lf_region[l] - (terrain.layers[l].a << 8u)) * 3 <= 0 { continue; }
        var gain = FINE_ONE;
        var gradient = erosion;
        if shown {
            // Expand B[k](w)=(1-s)*F[k](w)+s*(A[k]*v+B[k+1](next(w))).
            // Repeated lattice shifts may have several partial octaves.
            var partial = ridge_gain;
            if ridge_gain != 0 {
                let support = ridge_display_support(o.shift, level);
                if support != FINE_ONE {
                    let mean_gain = mul_fine(ridge_gain, FINE_ONE - support);
                    lf_value[l] += mul_fine(ridge_suffix_mean(ridge_row, lf_weight[l]), mean_gain);
                    ridge_gain = mul_fine(ridge_gain, support);
                }
                partial = ridge_gain;
            }
            ridge_row += 1u;
            if partial == 0 { continue; }
            // Resolved erosion octaves precede every partial ridge: only
            // fully supported ridges carry gradients.
            gain = ridge_gain;
            gradient = erosion && ridge_gain == FINE_ONE;
        }
        if !steered && erosion && (kind == LF_EROSION || (kind == LF_DUNE && supply < 0)) {
            let gq = landform_steering();
            // (I + J)^T: column j gathers every warp axis' dependence on p_j.
            steer = gq + landform_unwarp(gq, jx, jy, jz) + ground.slope;
            steered = true;
        }
        if kind <= LF_HILLS || kind == LF_BASIN {
            // The octave's one fine-noise evaluation (basins: unwarped), or
            // a macro ridge's from the nodes.
            var nd = macro_nd;
            if !from_macro { nd = landform_noise(select(q, p, kind == LF_BASIN), o, gradient && kind <= LF_RIDGE); }
            if kind == LF_RIDGE {
                landform_ridge(l, o, nd, gradient, gain);
            } else if kind <= LF_REGION {
                let v = mul_fine(nd.x, o.amplitude << 8u);
                let dv = mul_fine3(landform_per_span3(nd.yzw, o.shift), o.amplitude << 8u);
                if kind == LF_CONTINENT { lf_value[l] += v; lf_dvalue[l] += dv; } else { lf_region[l] += v; lf_dregion[l] += dv; }
            } else if kind == LF_HILLS {
                lf_value[l] += mul_fine(o.amplitude, nd.x);
            } else {
                lf_value[l] += nd.x;
            }
        } else if kind == LF_EROSION {
            var e = landform_erosion(terrain.layers[l].a, o, p, steer + deroded, up);
            if sand > 0 {
                let bare = dune_bare(sand);
                e = vec4<i32>(mul_shr_signed(e.x, bare, 16u), mul_shr_signed(e.y, bare, 16u), mul_shr_signed(e.z, bare, 16u), mul_shr_signed(e.w, bare, 16u));
            }
            lf_value[l] += e.x;
            eroded += mul_shr_signed(e.x, lf_strength[l], 8u);
            deroded += e.yzw;
        } else if kind == LF_DUNE {
            let layer = terrain.layers[l];
            if supply < 0 {
                supply = clamp((lf_region[l] - (layer.a << 8u)) * 3, 0, FINE_ONE) >> 8u;
                if supply > 0 && erosion { supply = mul16(supply, dune_on_slope(landform_level_slope(steer, up).w)); }
                if supply > 0 && layer.b < NOISE_ONE { supply = mul16(supply, dune_on_moisture(terrain_climate(p, 0).y, layer.b)); }
                supply = min(mul_shr_signed(supply, lf_strength[l], 8u), NOISE_ONE);
                if supply > 0 { wind = dune_wind(terrain.shape.w != 0, terrain.levels.x, i32(layer.kind >> 16u), up); }
            }
            if supply == 0 { continue; }
            let mean = mul16(supply, DUNE_MEAN);
            var high = mean;
            // A level that shows no waves is sand where most of it is.
            let shown = !terrain_still && terrain.materials.w >= 0
                && o.shift >= level + DUNE_RESOLVED_SHIFT && any(wind.along != vec3<i32>(0));
            if shown {
                high = dune_octave(o.shift, o.seed, p, wind, supply, dune_carried(terrain.materials.w, o.shift, level));
            }
            if shown || supply >= NOISE_ONE / 5 * 2 { sand += scale_q16(mul16(high, ridden), o.amplitude); }
            lf_value[l] += scale_q16(mul16(high - mean, ridden), o.amplitude);
            ridden = min(high * 4, NOISE_ONE);
        } else if kind == LF_CRATER {
            let c = landform_crater(terrain.layers[l], o, p, up);
            lf_value[l] += c.x;
            if lf_strength[l] > 0 { ejecta = max(ejecta, c.y); }
        } else {
            lf_value[l] += scale_q16(mul16(noise(p, o.shift, o.seed), dune_bare(sand)), o.amplitude);
        }
    }
    // Compose the layers in stack order.
    let c = landform_continent().x;
    var lw = landform_land(c);
    // Valley floors and river beds are smooth ground (Q16).
    var calm = 65536;
    var h = 0;
    var basin = 0;
    var river_bed = false;
    var alluvium = false;
    for (var l = 0u; l < landform_layer_count(); l++) {
        let layer = terrain.layers[l];
        var x = 0;
        if layer.kind == LAYER_RIVERS {
            // The ground the rivers wear, which replaces what lies below
            // them in the stack; the masks of the layers above follow it.
            if worn {
                h = ground.height;
                lw = landform_relief_masks(h);
                calm = 65536 - ((ground.ground * 7) >> 3u);
                river_bed = ground.channel;
                alluvium = ground.ground >= 32768;
            }
            continue;
        }
        if layer.kind == LAYER_CONTINENTS {
            x = landform_base(c, layer.a, layer.b);
        } else if layer.kind == LAYER_MOUNTAINS {
            x = mul_fine(lf_value[l], clamp((lf_region[l] - (layer.a << 8u)) * 3, 0, FINE_ONE));
        } else if layer.kind == LAYER_BASINS {
            // Basins flatten what lies below them in the stack by half and
            // sink it by their depth.
            var m = landform_masked(layer.mask, clamp((lf_value[l] - layer.b) * 4, 0, FINE_ONE), lw);
            m = min(mul_shr_signed(m, lf_strength[l], 8u), FINE_ONE);
            basin = max(basin, m);
            h = mul_fine(h, FINE_ONE - m / 2) - mul_fine(layer.a, m);
            continue;
        } else if layer.kind == LAYER_PLATEAU {
            x = layer.a;
        } else if (layer.kind & 0xffffu) == LAYER_DUNES {
            sand = landform_masked(layer.mask, mul_shr_signed(sand, calm, 16u), lw);
            h += landform_masked(layer.mask, mul_shr_signed(lf_value[l], calm, 16u), lw);
            continue;
        } else if (layer.kind & 0xffffu) == LAYER_CLIFFS {
            // Escarpments: inside their regions, terraces of what lies below
            // them in the stack.
            let m = landform_masked(layer.mask, clamp((lf_value[l] - layer.b) * 4, 0, FINE_ONE), lw);
            h += mul_fine(landform_terrace(h, layer.a, i32(layer.kind >> 16u)) - h, min(mul_shr_signed(m, lf_strength[l], 8u), FINE_ONE));
            continue;
        } else if layer.kind >= LAYER_HILLS && layer.kind <= LAYER_CRATERS {
            x = lf_value[l];
            if layer.kind != LAYER_HILLS && layer.kind != LAYER_CRATERS { x = mul_shr_signed(x, calm, 16u); }
        }
        h += landform_masked(layer.mask, mul_shr_signed(x, lf_strength[l], 8u), lw);
    }
    var surface = 0;
    if (terrain.style.x == 0 || terrain.style.x == 3) && river_bed {
        surface = i32(RIVER_BED);
    } else if (terrain.style.x == 0 || terrain.style.x == 3) && sand >= DUNE_COVERED {
        surface = i32(DUNE_SAND);
    } else if (terrain.style.x == 0 || terrain.style.x == 3) && alluvium {
        surface = i32(ALLUVIUM);
    } else if terrain.style.x == 0 || terrain.style.x == 3 {
        surface = clamp(eroded * 126 / max(terrain.stack.y, 1), -126, 126) & 0xff;
    } else if terrain.style.x == 1 {
        surface = (ejecta >> 1u) | (select(0, 1, basin >= FINE_ONE / 2) << 7u);
    }
    return vec2<i32>(h, surface);
}

// Height and surface word of the column at `p` (`landform::column_parts`;
// `display`: its coarse ridges keep their envelope).
fn terrain_column_nodes(p: vec3<i32>, level: u32, display: bool) -> vec2<i32> {
    return landform_column(p, level, display && terrain.shape.z != 0);
}

// Snowline (mm) where the sea-level temperature is `t0` (`landform::snowline`).
fn landform_snowline(t0: i32) -> i32 {
    let snow = terrain.maps[3].x;
    let per = terrain.maps[3].y;
    if per == 0 { return select(-1073741824, 1073741823, t0 > snow); }
    return clamp(t0 - snow, -8192, 8192) * per;
}

// The Earthlike snowline's spread by moisture and its rock band (`landform::SNOW_*`).
const SNOW_WET: i32 = 750000;
const SNOW_BAND: i32 = 500000;
const SHORE: i32 = 1400;
const SILT: i32 = -40000;

// Strata altitude (mm): layers undulate +-8 m over ~100 m, so cuts through
// them never show flat rings (`strata` in landform.rs).
fn landform_strata(p: vec3<i32>, altitude: i32) -> i32 {
    return altitude + scale_q16(noise(p, 13u, bitcast<u32>(terrain.header.w) ^ 0x9B05688Cu), 8000);
}

// Material of a solid ground cell by material style (`ground_material`).
fn ground_material(p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> u32 {
    return column_ground_material(ground_rules(surface, top_height, slope), p, surface, top_height, depth, slope, layer);
}

// What `ground_material` reads of a column alone (its surface word, top
// height and slope), for its cells to share: the rules style's rules whose
// height, slope and erosion tests pass (bit by rule; 0 in other styles).
fn ground_rules(surface: u32, top_height: i32, slope: i32) -> u32 {
    if terrain.style.x != 3 { return 0u; }
    // A river bed counts as the deepest gully.
    let river = surface == RIVER_BED;
    let dune = surface == DUNE_SAND;
    // Sediment is no gully, and neither is a dune.
    let erosion = select(max(i32(surface << 24u) >> 24u, -126), 0, surface == ALLUVIUM || dune);
    let count = min(u32(max(terrain.materials.x, 0)), 16u);
    var rules = 0u;
    for (var index = 0u; index < count; index++) {
        let height_slope = terrain.rules[index].height_slope;
        let bands = terrain.rules[index].surface_bands.xy;
        if top_height < height_slope.x || top_height > height_slope.y || slope < height_slope.z || slope > height_slope.w || erosion < bands.x || erosion > bands.y { continue; }
        let mode = terrain.rules[index].climate.z;
        if (mode == 1 && !river) || (mode == 2 && river) { continue; }
        let on_dunes = terrain.rules[index].climate.w;
        if (on_dunes == 1 && !dune) || (on_dunes == 2 && dune) { continue; }
        rules |= 1u << index;
    }
    return rules;
}

// `ground_material` of a cell of a column whose `ground_rules` are `rules`.
fn column_ground_material(rules: u32, p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> u32 {
    if terrain.biomes.head.x > 0 {
        let own = biome_material(p, surface, top_height, depth, slope, layer);
        if own.x != 0u { return own.y; }
    }
    if terrain.style.x == 1 { return lunar_material(p, surface, depth, slope, layer); }
    if terrain.style.x == 3 { return rules_material(rules, p, depth, layer); }
    if terrain.style.x == 2 {
        if depth == 0 { return u32(terrain.style.y); }
        if depth <= terrain.header.z { return u32(terrain.style.z); }
        return u32(terrain.style.w);
    }
    return earthlike_material(p, surface, top_height, depth, slope, layer);
}

// The first rule whose conditions hold, else the fallback (`rules_material`):
// of the column's `rules` (`ground_rules`: its height, slope and erosion
// tests passed), those whose cell tests pass.
fn rules_material(rules: u32, p: vec3<i32>, depth: i32, layer: i32) -> u32 {
    let altitude = layer * terrain.header.y;
    let seed = bitcast<u32>(terrain.header.w);
    // The climate once a rule reaches it (most fail on depth first); each
    // rule's words as its tests read them.
    var climate = vec2<i32>(0);
    var climate_known = false;
    var left = rules;
    while left != 0u {
        let index = firstTrailingBit(left);
        left &= left - 1u;
        let depth_moisture = terrain.rules[index].depth_moisture;
        if depth < depth_moisture.x || depth > depth_moisture.y { continue; }
        if !climate_known {
            climate = terrain_climate(p, altitude);
            climate_known = true;
        }
        if climate.y < depth_moisture.z || climate.y > depth_moisture.w { continue; }
        let temperature = terrain.rules[index].climate.xy;
        if climate.x < temperature.x || climate.x > temperature.y { continue; }
        let bands = terrain.rules[index].surface_bands;
        let salt = index * 0x9E3779B9u;
        if bands.z > 0 && (div_floor(landform_strata(p, altitude), bands.z) & 1) != bands.w { continue; }
        let head = terrain.rules[index].head;
        if head.z > 0 && noise(p, u32(head.z), seed ^ 0x68E31DA4u ^ salt) <= head.w { continue; }
        if head.y > 0 {
            if i32(hash3(p.x, p.y, p.z ^ (layer * 0x9e37), 0x5f356495u ^ salt) & 255u) >= head.y { continue; }
            return u32(head.x) | select(0u, M_SPECK, depth == 0);
        }
        return u32(head.x);
    }
    return u32(terrain.materials.y);
}

// Lunar materials (`lunar_material`).
fn lunar_material(p: vec3<i32>, surface: u32, depth: i32, slope: i32, layer: i32) -> u32 {
    let ejecta = (surface & 0x7fu) << 1u;
    let mare = (surface & 0x80u) != 0u;
    let h = hash3(p.x, p.y, p.z ^ (layer * 0x9e37), 0x2545F491u);
    if depth == 0 {
        if slope >= 12 || (slope >= 6 && (h & 3u) == 0u) { return M_BOULDER; }
        if ejecta > (h & 0xffu) { return M_EJECTA; }
        return select(M_REGOLITH, M_MARE, mare);
    }
    if depth < terrain.header.z { return select(M_REGOLITH, M_MARE, mare); }
    return select(M_ANORTHOSITE, M_BASALT, mare);
}

const ARID: i32 = FINE_ONE / 100 * 18;
const DRY: i32 = FINE_ONE / 100 * 27;

// How much a slope bares rock (`exposure`).
fn landform_exposure(slope: i32, ground_wet: i32) -> i32 {
    let bare = select(0, NOISE_ONE / 6, ground_wet < DRY);
    return min(clamp(slope - 2, 0, 8) * (NOISE_ONE / 6 + bare / 4) + bare, NOISE_ONE * 3 / 2);
}

// Earthlike materials (`earthlike_material`).
fn earthlike_material(p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> u32 {
    let dirt = terrain.header.z;
    let seed = bitcast<u32>(terrain.header.w);
    let steep = slope >= terrain.shape.y;
    let climate = terrain_climate(p, 0);
    let wet = climate.y << 8u;
    // Hash every domain axis: on a face one of them is nearly constant.
    let h = hash3(p.x, p.y, p.z ^ (layer * 0x9e37), 0x2545F491u);
    let altitude = layer * terrain.header.y;
    if surface == RIVER_BED && depth < dirt * 2 {
        // River beds: gravel and sand over silt.
        if depth == 0 && (h & 3u) == 0u { return M_SAND; }
        return select(M_CLAY, M_GRAVEL, depth < dirt);
    }
    // Patches of ~1.6 km and ~200 m.
    let broad = noise(p, 17u, seed ^ 0x3C6EF372u);
    let patch_noise = noise(p, 14u, seed ^ 0x5F356495u);
    let washed = terrain.levels.w > -2147483647 && top_height < terrain.levels.w + scale_q16(patch_noise, SHORE);
    if washed && slope < 5 && depth < dirt * 3 {
        // Shores and the sea's floor: sand and shingle, silt in the deep.
        // Shingle ends in tongues and strewn cells.
        if patch_noise > NOISE_ONE / 8 {
            let tongues = noise(p, 11u, seed ^ 0x510E527Fu) / 3 + noise(p, 8u, seed ^ 0x9B05688Cu) / 5;
            let strewn = (i32((h >> 8u) & 0xffu) - 128) * (NOISE_ONE / 1024);
            if patch_noise + tongues + strewn > NOISE_ONE * 3 / 8 { return M_GRAVEL; }
        }
        return select(M_CLAY, M_SAND, top_height > SILT);
    }
    let alluvium = surface == ALLUVIUM;
    let dune = surface == DUNE_SAND;
    // Cells mingle over a hundred metres where one cover gives way to
    // another.
    let mingle = (i32((h >> 8u) & 0xffu) - 128) * (FINE_ONE / 8192);
    let ground_wet = wet + 14 * broad + 14 * patch_noise + mingle + select(0, FINE_ONE / 12, alluvium);
    let arid = ground_wet < ARID;
    // A wandering snowline (the climate's) over a rock band.
    let snowline = landform_snowline(climate.x) + mul_fine(SNOW_WET, wet - FINE_ONE / 2) + scale_q16(broad, SNOW_BAND);
    // Alpine weight: 0 below the rockline, NOISE_ONE at the snowline.
    let rockline = snowline - SNOW_BAND;
    let band = SNOW_BAND;
    let alpine = (clamp(top_height - rockline, 0, band) / 256) * NOISE_ONE / (band / 256);
    // Rock patches (~50 m and ~6 m octaves), also breaking up snow edges.
    // Noise is clamped to +-NOISE_ONE, so below the rockline on gentler slopes no
    // outcrop can reach the rock fringe: skip it (same result).
    var outcrop = -NOISE_ONE;
    if alpine > 0 || slope >= 3 {
        outcrop = noise(p, 12u, seed ^ 0x1B56C4E9u) + noise(p, 9u, seed ^ 0x6A09E667u) / 3;
    }
    // Snow does not hold on faces steeper than ~37 degrees: rock streaks the snowfields.
    if top_height > snowline && depth < dirt && slope + outcrop / 8192 < 6 { return M_SNOW; }
    if dune && depth < dirt * 4 { return M_SAND; }
    // Rock shows through the soil in the outcrop patches, which grow up the
    // alpine band below the snowline and with the slope (sooner where little
    // grows), and on the ribs between gullies; sediment fills their floors
    // and the valleys'.
    let gully = select(i32(surface << 24u) >> 24u, 0, alluvium || dune);
    var exposed = outcrop + 2 * alpine - NOISE_ONE + landform_exposure(slope, ground_wet);
    if slope >= 2 { exposed += gully * (NOISE_ONE / 256); }
    // The sea strips what is too steep for its sand down to the rock.
    if washed { exposed = max(exposed, 1); }
    if steep || depth >= dirt * 3 || (exposed > 0 && depth < dirt) {
        // Dry lowlands stand on banded sandstone in some provinces.
        if alpine == 0 && wet + 14 * broad < DRY && noise(p, 23u, seed ^ 0x7F4A7C15u) > 0 {
            let bed = div_floor(landform_strata(p, altitude), 3500);
            return select(M_SANDSTONE, M_CLAY, (hash3(bed, 0, 0, seed) & 7u) < 2u);
        }
        if depth >= dirt * 3 {
            return select(M_DARK_STONE, M_STONE, (div_floor(landform_strata(p, altitude), 12000) & 1) == 0);
        }
        if depth < 1 && (h & 7u) == 0u { return M_DIRT; }
        // Darker faces, fresh or wet, in patches like the outcrops'.
        return select(M_STONE, M_DARK_STONE, patch_noise + outcrop / 2 < -NOISE_ONE / 8);
    }
    if depth == 0 {
        if exposed > -NOISE_ONE / 16 || (gully < -64 && slope >= 3) { return M_GRAVEL; }
        if exposed > -NOISE_ONE / 8 { return M_DIRT; }
        // Dunes and pans of sand, desert pavement on slopes and between.
        if arid { return select(M_SAND, M_GRAVEL, slope >= 3 || patch_noise + i32((h >> 16u) & 0x3fffu) > NOISE_ONE * 3 / 8); }
        return select(M_GRASS, M_DRY_GRASS, ground_wet < DRY);
    }
    if depth < dirt { return select(M_DIRT, M_SAND, arid && slope < 3); }
    if alluvium { return M_CLAY; }
    return select(M_DIRT, M_GRAVEL, (h & 3u) == 0u);
}
