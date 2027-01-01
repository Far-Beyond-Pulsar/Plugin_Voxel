// The terrain's biomes; mirror of src/biomes.rs.
const BIOME_UNIT: i32 = 4096; // climate units in the whole range of moisture
const BIOME_FULL: i32 = 256; // a layer strength of 1
const BIOME_RULES: u32 = 4u;
const BIOME_RULE_SALT: u32 = 16u; // past `landform::RULES`

struct PackedBiome { place: vec4<i32>, strengths: array<vec4<i32>, 2> }
struct BiomeTable {
    head: vec4<i32>, // count, material blend, shape blend, border noise
    noise: vec4<i32>, // lattice shifts: the border noise's, the patches'
    biomes: array<PackedBiome, 32>,
    rules: array<MaterialRule, 128>,
}

var<private> biome_share: array<i32, 32>;

fn biome_count() -> u32 { return min(u32(max(terrain.biomes.head.x, 0)), 32u); }

fn biome_isqrt(v: u32) -> u32 {
    var rest = v;
    var root = 0u;
    var bit = 1u << 30u;
    while bit != 0u {
        if rest >= root + bit {
            rest -= root + bit;
            root = (root >> 1u) + bit;
        } else {
            root >>= 1u;
        }
        bit >>= 2u;
    }
    return root;
}

// Each biome's share at `p`, blended over `blend`, into `biome_share`, and
// their sum (`BiomeConstants::shares`).
fn biome_shares(p: vec3<i32>, seed: u32, blend: i32) -> i32 {
    let climate = terrain_climate(p, 0);
    let shift = u32(terrain.biomes.noise.x);
    let amplitude = terrain.biomes.head.w;
    let u = (climate.y >> 4u) + scale_q16(noise(p, shift, seed ^ 0x8F1BBCDCu), amplitude);
    let v = ((climate.x * 41) >> 6u) + scale_q16(noise(p, shift, seed ^ 0xCA62C1D6u), amplitude);
    let count = biome_count();
    var nearest = 0x7fffffff;
    for (var b = 0u; b < count; b++) {
        let place = terrain.biomes.biomes[b].place.xy;
        let d = clamp(vec2<i32>(u, v) - place, vec2<i32>(-4 * BIOME_UNIT), vec2<i32>(4 * BIOME_UNIT));
        biome_share[b] = i32(biome_isqrt(u32(d.x * d.x + d.y * d.y)));
        nearest = min(nearest, biome_share[b]);
    }
    var total = 0;
    for (var b = 0u; b < count; b++) {
        biome_share[b] = max(blend - (biome_share[b] - nearest), 0);
        total += biome_share[b];
    }
    return max(total, 1);
}

// How strong each layer of the compiled stack is at `p` (Q8).
fn biome_strengths(p: vec3<i32>, seed: u32) -> array<i32, 8> {
    var out: array<i32, 8>;
    let count = biome_count();
    if count == 0u {
        for (var l = 0u; l < 8u; l++) { out[l] = BIOME_FULL; }
        return out;
    }
    let total = biome_shares(p, seed, terrain.biomes.head.z);
    for (var b = 0u; b < count; b++) {
        let share = biome_share[b];
        if share == 0 { continue; }
        for (var l = 0u; l < 8u; l++) { out[l] += share * terrain.biomes.biomes[b].strengths[l >> 2u][l & 3u]; }
    }
    for (var l = 0u; l < 8u; l++) { out[l] /= total; }
    return out;
}

// Whether biome rule `index` holds at the cell, and its material
// (`landform::rule_material`).
fn biome_rule(index: u32, p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> vec2<u32> {
    let none = vec2<u32>(0u);
    let height_slope = terrain.biomes.rules[index].height_slope;
    if top_height < height_slope.x || top_height > height_slope.y || slope < height_slope.z || slope > height_slope.w { return none; }
    let depth_moisture = terrain.biomes.rules[index].depth_moisture;
    if depth < depth_moisture.x || depth > depth_moisture.y { return none; }
    let river = surface == RIVER_BED;
    let dune = surface == DUNE_SAND;
    let erosion = select(max(i32(surface << 24u) >> 24u, -126), 0, surface == ALLUVIUM || dune);
    let bands = terrain.biomes.rules[index].surface_bands;
    if erosion < bands.x || erosion > bands.y { return none; }
    let tail = terrain.biomes.rules[index].climate;
    if (tail.z == 1 && !river) || (tail.z == 2 && river) || (tail.w == 1 && !dune) || (tail.w == 2 && dune) { return none; }
    let altitude = layer * terrain.header.y;
    let climate = terrain_climate(p, altitude);
    if climate.y < depth_moisture.z || climate.y > depth_moisture.w || climate.x < tail.x || climate.x > tail.y { return none; }
    let seed = bitcast<u32>(terrain.header.w);
    let salt = (index + BIOME_RULE_SALT) * 0x9E3779B9u;
    if bands.z > 0 && (div_floor(landform_strata(p, altitude), bands.z) & 1) != bands.w { return none; }
    let head = terrain.biomes.rules[index].head;
    if head.z > 0 && noise(p, u32(head.z), seed ^ 0x68E31DA4u ^ salt) <= head.w { return none; }
    if head.y > 0 {
        if i32(hash3(p.x, p.y, p.z ^ (layer * 0x9e37), 0x5f356495u ^ salt) & 255u) >= head.y { return none; }
        return vec2<u32>(1u, u32(head.x) | select(0u, M_SPECK, depth == 0));
    }
    return vec2<u32>(1u, u32(head.x));
}

// The biome whose ground the cell at `p` takes where they mingle, or the
// count for none (`BiomeConstants::patch`).
fn biome_patch(total: i32, p: vec3<i32>, seed: u32) -> u32 {
    let count = biome_count();
    for (var b = 0u; b < count; b++) {
        if biome_share[b] == total { return b; }
    }
    let shift = u32(terrain.biomes.noise.y);
    let grain = i32(hash3(p.x, p.y, p.z, seed ^ 0x8ED1B54Au) & 4095u) - 2048;
    var best = count;
    var most = -1;
    for (var b = 0u; b < count; b++) {
        let share = biome_share[b];
        if share == 0 { continue; }
        let own = seed ^ ((b + 1u) * 0x9E3779B9u);
        let wide = noise(p, shift, own);
        let fine = noise(p, shift - 2u, own ^ 0x68E31DA4u) / 2;
        let speck = select(-grain, grain, (b & 1u) == 0u);
        let weight = clamp(65536 + 2 * (wide + fine) + speck, 4096, 131072) >> 8u;
        let score = share * weight;
        if score > most {
            most = score;
            best = b;
        }
    }
    return best;
}

// The material the biome of the cell at `p` gives it (`.x` 1), if one of its
// rules holds; where biomes blend, each cell takes one by its share
// (`BiomeConstants::material`).
fn biome_material(p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> vec2<u32> {
    let count = biome_count();
    let seed = bitcast<u32>(terrain.header.w);
    let total = biome_shares(p, seed, terrain.biomes.head.y);
    let biome = biome_patch(total, p, seed);
    if biome >= count { return vec2<u32>(0u); }
    let style = terrain.style.x;
    let word = select(0u, surface, style == 0 || style == 3);
    let rules = min(u32(max(terrain.biomes.biomes[biome].place.z, 0)), BIOME_RULES);
    for (var r = 0u; r < rules; r++) {
        let out = biome_rule(biome * BIOME_RULES + r, p, word, top_height, depth, slope, layer);
        if out.x != 0u { return out; }
    }
    return vec2<u32>(0u);
}
