// A chunk's tree: 64^3 cells as a root of 4^3 mid nodes of 16^3 cells, their
// 4^3 leaves of 4^3 cells, a leaf's cells a 64-bit mask. The storage it lies
// in, the walk of a ray through it, and what is stored of a cell. The terrain
// (`chunk_draw.wgsl`, written by `chunk_generate.wgsl`) and the free bodies
// (`bodies.wgsl`, written by `bodies::storage`) are both chunks of it.

struct ChunkMeta {
    root_occ: vec2<u32>,
    root_full: vec2<u32>,
    z: vec2<i32>,
    leaves: u32,
    pages: u32,
    // A plane over every solid cell: z = top.z + top.x x + top.y y.
    top: vec4<f32>,
}

@group(0) @binding(2) var<storage, read> chunk_meta: array<ChunkMeta>;
@group(0) @binding(3) var<storage, read> mids: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> mid_leaves: array<u32>;
@group(0) @binding(5) var<storage, read> leaves: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> leaf_materials: array<u32>;
// Each slot's leaf pages (`LEAF_PAGES`, `chunk_generate.wgsl`): a chunk's
// leaves in mid order, 64 to a page.
@group(0) @binding(14) var<storage, read> leaf_pages: array<u32>;
// Each stored leaf's ground normal (`chunk_build_main`): two slope bytes
// (x | y << 8, by angle), 0 where none.
@group(0) @binding(15) var<storage, read> leaf_normals: array<u32>;
// Each leaf page's two detail pages (NONE: none), 1024 words a page. A block
// world's first holds per-voxel materials where edits set them
// (`chunk_generate.wgsl`), 16 words a leaf by its place in the page, word
// x + 4 y its column's cells (byte z); 0: the leaf's pair decides. A smooth
// world's hold its leaves' samples (`smooth_words`).
@group(0) @binding(16) var<storage, read> detail_pages: array<u32>;
@group(0) @binding(17) var<storage, read> detail_cells: array<u32>;
@group(0) @binding(18) var<storage, read> slot_details: array<u32>;
@group(0) @binding(8) var<storage, read> mid_materials: array<u32>;
const LEAF_PAGES: u32 = 64u;

// No slot, leaf, page or entry.
const NONE: u32 = 0xffffffffu;

// Leaf `index` of chunk `slot` (in its mids' order) in the leaf storage.
fn leaf_at_page(slot: u32, index: u32) -> u32 {
    return (leaf_pages[slot * LEAF_PAGES + (index >> 6u)] << 6u) | (index & 63u);
}

fn bit64(m: vec2<u32>, b: u32) -> bool {
    return ((select(m.x, m.y, b >= 32u) >> (b & 31u)) & 1u) != 0u;
}

fn rank64(m: vec2<u32>, b: u32) -> u32 {
    if b < 32u { return countOneBits(m.x & ((1u << b) - 1u)); }
    return countOneBits(m.x) + countOneBits(m.y & ((1u << (b - 32u)) - 1u));
}

// How much further than one child the space about child `at` (0 to 3 an axis),
// which is empty, is: 2 where the 2x2x2 children it is one of all are.
fn empty_run(occ: vec2<u32>, at: vec3<i32>) -> i32 {
    let corner = vec3<u32>(at) & vec3<u32>(2u);
    let word = select(occ.x, occ.y, corner.z != 0u);
    return select(1, 2, ((word >> (corner.x + (corner.y << 2u))) & 0x00330033u) == 0u);
}

struct Hit {
    t: f32,
    cell: vec3<i32>,
    axis: u32,
    hit: bool,
    // The hit cell's material pair (`shown_material` picks one).
    material: u32,
    // Whether the ray moved up the axis it entered by.
    positive: bool,
}

// Whether cell `c` of chunk `slot` is solid (outside the chunk: no).
fn solid_at(slot: u32, c: vec3<i32>) -> bool {
    if any(c < vec3<i32>(0)) || any(c > vec3<i32>(63)) { return false; }
    let root = chunk_meta[slot];
    let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
    if !bit64(root.root_occ, m) { return false; }
    if bit64(root.root_full, m) { return true; }
    let node = mids[slot * 64u + m];
    let l = u32(((c.x >> 2u) & 3) + (((c.y >> 2u) & 3) << 2u) + (((c.z >> 2u) & 3) << 4u));
    if !bit64(node.xy, l) { return false; }
    if bit64(node.zw, l) { return true; }
    let index = mid_leaves[slot * 64u + m] + rank64(node.xy & ~node.zw, l);
    return bit64(leaves[leaf_at_page(slot, index)], u32((c.x & 3) + ((c.y & 3) << 2u) + ((c.z & 3) << 4u)));
}

// The leaf storage index of the stored leaf holding cell `c` of chunk
// `slot` (NONE: the leaf is empty, full or past the chunk).
fn stored_leaf(slot: u32, c: vec3<i32>) -> u32 {
    if any(c < vec3<i32>(0)) || any(c > vec3<i32>(63)) { return NONE; }
    let root = chunk_meta[slot];
    let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
    if !bit64(root.root_occ, m) || bit64(root.root_full, m) { return NONE; }
    let node = mids[slot * 64u + m];
    let l = u32(((c.x >> 2u) & 3) + (((c.y >> 2u) & 3) << 2u) + (((c.z >> 2u) & 3) << 4u));
    if !bit64(node.xy, l) || bit64(node.zw, l) { return NONE; }
    return leaf_at_page(slot, mid_leaves[slot * 64u + m] + rank64(node.xy & ~node.zw, l));
}

// The material pair of stored leaf `index`.
fn leaf_pair(index: u32) -> u32 {
    return (leaf_materials[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
}

// Cell `c`'s own material where edits set it (`detail_pages`), else 0.
// Leaves holding such cells are always stored.
fn cell_detail(slot: u32, c: vec3<i32>) -> u32 {
    if slot_details[slot] == 0u { return 0u; }
    let index = stored_leaf(slot, c);
    if index == NONE { return 0u; }
    return leaf_detail(index, c);
}

// Cell `c`'s own material in stored leaf `index` (0: none).
fn leaf_detail(index: u32, c: vec3<i32>) -> u32 {
    let page = detail_pages[(index >> 6u) * 2u];
    if page == NONE { return 0u; }
    let word = detail_cells[page * 1024u + (index & 63u) * 16u + u32((c.x & 3) + ((c.y & 3) << 2u))];
    return (word >> (u32(c.z & 3) * 8u)) & 0xffu;
}

// ---- Blocks of other shapes than a cube ----
// A material's block may fill only some of its cell's 2x2x2 half cells
// (`helio_voxel_world::shape`): a bit each, x + 2 y + 4 z. Only edits give a
// cell such a material, so its leaf is stored with its cells' own.

// The shape of material `m`'s blocks (0: a cube).
fn shape_of(m: u32) -> u32 {
    let at = min(m, 127u);
    return (voxel_materials.shapes[at >> 4u][(at >> 2u) & 3u] >> ((at & 3u) * 8u)) & 0xffu;
}

// The shape of solid cell `c` of chunk `slot` (0: a cube, a coarser level's
// always: it stands for many).
fn shape_at(slot: u32, c: vec3<i32>) -> u32 {
    if !SHAPES || !base_cells(slot) { return 0u; }
    return shape_of(cell_detail(slot, c));
}

// Whether solid cell `c` of chunk `slot` is filled at `at`, its own [0, 1]
// coordinates (one of a neighbour's sides: that side's cells).
fn filled_at(slot: u32, c: vec3<i32>, at: vec3<f32>) -> bool {
    if !SHAPES { return true; }
    let shape = shape_at(slot, c);
    return shape == 0u || shape_has(shape, vec3<u32>(at >= vec3<f32>(0.5)));
}

fn shape_has(shape: u32, half_cell: vec3<u32>) -> bool {
    return ((shape >> (half_cell.x + 2u * half_cell.y + 4u * half_cell.z)) & 1u) != 0u;
}

// Where a ray crossing a cell from `a` to `b` (its own coordinates) enters
// what `shape` fills of it (`BlockShape::enter`): the share of the way (over
// 1: it passes), and the face it goes in by, `axis` and `positive` where it
// starts inside.
fn shape_enter(shape: u32, a: vec3<f32>, b: vec3<f32>, axis: u32, positive: bool) -> CellHit {
    let middle = vec3<f32>(0.5);
    let to_upper = b >= middle;
    let from_upper = (a > middle) | ((a == middle) & to_upper);
    var half_cell = vec3<u32>(from_upper);
    if shape_has(shape, half_cell) { return CellHit(0.0, axis, positive); }
    let crosses = from_upper != to_upper;
    var at = select(vec3<f32>(2.0), (middle - a) / select(vec3<f32>(1.0), b - a, crosses), crosses);
    for (var n = 0u; n < 3u; n++) {
        let next = select(select(2u, 1u, at.y <= at.z), 0u, at.x <= at.y && at.x <= at.z);
        let share = at[next];
        if share > 1.0 { break; }
        at[next] = 2.0;
        half_cell[next] ^= 1u;
        if shape_has(shape, half_cell) { return CellHit(share, next, to_upper[next]); }
    }
    return CellHit(2.0, axis, positive);
}

// ---- Smooth ground ----
// A smooth world's stored leaf holds its 5x5x5 samples (`chunk_smooth.wgsl`:
// a byte each, 32 words a leaf, half a leaf page a detail page): the
// distance in bits 0..7 and which of the leaf's two materials in bit 7. A
// cell of the leaf is solid (`solid_at`) where any of its corners is, and
// the ground in it is where their blend is over zero (`smooth.wgsl`).

// The first word of stored leaf `index`'s samples.
fn smooth_words(index: u32) -> u32 {
    return detail_pages[(index >> 6u) * 2u + ((index >> 5u) & 1u)] * 1024u + (index & 31u) * 32u;
}

// Four corners of a cell (`SmoothCell`'s order) from sample `at` of the
// leaf at `words`, a byte each.
fn smooth_bytes(words: u32, at: u32) -> vec4<u32> {
    let n = vec4<u32>(at, at + 1u, at + 5u, at + 6u);
    let w = words + (n >> vec4<u32>(2u));
    let v = vec4<u32>(detail_cells[w.x], detail_cells[w.y], detail_cells[w.z], detail_cells[w.w]);
    return (v >> ((n & vec4<u32>(3u)) * 8u)) & vec4<u32>(0xffu);
}

fn smooth_first(c: vec3<i32>) -> u32 {
    let at = vec3<u32>(c) & vec3<u32>(3u);
    return at.x + 5u * at.y + 25u * at.z;
}

fn smooth_distances(bytes: vec4<u32>) -> vec4<f32> {
    return vec4<f32>((bytes & vec4<u32>(0x7fu)) * 2u) - 127.0;
}

// The corner distances of cell `c` in stored leaf `index`.
fn smooth_cell(index: u32, c: vec3<i32>) -> SmoothCell {
    let words = smooth_words(index);
    let at = smooth_first(c);
    return SmoothCell(smooth_distances(smooth_bytes(words, at)), smooth_distances(smooth_bytes(words, at + 25u)));
}

// The materials of the ground at point `p` of cell `c` (its own [0, 1]
// coordinates) in stored leaf `index`: the one most of it has, the other,
// and the other's share (0 to a half): the blend of its solid corners'.
struct SmoothLook {
    material: u32,
    other: u32,
    share: f32,
}

fn smooth_look(index: u32, c: vec3<i32>, p: vec3<f32>) -> SmoothLook {
    let words = smooth_words(index);
    let at = smooth_first(c);
    let lo = smooth_bytes(words, at);
    let hi = smooth_bytes(words, at + 25u);
    let pair = detail_cells[words + 31u];
    let none = vec4<f32>(0.0);
    let one = vec4<f32>(1.0);
    let solid = SmoothCell(select(none, one, (lo & vec4<u32>(0x40u)) != vec4<u32>(0u)), select(none, one, (hi & vec4<u32>(0x40u)) != vec4<u32>(0u)));
    let second = SmoothCell(select(none, solid.lo, lo >= vec4<u32>(0x80u)), select(none, solid.hi, hi >= vec4<u32>(0x80u)));
    let share = smooth_blend(second, p) / max(smooth_blend(solid, p), 1e-4);
    let a = (pair >> 8u) & 0xffu;
    let b = (pair >> 16u) & 0xffu;
    if share > 0.5 { return SmoothLook(b, a, 1.0 - share); }
    return SmoothLook(a, b, share);
}

// The face of its cell the ground of gradient `g` faces most: its axis, and
// whether it is the lower side (a ray crossing into it rises along it).
fn smooth_axis(g: vec3<f32>) -> vec2<u32> {
    let a = abs(g);
    let axis = select(select(2u, 1u, a.y > a.z), 0u, a.x > a.y && a.x > a.z);
    return vec2<u32>(axis, u32(g[axis] > 0.0));
}

// Where a ray crossing cell `c` of stored leaf `index` from `a` to `b` (the
// cell's own coordinates) meets the ground: the share of the way (over 1:
// it passes), and the face the ground there stands for (`smooth_axis`), the
// one it entered by (`axis`, `positive`) where it was in the ground already:
// a side of coarser or finer ground beside.
struct CellHit {
    share: f32,
    axis: u32,
    positive: bool,
}

fn smooth_enter(index: u32, c: vec3<i32>, a: vec3<f32>, b: vec3<f32>, axis: u32, positive: bool) -> CellHit {
    let cell = smooth_cell(index, c);
    let from_a = clamp(a, vec3<f32>(0.0), vec3<f32>(1.0));
    let to_b = clamp(b, vec3<f32>(0.0), vec3<f32>(1.0));
    let share = smooth_cross(cell, from_a, to_b);
    if share <= 0.0 || share > 1.0 { return CellHit(share, axis, positive); }
    let face = smooth_axis(smooth_gradient(cell, mix(from_a, to_b, share)));
    return CellHit(share, face.x, face.y == 1u);
}

// ---- The walk ----

// The first solid cell of chunk `slot` along o + t d from t0 to t1, entering
// through face `axis`; cells [0, 64) across, layers z.
fn trace_chunk(slot: u32, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, axis0: u32, z: vec2<i32>, counted: bool) -> Hit {
    let root = chunk_meta[slot];
    // Along an axis it does not move on, a ray never reaches a side.
    let way = select(d, vec3<f32>(1e-30), d == vec3<f32>(0.0));
    let inv = 1.0 / way;
    let o_inv = o * inv;
    let positive = way > vec3<f32>(0.0);
    var t = t0;
    var axis = axis0;
    var c = clamp(vec3<i32>(floor(o + d * t)), vec3<i32>(0, 0, z.x), vec3<i32>(63, 63, z.y - 1));
    // The mid node and leaf last read: steps inside them read nothing.
    var node_at = NONE;
    var node = vec4<u32>(0u);
    var first_leaf = 0u;
    var leaf_at = NONE;
    var stored = 0u;
    var leaf = vec2<u32>(0u);
    let base = SHAPES && base_cells(slot);
    for (var n = 0u; n < 512u; n++) {
        WCOUNT(1)
        let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
        var size: i32;
        if !bit64(root.root_occ, m) {
            size = 16 * empty_run(root.root_occ, c >> vec3<u32>(4u));
        } else {
            if bit64(root.root_full, m) { return Hit(t, c, axis, true, mid_materials[slot * 64u + m] & 0xffffu, positive[axis]); }
            if m != node_at {
                node = mids[slot * 64u + m];
                first_leaf = mid_leaves[slot * 64u + m];
                node_at = m;
            }
            let l = u32(((c.x >> 2u) & 3) + (((c.y >> 2u) & 3) << 2u) + (((c.z >> 2u) & 3) << 4u));
            if !bit64(node.xy, l) {
                size = 4 * empty_run(node.xy, (c >> vec3<u32>(2u)) & vec3<i32>(3));
            } else {
                if bit64(node.zw, l) { return Hit(t, c, axis, true, mid_materials[slot * 64u + m] & 0xffffu, positive[axis]); }
                let index = first_leaf + rank64(node.xy & ~node.zw, l);
                if index != leaf_at {
                    stored = leaf_at_page(slot, index);
                    leaf = leaves[stored];
                    leaf_at = index;
                }
                size = 1;
                if !bit64(leaf, u32((c.x & 3) + ((c.y & 3) << 2u) + ((c.z & 3) << 4u))) {
                    size = empty_run(leaf, c & vec3<i32>(3));
                } else {
                    let shape = select(0u, shape_of(leaf_detail(stored, c)), SHAPES && base);
                    if !SMOOTH && shape == 0u {
                        return Hit(t, c, axis, true, (leaf_materials[stored >> 1u] >> ((stored & 1u) * 16u)) & 0xffffu, positive[axis]);
                    }
                    let sides = fma(vec3<f32>(c) + select(vec3<f32>(0.0), vec3<f32>(1.0), positive), inv, -o_inv);
                    let leave = max(min(min(sides.x, min(sides.y, sides.z)), t1), t);
                    let from_point = o - vec3<f32>(c);
                    var h: CellHit;
                    if SHAPES {
                        let inside = vec3<f32>(1.0);
                        h = shape_enter(shape, clamp(from_point + d * t, vec3<f32>(0.0), inside), clamp(from_point + d * leave, vec3<f32>(0.0), inside), axis, positive[axis]);
                    } else {
                        h = smooth_enter(stored, c, from_point + d * t, from_point + d * leave, axis, positive[axis]);
                    }
                    if h.share <= 1.0 {
                        let pair = select(0u, (leaf_materials[stored >> 1u] >> ((stored & 1u) * 16u)) & 0xffffu, SHAPES);
                        return Hit(mix(t, leave, h.share), c, h.axis, true, pair, h.positive);
                    }
                }
            }
        }
        // Leave the empty cube of `size` cells holding c.
        let b = c & vec3<i32>(~(size - 1));
        let bound = vec3<f32>(b) + select(vec3<f32>(0.0), vec3<f32>(f32(size)), positive);
        let tt = fma(bound, inv, -o_inv);
        let tn = min(tt.x, min(tt.y, tt.z));
        if tn >= t1 { break; }
        axis = select(select(2u, 1u, tt.y <= tt.z), 0u, tt.x <= tt.y && tt.x <= tt.z);
        t = max(tn, t);
        // A cell steps to its neighbour; a cube lands where the ray leaves it,
        // never behind the cell it came by (rounded, a ray come in by the
        // top of the layers a hair before a side landed over them: out of
        // the chunk, and on through the rock under it).
        if size != 1 {
            let far = b + vec3<i32>(size - 1);
            c = clamp(vec3<i32>(floor(o + d * t)), select(b, c, positive), select(c, far, positive));
        }
        let step = select(b - vec3<i32>(1), b + vec3<i32>(size), positive);
        if axis == 0u { c.x = step.x; } else if axis == 1u { c.y = step.y; } else { c.z = step.z; }
        if any(c < vec3<i32>(0, 0, z.x)) || any(c > vec3<i32>(63, 63, z.y - 1)) { break; }
    }
    return Hit(t1, c, axis, false, 0u, false);
}
