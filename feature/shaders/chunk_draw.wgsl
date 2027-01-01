// Chunk octree (docs/chunk-octree.md): primary visibility.
//
// 1. Seed (raster): every visible chunk draws its box; a fragment writes
//    only the box's index. With the depth test on box front faces, each
//    pixel keeps the nearest box its ray enters, and boxes behind it never
//    run (the fragment shader writes no depth). Boxes cover their chunks'
//    cells and a little more: they only say where a walk starts. A walk
//    ends at a hit, a mesh or the sky within its budget of boxes. One that
//    does not is seeded again, from where it left (`exits`), by the next
//    round of seed and trace, if there is one: a frame has one round
//    (`set_trace_rounds`), so such a ray shows the sky.
//    `ChunkWorld::unfinished_rays` finds them; the test
//    `no_ray_runs_out_of_boxes` holds that the longest walks do not.
// 2. Trace (compute): each pixel's ray walks the drawn cut from its seed
//    box on (`walk`), on the grid measured from the eye (chunk_grid.wgsl):
//    the drawn node over the cell it is in (`chunk_table`, `place_at`): its
//    chunk, rock, or air (the largest slab of its ancestors' boxes their
//    content boxes leave empty). In a chunk, its 64-tree: the root's 4^3
//    mid nodes of 16^3 cells, their 4^3 leaves of 4^3 cells, a leaf's
//    cells. An empty child is crossed in one step to its exit; a full child
//    is a hit where the ray enters it. A box is left into the cell across
//    the side the ray leaves by; past a cube face's edge, on the face
//    across it.
//    Output: visibility (chunk slot; cell, face), the hit's distance and a
//    plain colour.
// 3. Resolve (raster): the hits' exact depth, for meshes and later passes;
//    or, in the render graph, publish: the hits into Helio's gbuffer.
// 4. Sun shadows (compute): from each hit, a walk towards the sun.

struct DrawParams {
    view_proj: mat4x4<f32>,
    inverse_view_proj: mat4x4<f32>,
    // The last frame's view-projection, relative to this frame's eye.
    prev_view_proj: mat4x4<f32>,
    // The eye, planet-centred, as a high and a low f32 part.
    eye_hi: vec4<f32>,
    eye_lo: vec4<f32>,
    sun: vec4<f32>,  // direction to the sun (xyz), camera near plane (w)
    debug: vec4<u32>, // x: colour by level
    table: vec4<u32>, // x: chunk table slots - 1; y: base cells per face edge; z: drawn chunks; w: frame
    // The eye in noise-domain units (`grid::DOMAIN_UNIT`, planet-centred):
    // integer part (its w: the fades' clock), fraction.
    eye_domain: vec4<i32>,
    eye_domain_frac: vec4<f32>,
    // Up at the eye (xyz; a plane's +y) and the eye's radius (w).
    up: vec4<f32>,
    // x: the eye's squared radius less the ceiling's, over which nothing
    // is solid (a plane: the eye's height over it); z: a plane's eye height
    // over its band's bottom, under which nothing is its world's.
    ceiling: vec4<f32>,
    // How high the drawn cells stand (m over the eye, along its up) within
    // FIRST_TOP base cells of the eye's vertical, within twice that and so
    // on, twelve rings, the last without an end (`tops.rs`).
    tops: array<vec4<f32>, 3>,
    // The planet's radius and voxel (m); by how many of its cells a ray's way
    // across a base chunk bends from a line in them (`walk_pieces`); the
    // angle of a base cell.
    planet: vec4<f32>,
    // x: the octree's coarsest level; y: nodes fading (none: no switch to
    // look past); z: the chunk over an eye under the ground (NONE: rays
    // start at their seed boxes); w: how many pixels the cut lets a cell
    // cover (f32 bits: the `lod_pixels` asked for times the budget's scale).
    cut: vec4<u32>,
    // x: how far the sky rays reach (m): the distance at which the frame's
    // indirect diffuse resolves occlusion (helio_frame_api's
    // `lighting::indirect_occlusion`; 0, none: `lighting.y` cells; below 0:
    // it resolves it at the pixel, no sky rays are cast); y: the sun's angular
    // radius (radians); z: the cosine of the atmosphere's, where a host's
    // atmosphere gives one (copied from its frame on the GPU; else 0).
    sky: vec4<f32>,
    // An orthographic view (`ortho_view`): its rays' direction (xyz, unit;
    // zero for the camera's perspective) and the near plane's offset along
    // it (w: a point's distance along its ray is dot(p, xyz) - w).
    ortho: vec4<f32>,
    // xy: this frame's projection jitter less the last frame's; zw: this
    // frame's (NDC).
    history: vec4<f32>,
    // The pixels' rays as points a view depth unit beyond the eye's
    // (`RayPlane`): pixel (0, 0)'s and the eye's view depth (w), a pixel's
    // step along x, along y; [1].w 1 when the camera holds still since the
    // last frame (its projections differ by their jitter alone).
    rays: array<vec4<f32>, 3>,
    // The volume's axes in the world (its rotation's columns, xyz): every
    // position, ray and normal above is in the volume's frame (eye-relative
    // in its axes); rays, the sun and the scene's lights come into it by
    // `to_local`, normals written for the world leave by `to_world`. The
    // identity for the camera's own parameters (the denoiser's).
    rotation: array<vec4<f32>, 3>,
    // x: the volume's index (its chunk keys' bits 16 and up); y: its pass
    // in this view (0: the first traced, which also writes the pixels no
    // volume hits); z: the volumes traced; w: flags (1: a volume moved since
    // the last frame, `motions`; 2: this one moved, its hits write their own
    // motion).
    volume: vec4<u32>,
    // The pass's pixels: a rectangle (x0, y0, x1, y1; x0 and y0 multiples
    // of 32) holding its volume's bounds on the screen, the whole view for
    // the first pass. Its kernels run over it alone (`rect_id`).
    rect: vec4<u32>,
    // The host's lighting settings (`LightingConfig`): x: sky rays a sample
    // casts a frame; y: how far they reach (cells); z: unused; w: the most
    // frames sky occlusion samples accumulate.
    lighting: vec4<u32>,
    // This volume's slice of `drawn_slots`: start offset (x) and chunk
    // count (y).
    cull: vec4<u32>,
    // Optional camera clip plane in this volume's eye-relative frame
    // (`xyz` unit normal, `w` signed offset; zero `xyz` disables clipping).
    clip_plane: vec4<f32>,
    // The eye on each face's grid (`chunk_grid.wgsl`).
    faces: array<FaceEye, 6>,
}

// A chunk's raster box (`seed_box`), written when it is generated: the
// grid's mapping about its ground as one affine map, M's columns (xyz) and
// its origin planet-centred as a high and a low f32 part; m0.w: how far its
// cells reach past it (cells; over 0 where a chunk's cells bend that far
// from any box), and its occupied layers [lo, hi), slot and flags (bit 0:
// the box mirrors x; bits 8..16: level). Only boxes are drawn by it: where
// cells are is the grid's (`chunk_grid.wgsl`).
struct ChunkStatic {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    box: vec4<f32>,
}

// A chunk's raster box from the eye: chunk cells c at origin + M c.
struct ChunkBox {
    m: mat3x3<f32>,
    origin: vec3<f32>,
    // As in `ChunkStatic`.
    box: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: DrawParams;
@group(0) @binding(1) var<storage, read> statics: array<ChunkStatic>;
// Open addressing (`drawn.rs`): the drawn nodes of the octree's cut and
// their ancestors, key (face | level << 8, cx, cy, cz) then (slot or -1,
// state, kind | content lo << 8, content hi): whether a pixel shows it
// (`choice`), what it holds and the box of its cells anything may occupy.
// An empty entry's key x is -1.
@group(0) @binding(10) var<storage, read> chunk_table: array<vec4<i32>>;
@group(0) @binding(11) var<storage, read> chunk_keys: array<vec4<i32>>;
// This frame's boxes: chunk slots, those holding the eye first.
@group(0) @binding(12) var<storage, read> draw_list: array<u32>;

// Chunk `slot`'s raster box from the eye.
fn chunk_box(slot: u32) -> ChunkBox {
    let s = statics[slot];
    let origin = less_origin(s.origin_hi.xyz, s.origin_lo.xyz, params.eye_hi, params.eye_lo.xyz);
    return ChunkBox(mat3x3<f32>(s.m0.xyz, s.m1.xyz, s.m2.xyz), origin, s.box);
}
COUNTERS
// Steps this invocation's primary walk took (the step heatmap, debug mode
// 32): counted only by the trace pipeline of that view (`STEP_HEAT`), as
// the count costs every walk's loops registers.
override STEP_HEAT: bool = false;
var<private> heat: u32;

// ---- Volumes ----
// Every placed world draws by its own passes (`DrawParams::volume`), in its
// own frame. A chunk key's x is face | level << 8 | volume << 16
// (`NodeKey::table_key`): this pass's volume's keys.
fn key_x(face: i32, level: i32) -> i32 {
    return face | (level << 8u) | i32(params.volume.x << 16u);
}

fn key_level(x: i32) -> i32 {
    return (x >> 8u) & 255;
}

// The volume of the chunk in `slot`.
fn slot_volume(slot: u32) -> u32 {
    return u32(chunk_keys[slot].x) >> 16u;
}

// Whether a hit in chunk `slot` is this pass's volume's (one volume
// traced: every hit).
fn ours(slot: u32) -> bool {
    return params.volume.z <= 1u || slot_volume(slot) == params.volume.x;
}

// Invocation `id` of a kernel of `scale` pixels a thread, offset to the
// pass's rectangle.
fn rect_id(id: vec3<u32>, scale: u32) -> vec3<u32> {
    return id + vec3<u32>(params.rect.xy / scale, 0u);
}

// Whether this pass writes pixel hit `slot` (NONE: no volume's hit, the
// first pass's).
fn pass_pixel(slot: u32) -> bool {
    if slot == NONE { return params.volume.y == 0u; }
    return ours(slot);
}

// A vector of the volume's frame in the world's axes, and back.
fn to_world(v: vec3<f32>) -> vec3<f32> {
    return params.rotation[0].xyz * v.x + params.rotation[1].xyz * v.y + params.rotation[2].xyz * v.z;
}

fn to_local(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(params.rotation[0].xyz, v), dot(params.rotation[1].xyz, v), dot(params.rotation[2].xyz, v));
}

// Each volume's motion since the last frame (`ChunkWorld::volume_motions`):
// the last frame's projection of this frame's eye-relative world points,
// by volume index; read where a volume moved (`params.volume.w` bit 0).
@group(0) @binding(19) var<storage, read> motions: array<mat4x4<f32>>;

// The last frame's projection of hit slot `slot`'s points (eye-relative,
// world axes).
fn previous_projection(slot: u32) -> mat4x4<f32> {
    if (params.volume.w & 1u) == 0u || slot == NONE { return params.prev_view_proj; }
    return motions[slot_volume(slot)];
}

fn key_hash(k: vec4<i32>) -> u32 {
    var h = bitcast<u32>(k.x) * 0x9E3779B1u;
    h = (h ^ bitcast<u32>(k.y)) * 0x85EBCA77u;
    h = (h ^ bitcast<u32>(k.z)) * 0xC2B2AE3Du;
    h = (h ^ bitcast<u32>(k.w)) * 0x27D4EB2Fu;
    return h ^ (h >> 15u);
}

// The entry of key `k`, or NONE. No entry is further from its place than
// this looks (`drawn::PROBES`).
fn find_entry(k: vec4<i32>) -> u32 {
    var i = key_hash(k) & params.table.x;
    var e = chunk_table[i * 2u];
    for (var probe = 1u; probe < PROBES_VALUE && e.x != -1 && any(e != k); probe++) {
        i = (i + 1u) & params.table.x;
        e = chunk_table[i * 2u];
    }
    return select(NONE, i, all(e == k));
}

// ---- 0. Cull ----
// The drawn chunks in view, built into the seed's draw list on the GPU:
// those holding the eye first (drawn by their back faces), the others in
// buckets of distance, nearest first (early depth tests reject boxes
// behind nearer hits), and the two indirect draws.

struct Cull {
    // Boxes holding the eye, boxes in view.
    inside: atomic<u32>,
    total: atomic<u32>,
    // Per bin (0: holding the eye, then distance buckets): its boxes, then
    // the next free place in the list.
    bins: array<atomic<u32>, 65>,
    cursor: array<atomic<u32>, 65>,
}

// The drawn chunks' slots (`params.table.z` of them, bucketed by volume;
// this volume's slice is `[params.cull.x, params.cull.x + params.cull.y)`).
@group(1) @binding(17) var<storage, read> drawn_slots: array<u32>;
@group(1) @binding(18) var<storage, read_write> cull: Cull;
// Each drawn chunk's bin (NONE: out of view).
@group(1) @binding(19) var<storage, read_write> cull_bins: array<u32>;
@group(1) @binding(20) var<storage, read_write> draw_out: array<u32>;
// The seed's indirect draws: boxes holding the eye, then the others.
@group(1) @binding(21) var<storage, read_write> seed_args: array<u32, 8>;

// Bin of drawn chunk `id.x` of this volume's slice: the frustum against
// its bounding sphere (the box under its tilted top), the eye (with the
// near plane around it) in its box, else its distance.
@compute @workgroup_size(64)
fn cull_bin(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.cull.y { return; }
    let slot = drawn_slots[params.cull.x + id.x];
    let c = chunk_box(slot);
    let top = chunk_meta[slot].top;
    let reach = statics[slot].m0.w;
    let grow = reach + SEED_REACH;
    let z0 = c.box.x - grow;
    let z1 = select(clamp(top.z + max(top.x, 0.0) * 64.0 + max(top.y, 0.0) * 64.0, c.box.y, 64.0) + SEED_REACH, c.box.y + grow, reach > 0.0);
    let centre = c.origin + c.m * vec3<f32>(32.0, 32.0, (z0 + z1) * 0.5);
    let half_z = (z1 - z0) * 0.5;
    let half = 32.0 + grow;
    let radius = max(length(c.m * vec3<f32>(half, half, half_z)), length(c.m * vec3<f32>(half, -half, half_z)));
    let vp = params.view_proj;
    let r0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let r1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let r3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    let planes = array<vec4<f32>, 5>(r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3);
    var bin = NONE;
    var seen = true;
    for (var i = 0u; i < 5u; i++) {
        let p = planes[i] / length(planes[i].xyz);
        if dot(p.xyz, centre) + p.w < -radius { seen = false; }
    }
    if seen && !ortho_view() && dot(params.clip_plane.xyz, params.clip_plane.xyz) > 0.0 {
        if dot(params.clip_plane.xyz, centre) + params.clip_plane.w < -radius { seen = false; }
    }
    if seen {
        let distance = ray_distance(centre);
        bin = 1u + min(63u, u32(log2(max(distance, 1.0)) * 2.0));
        let near = params.sun.w;
        if !ortho_view() && distance < radius * 1.01 + near * 4.0 {
            // Cells are at least half as wide as their level's.
            let key = chunk_keys[slot];
            let o = cell_point(key, vec3<f32>(0.0));
            let margin = grow + 4.0 * near / cell_size(key_level(key.x));
            if all(o > vec3<f32>(-margin, -margin, z0 - margin)) && all(o < vec3<f32>(64.0 + margin, 64.0 + margin, z1 + margin)) { bin = 0u; }
        }
        atomicAdd(&cull.bins[bin], 1u);
    }
    cull_bins[id.x] = bin;
}

// Each bin's place in the list, and the seed's draws.
@compute @workgroup_size(1)
fn cull_offsets() {
    var at = 0u;
    for (var b = 0u; b < 65u; b++) {
        let n = atomicLoad(&cull.bins[b]);
        atomicStore(&cull.cursor[b], at);
        at += n;
    }
    let inside = atomicLoad(&cull.bins[0]);
    atomicStore(&cull.inside, inside);
    atomicStore(&cull.total, at);
    seed_args = array<u32, 8>(36u, inside, 0u, 0u, 36u, at - inside, 0u, 0u);
}

@compute @workgroup_size(64)
fn cull_scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.cull.y { return; }
    let bin = cull_bins[id.x];
    if bin == NONE { return; }
    draw_out[atomicAdd(&cull.cursor[bin], 1u)] = drawn_slots[params.cull.x + id.x];
}

// ---- 1. Seed ----

struct VOut {
    @builtin(position) position: vec4<f32>,
    // The box's chunk slot.
    @location(0) @interpolate(flat) instance: u32,
    @location(1) world: vec3<f32>,
}

// Per pixel: 0 before the first round, then where its ray left its last
// box without a hit, or -1 once resolved (hit or no box left).
@group(1) @binding(5) var exits: texture_2d<f32>;

// Box corners (bit 0 x, bit 1 y, bit 2 z), outward faces counter-clockwise.
const CORNERS = array<u32, 36>(
    0u, 4u, 6u, 0u, 6u, 2u,
    1u, 3u, 7u, 1u, 7u, 5u,
    0u, 1u, 5u, 0u, 5u, 4u,
    2u, 6u, 7u, 2u, 7u, 3u,
    0u, 2u, 3u, 0u, 3u, 1u,
    4u, 5u, 7u, 4u, 7u, 6u,
);

// The boxes holding the eye (`Cull::inside`), first in the draw list.
@group(1) @binding(22) var<storage, read> culled: array<u32>;

// Boxes the eye is outside of, after those holding it.
@vertex
fn seed_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VOut {
    return seed_box(draw_list[culled[0] + n], v, false);
}

// Boxes holding the eye.
@vertex
fn seed_vertex_inside(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VOut {
    return seed_box(draw_list[n], v, true);
}

// Corner `v` of chunk `slot`'s box (its back faces when `inside`).
fn seed_box(slot: u32, v: u32, inside: bool) -> VOut {
    let c = chunk_box(slot);
    let corner = CORNERS[v];
    // Where a chunk's cells reach past its box (by `reach` cells) the box
    // holds them, flat over them. Every box reaches `SEED_REACH` further.
    let reach = statics[slot].m0.w;
    let grow = reach + SEED_REACH;
    var x = f32(corner & 1u) * (64.0 + 2.0 * grow) - grow;
    // Mirroring x maps the box onto itself and reverses its winding: a
    // left-handed frame, a box drawn from inside (its back faces), or a
    // mirrored capture view (bit 13 of `debug.x`).
    let view_mirrored = (params.debug.x & 8192u) != 0u;
    let mirrored = ((bitcast<u32>(c.box.w) & 1u) != 0u) != view_mirrored;
    if mirrored != inside { x = 64.0 - x; }
    // The box's top lies on its chunk's plane over the solid cells (never
    // below its bottom): raising a corner keeps the faces over the cells.
    let y = f32((corner >> 1u) & 1u) * (64.0 + 2.0 * grow) - grow;
    let top = chunk_meta[slot].top;
    let plane = select(max(c.box.x, top.z + top.x * x + top.y * y) + SEED_REACH, c.box.y + grow, reach > 0.0);
    let local = vec3<f32>(x, y, select(c.box.x - grow, plane, (corner & 4u) != 0u));
    let world = c.origin + c.m * local;
    var out: VOut;
    // The camera's reversed depth, near / w (w: the view depth): precise to
    // a few parts in 10^8 of the distance anywhere, so boxes 100 m apart do
    // not tie 10 km away and seed a pixel with the farther box.
    out.position = params.view_proj * vec4<f32>(world, 1.0);
    out.instance = slot;
    out.world = world;
    return out;
}

// A seed box past the pixel's mesh (`scene_depth`): nothing in it is seen.
const BEHIND_MESH: u32 = 0x80000000u;
// Rays end a thousandth past a mesh: the shading tells which of a mesh and
// a hit that close is in front (`shadow`).
const MESH_MARGIN: f32 = 1.001;

// Boxes the eye is outside of: the box's front face is the depth. Later
// rounds keep only the boxes beyond where the pixel's ray left the last;
// a later volume's pass only those nearer than an earlier volume's hit.
// A box past the mesh there is marked (`BEHIND_MESH`), not discarded: the
// nearest still wins, and a pixel whose nearest is hidden is resolved. The
// marking reads the depth: the raster does not test it (the publish's NVIDIA
// issue, docs/chunk-octree.md).
@fragment
fn seed_fragment(in: VOut) -> @location(0) u32 {
    let p = vec2<i32>(in.position.xy);
    let exit = textureLoad(exits, p, 0).r;
    if exit < 0.0 || (exit > 0.0 && ray_distance(in.world) <= exit) { discard; }
    if params.volume.y > 0u {
        let hit = textureLoad(hit_distance, p, 0).r;
        if hit > 0.0 && ray_distance(in.world) >= hit { discard; }
    }
    // The reversed depth: farther, smaller.
    let hidden = in.position.z * MESH_MARGIN < textureLoad(scene_depth, p, 0);
    return in.instance | select(0u, BEHIND_MESH, hidden);
}

struct SeedInside {
    @location(0) instance: u32,
    @builtin(frag_depth) depth: f32,
}

// Boxes holding the eye, drawn first by their back faces: entered at the
// eye, nearer than any other box (the reversed depth's nearest), and so
// marked (`INSIDE_SEED`).
@fragment
fn seed_fragment_inside(in: VOut) -> SeedInside {
    return SeedInside(in.instance | INSIDE_SEED, 1.0);
}

// Where the ray org + t dir (eye-relative) enters the raster box chunk
// `slot` is drawn by (`seed_box`), with its top flat over the tilted one:
// no later than where the raster saw it. A box stands off its chunk's cube
// of the grid (the affine box strays from it by cells on a small world, more
// than it grows by), so a walk started from the cube can begin past ground
// the seeding box overhangs. A ray the raster's snapping put on the box's
// rim: where it passes it.
fn seed_enter(slot: u32, org: vec3<f32>, dir: vec3<f32>) -> f32 {
    let c = chunk_box(slot);
    let reach = statics[slot].m0.w;
    let grow = reach + SEED_REACH;
    let top = chunk_meta[slot].top;
    // The tilted top at its highest corner.
    let corner = max(top.xy * -grow, top.xy * (64.0 + grow));
    let tilted = max(c.box.y, top.z + corner.x + corner.y) + SEED_REACH;
    let lo = vec3<f32>(-grow, -grow, c.box.x - grow);
    let hi = vec3<f32>(64.0 + grow, 64.0 + grow, select(tilted, c.box.y + grow, reach > 0.0));
    // The ray in the box's cells (c.origin + c.m * cells).
    let r0 = cross(c.m[1], c.m[2]);
    let r1 = cross(c.m[2], c.m[0]);
    let r2 = cross(c.m[0], c.m[1]);
    let det = dot(c.m[0], r0);
    let to = org - c.origin;
    let o = vec3<f32>(dot(r0, to), dot(r1, to), dot(r2, to)) / det;
    let d = vec3<f32>(dot(r0, dir), dot(r1, dir), dot(r2, dir)) / det;
    let still = d == vec3<f32>(0.0);
    let a = (lo - o) / select(d, vec3<f32>(1.0), still);
    let b = (hi - o) / select(d, vec3<f32>(1.0), still);
    let near = select(min(a, b), vec3<f32>(-NEVER), still);
    let far = select(max(a, b), vec3<f32>(NEVER), still);
    return min(max(near.x, max(near.y, near.z)), min(far.x, min(far.y, far.z)));
}

// A seed from a box drawn from inside (`seed_fragment_inside`). The cull
// takes every box within twice the near plane's distance of the eye (the
// near plane may cut its front faces), many more than hold it when the
// near plane is far (a quarter of the height over the ground: 74 m 300 m
// over the Moon's pole); their back faces all win at the nearest depth,
// over every box in front of them, and the one that won a pixel is any
// of them. Its ray is walked from where it starts, not from the box.
const INSIDE_SEED: u32 = 0x40000000u;

// How far past its cells a chunk's raster box reaches (cells), on every
// side: past what an affine box strays from the cells it stands for (a
// twentieth of a cell: `reach_past` past that), and past the raster's
// sub-pixel snapping wherever cells are a pixel or more. The raster's seed is
// the nearest box face a pixel's centre falls on, and boxes share no
// vertices (their tops on their own planes): overlapping boxes leave no gap
// a ray along a side between two tops would fall through, to be seeded by a
// box behind (the Moon's far side, under its pole). A box only says where a
// ray's walk may start; what it meets is the grid's.
const SEED_REACH: f32 = 1.0 / 16.0;

// ---- 2. Trace ----

@group(1) @binding(0) var seed: texture_2d<u32>;
@group(1) @binding(1) var out_visibility: texture_storage_2d<rg32uint, write>;
@group(1) @binding(2) var out_colour: texture_storage_2d<rgba8unorm, write>;
// Read back by a later volume's pass: only hits nearer than an earlier
// volume's replace them.
@group(1) @binding(3) var out_distance: texture_storage_2d<r32float, read_write>;
@group(1) @binding(6) var out_exits: texture_storage_2d<r32float, read_write>;

// The heightfield's normal stored with cell `c`'s leaf (chunk `slot`,
// axes `f`), in the world: the exact slope where the leaf holds natural
// tops; zero where none (an edit, an overhang, a cell under the surface).
// Lit by it, cells of a pixel or less read as the ground they sample, not
// as the terraces their whole-cell tops make on a gentle slope.
fn leaf_ground(slot: u32, c: vec3<i32>, f: CellAxes) -> vec3<f32> {
    if any(c < vec3<i32>(0)) || any(c > vec3<i32>(63)) { return vec3<f32>(0.0); }
    let root = chunk_meta[slot];
    let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
    if !bit64(root.root_occ, m) || bit64(root.root_full, m) { return vec3<f32>(0.0); }
    let node = mids[slot * 64u + m];
    let l = u32(((c.x >> 2u) & 3) + (((c.y >> 2u) & 3) << 2u) + (((c.z >> 2u) & 3) << 4u));
    if !bit64(node.xy, l) || bit64(node.zw, l) { return vec3<f32>(0.0); }
    let index = leaf_at_page(slot, mid_leaves[slot * 64u + m] + rank64(node.xy & ~node.zw, l));
    let e = (leaf_normals[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
    if e == 0u { return vec3<f32>(0.0); }
    let g = tan((vec2<f32>(f32(e & 0xffu), f32(e >> 8u)) - 128.0) * (3.14159265 / 252.0));
    let n = -g.x * f.i0 - g.y * f.i1 + f.i2;
    let length2 = dot(n, n);
    if !(length2 > 1e-12) { return vec3<f32>(0.0); }
    return n * inverseSqrt(length2);
}

// Whether solid cell `c` of chunk `slot`, whose leaf stores no slope
// (`leaf_ground`), stands for none: a leaf with natural tops stores theirs,
// so a feature or an edit made this one's. A full leaf stores nothing, as
// a steep wall's under its top: ground, but for a crown's leaves.
fn of_no_slope(slot: u32, c: vec3<i32>) -> bool {
    if stored_leaf(slot, c) != NONE { return true; }
    let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
    return material_transmission(slot_material(mid_materials[slot * 64u + m] & 0xffu)) > 0.0;
}

// How deep in the ground point `o` of chunk `slot` (its cells) lies, by the
// samples of cell `c` it is in or beside: in cells, under 0 out of it. A
// cell of no stored leaf is all ground or all air.
fn smooth_depth(slot: u32, c: vec3<i32>, o: vec3<f32>) -> f32 {
    let index = stored_leaf(slot, c);
    if index == NONE { return select(-2.0, 2.0, solid_at(slot, c)); }
    return smooth_blend(smooth_cell(index, c), o - vec3<f32>(c)) / f32(SMOOTH_CELL);
}

// Whether chunk `slot`'s cells are the world's own, not coarser ones.
fn base_cells(slot: u32) -> bool {
    return key_level(chunk_keys[slot].x) == 0;
}

// Whether point `o` of chunk `slot` (its cells) is in the ground.
fn in_ground(slot: u32, o: vec3<f32>) -> bool {
    let c = vec3<i32>(floor(o));
    if !solid_at(slot, c) || !filled_at(slot, c, o - vec3<f32>(c)) { return false; }
    return !SMOOTH || smooth_depth(slot, c, o) >= 0.0;
}

// A hit cell's material from its leaf's (or mid's) two (`pair`: what a
// walk's hit carries): the surface's with air above it, the subsurface's
// under other cells. A ray entering by the top face (`from_above`) came
// through that air. Resolved once a ray has hit, not in the walk: its
// lookups in the chunk over (`solid_over`) inside the walk's loop cost the
// loop registers (+45% on a mountain's primary rays).
// A smooth world's is the one most of the ground has at `o` (in chunk
// `slot`'s cells).
fn shown_material(pair: u32, slot: u32, c: vec3<i32>, from_above: bool, o: vec3<f32>) -> u32 {
    // A Solid node's rock: its material alone.
    if (pair & ROCK_PAIR) != 0u { return pair & 0xffu; }
    if SMOOTH {
        let index = stored_leaf(slot, c);
        if index != NONE { return smooth_look(index, c, clamp(o - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0))).material; }
    }
    let own = cell_detail(slot, c);
    if own != 0u { return own; }
    return select((pair >> 8u) & 0xffu, pair & 0xffu, from_above || !solid_over(slot, c));
}

// Whether the cell over cell `c` of chunk `slot` is solid: in the chunk;
// over its top layer, in the node over it at its level (a chunk, or rock).
// (Counting a top layer's cells as under air drew the surface's material
// along every chunk layer a dug wall crosses.)
fn solid_over(slot: u32, c: vec3<i32>) -> bool {
    if c.z < 63 { return solid_at(slot, c + vec3<i32>(0, 0, 1)); }
    let key = chunk_keys[slot];
    return solid_in(find_entry(vec4<i32>(key.xyz, key.w + 1)), vec3<i32>(c.xy, 0));
}

// Whether cell `c` of the node of table entry `e` (NONE: none at that
// level) is solid: its chunk's cell, or its whole box when it is rock.
fn solid_in(e: u32, c: vec3<i32>) -> bool {
    if e == NONE { return false; }
    let v = chunk_table[e * 2u + 1u];
    let kind = entry_kind(v);
    if kind == KIND_SOLID { return true; }
    return v.x >= 0 && solid_at(bitcast<u32>(v.x), c);
}

// The normal of the ground hit at eye-relative `position` on face `axis`
// (`sign` 1 its positive side) of cell `cell` of chunk `slot` (axes `c`):
// the face's, or in a smooth world the surface's.
fn face_normal(slot: u32, cell: vec3<i32>, axis: u32, sign: u32, c: CellAxes, position: vec3<f32>) -> vec3<f32> {
    if SMOOTH {
        let key = chunk_keys[slot];
        let n = smooth_normal(slot, key, cell, cell_point(key, position), c, false);
        if dot(n, n) > 0.0 { return n; }
    }
    let axis_world = select(select(c.m2, c.m1, axis == 1u), c.m0, axis == 0u);
    return normalize(axis_world) * select(-1.0, 1.0, sign == 1u);
}

// The view ray through pixel `p` (unit length): from the eye, or along an
// orthographic view's axis.
fn pixel_ray(p: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    if ortho_view() { return params.ortho.xyz; }
    let ndc = vec2<f32>((f32(p.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(p.y) + 0.5) / f32(size.y) * 2.0);
    let far = params.inverse_view_proj * vec4<f32>(ndc, 0.5, 1.0);
    return normalize(far.xyz / far.w);
}

// Whether this draw is an orthographic view (the sun's: `ortho_view`
// views of `ChunkWorld::draw_sun_occlusion`), not the camera's.
fn ortho_view() -> bool {
    return params.ortho.x != 0.0 || params.ortho.y != 0.0 || params.ortho.z != 0.0;
}

// Where pixel `p`'s ray starts (eye-relative): the eye, or the orthographic
// view's near plane.
fn pixel_origin(p: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    if !ortho_view() { return vec3<f32>(0.0); }
    let ndc = vec2<f32>((f32(p.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(p.y) + 0.5) / f32(size.y) * 2.0);
    let near = params.inverse_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    return near.xyz / near.w;
}

// Eye-relative point `world`'s distance along its view ray.
fn ray_distance(world: vec3<f32>) -> f32 {
    if ortho_view() { return dot(world, params.ortho.xyz) - params.ortho.w; }
    return length(world);
}

// What a pixel with dither `r` does at a tile of `state` (`drawn::choice`):
// 1 shows it, 0 looks finer (an ancestor, or the coarse side of a switch
// between levels this pixel does not show), 2 coarser (the fine side).
// A fading tile's state holds the fade clock's tick it began at: the fade's
// progress q (of 1024) comes from this frame's tick (`eye_domain.w`).
fn choice(state: i32, r: i32) -> i32 {
    if state < 2 { return state; }
    let f = state - 2;
    // `r < 0`: deterministic cut for orthographic sun-occlusion pages (never
    // bake a cross-fade dither into the R32Float depth atlas).
    if r < 0 { return select(select(2, 0, (f & 2) != 0), 1, (f & 1) != 0); }
    let elapsed = (u32(params.eye_domain.w) - u32(f >> 2u)) & 0xfffffu;
    let q = i32(min(elapsed * 1024u / FADE_TICKSu, 1024u));
    if (r < q) == ((f & 1) != 0) { return 1; }
    return select(2, 0, (f & 2) != 0);
}

// A pixel's dither in [0, 1024) for switches between levels: interleaved
// gradient noise moved each frame, so TSR blends the two levels.
fn fade_dither(p: vec2<u32>) -> i32 {
    let shift = 5.588238 * f32(params.table.w % 64u);
    let q = vec2<f32>(p) + shift;
    return i32(fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y)) * 1024.0);
}

// What a ray meets at a cell: a drawn chunk (`slot`), or air to cross
// (LOST: off the drawn cut; ROCK: a Solid node of material `rock`, a hit
// where the ray enters), base cells [lo, hi) of its face, of `level`; `near`:
// the level the cut is at there, where the search for the next place starts
// (air grows far past it); `over`: the table entry of the node over it, where
// the search came through it.
struct Place {
    slot: u32,
    level: i32,
    lo: vec3<i32>,
    hi: vec3<i32>,
    rock: u32,
    near: i32,
    over: u32,
}

const LOST: i32 = 99;
const ROCK: i32 = 97;
// A walk's hit pair (`WalkEnd::material`) of a Solid node: its
// material in the low byte, no cell of a chunk to look up. (Chunk hits'
// pairs are masked to 16 bits: a leaf's word holds its neighbour's too.)
const ROCK_PAIR: u32 = 0x10000u;

// A table entry's kind (`drawn::KIND_*`) and content box ([lo, hi) in its
// node's cells; nothing when lo > hi).
const KIND_MIXED: i32 = 0;
const KIND_SOLID: i32 = 1;
// A bit of the kind word: a strict ancestor of the node is drawn
// (`drawn::UNDER_DRAWN`).
const UNDER_DRAWN: i32 = 16;

fn entry_kind(v: vec4<i32>) -> i32 {
    return v.z & 15;
}

fn unpack_corner(p: i32) -> vec3<i32> {
    return vec3<i32>(p & 127, (p >> 7u) & 127, (p >> 14u) & 127);
}

// No place for a ray at a cell: off the drawn cut, for reason `site` (counted
// by reason in counting builds, `TraceCounts::lost_sites`).
fn lost_at(site: u32) -> Place {
    LOST_SITE
    return Place(NONE, LOST, vec3<i32>(0), vec3<i32>(0), 0u, 0, NONE);
}

// The key of the node of `level` over base cell `cell` of `face`.
fn node_over(face: i32, level: i32, cell: vec3<i32>) -> vec4<i32> {
    return vec4<i32>(key_x(face, level), cell >> vec3<u32>(u32(level) + 6u));
}

// Chunk `slot`, the node of `level` over `cell`.
fn chunk_place(slot: i32, level: i32, cell: vec3<i32>) -> Place {
    let span = vec3<u32>(u32(level) + 6u);
    let lo = (cell >> span) << span;
    return Place(bitcast<u32>(slot), level, lo, lo + vec3<i32>(1 << span.x), 0u, level, NONE);
}

// The part of ancestor `level`'s box over `cell` its content box (`v`, its
// table value) leaves empty on the side `cell` is of it, base cells [lo, hi);
// nothing (lo = hi) where `cell` is in its content.
struct Slab {
    lo: vec3<i32>,
    hi: vec3<i32>,
}

fn empty_slab(v: vec4<i32>, level: i32, cell: vec3<i32>) -> Slab {
    let span = vec3<u32>(u32(level));
    let clo = unpack_corner(v.z >> 8u);
    let chi = unpack_corner(v.w);
    let p = (cell >> span) & vec3<i32>(63);
    var lo = vec3<i32>(0);
    var hi = vec3<i32>(64);
    if any(clo >= chi) {
    } else if p.z >= chi.z {
        lo.z = chi.z;
    } else if p.z < clo.z {
        hi.z = clo.z;
    } else if p.x >= chi.x {
        lo.x = chi.x;
    } else if p.x < clo.x {
        hi.x = clo.x;
    } else if p.y >= chi.y {
        lo.y = chi.y;
    } else if p.y < clo.y {
        hi.y = clo.y;
    } else {
        hi = lo;
    }
    let node = (cell >> (span + 6u)) << vec3<u32>(6u);
    return Slab((node + lo) << span, (node + hi) << span);
}

// The place at base cell `cell` of `face`, for a pixel of dither `r`,
// looked for from `start` (the level it is likely at: any finds it;
// `docs/chunk-octree.md`): the drawn node over the cell (up to the first
// entry of the cut, then finer through ancestors and the coarse side of
// switches this pixel does not show, coarser over their fine side), then
// its chunk, rock, or air. A refined node without an entry for the child
// there is air (an Empty node): its box, not grown (`open_air`).
fn node_at(face: i32, start: i32, cell: vec3<i32>, r: i32) -> Place {
    let top = i32(params.cut.x);
    var level = start;
    var e = find_entry(node_over(face, level, cell));
    // Mostly the next chunk of the same level.
    if e != NONE {
        let v = chunk_table[e * 2u + 1u];
        if v.x >= 0 && choice(v.y, r) == 1 { return chunk_place(v.x, level, cell); }
    }
    // Up to the cut: a node drawn, or an ancestor of drawn nodes (over the
    // roots' drawn nodes: air, an Empty root).
    while e == NONE && level < top {
        level += 1;
        e = find_entry(node_over(face, level, cell));
    }
    var empty = e == NONE;
    // Climbed to: no node of the level under it is over this cell.
    var bare = level > start;
    // An ancestor found climbing: a coarser node fading in over it may show
    // here (its finer side has no node over this point), when one over it
    // is drawn (else the search would climb every ancestor to the top for
    // nothing, whenever anything fades anywhere).
    if !empty && params.cut.y > 0u && chunk_table[e * 2u + 1u].y == 0 && (chunk_table[e * 2u + 1u].z & UNDER_DRAWN) != 0 {
        for (var over = level + 1; over <= top; over++) {
            let pe = find_entry(node_over(face, over, cell));
            if pe == NONE { break; }
            let state = chunk_table[pe * 2u + 1u].y;
            if state == 0 { continue; }
            if choice(state, r) == 1 {
                level = over;
                e = pe;
                bare = false;
            }
            break;
        }
    }
    // Up past ancestors (over the hidden fine side of a switch), down
    // through them.
    var over_air = NONE;
    var way = 0;
    for (var n = 0u; n < 32u && !empty; n++) {
        let state = chunk_table[e * 2u + 1u].y;
        var go = choice(state, r);
        if state == 0 && way > 0 { go = 2; }
        if go == 1 { break; }
        if go == 0 {
            // Finer: a missing child is air.
            if level <= 0 || way > 0 { return lost_at(0u); }
            way = -1;
            over_air = e;
        } else {
            if level >= top || way < 0 { return lost_at(1u); }
            way = 1;
        }
        level += way;
        if way < 0 && bare {
            empty = true;
            break;
        }
        e = find_entry(node_over(face, level, cell));
        if e == NONE {
            if way > 0 { return lost_at(2u); }
            empty = true;
        }
    }
    if !empty {
        let v = chunk_table[e * 2u + 1u];
        if entry_kind(v) == KIND_SOLID { return Place(NONE, ROCK, vec3<i32>(0), vec3<i32>(0), u32(v.w >> 24u) & 0xffu, level, NONE); }
        if v.x >= 0 { return chunk_place(v.x, level, cell); }
        over_air = NONE;
    }
    var air = chunk_place(-1, level, cell);
    air.over = over_air;
    return air;
}

// `air` (a box about base cell `cell` of `face` that nothing drawn is in)
// grown to the largest slab of an ancestor's box its content box leaves
// empty, of the coarsest ancestor whose content the cell is outside of. An
// ancestor's content holds its descendants', so the ancestors the cell is
// outside of are all those up to that one: after the first it is found by
// halving the levels over the air.
fn open_air(air: Place, face: i32, cell: vec3<i32>) -> Place {
    var out = air;
    // The finest level known to have the cell in its content.
    var inside = i32(params.cut.x) + 1;
    var at = air.level + 1;
    var e = air.over;
    while at < inside {
        if e == NONE { e = find_entry(node_over(face, at, cell)); }
        var slab = Slab(vec3<i32>(0), vec3<i32>(0));
        if e != NONE { slab = empty_slab(chunk_table[e * 2u + 1u], at, cell); }
        if slab.lo.x < slab.hi.x {
            out.level = at;
            out.lo = slab.lo;
            out.hi = slab.hi;
        } else {
            inside = at;
        }
        e = NONE;
        at = (out.level + inside + 1) >> 1u;
    }
    return out;
}

// `node_at`, air grown (`open_air`).
fn place_at(face: i32, start: i32, cell: vec3<i32>, r: i32) -> Place {
    let place = node_at(face, start, cell, r);
    if place.slot != NONE || place.level == LOST || place.level == ROCK { return place; }
    return open_air(place, face, cell);
}

// Where a walk ended: a hit (chunk, cell, the face it entered by and its
// side, material), or how far it went when it left the cut, ran out of
// boxes or reached its end (and the chunk it was in last; NONE past the
// ceiling, or where it met no chunk).
struct WalkEnd {
    hit: bool,
    t: f32,
    slot: u32,
    cell: vec3<i32>,
    axis: u32,
    sign: u32,
    // The hit's material pair (`Hit::material`).
    material: u32,
}

// A place in a chunk as the visibility buffer packs it: a cell, and the
// side of it a ray crossed.
fn pack_place(cell: vec3<i32>, axis: u32, up: bool) -> u32 {
    let c = vec3<u32>(clamp(cell, vec3<i32>(0), vec3<i32>(63)));
    return c.x | (c.y << 6u) | (c.z << 12u) | (axis << 18u) | (select(1u, 0u, up) << 20u);
}

// The straight pieces a ray's way through a chunk of `level` is walked in:
// from side to side of a chunk it bends from a line in the grid's cells by
// `params.planet.z` base cells' worth, a piece by its square root less
// (under a fiftieth of a cell: one piece but on the coarsest levels).
fn walk_pieces(level: i32) -> u32 {
    if PLANE_WORLD { return 1u; }
    return u32(clamp(ceil(sqrt(50.0 * params.planet.z * f32(1u << u32(level)))), 1.0, 32.0));
}

// From where on the ray org + t dir meets nothing more: over the volume's
// ceiling and rising (the squared radius q0 + 2 b t + t^2 only grows once
// b + t > 0; a plane's height q0 + b t once b > 0), or over everything drawn
// about it (`params.tops`): rising, its way out from the eye's vertical is
// less than what it was at org and as much again as it went across, so in
// each ring it can meet what stands there only until it leaves the ring or
// is over the ring's top, whichever is first, and in no ring past the last
// it left lower than its top.
fn clear_from(org: vec3<f32>, dir: vec3<f32>) -> f32 {
    let never = 3.0e38;
    var from_ceiling = never;
    if PLANE_WORLD {
        if dir.y > 0.0 { from_ceiling = max(-(params.ceiling.x + org.y) / dir.y, 0.0); }
    } else {
        let q0 = params.ceiling.x + 2.0 * params.up.w * dot(params.up.xyz, org) + dot(org, org);
        let b = params.up.w * dot(params.up.xyz, dir) + dot(org, dir);
        let root = sqrt(max(b * b - q0, 0.0));
        from_ceiling = max(select(root - b, -q0 / max(b + root, 1e-30), b > 0.0), 0.0);
    }
    let rise = dot(params.up.xyz, dir);
    if rise <= 1e-6 { return from_ceiling; }
    let height = dot(params.up.xyz, org);
    let away = length(org - params.up.xyz * height);
    let across = max(length(dir - params.up.xyz * rise), 1e-6);
    let first = FIRST_TOP * params.planet.y;
    var clear = 0.0;
    var into = 0.0;
    // (Past the ceiling no ring counts: the last's top is a coarse box's.)
    for (var n = 0u; n < 3u && into < from_ceiling; n++) {
        let radii = first * exp2(f32(4u * n)) * vec4<f32>(1.0, 2.0, 4.0, 8.0);
        var out = max((radii - away) / across, vec4<f32>(0.0));
        if n == 2u { out.w = never; }
        let over = (params.tops[n] - height) / rise;
        let entered = vec4<f32>(into, out.xyz);
        let needed = (over > entered) & (entered < vec4<f32>(from_ceiling));
        let until = select(vec4<f32>(0.0), min(over, out), needed);
        clear = max(clear, max(max(until.x, until.y), max(until.z, until.w)));
        into = out.w;
    }
    return min(from_ceiling, clear);
}

// The walk of ray org + t dir (org eye-relative, dir unit) from t_start to
// t_end through the drawn cut, for a pixel of dither `r`, over at most
// `boxes` boxes (`counted`: in the counting build's counters, as `pixel`):
// from the box of the cut the ray starts in, chunk or air, into the one
// across the side it leaves by, and so on. It starts looking for its first
// box at `level`; `from_slot` is the chunk it comes from (NONE: none
// known), which a hit on rock met before any chunk shows in. A box is
// left when `grid_exit` says, into the cell across that side, whatever
// `t` rounds to: the walk needs no box to agree with the next.
fn walk(org: vec3<f32>, dir: vec3<f32>, t_start: f32, t_end: f32, r: i32, boxes: u32, from_level: i32, from_slot: u32, counted: bool, pixel: vec2<u32>) -> WalkEnd {
    // Past there it meets nothing more: it ends, t -1.
    let clear = clear_from(org, dir);
    var spot = grid_spot(org, dir, t_start);
    var t = t_start;
    var level = from_level;
    // The chunk the ray was in last, the cell of it it left and the side it
    // crossed: what it meets under a tile's chunks or in rock is shown there.
    var slot = from_slot;
    var last = pack_place(vec3<i32>(0), 2u, false);
    var chunk = 0u;
    for (; chunk < boxes; chunk++) {
        if t >= clear { return WalkEnd(false, -1.0, NONE, vec3<i32>(0), 0u, 0u, 0u); }
        // Off a plane's edge: in by its side, or past it for good.
        if !spot.ok {
            let ray = grid_ray(spot.face, org, dir);
            let side = plane_enter(ray, t);
            if side.t >= t_end { return WalkEnd(false, -1.0, NONE, vec3<i32>(0), 0u, 0u, 0u); }
            t = side.t;
            let n = i32(params.table.y);
            let at = grid_at(ray, t);
            var cell = ray.cell + vec3<i32>(floor(at));
            cell = vec3<i32>(clamp(cell.xy, vec2<i32>(0), vec2<i32>(n - 1)), cell.z);
            cell[side.axis] = select(n - 1, 0, side.up);
            spot = Spot(spot.face, cell, at, true);
            last = pack_place(vec3<i32>(0), side.axis, side.up);
        }
        WCOUNT(3)
        var box = node_at(spot.face, level, spot.cell, r);
        if box.level == LOST {
            WCOUNT(10)
            LOST_PIXEL
            break;
        }
        if box.level == ROCK {
            // Rock: a hit where the ray enters.
            ROCK_END
            return WalkEnd(true, t, slot, vec3<i32>(vec3<u32>(last, last >> 6u, last >> 12u) & vec3<u32>(63u)), (last >> 18u) & 3u, (last >> 20u) & 1u, ROCK_PAIR | box.rock);
        }
        TRACE_PIXEL
        level = box.near;
        if box.slot != NONE {
            slot = box.slot;
            // Over or under a chunk's occupied layers is air as beside it is:
            // crossed with the air about the chunk, not chunk by chunk.
            let occupied = statics[slot].box;
            let layers = vec2<i32>(vec2<f32>(floor(occupied.x), ceil(occupied.y))) << vec2<u32>(u32(level));
            let z = spot.cell.z - box.lo.z;
            if z < layers.x || z >= layers.y {
                last = pack_place((spot.cell - box.lo) >> vec3<u32>(u32(level)), 2u, false);
                box.slot = NONE;
                if z < layers.x { box.hi.z = box.lo.z + layers.x; } else { box.lo.z += layers.y; }
            }
        }
        if box.slot == NONE { box = open_air(box, spot.face, spot.cell); }
        let ray = grid_ray(spot.face, org, dir);
        // A coarse tile can reach past its face's edge: its columns there
        // are empty, and what lies across the edge is the next face's.
        let hi = vec3<i32>(min(box.hi.xy, vec2<i32>(i32(params.table.y))), box.hi.z);
        let out = grid_exit(ray, box.lo, hi, t);
        var at = spot.at;
        if box.slot != NONE {
            let base = vec3<f32>(ray.cell - box.lo);
            let scale = 1.0 / f32(1u << u32(level));
            let z = statics[slot].box.xy;
            let top = chunk_meta[slot].top;
            let pieces = walk_pieces(level);
            var axis = (last >> 18u) & 3u;
            var ta = t;
            var a = clamp((base + at) * scale, vec3<f32>(0.0), vec3<f32>(64.0));
            for (var piece = 1u; piece <= pieces; piece++) {
                let tb = select(mix(t, out.t, f32(piece) / f32(pieces)), out.t, piece == pieces);
                at = grid_at(ray, tb);
                let to = clamp((base + at) * scale, vec3<f32>(0.0), vec3<f32>(64.0));
                if ta < tb && ta < t_end {
                    // Over the chunk's occupied layers, and only under its
                    // plane over its solid cells.
                    let d = (to - a) / (tb - ta);
                    let layers = (z - a.z) / select(d.z, 1e-30, d.z == 0.0);
                    var t0 = min(layers.x, layers.y);
                    if t0 > 0.0 { axis = 2u; }
                    t0 = max(t0, 0.0);
                    var t1 = min(max(layers.x, layers.y), min(tb, t_end) - ta);
                    let s0 = a.z - top.x * a.x - top.y * a.y - top.z;
                    let ds = d.z - top.x * d.x - top.y * d.y;
                    if ds > 0.0 { t1 = min(t1, -s0 / ds); } else if ds < 0.0 { t0 = max(t0, -s0 / ds); } else if s0 > 0.0 { t1 = t0; }
                    if t1 > t0 {
                        let h = trace_chunk(slot, a, d, t0, t1, axis, vec2<i32>(z), counted);
                        if h.hit { return WalkEnd(true, ta + h.t, slot, h.cell, h.axis, select(1u, 0u, h.positive), h.material); }
                        axis = h.axis;
                    }
                }
                ta = tb;
                a = to;
            }
            last = pack_place(vec3<i32>(floor(a)), out.axis, out.up);
        } else {
            at = grid_at(ray, out.t);
            last = (last & 0x3ffffu) | (pack_place(vec3<i32>(0), out.axis, out.up));
        }
        t = out.t;
        if t >= t_end { break; }
        // The cell across the side it leaves by.
        var cell = clamp(ray.cell + vec3<i32>(floor(at)), box.lo, hi - 1);
        cell[out.axis] = select(box.lo[out.axis] - 1, hi[out.axis], out.up);
        spot = on_face(Spot(spot.face, cell, at, true), org, dir, t);
    }
    WCOUNT(8)
    WCOUNT_BOXES
    return WalkEnd(false, t, slot, vec3<i32>(0), 0u, 0u, 0u);
}

// The level nodes near eye-relative point `p` are likely drawn at: where a
// search for its place starts (`place_at`: any level finds it).
fn level_near(p: vec3<f32>) -> i32 {
    return i32(clamp(log2(max(length(p) / (1000.0 * params.planet.y), 1.0)), 0.0, f32(params.cut.x)));
}

// Where a ray enters this volume within `t_end` (the start where it starts
// in it), or -1: a sphere's ceiling ball, a plane's band between its bottom
// and its ceiling within its edges (`params.ceiling`). Any ray sees the
// volume by the walk from there: points of other volumes, the ray streams'
// rays (8), from anywhere.
fn enter_volume(org: vec3<f32>, dir: vec3<f32>, t_end: f32) -> f32 {
    var t0 = 0.0;
    var t1 = t_end;
    if PLANE_WORLD {
        let ray = grid_ray(PLANE_FACE, org, dir);
        let voxel = params.planet.y;
        let first = (vec2<f32>(-ray.cell.xy) - ray.frac.xy) * voxel;
        let lo = vec3<f32>(first, -params.ceiling.z);
        let hi = vec3<f32>(first + f32(params.table.y) * voxel, -params.ceiling.x);
        let o = vec3<f32>(ray.px, ray.c);
        let d = vec3<f32>(ray.dx, ray.b);
        for (var a = 0u; a < 3u; a++) {
            if d[a] == 0.0 {
                if o[a] < lo[a] || o[a] > hi[a] { return -1.0; }
                continue;
            }
            let ta = (lo[a] - o[a]) / d[a];
            let tb = (hi[a] - o[a]) / d[a];
            // Into the cells it enters (rounding would place it beside).
            t0 = max(t0, min(ta, tb) + select(0.0, 1e-3 * voxel / abs(d[a]), min(ta, tb) > 0.0));
            t1 = min(t1, max(ta, tb));
        }
    } else {
        // |c|^2 less the ball's squared radius from the eye's
        // (`params.ceiling.x`, from f64).
        let e = params.up.xyz * params.up.w;
        let b = dot(e, dir) + dot(org, dir);
        let c = params.ceiling.x + 2.0 * dot(e, org) + dot(org, org);
        let disc = b * b - c;
        if disc < 0.0 { return -1.0; }
        let s = sqrt(disc);
        t0 = max(t0, -b - s);
        t1 = min(t1, -b + s);
    }
    return select(-1.0, t0, t1 > t0);
}

// The camera's rays all start at the eye: their origin is a constant zero
// the walk folds away (3% of its instructions, and registers);
// orthographic views' (`ortho_view`) start on their near plane.
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = rect_id(gid, 1u);
    trace_pixel(id, false);
}

@compute @workgroup_size(8, 8)
fn trace_ortho(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = rect_id(gid, 1u);
    trace_pixel(id, true);
}

// Ray parameter interval `[t_min, t_max]` kept by `params.clip_plane`
// (points with `dot(p, cp.xyz) + cp.w >= 0` are kept).
fn clip_interval(dir: vec3<f32>) -> vec2<f32> {
    let cp = params.clip_plane;
    if dot(cp.xyz, cp.xyz) == 0.0 { return vec2<f32>(0.0, 1e30); }
    let a = dot(dir, cp.xyz);
    let b = cp.w;
    if abs(a) <= 1e-6 {
        return select(vec2<f32>(1e30, 0.0), vec2<f32>(0.0, 1e30), b >= 0.0);
    }
    let t = -b / a;
    if a > 0.0 { return vec2<f32>(max(t, 0.0), 1e30); }
    return vec2<f32>(0.0, t);
}

// Pixel `id.xy`'s round of the trace (`ortho`: an orthographic view).
fn trace_pixel(id: vec3<u32>, ortho: bool) {
    let size = textureDimensions(seed);
    if id.x >= size.x || id.y >= size.y { return; }
    let p = vec2<i32>(id.xy);
    let exit = textureLoad(out_exits, p).r;
    if exit < 0.0 { return; }
    if exit == 0.0 && params.volume.y == 0u {
        textureStore(out_visibility, p, vec4<u32>(0xffffffffu, 0u, 0u, 0u));
        textureStore(out_distance, p, vec4<f32>(0.0));
        if plain_colour() { textureStore(out_colour, p, vec4<f32>(0.0)); }
    }
    let dir = pixel_ray(id.xy, size);
    let clip = clip_interval(dir);
    if !ortho && clip.x >= clip.y {
        textureStore(out_exits, p, vec4<f32>(-1.0));
        return;
    }
    // A later volume's pass: only a hit nearer than an earlier volume's.
    var limit = 1e30;
    if params.volume.y > 0u {
        let hit = textureLoad(out_distance, p).r;
        if hit > 0.0 { limit = hit; }
    }
    // Under the ground (a cave, a dig) the first round walks from the eye
    // itself: the chunks around it may be air or hold it under their
    // occupied layers, and the rock beside them has no box, so a ray seeded
    // by the boxes would start past them. Rock at the eye: the boxes.
    let r = select(fade_dither(id.xy), -1, ortho);
    if exit == 0.0 && params.cut.z != NONE && !ortho && clip.x <= 0.0 {
        let from_eye = walk(vec3<f32>(0.0), dir, 0.0, min(limit, clip.y), r, 96u, 0, params.cut.z, true, id.xy);
        if from_eye.hit && from_eye.t > 0.0 {
            store_hit(p, from_eye, dir, dir * from_eye.t);
            return;
        }
        if !from_eye.hit {
            textureStore(out_exits, p, vec4<f32>(select(from_eye.t + 1e-4, -1.0, from_eye.t < 0.0 || from_eye.t >= min(limit, clip.y))));
            return;
        }
    }
    var box = textureLoad(seed, p, 0).x;
    // No box left: the sky.
    if box == NONE {
        textureStore(out_exits, p, vec4<f32>(-1.0));
        return;
    }
    // Its nearest box past its mesh: hidden.
    if (box & BEHIND_MESH) != 0u {
        textureStore(out_exits, p, vec4<f32>(-1.0));
        return;
    }
    let inside = (box & INSIDE_SEED) != 0u;
    box &= ~INSIDE_SEED;
    COUNT(0)
    let org = select(vec3<f32>(0.0), pixel_origin(id.xy, size), ortho);
    var t_prev = max(max(exit, params.sun.w), select(0.0, clip.x, !ortho));
    // Past the pixel's mesh or clip plane nothing is seen: its ray ends there.
    var t_end = select(1e30, clip.y, !ortho);
    if !ortho {
        let mesh = mesh_point(id.xy, size);
        if mesh.w > 0.0 { t_end = min(t_end, length(mesh.xyz) * MESH_MARGIN); }
    }
    if t_prev >= min(limit, t_end) {
        textureStore(out_exits, p, vec4<f32>(-1.0));
        return;
    }
    // From where the ray enters the seed's box (or where it starts, seeded
    // from inside one): the drawn cut there. A box reaches past its cells,
    // over its neighbours', and both levels of a switch are drawn: what the
    // ray meets first there is the cut's to say.
    let level = key_level(chunk_keys[box].x);
    if !inside {
        t_prev = max(t_prev, seed_enter(box, org, dir));
    }
    let end = walk(org, dir, t_prev, min(limit, t_end), r, 128u, level, box, true, id.xy);
    if !end.hit {
        // At its mesh: resolved.
        if end.t >= t_end {
            textureStore(out_exits, p, vec4<f32>(-1.0));
            return;
        }
        // Unresolved: the next round seeds the boxes beyond (none past
        // the ceiling, the sky, or an earlier volume's hit).
        textureStore(out_exits, p, vec4<f32>(select(end.t + 1e-4, -1.0, end.t < 0.0 || end.t >= limit)));
        return;
    }
    COUNT(2)
    store_hit(p, end, dir, org + dir * end.t);
}

// Pixel `p`'s hit `end` (its ray along `dir`) at eye-relative `at`:
// visibility, distance and the plain colour.
fn store_hit(p: vec2<i32>, end: WalkEnd, dir: vec3<f32>, at: vec3<f32>) {
    textureStore(out_exits, p, vec4<f32>(-1.0));
    let c = cell_axes(end.slot, end.cell);
    let o = cell_point(chunk_keys[end.slot], at);
    let material = shown_material(end.material, end.slot, end.cell, end.axis == 2u && end.sign == 1u, o);
    // The material uses seven bits (`MATERIAL_SLOTS`); the four spare high
    // bits retain a quantized primary-walk cost for publish().
    let packed_cost = min(heat / 12u, 15u);
    let packed_cell = u32(end.cell.x) | (u32(end.cell.y) << 6u) | (u32(end.cell.z) << 12u)
        | (end.axis << 18u) | (end.sign << 20u) | (material_slot(material) << 21u)
        | (packed_cost << 28u);
    textureStore(out_visibility, p, vec4<u32>(end.slot, packed_cell, 0u, 0u));
    textureStore(out_distance, p, vec4<f32>(end.t, 0.0, 0.0, 0.0));
    if !plain_colour() { return; }
    let normal = face_normal(end.slot, end.cell, end.axis, end.sign, c, at);
    let light = 0.25 + 0.75 * max(dot(normal, params.sun.xyz), 0.0);
    var colour = face_colour(material, face_of(end.axis, end.sign));
    if debug_mode() == 1u {
        let uv = voxel_face_uv(end.cell, end.axis, o);
        colour = textureSampleLevel(uv_reference_texture, uv_reference_sampler, uv, 0.0).rgb / light;
    } else if debug_mode() == 32u {
        // Steps: red to 64, yellow to 128, white to 192.
        let h = f32(heat) / 64.0;
        colour = clamp(vec3<f32>(h, h - 1.0, h - 2.0), vec3<f32>(0.0), vec3<f32>(1.0)) / light;
    } else if voxel_levels_debug() {
        colour = level_colour(u32(key_level(chunk_keys[end.slot].x)) & 31u);
    }
    textureStore(out_colour, p, vec4<f32>(colour * light, 1.0));
}

// ---- 3. Publish ----

@group(1) @binding(4) var hit_distance: texture_2d<f32>;

@vertex
fn resolve_vertex(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// An orthographic view's rays to trace (`trace_view`'s open rects, the
// rest resolved): unresolved.
@fragment
fn exits_open() -> @location(0) f32 {
    return 0.0;
}

@group(1) @binding(7) var hit_visibility: texture_2d<u32>;
@group(1) @binding(14) var hit_normal: texture_2d<f32>;
// The sky's visibility, denoised (`filter_last`).
@group(1) @binding(28) var hit_sky: texture_2d<f32>;
@group(1) @binding(25) var uv_reference_texture: texture_2d<f32>;
@group(1) @binding(26) var uv_reference_sampler: sampler;

// ---- Appearance ----

// A voxel's side (m), for `chunk_look.wgsl`.
fn voxel_side() -> f32 {
    return params.planet.y;
}

// How far a cell of chunk key `key` spanning `projected` pixels is coarser
// than its cut wants (0 to 1): the cut keeps every level but the finest at
// `params.cut.w` pixels a cell or less, so a larger one is a tile still
// refining (an eye dropped from orbit, a slow frame's generation). It reads
// as the ground it stands for, not as the box it is: lit by the slope,
// without its own pigment, edges or corner shading. Finest cells keep their
// voxel look at any size.
fn under_refined(key: vec4<i32>, projected: f32) -> f32 {
    if (key_level(key.x)) == 0 { return 0.0; }
    return smoothstep(1.5, 4.0, projected / bitcast<f32>(params.cut.w));
}

// A pixel's width (m) at distance `t` along pixel `q`'s ray.
fn pixel_width(q: vec2<u32>, size: vec2<u32>, t: f32) -> f32 {
    return t * length(pixel_ray(q + vec2<u32>(1u, 0u), size) - pixel_ray(q, size));
}

// Whether cell `c` (in chunk `slot`'s cells, possibly past them: then in
// the drawn chunk of its level there) is solid.
fn solid_near(slot: u32, key: vec4<i32>, c: vec3<i32>) -> bool {
    if all(c >= vec3<i32>(0)) && all(c <= vec3<i32>(63)) { return solid_at(slot, c); }
    let at = key.yzw * 64 + c;
    return solid_in(find_entry(vec4<i32>(key.x, at >> vec3<u32>(6u))), at & vec3<i32>(63));
}

fn voxel_noise_params(at: LookPoint, c: CellAxes) -> NoiseParams {
    // The cell centre's noise-domain point: the same patches on every face
    // of it. Smooth ground has no voxels to tell apart: its own point's.
    var centre = at.position;
    if !SMOOTH { centre = cell_centre(c, at.cell, at.local, at.position); }
    let p = params.eye_domain.xyz + vec3<i32>(floor(params.eye_domain_frac.xyz + centre / DOMAIN_UNIT));
    if SMOOTH { return NoiseParams(p, 0.0, 1.0, 0.0); }
    // Each voxel's own brightness and hue (by its place in the grid: the
    // same from everywhere), shared with 0.4 m clumps around it.
    let v = at.base_cell;
    let clump = f32(noise(p, 5u, 0x3a1f9e27u)) / f32(NOISE_ONE);
    let mosaic = mosaic_weight(at.projected) * at.smooth_ground;
    let shade = 0.6 * (f32(hash3(v.x, v.y, v.z, 0x68bc21ebu) & 255u) / 255.0 - 0.5) + 0.4 * clump;
    let pigment = 1.0 + voxel_materials.detail.y * shade * mosaic;
    let hue = 0.6 * (f32(hash3(v.x, v.y, v.z, 0x1b873593u) & 255u) / 255.0 - 0.5) + 0.4 * clump;
    return NoiseParams(p, mosaic, pigment, hue);
}

// Single stored-leaf probe for neighbor `(leaf_u, leaf_v)` along face axes
// `(across_u, across_v)` near `cell[axis]` (0 when empty or out of bounds).
fn leaf_neighbor_mat(
    slot: u32,
    leaf_u: i32,
    leaf_v: i32,
    cell: vec3<i32>,
    across_u: u32,
    across_v: u32,
    top: bool,
) -> u32 {
    if leaf_u < 0 || leaf_u > 15 || leaf_v < 0 || leaf_v > 15 { return 0u; }
    var nb = cell;
    nb[across_u] = leaf_u * 4 + 2;
    nb[across_v] = leaf_v * 4 + 2;
    // The surface is not level: on a slope the neighbouring leaf at this
    // cell's height is air (above the ground) or buried (below it), and the
    // leaf that shows the ground there is one leaf along the face's axis
    // (the axis that is neither across_u nor across_v), above it or below.
    var idx = stored_leaf(slot, nb);
    if idx == NONE {
        let axis_of_face = 3u - across_u - across_v;
        var probe = nb;
        probe[axis_of_face] = nb[axis_of_face] + 4;
        idx = stored_leaf(slot, probe);
        if idx != NONE {
            nb = probe;
        } else {
            probe[axis_of_face] = nb[axis_of_face] - 4;
            idx = stored_leaf(slot, probe);
            if idx != NONE { nb = probe; }
        }
    }
    if idx == NONE { return 0u; }
    if slot_details[slot] != 0u {
        let own = leaf_detail(idx, nb);
        if own != 0u { return material_slot(own); }
    }
    let pair = leaf_pair(idx);
    let shown = select((pair >> 8u) & 0xffu, pair & 0xffu, top || !solid_over(slot, nb));
    return select(0u, material_slot(shown), shown != 0u);
}

// Renderer-wide debug mode (`params.debug.x` & 0xff): 32 the voxel trace's
// cost, 34 the levels drawn, 35 the levels over the left half.
fn debug_mode() -> u32 {
    return params.debug.x & 0xffu;
}

fn voxel_levels_debug() -> bool {
    return debug_mode() == 34u || debug_mode() == 35u;
}

fn voxel_levels_half_debug() -> bool {
    return debug_mode() == 35u;
}

// Whether the walks write the plain colour target (bit 8 of
// `params.debug.x`: a world drawn alone; a host's gbuffer takes the
// published surface instead).
fn plain_colour() -> bool {
    return (params.debug.x & 0x100u) != 0u;
}

// Cosine of the sun's angular radius (the atmosphere's, else the host's):
// sizes the disc that occlusion pages answer (`sun_disc_sine`).
fn sun_disk_cos() -> f32 {
    return select(cos(params.sky.y), params.sky.z, params.sky.z > 0.99);
}

fn voxel_face_uv(cell: vec3<i32>, axis: u32, o: vec3<f32>) -> vec2<f32> {
    let in_cell = voxel_in_cell(cell, o);
    if axis == 0u {
        return in_cell.yz;
    }
    if axis == 1u {
        return in_cell.xz;
    }
    return in_cell.xy;
}

// A level's colour (`HELIO_VOXEL_CHUNKS_LEVELS`, environment-only diagnostic).
fn level_colour(level: u32) -> vec3<f32> {
    // A switch, not an array lookup (see `face_n`).
    switch level & 7u {
        case 0u: { return vec3<f32>(0.9, 0.2, 0.2); }
        case 1u: { return vec3<f32>(0.9, 0.6, 0.1); }
        case 2u: { return vec3<f32>(0.8, 0.9, 0.1); }
        case 3u: { return vec3<f32>(0.2, 0.8, 0.2); }
        case 4u: { return vec3<f32>(0.1, 0.8, 0.8); }
        case 5u: { return vec3<f32>(0.2, 0.3, 0.9); }
        case 6u: { return vec3<f32>(0.6, 0.2, 0.9); }
        default: { return vec3<f32>(0.9, 0.2, 0.7); }
    }
}

// Point `o` (a chunk's cells) in cell `cell`, in the cell's own coordinates
// ([0, 1]^3).
fn voxel_in_cell(cell: vec3<i32>, o: vec3<f32>) -> vec3<f32> {
    return clamp(o - vec3<f32>(cell), vec3<f32>(0.0), vec3<f32>(1.0));
}

// The frame's surface (`//!use frame_surface`) of face `axis` (`sign` 1 its
// positive side) of hit cell `cell` of chunk `slot`, of `material` (the
// material shown there), at eye-relative `position` (volume frame) seen
// along unit `view`, lit with unit normal `shading` (volume frame: the
// face rule's, `face_rule`/`face_lit`), by a footprint `pixel_m` wide.
// The one shading of a terrain face: the G-buffer's publish writes it at a
// pixel's footprint, the ray streams' `Full` surfaces at a ray's. The
// materials' colour and patches, the cell's pigment, corner occlusion,
// edges and bilinear leaf filtering (`surface_look`), the host's scene
// materials (textures, normal maps, occlusion: `voxel_scene_surface`), the
// shore's swash, full metallic workflow, emission and two-sided foliage
// transmission. The occlusion of the sky (the publish's screen samples) is
// the caller's.
fn voxel_surface(slot: u32, cell: vec3<i32>, axis: u32, sign: u32, material: u32, position: vec3<f32>, view: vec3<f32>, shading: vec3<f32>, pixel_m: f32) -> SurfaceData {
    let c = cell_axes(slot, cell);
    let key = chunk_keys[slot];
    let projected = length(c.m0) / max(pixel_m, 1e-6);
    let local = cell_point(key, position);
    let smooth_ground = 1.0 - under_refined(key, projected);
    let voxel_px = params.planet.y / max(pixel_m, 1e-6);
    let detail = surface_detail(slot, key, cell, axis, sign, local, pixel_m, projected, smooth_ground);
    let base_mat = material_slot(material);
    // A footprint along the face over its width (the view's slant).
    let slant = 1.0 / max(abs(dot(shading, view)), 1.0 / 16.0);
    let at = LookPoint(cell, u32(key_level(key.x)) & 31u, key.yzw * 64 + cell, voxel_in_cell(cell, local), local, position,
        to_world(position).xz, pixel_m, slant, projected, smooth_ground);
    let np = voxel_noise_params(at, c);
    var look: Look;
    if SMOOTH {
        look = smooth_ground_look(slot, base_mat, at, np, shading, c);
    } else {
        look = material_look(base_mat, axis, sign, at, np, shading, c);
    }
    var albedo = look.albedo;
    var roughness = look.roughness;
    var metallic = look.metallic;
    var emissive = look.emissive;
    var transmitted = look.transmitted;
    var normal = look.normal;

    // Lightweight 2-neighbor leaf filtering once cells shrink below ~3 pixels.
    // Smooth ground blends its corners' materials already.
    let filtered = 1.0 - smoothstep(1.0, 3.0, projected);
    if !SMOOTH && filtered > 0.0 {
        let across_u = select(select(0u, 2u, axis == 1u), 1u, axis == 0u);
        let across_v = select(select(1u, 0u, axis == 1u), 2u, axis == 0u);
        let top = axis == 2u && sign == 1u;
        let leaf_pos = (vec2<f32>(local[across_u], local[across_v]) - 2.0) * 0.25;
        let my_leaf = vec2<i32>(cell[across_u] >> 2u, cell[across_v] >> 2u);
        let d = clamp(leaf_pos - vec2<f32>(my_leaf), vec2<f32>(-0.5), vec2<f32>(0.5));
        let du_step = select(-1, 1, d.x >= 0.0);
        let dv_step = select(-1, 1, d.y >= 0.0);
        var wu = abs(d.x) * filtered;
        var wv = abs(d.y) * filtered;
        var mu = 0u;
        var mv = 0u;
        if wu > 0.01 {
            mu = leaf_neighbor_mat(slot, my_leaf.x + du_step, my_leaf.y, cell, across_u, across_v, top);
            if mu == 0u || mu == base_mat { wu = 0.0; }
        } else {
            wu = 0.0;
        }
        if wv > 0.01 {
            mv = leaf_neighbor_mat(slot, my_leaf.x, my_leaf.y + dv_step, cell, across_u, across_v, top);
            if mv == 0u || mv == base_mat { wv = 0.0; }
        } else {
            wv = 0.0;
        }
        let w_tot = wu + wv;
        if w_tot > 0.0 {
            let scale = select(1.0, filtered / w_tot, w_tot > filtered);
            let wu_s = wu * scale;
            let wv_s = wv * scale;
            let w_self = 1.0 - wu_s - wv_s;
            let face = face_of(axis, sign);
            let tint = clamp(albedo / max(face_colour(base_mat, face), vec3<f32>(1e-4)), vec3<f32>(0.5), vec3<f32>(1.5));
            albedo *= w_self;
            roughness *= w_self;
            metallic *= w_self;
            emissive *= w_self;
            transmitted *= w_self;
            for (var k = 0u; k < 2u; k++) {
                let wk = select(wv_s, wu_s, k == 0u);
                let mk = select(mv, mu, k == 0u);
                if wk > 0.0 {
                    let nb_row = slot_material(mk);
                    let nb_base = nb_row.base_color.rgb;
                    let nb_albedo = face_colour(mk, face) * tint;
                    let nb_emissive = nb_albedo * select(vec3<f32>(0.0), nb_row.emissive.rgb / nb_base, nb_base > vec3<f32>(0.0)) * nb_row.emissive.w;
                    albedo += nb_albedo * wk;
                    roughness += nb_row.roughness_metallic.x * wk;
                    metallic += clamp(nb_row.roughness_metallic.y, 0.0, 1.0) * wk;
                    emissive += nb_emissive * wk;
                    transmitted += material_transmitted(nb_row, nb_albedo) * wk;
                }
            }
        }
    }

    if dot(detail.bevel, detail.bevel) > 0.0 {
        let u_dir = normalize(select(c.m0, c.m1, axis == 0u));
        let v_dir = normalize(select(c.m2, c.m1, axis == 2u));
        normal = normalize(normal + u_dir * detail.bevel.x + v_dir * detail.bevel.y);
    }

    // Micro-staircase specular anti-aliasing across coarse LOD transitions.
    if !SMOOTH {
        let axis_world = select(select(c.m2, c.m1, axis == 1u), c.m0, axis == 0u);
        let face_n = normalize(axis_world) * select(-1.0, 1.0, sign == 1u);
        let coarse_blend = max(under_refined(key, projected), 1.0 - smoothstep(1.0, 3.0, voxel_px));
        let cos_step = dot(face_n, shading);
        let step_sin2 = max(1.0 - cos_step * cos_step, 0.0);
        roughness = sqrt(clamp(roughness * roughness + 0.35 * step_sin2 * coarse_blend, 0.0, 1.0));
    }

    // The land-side half of Ultra-Water's shared shore phase: an advancing
    // bore darkens and smooths the sand, with a narrow foam edge and a drying
    // wet line. The optional scene-material shader evaluates the shared field.
    if SMOOTH || (axis == 2u && sign == 1u) {
        let wetness = clamp(look.swash.z, 0.0, 1.0);
        let film = clamp(look.swash.x / 0.08, 0.0, 1.0);
        let edge_foam = clamp(look.swash.y, 0.0, 1.0);
        albedo *= mix(1.0, 0.62, max(film, wetness * 0.55));
        albedo = mix(albedo, vec3<f32>(0.78, 0.84, 0.84), edge_foam * 0.72);
        roughness = mix(roughness, 0.09, max(film, wetness * 0.8));
    }
    return voxel_surface_data(albedo, to_world(normal), roughness, metallic, emissive, transmitted, detail.ao * look.occlusion);
}

// `GBufferDepthOutput`: the frame's G-buffer targets and the depth
// (`//!use gbuffer_output`).

// The hits the frame shows, over the meshes' gbuffer. Which those are was
// decided once, by `shadow` against the meshes' depth (`mesh_point`): a hit
// with a mesh in front of it, or none, has a zero normal. The pipeline
// writes the depth without testing it (`Always`): a second decision by the
// depth test could disagree with the first, and on NVIDIA's Vulkan driver
// (616.64, RTX 3060) it did, whole runs at a time: this pass's depth test
// read a depth surface that a copy of it read correctly the moment before,
// let the hits through over every mesh in front (the meadow became the turf
// behind it with `shadow`'s zero normal: black grass) and left the depth
// garbage (runs of eight equal texels, the sky's too).
// The surface the trace hit at a pixel, its point relative to the eye, and
// the velocity of a point that moves by itself (zero otherwise). Discards a
// pixel with no hit of the drawn volume.
struct Published {
    surface: SurfaceData,
    position: vec3<f32>,
    velocity: vec2<f32>,
}

fn published(pixel: vec4<f32>) -> Published {
    let p = vec2<i32>(pixel.xy);
    let v = textureLoad(hit_visibility, p, 0).xy;
    let shading = textureLoad(hit_normal, p, 0);
    if v.x == NONE || !ours(v.x) || dot(shading.xyz, shading.xyz) == 0.0 { discard; }
    let t = textureLoad(hit_distance, p, 0).r;
    let size = textureDimensions(hit_distance);
    let position = pixel_ray(vec2<u32>(pixel.xy), size) * t;
    let clip = params.view_proj * vec4<f32>(position, 1.0);
    let axis = (v.y >> 18u) & 3u;
    let sign = (v.y >> 20u) & 1u;
    let material = (v.y >> 21u) & 127u;
    let cell = vec3<i32>(vec3<u32>(v.y, v.y >> 6u, v.y >> 12u) & vec3<u32>(63u));
    // The face's surface at the pixel's width there (`voxel_surface`, as a
    // ray's `Full` surface takes it at the ray's footprint), lit with the
    // shading pass's normal (in the volume's frame: the cell's axes).
    var surface = voxel_surface(v.x, cell, axis, sign, material, position, normalize(position), to_local(shading.xyz), pixel_width(vec2<u32>(pixel.xy), size, t));
    // And the sky's share where the screen casts sky rays (its samples,
    // denoised): union of local voxel/material AO and sky visibility so
    // concave 1-voxel terrace risers are not double-darkened by overlapping
    // occluders at the same scale.
    if params.sky.x >= 0.0 { surface.ao = min(surface.ao, textureLoad(hit_sky, p, 0).r); }
    // Diagnostics: the colour, and what the face lets through with it.
    var debug_albedo = vec3<f32>(-1.0);
    if debug_mode() == 32u {
        let h = f32((v.y >> 28u) & 15u) * 12.0 / 64.0;
        debug_albedo = clamp(vec3<f32>(h, h - 1.0, h - 2.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if debug_mode() == 1u {
        debug_albedo = textureSample(uv_reference_texture, uv_reference_sampler, voxel_face_uv(cell, axis, cell_point(chunk_keys[v.x], position))).rgb;
    }
    // Environment-only level diagnostics (`HELIO_VOXEL_CHUNKS_LEVELS`).
    if voxel_levels_debug() && (!voxel_levels_half_debug() || p.x < i32(size.x / 2u)) {
        debug_albedo = level_colour(u32(key_level(chunk_keys[v.x].x)) & 31u);
    }
    if debug_albedo.r >= 0.0 {
        let share = material_transmission(slot_material(material));
        surface.albedo = vec4<f32>(debug_albedo, 1.0);
        surface.subsurface_color = select(surface.subsurface_color, debug_albedo * share, (surface.flags & SURFACE_FLAG_TWO_SIDED) != 0u);
    }
    // A still volume: w 0 (helio-pass-tsr MOTION_VECTORS) leaves its
    // motion, the camera's, to TSR, which derives it from depth at full
    // precision. These eye-relative matrices are f32 products that cancel
    // the camera's position: near points move by up to 0.05 px of rounding.
    // A volume that moved moves by itself (w 1): the last frame's projection
    // takes its points from where its transform had them.
    let previous = params.prev_view_proj * vec4<f32>(position, 1.0);
    var velocity = vec2<f32>(0.0);
    if previous.w > 0.0 {
        let ndc = previous.xy / previous.w;
        velocity = pixel.xy - (vec2<f32>(ndc.x, -ndc.y) * 0.5 + 0.5) * vec2<f32>(size);
    }
    return Published(surface, position, velocity);
}

@fragment
fn publish(@builtin(position) pixel: vec4<f32>) -> GBufferDepthOutput {
    let hit = published(pixel);
    let clip = params.view_proj * vec4<f32>(hit.position, 1.0);
    // Terrain tag consumed by deferred lighting (skips screen-space AO).
    return gbuffer_depth_output(hit.surface, GBUFFER_TAG_TRACED,
        vec4<f32>(hit.velocity, 0.0, select(0.0, 1.0, (params.volume.w & 2u) != 0u)), clip.z / clip.w);
}

// ---- Publish through a portal chain ----
//
// A chain's content is traced as a view of its own world: the eye and the
// projections are the camera's carried there by the chain's map (rigid, so
// the depth of a point is the depth it is drawn at), and the trace starts
// beyond the deepest opening (`params.clip_plane`). This publishes what that
// view hit where the chain shows it, into the frame's G-buffer.

@group(1) @binding(50) var<storage, read> portal_chains: array<GpuPortalChain>;
@group(1) @binding(51) var<storage, read> portal_stages: array<GpuPortalStage>;
@group(1) @binding(52) var portal_mask: texture_2d<u32>;

struct PortalPixel {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) chain: u32,
}

@vertex
fn portal_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) chain: u32) -> PortalPixel {
    let p = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    return PortalPixel(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), chain);
}

@fragment
fn publish_portal(in: PortalPixel) -> GBufferDepthOutput {
    let chain = portal_chains[in.chain];
    let mask = textureLoad(portal_mask, vec2<i32>(in.position.xy), 0).r;
    if mask != chain.opening + 1u { discard; }
    var hit = published(in.position);
    // The hit in the content's world: each stage holds the eye in its
    // opening's frame, so the outermost gives the eye there.
    let outer = portal_stages[chain.first_stage];
    let turn = mat3x3<f32>(outer.content_to_local[0].xyz, outer.content_to_local[1].xyz, outer.content_to_local[2].xyz);
    let eye = transpose(turn) * (outer.eye.xyz - outer.content_to_local[3].xyz);
    let p = eye + hit.position;
    if !portal_outer_shows(chain, outer, p, mask) { discard; }
    for (var i = 1u; i < chain.stage_count; i += 1u) {
        if !portal_stage_shows(portal_stages[chain.first_stage + i], p) { discard; }
    }
    for (var i = 0u; i < chain.hole_count; i += 1u) {
        if portal_hole_covers(portal_stages[chain.first_hole + i], p) { discard; }
    }
    let clip = params.view_proj * vec4<f32>(hit.position, 1.0);
    // Drawn space: the G-buffer's normals, and the remap the lighting finds
    // the content's point and lights by.
    hit.surface.normal = portal_chain_rotation(chain) * hit.surface.normal;
    let moves = (params.volume.w & 2u) != 0u || portal_chain_moved(chain);
    return gbuffer_depth_output(hit.surface, gbuffer_remap_tag(chain.remap, GBUFFER_TAG_TRACED),
        vec4<f32>(hit.velocity, 0.0, select(0.0, 1.0, moves)), clip.z / clip.w);
}

// The texture demand of the hits the frame shows (`ChunkWorld::record_scene_demand`,
// the voxel feedback pass in the frame's `Slot::Feedback`, after `publish`): which
// mip of each scene texture the shown terrain reads, noted for the host's texture
// residency (`texture_demand.wgsl`). One thread a block of pixels (the table's
// feedback resolution, `voxel_demand_block`: 4x4 by default), each frame the
// block's pixel `demand_pixel` picks (every pixel is visited within `block^2`
// frames), so what it costs follows the pixels the terrain covers
// (a sixteenth of them at the default, one load of
// the hit's words each; the chunks, however many exist, are not visited) and
// never the world. It reads what `publish` shows (the hit, and the shading
// normal, which is zero where a mesh is in front of the hit) and derives the
// face as `voxel_surface` does, so a texture the terrain shows is noted at the
// level its pixel reads it at. A hit of a material with no scene texture, or of
// a form without the scene materials (the stub), notes nothing.
// The pixel of block `b` (of side `block`) the demand samples this frame: the order
// `sky_pixel` has at the default block of 4, so the terrain's measurement moves with
// the feedback's resolution setting only by the block's size.
fn demand_pixel(b: vec2<u32>, block: u32, size: vec2<u32>) -> vec2<u32> {
    let cells = block * block;
    let turn = (params.table.w * 7u) % cells;
    return min(b * block + vec2<u32>(turn % block, turn / block), size - 1u);
}

@compute @workgroup_size(8, 8)
fn scene_demand(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = voxel_demand_block();
    let id = rect_id(gid, block);
    let size = textureDimensions(hit_distance);
    let blocks = (size + vec2<u32>(block - 1u)) / block;
    if id.x >= blocks.x || id.y >= blocks.y { return; }
    let q = demand_pixel(id.xy, block, size);
    let p = vec2<i32>(q);
    let v = textureLoad(hit_visibility, p, 0).xy;
    if v.x == NONE || !ours(v.x) { return; }
    let shading = textureLoad(hit_normal, p, 0);
    if dot(shading.xyz, shading.xyz) == 0.0 { return; }
    let t = textureLoad(hit_distance, p, 0).r;
    let position = pixel_ray(q, size) * t;
    let axis = (v.y >> 18u) & 3u;
    let sign = (v.y >> 20u) & 1u;
    let material = (v.y >> 21u) & 127u;
    let cell = vec3<i32>(vec3<u32>(v.y, v.y >> 6u, v.y >> 12u) & vec3<u32>(63u));
    let key = chunk_keys[v.x];
    let level = u32(key_level(key.x)) & 31u;
    voxel_scene_demand(material, face_of(axis, sign), axis, level, key.yzw * 64 + cell, voxel_in_cell(cell, cell_point(key, position)), pixel_width(q, size, t));
}

// ---- 4. Shading normals and sky occlusion ----
// Direct sun and local-light visibility are owned by the frame's direct pass
// over `RayClass::Occlusion` (section 8). The terrain computes each visible
// hit's shading normal (`out_normal`, zero where a mesh stands in front of it
// or on sky pixels) and near-range sky occlusion (`sky_sample` / `sky_at`,
// denoised into `out_sky` for G-buffer `surface.ao`).

// The normal each hit is lit with (`Face::shading`) and its sky sample
// (zero where a mesh is in front of the hit, or the sky).
@group(1) @binding(13) var out_normal: texture_storage_2d<rgba16float, write>;

// A hit's face: its unit normal, the length of a cell across it; the
// normal it is lit with, how far (cells) its sky and occlusion rays ignore
// what they meet (natural steps and cells of a pixel or less: `shading`),
// and the slope's normal there (zero: none).
struct Face {
    normal: vec3<f32>,
    cell: f32,
    shading: vec3<f32>,
    skip: f32,
    ground: vec3<f32>,
}

// The top of the column `d` cells from `cell` (chunk `slot`'s cells) within
// four layers of `cell`'s, and whether there is one.
fn column_top_near(slot: u32, key: vec4<i32>, cell: vec3<i32>, d: vec2<i32>) -> vec2<f32> {
    var c = cell + vec3<i32>(d, 0);
    if solid_near(slot, key, c + vec3<i32>(0, 0, 1)) {
        for (var n = 0; n < 4; n++) {
            c.z += 1;
            if !solid_near(slot, key, c + vec3<i32>(0, 0, 1)) { return vec2<f32>(f32(c.z), 1.0); }
        }
        return vec2<f32>(0.0);
    }
    for (var n = 0; n < 5; n++) {
        if solid_near(slot, key, c) { return vec2<f32>(f32(c.z), 1.0); }
        c.z -= 1;
    }
    return vec2<f32>(0.0);
}

// The ground's normal at a natural step `cell` (chunk `slot`, axes `c`):
// the slope of the column tops two cells away each way, in the world;
// zero where they are not found.
fn slope_normal(slot: u32, key: vec4<i32>, cell: vec3<i32>, c: CellAxes) -> vec3<f32> {
    let x0 = column_top_near(slot, key, cell, vec2<i32>(-2, 0));
    let x1 = column_top_near(slot, key, cell, vec2<i32>(2, 0));
    let y0 = column_top_near(slot, key, cell, vec2<i32>(0, -2));
    let y1 = column_top_near(slot, key, cell, vec2<i32>(0, 2));
    let top = f32(cell.z);
    // One-sided where a side has no top near.
    let gx = select(select((x1.x - top) / 2.0, (top - x0.x) / 2.0, x0.y > 0.0), (x1.x - x0.x) / 4.0, x0.y > 0.0 && x1.y > 0.0);
    let gy = select(select((y1.x - top) / 2.0, (top - y0.x) / 2.0, y0.y > 0.0), (y1.x - y0.x) / 4.0, y0.y > 0.0 && y1.y > 0.0);
    if x0.y + x1.y == 0.0 || y0.y + y1.y == 0.0 { return vec3<f32>(0.0); }
    // A cell-space normal to the world: by M's inverse transposed.
    let n = -gx * c.i0 - gy * c.i1 + c.i2;
    // Zero (not NaN) where it cannot be normalised.
    let l = dot(n, n);
    if !(l > 1e-12) { return vec3<f32>(0.0); }
    return n * inverseSqrt(l);
}

// Hit `v` (pixels `pixel_m` wide there). Voxels a few pixels wide are lit
// by their own faces (a slope reads as its steps, each shadowing the next);
// a natural step (air above it, its leaf storing the heightfield's slope) is
// lit partly with the slope's normal, `Materials::detail.w` (step
// softness), its sun ray passing its own steps.
// Voxels of a pixel or less are lit by the slope's normal, at every level:
// the weight follows the voxel's size on screen, not the cell's, so it is
// the same on both sides of a switch between levels, and a coarse level's
// steps (each a cell tall, their shadows long under a low sun) never show
// as stripes. A cell larger than its cut wants (`under_refined`) is lit by
// the slope's normal too. A feature's or an edit's cell (`of_no_slope`: a
// boulder, a crown's leaves) is lit by its own face at every size: it has no
// slope to be lit by, and the crowns' tops darkened far leaves by a quarter.
// The slope's normal is `ground` when given (a
// nearby sample's), else the world's (`face_rule`, `face_lit`: the leaf's
// stored slope, then the column tops), the one a ray's hit takes: the
// screen and the rays light a hit by one description of its slope.
fn hit_face(v: vec2<u32>, ground_hint: vec3<f32>, q: vec2<u32>, size: vec2<u32>, t: f32) -> Face {
    let pixel_m = pixel_width(q, size, t);
    let cell = vec3<i32>(vec3<u32>(v.y, v.y >> 6u, v.y >> 12u) & vec3<u32>(63u));
    let rule = face_rule(v.x, cell, (v.y >> 18u) & 3u, (v.y >> 20u) & 1u, pixel_ray(q, size) * t, pixel_m, ground_hint);
    if rule.done { return rule.f; }
    return face_lit(rule, v.x, cell, rule.ground);
}

// What lights hit face `axis` (`sign` 1 its positive side) of cell `cell`
// of chunk `slot`, seen at eye-relative `position` by a footprint `pixel_m`
// wide (`hit_face`'s rule; the ray streams' surfaces', 8, without the
// screen): the face (`done`: lit by its own normal), the frame shading
// reads there, the slope's weight and the ground normal known so far
// (`ground_hint`; a smooth world's at the hit; the leaf's stored slope).
struct FaceRule {
    f: Face,
    c: CellAxes,
    w: f32,
    coarse: f32,
    step: bool,
    ground: vec3<f32>,
    done: bool,
}

fn face_rule(slot: u32, cell: vec3<i32>, axis: u32, sign: u32, position: vec3<f32>, pixel_m: f32, ground_hint: vec3<f32>) -> FaceRule {
    let c = cell_axes(slot, cell);
    let key = chunk_keys[slot];
    let cell_m = length(select(select(c.m2, c.m1, axis == 1u), c.m0, axis == 0u));
    let normal = face_normal(slot, cell, axis, sign, c, position);
    var out = FaceRule(Face(normal, cell_m, normal, 0.0, vec3<f32>(0.0)), c, 0.0, 0.0, false, vec3<f32>(0.0), true);
    if SMOOTH {
        // Lit by its own normal, evened out where its cells are wide enough
        // to show their sides.
        if cell_m > 1.5 * pixel_m {
            let wide = smooth_normal(slot, key, cell, cell_point(key, position), c, true);
            if dot(wide, wide) > 0.0 { out.f.shading = wide; }
        }
        return out;
    }
    let small = 1.0 - smoothstep(1.0, 3.0, params.planet.y / max(pixel_m, 1e-6));
    out.coarse = max(under_refined(key, length(c.m0) / max(pixel_m, 1e-6)), small);
    // Natural steps only: the leaf stores the heightfield's slope where it
    // holds natural tops. A feature's cells (a boulder, a tree's leaves) or an
    // edit's stand for no slope: softened, rock fields lost their form and
    // shadows, and leaves' sun rays skipped the leaves around them (canopy
    // speckle).
    let stored = leaf_ground(slot, cell, c);
    if dot(stored, stored) == 0.0 && of_no_slope(slot, cell) {
        out.coarse = 0.0;
        return out;
    }
    out.step = dot(stored, stored) > 0.0 && !solid_near(slot, key, cell + vec3<i32>(0, 0, 1));
    if !out.step && out.coarse == 0.0 { return out; }
    out.done = false;
    out.w = max(select(0.0, voxel_materials.detail.w, out.step), out.coarse);
    // The heightfield's exact slope stored with the leaf; else the caller's
    // (the screen's, then the column tops: `face_lit`).
    // (A natural step's stored slope before the caller's: a neighbouring
    // sample's slope lent by the shading pass is its own cell's, a few
    // degrees off this one's, and a ray's hit, which has no neighbours,
    // would light the same face otherwise.)
    var ground = ground_hint;
    if out.step { ground = stored; }
    if dot(ground, ground) == 0.0 { ground = stored; }
    out.ground = ground;
    return out;
}

// `rule`'s face lit by the slope's normal `ground` (none yet: its column
// tops', `slope_normal`), by the rule's weight.
fn face_lit(rule: FaceRule, slot: u32, cell: vec3<i32>, ground_known: vec3<f32>) -> Face {
    var f = rule.f;
    var ground = ground_known;
    if dot(ground, ground) == 0.0 { ground = slope_normal(slot, chunk_keys[slot], cell, rule.c); }
    // A unit normal (written so NaN fails it), else the face's own.
    if rule.w <= 0.0 || !(abs(dot(ground, ground) - 1.0) < 0.01) { return f; }
    let normal = f.normal;
    let shading = mix(normal, ground, rule.w);
    let l = dot(shading, shading);
    if !(l > 1e-6) { return f; }
    f.ground = ground;
    f.shading = shading * inverseSqrt(l);
    // A sun ray passes the steps the smooth surface stands for by as far as
    // it leans from the face (none on a flat wall: no leak at its foot).
    let skip_w = max(select(0.0, voxel_materials.detail.w, rule.step), rule.coarse);
    f.skip = 2.0 * skip_w;
    return f;
}

// A unit vector in two snorm halves (octahedral) and back.
fn pack_unit(n: vec3<f32>) -> u32 {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 { p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0)); }
    return pack2x16snorm(p);
}

fn unpack_unit(u: u32) -> vec3<f32> {
    let p = unpack2x16snorm(u);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if n.z < 0.0 { n = vec3<f32>((1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0)), n.z); }
    return normalize(n);
}

// Where a ray from hit face `f` along `dir` starts: past the cell steps
// a slope-lit face stands among (`Face::skip`), until it has risen a cell
// off the slope (12 cells at most: a grazing ray).
fn skip_along(f: Face, dir: vec3<f32>) -> f32 {
    if f.skip == 0.0 { return 0.0; }
    let rise = dot(dir, f.ground);
    return f.skip * f.cell * clamp(0.75 / max(rise, 1e-3), 1.0, 12.0);
}

// The share of the sky the hit at pixel `q` (distance `t`, face `f`, chunk
// `slot`) sees: cosine-weighted rays about the planet's up, turned each
// frame (the denoiser gathers them); an occluder near the range end shades less (no
// edge at the range). A ceiling looks out sideways. With an indirect
// diffuse in the frame, only the occlusion nearer than where it resolves
// occlusion (`params.sky`).
fn sky_visibility(q: vec2<u32>, size: vec2<u32>, slot: u32, t: f32, f: Face) -> f32 {
    let at = pixel_ray(q, size) * t;
    let up = select(normalize(params.up.xyz * params.up.w + at), vec3<f32>(0.0, 1.0, 0.0), PLANE_WORLD);
    let ceiling = dot(f.normal, up) < -0.25;
    let t1 = normalize(select(cross(up, vec3<f32>(0.0, 0.0, 1.0)), cross(up, vec3<f32>(1.0, 0.0, 0.0)), abs(up.z) > 0.9));
    let t2 = cross(up, t1);
    var range = f32(params.lighting.y) * f.cell;
    // The frame's indirect diffuse holds the sky's occlusion past its
    // distance: these rays keep the nearer (no less than a few cells).
    if params.sky.x > 0.0 { range = clamp(params.sky.x, 4.0 * f.cell, range); }
    let org = at + f.normal * max(f.cell * 0.05, scene_surface_offset(at, pixel_width(q, size, t)));
    let level = key_level(chunk_keys[slot].x);
    let turn = f32(params.table.w % 64u) * 0.618034;
    var open = 0.0;
    var total = 0.0;
    let rays = params.lighting.x;
    for (var i = 0u; i < rays; i++) {
        let u = fract((f32(i) + 0.5) / f32(rays) + turn);
        let phi = (f32(i) + turn * 7.0) * 2.39996323;
        let around = t1 * cos(phi) + t2 * sin(phi);
        var dir = normalize(around * sqrt(u) + up * sqrt(1.0 - u));
        if ceiling { dir = normalize(around - up * 0.02); }
        else if dot(dir, f.normal) <= 0.0 { continue; }
        total += 1.0;
        let end = walk(org, dir, skip_along(f, dir), range, fade_dither(q), 24u, level, slot, false, q);
        open += select(1.0, smoothstep(0.5, 1.0, end.t / range), end.hit && end.t < range);
    }
    return select(1.0, open / total, total > 0.0);
}

// Sky visibility samples, one a 4x4 block: visibility, the sample's
// distance (0: no hit).
@group(1) @binding(15) var out_sky_samples: texture_storage_2d<rg32float, write>;
@group(1) @binding(16) var sky_samples: texture_2d<f32>;

// The pixel 4x4 block `b` samples this frame (16 frames visit them all).
fn sky_pixel(b: vec2<u32>, size: vec2<u32>) -> vec2<u32> {
    let turn = (params.table.w * 7u) & 15u;
    return min(b * 4u + vec2<u32>(turn & 3u, turn >> 2u), size - 1u);
}

// One thread a 4x4 block: dispatch over a quarter of each side.
@compute @workgroup_size(8, 8)
fn sky_sample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = rect_id(gid, 4u);
    let size = textureDimensions(hit_distance);
    let quarter = (size + 3u) / 4u;
    if id.x >= quarter.x || id.y >= quarter.y { return; }
    let q = sky_pixel(id.xy, size);
    let v = textureLoad(hit_visibility, vec2<i32>(q), 0).xy;
    if !pass_pixel(v.x) { return; }
    var sample = vec2<f32>(1.0, 0.0);
    if v.x != NONE {
        let t = textureLoad(hit_distance, vec2<i32>(q), 0).r;
        sample = vec2<f32>(sky_visibility(q, size, v.x, t, hit_face(v, vec3<f32>(0.0), q, size, t)), t);
    }
    textureStore(out_sky_samples, vec2<i32>(id.xy), vec4<f32>(sample, 0.0, 0.0));
}

// A hit's sky visibility (at `at_hit`, pixel `p`): its 4x4 block's sample
// within `reach`, else the nearest such neighbour's, else its block's.
fn sky_at(p: vec2<i32>, at_hit: vec3<f32>, reach: f32, size: vec2<u32>) -> f32 {
    let quarter = vec2<i32>((size + 3u) / 4u);
    let block = p / 4;
    let toward = select(vec2<i32>(-1), vec2<i32>(1), (p & vec2<i32>(3)) >= vec2<i32>(2));
    let blocks = array<vec2<i32>, 4>(block, block + vec2<i32>(toward.x, 0), block + vec2<i32>(0, toward.y), block + toward);
    for (var b = 0u; b < 4u; b++) {
        let at = blocks[b];
        if any(at < vec2<i32>(0)) || any(at >= quarter) { continue; }
        let s = textureLoad(sky_samples, at, 0).xy;
        if s.y > 0.0 && distance(pixel_ray(sky_pixel(vec2<u32>(at), size), size) * s.y, at_hit) <= reach * 2.0 { return s.x; }
    }
    return textureLoad(sky_samples, block, 0).x;
}

// The scene's depth before the chunks publish theirs: the meshes'
// (reversed, 0 where none).
@group(1) @binding(27) var scene_depth: texture_depth_2d;

// The mesh point at pixel `q` (eye-relative), w 1; w 0 where no mesh.
fn mesh_point(q: vec2<u32>, size: vec2<u32>) -> vec4<f32> {
    let d = textureLoad(scene_depth, vec2<i32>(q), 0);
    if !(d > 0.0) { return vec4<f32>(0.0); }
    let ndc = vec2<f32>((f32(q.x) + 0.5) / f32(size.x) * 2.0 - 1.0, 1.0 - (f32(q.y) + 0.5) / f32(size.y) * 2.0);
    let h = params.inverse_view_proj * vec4<f32>(ndc, d, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

// Computes each visible terrain pixel's world shading normal and its sky
// occlusion sample (`out_normal`, zero where a mesh stands in front or on sky
// pixels: `publish` and `scene_demand` read that zero to skip occluded hits).
@compute @workgroup_size(8, 8)
fn shade_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = rect_id(gid, 1u);
    let size = textureDimensions(hit_distance);
    if id.x >= size.x || id.y >= size.y { return; }
    let p = vec2<i32>(id.xy);
    let v = textureLoad(hit_visibility, p, 0).xy;
    if !pass_pixel(v.x) { return; }
    let mesh = mesh_point(id.xy, size);
    if mesh.w > 0.0 && (v.x == NONE || length(mesh.xyz) < textureLoad(hit_distance, p, 0).r) {
        textureStore(out_normal, p, vec4<f32>(0.0));
        return;
    }
    if v.x == NONE {
        textureStore(out_normal, p, vec4<f32>(0.0));
        return;
    }
    let t = textureLoad(hit_distance, p, 0).r;
    let f = hit_face(v, vec3<f32>(0.0), id.xy, size, t);
    var sky = 1.0;
    if params.sky.x >= 0.0 {
        let reach = max(4.0 * cell_size(key_level(chunk_keys[v.x].x)), 8.0 * pixel_width(id.xy, size, t));
        sky = sky_at(p, pixel_ray(id.xy, size) * t, reach, size);
    }
    textureStore(out_normal, p, vec4<f32>(to_world(f.shading), sky));
}

// ---- 4b. Sky occlusion denoising ----
// `sky_sample` traces sky rays for one pixel per 4x4 block (rotating each
// frame); these passes accumulate sky visibility along hits' motion, run two
// variance-guided surface-preserving à-trous passes, and resolve to the
// current frame's jittered sample position into `out_sky` for G-buffer AO.
//
// `history` holds four halves per pixel (`vec2<u32>`): long mean, long second
// moment, short mean, and frames accumulated. `geometry` holds view depth
// (f32 bits, 0 for no terrain hit) and packed normal (`pack_unit`).
// `filter_in` / `out_filter` hold two halves per pixel (`u32`): sky mean and
// variance.
@group(1) @binding(29) var hit_normals: texture_2d<f32>;

const SKY_SHORT: f32 = 8.0;
const SKY_LAG: f32 = 0.25;

@group(1) @binding(42) var<storage, read> history_prev: array<vec2<u32>>;
@group(1) @binding(43) var<storage, read> geometry_prev: array<vec2<u32>>;
@group(1) @binding(44) var<storage, read_write> out_history: array<vec2<u32>>;
@group(1) @binding(45) var<storage, read_write> out_geometry: array<vec2<u32>>;
@group(1) @binding(46) var<storage, read> filter_in: array<u32>;
@group(1) @binding(47) var<storage, read> geometry: array<vec2<u32>>;
@group(1) @binding(48) var<storage, read_write> out_filter: array<u32>;
@group(1) @binding(49) var out_sky: texture_storage_2d<r32float, write>;

// Pixel `q`'s word in a frame's rows.
fn texel(q: vec2<i32>, size: vec2<u32>) -> u32 {
    return u32(q.y) * size.x + u32(q.x);
}

fn halves(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

fn to_halves(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

// A pixel's hit as the filters see it: eye-relative, its view depth (0:
// none to filter), normal, width (m).
struct Surface {
    at: vec3<f32>,
    depth: f32,
    normal: vec3<f32>,
    pixel_m: f32,
}

fn view_depth(at: vec3<f32>) -> f32 {
    return (params.view_proj * vec4<f32>(at, 1.0)).w;
}

// The pixels' rays as points a view depth unit beyond the eye's (`base`,
// the view depth of the eye itself): affine in the pixel, pixel q's at
// `origin + q.x dx + q.y dy`; its hit at view depth z is that point times
// z - base (`params.rays`, made on the CPU: a filter's taps cost no
// unprojection).
struct RayPlane {
    origin: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
    base: f32,
}

fn ray_plane(size: vec2<u32>) -> RayPlane {
    return RayPlane(params.rays[0].xyz, params.rays[1].xyz, params.rays[2].xyz, params.rays[0].w);
}

fn plane_ray(rp: RayPlane, q: vec2<i32>) -> vec3<f32> {
    return rp.origin + f32(q.x) * rp.dx + f32(q.y) * rp.dy;
}

fn inside(q: vec2<i32>, size: vec2<u32>) -> bool {
    return all(q >= vec2<i32>(0)) && all(q < vec2<i32>(size));
}

// Pixel `p`'s terrain hit (none where a mesh is in front of it, or the
// sky: `shade_normals` writes those a zero normal).
fn surface(p: vec2<i32>, rp: RayPlane) -> Surface {
    let n = textureLoad(hit_normals, p, 0).xyz;
    if dot(n, n) == 0.0 { return Surface(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0); }
    let d = plane_ray(rp, p);
    let z = textureLoad(hit_distance, p, 0).r / length(d);
    return Surface(d * z, rp.base + z, n, length(rp.dx) * z);
}

// Where pixel `p`'s hit `s` was last frame: its place among the history's
// texels (`base` the texel at or before it, `f` the fraction past it) and
// how far its view depth then (`depth`) may differ from a texel's of the
// same surface (by its depth's slope); none (depth 0: behind the eye).
struct Reprojection {
    base: vec2<i32>,
    f: vec2<f32>,
    depth: f32,
    tolerance: f32,
}

fn reproject(s: Surface, size: vec2<u32>, previous: mat4x4<f32>) -> Reprojection {
    var r: Reprojection;
    let clip = previous * vec4<f32>(s.at, 1.0);
    if clip.w <= 0.0 { return r; }
    let ndc = clip.xy / clip.w + params.history.xy;
    let uv = (vec2<f32>(ndc.x, -ndc.y) * 0.5 + 0.5) * vec2<f32>(size) - 0.5;
    r.base = vec2<i32>(floor(uv));
    r.f = uv - floor(uv);
    r.depth = clip.w;
    let facing = abs(dot(s.normal, normalize(s.at)));
    r.tolerance = 0.01 * clip.w + 2.0 * s.pixel_m / max(facing, 0.1);
    return r;
}

// Whether `geometry_prev` texel `g` holds the surface (normal `n`, packed
// `packed`) the reprojection `r` is of (not another one, disoccluded).
fn same_surface(r: Reprojection, g: vec2<u32>, n: vec3<f32>, packed: u32) -> bool {
    if r.depth <= 0.0 || g.x == 0u || abs(bitcast<f32>(g.x) - r.depth) > r.tolerance { return false; }
    return g.y == packed || dot(unpack_unit(g.y), n) >= 0.8;
}

// The bilinear weight of texel `i` (of the 2x2 at `base`).
fn bilinear_weight(f: vec2<f32>, i: u32) -> f32 {
    let w = select(1.0 - f, f, vec2<bool>((i & 1u) != 0u, (i >> 1u) != 0u));
    return w.x * w.y;
}

// Catmull-Rom's weights for the four texels about fraction `f`.
fn catmull_rom(f: f32) -> vec4<f32> {
    return vec4<f32>(f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f));
}

// The sky's history at reprojection `r` of a hit (normal `n`): Catmull-Rom
// over 4x4 less corners where all hold its surface, else bilinear over the
// matching 2x2 texels; `found` false where none does.
struct History {
    h: vec4<f32>,
    found: bool,
}

fn history_at(r: Reprojection, n: vec3<f32>, size: vec2<u32>) -> History {
    var out: History;
    let packed = pack_unit(n);
    let near = round(r.f);
    if params.rays[1].w > 0.5 {
        let q = r.base + vec2<i32>(near);
        if inside(q, size) && same_surface(r, geometry_prev[texel(q, size)], n, packed) {
            return History(halves(history_prev[texel(q, size)]), true);
        }
        return out;
    }
    let wx = catmull_rom(r.f.x);
    let wy = catmull_rom(r.f.y);
    var sharp = true;
    var c = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var b_total = 0.0;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let edge = vec2<bool>(i == 0 || i == 3, j == 0 || j == 3);
            if all(edge) { continue; }
            let q = r.base + vec2<i32>(i - 1, j - 1);
            let inner = !any(edge);
            let k = wx[i] * wy[j];
            let w = select(0.0, bilinear_weight(r.f, u32(i - 1) | (u32(j - 1) << 1u)), inner);
            var g = vec2<u32>(0u);
            if inside(q, size) { g = geometry_prev[texel(q, size)]; }
            if !same_surface(r, g, n, packed) {
                sharp = false;
                continue;
            }
            let h = halves(history_prev[texel(q, size)]);
            c += k * h;
            if inner {
                b += w * h;
                b_total += w;
            }
        }
    }
    if sharp {
        let total = (wx[1] + wx[2]) * (wy[0] + wy[1] + wy[2] + wy[3]) + (wx[0] + wx[3]) * (wy[1] + wy[2]);
        return History(max(c / total, vec4<f32>(0.0)), true);
    }
    if b_total <= 0.01 { return out; }
    return History(b / b_total, true);
}

// A pass over 16x16 pixels a workgroup, with a tile of pixels around them
// in workgroup memory.
const GROUP: i32 = 16;

// Accumulates sky occlusion history along hit motion (`history_prev`), writes
// updated history + `out_geometry` + filter seed (`out_filter`: mean, variance).
@compute @workgroup_size(16, 16)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(hit_distance);
    if id.x >= size.x || id.y >= size.y { return; }
    let rp = ray_plane(size);
    let p = vec2<i32>(id.xy);
    let pixel = texel(p, size);
    let s = surface(p, rp);
    if s.depth <= 0.0 {
        out_history[pixel] = to_halves(vec4<f32>(1.0, 1.0, 1.0, 0.0));
        out_geometry[pixel] = vec2<u32>(0u);
        out_filter[pixel] = pack2x16float(vec2<f32>(1.0, 0.0));
        return;
    }
    let sky = textureLoad(hit_normals, p, 0).w;
    let slot = textureLoad(hit_visibility, p, 0).x;
    let last = history_at(reproject(s, size, previous_projection(slot)), s.normal, size);
    var mean = sky;
    var m2 = sky * sky;
    var short = sky;
    var frames = 0.0;
    if last.found {
        mean = last.h.x;
        m2 = last.h.y;
        short = last.h.z;
        frames = last.h.w;
    }
    frames += 1.0;
    short = mix(short, sky, 1.0 / min(frames, SKY_SHORT));
    if abs(mean - short) > SKY_LAG {
        m2 += short * short - mean * mean;
        mean = short;
        frames = min(frames, SKY_SHORT);
    }
    frames = min(frames, f32(params.lighting.w));
    let a = 1.0 / frames;
    mean = mix(mean, sky, a);
    m2 = mix(m2, sky * sky, a);
    out_history[pixel] = to_halves(vec4<f32>(mean, m2, short, frames));
    out_geometry[pixel] = vec2<u32>(bitcast<u32>(s.depth), pack_unit(s.normal));
    let variance = max(m2 - mean * mean, 0.0) / max(frames, 1.0);
    let fresh = max(4.0 - frames, 0.0) * 0.0625;
    out_filter[pixel] = pack2x16float(vec2<f32>(mean, variance + fresh));
}

// The filters' tile: the workgroup's pixels and FILTER_APRON around, each
// pixel's hit as its view depth past the eye's (0: no terrain hit) and
// normal, and its sky mean + variance (two halves).
const FILTER_APRON: i32 = 2;
const FILTER_SIDE: i32 = GROUP + 2 * FILTER_APRON;
var<workgroup> t_hit: array<vec4<f32>, 400>;
var<workgroup> t_terms: array<u32, 400>;

fn load_filter_tile(group: vec2<u32>, li: u32, size: vec2<u32>, rp: RayPlane) {
    let origin = vec2<i32>(group) * GROUP - FILTER_APRON;
    for (var i = li; i < u32(FILTER_SIDE * FILTER_SIDE); i += 256u) {
        let q = origin + vec2<i32>(i32(i) % FILTER_SIDE, i32(i) / FILTER_SIDE);
        var hit = vec4<f32>(0.0);
        var terms = 0u;
        if inside(q, size) {
            let g = geometry[texel(q, size)];
            if g.x != 0u { hit = vec4<f32>(bitcast<f32>(g.x) - rp.base, unpack_unit(g.y)); }
            terms = filter_in[texel(q, size)];
        }
        t_hit[i] = hit;
        t_terms[i] = terms;
    }
    workgroupBarrier();
}

// A pixel's surface as its neighbours are weighed against it: its plane
// (a pixel q's hit at view depth z past the eye's lies
// `(a + q.x bx + q.y by) z - c` off it), its normal, and the plane distance
// that weighs 1/e (`reach`: a pixel's width at the filter's step).
struct Plane {
    a: f32,
    bx: f32,
    by: f32,
    c: f32,
    normal: vec3<f32>,
    reach: f32,
}

fn hit_plane(p: vec2<i32>, hit: vec4<f32>, rp: RayPlane, step: f32) -> Plane {
    let n = hit.yzw;
    return Plane(dot(n, rp.origin), dot(n, rp.dx), dot(n, rp.dy), dot(n, plane_ray(rp, p) * hit.x), n, length(rp.dx) * hit.x * step + 1e-3 * (hit.x + rp.base));
}

// Whether pixel `q`'s hit `hit` is of plane `pl`'s surface: within half
// its reach of the plane, its normal within 11 degrees (`same_plane` a
// half or more).
fn on_plane(pl: Plane, q: vec2<i32>, hit: vec4<f32>) -> bool {
    return hit.x > 0.0 && abs((pl.a + f32(q.x) * pl.bx + f32(q.y) * pl.by) * hit.x - pl.c) <= 0.5 * pl.reach && dot(pl.normal, hit.yzw) >= 0.98;
}

// How much pixel `q`'s hit `hit` (none: 0) belongs to plane `pl`'s
// surface: its distance off the plane, its normal's turn.
fn same_plane(pl: Plane, q: vec2<i32>, hit: vec4<f32>) -> f32 {
    if hit.x <= 0.0 { return 0.0; }
    let off = abs((pl.a + f32(q.x) * pl.bx + f32(q.y) * pl.by) * hit.x - pl.c);
    let n = max(dot(pl.normal, hit.yzw), 0.0);
    let n2 = n * n;
    let n4 = n2 * n2;
    let n16 = n4 * n4 * n4 * n4;
    return exp2(-1.442695 * off / pl.reach) * n16 * n16;
}

// À-trous filter weights (3x3, a B-spline's: 1/4, 1/2, 1/4 a side).
fn spline(i: i32) -> f32 {
    return select(0.25, 0.5, i == 0);
}
// How many of a pixel's standard deviations a neighbour's value may stray
// and still weigh (1/e).
const FILTER_SIGMAS: f32 = 1.5;

// One à-trous pass (3x3 taps `step` pixels apart) for pixel `p`, at
// `local` in the tile: the sky's mean and variance.
struct Filtered {
    value: f32,
    variance: f32,
}

fn atrous(p: vec2<i32>, local: vec2<i32>, step: i32, rp: RayPlane) -> Filtered {
    let c = local.y * FILTER_SIDE + local.x;
    let raw = unpack2x16float(t_terms[c]);
    let centre = Filtered(raw.x, raw.y);
    if t_hit[c].x <= 0.0 { return centre; }
    let pl = hit_plane(p, t_hit[c], rp, f32(step));
    let sigma = FILTER_SIGMAS * sqrt(centre.variance) + 1e-3;
    var sum = centre.value * 0.25;
    var weights = 0.25;
    var variance = centre.variance * 0.0625;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 { continue; }
            let d = vec2<i32>(dx, dy) * step;
            let i = (local.y + d.y) * FILTER_SIDE + local.x + d.x;
            let g = same_plane(pl, p + d, t_hit[i]);
            if g <= 1e-4 { continue; }
            let tv = unpack2x16float(t_terms[i]);
            let w = spline(dx) * spline(dy) * g * exp2(-1.442695 * abs(tv.x - centre.value) / sigma);
            sum += w * tv.x;
            weights += w;
            variance += w * w * tv.y;
        }
    }
    return Filtered(sum / weights, variance / (weights * weights));
}

// A pixel's sky variance settled enough to pass the filters as it is.
const SETTLED: f32 = 0.01;
var<workgroup> w_unsettled: u32;

// A filter pass (`step`): pixels with settled terms pass as they are, and
// a workgroup with none else loads no tile.
fn filter_pass(id: vec2<u32>, group: vec2<u32>, local: vec2<u32>, li: u32, step: i32) {
    let size = textureDimensions(hit_distance);
    let p = vec2<i32>(id);
    let shown = all(id < size);
    if li == 0u { w_unsettled = 0u; }
    workgroupBarrier();
    var own = 0u;
    var settled = true;
    if shown {
        own = filter_in[texel(p, size)];
        settled = unpack2x16float(own).y <= SETTLED || geometry[texel(p, size)].x == 0u;
        if !settled { w_unsettled = 1u; }
    }
    if workgroupUniformLoad(&w_unsettled) == 0u {
        if shown { out_filter[texel(p, size)] = own; }
        return;
    }
    let rp = ray_plane(size);
    load_filter_tile(group, li, size, rp);
    if !shown { return; }
    if settled {
        out_filter[texel(p, size)] = own;
        return;
    }
    let f = atrous(p, vec2<i32>(local) + FILTER_APRON, step, rp);
    out_filter[texel(p, size)] = pack2x16float(vec2<f32>(f.value, f.variance));
}

@compute @workgroup_size(16, 16)
fn filter_first(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    filter_pass(id.xy, group.xy, local.xy, li, 1);
}

@compute @workgroup_size(16, 16)
fn filter_second(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    filter_pass(id.xy, group.xy, local.xy, li, 2);
}

// Resolves filtered sky occlusion at this frame's jittered sample position
// into `out_sky` (and plain-colour preview when enabled).
@compute @workgroup_size(16, 16)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let size = textureDimensions(hit_distance);
    let rp = ray_plane(size);
    load_filter_tile(group.xy, li, size, rp);
    if id.x >= size.x || id.y >= size.y { return; }
    let p = vec2<i32>(id.xy);
    let local = vec2<i32>(local_id.xy) + FILTER_APRON;
    let c = local.y * FILTER_SIDE + local.x;
    var value: f32;
    if t_hit[c].x <= 0.0 {
        value = textureLoad(hit_normals, p, 0).w;
    } else {
        let pl = hit_plane(p, t_hit[c], rp, 1.0);
        value = unpack2x16float(t_terms[c]).x;
        let offset = vec2<f32>(-params.history.z, params.history.w) * vec2<f32>(size) * 0.5;
        let base = vec2<i32>(floor(offset));
        let f = offset - floor(offset);
        let wx = catmull_rom(f.x);
        let wy = catmull_rom(f.y);
        var sharp = 0.0;
        var all_same = true;
        var bilinear = 0.0;
        var total = 0.0;
        for (var j = 0; j < 4; j++) {
            for (var i = 0; i < 4; i++) {
                if (i == 0 || i == 3) && (j == 0 || j == 3) { continue; }
                let d = base + vec2<i32>(i - 1, j - 1);
                let t = (local.y + d.y) * FILTER_SIDE + local.x + d.x;
                if !on_plane(pl, p + d, t_hit[t]) {
                    all_same = false;
                    continue;
                }
                let v = unpack2x16float(t_terms[t]).x;
                sharp += wx[i] * wy[j] * v;
                if i >= 1 && i <= 2 && j >= 1 && j <= 2 {
                    let w = bilinear_weight(f, u32(i - 1) | (u32(j - 1) << 1u));
                    bilinear += w * v;
                    total += w;
                }
            }
        }
        if all_same {
            let weights = (wx[1] + wx[2]) * (wy[0] + wy[1] + wy[2] + wy[3]) + (wx[0] + wx[3]) * (wy[1] + wy[2]);
            value = clamp(sharp / weights, 0.0, 1.0);
        } else if total > 0.01 {
            value = bilinear / total;
        }
    }
    textureStore(out_sky, p, vec4<f32>(value));
    if plain_colour() && debug_mode() == 0u {
        let v = textureLoad(hit_visibility, p, 0).xy;
        if v.x != NONE {
            let n = textureLoad(hit_normals, p, 0).xyz;
            let material = (v.y >> 21u) & 127u;
            textureStore(out_colour, p, vec4<f32>(face_colour(material, face_of((v.y >> 18u) & 3u, (v.y >> 20u) & 1u)) * (0.25 * value + 0.75 * max(dot(n, params.sun.xyz), 0.0)), 1.0));
        }
    }
}

// ---- 5. Walks from a located base cell ----
// The sun's occlusion pages the shadow kernels read (`sun_occlusion`).
@group(1) @binding(62) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(1) @binding(63) var sun_occlusion_maps: texture_2d<f32>;
@group(1) @binding(65) var<storage, read> sun_occlusion_pages: array<u32>;

// ---- 6. Foliage ground probes ----
// The terrain as the ground foliage grows on (`chunks::ground`): each query
// is a segment down a foliage tile's up. It walks the drawn cut from a little
// over the tile's terrain (`probe_tiles`: features taller than that, trees and
// buildings, hold the start, and there is no ground under them), and where it
// meets a top face it answers the distance, the face's normal and its cell's
// material (the ground id foliage types are keyed by).
// Walls, rock and nothing drawn are no ground (`helio_foliage_api`'s ground
// rows, `GroundQuery`/`GroundHit`). A switch between levels shows its new
// side (dither 0): the ground changes when it starts and again when it ends.

// The eye in the queries' space; x the queries in all, y the tiles.
struct ProbeFrame {
    eye: vec4<f32>,
    counts: vec4<u32>,
}

@group(1) @binding(58) var<uniform> probe_frame: ProbeFrame;
@group(1) @binding(59) var<storage, read> ground_queries: array<GroundQuery>;
@group(1) @binding(60) var<storage, read_write> ground_hits: array<GroundHit>;
// Each tile's first query (bits, ascending) and how far under their starts
// its queries' walks start (m).
@group(1) @binding(61) var<storage, read> probe_tiles: array<vec2<f32>>;

@compute @workgroup_size(64)
fn ground_probe(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= probe_frame.counts.x || id.x >= arrayLength(&ground_queries) || id.x >= arrayLength(&ground_hits) { return; }
    var hit = ground_miss();
    // The tile holding the query: the last whose first is at or before it.
    var lo = 0u;
    var hi = min(probe_frame.counts.y, arrayLength(&probe_tiles));
    if hi > 0u && id.x >= bitcast<u32>(probe_tiles[0].x) {
        while hi - lo > 1u {
            let mid = (lo + hi) / 2u;
            if bitcast<u32>(probe_tiles[mid].x) <= id.x { lo = mid; } else { hi = mid; }
        }
        let query = ground_queries[id.x];
        let drop = probe_tiles[lo].y;
        // In the primary volume's frame.
        let up = to_local(normalize(query.up));
        let org = to_local(query.start - probe_frame.eye.xyz) - up * drop;
        let end = walk(org, -up, 0.0, query.length - drop, 0, 96u, level_near(org), NONE, false, vec2<u32>(id.x & 63u, id.x >> 6u));
        if end.hit && end.slot != NONE && end.t > 0.0 && end.t + drop <= query.length { hit = ground_answer(end, org, up, drop); }
    }
    ground_hits[id.x] = hit;
}

// The ground at walk end `end` down `up` from `org` (`along` past the
// query's start): a top face's distance from the start, normal and
// material, else none (`ground_probe`).
fn ground_answer(end: WalkEnd, org: vec3<f32>, up: vec3<f32>, along: f32) -> GroundHit {
    var hit = ground_miss();
    let f = cell_axes(end.slot, end.cell);
    let point = org - up * end.t;
    let n = face_normal(end.slot, end.cell, end.axis, end.sign, f, point);
    if dot(n, up) > 0.5 {
        let m = shown_material(end.material, end.slot, end.cell, true, cell_point(chunk_keys[end.slot], point));
        // The turf's colour there as the draw shows it from a few metres: the
        // material's patches and clumps, without each cube's pigment. Grass of
        // ground-coloured types takes it, so past the last blades the ground
        // already reads as the meadow.
        let at = org - up * (end.t + 0.01 * length(f.m0));
        let p = params.eye_domain.xyz + vec3<i32>(floor(params.eye_domain_frac.xyz + at / DOMAIN_UNIT));
        let colour = material_albedo(m, 0u, p, 0.0, 0.4, 0.0);
        hit = GroundHit(bitcast<u32>(end.t + along), pack_unit(to_world(n)), material_slot(m), pack4x8unorm(vec4<f32>(colour, 1.0)));
    }
    return hit;
}

// Foliage's ground across volumes: after the ground volume's probes
// (`ground_probe`), each other volume near the eye (`ChunkWorld::
// probe_ground`) takes the queries whose columns cross it. Where it holds
// solid within FOLIAGE_CLEARANCE over the ground found (it stands or lies
// on it, or sinks into it), its surface there is the ground (a top face;
// else none); with no ground found, its top. A volume floating higher
// leaves the ground under it its foliage: grass grows on a block set on a
// meadow, never inside or under it.
const FOLIAGE_CLEARANCE: f32 = 2.0;

@compute @workgroup_size(64)
fn ground_probe_cross(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= probe_frame.counts.x || id.x >= arrayLength(&ground_queries) || id.x >= arrayLength(&ground_hits) { return; }
    let query = ground_queries[id.x];
    let up = to_local(normalize(query.up));
    let ground = bitcast<f32>(ground_hits[id.x].distance);
    // From the clearance over the ground found (to a little into it), else
    // the whole segment.
    var band_top = 0.0;
    var band_end = query.length;
    if ground >= 0.0 {
        band_top = max(ground - FOLIAGE_CLEARANCE, 0.0);
        band_end = ground + 0.05;
    }
    let org = to_local(query.start - probe_frame.eye.xyz) - up * band_top;
    let q = vec2<u32>(id.x & 63u, id.x >> 6u);
    let t = enter_volume(org, -up, band_end - band_top);
    if t < 0.0 { return; }
    var hit = ground_miss();
    let end = walk(org, -up, t, band_end - band_top, 0, 96u, level_near(org), NONE, false, q);
    if !end.hit {
        // Rock where the band starts reaches over it: no ground.
        return;
    }
    if end.slot != NONE && end.t > 0.0 { hit = ground_answer(end, org, up, band_top); }
    ground_hits[id.x] = hit;
}

// ---- 7. Ray streams ----
// The terrain as a tracer of the frame's ray streams
// (`helio_frame_api::rays::stream`, `//!use frame_ray_stream`): any
// consumer's rays, from anywhere, any length, against each volume (a
// dispatch a volume, `chunks::rays`). A ray, in the frame's space, comes
// into the volume's frame relative to the eye of the draw whose cut it walks
// (the frame's origin less that eye: `ray_frame`, `ray_eye`), enters the
// volume where it starts or where it reaches it (`enter_volume`) and walks
// the cut (`walk`), as GI's probe rays and the shadows across volumes do.
// The cut is the last one drawn: written in command order with its draw
// (`ray_eye` and the volumes' parameters), so a pass before this frame's
// draw walks the last frame's cut whole, one after it this frame's.
@group(1) @binding(67) var<storage, read> ray_header: RayStreamHeader;
@group(1) @binding(68) var<storage, read> stream_rays: array<SceneRay>;
@group(1) @binding(69) var<storage, read_write> stream_hits: array<SceneHit>;
@group(1) @binding(70) var<storage, read_write> stream_surfaces: array<SceneSurface>;

// The frame's origin (world: a high and a low f32 part) and this tracer's
// number in the hits it writes (`tracer.x`).
struct RayFrame {
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    tracer: vec4<u32>,
}
@group(1) @binding(71) var<uniform> ray_frame: RayFrame;

// The eye of the draw whose cut the rays walk (world, high and low parts):
// what every volume's parameters are relative to.
struct RayEye {
    hi: vec4<f32>,
    lo: vec4<f32>,
}
@group(1) @binding(72) var<uniform> ray_eye: RayEye;

// `params.volume.w` of a volume's ray parameters: it has moved since it was
// added (rays of `RAY_MASK_MOVABLE` see it; else `RAY_MASK_STATIC`); and,
// in bits 8..16 (`RAY_VOLUME_SPACE_SHIFT`), the authored coordinate space
// slot it is in (0: the world).
const RAY_VOLUME_MOVABLE: u32 = 16u;
const RAY_VOLUME_SPACE_SHIFT: u32 = 8u;

// Whether ray `ray` is one this volume answers: a ray in its row, of a
// caster mask this volume is in, in a coordinate space that sees the
// volume's (`scene_ray_sees_space`): a volume at the same place in another
// space is not there for it.
fn stream_sees(ray: SceneRay) -> bool {
    let movable = (params.volume.w & RAY_VOLUME_MOVABLE) != 0u;
    let mask = select(RAY_MASK_STATIC, RAY_MASK_MOVABLE, movable);
    let space = (params.volume.w >> RAY_VOLUME_SPACE_SHIFT) & 0xffu;
    return ray.t_max > 0.0 && (scene_ray_mask(ray) & mask) != 0u && scene_ray_sees_space(ray, space);
}

// The frame's origin from the eye, in the world's axes.
fn ray_offset() -> vec3<f32> {
    return less_origin(ray_frame.origin_hi.xyz, ray_frame.origin_lo.xyz, ray_eye.hi, ray_eye.lo.xyz);
}

// Ray `ray`'s origin eye-relative in the volume's frame.
fn stream_origin(ray: SceneRay) -> vec3<f32> {
    return to_local(ray.origin + ray_offset());
}

// A terrain hit (`scene_nearest`): in the payload of `a` the walk's hit pair
// (bits 0..17, `ROCK_PAIR` a Solid node's), the face's axis
// (17..19) and side (19: 1 the positive); `b` the chunk's slot (NONE: none,
// a ray that starts in rock); `c` the cell in it (6 bits an axis) and the
// volume's index (18..30). What `ray_surface` finds the face again by.
fn stream_hit(t: f32, inside: bool, slot: u32, cell: vec3<i32>, axis: u32, sign: u32, pair: u32) -> SceneHit {
    let c = vec3<u32>(clamp(cell, vec3<i32>(0), vec3<i32>(63)));
    let payload = (pair & 0x1ffffu) | (axis << 17u) | (sign << 19u);
    return scene_nearest(ray_frame.tracer.x, max(t, 1e-6), inside, payload, slot, c.x | (c.y << 6u) | (c.z << 12u) | (params.volume.x << 18u));
}

// How close to a solid cell's face (in cells) an origin that names no
// surface counts as in it, at most: far past the grid's rounding (a
// millionth of a cell), so a ray from a face (a consumer that started it on
// the surface, not off it) is a hit from inside at once whichever way it
// goes, never what rounding picks. Never more than half the contract's
// offset of a ray of no width there (`on_solid_face`'s `bare`): a ray
// started that offset off the face (as the contract asks) walks.
const ON_FACE: f32 = 1.0 / 1024.0;

// The walk's hit pair (`Hit::material`) of solid cell `c` of chunk `slot`
// (in it), as `trace_chunk` reads it.
fn cell_pair(slot: u32, c: vec3<i32>) -> u32 {
    let root = chunk_meta[slot];
    let m = u32((c.x >> 4u) + ((c.y >> 4u) << 2u) + ((c.z >> 4u) << 4u));
    let index = stored_leaf(slot, c);
    if bit64(root.root_full, m) || index == NONE { return mid_materials[slot * 64u + m] & 0xffffu; }
    return leaf_pair(index);
}

// The solid cell a point lies in or on a face of: `cell` of chunk `slot`
// (`key`), its hit pair, and the side of it the point lies off (`sign` 1
// its positive side; axis 3 where it lies in the cell). In rock, no chunk
// (slot NONE). `found` false where there is none.
struct SolidFace {
    slot: u32,
    key: vec4<i32>,
    cell: vec3<i32>,
    pair: u32,
    found: bool,
    axis: u32,
    sign: u32,
    // The side is of its block's shape, across the middle of the cell.
    middle: bool,
}

fn no_face() -> SolidFace {
    return SolidFace(NONE, vec4<i32>(0), vec3<i32>(0), 0u, false, 3u, 0u, false);
}

// How near a face of a cell `size` m wide counts (cells): `within` m for a
// ray that says it leaves a surface, else ON_FACE cells, at most `bare` m.
fn near_face(size: f32, within: f32, bare: f32) -> f32 {
    if within > 0.0 { return clamp(within / size, ON_FACE, 0.5); }
    return min(ON_FACE, bare / size);
}

// The solid face of the box across a side that `org` lies on: `spot` a base
// cell just across it, `axis` the side's, `sign` the side of what is there
// `org` is on, `apart` how far from it (m).
fn face_across(spot: Spot, org: vec3<f32>, r: i32, within: f32, bare: f32, axis: u32, sign: u32, apart: f32) -> SolidFace {
    var out = no_face();
    let there = on_face(spot, org, vec3<f32>(0.0), 0.0);
    if !there.ok { return out; }
    let box = place_at(there.face, level_near(org), there.cell, r);
    if box.level == ROCK {
        if apart < select(bare, within, within > 0.0) {
            out.pair = ROCK_PAIR | box.rock;
            out.found = true;
            out.axis = axis;
            out.sign = sign;
        }
        return out;
    }
    if box.slot == NONE { return out; }
    let near = near_face(cell_size(box.level), within, bare);
    let key = chunk_keys[box.slot];
    let o = cell_point(key, org);
    let c = clamp(vec3<i32>(floor(o)), vec3<i32>(0), vec3<i32>(63));
    let d = max(vec3<f32>(c) - o, max(o - vec3<f32>(c + 1), vec3<f32>(0.0)));
    let most = max(d.x, max(d.y, d.z));
    if most >= near || !solid_at(box.slot, c) || !filled_at(box.slot, c, clamp(o - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0))) { return out; }
    out = SolidFace(box.slot, key, c, cell_pair(box.slot, c), true, 3u, 0u, false);
    if most > 0.0 {
        out.axis = select(select(2u, 1u, d.y >= d.z), 0u, d.x >= d.y && d.x >= d.z);
        out.sign = select(0u, 1u, o[out.axis] >= f32(c[out.axis] + 1));
    } else if within > 0.0 {
        out.axis = axis;
        out.sign = sign;
    }
    return out;
}

// Whether the drawn cut is solid at base cell `spot`.
fn solid_there(spot: Spot, org: vec3<f32>, r: i32) -> bool {
    let there = on_face(spot, org, vec3<f32>(0.0), 0.0);
    if !there.ok { return false; }
    let box = place_at(there.face, level_near(org), there.cell, r);
    if box.slot == NONE { return box.level == ROCK; }
    return solid_at(box.slot, (there.cell - box.lo) >> vec3<u32>(u32(box.level)));
}

// The solid cell eye-relative `org` lies in or on a face of, in the drawn
// cut: its own cell when solid (no walk then: the walk's first cell would
// end it at once), else within `near_face` of a side whose neighbour across
// is solid, in its box or in the one beside.
// `within` (m; 0 for a ray that names no surface): how far off a face the
// origin may lie, for a ray that says it leaves a surface the contract's
// bound (twice `scene_surface_offset`: the offset along the surface's normal
// plus the point's own error, which the offset bounds). `bare` (m): half the
// contract's offset of a ray of no width at the origin, at most for one that
// names none; the origin's place in the grid rounds finer than that by 8
// times or more (its few ulps, 2.4e-7 |p| against `bare`'s 2e-6 |p|).
fn on_solid_face(org: vec3<f32>, r: i32, within: f32, bare: f32) -> SolidFace {
    let spot = grid_spot(org, vec3<f32>(0.0), 0.0);
    if !spot.ok { return no_face(); }
    let box = place_at(spot.face, level_near(org), spot.cell, r);
    if box.level == LOST { return no_face(); }
    if box.level == ROCK { return SolidFace(NONE, vec4<i32>(0), vec3<i32>(0), ROCK_PAIR | box.rock, true, 3u, 0u, false); }
    // The origin in the box, in cells of its level.
    let level = u32(box.level);
    let size = cell_size(box.level);
    let near = near_face(size, within, bare);
    let o = (vec3<f32>(params.faces[spot.face].cell.xyz - box.lo) + spot.at) / f32(1u << level);
    var out = no_face();
    if box.slot == NONE {
        // Air: across its walls near the origin.
        let reach = max(ON_FACE, select(bare, within, within > 0.0) / size);
        var best = NEVER;
        let wide = vec3<f32>((box.hi - box.lo) >> vec3<u32>(level));
        for (var axis = 0u; axis < 3u; axis++) {
            for (var up = 0u; up < 2u; up++) {
                let apart = abs(o[axis] - select(0.0, wide[axis], up == 1u));
                if apart > reach || apart >= best { continue; }
                var beside = spot;
                beside.cell[axis] = select(box.lo[axis] - 1, box.hi[axis], up == 1u);
                let hit = face_across(beside, org, r, within, bare, axis, 1u - up, apart * size);
                if hit.found {
                    best = apart;
                    out = hit;
                }
            }
        }
        return out;
    }
    let c = clamp(vec3<i32>(floor(o)), vec3<i32>(0), vec3<i32>(63));
    let into = clamp(o - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0));
    out.slot = box.slot;
    out.key = chunk_keys[box.slot];
    // In the open part of a shaped block's cell: walked from where it is.
    if solid_at(box.slot, c) && !filled_at(box.slot, c, into) { return no_face(); }
    if solid_at(box.slot, c) {
        out.cell = c;
        out.pair = cell_pair(box.slot, c);
        out.found = true;
        if within <= 0.0 { return out; }
        // A surface's origin inside a solid cell by no more than the bound:
        // the closest of its faces with air across, so the walk leaves it
        // cleanly (`STEPS`) instead of binding to the wrong perpendicular
        // axis at a tread and riser's crease. Deeper, the origin is no
        // terrain pixel's (a prop's buried in the ground, say): blocked.
        var best = near;
        if SHAPES {
            // Or of the faces across the middle of its own cell.
            let shape = shape_at(box.slot, c);
            let half_cell = vec3<u32>(into >= vec3<f32>(0.5));
            for (var axis = 0u; axis < 3u && shape != 0u; axis++) {
                let apart = abs(into[axis] - 0.5);
                var beside = half_cell;
                beside[axis] ^= 1u;
                if apart >= best || shape_has(shape, beside) { continue; }
                best = apart;
                out.axis = axis;
                out.sign = beside[axis];
                out.middle = true;
            }
        }
        for (var axis = 0u; axis < 3u; axis++) {
            for (var up = 0u; up < 2u; up++) {
                let apart = select(into[axis], 1.0 - into[axis], up == 1u);
                if apart >= best { continue; }
                var beside = spot;
                beside.cell[axis] = box.lo[axis] + ((c[axis] + i32(up)) << level) - i32(1u - up);
                if solid_there(beside, org, r) { continue; }
                best = apart;
                out.axis = axis;
                out.sign = up;
                out.middle = false;
            }
        }
        return out;
    }
    var best = near;
    for (var axis = 0u; axis < 3u; axis++) {
        let up = into[axis] > 0.5;
        let apart = min(into[axis], 1.0 - into[axis]);
        if apart >= best { continue; }
        var n = c;
        n[axis] += select(-1, 1, up);
        if all(n >= vec3<i32>(0)) && all(n <= vec3<i32>(63)) {
            var across = into;
            across[axis] = select(1.0, 0.0, up);
            if solid_at(box.slot, n) && filled_at(box.slot, n, across) {
                best = apart;
                // The origin is off the side of `n` facing back across.
                out = SolidFace(box.slot, chunk_keys[box.slot], n, cell_pair(box.slot, n), true, axis, select(1u, 0u, up), false);
            }
            continue;
        }
        var beside = spot;
        beside.cell[axis] = select(box.lo[axis] - 1, box.hi[axis], up);
        let hit = face_across(beside, org, r, within, bare, axis, select(1u, 0u, up), apart * size);
        if hit.found {
            best = apart;
            out = hit;
        }
    }
    return out;
}

// Whether cell `c` of the chunk of key `key` lies past its face's last
// columns. A chunk there is stored whole, but those cells hold no ground:
// what lies past the edge is the next face's, on a grid of its own.
fn past_face(key: vec4<i32>, c: vec3<i32>) -> bool {
    let cells = i32(params.table.y >> u32(key_level(key.x)));
    return any(key.yz * 64 + c.xy >= vec2<i32>(cells));
}

// Cell `c` of chunk `slot` (key `key`; past its sides, the drawn chunk's
// beside it at its level) in the chunk holding it: x that chunk's slot (-1:
// none drawn there, a Solid node), yzw the cell in it.
fn cell_owner(slot: u32, key: vec4<i32>, c: vec3<i32>) -> vec4<i32> {
    if all(c >= vec3<i32>(0)) && all(c <= vec3<i32>(63)) { return vec4<i32>(i32(slot), c); }
    let world = key.yzw * 64 + c;
    let e = find_entry(vec4<i32>(key.x, world >> vec3<u32>(6u)));
    if e == NONE { return vec4<i32>(-1, c); }
    let v = chunk_table[e * 2u + 1u];
    let kind = entry_kind(v);
    if kind == KIND_SOLID || v.x < 0 { return vec4<i32>(-1, c); }
    return vec4<i32>(v.x, world & vec3<i32>(63));
}

// Whether cell `c` of chunk `slot` (key `key`; past its sides, the drawn
// chunk's beside it at its level) lets light through: a thin two-sided
// surface (`voxel_surface`) whose face takes from behind what reaches its
// far side, as the pixels' sun (`shadow`) and local lights' walks
// (`hit_walk`'s `through`) take it.
fn lets_light_through(slot: u32, key: vec4<i32>, c: vec3<i32>) -> bool {
    let o = cell_owner(slot, key, c);
    if o.x < 0 { return false; }
    let s = u32(o.x);
    return material_transmission(slot_material(shown_material(cell_pair(s, o.yzw), s, o.yzw, false, vec3<f32>(o.yzw) + 0.5))) > 0.0;
}

// Where each ray of a nearest-hit stream starts in this volume
// (`ray_enter_nearest`, a row a ray, or `ray_enter_runs`, a row a run of
// rays from one origin; read by the walk's kernel after it): the entry
// (`enter_volume`, `on_solid_face`) and the walk run as kernels of their
// own, so the walk's keeps its registers. `what`: START_* (x) and the
// chunk of a solid cell the ray starts in (y), or the dither its walk looks
// at a switch between levels with (z, START_WALK: `stream_side`); `at`: the
// time it starts at
// (bits), its hit pair, its cell (6 bits an axis), and what it leaves
// (THROUGH, STEPS, ON_TERRAIN).
struct RayStart {
    what: vec4<i32>,
    at: vec4<u32>,
}
@group(1) @binding(73) var<storage, read_write> ray_starts: array<RayStart>;
// A stream whose rays come in runs from one origin (`Stream::run`, in
// `ray_frame.tracer.y`; 1: none): each run's start, its first ray's
// (`ray_enter_runs`), or START_RAYS where its rays start apart.
@group(1) @binding(74) var<storage, read_write> run_starts: array<RayStart>;
// Optional per-ray surface origins (`Stream::with_origins`; 0 where none):
// recognised by `ray_enter_nearest`/`ray_enter_runs` as `SCENE_ORIGIN_SURFACE`
// or this tracer's own hits.
@group(1) @binding(75) var<storage, read> stream_origins: array<u32>;

// A walk from `at.x`; rock where it starts; no ray, or one that misses the
// volume; on a solid cell's face (inside, in cell `at.z` of chunk `what.y`).
const START_WALK: i32 = 0;
const START_ROCK: i32 = 1;
const START_MISS: i32 = 2;
const START_FACE: i32 = 3;
// A run's rows: its origin is outside the volume, so where each ray enters
// it is the ray's own (`ray_enter_nearest`).
const START_RAYS: i32 = 4;
// `RayStart::at.w`'s bit for a walk that starts past a cell that lets light
// through (`stream_enter`).
const THROUGH: u32 = 2u;
// `RayStart::at.w`'s bit for a walk of a ray leaving the terrain's own face
// (`stream_enter` with `within`): `at.y` the face (its solid cell, 6 bits an
// axis, its axis at 18, its side at 20), `at.z` that cell's chunk; the walk
// passes the steps it stands among (`steps_start`).
const STEPS: u32 = 4u;
// Set on `RayStart::at.w` when a surface ray sits on a terrain face whose cell
// has no owning chunk slot (uniform ROCK or unowned boundary), so
// `ray_occlusion` does not misclassify it as a foreign mesh pixel.
const ON_TERRAIN: u32 = 8u;

fn start_missed() -> RayStart {
    return RayStart(vec4<i32>(START_MISS, 0, 0, 0), vec4<u32>(0u));
}

// How eye-relative `org`, found at smooth cell `face` (`on_solid_face`),
// lies to its ground: `on` it (within `within` metres, or in it), too deep
// `inside` it to be on its surface, and where a ray from it along `dir`
// has left it (0: at once).
struct OnGround {
    on: bool,
    inside: bool,
    leave: f32,
}

fn on_ground(face: SolidFace, org: vec3<f32>, dir: vec3<f32>, within: f32, bare: f32) -> OnGround {
    let owner = cell_owner(face.slot, face.key, face.cell);
    if owner.x < 0 { return OnGround(true, true, 0.0); }
    let slot = u32(owner.x);
    let key = chunk_keys[slot];
    let o = cell_point(key, org);
    let cell = cell_size(key_level(key.x));
    let deep = smooth_depth(slot, owner.yzw, o) * cell;
    // Of a ray that names no surface: in the ground, or on it.
    if within <= 0.0 { return OnGround(deep >= -min(bare, ON_FACE * cell), true, 0.0); }
    if deep < -within { return OnGround(false, false, 0.0); }
    let n = smooth_normal(slot, key, owner.yzw, o, cell_axes(slot, owner.yzw), false);
    let rise = dot(n, dir);
    // Past the depth the origin's own error explains, or into the ground.
    if deep > max(within, 0.5 * cell) || dot(n, n) == 0.0 { return OnGround(true, true, 0.0); }
    if deep < 0.0 { return OnGround(true, false, 0.0); }
    if rise <= 1e-3 { return OnGround(true, true, 0.0); }
    return OnGround(true, false, min((deep + 2e-3 * cell) / rise, cell));
}

// Which side of a switch between levels a ray from eye-relative `org` sees
// (its dither `r`), and the solid face it starts on there (`on_solid_face`).
struct StreamSide {
    r: i32,
    face: SolidFace,
}

// While levels switch, a pixel shows one side by a dither of its own and a
// ray of a stream draws another by its row: a ray that leaves the coarse
// side's ground could walk the finer side's, which stands over it, and find
// itself shadowed (dark specks along every switch in a fast flight). So a
// ray that says it leaves a surface (`within`) and is on no face of the side
// its row gives it takes the side it is on.
fn stream_side(org: vec3<f32>, r: i32, within: f32, bare: f32) -> StreamSide {
    let own = StreamSide(r, on_solid_face(org, r, within, bare));
    if within <= 0.0 || params.cut.y == 0u || on_side(own.face) { return own; }
    for (var k = 0; k < 2; k++) {
        let other = k * 1023;
        let face = on_solid_face(org, other, within, bare);
        if on_side(face) { return StreamSide(other, face); }
    }
    return own;
}

// Where the picture shows eye-relative `org`, a pixel's own point: the side of
// a switch between levels that pixel shows, and the face its camera ray met
// (`hit_visibility`), if `org` lies on it. The camera's walk has found it
// already, so a ray that leaves a pixel need not search for it
// (`on_solid_face`), and it starts on the side its pixel shows. None found
// where a mesh, a shaped or smooth cell or another volume is shown there, and
// off the screen.
fn pixel_side(org: vec3<f32>, within: f32, bare: f32) -> StreamSide {
    let none = StreamSide(0, no_face());
    let clip = params.view_proj * vec4<f32>(org, 1.0);
    let size = vec2<f32>(textureDimensions(hit_visibility));
    let at = (clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5) * size;
    if SMOOTH || !(clip.w > 0.0) || !all(at >= vec2<f32>(0.0)) || !all(at < size) { return none; }
    let q = vec2<u32>(at);
    let v = textureLoad(hit_visibility, q, 0).xy;
    if v.x == NONE || !ours(v.x) { return none; }
    let cell = vec3<i32>(vec3<u32>(v.y, v.y >> 6u, v.y >> 12u) & vec3<u32>(63u));
    if SHAPES && shape_at(v.x, cell) != 0u { return none; }
    let axis = (v.y >> 18u) & 3u;
    let sign = (v.y >> 20u) & 1u;
    let key = chunk_keys[v.x];
    let near = near_face(cell_size(key_level(key.x)), within, bare);
    var o = cell_point(key, org) - vec3<f32>(cell);
    let apart = abs(o[axis] - f32(sign));
    o[axis] = 0.5;
    if apart > near || any(o < vec3<f32>(-ON_FACE)) || any(o > vec3<f32>(1.0 + ON_FACE)) { return none; }
    return StreamSide(fade_dither(q), SolidFace(v.x, key, cell, 0u, true, axis, sign, false));
}

// Whether a surface's origin is on `face`: a cell's side with air across, not
// in the solid.
fn on_side(face: SolidFace) -> bool {
    return face.found && face.slot != NONE && face.axis < 3u;
}

// Ray `index`'s start in this volume, within `reach`. `within` (m; 0: a
// thousandth of a cell, ON_FACE, at most half the contract's offset of a
// ray of no width there): how far off a solid face an origin is on
// it, for a ray that says it leaves a surface (`ray_occlusion`): such a ray
// from the terrain's own face is walked from its origin and keeps the face
// (STEPS), not taken as starting inside it. `pixel`: the origin is a pixel's
// own point (`pixel_side`).
fn stream_enter(index: u32, ray: SceneRay, reach: f32, within: f32, pixel: bool) -> RayStart {
    var out = start_missed();
    let org = stream_origin(ray);
    let dir = to_local(ray.dir);
    var start = enter_volume(org, dir, reach);
    if start < 0.0 { return out; }
    var r = fade_dither(vec2<u32>(index & 63u, index >> 6u));
    // From the origin itself (it starts in the volume) on a solid cell's
    // face: in the cell; a cell that lets light through (`lets_light_through`)
    // is passed, the walk starting where the ray leaves it (THROUGH).
    if start == 0.0 {
        let bare = 0.5 * scene_surface_offset(ray.origin, 0.0);
        var side = StreamSide(r, no_face());
        if pixel { side = pixel_side(org, within, bare); }
        if !side.face.found { side = stream_side(org, r, within, bare); }
        r = side.r;
        var face = side.face;
        // A smooth cell is found by its samples; whether the origin is on or
        // in its ground, and where the ray leaves it, by their blend.
        var ground = OnGround(face.found, true, 0.0);
        if SMOOTH && face.found && face.slot != NONE {
            ground = on_ground(face, org, dir, within, bare);
            face.found = ground.on;
        }
        if face.found {
            if face.slot != NONE && lets_light_through(face.slot, face.key, face.cell) {
                start = cell_exit(face.key, face.cell, org, dir);
                if start >= reach { return out; }
                out.at.w = THROUGH;
            } else if within > 0.0 && select(face.axis < 3u, !ground.inside, SMOOTH) {
                // Off the terrain's own face: walked from the origin, the
                // face kept for the steps it stands among (`steps_start`;
                // none known in a Solid node beside).
                out.at.w = ON_TERRAIN;
                if face.slot != NONE {
                    COUNT(252)
                    let c = vec3<u32>(face.cell);
                    out.at.y = c.x | (c.y << 6u) | (c.z << 12u) | (face.axis << 18u) | (face.sign << 20u);
                    out.at.z = face.slot;
                    out.at.w = STEPS;
                    if SMOOTH {
                        start = ground.leave;
                    } else {
                        // Rounding, or a tilted shading normal, can land the
                        // origin slightly inside the solid cell on its exposed
                        // face: a ray that leaves that face starts past it, in
                        // the air cell beside.
                        let o = cell_point(face.key, org);
                        if all(vec3<i32>(floor(o)) == face.cell) {
                            let axes = cell_axes(face.slot, face.cell);
                            let inverse = select(select(axes.i2, axes.i1, face.axis == 1u), axes.i0, face.axis == 0u);
                            let rate = dot(inverse, dir);
                            let deep = f32(face.cell[face.axis]) + select(f32(face.sign), 0.5, face.middle) - o[face.axis];
                            if abs(rate) * cell_size(key_level(face.key.x)) > 1e-6 && (rate > 0.0) == (face.sign == 1u) {
                                let size = cell_size(key_level(face.key.x));
                                start = min(deep / rate + 2e-3 * size, 0.5 * size);
                            }
                        }
                    }
                }
            } else {
                out.what = vec4<i32>(select(START_FACE, START_ROCK, face.slot == NONE), bitcast<i32>(face.slot), 0, 0);
                let c = vec3<u32>(clamp(face.cell, vec3<i32>(0), vec3<i32>(63)));
                out.at = vec4<u32>(0u, face.pair, c.x | (c.y << 6u) | (c.z << 12u), 0u);
                return out;
            }
        }
    }
    out.at.x = bitcast<u32>(start);
    out.what.x = START_WALK;
    out.what.z = r;
    return out;
}

// Where ray `index` (from start `s`) first meets this volume within
// `reach`, and whether from inside.
struct StreamEnd {
    hit: bool,
    end: WalkEnd,
    inside: bool,
}

fn stream_walk(index: u32, ray: SceneRay, s: RayStart, reach: f32) -> StreamEnd {
    let t = bitcast<f32>(s.at.x);
    if s.what.x != START_WALK {
        let c = vec3<i32>(vec3<u32>(s.at.z, s.at.z >> 6u, s.at.z >> 12u) & vec3<u32>(63u));
        return StreamEnd(s.what.x != START_MISS && t < reach, WalkEnd(true, t, bitcast<u32>(s.what.y), c, 0u, 0u, s.at.y), true);
    }
    let q = vec2<u32>(index & 63u, index >> 6u);
    let org = stream_origin(ray);
    let dir = to_local(ray.dir);
    let end = walk(org, dir, t, reach, s.what.z, stream_boxes(), level_near(org + dir * t), NONE, false, q);
    // Its first cell solid where it starts: from inside.
    return StreamEnd(end.hit && end.t < reach, end, end.t <= 0.0);
}

// The boxes a stream's walk crosses at most (`ray_frame.tracer.z`,
// `StreamTracer::with_boxes`; 0: 96, the walks' own). A walk that ends
// short of its reach meets nothing more there: an occlusion ray takes the
// sun's pages past it (`far_occlusion`).
fn stream_boxes() -> u32 {
    return select(96u, ray_frame.tracer.z, ray_frame.tracer.z > 0u);
}

// The rays of a stream in runs from one origin (`ray_frame.tracer.y`
// rays a run; 1: none).
fn stream_run() -> u32 {
    return max(ray_frame.tracer.y, 1u);
}

fn stream_within(ray: SceneRay, origin: u32) -> f32 {
    let surface = origin == SCENE_ORIGIN_SURFACE || (origin >> 28u) == ray_frame.tracer.x;
    return select(0.0, 2.0 * scene_surface_offset(ray.origin, scene_ray_width(ray)), surface);
}

// The start of each run of a stream whose rays come in runs from one
// origin, a thread a run: placing the origin in its chunk (`stream_enter`)
// is the run's, paid once, and its rays read the one row. Where the origin
// is in the volume, where a ray starts does not depend on its direction
// (its first ray's dither places it during a level's fade; the walks then
// take their own); outside, each ray enters where it reaches the volume
// (START_RAYS: `ray_enter_nearest` places them).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_enter_runs(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    let first = row * stream_run();
    if first >= ray_header.count || row >= arrayLength(&run_starts) { return; }
    let ray = stream_rays[first];
    let origin = select(0u, stream_origins[first], first < arrayLength(&stream_origins));
    var s = start_missed();
    if ray.t_max <= 0.0 {
        // No first ray: the others place themselves.
        s.what.x = START_RAYS;
    } else if stream_sees(ray) {
        s = stream_enter(first, ray, scene_hit_reach(ray, stream_hits[first]), stream_within(ray, origin), origin == SCENE_ORIGIN_SURFACE);
        if s.what.x != START_MISS && bitcast<f32>(s.at.x) > 0.0 && (s.at.w & STEPS) == 0u { s.what.x = START_RAYS; }
    }
    run_starts[row] = s;
}

// Whether ray `index` starts from its run's row (`ray_enter_runs`).
fn run_start(index: u32) -> bool {
    return stream_run() > 1u && run_starts[index / stream_run()].what.x != START_RAYS;
}

// The starts of a nearest-hit stream's rays, within what each row leaves
// (`scene_hit_reach`): those not in a run that starts as one.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_enter_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count || run_start(row) { return; }
    let ray = stream_rays[row];
    let origin = select(0u, stream_origins[row], row < arrayLength(&stream_origins));
    var s = start_missed();
    if stream_sees(ray) { s = stream_enter(row, ray, scene_hit_reach(ray, stream_hits[row]), stream_within(ray, origin), origin == SCENE_ORIGIN_SURFACE); }
    ray_starts[row] = s;
}

// A nearest-hit stream: each ray's nearest terrain within what its row
// leaves, written where nearer.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count { return; }
    var start: RayStart;
    if run_start(row) { start = run_starts[row / stream_run()]; } else { start = ray_starts[row]; }
    if start.what.x == START_MISS { return; }
    let ray = stream_rays[row];
    if start.what.x == START_WALK && (start.at.w & STEPS) != 0u {
        start.at.x = bitcast<u32>(max(bitcast<f32>(start.at.x), steps_start(start, ray)));
    }
    let s = stream_walk(row, ray, start, scene_hit_reach(ray, stream_hits[row]));
    if !s.hit { return; }
    stream_hits[row] = stream_hit(s.end.t, s.inside, s.end.slot, s.end.cell, s.end.axis, s.end.sign, s.end.material);
}

// `params.volume.w` of the cut's first volume (its dispatch asks for the
// pages the pixels' rays read, once a ray: `ask_ray_pages`); and in every
// volume's, bits 16..25 (`RAY_VOLUME_PAGES_SHIFT`): the coordinate space
// every volume the sun's occlusion pages hold is in, as a ray encodes it
// (`scene_space_of_slot`; RAY_PAGES_MIXED: volumes of several spaces, the
// pages answer only rays of every space), so every volume decides alike
// whether the pages answer a ray (`pages_hold`).
const RAY_VOLUME_FIRST: u32 = 32u;
const RAY_VOLUME_PAGES_SHIFT: u32 = 16u;
const RAY_PAGES_MIXED: u32 = 0x1ffu;

// How far an epoch's sun may be from a ray's direction: the part of the
// ray's width the two drift apart by over the ray's length to the pages'
// near plane, half the width; and the sun's disc (`sun_disc_sine`): a ray
// toward a point of the disc is the sun's, and the pages, traced along its
// centre, answer it (as a virtual shadow map answers its light's samples:
// the penumbra of what lies past the walked band is the centre's).
const PAGE_DRIFT: f32 = 0.5;

// The sine of the sun's disc's angular radius (`sun_disk_cos`: the
// atmosphere's, else the host's): how far from the centre the pages were
// traced along a ray toward the sun may point.
fn sun_disc_sine() -> f32 {
    let c = sun_disk_cos();
    return sqrt(max(1.0 - c * c, 0.0));
}

// How far (in texels of the level read) an occlusion ray answered by the
// pages walks first: its own surface, and every occluder nearer than this
// along the sun, are the walk's (exact); the pages answer from a texel short
// of there on. A page texel holds one occluder depth, and its read lights a
// receiver whose occluder lies within a texel of it along the sun (the
// bias that keeps a surface from shadowing itself across the 2x2 filter):
// from the surface itself that hid every leaf within a texel over a hit,
// which at the probe rays' footprints is a canopy (`sun_pages_under_a_canopy`
// in tests/chunks.rs: the pages lit 0.72-0.86 of GI-shaped hits under a
// forest where the walk lit 0.61, every one of the difference within the
// bias, while every texel's stored occluder was the walk's). Read from a
// texel up the sun with the band to two texels walked, nothing is hidden,
// and the surface's own slope up to 1.3 across the filter stays its own.
const PAGE_WALK_TEXELS: f32 = 2.0;

// The most the sun may turn (rad) before the pages start a new epoch
// (`sun_pages::MAX_TURN`, put in from Rust): how far a ray toward the turning
// sun may be from the current epoch's, which then asks for its pages.
const PAGE_TURN: f32 = PAGE_TURN_VALUE;

// One pixel's sun ray in so many asks for a page a frame (`ask_ray_pages`;
// `ASK_SHARE`, put in from Rust like SUN_BANDS).
const ASK_SHARE: u32 = ASK_SHARE_VALUE;

// Whether the sun's pages can answer `ray` at all: it sees every caster, and
// every volume the pages hold (`RAY_VOLUME_PAGES_SHIFT`), and pages exist.
fn pages_hold(ray: SceneRay) -> bool {
    let every = RAY_MASK_STATIC | RAY_MASK_MOVABLE;
    let held = (params.volume.w >> RAY_VOLUME_PAGES_SHIFT) & 0x1ffu;
    let space = scene_ray_space(ray);
    return (scene_ray_mask(ray) & every) == every && sun_occlusion_frame.info.x > 0.0
        && (space == SCENE_SPACE_ANY || space == held);
}

// The sine of how far the sun is from the sun of an epoch looking along
// `forward` (`PAGE_TURN` at most): the pages lag it or lead it by that much,
// and a ray toward a point of its disc is still theirs. Without it the rays toward
// the disc's far side walked whenever the sun had turned at all, a slowly
// turning sun's share of them their whole length.
fn epoch_lag(forward: vec3<f32>) -> f32 {
    let sun = to_world(params.sun.xyz);
    if !(dot(sun, -forward) > 0.0) { return 0.0; }
    return min(length(cross(sun, -forward)), PAGE_TURN);
}

// Whether epoch `e`'s pages answer `ray` read at camera-relative `p` in
// level `level`: the page there resident, its epoch's sun the ray's within
// the sun's disc, how far the sun is from it (`epoch_lag`) and `drift` (m)
// over the ray's length to the page's near plane, for a ray that reaches that
// plane; while the two suns differ, only a ray that is also within the disc
// of the sun now (the turn widens what the pages answer toward that sun's
// disc, never past its other side);
// for a reader that can walk instead (`walks`), only while the ground it was
// traced through is the same.
fn pages_answer(ray: SceneRay, e: u32, level: u32, p: vec3<f32>, drift: f32, walks: bool) -> bool {
    if sun_occlusion_frame.epochs[e].right.w == 0.0 { return false; }
    let forward = sun_occlusion_frame.epochs[e].forward.xyz;
    if dot(ray.dir, -forward) <= 0.0 { return false; }
    let at = sun_occlusion_texel(p, e, level);
    let eye = sun_occlusion_frame.epochs[e].levels[level].texel >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT);
    let slot = u32(sun_occlusion_frame.epochs[e].right.w) - 1u;
    let page = at.texel >> vec2<u32>(SUN_OCCLUSION_PAGE_SHIFT);
    let physical = sun_occlusion_physical(slot, level, page, eye);
    if physical == SUN_OCCLUSION_NONE || (walks && sun_occlusion_changed(slot, level, page)) { return false; }
    let near = bitcast<f32>(sun_occlusion_pages[sun_occlusion_frame.atlas.y + physical]);
    let length_to_near = max(dot(p, forward) - near, 0.0);
    let sine = length(cross(ray.dir, -forward));
    let lag = epoch_lag(forward);
    let within = drift + sun_disc_sine() * length_to_near;
    return length_to_near <= ray.t_max && sine * length_to_near <= within + lag * length_to_near
        && (lag == 0.0 || length(cross(ray.dir, to_world(params.sun.xyz))) * length_to_near <= within);
}

// The width of a ray the sun's pages are read and asked for at: under a
// moving sun, levels coarser (`lighting.z`: Moving Sun Shadow Coarseness), so
// that each epoch traces fewer pages.
fn page_width(width: f32) -> f32 {
    return width * f32(1u << params.lighting.z);
}

// What the sun's pages let through of an occlusion ray past its first
// PAGE_WALK_TEXELS texels, if they answer it: the finest level resident
// under the read's taps (at or above `sun_occlusion_min_level()`) up to the
// one whose texel is the largest no wider than half the ray's width, of an
// epoch whose sun is the ray's (`pages_answer`: checked at the exact read
// point `lifted` so availability matches the taps). Where the ground just
// changed the ray walks on: the page still holds the hill that was dug, or
// the tree that fell, until it is traced again. Returns
// (share, texel, blocker_dist_m); texel == 0 on miss.
fn paged_occlusion(ray: SceneRay, p: vec3<f32>, width: f32, receiver_n: vec3<f32>) -> vec3<f32> {
    let none = vec3<f32>(1.0, 0.0, 0.0);
    let finest = sun_occlusion_frame.info.x;
    if !pages_hold(ray) || width < finest { return none; }
    // A level whose texels are half the ray's width at most: the read's 2x2
    // filter then spans the ray's width rather than twice it, so its taps
    // stay on the ray (wide_occlusion_rays_leave_the_ground in
    // tests/chunks.rs). Level selection depends strictly on screen-space
    // footprint `width` (and atlas-pressure `sun_occlusion_min_level()`),
    // never chunk `cell_m`, so LOD boundaries never jump.
    let min_level = sun_occlusion_min_level();
    let want = max(sun_occlusion_level(0.5 * page_width(width)), min_level);
    // The finest level resident at the read point up to the footprint's: its
    // walked band is the shortest, and its texels resolve the most.
    for (var level = min_level; level <= want; level++) {
        let texel = finest * exp2(f32(level));
        let lift_d = (PAGE_WALK_TEXELS - 1.0) * texel;
        let lifted = p + ray.dir * lift_d;
        for (var e = 0u; e < SUN_OCCLUSION_EPOCH_COUNT; e++) {
            if !pages_answer(ray, e, level, lifted, PAGE_DRIFT * width, true) { continue; }
            let r = sun_occlusion_read_level_with_distance(lifted, receiver_n, e, level);
            if r.y > 0.0 {
                let dist = select(0.0, lift_d + r.z, r.z > 0.0);
                return vec3<f32>(r.x, texel, dist);
            }
        }
    }
    return none;
}

// How far along a pixel's ray toward the sun the pages take over from its
// walk, and how they answer it: in SUN_BANDS stretches, each four times as
// long as the last. The sun's disc blurs what stands at `a` along the ray by
// 2 a sine, so past the `a` where that is a texel of level SUN_BAND_LEVEL the
// pages are as sharp as the shadow (6.7 m for the Sun), and four times
// farther two levels coarser are. Each stretch is read down the column
// through the ray's own point at twice its start, and only what stands
// within the stretch counts (the last: anything past it), so rays toward
// points of the disc spread as they do walked: a far ridge's shadow keeps
// its penumbra. (A shadow map traced by the light's samples, as Unreal's
// virtual shadow maps are, with one read a scale.)
const SUN_BANDS: u32 = SUN_BANDS_VALUE;
const SUN_BAND_LEVEL: u32 = 1u;

// Level and start of stretch `k` (m along the ray; 0: a sun without a disc,
// which nothing blurs).
struct SunBand {
    level: u32,
    texel: f32,
    from_t: f32,
}

fn sun_band(k: u32) -> SunBand {
    let level = max(SUN_BAND_LEVEL, sun_occlusion_min_level()) + 2u * k;
    let texel = sun_occlusion_frame.info.x * exp2(f32(level));
    let sine = sun_disc_sine();
    return SunBand(level, texel, select(0.0, 0.5 * texel / max(sine, 1e-6), sine > 1e-4));
}

// Where stretch `b` of a ray from camera-relative `p` is read: at its start
// along the pages' sun `toward`, across from it by the ray's drift at twice
// that.
fn sun_band_point(p: vec3<f32>, dir: vec3<f32>, toward: vec3<f32>, b: SunBand) -> vec3<f32> {
    return p + (2.0 * dir - toward) * b.from_t;
}

// What the pages let through of a pixel's ray from camera-relative `p` past
// the first stretch from whose start on every stretch's page is resident and
// its ground unchanged: (share, how far it walks, blocker_dist_m); y == 0: it
// walks all the way. The farthest stretch first: a page the eye has just
// come to is missing up close, and the ray walks only as far as the next.
fn banded_occlusion(ray: SceneRay, p: vec3<f32>) -> vec3<f32> {
    let none = vec3<f32>(1.0, 0.0, 0.0);
    if !pages_hold(ray) { return none; }
    var share = 1.0;
    var walk = 0.0;
    var dist = 0.0;
    for (var n = SUN_BANDS; n > 0u; n--) {
        let b = sun_band(n - 1u);
        if b.from_t <= 0.0 || b.level >= u32(sun_occlusion_frame.info.y) { break; }
        var read = false;
        for (var e = 0u; e < SUN_OCCLUSION_EPOCH_COUNT; e++) {
            if sun_occlusion_frame.epochs[e].right.w == 0.0 { continue; }
            let at = sun_band_point(p, ray.dir, -sun_occlusion_frame.epochs[e].forward.xyz, b);
            if !pages_answer(ray, e, b.level, at, PAGE_DRIFT * b.texel, true) { continue; }
            let r = sun_occlusion_read_level_with_distance(at, vec3<f32>(0.0), e, b.level);
            if r.y == 0.0 { continue; }
            read = true;
            if r.x <= share && r.x < 1.0 && (n == SUN_BANDS || r.z <= 3.0 * b.from_t) {
                share = r.x;
                dist = b.from_t + r.z;
            }
            break;
        }
        if !read { break; }
        // (A read's bias hides what stands within a texel of its start.)
        walk = b.from_t + b.texel;
    }
    return vec3<f32>(share, walk, dist);
}

// What the sun's pages let through of an occlusion ray past camera-relative
// `p`, where its walk ended short of its reach without meeting anything (it
// ran out of boxes, `stream_boxes`, or off the cut), `along` its walked
// length from the lifted start origin (never stepping back behind it, and
// skipping coarse levels whose texel exceeds both `width` and `along` so a
// coarse page never self-shadows the starting ground; under `lod_bias > 0`,
// still allows the previous epoch's finer pages or non-self-shadowing
// `min_level` hits). Returns (share, answered, blocker_dist_m).
fn far_occlusion(ray: SceneRay, p: vec3<f32>, along: f32, receiver_n: vec3<f32>) -> vec3<f32> {
    let none = vec3<f32>(1.0, 0.0, 0.0);
    if !pages_hold(ray) { return none; }
    let finest = sun_occlusion_frame.info.x;
    let levels = min(u32(sun_occlusion_frame.info.y), SUN_OCCLUSION_LEVEL_COUNT);
    let min_level = sun_occlusion_min_level();
    let width = scene_ray_width(ray);
    let safe_along = max(along, 0.0);
    for (var level = 0u; level < levels; level++) {
        let texel = finest * exp2(f32(level));
        let coarse_beyond_walk = texel > max(width, safe_along);
        if coarse_beyond_walk && (min_level == 0u || level > min_level) { break; }
        let back = min(texel, safe_along);
        let at = p - ray.dir * back;
        for (var e = 0u; e < SUN_OCCLUSION_EPOCH_COUNT; e++) {
            if e == 0u && level < min_level { continue; }
            if !pages_answer(ray, e, level, at, PAGE_DRIFT * max(width, texel), false) { continue; }
            let r = sun_occlusion_read_level_with_distance(at, receiver_n, e, level);
            if r.y > 0.0 {
                let occ_dist = max(safe_along - back, 0.0) + r.z;
                // Under lod_bias > 0, never let a coarse min_level page
                // self-shadow the starting ground (accept only genuine far blockers).
                if coarse_beyond_walk && level == min_level && r.x < 1.0 && occ_dist <= texel {
                    continue;
                }
                let dist = select(0.0, occ_dist, r.z > 0.0);
                return vec3<f32>(r.x, 1.0, dist);
            }
        }
    }
    return none;
}

// Self-describing sun occlusion page requests (`SunOcclusionRequests` from
// `sun_occlusion_requests.wgsl`): stamped with the frame's `(epoch, frame,
// eye_pages)` header by `ChunkWorld::draw_sun_occlusion`, marked by
// `ask_ray_pages` via `sun_occlusion_request`.
@group(1) @binding(66) var<storage, read_write> sun_requests: SunOcclusionRequests;

// The pixels' rays (`SCENE_ORIGIN_SURFACE`) ask for the current epoch's
// pages they read (`paged_occlusion`, at camera-relative `p` read `lifted`
// up the ray, `width` the footprint `paged_occlusion` reads at; narrower than
// a texel, `banded_occlusion`), as the pixels' shading does
// (`sun_occlusion_request`): rays toward the epoch's sun within its disc and its turn
// (PAGE_TURN), one in ASK_SHARE a frame (a page spans many rays; the planner's
// budget is the pages' own, 48 a frame). Rays from other surfaces (GI's
// hits, the reference's) ask none: their footprints would churn pages for
// what no pixel shows (0.19 ms a frame of page traces on voxel_craft).
fn ask_ray_pages(index: u32, ray: SceneRay, p: vec3<f32>, width: f32) {
    let finest = sun_occlusion_frame.info.x;
    let turn = index ^ params.table.w;
    if !pages_hold(ray) || (turn & (ASK_SHARE - 1u)) != 0u { return; }
    if sun_occlusion_frame.epochs[0].right.w == 0.0 { return; }
    let toward = -sun_occlusion_frame.epochs[0].forward.xyz;
    if dot(ray.dir, toward) <= 0.0 || length(cross(ray.dir, toward)) > sun_disc_sine() + PAGE_TURN { return; }
    if width < finest {
        // A narrow one's stretches (`banded_occlusion`), one a turn.
        let b = sun_band((turn / ASK_SHARE) % SUN_BANDS);
        if b.from_t > 0.0 { sun_occlusion_request(sun_band_point(p, ray.dir, toward, b), b.texel); }
        return;
    }
    let level = max(sun_occlusion_level(0.5 * page_width(width)), sun_occlusion_min_level());
    let texel = finest * exp2(f32(level));
    sun_occlusion_request(p + ray.dir * ((PAGE_WALK_TEXELS - 1.0) * texel), texel);
}

// Where the walk of a ray leaving the terrain's own face starts (STEPS:
// `stream_enter` found it on face `s.at.y` of cell chunk `s.at.z`): past the
// steps its surface's normal already stands for. A face lit by a normal
// other than its own (natural steps by their slope, smoothed surfaces,
// cells of a few pixels or less by the slope around them: `face_rule`,
// `face_lit`, at the footprint the ray carries, the one its surface was
// shaded at) has those steps' shadowing of each other in its normal: the
// slope's light per unit of the plane is n . l whatever the facets shade of
// each other, so a ray that walked them would take that share away a second
// time. The ray passes them (`skip_along`, as the pixels' walks) and is
// answered for everything else. A face lit by its own normal walks from its
// origin.
struct StepsFace {
    skip: f32,
    normal: vec3<f32>,
    shading: vec3<f32>,
    cell: f32,
}

fn steps_face(s: RayStart, ray: SceneRay) -> StepsFace {
    let base_start = bitcast<f32>(s.at.x);
    let slot = s.at.z;
    let cell = vec3<i32>(vec3<u32>(s.at.y, s.at.y >> 6u, s.at.y >> 12u) & vec3<u32>(63u));
    let rule = face_rule(slot, cell, (s.at.y >> 18u) & 3u, (s.at.y >> 20u) & 1u, stream_origin(ray), scene_ray_width(ray), vec3<f32>(0.0));
    var f = rule.f;
    if !rule.done {
        f = face_lit(rule, slot, cell, rule.ground);
    }
    let skip = select(base_start, max(base_start, skip_along(f, to_local(ray.dir))), f.skip > 0.0);
    return StepsFace(skip, to_world(f.normal), to_world(f.shading), f.cell);
}

fn steps_start(s: RayStart, ray: SceneRay) -> f32 {
    return steps_face(s, ray).skip;
}

// An occlusion stream: a ray the terrain meets before its end lets nothing
// through (voxels are opaque, foliage cells too, as the sun's walks see
// them); rows already blocked are left. A ray the sun's pages answer
// (`paged_occlusion`) walks only its first PAGE_WALK_TEXELS texels in each
// volume, and what the pages let through past that is multiplied in once a
// ray for every volume they hold (`scene_occlusion_far`); one whose walk ends
// short of its reach without a hit takes the pages past where it stopped
// (`far_occlusion`), never "lit", once a ray too. A pixel's ray narrower than
// the pages' texels walks its first metres and is answered by them past
// that (`banded_occlusion`). A ray that names the
// surface it leaves (`SCENE_ORIGIN_SURFACE`: a pixel's; or a hit of this
// tracer's, GI's and the reference's) and is found on the terrain's own face
// within the contract's bound (twice `scene_surface_offset`) passes the
// steps its face's normal stands for (`steps_start`) and is walked past
// them; a pixel's ray with a width off the terrain (a mesh's) is answered by
// the pages at their finest texels however narrow it is, and pixels' rays
// ask for the pages they read (`ask_ray_pages`). Its entry stays in its
// kernel: its rays (toward the
// sun, to nearby points) walk little, and a start row's write and read cost
// them more than the entry's registers do.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = ray_stream_row(id);
    if i >= ray_header.count { return; }
    let ray = stream_rays[i];
    let row = stream_hits[i];
    if !stream_sees(ray) || row.t > 0.0 { return; }
    // The origin camera-relative in the world's axes (the pages').
    let p = ray.origin + ray_offset();
    let width = scene_ray_width(ray);
    // A ray that names the surface it leaves: a pixel's (a surface its
    // consumer cannot name), or a hit of this tracer's. Found on the
    // terrain's own face within the contract's bound, it is answered for
    // everything but the steps that face's normal stands for (`steps_start`).
    let pixel = scene_hit_origin(row) == SCENE_ORIGIN_SURFACE;
    let surface = pixel || scene_hit_tracer(row) == ray_frame.tracer.x;
    var start = stream_enter(i, ray, ray.t_max, select(0.0, 2.0 * scene_surface_offset(ray.origin, width), surface), pixel);
    // A ray from a cell that lets light through starts past it, one from
    // its own steps past them: the pages answer from there too.
    let walks = start.what.x == START_WALK;
    var past = select(0.0, bitcast<f32>(start.at.x), walks && (start.at.w & THROUGH) != 0u);
    var skip = -1.0;
    var receiver_n = vec3<f32>(0.0);
    var page_lift = vec3<f32>(0.0);
    if walks && (start.at.w & STEPS) != 0u {
        let sf = steps_face(start, ray);
        skip = sf.skip;
        past = max(skip, 0.0);
        start.at.x = bitcast<u32>(skip);
        receiver_n = sf.shading;
        page_lift = sf.normal * (0.5 * sf.cell);
    }
    SKIP_PROBE
    // A pixel of a surface the terrain does not hold (a mesh's: grass, a
    // building), not on its own face: the terrain lies past the offset the
    // ray left it by, and the pages answer it at their finest texels past a
    // band of two walked, as the terrain's own shading lights such pixels
    // (`shadow`: meshes by the pages at their footprint, the finest level
    // at least), however narrow the pixel.
    let foreign = pixel && width > 0.0 && walks && (start.at.w & (STEPS | THROUGH | ON_TERRAIN)) == 0u;
    let footprint = select(width, max(width, 2.0 * sun_occlusion_frame.info.x), foreign);
    let first = (params.volume.w & RAY_VOLUME_FIRST) != 0u;
    let paged_origin = p + page_lift + ray.dir * past;
    if pixel && first { ask_ray_pages(i, ray, paged_origin, footprint); }
    // (share, how far it walks first, blocker_dist_m)
    var paged = paged_occlusion(ray, paged_origin, footprint, receiver_n);
    paged.y *= PAGE_WALK_TEXELS;
    if pixel && width > 0.0 && footprint < sun_occlusion_frame.info.x {
        paged = banded_occlusion(ray, paged_origin);
    }
    var reach = ray.t_max;
    if paged.y > 0.0 { reach = min(reach, past + paged.y); }
    let end = stream_walk(i, ray, start, reach);
    if end.hit {
        stream_hits[i] = scene_occlusion_at(row, vec3<f32>(0.0), end.end.t);
        return;
    }
    // The pages are one answer for every volume they hold: taken once a ray
    // (`scene_occlusion_far_at`), by the first volume that has it, the paged
    // read past the band or the far read past a walk that ended short.
    var far = 1.0;
    var answered = false;
    var blocker_dist = 0.0;
    if !scene_occlusion_far_answered(row) {
        if paged.y > 0.0 {
            far = paged.x;
            answered = true;
            if far < 1.0 {
                // True occluder distance from `sun_occlusion_read_level_with_distance`,
                // falling back to the walked-band distance only if unavailable.
                blocker_dist = select(max(past + paged.y, 1.0), max(past + paged.z, 1.0), paged.z > 0.0);
            }
        } else if walks && end.end.t >= 0.0 && end.end.t < reach {
            let walked = max(end.end.t - past, 0.0);
            let f = far_occlusion(ray, paged_origin + ray.dir * walked, walked, receiver_n);
            far = f.x;
            answered = f.y > 0.0;
            if answered && far < 1.0 {
                blocker_dist = select(max(end.end.t, 1.0), max(past + f.z, 1.0), f.z > 0.0);
            }
        }
    }
    if answered {
        stream_hits[i] = scene_occlusion_far_at(row, vec3<f32>(far), blocker_dist);
    }
}

// A terrain hit of a stream as its surface kernels find it again: the
// face (`axis`, `sign`) of cell `cell` of chunk `slot` (NONE: rock, a ray
// that starts in it), the material shown there, where it lies
// (eye-relative, the volume's frame), the ray's direction and footprint
// there, the face's normal toward where the ray came from (from inside:
// back along the ray), the normal it is lit with (`face_rule` at the
// footprint, `face_lit`; the face's own from inside) and whether that is the
// slope's, whose steps a ray leaving the face passes (`Face::skip`).
struct StreamFace {
    slot: u32,
    cell: vec3<i32>,
    axis: u32,
    sign: u32,
    material: u32,
    position: vec3<f32>,
    dir: vec3<f32>,
    footprint: f32,
    normal: vec3<f32>,
    shading: vec3<f32>,
    of_slope: bool,
}

// Face `f`'s surface as a hit's row: a normal that stands for the steps
// about it is a filtered one (`scene_surface_filtered`), a trunk's, a wall's
// or a boulder's its face's own.
fn stream_face_row(f: StreamFace, surface: SurfaceData) -> SceneSurface {
    let row = scene_surface_pack(surface, to_world(f.normal));
    if f.of_slope { return scene_surface_filtered(row); }
    return row;
}

fn stream_face(ray: SceneRay, hit: SceneHit) -> StreamFace {
    let payload = scene_hit_payload(hit);
    let pair = payload & 0x1ffffu;
    var f = StreamFace(hit.b, vec3<i32>(vec3<u32>(hit.c, hit.c >> 6u, hit.c >> 12u) & vec3<u32>(63u)),
        (payload >> 17u) & 3u, (payload >> 19u) & 1u, pair & 0xffu, vec3<f32>(0.0), to_local(ray.dir),
        max(scene_ray_footprint(ray, hit.t), 0.0), vec3<f32>(0.0), vec3<f32>(0.0), false);
    f.position = stream_origin(ray) + f.dir * hit.t;
    f.normal = -f.dir;
    if f.slot == NONE && !scene_hit_inside(hit) {
        // Rock met before any chunk: the side of the grid it was met by.
        f.normal = grid_axis(f.position, f.axis) * select(-1.0, 1.0, f.sign == 1u);
    }
    f.shading = f.normal;
    if f.slot != NONE {
        f.material = shown_material(pair, f.slot, f.cell, f.axis == 2u && f.sign == 1u, cell_point(chunk_keys[f.slot], f.position));
        if !scene_hit_inside(hit) {
            let rule = face_rule(f.slot, f.cell, f.axis, f.sign, f.position, f.footprint, vec3<f32>(0.0));
            var lit = rule.f;
            if !rule.done { lit = face_lit(rule, f.slot, f.cell, rule.ground); }
            f.normal = lit.normal;
            f.shading = lit.shading;
            f.of_slope = lit.skip > 0.0;
        }
    }
    f.material = material_slot(f.material);
    return f;
}

// The surface a `Diffuse` stream asks for (`SurfaceDetail::Diffuse`: what a
// probe or a diffuse bounce lights) of face `f`: the material's colour and
// patches at the footprint, varied from the cell's centre (rock: the hit),
// no voxel pigment, corner occlusion or textures (cells under the
// footprint: GI's rays are a probe ray's square wide, decimetres to metres,
// where the publish fades those out too); the row's roughness and metallic;
// its emission (none where it lights nothing, `material_emission_lights`)
// and the share it lets through, as `voxel_surface`.
fn diffuse_surface(f: StreamFace) -> SurfaceData {
    var at = f.position;
    if f.slot != NONE {
        at = cell_centre(cell_axes(f.slot, f.cell), f.cell, cell_point(chunk_keys[f.slot], f.position), f.position);
    }
    let p = params.eye_domain.xyz + vec3<i32>(floor(params.eye_domain_frac.xyz + at / DOMAIN_UNIT));
    let albedo = clamp(material_albedo(f.material, face_of(f.axis, f.sign), p, 0.0, f.footprint, 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
    let row = slot_material(f.material);
    let base = row.base_color.rgb;
    let strength = select(0.0, row.emissive.w, material_emission_lights(row.flags));
    let emissive = albedo * select(vec3<f32>(0.0), row.emissive.rgb / base, base > vec3<f32>(0.0)) * strength;
    return voxel_surface_data(albedo, to_world(f.shading), row.roughness_metallic.x, row.roughness_metallic.y, emissive, material_transmitted(row, albedo), 1.0);
}

// Whether `hit` is this tracer's, in this volume.
fn stream_ours(hit: SceneHit) -> bool {
    return scene_hit_tracer(hit) == ray_frame.tracer.x && (hit.c >> 18u) == params.volume.x;
}

// The surfaces of a `Diffuse` stream's hits this volume found
// (`diffuse_surface`).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_surface(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count { return; }
    let hit = stream_hits[row];
    if !stream_ours(hit) { return; }
    let f = stream_face(stream_rays[row], hit);
    stream_surfaces[row] = stream_face_row(f, diffuse_surface(f));
}

// The surfaces of a `Full` stream's hits this volume found: each shaded as
// the G-buffer's publish shades the face (`voxel_surface`), at the ray's
// footprint; a hit in rock, or from inside, the diffuse surface (no face
// to shade).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn ray_surface_full(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count { return; }
    let hit = stream_hits[row];
    if !stream_ours(hit) { return; }
    let f = stream_face(stream_rays[row], hit);
    var surface = diffuse_surface(f);
    if f.slot != NONE && !scene_hit_inside(hit) {
        surface = voxel_surface(f.slot, f.cell, f.axis, f.sign, f.material, f.position, f.dir, f.shading, f.footprint);
    }
    stream_surfaces[row] = stream_face_row(f, surface);
}

// ── 9. The lamps' shadow maps ────────────────────────────────────────────────
// Analytic light shadows local lights from the lights' shadow atlas, where the
// terrain draws itself as meshes do: one ray a texel of a face, from the light
// through the drawn cut, into `shadow_depths`, which `chunk_shadow.wgsl` puts
// into the face's tile.

struct ShadowFaceJob {
    face: u32,
    // The bit of `face_dirty` the face waits for; 0: it is drawn whatever.
    gate: u32,
    size: u32,
    pad: u32,
}

// The row of a shadow face (`helio_light_api::GpuShadowMatrix`).
struct ShadowFaceRow {
    mat: mat4x4<f32>,
    atlas: vec4<f32>,
    policy: vec4<u32>,
}

@group(1) @binding(90) var<uniform> shadow_job: ShadowFaceJob;
// A texel each: 1 less the depth as bits, the nearest of every volume by
// `atomicMax` (0: nothing).
@group(1) @binding(91) var<storage, read_write> shadow_depths: array<atomic<u32>>;
@group(1) @binding(92) var<storage, read> shadow_face_dirty: array<u32>;
@group(1) @binding(93) var<storage, read> shadow_face_rows: array<ShadowFaceRow>;

// The near plane of a local light's face (shadow_matrices.wgsl).
const SHADOW_NEAR: f32 = 0.05;
const SHADOW_BOXES: u32 = 128u;

@compute @workgroup_size(8, 8)
fn shadow_face(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = shadow_job.size;
    if any(id.xy >= vec2<u32>(size)) { return; }
    if shadow_job.gate != 0u && (shadow_face_dirty[shadow_job.face] & shadow_job.gate) == 0u { return; }
    let m = shadow_face_rows[shadow_job.face].mat;
    let rows = transpose(m);
    // The light: where the face's x, y and w are all zero.
    let n0 = rows[0].xyz;
    let n1 = rows[1].xyz;
    let n3 = rows[3].xyz;
    let volume = dot(n0, cross(n1, n3));
    if volume == 0.0 { return; }
    let apex = -(rows[0].w * cross(n1, n3) + rows[1].w * cross(n3, n0) + rows[3].w * cross(n0, n1)) / volume;
    // The texel's ray: along both planes through the light that hold it.
    let uv = (vec2<f32>(id.xy) + 0.5) / f32(size);
    let ndc = vec2<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    var d = normalize(cross(n0 - ndc.x * n3, n1 - ndc.y * n3));
    if dot(d, n3) < 0.0 { d = -d; }
    let forward = dot(d, n3);
    if forward <= 0.0 { return; }
    let far = rows[2] - rows[3];
    let outward = dot(far.xyz, d);
    if outward == 0.0 { return; }
    let t_far = -(dot(far.xyz, apex) + far.w) / outward;
    let t_near = SHADOW_NEAR / forward;
    let org = to_local(apex + ray_offset());
    let dir = to_local(d);
    var start = enter_volume(org, dir, t_far);
    if start < 0.0 { return; }
    start = max(start, t_near);
    if start >= t_far { return; }
    let end = walk(org, dir, start, t_far, fade_dither(id.xy), SHADOW_BOXES, level_near(org + dir * start), NONE, false, id.xy);
    if !end.hit || end.t >= t_far { return; }
    let clip = m * vec4<f32>(apex + d * max(end.t, t_near), 1.0);
    let depth = clip.z / clip.w;
    atomicMax(&shadow_depths[id.y * size + id.x], bitcast<u32>(clamp(1.0 - depth, 0.0, 1.0)));
}
