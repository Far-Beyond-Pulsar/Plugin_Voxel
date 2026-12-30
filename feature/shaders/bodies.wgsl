// Free-form voxel bodies (`helio_voxel_world::body`): asteroids, boulders and
// pieces that broke off, each a rigid box of cells turned any way. A body is
// drawn as its hull (`body_hulls`), and in each of the hull's fragments one walk of the
// pixel's ray through the chunks of one of the body's levels (`BodyLevel`);
// a hit writes the surface, its own depth and its motion. The same walk
// answers the frame's ray streams (shadows, GI, reflections), which find the
// bodies in a tree of their boxes (`BodyNode`).
//
// Composed by `bodies::draw_source` with `chunk_tree.wgsl` (a chunk's cells)
// and `chunk_look.wgsl` (what they look like). Positions are in the frame's
// space, as the G-buffer and the ray streams are.

// Where a body is and which of it is drawn (`bodies::GpuBody`).
struct Body {
    // Its frame's origin, and a finest cell's side (m).
    place: vec4<f32>,
    // Its frame's turn (a unit quaternion).
    turn: vec4<f32>,
    // The same, last frame (in this frame's space).
    prev_place: vec4<f32>,
    prev_turn: vec4<f32>,
    // The box holding it (finest cells of its own frame), and the level drawn:
    // the fraction is the share of its pixels that show the next one.
    lo: vec3<f32>,
    level: f32,
    hi: vec3<f32>,
    // Its shape's first row of `body_levels`, and how many it has.
    first_level: u32,
    // How many, and `BODY_SMOOTH`.
    levels: u32,
    // Whose materials it shows (`BodyLook`).
    look: u32,
    // The authored coordinate space it is in.
    space: u32,
    // Its hull's first corner in `body_hulls`.
    hull: u32,
}

// The chunks of a level of a shape: a box of them, x fastest, in
// `body_chunks` (NONE: air).
struct BodyLevel {
    lo: vec3<i32>,
    first: u32,
    size: vec3<i32>,
    // Where in `body_chunks` its shape's hull planes are (`hull_span`).
    planes: u32,
}

// A node of the tree of the bodies' boxes (`bodies::bvh`): the boxes of its
// four children, an axis at a time, and what each is: a node, a body
// (`BODY_LEAF`) or NONE (whose box no ray meets).
struct BodyNode {
    lo_x: vec4<f32>,
    lo_y: vec4<f32>,
    lo_z: vec4<f32>,
    hi_x: vec4<f32>,
    hi_y: vec4<f32>,
    hi_z: vec4<f32>,
    child: vec4<u32>,
}
const BODY_LEAF: u32 = 0x80000000u;
// Nodes a walk has waiting at most (`bvh::DEPTH`: three a level, and one).
const BODY_STACK: u32 = 32u;

// In `Body::levels`: the body's surface is a smooth world's, not blocks.
// Bodies of both kinds are drawn and traced by one shader, which asks each
// (`SMOOTH`, chunk_tree.wgsl) where the frame has any smooth one.
const BODY_SMOOTH: u32 = 0x80000000u;

struct BodyLook {
    index: u32,
    nodes: u32,
    screen: vec2<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> body_look: BodyLook;
@group(0) @binding(9) var<storage, read> bodies: array<Body>;
@group(0) @binding(10) var<storage, read> body_levels: array<BodyLevel>;
@group(0) @binding(11) var<storage, read> body_chunks: array<u32>;
@group(0) @binding(12) var<storage, read> body_nodes: array<BodyNode>;
// Each shape's hull, a corner after another of its triangles (finest cells);
// in the first's `w`, how many there are.
@group(0) @binding(13) var<storage, read> body_hulls: array<vec4<f32>>;

// ---- What `chunk_look.wgsl` asks of whoever it is composed with ----

// The finest cell's side of the body being shaded.
var<private> body_side: f32 = 0.1;

fn voxel_side() -> f32 {
    return body_side;
}

// Whether cell `c` (from the corner of the chunk at `key.yzw` of level row
// `key.x`, held in `slot`) is solid.
fn solid_near(slot: u32, key: vec4<i32>, c: vec3<i32>) -> bool {
    if all(c >= vec3<i32>(0)) && all(c <= vec3<i32>(63)) { return solid_at(slot, c); }
    let at = key.yzw * 64 + c;
    let beside = body_chunk(body_levels[key.x], at >> vec3<u32>(6u));
    return beside != NONE && solid_at(beside, at & vec3<i32>(63));
}

// Cell `c` of chunk `slot` (at `key.yzw` of level row `key.x`; past its sides,
// the chunk's beside it) in the chunk holding it: x its slot (-1: air), yzw the
// cell in it.
fn cell_owner(slot: u32, key: vec4<i32>, c: vec3<i32>) -> vec4<i32> {
    if all(c >= vec3<i32>(0)) && all(c <= vec3<i32>(63)) { return vec4<i32>(i32(slot), c); }
    let at = key.yzw * 64 + c;
    let beside = body_chunk(body_levels[key.x], at >> vec3<u32>(6u));
    return vec4<i32>(select(i32(beside), -1, beside == NONE), at & vec3<i32>(63));
}

// A body's grid has no edge its cells go past.
fn past_face(key: vec4<i32>, c: vec3<i32>) -> bool { return false; }

fn body_level_count(body: Body) -> u32 {
    return body.levels & ~BODY_SMOOTH;
}

// A body's blocks are cubes.
fn base_cells(slot: u32) -> bool { return false; }

// The chunk at `key` of a level (NONE: air).
fn body_chunk(level: BodyLevel, key: vec3<i32>) -> u32 {
    let at = key - level.lo;
    if any(at < vec3<i32>(0)) || any(at >= level.size) { return NONE; }
    return body_chunks[level.first + u32(at.x + level.size.x * (at.y + level.size.y * at.z))];
}

// ---- Turning ----

fn turned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unturned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return turned(vec4<f32>(-q.xyz, q.w), v);
}

// ---- The walk ----

// A ray's meeting with a box: from where to where along it, and the axis it
// enters by.
struct Slab {
    enter: f32,
    leave: f32,
    axis: u32,
}

fn slab(lo: vec3<f32>, hi: vec3<f32>, o: vec3<f32>, inv: vec3<f32>) -> Slab {
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let near = min(a, b);
    let far = max(a, b);
    let axis = select(select(2u, 1u, near.y >= near.z), 0u, near.x >= near.y && near.x >= near.z);
    return Slab(near[axis], min(far.x, min(far.y, far.z)), axis);
}

// Along an axis a ray does not move on it never reaches a side.
fn inverse(d: vec3<f32>) -> vec3<f32> {
    return 1.0 / select(d, vec3<f32>(1e-30), abs(d) < vec3<f32>(1e-30));
}

// The ends of a ray between four pairs of planes, `lo` and `hi` of a
// direction each, `o` and `d` the ray along those directions.
fn between(lo: vec4<f32>, hi: vec4<f32>, o: vec4<f32>, d: vec4<f32>) -> vec2<f32> {
    let inv = 1.0 / select(d, vec4<f32>(1e-30), abs(d) < vec4<f32>(1e-30));
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let near = min(a, b);
    let far = max(a, b);
    return vec2<f32>(max(max(near.x, near.y), max(near.z, near.w)), min(min(far.x, far.y), min(far.z, far.w)));
}

fn plane_words(at: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(body_chunks[at], body_chunks[at + 1u], body_chunks[at + 2u], body_chunks[at + 3u]));
}

// Where a ray (cells of `level`) can meet a shape's surface: between its hull's
// planes across the edges and corners of a cube (`storage::hull_planes`, at
// `at`; the box is the other six). A rock fills half of its box and most of
// its hull, so this spares the walks of rays that only cross the box's
// corners, and the steps to and past the hull of those that do not.
//
// The planes are of the finest voxels. A coarser cell is solid only with solid
// voxels in it, so it reaches past them by less than a cell along each axis;
// half a cell more keeps the walk from starting or ending on a solid one.
fn hull_span(at: u32, level: u32, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let cell = f32(1u << level);
    let shrink = 1.0 / cell;
    // Of an edge's direction, and of a corner's.
    let edge = 2.0 * (1.0 - shrink) + 0.5;
    let corner = 3.0 * (1.0 - shrink) + 0.5;
    let grow_a = vec4<f32>(edge);
    let grow_b = vec4<f32>(edge, edge, corner, corner);
    let oa = o.xxxx + vec4<f32>(o.y, -o.y, o.z, -o.z);
    let da = d.xxxx + vec4<f32>(d.y, -d.y, d.z, -d.z);
    let ob = vec4<f32>(o.y + o.z, o.y - o.z, o.x + o.y + o.z, o.x + o.y - o.z);
    let db = vec4<f32>(d.y + d.z, d.y - d.z, d.x + d.y + d.z, d.x + d.y - d.z);
    let oc = vec2<f32>(o.x - o.y + o.z, -o.x + o.y + o.z);
    let dc = vec2<f32>(d.x - d.y + d.z, -d.x + d.y + d.z);
    let a = between(plane_words(at) * shrink - grow_a, plane_words(at + 4u) * shrink + grow_a, oa, da);
    let b = between(plane_words(at + 8u) * shrink - grow_b, plane_words(at + 12u) * shrink + grow_b, ob, db);
    let last = plane_words(at + 16u) * shrink;
    let c = between(last.xyxy - vec4<f32>(corner), last.zwzw + vec4<f32>(corner), oc.xyxy, dc.xyxy);
    return vec2<f32>(max(a.x, max(b.x, c.x)), min(a.y, min(b.y, c.y)));
}

struct BodyHit {
    hit: Hit,
    slot: u32,
    key: vec3<i32>,
}

// The first solid cell of a body along `o + t d` (its level's cells) from
// `t0` to `t1`, met first by the side of its box along `axis0`.
fn walk_body(level: BodyLevel, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, axis0: u32) -> BodyHit {
    let inv = inverse(d);
    let positive = d > vec3<f32>(0.0);
    var axis = axis0;
    var t = t0;
    var key = clamp(vec3<i32>(floor((o + d * t) / 64.0)), level.lo, level.lo + level.size - vec3<i32>(1));
    for (var n = 0u; n < 256u; n++) {
        let sides = (vec3<f32>(key) * 64.0 + select(vec3<f32>(0.0), vec3<f32>(64.0), positive) - o) * inv;
        let leave = min(sides.x, min(sides.y, sides.z));
        let slot = body_chunk(level, key);
        if slot != NONE {
            let hit = trace_chunk(slot, o - vec3<f32>(key) * 64.0, d, t, min(leave, t1), axis, vec2<i32>(0, 64), false);
            if hit.hit { return BodyHit(hit, slot, key); }
        }
        if leave >= t1 { break; }
        axis = select(select(2u, 1u, sides.y <= sides.z), 0u, sides.x <= sides.y && sides.x <= sides.z);
        t = max(leave, t);
        key[axis] += select(-1, 1, positive[axis]);
        if any(key < level.lo) || any(key >= level.lo + level.size) { break; }
    }
    return BodyHit(Hit(t1, vec3<i32>(0), axis, false, 0u, false), NONE, key);
}

// ---- The surface ----

// A face of a body: a cell of a level's chunk and which side of it.
struct BodyFace {
    level: u32,
    slot: u32,
    key: vec3<i32>,
    cell: vec3<i32>,
    axis: u32,
    // 1: the axis's upper side.
    sign: u32,
    material: u32,
}

// The face `h` met on `level`, at `at` of the chunk's cells.
fn hit_face(level: u32, h: BodyHit, at: vec3<f32>) -> BodyFace {
    var material = h.hit.material & 0xffu;
    if !SMOOTH {
        let own = cell_detail(h.slot, h.hit.cell);
        if own != 0u { material = own; }
    } else {
        let index = stored_leaf(h.slot, h.hit.cell);
        if index != NONE {
            material = smooth_look(index, h.hit.cell, clamp(at - vec3<f32>(h.hit.cell), vec3<f32>(0.0), vec3<f32>(1.0))).material;
        }
    }
    return BodyFace(level, h.slot, h.key, h.hit.cell, h.hit.axis, u32(!h.hit.positive), material_slot(material));
}

// The way out of the solid around stored leaf `index` (zero: none stored):
// octahedral, a byte an axis (`bodies::storage::pack_normal`).
fn leaf_out(index: u32) -> vec3<f32> {
    let e = (leaf_normals[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
    if e == 0u { return vec3<f32>(0.0); }
    let p = vec2<f32>(f32(e & 0xffu), f32(e >> 8u)) / 127.5 - 1.0;
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let fold = max(-n.z, 0.0);
    n.x += select(fold, -fold, n.x >= 0.0);
    n.y += select(fold, -fold, n.y >= 0.0);
    return normalize(n);
}

struct BodySurface {
    surface: SurfaceData,
    // The face's own normal.
    normal: vec3<f32>,
}

// The surface of face `f` of `body` at `position` (`at`, in the level's
// cells) seen along unit `view` by a footprint `pixel_m` wide. `full`: with
// the textures and what shows up close; else what lights others.
fn body_surface(body: Body, f: BodyFace, position: vec3<f32>, at: vec3<f32>, view: vec3<f32>, pixel_m: f32, full: bool) -> BodySurface {
    body_side = body.place.w;
    let cell_m = body.place.w * f32(1u << f.level);
    let projected = cell_m / max(pixel_m, 1e-6);
    let x = turned(body.turn, vec3<f32>(1.0, 0.0, 0.0));
    let y = turned(body.turn, vec3<f32>(0.0, 1.0, 0.0));
    let z = turned(body.turn, vec3<f32>(0.0, 0.0, 1.0));
    let c = CellAxes(x * cell_m, y * cell_m, z * cell_m, x / cell_m, y / cell_m, z / cell_m);
    let out_axis = select(select(z, y, f.axis == 1u), x, f.axis == 0u);
    var face_n = out_axis * select(-1.0, 1.0, f.sign == 1u);
    let local = at - vec3<f32>(f.key) * 64.0;
    let key = vec4<i32>(i32(body.first_level + f.level), f.key);
    // Cells of a few pixels and less are lit as the surface they stand for,
    // not by which of its steps a pixel meets.
    var shading = face_n;
    let steps = select(1.0 - smoothstep(1.0, 3.0, projected), 0.0, SMOOTH);
    if SMOOTH {
        // The surface's own, and what it is lit by: the same turning evenly
        // from cell to cell, which only the camera is near enough to miss.
        let own = smooth_normal(f.slot, key, f.cell, local, c, false);
        if any(own != vec3<f32>(0.0)) { face_n = own; }
        shading = face_n;
        if full {
            let wide = smooth_normal(f.slot, key, f.cell, local, c, true);
            if dot(wide, view) < 0.0 { shading = wide; }
        }
    } else if steps > 0.0 {
        let leaf = stored_leaf(f.slot, f.cell);
        if leaf != NONE {
            let n = leaf_out(leaf);
            if any(n != vec3<f32>(0.0)) {
                let filtered = mix(face_n, turned(body.turn, n), steps);
                // Never away from the eye.
                shading = normalize(filtered - view * max(dot(filtered, view), 0.0) + face_n * 1e-3);
            }
        }
    }
    let base = f.key * 64 + f.cell;
    // The cell's place in the noise: its own frame's, so a body keeps its
    // patches as it turns, and each cell its own brightness and hue.
    // Smooth ground has no cells to tell apart: its own point.
    let centre = select(vec3<f32>(base) + 0.5, at, SMOOTH) * cell_m;
    let p = vec3<i32>(floor(centre / DOMAIN_UNIT));
    if !full {
        let face = face_of(f.axis, f.sign);
        let row = slot_material(f.material);
        let albedo = clamp(material_albedo(f.material, face, p, 0.0, pixel_m, 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
        let strength = select(0.0, row.emissive.w, material_emission_lights(row.flags));
        let glow = select(vec3<f32>(0.0), row.emissive.rgb / row.base_color.rgb, row.base_color.rgb > vec3<f32>(0.0));
        return BodySurface(voxel_surface_data(albedo, shading, row.roughness_metallic.x, row.roughness_metallic.y,
            albedo * glow * strength, material_transmitted(row, albedo), 1.0), face_n);
    }
    let slant = 1.0 / max(abs(dot(shading, view)), 1.0 / 16.0);
    let clump = f32(noise(p, 5u, 0x3a1f9e27u)) / f32(NOISE_ONE);
    let mosaic = mosaic_weight(projected);
    let shade = 0.6 * (f32(hash3(base.x, base.y, base.z, 0x68bc21ebu) & 255u) / 255.0 - 0.5) + 0.4 * clump;
    let hue = 0.6 * (f32(hash3(base.x, base.y, base.z, 0x1b873593u) & 255u) / 255.0 - 0.5) + 0.4 * clump;
    var np = NoiseParams(p, mosaic, 1.0 + voxel_materials.detail.y * shade * mosaic, hue);
    if SMOOTH { np = NoiseParams(p, 0.0, 1.0, 0.0); }
    let detail = surface_detail(f.slot, key, f.cell, f.axis, f.sign, local, pixel_m, projected, 1.0);
    let in_cell = clamp(local - vec3<f32>(f.cell), vec3<f32>(0.0), vec3<f32>(1.0));
    // No shore reaches a body: a point past any water's map.
    let point = LookPoint(f.cell, f.level, base, in_cell, local, position, vec2<f32>(1e9), pixel_m, slant, projected, 1.0);
    var look: Look;
    if SMOOTH {
        look = smooth_ground_look(f.slot, f.material, point, np, shading, c);
    } else {
        look = material_look(f.material, f.axis, f.sign, point, np, shading, c);
    }
    var normal = look.normal;
    if dot(detail.bevel, detail.bevel) > 0.0 {
        normal = normalize(normal + select(x, y, f.axis == 0u) * detail.bevel.x + select(z, y, f.axis == 2u) * detail.bevel.y);
    }
    // The steps under a pixel that is lit as one slope: rougher.
    let along = dot(face_n, shading);
    let roughness = sqrt(clamp(look.roughness * look.roughness + 0.35 * max(1.0 - along * along, 0.0) * steps, 0.0, 1.0));
    return BodySurface(voxel_surface_data(look.albedo, normal, roughness, look.metallic, look.emissive, look.transmitted,
        detail.ao * look.occlusion), face_n);
}

// ---- The G-buffer ----

struct BodyVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) body: u32,
}

@vertex
fn body_vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> BodyVertex {
    let body = bodies[instance];
    // Past the hull's last corner: its first again, triangles of no size.
    let corners = u32(body_hulls[body.hull].w);
    let corner = body_hulls[body.hull + select(0u, vertex, vertex < corners)].xyz;
    let world = body.place.xyz + turned(body.turn, corner * body.place.w);
    return BodyVertex(cameras[0].proj * (cameras[0].view * vec4<f32>(world, 1.0)), world, instance);
}

// A pixel's share of a dissolve this frame (interleaved gradient noise).
fn dissolve(pixel: vec2<f32>) -> f32 {
    let p = pixel + 5.588238 * f32(u32(cameras[0].jitter_frame.z) & 63u);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// The body's pixel at `in` along its ray from `start`; discards a miss.
fn body_pixel(in: BodyVertex, start: vec3<f32>, dir: vec3<f32>) -> GBufferDepthOutput {
    let body = bodies[in.body];
    OF_BODY(body)
    let level = min(u32(body.level + dissolve(in.clip.xy)), body_level_count(body) - 1u);
    let scale = 1.0 / (body.place.w * f32(1u << level));
    let o = unturned(body.turn, start - body.place.xyz) * scale;
    let d = unturned(body.turn, dir) * scale;
    let shrink = 1.0 / f32(1u << level);
    let s = slab(body.lo * shrink, body.hi * shrink, o, inverse(d));
    let cells = body_levels[body.first_level + level];
    let hull = hull_span(cells.planes, level, o, d);
    let t0 = max(max(s.enter, 0.0), hull.x);
    let t1 = min(s.leave, hull.y);
    if t0 > t1 { discard; }
    let h = walk_body(cells, o, d, t0, t1, s.axis);
    if !h.hit.hit { discard; }
    let position = start + dir * h.hit.t;
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, position) { discard; }
    let view_position = cameras[0].view * vec4<f32>(position, 1.0);
    let clip = cameras[0].proj * view_position;
    // A pixel's width there.
    let pixel_m = 2.0 * clip.w / (abs(cameras[0].proj[1].y) * body_look.screen.y);
    let face = hit_face(level, h, o + d * h.hit.t - vec3<f32>(h.key) * 64.0);
    let shown = body_surface(body, face, position, o + d * h.hit.t, dir, pixel_m, true);
    let at = unturned(body.turn, position - body.place.xyz) / body.place.w;
    let before = body.prev_place.xyz + turned(body.prev_turn, at * body.prev_place.w);
    let prev_clip = cameras[0].prev_view_proj * vec4<f32>(before, 1.0);
    let depth = clip.z / clip.w;
    let motion = gbuffer_motion(cameras[0].proj, cameras[0].view, in.clip.xy, depth, position, prev_clip, body_look.screen, 1u);
    return gbuffer_depth_output(shown.surface, GBUFFER_TAG_TRACED, motion, depth);
}

override HELIO_VIEW_CLIP: bool = false;

// The pixel's direction at a point of its ray.
fn pixel_direction(world: vec3<f32>) -> vec3<f32> {
    if cameras[0].proj[3].w != 0.0 { return normalize(cameras[0].forward_far.xyz); }
    return normalize(world - cameras[0].position_near.xyz);
}

// The hull's near sides: the ray starts there, and what it meets is no nearer
// (`BODY_EARLY`: the depth test may come first).
@fragment BODY_EARLY
fn body_outside(in: BodyVertex) -> GBufferDepthOutput {
    var out = body_pixel(in, in.world, pixel_direction(in.world));
    out.depth = min(out.depth, in.clip.z);
    return out;
}

// The hull's far sides, for an eye in the box: the ray starts at the eye.
@fragment
fn body_inside(in: BodyVertex) -> GBufferDepthOutput {
    let dir = pixel_direction(in.world);
    if cameras[0].proj[3].w != 0.0 {
        return body_pixel(in, in.world - dir * dot(in.world - cameras[0].position_near.xyz, dir), dir);
    }
    return body_pixel(in, cameras[0].position_near.xyz, dir);
}

// ---- The ray streams ----

struct RayFrame {
    // This tracer's number in the hits it writes.
    tracer: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(1) @binding(0) var<storage, read> ray_header: RayStreamHeader;
@group(1) @binding(1) var<storage, read> stream_rays: array<SceneRay>;
@group(1) @binding(2) var<storage, read_write> stream_hits: array<SceneHit>;
@group(1) @binding(3) var<uniform> ray_frame: RayFrame;
@group(1) @binding(4) var<storage, read_write> stream_surfaces: array<SceneSurface>;

struct Found {
    t: f32,
    inside: bool,
    body: u32,
    level: u32,
    h: BodyHit,
}

// The level of `body` a ray as wide as `footprint` walks: one its cells fill,
// and none finer than the camera is shown, so what leaves a pixel does not
// meet the finer cells under it.
fn ray_level(body: Body, footprint: f32) -> u32 {
    let wide = log2(max(footprint / body.place.w, 1.0));
    return min(u32(max(ceil(body.level), floor(wide))), body_level_count(body) - 1u);
}

// Where `ray` meets `body` no further than `reach`, walking its cells
// (`h.hit.hit`: false for a miss).
fn trace_body(ray: SceneRay, row: u32, enter: f32, reach: f32) -> Found {
    var found = Found(reach, false, NONE, 0u, BodyHit(Hit(reach, vec3<i32>(0), 0u, false, 0u, false), NONE, vec3<i32>(0)));
    let body = bodies[row];
    OF_BODY(body)
    if !scene_ray_sees_space(ray, body.space) { return found; }
    let level = ray_level(body, scene_ray_footprint(ray, max(enter, 0.0)));
    let cell_m = body.place.w * f32(1u << level);
    let o = unturned(body.turn, ray.origin - body.place.xyz) / cell_m;
    let d = unturned(body.turn, ray.dir) / cell_m;
    let shrink = 1.0 / f32(1u << level);
    let s = slab(body.lo * shrink, body.hi * shrink, o, inverse(d));
    // Coarse cells stand off the surface they stand for: a ray that
    // starts among them (it leaves a face of another level) starts past
    // the ones around it.
    let first = max(s.enter, select(0.0, 1.5 * cell_m, level > 0u && s.enter < 0.0));
    let end = min(s.leave, reach);
    if first >= end { return found; }
    let cells = body_levels[body.first_level + level];
    let hull = hull_span(cells.planes, level, o, d);
    let near_t = max(first, hull.x);
    let far_t = min(end, hull.y);
    if near_t >= far_t { return found; }
    let h = walk_body(cells, o, d, near_t, far_t, s.axis);
    if h.hit.hit && h.hit.t < reach {
        found = Found(h.hit.t, h.hit.t <= first && s.enter < 0.0, row, level, h);
    }
    return found;
}

// The nearest body along `ray` within `reach` (`any_hit`: the first found).
fn trace_bodies(ray: SceneRay, reach: f32, any_hit: bool) -> Found {
    var found = Found(reach, false, NONE, 0u, BodyHit(Hit(reach, vec3<i32>(0), 0u, false, 0u, false), NONE, vec3<i32>(0)));
    if body_look.nodes == 0u || (scene_ray_mask(ray) & RAY_MASK_MOVABLE) == 0u { return found; }
    let inv = inverse(ray.dir);
    // Nodes waiting, and where the ray enters each.
    var nodes: array<u32, BODY_STACK>;
    var enters: array<f32, BODY_STACK>;
    var waiting = 0u;
    var at = 0u;
    for (var n = 0u; n < body_look.nodes; n++) {
        let node = body_nodes[at];
        let ax = (node.lo_x - ray.origin.x) * inv.x;
        let bx = (node.hi_x - ray.origin.x) * inv.x;
        let ay = (node.lo_y - ray.origin.y) * inv.y;
        let by = (node.hi_y - ray.origin.y) * inv.y;
        let az = (node.lo_z - ray.origin.z) * inv.z;
        let bz = (node.hi_z - ray.origin.z) * inv.z;
        var enter = max(max(min(ax, bx), min(ay, by)), min(az, bz));
        let leave = min(min(max(ax, bx), max(ay, by)), max(az, bz));
        let met = node.child != vec4<u32>(NONE) & enter <= leave & leave >= vec4<f32>(0.0);
        enter = select(vec4<f32>(1e30), enter, met);
        // The children met, near to far: the bodies at once, the nodes put
        // down so that the nearest is taken up first.
        let first = waiting;
        for (var k = 0u; k < 4u; k++) {
            let near = min(min(enter.x, enter.y), min(enter.z, enter.w));
            if near >= found.t || near >= 1e30 { break; }
            let i = select(select(select(3u, 2u, enter.z == near), 1u, enter.y == near), 0u, enter.x == near);
            let child = node.child[i];
            enter[i] = 1e30;
            if (child & BODY_LEAF) != 0u {
                let hit = trace_body(ray, child & ~BODY_LEAF, near, found.t);
                if hit.body != NONE {
                    found = hit;
                    if any_hit { return found; }
                }
            } else if waiting < BODY_STACK {
                for (var j = waiting; j > first; j--) {
                    nodes[j] = nodes[j - 1u];
                    enters[j] = enters[j - 1u];
                }
                nodes[first] = child;
                enters[first] = near;
                waiting += 1u;
            }
        }
        // What was found since is nearer than some of those waiting.
        var next = NONE;
        while waiting > 0u && next == NONE {
            waiting -= 1u;
            if enters[waiting] < found.t { next = nodes[waiting]; }
        }
        if next == NONE { break; }
        at = next;
    }
    return found;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn body_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count { return; }
    let ray = stream_rays[row];
    if ray.t_max <= 0.0 { return; }
    let found = trace_bodies(ray, scene_hit_reach(ray, stream_hits[row]), false);
    if found.body == NONE { return; }
    let body = bodies[found.body];
    OF_BODY(body)
    let cell_m = body.place.w * f32(1u << found.level);
    let at = unturned(body.turn, ray.origin + ray.dir * found.t - body.place.xyz) / cell_m - vec3<f32>(found.h.key) * 64.0;
    let f = hit_face(found.level, found.h, at);
    // `surface_face` reads it back.
    let payload = found.body | (f.axis << 20u) | (f.sign << 22u);
    let c = vec3<u32>(f.cell);
    stream_hits[row] = scene_nearest(ray_frame.tracer, max(found.t, 1e-6), found.inside, payload, f.slot | (f.level << 27u),
        c.x | (c.y << 6u) | (c.z << 12u) | (f.material << 18u));
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn body_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= ray_header.count { return; }
    let ray = stream_rays[row];
    let so_far = stream_hits[row];
    if ray.t_max <= 0.0 || so_far.t > 0.0 { return; }
    let found = trace_bodies(ray, ray.t_max, true);
    if found.body == NONE { return; }
    stream_hits[row] = scene_occlusion_at(so_far, vec3<f32>(0.0), found.t);
}

fn stream_surface(row: u32, full: bool) {
    if row >= ray_header.count { return; }
    let hit = stream_hits[row];
    if hit.t <= 0.0 || scene_hit_tracer(hit) != ray_frame.tracer { return; }
    let payload = scene_hit_payload(hit);
    let body = bodies[payload & 0xfffffu];
    if body.look != body_look.index { return; }
    OF_BODY(body)
    let ray = stream_rays[row];
    let level = hit.b >> 27u;
    let cell = vec3<i32>(vec3<u32>(hit.c, hit.c >> 6u, hit.c >> 12u) & vec3<u32>(63u));
    let position = ray.origin + ray.dir * hit.t;
    let at = unturned(body.turn, position - body.place.xyz) / (body.place.w * f32(1u << level));
    // The chunk whose cell that is.
    let key = vec3<i32>(round((at - vec3<f32>(cell) - 0.5) / 64.0));
    let f = BodyFace(level, hit.b & 0x7ffffffu, key, cell, (payload >> 20u) & 3u, (payload >> 22u) & 1u, (hit.c >> 18u) & 127u);
    let footprint = max(scene_ray_footprint(ray, hit.t), 0.0);
    let inside = scene_hit_inside(hit);
    let shown = body_surface(body, f, position, at, ray.dir, footprint, full && !inside);
    stream_surfaces[row] = scene_surface_pack(shown.surface, select(shown.normal, -ray.dir, inside));
}

// What a probe or a diffuse bounce lights: no texture, nothing small.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn body_surface_diffuse(@builtin(global_invocation_id) id: vec3<u32>) {
    stream_surface(ray_stream_row(id), false);
}

// As the G-buffer shows it.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn body_surface_full(@builtin(global_invocation_id) id: vec3<u32>) {
    stream_surface(ray_stream_row(id), true);
}
