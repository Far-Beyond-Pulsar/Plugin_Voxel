//!use helio_prelude
//!use frame_ray_stream
// A measurement (`sun_rays.rs`): one occlusion ray toward the sun from the
// visible pixels (every pixel, or one of each 2x2 block), through the frame's
// ray streams and so every tracer, against the visibility the terrain
// publishes for the sun (`DIRECTIONAL_VISIBILITY`). It draws nothing.

struct SunRaysFrame {
    // The internal size, and the traced texels' grid.
    size: vec4<u32>,
    // x: pixels a traced texel's side (1 or 2); y: the frame number; z: the
    // rays' coordinate space (the camera's); w: unused.
    info: vec4<u32>,
    // x: a pixel's width a metre of view depth.
    pixel: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: SunRaysFrame;
@group(0) @binding(1) var<uniform> camera: Camera;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;
@group(0) @binding(4) var terrain_visibility: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> header: array<atomic<u32>, 4>;
@group(0) @binding(6) var<storage, read_write> rays: array<SceneRay>;
@group(0) @binding(7) var<storage, read_write> hits: array<SceneHit>;
// The pixel a row's ray left (its index; the top bit: the surface faces the
// sun).
@group(0) @binding(8) var<storage, read_write> owners: array<u32>;
// The comparison's sums (`Stat` order in sun_rays.rs).
@group(0) @binding(9) var<storage, read_write> stats: array<atomic<u32>, 12>;
// Per pixel: the ray's visibility, the terrain's and a traced flag, 8 bits
// each (r, g, a), for the images.
@group(0) @binding(10) var<storage, read_write> picture: array<u32>;
// The rays this frame, for the comparison (which may not bind the header it
// dispatches from as storage).
@group(0) @binding(11) var<storage, read_write> ray_count: array<u32, 4>;

const FACES_SUN: u32 = 0x80000000u;
// Sums are fixed point: 1/256 of a visibility a unit.
const FIXED: f32 = 256.0;
// How far a ray reaches: past the far side of an Earth-sized planet.
const REACH: f32 = 1e9;

var<workgroup> w_count: atomic<u32>;
var<workgroup> w_base: u32;
var<workgroup> w_stats: array<atomic<u32>, 12>;

// How far a ray leaving frame point `p` starts off the surface a pixel of
// footprint `width` shows there: a few ulps of f32 at the point, 2 mm, and a
// hundredth of the footprint (the reference path tracer's rule).
fn ray_offset(p: vec3<f32>, width: f32) -> f32 {
    return 0.002 + 4e-6 * max(abs(p.x), max(abs(p.y), abs(p.z))) + 0.01 * width;
}

// The pixel traced texel `t` stands for this frame: itself, or one of its
// 2x2 block's pixels in turn over four frames.
fn traced_pixel(t: vec2<u32>) -> vec2<u32> {
    let side = frame.info.x;
    if side == 1u { return t; }
    let k = frame.info.y & 3u;
    return t * side + vec2<u32>(k & 1u, k >> 1u);
}

// A ray toward the sun a visible traced texel, compacted into the stream.
@compute @workgroup_size(8, 8)
fn sun_rays_emit(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_count, 0u); }
    workgroupBarrier();
    var want = false;
    var ray: SceneRay;
    var owner = 0u;
    if all(id.xy < frame.size.zw) {
        let pixel = traced_pixel(id.xy);
        if all(pixel < frame.size.xy) {
            let depth = textureLoad(depth_tex, vec2<i32>(pixel), 0);
            let sun = textureLoad(terrain_visibility, vec2<i32>(pixel), 0);
            if !helio_is_sky(depth) && dot(sun.yzw, sun.yzw) > 0.5 {
                let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(frame.size.xy);
                let p = helio_world_from_depth(camera.view_proj_inv, uv, depth);
                let n = helio_gbuffer_normal(textureLoad(normal_tex, vec2<i32>(pixel), 0).xyz);
                let l = normalize(sun.yzw);
                let facing = dot(n, l);
                let width = f32(frame.info.x) * frame.pixel.x * helio_view_depth(camera.proj, depth);
                let side = select(-1.0, 1.0, facing >= 0.0);
                let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_ALL), frame.info.z);
                ray = SceneRay(p + n * (side * ray_offset(p, width)), REACH, l, cone);
                owner = (pixel.y * frame.size.x + pixel.x) | select(0u, FACES_SUN, facing > 0.0);
                want = true;
            }
        }
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_count, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_count);
        w_base = select(0u, atomicAdd(&header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want {
        let n = w_base + slot;
        rays[n] = ray;
        hits[n] = SceneHit(0.0, 0u, 0u, 0u);
        owners[n] = owner;
    }
}

// The stream's dispatch for the tracers, from its count.
@compute @workgroup_size(1)
fn sun_rays_header() {
    let count = atomicLoad(&header[3]);
    atomicStore(&header[0], (count + RAY_STREAM_GROUP - 1u) / RAY_STREAM_GROUP);
    atomicStore(&header[1], 1u);
    atomicStore(&header[2], 1u);
    ray_count[0] = count;
}

fn add(stat: u32, value: u32) {
    if value > 0u { atomicAdd(&w_stats[stat], value); }
}

// Each ray's answer against the terrain's visibility at its pixel, summed a
// workgroup at a time.
@compute @workgroup_size(64)
fn sun_rays_compare(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li < 12u { atomicStore(&w_stats[li], 0u); }
    workgroupBarrier();
    let r = id.x;
    if r < ray_count[0] {
        let owner = owners[r];
        let index = owner & ~FACES_SUN;
        let pixel = vec2<i32>(i32(index % frame.size.x), i32(index / frame.size.x));
        let through = scene_occlusion_through(hits[r]);
        let traced = clamp((through.r + through.g + through.b) / 3.0, 0.0, 1.0);
        let terrain = clamp(textureLoad(terrain_visibility, pixel, 0).x, 0.0, 1.0);
        let q = vec2<u32>(vec2<f32>(traced, terrain) * 255.0 + 0.5);
        picture[index] = q.x | (q.y << 8u) | (select(1u, 2u, (owner & FACES_SUN) != 0u) << 24u);
        add(0u, 1u);
        if (owner & FACES_SUN) != 0u {
            let d = traced - terrain;
            add(1u, 1u);
            add(2u, u32(traced * FIXED + 0.5));
            add(3u, u32(terrain * FIXED + 0.5));
            add(4u, u32(abs(d) * FIXED + 0.5));
            add(5u, u32(d * d * FIXED + 0.5));
            add(6u, u32(abs(d) > 0.5));
            add(7u, u32(traced < 0.5 && terrain >= 0.5));
            add(8u, u32(traced >= 0.5 && terrain < 0.5));
            add(9u, u32(abs(d) > 0.1));
            add(10u, u32(traced > 0.0 && traced < 1.0));
            add(11u, u32(terrain > 0.02 && terrain < 0.98));
        }
    }
    workgroupBarrier();
    if li < 12u {
        let v = atomicLoad(&w_stats[li]);
        if v > 0u { atomicAdd(&stats[li], v); }
    }
}
