//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface

// The third tracer of `mixed_tracers`: level square sheets. Its nearest hits
// carry their surfaces; of an occlusion ray each sheet lets THROUGH pass.

struct Sheets {
    // The tracer's number, whether the stream is an occlusion stream, the sheets.
    tracer: u32,
    occlusion: u32,
    count: u32,
    pad: u32,
    // Each sheet's centre in the frame's space, and its half width.
    rows: array<vec4<f32>, 16>,
}

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<uniform> sheets: Sheets;

// Where `ray` meets sheet `k` (0: it does not).
fn meets(ray: SceneRay, k: u32) -> f32 {
    let sheet = sheets.rows[k];
    if abs(ray.dir.y) < 1e-6 { return 0.0; }
    let t = (sheet.y - ray.origin.y) / ray.dir.y;
    let off = abs(ray.origin.xz + ray.dir.xz * t - sheet.xz);
    return select(0.0, t, t > 0.0 && t < ray.t_max && max(off.x, off.y) < sheet.w);
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count || rays[row].t_max <= 0.0 { return; }
    let ray = rays[row];
    for (var k = 0u; k < sheets.count; k++) {
        let t = meets(ray, k);
        if t <= 0.0 { continue; }
        if sheets.occlusion != 0u {
            hits[row] = scene_occlusion_at(hits[row], THROUGH, t);
        } else if t < scene_hit_reach(ray, hits[row]) {
            let normal = vec3<f32>(0.0, -sign(ray.dir.y), 0.0);
            hits[row] = scene_nearest(sheets.tracer, t, false, k, 0u, 0u);
            surfaces[row] = scene_surface_pack(surface_data(COLOUR, normal, 1.0, 0.0, vec3<f32>(0.0)), normal);
        }
    }
}
