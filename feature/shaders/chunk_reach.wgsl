// Which lamps' shadow faces have changed ground inside them (`chunks::shadow`):
// a box is outside a face when all its corners lie past one of the face's clip
// planes.

// `ShadowFaceRow` of chunk_draw.wgsl.
struct FaceRow {
    mat: mat4x4<f32>,
    atlas: vec4<f32>,
    policy: vec4<u32>,
}

// The faces listed and the boxes changed.
@group(0) @binding(0) var<uniform> counts: vec4<u32>;
@group(0) @binding(1) var<storage, read> faces: array<u32>;
// Eight a box, relative to the frame's origin as the faces' matrices are.
@group(0) @binding(2) var<storage, read> corners: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rows: array<FaceRow>;
// A word a listed face: 1 where a box is inside it.
@group(0) @binding(4) var<storage, read_write> touched: array<u32>;

@compute @workgroup_size(64)
fn lamp_reach(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= counts.x { return; }
    let m = rows[faces[id.x]].mat;
    var hit = 0u;
    for (var b = 0u; b < counts.y && hit == 0u; b++) {
        // The planes every corner so far lies past.
        var outside = 63u;
        for (var c = 0u; c < 8u; c++) {
            let p = m * corners[b * 8u + c];
            outside &= u32(p.x < -p.w) | (u32(p.x > p.w) << 1u)
                | (u32(p.y < -p.w) << 2u) | (u32(p.y > p.w) << 3u)
                | (u32(p.z < 0.0) << 4u) | (u32(p.z > p.w) << 5u);
        }
        hit = u32(outside == 0u);
    }
    touched[id.x] = hit;
}
