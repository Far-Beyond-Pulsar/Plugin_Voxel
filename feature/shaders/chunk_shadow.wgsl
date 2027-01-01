// A shadow face's terrain depths (`chunk_draw.wgsl` 9) into its tile of the
// atlas, over what other casters drew.

// x, y and size of the tile in the atlas.
@group(0) @binding(0) var<uniform> tile: vec4<u32>;
@group(0) @binding(1) var<storage, read> depths: array<u32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    let p = vec2<u32>(at.xy) - tile.xy;
    let v = depths[p.y * tile.z + p.x];
    if v == 0u { discard; }
    return 1.0 - bitcast<f32>(v);
}
