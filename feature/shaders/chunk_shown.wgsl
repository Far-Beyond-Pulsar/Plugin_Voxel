// Which chunks the view shows (`chunks::shown`): the slot of the chunk one
// pixel of every BLOCK x BLOCK block hit (NONE: none), row by row. The pixel
// moves inside its block every frame and visits all of them.

const BLOCK: u32 = 16u;
const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var visibility: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> shown: array<u32>;
// x: the frame.
@group(0) @binding(2) var<uniform> frame: vec4<u32>;

@compute @workgroup_size(8, 8)
fn chunks_shown(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(visibility);
    let blocks = (size + BLOCK - 1u) / BLOCK;
    if any(id.xy >= blocks) { return; }
    // 167 shares no factor with the block's 256 pixels, and lands far from
    // the last frame's pixel in both directions.
    let turn = (frame.x * 167u) % (BLOCK * BLOCK);
    let p = id.xy * BLOCK + vec2<u32>(turn % BLOCK, turn / BLOCK);
    // A block cut by the view's edge: what its pixels past it show, nothing.
    var slot = NONE;
    if all(p < size) { slot = textureLoad(visibility, p, 0).x; }
    shown[id.y * blocks.x + id.x] = slot;
}
