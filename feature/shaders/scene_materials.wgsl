// Voxel materials drawn with the host's scene materials: the materials'
// rows (`GpuMaterial`, `//!use material_row`, which chunk_draw.wgsl is
// composed with) and their descriptor-indexed texture table, bound as the
// publish pipeline's group 2 (`chunks::scene`). Spliced over the stub
// `voxel_scene_surface` of chunk_draw.wgsl when the device has binding arrays.

// Which rows a voxel material's faces show is the volume's own
// (`VoxelFaces`, chunk_draw.wgsl).
@group(2) @binding(1) var<storage, read> scene_materials: array<GpuMaterial>;
//!declare scene_texture_table(2, 2)
//!use scene_texture_table
// Shared with WaterSim. Layer 0 holds terrain height/coast distance/coast
// gradient; layer 1 holds travel time/front direction/shoaling. state.zw is
// the map center relative to this frame's eye, matching chunk hit positions.
struct WaterShoreParams { center_extent: vec4<f32>, state: vec4<f32> }
@group(2) @binding(6) var water_shore_fields: texture_2d_array<f32>;
// Kept in group 3: WGPU forbids uniform buffers in a group that contains
// descriptor binding arrays (the scene texture table in group 2).
@group(3) @binding(0) var<uniform> water_shore_params: WaterShoreParams;
// The texture demand's buffer (`texture_demand.wgsl`: the mip each table slot
// is read at, for the host's texture residency). Group 3 as well, for the
// same reason, and only `scene_demand` (chunk_draw.wgsl) writes it: the
// shading entries (`publish`, the ray surfaces) never touch it, so the
// terrain's shading keeps its early work and its bindings (a shader with a
// storage write has side effects), and the demand costs what the pixels of one
// block in sixteen cost (`helio_mats::feedback`).
//!use texture_demand
//!declare texture_demand_at(3, 1)
// The table's feedback parameters, in the same group: the block's side (the feedback
// resolution, as every kind's feedback pass follows it).
//!declare texture_feedback_params(3, 2)

fn voxel_demand_block() -> u32 {
    return max(texture_feedback.decimate, 1u);
}

fn swash_hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn swash_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(swash_hash12(i), swash_hash12(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(swash_hash12(i + vec2<f32>(0.0, 1.0)), swash_hash12(i + vec2<f32>(1.0)), u.x),
        u.y,
    );
}

fn swash_at(world_xz_from_eye: vec2<f32>) -> vec3<f32> {
    if water_shore_params.state.x < 0.5 { return vec3<f32>(0.0); }
    let extent = max(water_shore_params.center_extent.zw, vec2<f32>(1e-3));
    let uv = (world_xz_from_eye - water_shore_params.state.zw) / extent + vec2<f32>(0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) { return vec3<f32>(0.0); }
    // Map-relative coordinates preserve phase across camera motion and world
    // origin rebases, while keeping the noise domain local to the authored map.
    let map_xz = world_xz_from_eye - water_shore_params.state.zw;
    let size = vec2<f32>(textureDimensions(water_shore_fields, 0));
    let pixel = uv * size - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pixel));
    let f = fract(pixel);
    let hi = vec2<i32>(size) - vec2<i32>(1);
    let p00 = clamp(base, vec2<i32>(0), hi);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), hi);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), hi);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), hi);
    let shore = mix(
        mix(textureLoad(water_shore_fields, p00, 0, 0), textureLoad(water_shore_fields, p10, 0, 0), f.x),
        mix(textureLoad(water_shore_fields, p01, 0, 0), textureLoad(water_shore_fields, p11, 0, 0), f.x),
        f.y,
    );
    if shore.x < -0.3 || shore.y > 60.0 { return vec3<f32>(0.0); }
    let travel = mix(
        mix(textureLoad(water_shore_fields, p00, 1, 0), textureLoad(water_shore_fields, p10, 1, 0), f.x),
        mix(textureLoad(water_shore_fields, p01, 1, 0), textureLoad(water_shore_fields, p11, 1, 0), f.x),
        f.y,
    );
    var shore_dir = -shore.zw / max(length(shore.zw), 1e-3);
    if dot(travel.yz, travel.yz) > 0.25 { shore_dir = normalize(travel.yz); }
    let time = water_shore_params.state.y;
    let phase_noise = swash_noise(map_xz * 0.0042) * 9.0
        + swash_noise(map_xz * 0.011 + vec2<f32>(7.0)) * 2.5;
    let group = 0.45 + 0.55 * swash_noise(map_xz * 0.004
        + vec2<f32>(time * 0.021, -time * 0.017));
    let swell_dir = vec2<f32>(-0.9659258, 0.2588190);
    let exposure = mix(0.25, 1.0, smoothstep(-0.3, 0.7, dot(shore_dir, swell_dir)));
    let amplitude = 0.55;
    let wavelength = 30.0;
    let speed = 1.0;
    let runup = 0.55 * amplitude * exposure * group * smoothstep(0.35, 0.8, length(shore.zw));
    if runup < 0.02 { return vec3<f32>(0.0); }
    if shore.x > runup {
        let residual_wetness = 0.5 * (1.0 - smoothstep(runup, 1.5 * runup, shore.x));
        return vec3<f32>(0.0, 0.0, residual_wetness);
    }
    let omega = sqrt(9.81 * 6.2831853 / wavelength) * speed;
    let phase = fract((omega * time + phase_noise) / 6.2831853);
    let eta = runup * select(
        cos((phase - 0.3) / 0.7 * 1.5708),
        sin(phase / 0.3 * 1.5708),
        phase < 0.3,
    );
    let film = eta - shore.x;
    let edge = select(0.0, smoothstep(-0.01, 0.0, film) * (1.0 - smoothstep(0.0, 0.05, film)), phase < 0.35);
    let pass_phase = 0.3 + 0.7 * acos(clamp(shore.x / runup, 0.0, 1.0)) / 1.5708;
    let dry_phase = select(phase - pass_phase, phase + 1.0 - pass_phase, phase <= pass_phase);
    let dry = dry_phase * 6.2831853 / omega;
    return vec3<f32>(max(film, 0.0), edge, select(exp(-dry / 5.0), 1.0, film > 0.0));
}

// A material texture's coordinate along a face axis: base cells from `b`
// (a cell's first base cell) plus its span `span` of base cells at `t`
// across it, over `tile` base cells a texture. Exact at any planet size
// (the cell index is taken modulo the tile first); a texture wholly inside
// the span is not wrapped (no seam row at the cell's far edge).
fn tile_coord(b: i32, t: f32, span: f32, tile: i32) -> f32 {
    let start = f32(((b % tile) + tile) % tile);
    let x = (start + t * span) / f32(tile);
    return select(fract(x), min(x, 0.99999), x <= 1.0);
}

// Where material `m`'s texture is read on a face (`voxel_scene_surface` and
// `voxel_scene_demand` both ask, so the surface that is shaded and the demand
// that is noted for it cannot disagree): the scene material row of the face
// (`MATERIAL_NO_TEXTURE`: the voxel material has none there), the texture
// coordinate, and how many pixels the material's tile spans on screen.
struct SceneFace {
    row: u32,
    uv: vec2<f32>,
    tile_px: f32,
    turned: vec2<f32>, // -1: the texture is mirrored along that axis there
}

// The patch of ground around base cell `c` of a face (its two indices): a
// number that every cell nearest to the same one of a grid's jittered points,
// `size` cells apart, has in common. The borders between patches run along
// cells' edges.
fn ground_patch(c: vec2<i32>, size: i32, face: u32) -> u32 {
    let within = ((c % size) + size) % size;
    let q = (c - within) / size;
    let at = (vec2<f32>(within) + 0.5) / f32(size);
    let first = q - select(vec2<i32>(0), vec2<i32>(1), at < vec2<f32>(0.5));
    var nearest = 1e9;
    var found = 0u;
    for (var n = 0; n < 4; n++) {
        let p = first + vec2<i32>(n & 1, n >> 1u);
        let h = patch_hash(vec3<u32>(bitcast<vec2<u32>>(p), face));
        let point = vec2<f32>(p - q) + 0.15 + 0.7 * vec2<f32>(vec2<u32>(h, h >> 8u) & vec2<u32>(255u)) / 255.0;
        let away = dot(point - at, point - at);
        if away < nearest {
            nearest = away;
            found = h;
        }
    }
    return found;
}

fn patch_hash(p: vec3<u32>) -> u32 {
    var h = (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (p.z * 0xcb1ab31fu);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn voxel_scene_face(m: u32, face: u32, axis: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32) -> SceneFace {
    let row = voxel_materials.faces[material_slot(m)].face[face].row;
    if row == MATERIAL_NO_TEXTURE || row >= arrayLength(&scene_materials) {
        return SceneFace(MATERIAL_NO_TEXTURE, vec2<f32>(0.0), 0.0, vec2<f32>(1.0));
    }
    let tile_m = voxel_materials.faces[material_slot(m)].tile_m;
    let tile = max(i32(round(tile_m / params.planet.y)), 1);
    let span = f32(1u << min(level, 15u));
    let base = cell << vec3<u32>(min(level, 15u));
    // u along the face's first index, v down its second (down a side).
    var along = base.xy;
    var in_face = in_cell.xy;
    if axis == 0u {
        along = base.yz;
        in_face = in_cell.yz;
    } else if axis == 1u {
        along = base.xz;
        in_face = in_cell.xz;
    }
    var turned = vec2<f32>(1.0);
    if voxel_materials.faces[material_slot(m)].scatter != 0u && tile >= 4 {
        let which = ground_patch(along + vec2<i32>(in_face * span), tile / 2, face);
        turned = select(vec2<f32>(1.0), vec2<f32>(-1.0), (vec2<u32>(which >> 16u, which >> 17u) & vec2<u32>(1u)) != vec2<u32>(0u));
        // Whole cells further on: the texture's place stays exact.
        along = along % tile + vec2<i32>(vec2<u32>(which >> 18u, which >> 25u) & vec2<u32>(127u)) * tile / 128;
    }
    var uv = vec2<f32>(tile_coord(along.x, in_face.x, span, tile), tile_coord(along.y, in_face.y, span, tile));
    if axis != 2u { uv.y = 1.0 - uv.y; }
    uv = clamp(select(uv, 1.0 - uv, turned < vec2<f32>(0.0)), vec2<f32>(0.0), vec2<f32>(0.99999));
    // A texture's pixels on screen; a texel a half pixel wide (not a whole
    // one): TSR averages the jittered samples, so the detail the mip would
    // have averaged away is rebuilt.
    let tile_px = f32(tile) * params.planet.y / max(pixel_m, 1e-6);
    return SceneFace(row, uv, tile_px, turned);
}

// A tile this wide on the screen shows none of its texture but the mean, one
// four times as wide all of it: a tile of a few pixels repeats as a grid
// over the whole view, and what varies there is the land (`material_albedo`'s
// patches). The normals' spread stays in the roughness.
const REPEATS_PX: f32 = 14.0;

// Material `m`'s surface on face `face` (`face_of`, along `axis`) of cell
// `cell` (its index at `level`) of `level`. `in_cell` is the hit's place in the cell. A texture spans
// the material's tile (`VoxelFaces`, whole base cells; one by default) and
// runs on across cells and levels, so surfaces keep their size at any voxel
// size and distance; the mip level follows its texels' size in pixels
// (filtered, never derivative based, which would break across cells). The
// normal map's normal is in the face's texture frame (x along u, y against
// v, z out: OpenGL's), straight out without one. `slant` is how much longer
// a pixel's footprint runs along the face than across the view (one over
// the cosine of the view's angle to it): the normals under the whole
// footprint widen the roughness (specular anti-aliasing,
// `normal_map_roughness`).
fn voxel_scene_surface(m: u32, face: u32, axis: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32, slant: f32, world_xz_from_eye: vec2<f32>) -> VoxelSceneSurface {
    let swash = select(vec3<f32>(0.0), swash_at(world_xz_from_eye), face == 0u);
    let none = VoxelSceneSurface(vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, swash, 1.0, false);
    let shown = voxel_scene_face(m, face, axis, level, cell, in_cell, pixel_m);
    if shown.row == MATERIAL_NO_TEXTURE {
        return none;
    }
    let material = scene_materials[shown.row];
    let uv = shown.uv;
    let tile_px = shown.tile_px;
    let detail = smoothstep(REPEATS_PX, 4.0 * REPEATS_PX, tile_px);
    var relief = vec3<f32>(1.0);
    var texel = vec3<f32>(1.0);
    var height = 1.0;
    if scene_texture_valid(material.tex_base_color) {
        let sampled = scene_sample(material.tex_base_color, uv, tile_px);
        texel = sampled.rgb;
        height = sampled.a;
        // Its last mip is its mean (`VoxelFace::colour` holds the same).
        relief = texel / max(scene_texture_read_level(material.tex_base_color, uv, 16.0).rgb, vec3<f32>(0.002));
        relief = mix(vec3<f32>(1.0), relief, detail);
        height = mix(1.0, height, detail);
    }
    var roughness = material.roughness_metallic.x;
    var metallic = clamp(material.roughness_metallic.y, 0.0, 1.0);
    var occlusion = 1.0;
    if scene_texture_valid(material.tex_roughness) {
        // Occlusion-roughness-metallic packing: roughness is green, metallic is blue.
        let orm = scene_sample(material.tex_roughness, uv, tile_px);
        roughness *= orm.g;
        metallic *= orm.b;
        if material.tex_occlusion == material.tex_roughness { occlusion = orm.r; }
    }
    if scene_texture_valid(material.tex_occlusion) && material.tex_occlusion != material.tex_roughness {
        occlusion = scene_sample(material.tex_occlusion, uv, tile_px).r;
    }
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    if (material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u && scene_texture_valid(material.tex_normal) {
        let slot = material.tex_normal;
        let n = scene_sample(slot, uv, tile_px).rgb * 2.0 - 1.0;
        normal = normalize(mix(vec3<f32>(0.0, 0.0, 1.0), n / max(length(n), 1e-4), detail));
        normal = vec3<f32>(normal.xy * shown.turned, normal.z);
        // The spread of the normals under the pixel's whole footprint, along
        // its longer side (not the half pixel the direction is sampled at):
        // the mip whose texels are that long.
        let footprint = max(scene_texels_per_pixel(slot, tile_px) + log2(clamp(slant, 1.0, 16.0)), 0.0);
        let spread = scene_texture_read_level(slot, uv, footprint).a;
        roughness = normal_map_roughness(roughness, spread, 1.0);
    }
    return VoxelSceneSurface(relief, roughness, metallic, material.emissive.rgb * material.emissive.w * texel, normal, occlusion, swash, height, true);
}

// The mip level whose texels are a pixel wide, for texture `slot` spanning
// `tile_px` pixels: log2 of its texels per pixel.
fn scene_texels_per_pixel(slot: u32, tile_px: f32) -> f32 {
    let size = f32(scene_texture_extent(slot).x);
    return log2(size / max(tile_px, 1e-6));
}

// Texture `slot` at `uv`, its texels half a pixel wide (see
// `voxel_scene_surface`) on a texture `tile_px` pixels wide.
fn scene_sample(slot: u32, uv: vec2<f32>, tile_px: f32) -> vec4<f32> {
    let lod = max(scene_texels_per_pixel(slot, tile_px) - 1.0, 0.0);
    return scene_texture_read_level(slot, uv, lod);
}

// Notes the mip level `voxel_scene_surface` reads of each texture of the face
// (`texture_demand.wgsl`), for a hit of the frame (`scene_demand`): the same
// face and the same level as the surface reads them at (`scene_sample`: the
// texels' size over the tile's size on screen, less the half pixel TSR
// rebuilds), unclamped so a texture too coarse for its footprint says so (a
// negative level). The normal map's spread read (`footprint`, coarser than
// its sample) says nothing more.
fn voxel_scene_demand(m: u32, face: u32, axis: u32, level: u32, cell: vec3<i32>, in_cell: vec3<f32>, pixel_m: f32) {
    let shown = voxel_scene_face(m, face, axis, level, cell, in_cell, pixel_m);
    if shown.row == MATERIAL_NO_TEXTURE {
        return;
    }
    let material = scene_materials[shown.row];
    scene_note(material.tex_base_color, shown.tile_px);
    scene_note(material.tex_roughness, shown.tile_px);
    if material.tex_occlusion != material.tex_roughness {
        scene_note(material.tex_occlusion, shown.tile_px);
    }
    if (material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u {
        scene_note(material.tex_normal, shown.tile_px);
    }
}

// Texture `slot` is read at the level its texels are half a pixel wide at, on a
// tile `tile_px` pixels wide, if the surface reads it at all.
fn scene_note(slot: u32, tile_px: f32) {
    if scene_texture_valid(slot) {
        scene_texture_note_level(slot, scene_texels_per_pixel(slot, tile_px) - 1.0);
    }
}
