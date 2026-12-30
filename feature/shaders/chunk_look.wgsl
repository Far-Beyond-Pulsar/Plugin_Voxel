// What voxels look like: the terrain's (`chunk_draw.wgsl`) and the bodies'
// (`bodies.wgsl`). The material table and its variation, the scene materials
// a face shows, and the detail of a face seen up close. Whoever is composed
// with it says how long a voxel's side is (`voxel_side`), which cells
// around a cell are solid (`solid_near`), whose they are (`cell_owner`) and
// whether they lie past the edge of the grid (`past_face`).

// The terrain's materials (`engine::material_table`): each voxel material
// id's material, an ordinary material row (the materials' `GpuMaterial`,
// `//!use material_row`: its base colour, roughness, emission and, for
// two-sided foliage, the light it lets through); what its top, side and
// bottom faces show of the scene's materials (`chunks::scene`) and their
// mean colours, which everything that shades the terrain without its
// textures reads, so it all agrees with them; and how the voxel terrain
// varies it over the land (the voxel's own: tints of the face's colour by
// world-space patches, and the voxels' pigment and edges, `detail`).
const MATERIAL_SLOTS: u32 = 128u; // terrain::MATERIALS
struct VoxelFace {
    colour: vec3<f32>, // linear, its texture's mean where it has one
    row: u32, // of the scene's materials (MATERIAL_NO_TEXTURE: none)
}
struct VoxelFaces {
    face: array<VoxelFace, 3>, // top, side, bottom (`face_of`)
    tile_m: f32, // the side of a texture in the world (0: one voxel)
    scatter: u32, // 1: patches of the ground show other parts of it (`ground_patch`)
}
struct VoxelVariation {
    tints: array<vec4<f32>, 3>, // dry/middle/lush tints of a face's colour; tints[f].w 1: face f varies
}
struct VoxelMaterials {
    rows: array<GpuMaterial, MATERIAL_SLOTS>,
    faces: array<VoxelFaces, MATERIAL_SLOTS>,
    variation: array<VoxelVariation, MATERIAL_SLOTS>,
    detail: vec4<f32>, // patch contrast, pigment contrast, edge darkening, step softness
    shapes: array<vec4<u32>, 8>, // each material's block (`BlockShapes::packed`), a byte: its half cells, 0 a cube
}
@group(0) @binding(7) var<uniform> voxel_materials: VoxelMaterials;

// Material `m`'s slot of the table.
fn material_slot(m: u32) -> u32 {
    return min(m, MATERIAL_SLOTS - 1u);
}

// Voxel material `m`'s material row.
fn slot_material(m: u32) -> GpuMaterial {
    return voxel_materials.rows[material_slot(m)];
}

// Which of a material's faces (`VoxelFaces`) face `axis` (2: the radial
// one) of sign `sign` shows: 0 the top, 1 a side, 2 the bottom.
fn face_of(axis: u32, sign: u32) -> u32 {
    if axis != 2u { return 1u; }
    return select(2u, 0u, sign == 1u);
}

// The mean colour of face `face` of material `m`.
fn face_colour(m: u32, face: u32) -> vec3<f32> {
    return voxel_materials.faces[material_slot(m)].face[face].colour;
}

// Visibility of the voxel mosaic (each cell's own hue and brightness) for a
// cell `projected` pixels wide: kept down to about half a pixel; TSR
// averages what is smaller.
fn mosaic_weight(projected: f32) -> f32 {
    return smoothstep(0.35, 0.7, projected);
}

// The colour of face `face` of material `m` varied by its patches (409 m and 25.6 m), clumps
// (6.4 m and 1.6 m, fading below a few pixels) and voxels (`blade`, in
// [-0.5, 0.5], by `voxel`), at domain point `p` for a pixel `pixel` m wide.
fn material_albedo(m: u32, face: u32, p: vec3<i32>, blade: f32, pixel: f32, voxel: f32) -> vec3<f32> {
    let base = face_colour(m, face);
    let variation = voxel_materials.variation[material_slot(m)];
    if variation.tints[face].w <= 0.0 { return base; }
    let broad = f32(noise(p, 15u, 0x3c6ef372u)) / f32(NOISE_ONE);
    let patches = f32(noise(p, 11u, 0xa54ff53au)) / f32(NOISE_ONE) * clamp((12.8 - pixel) / 6.4, 0.0, 1.0);
    var clumps = 0.0;
    if pixel < 3.2 {
        clumps += 0.35 * f32(noise(p, 9u, 0x510e527fu)) / f32(NOISE_ONE) * clamp((3.2 - pixel) / 1.6, 0.0, 1.0);
    }
    if pixel < 0.8 {
        clumps += 0.3 * f32(noise(p, 7u, 0x9b05688cu)) / f32(NOISE_ONE) * clamp((0.8 - pixel) / 0.4, 0.0, 1.0);
    }
    let t = clamp(0.52 + voxel_materials.detail.x * (0.7 * broad + 0.16 * patches + clumps) + voxel_materials.detail.y * blade * voxel, 0.0, 1.0);
    let dry = base * variation.tints[0].rgb;
    let middle = base * variation.tints[1].rgb;
    let lush = base * variation.tints[2].rgb;
    return select(mix(middle, lush, t * 2.0 - 1.0), mix(dry, middle, t * 2.0), t < 0.5);
}

// Whether cell `c` (`solid_near`) is a whole block: another shape shades
// what is beside it by its own form, which the rays find.
fn cube_near(slot: u32, key: vec4<i32>, c: vec3<i32>) -> bool {
    if !solid_near(slot, key, c) { return false; }
    return !SHAPES || shape_at(slot, c) == 0u;
}

struct SurfaceDetail {
    ao: f32,
    bevel: vec2<f32>,
}

// Close-up corner ambient occlusion, edge darkening, and exposed convex micro-bevel
// for voxels resolved to several pixels on screen.
fn surface_detail(
    slot: u32,
    key: vec4<i32>,
    cell: vec3<i32>,
    axis: u32,
    sign: u32,
    local: vec3<f32>,
    pixel_m: f32,
    projected: f32,
    smooth_ground: f32,
) -> SurfaceDetail {
    if SMOOTH { return SurfaceDetail(1.0, vec2<f32>(0.0)); }
    let voxel_px = voxel_side() / max(pixel_m, 1e-6);
    // A shaped block's own sides are no sides of its cell.
    if SHAPES && shape_at(slot, cell) != 0u { return SurfaceDetail(1.0, vec2<f32>(0.0)); }
    let ao_weight = smoothstep(1.0, 3.0, voxel_px) * smoothstep(0.75, 1.25, projected) * smooth_ground;
    if ao_weight <= 0.0 {
        return SurfaceDetail(1.0, vec2<f32>(0.0));
    }
    let out_dir = select(-1, 1, sign == 1u);
    let along = vec3<i32>(select(0, out_dir, axis == 0u), select(0, out_dir, axis == 1u), select(0, out_dir, axis == 2u));
    let du = vec3<i32>(select(1, 0, axis == 0u), select(0, 1, axis == 0u), 0);
    let dv = vec3<i32>(0, select(0, 1, axis == 2u), select(1, 0, axis == 2u));
    let f = cell + along;
    let s0 = cube_near(slot, key, f - du);
    let s1 = cube_near(slot, key, f + du);
    let s2 = cube_near(slot, key, f - dv);
    let s3 = cube_near(slot, key, f + dv);
    let c00 = corner_ao(s0, s2, cube_near(slot, key, f - du - dv));
    let c10 = corner_ao(s1, s2, cube_near(slot, key, f + du - dv));
    let c01 = corner_ao(s0, s3, cube_near(slot, key, f - du + dv));
    let c11 = corner_ao(s1, s3, cube_near(slot, key, f + du + dv));
    let in_cell = clamp(local - vec3<f32>(cell), vec3<f32>(0.0), vec3<f32>(1.0));
    let uv = vec2<f32>(dot(in_cell, vec3<f32>(du)), dot(in_cell, vec3<f32>(dv)));
    let a = mix(mix(c00, c10, uv.x), mix(c01, c11, uv.x), uv.y) / 3.0;
    var ao = mix(1.0, mix(0.42, 1.0, a), ao_weight);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let fade = clamp((projected - 3.0) / 6.0, 0.0, 1.0);
    ao *= 1.0 - voxel_materials.detail.z * fade * ao_weight * (1.0 - smoothstep(0.0, 0.12, edge));
    var bevel = vec2<f32>(0.0);
    if projected > 3.0 && edge < 0.10 {
        // Expose-bevel only on outer 10% border when both front and side neighbor cells are open air.
        let ex_u0 = uv.x < 0.10 && !s0 && !cube_near(slot, key, cell - du);
        let ex_u1 = uv.x > 0.90 && !s1 && !cube_near(slot, key, cell + du);
        let ex_v0 = uv.y < 0.10 && !s2 && !cube_near(slot, key, cell - dv);
        let ex_v1 = uv.y > 0.90 && !s3 && !cube_near(slot, key, cell + dv);
        let bu = select(0.0, -(1.0 - smoothstep(0.0, 0.10, uv.x)), ex_u0)
               + select(0.0, 1.0 - smoothstep(0.0, 0.10, 1.0 - uv.x), ex_u1);
        let bv = select(0.0, -(1.0 - smoothstep(0.0, 0.10, uv.y)), ex_v0)
               + select(0.0, 1.0 - smoothstep(0.0, 0.10, 1.0 - uv.y), ex_v1);
        bevel = vec2<f32>(bu, bv) * (0.25 * fade * ao_weight);
    }
    return SurfaceDetail(ao, bevel);
}

fn corner_ao(side1: bool, side2: bool, corner: bool) -> f32 {
    if side1 && side2 { return 0.0; }
    return 3.0 - f32(u32(side1) + u32(side2) + u32(corner));
}

// What varies a voxel's colour: its point in the noise's domain, how much of
// the mosaic shows (`mosaic_weight`), its own brightness and hue.
struct NoiseParams {
    p: vec3<i32>,
    mosaic: f32,
    pigment: f32,
    hue: f32,
}

// A voxel material's surface from the host's scene materials (`chunks::scene`:
// textures through Helio's material table); `valid` is false where the host
// maps none, or draws without them.
struct VoxelSceneSurface {
    // Its base colour texture over the texture's own mean: what it adds to
    // the face's colour (`VoxelFace`).
    relief: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    // In the face's texture frame (x along u, y against v, z out).
    normal: vec3<f32>,
    occlusion: f32,
    swash: vec3<f32>,
    // How high the ground stands there, 0 to 1 (`height_share`): the base
    // colour texture's alpha, 1 in a texture without heights.
    height: f32,
    valid: bool,
}

SCENE_MATERIALS

// Shading normal `n` bent by texture normal `t` (in the face's texture
// frame: `voxel_scene_surface`) on a face along `axis` of a cell of axes `c`:
// the texture's u and up directions there (cell axes, as `voxel_scene_surface`
// lays textures on faces), made perpendicular to `n`.
fn textured_normal(n: vec3<f32>, t: vec3<f32>, c: CellAxes, axis: u32) -> vec3<f32> {
    if t.z >= 0.9999 { return n; }
    // u, and up the texture (against v): x and -y on a top or bottom; y or
    // x and up (z) on the sides.
    var u = c.m0;
    var up = -c.m1;
    if axis == 0u {
        u = c.m1;
        up = c.m2;
    } else if axis == 1u {
        up = c.m2;
    }
    let tu = normalize(u - n * dot(n, u));
    var tv = cross(n, tu);
    tv *= select(-1.0, 1.0, dot(tv, up) >= 0.0);
    return normalize(tu * t.x + tv * t.y + n * t.z);
}

// A cell's axes: the grid's derivatives at its centre (m0..m2: metres of
// the volume's frame a cell along each index) and their inverse's rows
// (i0..i2: cells a metre), which take cell-space normals out.
struct CellAxes {
    m0: vec3<f32>,
    m1: vec3<f32>,
    m2: vec3<f32>,
    i0: vec3<f32>,
    i1: vec3<f32>,
    i2: vec3<f32>,
}

// What a material looks like on a face: the host's scene material there
// (`voxel_scene_surface`), else the voxel material's own colour, varied.
struct Look {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    occlusion: f32,
    emissive: vec3<f32>,
    transmitted: vec3<f32>,
    normal: vec3<f32>,
    swash: vec3<f32>,
    // `VoxelSceneSurface::height`.
    height: f32,
    // Whether the scene's material gave it (it differs by the face).
    textured: bool,
}

// Where a look is taken: cell `cell` of its chunk, the point in the chunk's
// cells (`local`) and in the cell, eye-relative `position`, seen by a
// footprint `pixel_m` wide.
struct LookPoint {
    cell: vec3<i32>,
    level: u32,
    base_cell: vec3<i32>,
    in_cell: vec3<f32>,
    local: vec3<f32>,
    position: vec3<f32>,
    world_xz: vec2<f32>,
    pixel_m: f32,
    slant: f32,
    projected: f32,
    smooth_ground: f32,
}

// Material `m`'s look on face `axis`, `sign` at `at`, varied by `np`, on a
// cell of axes `c` lit with `shading`.
fn material_look(m: u32, axis: u32, sign: u32, at: LookPoint, np: NoiseParams, shading: vec3<f32>, c: CellAxes) -> Look {
    let face = face_of(axis, sign);
    let scene = voxel_scene_surface(m, face, axis, at.level, at.base_cell, at.in_cell, at.pixel_m, at.slant, at.world_xz);
    let row = slot_material(m);
    if scene.valid {
        // The texture's relief over the face's colour as everything else has
        // it (its patches over the land; the voxels' pigment is the
        // texture's job): past the last mip they are the same colour.
        let textured = min(material_albedo(m, face, np.p, 0.0, at.pixel_m, 0.0) * scene.relief, vec3<f32>(1.0));
        return Look(textured, scene.roughness, scene.metallic, scene.occlusion, scene.emissive,
            material_transmitted(row, textured), textured_normal(shading, scene.normal, c, axis), scene.swash, scene.height, true);
    }
    let albedo = material_albedo(m, face, np.p, np.hue, at.pixel_m, np.mosaic) * np.pigment;
    let base = row.base_color.rgb;
    let emissive = albedo * select(vec3<f32>(0.0), row.emissive.rgb / base, base > vec3<f32>(0.0)) * row.emissive.w;
    return Look(albedo, row.roughness_metallic.x, clamp(row.roughness_metallic.y, 0.0, 1.0), 1.0, emissive,
        material_transmitted(row, albedo), shading, scene.swash, 1.0, false);
}

// The frame's surface (`//!use frame_surface`) of a voxel material's look,
// lit with unit `normal` (the frame's axes). Materials that let light
// through are two-sided foliage: the light behind comes through tinted by
// their colour, their share of it (what lies between the light and the leaf
// is the light's visibility).
fn voxel_surface_data(albedo: vec3<f32>, normal: vec3<f32>, roughness: f32, metallic: f32, emissive: vec3<f32>, transmitted: vec3<f32>, ao: f32) -> SurfaceData {
    let m = clamp(metallic, 0.0, 1.0);
    var surface = surface_data(albedo, normal, clamp(roughness, 0.04, 1.0), m, emissive);
    surface.specular_f0 = clamp(mix(vec3<f32>(0.03), albedo, m), vec3<f32>(0.0), vec3<f32>(0.999));
    surface.ao = ao;
    return surface_with_transmission(surface, transmitted);
}

// `a` and share `w` of `b`.
fn look_mix(a: Look, b: Look, w: f32) -> Look {
    return Look(mix(a.albedo, b.albedo, w), mix(a.roughness, b.roughness, w), mix(a.metallic, b.metallic, w),
        mix(a.occlusion, b.occlusion, w), mix(a.emissive, b.emissive, w), mix(a.transmitted, b.transmitted, w),
        normalize(mix(a.normal, b.normal, w)), mix(a.swash, b.swash, w), mix(a.height, b.height, w), a.textured || b.textured);
}

// How deep two materials' textures reach into each other where they meet,
// as a share of their height.
const HEIGHT_BLEND: f32 = 0.25;

// Share `w` of a material of height `b` over one of height `a` (0 to 1,
// `VoxelSceneSurface`): the higher ground of the two shows, stones standing
// out of the sand around them. Without heights (1), `w`.
fn height_share(a: f32, b: f32, w: f32) -> f32 {
    if a >= 1.0 && b >= 1.0 { return w; }
    let ha = a + 1.0 - w;
    let hb = b + w;
    let floor_height = max(ha, hb) - HEIGHT_BLEND;
    let wa = max(ha - floor_height, 0.0);
    let wb = max(hb - floor_height, 0.0);
    return wb / (wa + wb);
}

// ---- Smooth ground ----

// The outward normal (unnormalised, the volume's frame) for ground whose
// distance grows by `g` along each cell axis (axes `f`): a covector, by
// their inverse transposed. Zero where there is none.
fn smooth_outward(g: vec3<f32>, f: CellAxes) -> vec3<f32> {
    let n = -(g.x * f.i0 + g.y * f.i1 + g.z * f.i2);
    let l = dot(n, n);
    if !(l > 1e-12) { return vec3<f32>(0.0); }
    return n * inverseSqrt(l);
}

// The ground's normal at point `o` in cell `c` of chunk `slot` (axes `f`):
// of the surface itself (the blend's gradient, which turns at the cells'
// sides), or `wide` as the difference of its distances half a cell to each
// side, which does not. Of each axis' two points one is in the cell, the
// other in the one beside it, else (no stored leaf there: the surface does
// not reach it; or a cell past the face's edge) read off the cell's own blend
// carried on. Zero where the cell stores no surface.
fn smooth_normal(slot: u32, key: vec4<i32>, c: vec3<i32>, o: vec3<f32>, f: CellAxes, wide: bool) -> vec3<f32> {
    let index = stored_leaf(slot, c);
    if index == NONE { return vec3<f32>(0.0); }
    let own = smooth_cell(index, c);
    let p = clamp(o - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0));
    if !wide { return smooth_outward(smooth_gradient(own, p), f); }
    var g = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        let side = select(-1.0, 1.0, p[axis] >= 0.5);
        var near = p;
        near[axis] -= 0.5 * side;
        var far = p;
        far[axis] += 0.5 * side;
        var beside = c;
        beside[axis] += i32(side);
        var value = smooth_blend(own, far);
        let owner = cell_owner(slot, key, beside);
        if owner.x >= 0 && !past_face(key, beside) {
            let there = stored_leaf(u32(owner.x), owner.yzw);
            if there != NONE {
                far[axis] -= side;
                value = smooth_blend(smooth_cell(there, owner.yzw), far);
            }
        }
        g[axis] = side * (value - smooth_blend(own, near));
    }
    return smooth_outward(g, f);
}

// Material `m` on smooth ground of normal `shading`: its textures laid
// along each cell axis the ground faces, blended by how much it does.
fn draped_look(m: u32, at: LookPoint, np: NoiseParams, shading: vec3<f32>, c: CellAxes) -> Look {
    let along = vec3<f32>(dot(normalize(c.m0), shading), dot(normalize(c.m1), shading), dot(normalize(c.m2), shading));
    // Nothing of an axis past 60 degrees from it, where its textures stretch
    // to twice their length.
    var share = max(abs(along) - 0.5, vec3<f32>(0.0));
    share *= share;
    let first = smooth_axis(along).x;
    var look = material_look(m, first, u32(along[first] > 0.0), at, np, shading, c);
    if !look.textured { return look; }
    var sum = share[first];
    for (var axis = 0u; axis < 3u; axis++) {
        if axis == first || share[axis] <= 0.02 * share[first] { continue; }
        sum += share[axis];
        look = look_mix(look, material_look(m, axis, u32(along[axis] > 0.0), at, np, shading, c), share[axis] / sum);
    }
    return look;
}

// The look of smooth ground at `at` of chunk `slot`: its materials there, one
// standing out of the other (`smooth_look`), `m` where it stores none.
fn smooth_ground_look(slot: u32, m: u32, at: LookPoint, np: NoiseParams, shading: vec3<f32>, c: CellAxes) -> Look {
    let index = stored_leaf(slot, at.cell);
    if index == NONE { return draped_look(m, at, np, shading, c); }
    let mixed = smooth_look(index, at.cell, at.in_cell);
    let first = material_slot(mixed.material);
    let look = draped_look(first, at, np, shading, c);
    let other = material_slot(mixed.other);
    if mixed.share <= 0.01 || other == first { return look; }
    let over = draped_look(other, at, np, shading, c);
    return look_mix(look, over, height_share(look.height, over.height, mixed.share));
}
