// Smooth worlds' chunks (feature/docs/smooth.md): what `chunk_generate.wgsl` does in
// its own way for a world whose samples keep their distances to the surface
// (smooth.wgsl, `Form::smooth`).
//
// A chunk's cells have their corners on its 65x65x65 samples.
// `smooth_columns_main` (in place of `chunk_columns_main`) gives each column
// of a job its samples' distances and materials, in the job's part of
// `cell_materials`: SMOOTH_COLUMNS columns of `CELL_WORDS`, 3 words of solid
// bits, then a byte a sample of distance and a byte of material.
// `chunk_build_main` makes the 64-tree of them: a cell is occupied where any
// of its corners is solid and full where they all are. Every leaf stored
// keeps its 5x5x5 samples (`smooth_leaf`): 32 words, 32 leaves a detail
// page, a leaf page's two pages in `detail_pages`.

// A leaf's samples: a byte each, x + 5 y + 25 z, the distance in steps of
// two units (`smooth_code`) and in bit 7 which of the leaf's two materials it
// has, bytes 125 and 126.
const SMOOTH_LEAF_WORDS: u32 = 32u;
const SMOOTH_COLUMNS: u32 = 4225u;
const SMOOTH_DISTANCES: u32 = 3u;
const SMOOTH_MATERIALS: u32 = 20u;

// A distance in 7 bits: solid from 64 up.
fn smooth_code(distance: i32) -> u32 {
    return u32((distance + SMOOTH_FAR) >> 1u);
}

// Column (x, y) of detail job `detail`, in `cell_materials`.
fn smooth_column(detail: u32, x: u32, y: u32) -> u32 {
    return (detail * SMOOTH_COLUMNS + y * 65u + x) * CELL_WORDS;
}

// A column's samples while its kernel runs: distances, and the materials
// features and edits gave them (0: the terrain's).
var<private> p_distance: array<i32, 65>;
var<private> p_material: array<u32, 65>;

// A sample's `distance` after a brush `op` holding it `depth` deep, and its
// material (`edits::apply_depths`).
fn smooth_apply(z: i32, op: u32, depth: i32, material: u32) {
    var d = p_distance[z];
    if op == 0u { d = min(d, -depth); }
    if op == 1u { d = max(d, depth); }
    p_distance[z] = d;
    if d < 0 {
        p_material[z] = 0u;
    } else if depth > 0 {
        p_material[z] = material;
    }
}

// `FaceBrush::tilted_inside`: how far inside a tilted box the offset `d`
// (half cells from its centre) is; negative outside.
fn tilted_inside(b: FaceBrush, d: vec3<i32>) -> i32 {
    var inside = min(min(b.center.w - abs(d.x), b.center.w - abs(d.y)), min(d.z - (b.k_lo - b.center.z), (b.k_hi - b.center.z) - d.z));
    for (var n = 0u; n < 3u; n++) {
        let a = b.axes[n];
        inside = min(inside, (a.w - abs(a.x * d.x + a.y * d.y + a.z * d.z)) >> 12u);
    }
    return inside;
}

// How deep the sample of level cell `k` of the column over domain point `p`
// (its half cells `ch`) lies in brush `b` (`FaceBrush::depth`).
fn brush_depth(b: FaceBrush, p: vec3<i32>, ch: vec2<i32>, k: i32, level: u32) -> i32 {
    let h = sample_half(k, level);
    if ((b.flags >> 6u) & 3u) == 1u {
        let across = i32(b.radius_half) - abs(ch - b.center.xy);
        let inside = min(min(across.x, across.y), min(b.k_hi - h, h - b.k_lo));
        // Half base cells.
        return smooth_signed(f32(inside) / f32(2u << level) * f32(SMOOTH_CELL), inside >= 0, SMOOTH_EDIT_FAR);
    }
    if ((b.flags >> 6u) & 3u) == 2u {
        let inside = tilted_inside(b, vec3<i32>(ch, h) - b.center.xyz);
        return smooth_signed(f32(inside) / f32(2u << level) * f32(SMOOTH_CELL), inside >= 0, SMOOTH_EDIT_FAR);
    }
    let q = volume_point_half(p, h);
    let rr = u32(abs(b.ball.w));
    let dq = vec3<u32>(abs(q - b.ball.xyz));
    let sum = add_wide(add_wide(mul_wide(dq.x, dq.x), mul_wide(dq.y, dq.y)), mul_wide(dq.z, dq.z));
    let r2 = mul_wide(rr, rr);
    let inside = sum.y < r2.y || (sum.y == r2.y && sum.x <= r2.x);
    // The difference of the squares is exact, the roots only scale it.
    let hi = select(sum, r2, inside);
    let lo = select(r2, sum, inside);
    let over = f32(hi.y - lo.y - select(0u, 1u, hi.x < lo.x)) * 4294967296.0 + f32(hi.x - lo.x);
    let units = over / max(f32(rr) + sqrt(f32(sum.y) * 4294967296.0 + f32(sum.x)), 1.0);
    // 1.25 cm units to 64ths of a level cell (`Grid::units_to_cells`).
    let scale = 12.5 * f32(SMOOTH_CELL) / f32(world.grid.y << level);
    return smooth_signed(select(-units, units, inside) * scale, inside, SMOOTH_EDIT_FAR);
}

// Brush refs [first, end) of `job` over a column's samples from layer `k0`,
// each read from two level cells round it (`Grid::brush_margin`).
fn smooth_brushes(job: ChunkJob, first: u32, end: u32, p: vec3<i32>, ch: vec2<i32>, level: u32, k0: i32) {
    let margin = 4 << level;
    for (var e = first; e < end; e++) {
        let b = brushes[brush_refs[job.brushes + e]];
        if b.radius_half < (1u << level) || any(abs(ch - b.center.xy) > vec2<i32>(b.center.w + margin)) { continue; }
        let from_z = max(((b.k_lo - margin) >> (level + 1u)) - k0, 0);
        let to_z = min(((b.k_hi + margin) >> (level + 1u)) + 1 - k0, 64);
        for (var z = from_z; z <= to_z; z++) {
            smooth_apply(z, (b.flags >> 4u) & 3u, brush_depth(b, p, ch, k0 + z, level), (b.flags >> 8u) & 0xffu);
        }
    }
}

// The job's baked edits (`CellEdit::apply`) over a column's samples.
fn smooth_baked(job: ChunkJob, column: u32, li: u32) {
    if job.baked == NONE { return; }
    for (var z = 0u; z < 65u; z++) {
        let edit = baked_edit(job, column, li, z);
        if edit == 0u { continue; }
        let d = min(max(p_distance[z], edit_least(edit)), edit_most(edit));
        p_distance[z] = d;
        if (edit & 0x400000u) != 0u { p_material[z] = edit >> 24u; }
        if d <= 0 { p_material[z] = 0u; }
    }
}

// The slope of a smooth footprint's column: its neighbours' height
// differences (`Planet::column_slope`: across a face's edge, twice the one
// side's).
fn smooth_slope(slot: u32, x: i32, y: i32, height: i32) -> vec2<i32> {
    let i = vec2<i32>(tile_columns[tile_at(slot, x - 1, y)].x, tile_columns[tile_at(slot, x + 1, y)].x);
    let j = vec2<i32>(tile_columns[tile_at(slot, x, y - 1)].x, tile_columns[tile_at(slot, x, y + 1)].x);
    let di = select(i, vec2<i32>(height), i == vec2<i32>(OUTSIDE));
    let dj = select(j, vec2<i32>(height), j == vec2<i32>(OUTSIDE));
    return vec2<i32>(
        (di.y - di.x) * select(1, 2, any(i == vec2<i32>(OUTSIDE))),
        (dj.y - dj.x) * select(1, 2, any(j == vec2<i32>(OUTSIDE))));
}

// A lane a column, a workgroup a brick column: dispatch (BRICKS^2, chunks).
@compute @workgroup_size(64)
fn smooth_columns_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let job = chunk_jobs[wg.y];
    let tile = tile_jobs[job.tile];
    let face = tile.face;
    let level = tile.level;
    let brick = vec2<u32>(wg.x % BRICKS, wg.x / BRICKS) * 8u;
    let x = brick.x + (li & 7u);
    let y = brick.y + (li >> 3u);
    let kept = max(x, y) <= 64u;
    let at = smooth_column(job.detail, min(x, 64u), min(y, 64u));
    var column = vec4<i32>(OUTSIDE, 0, 0, 0);
    if kept { column = tile_columns[tile_at(tile.slot, i32(x), i32(y))]; }
    // Air throughout, as `chunk_columns_main` finds it.
    if li == 0u {
        let computed = u32(atomicLoad(&tile_ranges[arrayLength(&tile_ranges) - 1u]));
        var high = atomicLoad(&tile_ranges[job.tile * RANGE_WORDS + 1u]);
        for (var q = 1u; q < 4u; q++) { high = max(high, atomicLoad(&tile_ranges[job.tile * RANGE_WORDS + q * 4u + 1u])); }
        w_air = u32(job.tile < computed && job.brush_count == 0u && job.baked == NONE && job.cz * 64 >= high);
    }
    let air = workgroupUniformLoad(&w_air) != 0u;
    if air || column.x == OUTSIDE {
        if kept {
            for (var w = 0u; w < SMOOTH_MATERIALS + 17u; w++) { cell_materials[at + w] = 0u; }
        }
        if air { return; }
    }
    let caves_here = volumes_caves() && i32(level) <= cave_deepest_level(true);
    let prim_count = cull_caves(tile.slot, vec2<i32>(brick), level, (4 * job.cz * 64) << level, li, caves_here);
    if li == 0u {
        atomicStore(&w_feature_bits[0], 0u);
        atomicStore(&w_feature_bits[1], 0u);
        atomicStore(&w_feature_parts, 0u);
    }
    workgroupBarrier();
    let i = tile.cx * 64 + i32(x);
    let j = tile.cy * 64 + i32(y);
    let k0 = job.cz * 64;
    var fc: FeatureColumn;
    if features[0] > 0u {
        fc = feature_column(tile, vec2<i32>(tile.cx, tile.cy) * 64 + vec2<i32>(brick), li, column.x != OUTSIDE, i, j, k0, column);
    }
    if column.x == OUTSIDE { return; }
    let height = column.x;
    let top = top_cells(height, level);
    let p = domain_point(face, i, j, level);
    let cell_mm = world.grid.y << level;
    let scale = smooth_height_scale(smooth_slope(tile.slot, i32(x), i32(y), height), cell_mm);
    // The ground, its cliffs' overhangs (`Planet::ground_distance`). Samples
    // it holds near its surface take the surface's material.
    var cliff = Cliff(0, 0, false, false, 0);
    if column.w > 0 && volumes_cliffs() && level < CLIFF_LEVELS {
        cliff = volume_cliff(p, material_slope(tile, i, j), level);
    }
    var skin = vec3<u32>(0u);
    for (var z = 0; z < 65; z++) {
        let k = k0 + z;
        var d = 0;
        if cliff.rise > 0 && k >= top - cliff.cells && k < top + cliff.cells {
            let over = volume_cliff_over(cliff, volume_point_half(p, sample_half(k, level)), height, k, level);
            d = smooth_signed(f32(over) * scale, over > 0, SMOOTH_FAR);
        } else {
            d = smooth_ground(height, k * cell_mm, scale);
        }
        p_distance[z] = d;
        p_material[z] = 0u;
        if d <= SMOOTH_SKIN { skin[z >> 5u] |= 1u << (u32(z) & 31u); }
    }
    // The caves over the column, within its volume's extent
    // (`Planet::column_distance`).
    let q = 2 * vec2<i32>(sample_half(i32(x), level), sample_half(i32(y), level));
    let origin = footprint_origin(tile);
    for (var c = 0u; c < prim_count && column.z > 0; c++) {
        let prim = cave_primitive_of(w_prims[c]);
        if !cave_covers(prim, q.x, q.y, level) { continue; }
        let range = cave_z_range(prim, level);
        let lo = max(max(div_floor(range.x, 4 << level), top - column.z) - k0, 0);
        let hi = min(min(div_floor(range.y, 4 << level) + 1, top + column.w) - k0, 65);
        for (var z = lo; z < hi; z++) {
            if p_distance[z] > -SMOOTH_FAR {
                p_distance[z] = smooth_carve(p_distance[z], volume_carve_depth(prim, q.x, q.y, origin, k0 + z, level, height));
            }
        }
    }
    // Features stand among the distances as blocks do.
    if (fc.solid.x | fc.solid.y | fc.air.x | fc.air.y | fc.over) != 0u {
        for (var z = 0u; z < 65u; z++) {
            var solid = fc.over >= 2u;
            var cleared = fc.over == 1u;
            var material = max(fc.over, 2u) - 2u;
            if z < 64u {
                solid = bit_at(fc.solid, z);
                cleared = bit_at(fc.air, z);
                material = feature_material(fc, z);
            }
            if solid || cleared {
                p_distance[z] = select(-SMOOTH_FAR, SMOOTH_FAR, solid);
                p_material[z] = select(0u, material, solid);
            }
        }
    }
    let ch = vec2<i32>(sample_half(i, level), sample_half(j, level));
    smooth_brushes(job, 0u, job.large, p, ch, level, k0);
    smooth_baked(job, wg.x, li);
    smooth_brushes(job, job.large, job.brush_count, p, ch, level, k0);
    // Each solid sample the surface may read takes its material.
    let surface_word = u32(column.y) & 0xffu;
    var slope = 0;
    var rules = 0u;
    var located = false;
    var solid = vec3<u32>(0u);
    var distances = array<u32, 17>();
    var materials = array<u32, 17>();
    for (var z = 0; z < 65; z++) {
        let d = p_distance[z];
        let w = u32(z) >> 2u;
        let shift = (u32(z) & 3u) * 8u;
        distances[w] |= smooth_code(clamp(d, -SMOOTH_FAR, SMOOTH_FAR)) << shift;
        if d <= 0 { continue; }
        solid[z >> 5u] |= 1u << (u32(z) & 31u);
        var own = p_material[z];
        let beside = p_distance[max(z - 1, 0)] <= 0 || p_distance[min(z + 1, 64)] <= 0;
        if own == 0u && (d < SMOOTH_FAR || beside) {
            let k = k0 + z;
            let near = ((skin[z >> 5u] >> (u32(z) & 31u)) & 1u) != 0u;
            if near && fc.far != 0u {
                own = fc.far;
            } else {
                if !located {
                    slope = column_slope(tile, x, y);
                    rules = ground_rules(surface_word, height, slope);
                    located = true;
                }
                let depth = select(max(top - 1 - k, 0) << level, 0, near);
                own = column_ground_material(rules, volume_point_half(p, sample_half(k, level)), surface_word, height, depth, slope, k << level) & M_ID;
            }
        }
        materials[w] |= own << shift;
    }
    for (var w = 0u; w < 3u; w++) { cell_materials[at + w] = solid[w]; }
    for (var w = 0u; w < 17u; w++) {
        cell_materials[at + SMOOTH_DISTANCES + w] = distances[w];
        cell_materials[at + SMOOTH_MATERIALS + w] = materials[w];
    }
}

// The solid bits of the 5x5 columns round a leaf column (`smooth_load`).
var<private> p_solid: array<vec3<u32>, 25>;

fn smooth_load(job: ChunkJob, lx: u32, ly: u32) {
    for (var c = 0u; c < 25u; c++) {
        let at = smooth_column(job.detail, lx * 4u + c % 5u, ly * 4u + c / 5u);
        p_solid[c] = vec3<u32>(cell_materials[at], cell_materials[at + 1u], cell_materials[at + 2u]);
    }
}

// Cell column (x, y) of the leaf column loaded: its cells with ground in
// them (`xy`) and those full of it (`zw`).
fn smooth_cells(x: u32, y: u32) -> vec4<u32> {
    let c = y * 5u + x;
    let a = p_solid[c];
    let b = p_solid[c + 1u];
    let d = p_solid[c + 5u];
    let e = p_solid[c + 6u];
    let any_of = a | b | d | e;
    let all_of = a & b & d & e;
    // Each cell's floor and ceiling samples.
    let any_up = vec2<u32>((any_of.x >> 1u) | (any_of.y << 31u), (any_of.y >> 1u) | (any_of.z << 31u));
    let all_up = vec2<u32>((all_of.x >> 1u) | (all_of.y << 31u), (all_of.y >> 1u) | (all_of.z << 31u));
    return vec4<u32>(any_of.xy | any_up, all_of.xy & all_up);
}

// A material of leaf (lx, ly, lz): its first sample's that has one.
fn smooth_leaf_material(job: ChunkJob, lx: u32, ly: u32, lz: u32) -> u32 {
    for (var c = 0u; c < 25u; c++) {
        let at = smooth_column(job.detail, lx * 4u + c % 5u, ly * 4u + c / 5u) + SMOOTH_MATERIALS + lz;
        let word = cell_materials[at];
        if word != 0u { return (word >> (firstTrailingBit(word) & 24u)) & 0x7fu; }
        let next = cell_materials[at + 1u] & 0x7fu;
        if next != 0u { return next; }
    }
    return 0u;
}

// Leaf (lx, ly, lz)'s samples written from word `to` of `detail_cells`. Its
// two materials are those most of its samples have.
fn smooth_leaf(job: ChunkJob, lx: u32, ly: u32, lz: u32, to_word: u32) {
    var distances: array<vec2<u32>, 25>;
    var materials: array<vec2<u32>, 25>;
    var kinds = vec4<u32>(0u);
    var counts = vec4<u32>(0u);
    for (var c = 0u; c < 25u; c++) {
        let at = smooth_column(job.detail, lx * 4u + c % 5u, ly * 4u + c / 5u) + lz;
        distances[c] = vec2<u32>(cell_materials[at + SMOOTH_DISTANCES], cell_materials[at + SMOOTH_DISTANCES + 1u]);
        let m = vec2<u32>(cell_materials[at + SMOOTH_MATERIALS], cell_materials[at + SMOOTH_MATERIALS + 1u] & 0xffu);
        materials[c] = m;
        for (var z = 0u; z < 5u; z++) {
            let own = (m[z >> 2u] >> ((z & 3u) * 8u)) & 0xffu;
            if own == 0u { continue; }
            for (var n = 0u; n < 4u; n++) {
                if kinds[n] == own || counts[n] == 0u {
                    kinds[n] = own;
                    counts[n] += 1u;
                    break;
                }
            }
        }
    }
    var first = 0u;
    for (var n = 1u; n < 4u; n++) { if counts[n] > counts[first] { first = n; } }
    let a = kinds[first];
    counts[first] = 0u;
    var second = 0u;
    for (var n = 1u; n < 4u; n++) { if counts[n] > counts[second] { second = n; } }
    let b = select(a, kinds[second], counts[second] > 0u);
    var words = array<u32, 32>();
    for (var n = 0u; n < 125u; n++) {
        let c = n % 25u;
        let z = n / 25u;
        let shift = (z & 3u) * 8u;
        let own = (materials[c][z >> 2u] >> shift) & 0xffu;
        let code = ((distances[c][z >> 2u] >> shift) & 0x7fu) | select(0u, 0x80u, own == b && a != b);
        words[n >> 2u] |= code << ((n & 3u) * 8u);
    }
    words[31] |= (a << 8u) | (b << 16u);
    for (var w = 0u; w < SMOOTH_LEAF_WORDS; w++) { detail_cells[to_word + w] = words[w]; }
}
