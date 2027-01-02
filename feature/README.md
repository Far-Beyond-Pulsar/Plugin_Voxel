# helio-pass-voxel-planet (and helio-voxel-world)

Destructible voxel worlds for Helio: Earth-sized cube-sphere planets, finite
planes and effectively infinite planes, built from exact voxels of 0.1 m to
1 m, editable everywhere and at any scale, and drawn from **chunk trees**:
64³-cell chunks generated on the GPU, streamed as a cut of an octree per
cube face that rays decide, and rasterized as boxes that rays enter only
inside one chunk ([`docs/chunk-octree.md`](docs/chunk-octree.md)).

This document maps the system for people who will work on it: what each part
does, which invariants hold it together, how to measure it and how to extend
it. The components, the editor's tools, scripting and saving are in
[`docs/voxel-system.md`](../docs/voxel-system.md).

## Contents

1. [Goals](#goals)
2. [Crate map](#crate-map)
3. [Data model](#data-model)
4. [Chunk octree](#chunk-octree)
5. [Invariants and decisions](#invariants-and-decisions)
6. [Host settings](#host-settings)
7. [Measuring](#measuring)
8. [Tests](#tests)
9. [Extending](#extending)
10. [Known limits and open work](#known-limits-and-open-work)
11. [Load-in, CPU queries and failures](#load-in-cpu-queries-and-failures)
12. [Texture feedback](#texture-feedback)

## Goals

- **No visible refinement.** Moving at any speed, from the ground to orbit,
  the player never sees detail arrive or levels switch: finer chunks fade in
  over coarser ones, and residency prefetches where the eye is going.
- **Dig anything, anywhere.** Brushes from one voxel to the whole planet,
  generated cave networks and cliff overhangs. An edit shows the next frame; a dug region
  renders and streams like untouched ground, however many edits made it.
- **One world, two consumers.** The CPU (collision, ray casts, edits,
  gameplay queries) and the GPU (generation, drawing) evaluate the same
  integer field and the same edits, to the bit.
- **Budget.** Terrain under 6 ms GPU at 1440p (TSR at 0.75) on an RTX 3060.

## Crate map

The world (grid, terrain, edits, queries: no GPU) is `helio-voxel-world`; this
crate draws it and re-exports its modules, so a host names one crate.

| Path | Role |
|---|---|
| `../world/src/grid.rs` | The canonical grid: equal-angle cube sphere (or plane), cells, levels, faces, exact cell walking maths. |
| `../world/src/noise.rs`, `../world/shaders/noise.wgsl`, `shaders/wide64.wgsl` | Bit-exact integer noise (Q16 and fine Q24), with hardware 64-bit products where the device has them. The only noise terrain may use. |
| `../world/src/terrain.rs` | Pluggable generators: `TerrainGenerator` -> `TerrainField` (CPU) + `TerrainProgram` (WGSL), and the program contract (module docs). Registry, material ids, `check_field`. |
| `../world/src/layers.rs` | The built-in generator `helio.terrain`: ordered layer stacks (`TerrainLayers`), presets (`TerrainLayers::PRESETS`: Earth, moon, desert, volcanic, ice, red desert, islands, flat), validation and compilation. |
| `../world/src/landform.rs`, `../world/shaders/landform.wgsl`, `../world/src/ridge_envelope.rs` | The stack interpreter (CPU and WGSL): the two-rate column ([`helio-voxel-world/docs/two-rate-field.md`](../world/docs/two-rate-field.md)), octaves, layer composition, craters, erosion and material styles; coarse levels' ridge means. |
| `../world/src/planet_maps.rs`, `../world/shaders/planet_maps.wgsl` | Planet maps ([`helio-voxel-world/docs/planet-maps.md`](../world/docs/planet-maps.md)): climate and worn ground baked once per world; climate lookups (CPU and WGSL). |
| `../world/src/relief.rs`, `../world/shaders/relief.wgsl` | Relief ([`helio-voxel-world/docs/relief.md`](../world/docs/relief.md)): the ground as rivers wear it, tile by tile down to fifty metres; its lookups (CPU and WGSL). |
| `../world/src/volumes.rs`, `../world/shaders/volumes.wgsl` | The volume layer ([`helio-voxel-world/docs/volumes.md`](../world/docs/volumes.md)): cave networks placed per region (chambers, tunnels, links, entrances) and cliff shapes (ledges, undercuts), CPU and WGSL. |
| `../world/shaders/world.wgsl` | Grid mapping, layer quantization and material ids shared by generation and terrain programs. |
| `../world/src/features.rs` | Features: procedural content (trees, rocks, buildings) from the recipe's `FeatureSet`, generated like the terrain wherever a cell is asked for, on CPU and GPU bit for bit ([`helio-voxel-world/docs/features.md`](../world/docs/features.md)). |
| `../world/src/stamp.rs` | Stamps: small voxel models of material cells around an anchor, placed by features or as edits (`Stamp::brushes`). |
| `../world/src/edits.rs` | Brushes (sphere/cube, remove/add/paint), per-face integer resolution (`FaceBrush`), the ordered `EditLog` and its spatial index. |
| `../world/src/edit_store.rs` | Baked edits: what sealed brushes did to each cell, in sparse 8³ bricks with majority-built coarser levels. How a brick is kept in few bytes: `edit_store/packed.rs`, and `edit_store/planes.rs` where every sample has a depth of its own. |
| `../world/src/planet.rs` | `PlanetRecipe` + `Planet`: canonical queries (`kind`, `material`, `solid`), exact ray casts, `surface_point`, `smooth_normal`, `ground_height`; `Edits` (large, baked and recent brushes, sealing, undo). |
| `../world/src/fingerprint.rs` | Fingerprints of a recipe and of a grid. A world is saved as its edits: the ordered journal (`helio_voxel_data::VoxelEditJournal`), in a file beside the level that saves only add to (`helio_voxel_data::edit_file`); `Planet::apply_all` bakes a loaded list in one go, but for its latest edits, which still undo, or refuses it whole. |
| `src/chunks/mod.rs` | `ChunkWorld`: chunk generation jobs, GPU storage (slots, leaf pages, detail pages, the footprint pool), edit sync, the draw (seed raster, trace, sky occlusion, gbuffer publish), picks, timings. |
| `src/chunks/classify.rs` | Nodes and footprints; what a node holds (Mixed, Empty, Solid) from its footprint's ranges and the edits over it. |
| `src/chunks/residency.rs` | The planner (on a worker thread): which nodes are drawn, generated next and released for a moving eye: one error rule, one budget. |
| `src/chunks/cut.rs` | The drawn cut's nodes, linked: each with its parent and children at hand. |
| `src/chunks/drawn.rs` | The drawn cut: drawn nodes, their ancestors' content boxes and level fades, uploaded as the changes of each frame. |
| `src/chunks/pass.rs` | `ChunkPass`, the render-graph pass hosts add: reads a `PlanetFrame`, writes Helio's gbuffer; `VoxelCapturePass` (secondary views); `VoxelFeedbackPass` (the terrain's texture demand, [Texture feedback](#texture-feedback)). |
| `src/chunks/mod.rs`, `draw_sun_occlusion` | The terrain fills the sun's occlusion pages: the lights' page manager (`helio_light_api::SunPageManager`, taken from the graph's `SunPagesSlot`) owns them and says which to trace, this traces them. |
| `src/chunks/rays.rs` | The terrain as a tracer of Helio's ray streams (`helio_frame_api::rays::stream`): the cut each draw leaves for them, the passes a consumer's node gets, their kernels ([Ray streams](docs/chunk-octree.md#ray-streams)). |
| `src/chunks/scene.rs`, `shaders/scene_materials.wgsl` | Voxel materials drawn with the host's scene materials (Helio material rows and textures for each material's top, side and bottom faces), on devices with texture binding arrays. The same file notes which mip of each of those textures the terrain on screen reads (`voxel_scene_demand`, run by `scene_demand` in `chunk_draw.wgsl`, [Texture feedback](#texture-feedback)). |
| `src/engine.rs` | What hosts share with the pass (`PlanetFrame`, picks, appearance) and the terrain half of the shaders (`terrain_source`), checked by `verify_field`. |
| `src/region_makers.rs` | The threads that make a program's regions off the frame, one set for all worlds: ground waits for its regions, so they never wait behind other work of the process. Half as many as hardware threads: a flight keeps them busy, and the frame needs its own. |
| `shaders/chunk_generate.wgsl` | Footprint columns (two-rate nodes, material slopes, cave primitives, volume extents, feature placements), chunk columns (field, cliff shapes and caves, features, edits, materials), 64-tree build, eviction. |
| `shaders/chunk_draw.wgsl` | The cut walk, chunk tracing, fades, shading normals, sky visibility and its denoiser, appearance, gbuffer publish, and ray streams' traces and surfaces. |
| `shaders/chunk_table.wgsl` | Scatters a frame's chunk-table changes. |
| `tests/chunks.rs` | GPU correctness against the CPU planet (see [Tests](#tests)). |
| `tests/wide_products.rs`, `../world/benches/bake_cost.rs` | Hardware and limb wide products agree; what baking a brush costs as the history grows (a report). |
| `../examples/voxel_flight/` | The flight harness: held views, flights, digs, picks, captures. |

## Data model

### Grid

A planet is a cube sphere with an **equal-angle** mapping: on each of the six
faces, cell boundaries are planes through the planet centre at equal angle
steps, and radial layers are concentric spheres. Every cell is therefore
aligned with gravity: flat ground is flat everywhere, and a straight ray
crosses each boundary family in closed form (planes: a linear equation in the
face's angle frame; spheres: a stable quadratic).

- **Cells** are addressed `(face, i, j, k)`: `i, j` horizontal indices on the
  face, `k` the radial layer (height above the datum in layers; negative below
  it). Layer thickness equals the voxel size, quantized to whole millimetres.
- **Voxel size** is authored per world (0.1 m to 1 m). The *shape* of the
  terrain does not depend on it: generators sample a fixed **reference
  lattice** of 0.1 m (`REFERENCE_VOXEL`), and a world of 0.3 m voxels samples
  that lattice at its own cell centres.
- **Levels**: level `L` cells are `2^L` base cells wide and tall. A
  **footprint** is 64x64 columns of one level; a **node** (a chunk) is 64³
  cells of one level, a footprint's layer `cz`. A node's eight children are
  the nodes of the next finer level inside it.
- **Planes** use the +Y face basis with axis-aligned cells and horizontal
  layers; an infinite plane is 2^27 reference cells (~13 400 km) across.

### Terrain field

A generator is a pure function of a column: `height(column)` in integer
millimetres, an 8-bit surface word, and
`ground_material(p, surface, top_height, depth, slope, layer)`. It exists
twice, in Rust (`TerrainField`) and WGSL (`TerrainProgram`), and the two must
return equal integers for every input. That is the contract that lets the CPU
ray cast what the GPU draws. A column is two-rate: its largest octaves are
evaluated at nodes every 16 columns of its level and blended exactly
([`helio-voxel-world/docs/two-rate-field.md`](../world/docs/two-rate-field.md)).

- All arithmetic is wrapping integer maths on the shared noise library.
  `noise_fine` / `mul_fine` (Q24, exact wide products) exist because Q16 noise at
  continent wavelengths is constant over metres and steps by one unit; scaled
  by kilometres of relief that became long straight terraces.
- The noise domain is a sphere at the planet's radius (planes: the
  horizontal position), in 1.25 cm units: domain distance is physical
  distance, the field is smooth across cube edges, and tangent directions
  (slopes, gullies) are defined everywhere. Integer `sphere_point`
  straightens the equal-angle cube coordinates with a tan polynomial and
  normalizes them (Q30 Newton reciprocal square root, exact 64-bit
  products).
- 32x32 -> 64-bit products (`mul_wide`, `mul_shr`) are 16-bit limb
  sequences in noise.wgsl between `// wide:begin` and `// wide:end`; on
  devices with `SHADER_INT64` that region is replaced by wide64.wgsl's
  native `u64` products, with the same bits (`tests/wide_products.rs`).
- The built-in generator runs an ordered layer stack (`layers.rs`): Warp, Continents,
  Mountains, Hills, Roughness, Erosion, Craters, Basins, Plateau, Cliffs,
  Rivers, Dunes ([`dunes.md`](../world/docs/dunes.md)), each with a mask (everywhere, land, above deep sea), plus its
  volumes (cave networks, cliff shapes: `volumes.rs`), a climate and a
  material style (Earthlike, Lunar, Layered, Rules). Rivers and the climate
  read the world's planet maps, baked once from its seed and layers
  ([`helio-voxel-world/docs/planet-maps.md`](../world/docs/planet-maps.md)). The stack is data,
  compiled to one octave table sorted coarse to fine; one interpreter runs
  it on CPU and GPU, so changing layers never recompiles shaders. Bounds
  (`bound_margins`, `height_range`) derive from the layers, so any stack
  keeps `check_field`.
- Craters: one candidate per cell of a 3D lattice per size, seamless across
  cube edges; parabolic bowl, smooth-min rim, ejecta to twice the radius.
- Erosion octaves lay stripes across the downhill direction of the coarser
  terrain (analytic gradients through the domain warp); their gradient
  steers the finer octaves, so gullies branch.
- Detail finer than a level's footprint is omitted at that level: coarse
  levels are band-limited samples of the same field. Their display height
  keeps the conditional mean of the first Mountains layer's unresolved
  ridges (`ridge_envelope.rs`), so distant ranges keep their mass; level 0
  and canonical queries are unchanged.
- Heights are relative to the datum (the planet radius or the plane's y = 0)
  and may be negative. Nothing may clamp heights to the datum.

### Edits

A `Brush` (centre in planet metres, radius, sphere or cube, remove / add /
paint, material) is resolved per cube face into integer half-cell coordinates
(`FaceBrush`), so CPU and GPU apply the same integer containment test. Later
brushes override earlier ones; at level `L` a brush smaller than half a level
cell is omitted.

A planet's `Edits` hold every brush in three layers, applied in order:
**large** brushes (too big to bake, kept analytic), the **baked** store
(`EditStore`: each cell's whole history collapsed into one `CellEdit`, in
8³ bricks per column, coarser levels by majority) and the **recent** brushes
(analytic, undoable one by one). Recent brushes are sealed into the store in
batches; memory follows what the edits left, not how many there were, and the
latest 2,048 sealed brushes stay undoable, whatever batches they came in. A
history hash identifies every state, so a
`ChunkWorld` syncs by difference: changed brushes regenerate the nodes they
touch first (coarsest, then drawn ones nearest first, within the frame's
budget: a small dig shows the frame it is made, a blast's far and hidden
nodes follow over the next frames), changed baked columns regenerate as
budget allows, and an unrelated history rebuilds the world. Edited chunks
the plan evicts are generated again when they are wanted.

The `EditLog` keeps an adaptive octree per face whose leaves list, in order,
only the brushes that can still change a cell inside them: CPU queries (ray
casts, `surface_point`) cost what is exposed at a point, however long the
history. The render thread finds the brushes over a footprint through a
`BrushIndex` (a loose grid per face).

Near the eye (levels 0 and 1) every cell draws its own canonical material,
natural or set by edits: leaves whose two materials (surface and
subsurface) would draw a cell wrong get per-voxel detail pages, from a pool
that doubles when three quarters full. Coarser
leaves draw their two materials. See
[Materials](docs/chunk-octree.md#materials).

### Features

A recipe's `FeatureSet` (stamps and the spawns that place them) is part of
the world's definition: placements are a function of the seed and the
terrain, evaluated wherever a cell is asked for, at any level, on CPU and
GPU bit for bit. Near levels draw the stamps, far levels a spawn's canopy.
Edits apply over them. See [`helio-voxel-world/docs/features.md`](../world/docs/features.md).

### Planet

`Planet` = recipe + field + edits. It answers the canonical questions:
`kind(cell)`, `material(cell)`, `solid(cell)`, exact `raycast` (a cell walk
clipped to the world shell or plane), `surface_point(p, clearance)`,
`smooth_normal(p)` (the ground's normal at a point, edits included: a smooth
world's as it is shaded, a block world's of the surface its blocks
approximate),
`eye_clearance(eye)` (`../world/src/eye.rs`: conservative distance to any
possible solid cell, used for near planes; with `Made::Now` it reads only ground
that is made, and never holds a frame up) and `ground_height(eye)` (height above the ground below,
edits and features included, used for camera speed). Gameplay, physics and
the editor use these; they never touch the GPU.

## Chunk octree

[`docs/chunk-octree.md`](docs/chunk-octree.md) has the design. In short, a
frame of `ChunkPass`:

1. **Residency** (`ChunkWorld::update`). The planner thread visits the
   octree from the roots (every coarsest node from the planet's centre to
   its highest ground and edits). Each node is Mixed (generated into a
   chunk), Empty or Solid (drawn without data), from its footprint's
   measured ranges and the edits over it. A footprint is refined while
   its cells would project larger than `lod_pixels` from the eye (or from
   where it will be in `prefetch_seconds`), by the 3D distance to its
   Mixed layers, which switch levels together; a level coarser out of
   view; and coarser everywhere alike when the memory is short. The render thread generates the
   wanted nodes within a GPU budget (`generate_ms`, against the measured
   cost of a footprint's columns and of a chunk), a footprint's nodes
   together: footprint columns (field height, surface word, volume
   extent, feature placements; kept in a pool across frames), then each
   chunk's columns as 64-bit masks (cliff shapes, caves, features, large
   brushes, baked cells, recent brushes, materials), then the chunk's
   64-tree into leaf pages. Results come back a frame later: empty chunks
   are freed, measured footprints reclassify their nodes. Chunks out of
   the cut for 300 frames are released, sooner when memory is short.
2. **The drawn cut** (`drawn.rs`). The chunk table holds every drawn node
   and every ancestor of one, with its kind and the box its content may
   occupy (an ancestor's: the union of its children's); Empty nodes have
   no entry. It is sized at once for `TABLE_SLOTS_START` chunks (32 MB),
   as growing it in flight costs a long frame. Switches between levels fade over `FADE_SECONDS` (0.25 s) with a
   per-pixel dither. Only a frame's changes are uploaded.
3. **Draw** (`ChunkWorld::draw`). Chunk boxes are rasterized (seed); each
   pixel's ray enters only the boxes it hits and walks the cut (`walk()`):
   inside a chunk the 64-tree, between chunks the drawn node over each
   point (`place_at`): a chunk, rock, or air grown to the largest empty
   slab of its ancestors' boxes; across faces the neighbour's frame.
4. **Light.** The terrain shades no direct light: the frame's direct pass
   does, and the terrain answers its occlusion rays (6), the sun's from its
   occlusion pages. What the draw adds is each hit's shading normal and its
   near sky occlusion: four short rays per 4x4 block, denoised along the
   hits' motion, cast only where the frame's indirect diffuse does not
   resolve occlusion at the pixel.
5. **Publish.** Material colour (patches, pigment, edge darkening), corner
   AO and the shading normal go to Helio's gbuffer; Helio's deferred
   lighting, atmosphere and TSR do the rest.
6. **Ray streams.** Any consumer's rays (Helio's ray streams) walk the cut
   the last draw left from wherever they start, in every volume: nearest
   hits and their surfaces, or occlusion
   ([Ray streams](docs/chunk-octree.md#ray-streams)). Their cost is rays x
   drawn volumes (a dispatch a volume, a ray that misses one paying its
   ceiling-ball test), so scenes of hundreds of volumes need a bounds
   structure over the volumes.

## Invariants and decisions

- **CPU/GPU bit identity.** Terrain programs, noise, the volume layer and
  edit containment are integer and mirrored; `engine::verify_field` and
  `tests/chunks.rs` enforce it. Never introduce floats into a field.
- **One grid, measured from the eye.** The host's world origin is the eye;
  the CPU gives its cell on each cube face from f64, and rays meet the
  grid's own sides (planes through the centre, spheres about it) from there
  at every level. Chunks sharing a side compute one number for it: no
  facets, cracks or patches, from a cave to orbit, at any planet size.
- **Every coarsest node is a root.** Residency does not depend on where
  the eye started. A sphere's nodes below the eye's horizon over its
  lowest ground are drawn as they are (from orbit the whole visible disc
  is drawn; a plane stops at `max_distance`).
- **Footprints switch, nodes are drawn.** A footprint refines by the
  nearest of its Mixed layers, so a cliff, a cave or a dug shaft refines
  where the eye is, and all its layers with it. Edits classify nodes: a
  brush's surface makes the nodes it crosses Mixed, and nodes wholly
  inside it Empty or Solid.
- **Brushes are exact.** A ball's crossing of a column is solved in f32
  with a bound on its error; cells within that bound of either end are
  tested with exact 64-bit squares (`FaceBrush::contains`).
- **Settled means settled for this eye.** A plan counts only for the eye
  and view it was made for, so hosts that render until settled keep
  rendering after the camera moves; and only with nothing left to
  generate and the detail scale at rest.
- **A frame costs what changed.** Plans are diffs from the worker; the
  chunk table is patched on the GPU; edits regenerate the nodes they touch.
- **Volumes are placed, not thresholded** ([`helio-voxel-world/docs/volumes.md`](../world/docs/volumes.md)).
  Caves are networks per region of the face (a hub, chambers, tunnels to
  the neighbouring hubs, an entrance) carved as capsules with flat floors
  and rough walls, at depths under the ground's reference level, closing
  under a rock cover except along entrances. Cliff shapes displace steep
  ground along its normal (strata ledges, undercuts, bulges), so ledges stay
  attached to the cliff behind them.
- **Brushes.** Cubes are tested in each face's half-cell index space (a
  one-block cube is exactly one cell); spheres are balls in the seamless
  volume space (`Grid::volume_point`), round at any size and depth, the
  planet's centre included. Both use exact 64-bit squares.

## Host settings

[`settings::VOXELS`](src/settings.rs) describes every value a host can change
(a Pulsar project's **Voxels** page); `VoxelSettings::from_settings` reads
them. A change rebuilds the render graph. The voxel world carries over, unless
a memory limit changed.

| Page | Read into | Takes effect |
|---|---|---|
| Detail, Motion, Generation | `chunks::ResidencyConfig` | the next plan |
| Memory | `chunks::Capacity` | a new world: its volumes are added again from the published frame, so edits are kept; chunks regenerate |
| Lighting | `chunks::LightingConfig` (sky rays, their reach and history, the sun's turn that retraces its pages), given to `chunk_draw.wgsl` as `DrawParams::lighting` | the next frame |

The defaults are each type's `Default`. Two tests keep the description honest:
the defaults resolve to those values, and changing any one setting changes
what the host builds.

## Measuring

Everything is measured in Helio's graph or on `ChunkWorld` directly with
the voxel examples' `voxel_flight` (its module docs list every
variable):

```
cargo run -p helio-voxel-examples --release --bin voxel_flight -- OUT [W H [native|quality]]
```

| Variable | Effect |
|---|---|
| `HELIO_VOXEL_FLIGHT_HOLD=<view>` | Settles `ground`, `mountain_slope`, `tunnel`, `face_edge`, `cave` or `eye` (`HELIO_VOXEL_FLIGHT_EYE=x,y,z,fx,fy,fz`) and holds it: `CHUNKHOLD` prints the primary, seed and shadow GPU times. |
| `HELIO_VOXEL_CHUNKS_ENGINE=1` | The held view drawn by the renderer's `ChunkPass` (`CHUNKENGINE`), as a host draws it; saves `chunks_<view>.png`. |
| `HELIO_VOXEL_CHUNKS_DIG=<n>` | Digs `n` balls across the held view and undoes them: generation per edit, when it shows, and whether the undone frame matches. |
| `HELIO_VOXEL_CHUNKS_BLAST=<r>` (with `_DIG`) | One ball `r` m across, half sunk beyond the view centre, then undone: frames to settle, chunks, the worst frame's GPU and CPU, against the CPU raycast. |
| `HELIO_VOXEL_CHUNKS_FLY=descent\|cruise` | Streams from 400 km down to 2 m, or at 300 m/s 40 m over the ground: detail lag (`coarse`), primary and CPU update times. |
| `HELIO_VOXEL_CHUNKS_PROBE=x,y;...`, `HELIO_VOXEL_PICKS=x,y;...` | Pixels' drawn hits (or picks) against CPU ray casts. |
| `HELIO_VOXEL_CHUNKS_COUNT=1` (with `HELIO_VOXEL_CHUNKS_HEAT=1`, `HELIO_VOXEL_CHUNKS_PNG=<path>`) | A counting build: steps, boxes and hits per pixel (`CHUNKCOUNT`); with `HEAT` the colour target shows each pixel's primary steps (red to 64, yellow to 128, white to 192). |
| `HELIO_VOXEL_FLIGHT_STRESS=cruise\|descent\|glide\|...` | Real-time flights through the renderer; after the flight each sample is settled and compared: `CHUNKGATE` is the share of 8x8 blocks the flown frame differs in from the settled one past two settled captures' noise (the refinement gate; `HELIO_VOXEL_FLIGHT_GATE=<mode>:<n>` reruns it over saved captures). |
| `HELIO_VOXEL_CHUNKS_BUDGET`, `HELIO_VOXEL_CHUNKS_GENERATE_MS`, `HELIO_VOXEL_LOD_PIXELS` | Footprints a frame, GPU generation a frame, pixels a cell of the cut may cover. |

Measuring pitfalls: the GPU's clock drops whenever it idles (synchronous
readbacks, frames waited for one by one), so compare interleaved A/B runs and
their minima, not runs minutes apart; other desktop applications share the
GPU.

## Tests

`cargo test --release -p helio-pass-voxel-planet -- --test-threads=1` (CPU
unit tests and `tests/`: `chunks.rs`, `wide_products.rs`, and
`voxel_pass_graph.rs`, the pass inside the deferred graph).

- Field: the `.._bit_identical_to_cpu` tests (every generator and
  shape), the field's own unit tests (no steps between columns, bounds,
  the volume layer's connectivity, cover, floors, LOD and cliff attachment).
- Drawn hits near the eye match CPU ray casts: ground, across a face edge,
  cave networks (shallow and 600 m deep), lunar lava tubes, cliff shapes, planes.
- Edits: brushes, flat-topped boxes, a 600 m shaft at its bottom and half
  way up, a 3 km crater's floor, 18 000 block edits, and sealed edits with
  undo under a running world.
- Underground: a hall dug 300 m under the ground and a world's hollowed
  core, seen from inside, with no chunks in the rock over them.
- Materials: edited cells, dug walls and uniform leaves draw
  `Planet::material`; edited chunks come back the same after
  eviction, and a loaded level is the world it was saved as.
- Features render exactly and draw their stamps' materials; coarse
  feature cells are solid on the CPU.
- Terrain shadows fall on meshes in front of it.
- Coverage from orbit; picks report the drawn hit.
- Ray streams (`terrain_traces_stream_rays`, `terrain_traces_occlusion_streams`,
  `a_plane_traces_stream_rays`, volumes' `stream_rays_cross_every_volume`):
  rays from GI's probes, from surfaces, from hundreds of metres off and
  from 25 km over an Earth against CPU casts (distance, inside, face,
  material, emission, transmission), lengths, rows kept and replaced, rows
  past the count; occlusion toward the sun and nearby points;
  `stream_rays_cost` (ignored) times them on a frame of GI's rays.
- GI over the terrain (`voxel_pass_graph`): GI's probes traced by the
  terrain's tracer in the deferred graph take the sunlit ground's light
  and rock holds none (`gi_probes_over_voxel_terrain_take_its_light`); a
  local light's shadow rays see the terrain
  (`a_terrain_wall_shadows_a_local_light_from_the_probes`); with a mesh on
  the terrain, the nearer of the two answers and each shadows the other's
  hits (`a_mesh_slab_on_terrain_shades_the_probes_under_it`).
- Residency: the planner (a cut once over every point, bands switching
  as one, nodes refined by their own distance, parents drawn until every
  Mixed child exists, eviction by pressure and release by age, rays
  deciding detail, prefetch), the drawn set (fades, the search a ray
  makes, content boxes); both shaders validate (naga).
- Texture feedback: `tests/scene_demand.rs` (naga: only the `scene_demand` entry reaches the demand buffer, which is group 3 binding 1; the flat form has none) and `scene_demand_notes_the_terrain_textures_at_the_level_the_nearest_pixel_reads_them` (`tests/chunks.rs`, GPU on a device with texture binding arrays: the level a 1024-texel slot is noted at equals the one the hits give, an unused slot stays unseen).
- Graph: the pass builds, settles from any first eye, holds still views
  settled, drops its world with the source and resizes; appearance edits
  show in one frame; the atmosphere follows the eye and sun.

## Extending

**A terrain generator.** Implement `TerrainGenerator` (id, version, info with
an optional settings-component name) returning a `TerrainField` and its
`TerrainProgram`: WGSL plus the bytes of its `TerrainConstants` uniform. The
full contract is in `terrain.rs`'s module docs. The program defines:

- `TerrainConstants` and `ground_material(p, surface, top_height, depth,
  slope, layer) -> u32`.
- The two-rate column ([`helio-voxel-world/docs/two-rate-field.md`](../world/docs/two-rate-field.md)):
  `TERRAIN_NODE_WORDS` (words a node carries, at least 1),
  `terrain_has_nodes(level)`, `terrain_node(p, level)` (evaluate the node
  at domain point `p`), `terrain_node_word(slot)` (a word of the node just
  evaluated) and `terrain_column_nodes(p, level, display) -> vec2<i32>`
  (the column's height and surface word, reading the bilinear blend of its
  four nodes' words through the engine's `generation_node_word(slot)`).
  A program without large octaves says `terrain_has_nodes` false.
  `TerrainField::height` must blend the same way (it takes a `Column`).
- The surface word (the column's `.y`, 8 bits, 0 without) is what
  materials need besides height (the erosion term, fresh ejecta); it is
  stored with each column cell, so shading never runs the generator per
  pixel.

Caves and cliff shapes are the engine's volume layer over any field: a
generator supplies its settings (`TerrainField::volumes`, a compiled
`volumes::VolumeLayer`) and may gate cave networks by its own inputs
(`TerrainField::cave_gate`, `terrain_cave_gate(surface, height)` in WGSL).
Use only the integer noise library. Register it
with `terrain::register`; bump its version when a released generator changes
its output (saved edits record it). Add a test calling
`engine::verify_field` for every shape and `terrain::check_field`.

**Materials.** Drawing knows a material only through its
`MaterialAppearance` (128 per world): colour and roughness, optional
world-space patch colours, a lip material, flecks and the host a speck
blends into. No material id is special to the renderer. A stack picks
materials by style, or by up to 16 ordered `MaterialRule`s (height, slope,
depth, moisture, erosion, noise patches, strata, specks), so a game's biomes
change without recompiling shaders.

**Smooth ground.** A world is made of blocks or has a smooth surface
(`PlanetRecipe::surface`, the voxel component's **Surface**): its samples keep
their distances to the ground, and rays meet the surface between them. See
[docs/smooth.md](docs/smooth.md).

**Appearance.** `ChunkPass::set_appearance` updates the material table and
detail weights without regenerating terrain. RGB is sRGB; roughness is
linear. When it returns `true`, reset temporal history to show the change
in an idle viewport.

**A brush shape.** Extend `BrushShape`, its per-face resolution (culling
extent, height bounds) and `FaceBrush::contains` in `edits.rs`,
`EditView::surface_bands` in `chunks/classify.rs`, and `brush_cells` and
`brush_holds` in `chunk_generate.wgsl`.

**Features.** Add stamps and spawns to the recipe's `FeatureSet`; no code
changes. See [`helio-voxel-world/docs/features.md`](../world/docs/features.md).

## Known limits and open work

- Generation's cost is mostly the terrain program per column, once per
  footprint while it stays in the footprint pool.

## Load-in, CPU queries and failures

Measured 2026-11-25 on the development machine (32 threads, Vulkan), release
builds. The measurements are tests, so they can be taken again:
`--ignored --nocapture` with `load_in_from_a_new_world` (`tests/chunks.rs`,
GPU) and `query_costs_on_earth`, `bricks_sampled_side_by_side`,
`a_focus_loads` (`../world/tests/query_cost.rs`, CPU).

### From a new world to its first chunk

A world costs nothing on the frame until its pipelines exist, and what keeps
it from its first chunk is their compile: with the backend's shader cache
cold, Earth's 17 generation kernels took 23.9 s one after another
(`feature_block_candidates_main` 12.4 s, `tile_caves_main` 3.6 s,
`tile_columns_main` 2.6 s, `chunk_columns_main` 2.2 s) and its draw bundle
19 to 22 s, each bundle on one thread; warm, 0.1 to 0.2 s. Generation itself
is not the wait: from the first chunk to the settled 1280x720 ground view
(28 000 to 30 000 chunks) is 1.7 to 2.6 s within the 3 ms a frame budget,
nearest first.

A bundle's pipelines now compile side by side (`chunks/kernels.rs`: on the
thread pool, a quarter of its threads at most, inside the bundle's own
compile job), so a bundle takes about its longest kernel, not their sum:

| World (cold shader cache) | Pipelines ready, before | After |
|---|---|---|
| Infinite plane, 0.25 m voxels, Earth layers and features | 15.4 s, 16.1 s | 7.4 s, 7.6 s, 8.6 s, 10.3 s |
| Earth (sphere) | 23.3 s, 23.9 s, 29.1 s | not taken cold (the cache was warm by then); no less than its longest kernel, 12.4 s |

Warm, Earth's first chunk came at 190 ms before and 116 to 122 ms after;
frames kept their pace while pipelines compiled (the longest 12 to 25 ms).
What is left is known and not this crate's alone:

- The longest kernel bounds a cold start (12.4 s on Earth).
- In the editor every compile bundle is a long task, so the voxel bundles
  share the task queue's long workers with every other feature's (a quarter
  of the cores, 2 to 8: `default_worker_counts` in `editor_task_queue`; two
  on every machine when the times below were taken).

### In the editor (measured 2026-11-25)

**The newest numbers**, taken after the table below: the voxel node calls
`ChunkPass::precompile` while the graph builds (`helio_core::BuildHints` gives
it the published frame), so the draw, generation and ray bundles compile in the
build's first half second beside the graph's own pipelines, not when the first
frame finds the volume; a rebuild's pass inherits the running world and starts
nothing. Direct3D 12, the Earth project: first chunk 21.4 and 22.4 s before,
10.8 to 11.5 s after; settled 23.4 and 24.9 s, then 13.3 to 13.5 s. What bounds
it now is the generation bundle's longest kernel
(`feature_block_candidates_main`, 6 s of DXC by itself; `tile_caves_main` 4.3,
`tile_columns_main` 3.8, `tile_slope_heights_main` 3.2).

**Measure it again** without a profiler: run the editor with
`PULSAR_VOXEL_STATS=1` and read `engine.log` for the `Compile voxel ...` tasks
(queued, started, finished), `VOXEL_WORLD`, the first `VOXEL_STATS` line with
`drawn_chunks` and the first with `settled=true`, and the `Slow UI work` tasks
for UI-thread holds. The pipelines alone: `benches/scene_pipelines.rs`.

The round before, which made a bundle's pipelines compile side by side:

The editor itself, release, with the voxel plugin as its own library, opening
a project whose level is an Earth-sized voxel planet (the task queue's own
log lines and `PULSAR_VOXEL_STATS`; seconds from "Opening project"; two runs
each, interleaved, the plugin's library at `90f4944` and at this change):

| | Before | After |
|---|---|---|
| The CPU world built (planet maps cached after the first run: 1.96 s, then 0.08 s) | 3.5 s | 3.5 s |
| The volume reaches the voxel pass (the renderer is up) | 15.8 s, 16.5 s | 15.5 s, 15.9 s |
| Draw pipelines built in | 15.2 s, 15.2 s | 2.7 s, 2.8 s |
| Generation pipelines waited for a worker, then built in | 12.3 s + 17.7 s, 12.4 s + 17.7 s | 2.9 s + 5.9 s, 3.0 s + 5.7 s |
| First chunk drawn | 46.2 s, 46.8 s | 24.6 s, 25.1 s |
| View settled (14 400 chunks drawn) | 48.2 s, 48.8 s | 26.6 s, 27.1 s |
| Longest UI-thread hold while loading | 203 ms, 221 ms | 221 ms, 241 ms |

The UI holds are the editor's own, 2.5 s after the project opens ("effects
(observers, subscriptions, notifications)"), before any voxel work; no hold
of 50 ms or more was logged while the terrain compiled or streamed in, before
or after. The voxel plugin publishes nothing to the UI per chunk or per
frame: the scene changes once when a terrain gets its runtime and once per
edit's block events.

What the remaining 25 s are, in order: 15.5 s until the renderer exists and
takes the volume (not voxel work); then the draw bundle (2.8 s) and the
generation bundle (5.7 s) one after the other on one long-task worker, as the
other is held for 12.5 s by "Rebuild render pipeline
plugins/Default Pipelines/default/Deferred.rendergraph"; then 2 s of
generation. Both have changed since: the task queue has more long workers, and
the bundles start while the graph builds (the newest numbers above).

The 3.1 s and 0.75 s main-thread stalls seen in earlier recordings were
inside `ui_core::app::nav_sidebar::NavSidebar`'s render while "Helio: rebuild
graph" ran for 12.3 s on the Helio Runtimes thread, in the same interval:
the sidebar waits on the renderer there, not on voxels (the voxel passes
build no pipeline with the graph). That graph rebuild now runs as the
long task above.

The packaged game was not measured: the one at hand has no voxel terrain in
its level, and packaging another needs the editor's Build & Run driven
through its MCP server, whose endpoint file a second editor would have taken
from the session using it.

### World queries on the CPU

Earth with its features, 0.1 m voxels (`Matter::All` counts features):

| Query | Before | After |
|---|---|---|
| A player capsule's 684 cells | 5.5 to 5.6 ms | 0.19 to 0.25 ms |
| One cell | 7.3 to 8.6 us | 0.3 to 0.4 us |
| A 16^3 brick with features | 2.1 to 2.6 ms | 0.55 to 0.68 ms |
| A 32^3 brick with features | 9.6 to 10.0 ms | 2.0 to 2.3 ms |
| A 30 m ray, down and forward | 0.22 to 0.25 ms | 7 to 9 us |
| A 100 m level ray through a forest | 20.0 to 20.5 ms | 9.6 to 10.0 ms |
| `ground_height_of` (at 3 km) | 0.46 to 0.54 ms (1.2 to 1.6 ms) | 0.03 to 0.04 ms (0.13 to 0.16 ms) |
| 64 bricks on 8 threads (one thread: 115 to 137 ms) | 26.5 to 35.3 ms | 22.1 to 24.3 ms |

A base cell has no far form, but every cell no placement held evaluated its
column's ground material for one; a decided placement square is one lookup; a
stamp answers from its box. The terrain caches every copy of a world shares
(heights, volume columns, cave networks) are sharded by key, held for a
lookup or an insert only, and a shard that fills starts over alone (the whole
cache used to be dropped at its limit). What is left: a new column costs its
terrain evaluation (5 to 8 us), which is what a long ray over new ground pays.

Tried and not kept (inside the run-to-run spread): clipping a brick's stamp
loops to the stamp's layers; letting the placement cache go around each
evaluation.

### Failures that are reported, not waited for

- A world build that panics is that terrain's error (the world shown stays,
  the builder takes the next request); a builder that is gone is said so. The
  terrain no longer stays "building" for good.
- A residency planner thread that is gone is said once (stderr) and started
  again, three times at most, every volume handed to the new one as new;
  past that `ChunkWorld::planner_stopped` answers true and the world keeps
  no events for it.
- A thread that panics holding one of a world's caches does not take the
  world's queries with it.
- An edit file's record whose checksum does not hold is passed over; a file
  that lacks the state its level names is said, tried again each second, and
  the terrain stays unbuilt rather than shown without its edits.

### Since the first round

- `WorldQueries::focus` only says where a focus is; a worker lists its
  bricks, and the workers take wanted bricks from a queue sorted by distance.
  `focus()` 2.8 to 4.5 ms on the caller, now 0.01 ms; a 16 m focus (6609
  bricks) on 2 workers 1390 ms, now 1087 to 1129 ms (what sampling costs), on
  8 workers 743 ms, now 392 ms; the asking thread's longest wait 0.43 to
  4.0 ms, now 0.13 to 0.58 ms.
- `raycast_distance` reads the resident bricks when they hold exactly the
  world shown; `cast_ray` and `ray_distance` ask a ray of the query workers
  and collect its answer, for rays long enough to matter on a frame.
- A planner whose thread ends is started again (three times at most) and
  the view streams back in to the same hits; only then is it given up on.

### Open, with numbers

- A cold start is bounded by a bundle's longest kernel (see "In the editor").
- `Planet::raycast` and the other direct queries still walk on the calling
  thread when a ray leaves the resident bricks (a 100 m ray over new ground
  10 ms): `raycast_distance` cannot give half an answer, so long rays are
  `cast_ray`'s.
- What edits left of the ground (`EditStore`) stays in memory: it
  never moves an unused brick out and has no disk tier.
- The component's edit journal holds every edit in memory (about 80 bytes
  each): 100,000 are 8 MB.
- The packaged game's load-in is not measured (see "In the editor").

## Texture feedback

Texture streaming (Pulsar-Native's `docs/public/docs/engine-dev/memory/texture-streaming.md`) needs to know which mip
of each texture the frame reads. The terrain reads the materials' texture table
itself (`scene_materials.wgsl`, not Helio's `sample_texture`), so a texture only
the terrain shows would look unseen and never be made finer. The terrain notes
what it reads the way every kind does (`helio_mats::feedback`), with the
smallest design that fits a ray-traced terrain:

- **A feedback node.** `helio.pass.voxel_feedback` ("Feedback: Voxel Textures",
  `Slot::Feedback`, order 30) builds `VoxelFeedbackPass` in the primary view,
  with `VoxelSettings`. It draws nothing and owns nothing: it reads the primary
  graph's `ChunkWorld` from the frame (`VOXEL_WORLD`, as the capture
  views do) and the materials' texture-demand buffer from the table, and
  records `ChunkWorld::record_scene_demand`.
- **A compute entry, not a re-draw.** The shading pass (`publish`) never
  records (a shader with a storage write has side effects, which would cost the
  hidden work); there is also nothing to re-draw: the trace already left the
  frame's hits (cell, face, material, distance, the shading normal that is zero
  where a mesh is in front). `scene_demand` (`chunk_draw.wgsl`) is one thread
  a 4x4 block of pixels, the pixel `sky_pixel` picks that frame (16 frames visit
  every pixel), reads that hit, derives the face's texture coordinate and tile
  size on screen exactly as the shading does (`voxel_scene_face`, one function
  for both) and notes each texture the material reads at the level the shading
  reads it at (`voxel_scene_demand`, unclamped, so a texture too coarse says
  so).
- **Cost.** One load of the hit's words for a sixteenth of the pixels the
  terrain covers per frame, a few atomics once a word has converged (the note
  loads first). It follows the pixels, never the chunks, the volumes or the
  world's extent: an Earth-sized world with tens of thousands of chunks costs
  what its pixels cost. One dispatch a volume (over the volume's pixel
  rectangle), in one compute pass.
- **Binding.** The demand buffer is group 3 binding 1, a group of its own
  beside the shore uniform (a uniform cannot share group 2 with the table's
  binding array); only the demand pipeline's layout has it, so the shading
  pipelines bind nothing that records. It is compiled with the scene materials'
  module (devices with texture binding arrays), so a form without them has no
  demand pipeline and notes nothing.
- **Not counted.** Secondary views (`VoxelCapturePass`, planar reflections), and
  the ray streams' surfaces (what GI and reflections see) read the same
  textures but are not noted; a texture only they read is not promoted.
- **Stereo.** A frame drawn for two eyes notes the hits of the last eye drawn (one pass, one buffer; the eyes see the same scene).
