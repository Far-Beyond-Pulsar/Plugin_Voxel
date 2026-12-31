# Chunk octree: the voxel terrain renderer

The terrain is drawn from **chunk trees**: 64³-cell chunks generated on the
GPU from the terrain contract, kept in an octree per cube face whose cut
rays decide, and rasterized as boxes that rays enter only inside one chunk.
Code: `src/chunks/` (`mod.rs`: `ChunkWorld`; `classify.rs`, `residency.rs`,
`cut.rs`, `drawn.rs`, `tops.rs`, `pass.rs`, `scene.rs`), `shaders/chunk_generate.wgsl`,
`shaders/chunk_draw.wgsl`, `shaders/chunk_table.wgsl`.

## Volumes

A scene holds any number of voxel worlds (`crate::volume`): a
`VoxelVolume` is a world (its recipe and edits, a `Planet`) and an f64
`VolumeTransform`, a rotation then a translation that may change every
frame. A planet, a moon, a plane and a ship-sized block are all volumes.
Every world keeps its own frame (planet-centred, or the plane's): its
cells, edits, CPU queries and chunks never change as it moves.

One `ChunkWorld` holds them all (`ChunkWorld::add_volume`,
`set_transform`, `remove_volume`; `ChunkPass` follows a frame's
`PlanetFrame::volumes` by their host ids):

- **One chunk pool.** A node key carries its volume (`NodeKey::volume`,
  bits 16 and up of the chunk table's key x), so slots, leaf and detail
  pages, the chunk table, the drawn cut and the readbacks are
  shared; eviction under pressure takes each volume's share by the chunks
  it holds.
- **One planner.** Its thread plans every volume a job (`residency::
  Worker`), each with the eye, view and velocity in its own frame: the eye's
  own motion and the volume's under it (a moon's orbit), so residency
  follows screen size in every volume alike.
- **Generation per world.** A volume has its terrain program's pipelines
  (shared by volumes of one program and form), its own footprint pool (no
  larger than the footprints it has: a block's is a few slots), features,
  brushes and baked bricks. One volume generates a frame: those with edits
  first, then those with requests, in turn.
- **Pipelines compile off the frame.** A volume's generation pipelines, its
  form's drawing pipelines and, once a second volume comes, foliage's
  ground probe across volumes are compile jobs (`helio_core::compile`) started
  when the volume is added; the world neither generates nor draws until they
  are ready (`ChunkWorld::pipelines_ready`) and is not settled meanwhile. A
  world made outside a frame (tests, tools) waits for them
  (`ChunkWorld::wait_for_pipelines`).
- **One tracer, a pass a volume.** A view traces its volumes nearest first
  (by their bounds; the primary one always), each by the same kernels with
  its own `DrawParams`: the eye in its frame, the camera's projections
  composed with its rotation, the sun turned into
  it (`to_local`), the last frame's projection from where its transform
  had its points (moving volumes write their own motion vectors). A later
  volume's seed keeps only boxes nearer than the hits already found, and
  its trace walks no farther than them, so the nearest hit of any volume
  wins per pixel, hidden volumes cost little, and volumes may overlap (a
  ship landed in the ground). Every pass reads the meshes' depth the same
  way (Drawing 1, 2): meshes hide every volume. A chunk's box stays in its volume's
  coordinates: a moving or spinning volume rewrites none. A later pass's
  kernels run only over its volume's rectangle on the screen
  (`DrawParams::rect`: the projected box of its bounding ball, origin on
  32 pixels; the whole view when the box reaches behind the eye), so a
  volume costs by the pixels it may cover, as rasterised bodies do.
- **Shading per volume.** Every shading kernel runs a dispatch a volume
  and takes the hits of its pass's volume (`pass_pixel`; the pixels no
  volume hits, the first pass's): sky rays walk the hit's own volume.
  Normals leave in the world's axes (`to_world`); the denoiser runs once in
  the world's frame, reprojecting each hit by its volume's motion
  (`previous_projection`). Direct light is not shaded here: see Drawing 3.
- **Lighting across volumes.** Any ray can walk any volume from where it
  enters it (`enter_volume`: a sphere's ceiling ball, a plane's band
  between its edges; the walk finds its cell there: see
  [Ray streams](#ray-streams)). The sun's pages hold every volume, so one
  volume's shadow on the others' ground and on the meshes is read with its
  own. Foliage's probes, where it stands on the ground found or holds it, add
  a pass a volume in its own pipelines (`ChunkWorld::cross_volumes`,
  `ground_probe_cross`). Single-volume worlds run and build none of them.
- **The sun's pages belong to one volume**, the one the eye was nearest when
  their epoch began (`sun_pages::EpochGrid`): a planet that moves or spins
  carries them, and its spin is to them a turning sun. An epoch starts when
  the sun is `sun_turn_mrad` from the last one's; once the sun has moved
  steadily one way (`SunMotion`), the new epoch is traced for a sun 0.9 of
  that ahead, so it lasts 1.9 turns for the same most error (`LEAD`). Trace
  views are blocks of 8x8 pages centred on the anchor (`view_block`): the eye
  starts there, and blocks with an edge through it gave each level's pages
  round the eye four views.
  With `sun_moving_coarseness` above 0 (the default is 0), the pixels' rays
  read and ask for the pages that many levels coarser while the sun moves
  (`page_width`), and finer again once it has stood for 120 frames; a view is
  not settled before then.
  Every volume is traced into them, so one that moves over it is traced again
  where it was and is, in each level once it has moved a quarter of that
  level's texel: a far body that never stands still leaves the coarse pages
  alone.
- **The primary volume** is the one whose ground the eye is nearest
  (`follow_eye`): foliage is tiled on it. Ray streams (GI's probes among
  their consumers) enter whichever volume their rays meet (see
  [Ray streams](#ray-streams)).

CPU queries take world positions: `Volumes` (exact casts and solid tests
over every volume a ray or point meets, nearest hit first) and
`VolumeQueries` (each volume's `WorldQueries` bricks). Picks name the
volume they hit (`PickHit::volume`); their cells are in its frame.

## Nodes and chunks

- A **node** is a chunk: `(face, level, cx, cy, cz)`, 64³ cells of its
  level (6.4 m at level 0 and 0.1 m voxels). Its 8 children are
  `(level - 1, 2cx + a, 2cy + b, 2cz + c)`: cells halve in all three axes,
  so layers nest. Planes use one face; an infinite plane is a face 2^27
  reference cells across.
- A **footprint** `(face, level, cx, cy)` is the 64×64 columns over a stack
  of nodes: the unit of column generation (heights, surface words, volume
  extents) and of classification.
- **Roots** are every node of the coarsest level from the planet's centre
  (a plane's lowest ground) to the ceiling, and as deep and high as the
  edits reach. Residency does not depend on where the eye started.

A chunk's contents are a **64-tree**: a root over 4³ mid nodes of 16³
cells, mid nodes over 4³ leaves of 4³ cells, a leaf a 64-bit occupancy
mask. Bit `x + 4 y + 16 z` of a mask is child or cell `(x, y, z)`. Children
are packed and addressed by popcount rank; full children are flagged in a
second mask and store nothing. Leaves live in pages of 64 (up to 64 pages a
chunk) off a free stack on the GPU, so freed storage serves any chunk; an
evicted chunk's pages go back (`evict`).

Per stored leaf, two material bytes (its **pair**: the surface material,
shown by cells under air, and the subsurface material, shown by the
others) and its ground slope (two bytes, by angle). A full leaf is
implicit (drawn with its mid's material) unless a column tops in it or its
pair would draw cells wrong. Per-voxel materials are under
[Materials](#materials).

### One coordinate frame

Every place in a volume is a base cell (level 0) of its grid and where in
it, measured from the eye (`chunk_grid.wgsl`). The CPU gives the eye's own
place on each cube face from f64 (`FaceEye`: its cell, a whole number, and
where in it, with the angle it stands at); the GPU never places anything by
a chunk. On a face, cells of constant `i` or `j` lie between planes through
the planet's centre and layers between spheres about it, so a ray meets
their sides exactly: the root of a linear function (`grid_exit`, the plane at
`n - frac` cells from the eye's angle) or of a quadratic (a sphere). Three
things follow:

- **Two boxes that share a side compute one number for it**, bit for bit,
  whatever their levels, so nothing lies between them and nothing needs to
  be patched: no neighbour's transform to agree with, no crack, no margin.
- **A side's error is a part of its distance** (a few in 10^7), on a planet
  of any size: near the eye the grid is exact to micrometres, and far cells
  are out by far less than a pixel.
- **One walk** serves every level, from a hand's breadth to orbit, planes
  and spheres, pixels, shadows and ray streams.

The pixels' rays start at the eye too: their matrix is the frame's projection
of the view's turn alone (`trace_camera`), never the frame's own with the
eye's place taken out again. What an f32 leaves of that place (0.1 mm a
kilometre from the frame's origin) turned every ray by centimetres 500 m off;
the published depth lay off the terrain, and a pixel's sun ray no longer
found the step it stood on (dark stripes over far hills).

Leaving a box names the side crossed, and the next cell is the one across it
whatever `t` rounds to; past a face's edge it is the cell across the edge
(`across_edge`: equal-angle faces meet cell for cell). Inside a chunk a ray
is a line in the chunk's cells between where it enters and leaves. On a
sphere the way really bends by `64^2 x cell / (8 radius)` of a cell
(`chunks::bend`): a fiftieth at level 12 on an Earth at 0.1 m voxels, half
a cell at the coarsest level, whose chunks span hundreds of kilometres. Such
chunks are walked in a few straight pieces (`walk_pieces`), each placed on
the grid, so the error stays under a fiftieth of a cell.

Shading reads the cell's own axes at the hit (`cell_axes`, `cell_point`,
`cell_centre`), from the same grid.

### Raster boxes

What the rasteriser needs is a box that covers the chunk, not one that
agrees with its neighbours: the grid mapping's central differences across
the chunk about its columns' mean top (`chunk_static`), an f64 origin
uploaded as a high and a low f32 and rebased to the eye on the GPU. It
reaches a sixteenth of a cell past its cells (`SEED_REACH`), and as far more
as they bend out of it (`m0.w`). Generation also fits a plane to the chunk's
column tops (least squares, lifted over every top, plus a sixty-fourth of a
cell; `ChunkMeta::top`): the box is tilted to that plane, so a ray over a
slope is seeded at the chunk it hits. A plane rising past the chunk's cube
would reach into the chunk above; such a chunk keeps the flat top of its
occupied layers. A box only says where a pixel's walk starts.

## Classification

A node is one of (`classify::Kind`):

- **Mixed**: a surface may cross it; generated into a chunk slot.
- **Empty** or **Solid**: uniform; drawn without data (air to cross, rock
  to hit).

`EditView::classify` decides a footprint's nodes from its ranges (the
layers its field crosses, caves its level shows included, measured on the
GPU or estimated from the measured quarter of columns over it up to three
levels up, widened by a cell of that) and the edits over it: the field's
band and every edit's are Mixed (merged where fewer than two chunks
apart), the rest uniform.
Outside every band a node lies wholly inside or outside each brush:
`EditView::kind` takes the last brush that adds or removes at its middle,
else the field (rock under its volume, air over it).

A node answers for its descendants, whose ground its own band-limited
cells may not show:

- **Rounding.** Coarse cells round their tops down. The field's band is
  widened by `DESCENT` (2) cells, and a Mixed node whose chunk comes back
  empty is still refined (drawn as air).
- **Caves.** A column's volume extent is empty where a level cannot show
  a cave ([`volumes.md`](../../world/docs/volumes.md)). A node uniform at its own level
  under which a finer level measured a cave is `split`
  (`residency::Layer`): rock itself, refined with its footprint.
- **Small edits.** A brush under half a cell is inactive at a level, and
  coarse baked bricks are built by majority (a 4 m shaft vanishes in 6.4 m
  cells). Brushes classify at any size; `BrickIndex` marks every brick's
  node and all its ancestors.
- **What is thinner than a cell** can vanish at a level though its brush
  is active there. A coarse cell is what lies at its middle, so a wall, a
  floor or a shaft shows only where it crosses middles: one at least a cell
  wide always does, a thinner one by where it stands. A cell covers about
  a pixel (`lod_pixels`), so what is lost is under a pixel wide; a long
  thin wall seen from afar can still go as a whole, and a view with larger
  `lod_pixels`, or over the chunk budget, loses it sooner. Physics and
  casts read base cells and are not affected.
- **Brush bands.** A box's band is its heights; a ball's, the heights of
  its sphere's lower and upper caps over the footprint
  (`EditView::surface_bands`), so a large blast asks for the layers its
  surface crosses, not its whole height.

## Residency

`residency::Planner` runs on a worker thread (`Worker`).
`ChunkWorld::update` sends it the eye, velocity, view and what happened
since (`Event`) and takes the latest plan without waiting: its drawn set as
differences from the last, and its requests. A plan walks the whole cut, a
footprint at a time (1.6 ms for the 11,700 nodes of a settled ground view,
25 ms for 90,000: a cruise over an Earth with everything generated).

- **One rule.** A footprint's error is the pixels its cells cover, from the
  nearest point of its Mixed layers' boxes to the eye or to where the eye
  will be in `prefetch_seconds`, over `lod_pixels`. It is refined over 1 and
  coarsens under `COARSEN` (0.8) of that. Out of view (past the view cone
  widened by `VIEW_GUARD`) cells may be `OUT_OF_VIEW` (2) times as large.
  On a sphere, a footprint below the horizon over the lowest ground is not
  refined; a plane stops at `max_distance`. One already refined stays so
  until `HORIZON_KEPT` (0.95) of its distance is past them too, so an eye that bobs
  switches nothing at the horizon. What hides behind a hill is as
  fine as what shows: rays used to report what they met, and cells no ray
  had met stayed coarse, so every ridge passed uncovered coarse ground.
- **One budget.** `Scale` multiplies the pixels a cell may cover, over the
  whole cut and every volume alike. Each plan counts the chunks wanted by
  their error and takes the least scale whose chunks fit what the pools
  hold ([`Capacity::of_memory`](../src/chunks/mod.rs), one setting); it
  rises at once and falls 2% a plan, or at once when the roots take fewer
  chunks (a world just come counts every layer its roots' ground may be in
  until they are measured). Requests past the budget are not made,
  so the pools never overflow while the scale moves.
- **A large switch goes over some plans.** A plan refines `MAX_SWITCHES`
  (2048) nodes and coarsens as many, at most; footprints past that stay as
  they are drawn. A fast climb coarsens tens of thousands: drawn anew in one
  frame they cost its CPU 2 microseconds each. What stays open has its
  children looked at, so a large coarsening goes on from below.
- **The roots alone can pass it.** They are drawn whatever the scale, so then
  nothing is refined; after 20 s of it a warning says so (`RootsOver`).
- **A footprint switches as one.** All its nodes change level together: a
  coarse cell's ground, rounded, may lie in the node above or below.
- **Readiness.** A footprint is drawn as its children once every Mixed
  child is generated; until then it is drawn itself, so nothing is ever
  missing. What an edit makes a surface shows the rock or air it was until
  its chunk comes, and rock an edit uncovers stays until the surface under
  it has come. As its children come together, they are asked for together:
  all count as in view while their parent is. (Each by its own place, ground
  beside the eye with a quarter behind it stayed a level 2 block until all
  else was fine.)
- **What shows most comes first** (`Want`). Requests go by the share of the
  view their footprint will cover from where the eye goes, times how much too
  coarse it is; then what is out of view, by its error. Which footprints show
  at all is counted on the GPU from the hits of a frame that still wants
  ground (`shown.rs`, `chunk_shown.wgsl`: one pixel of every 16x16, 8100 at
  1080p) and read back without waiting. It is some frames old, so only that is
  taken from it, not how much of the view each had: a landing eye may be half
  as high by then, and the ground under it covers four times as much. Ground
  refined since shows if the coarser one did. Hidden ground counts as if a
  little of it showed (`UNCOVERED`), by how far the eye moves for its
  distance: none for an eye that stays, where it comes last in view. The count
  only orders the requests, never what is refined: hidden ground still gets as
  fine as the rest (see *One rule*). Before, the coarsest in the view cone
  went first, whatever hid it: with ridges about, most of what was generated
  after a turn or a jump did not show.

  `coarse_view_of_every_flight` flies a planner over analytic ground: levels
  missing over the view, summed over time, at 100 chunks a plan, with the
  coarsest first and with this order:

  | Flight | 60 plans a second, counts 3 late | 30 a second, 5 late |
  |---|---|---|
  | Somewhere else at once | 0.97, 0.42 | 2.18, 1.22 |
  | 130 km down in 3 s | 1.02, 0.52 | 2.18, 1.66 |
  | 90 km along in 3 s | 6.91, 4.85 | 8.74, 6.42 |
  | Half a turn in 0.5 s | 0.10, 0.02 | 0.21, 0.05 |
- **A falling eye ends up over the ground** (`Planner::travel`). Where the eye
  will be in `prefetch_seconds` is taken half way down to the ground at most:
  at its present speed one that lands would be deep under it, from where no
  ground has the size or distance it is about to have (1.19 and 2.38 levels
  s in the fall above without this, the coarsest first).
- **The planner's thread says which terrain each request reads**
  (`region_keys.rs`): its regions are a function of the volume's terrain
  alone, found with the plan and kept for the next, so the frame only looks
  up whether they are resident. It works them out itself only for the few
  footprints an edit makes urgent.
- **Release.** Chunks out of the cut for `RELEASE_FRAMES` (300) go,
  `MAX_RELEASE` a plan, longest out first; past the budget, any out of it
  for `IDLE_FRAMES` (32).
- **Pools grow on demand.** The slot pool (8192 slots at first: meta, mids,
  keys, statics, leaf page lists, draw lists) and the leaf pool (leaves,
  their materials and normals, each page's detail page, the free stack)
  double when short, up to `Capacity::chunks`: every buffer is copied into
  one twice the size in a submit of its own, before the update records
  anything, so writes queued after land in the new buffers. The chunk table
  grows with the slots (rebuilt from its CPU mirror and uploaded whole); the
  leaf stack takes the new pages under the old ones and its count rises on
  the GPU (`chunk_pool.wgsl`: the count read back lags it, and readbacks
  from before a growth are ignored).
- **Settled.** A plan counts only for the eye and view it was made for,
  with nothing requested, no event unplanned, the scale at rest and the
  last fade ended. Nor does one whose nodes found no room count: chunks out
  of the cut make it, once they are idle for `IDLE_FRAMES`. The sun's pages
  settle after it: once a whole round of the pixels' requests was heard
  (`ASK_ROUND` frames: one ray in four asks a frame, a narrow one for one of
  its four stretches, and a page is read by many) and no page asked for is
  left to trace. Hosts render until then.

## Generation

`ChunkWorld::update` generates a frame's batch within a GPU budget
(`ResidencyConfig::generate_ms`, 3 ms a 60th of a second: `ChunkPass` scales
it by `generation_share` to the frame's length, so a 165 Hz frame gets 0.36
of it and generation keeps its pace per second; it then grows into what the
last frame left of `frame_ms`, up to three times). A frame's length is
`frame_ms` when set, else the host's pace (`PassContext::frame_budget_ms`: the
output's refresh, which Pulsar's render scheduler sets), so generation never
stretches a fast display's frames toward an assumed 60 Hz; a frame that
lasted longer than that counts as long as it lasted, up to a 30th of a
second. The share of the ground in view that is still coarse adds as much
again: after a fast flight big blocks go sooner for some longer frames. Against the measured
cost of a footprint's columns and of a chunk (`GenCost`), at most
`footprints_per_frame` footprints. Nodes edits changed go first (coarsest,
then drawn ones nearest first), then the plan's requests, a footprint's
nodes together. However much is edited, the plan's requests get
`PLANNED_NOW` (8) footprints a frame, and detail slots kept for them
(`PLANNED_DETAILS`): digging that never stops filled every frame, and the
ground stayed as coarse as it was wherever the eye went.
One volume generates a frame. One with edits to show goes before the
others, but after `URGENT_GEN_QUOTA` (3) such frames in a row a volume
that only waits for its ground has a turn; of several, the one the eye is
at gets two turns of three (`pick_generating_volume`). A frame evaluates a share of
the candidate blocks trees stand by; past it, footprints that need no new
block go on.

A footprint's columns depend only on the terrain, so they stay on the GPU
in the **footprint pool** (a volume's: 1024 slots at first, doubling up to
2048 when it would reuse a slot used in the last 120 frames; about 75 KB
each, least recently used reused, never one the batch uses): a footprint is
computed once while it stays in use, whichever of its nodes are generated
when. The two-rate tile nodes are the batch's scratch, one buffer for the
volumes' largest program. The batch
lists the footprints it computes first, then those it reads from the pool.

Kernels, a timed pass each (`FrameTimings::stages`, `tile_stages`):

1. `evict`: evicted chunks' leaf and detail pages go back on the free
   stacks.
2. `tile_nodes_main`: the two-rate field's nodes of each computed footprint
   ([`two-rate-field.md`](../../world/docs/two-rate-field.md)).
3. `tile_slope_nodes_main`, `tile_columns_main`, `tile_slope_heights_main`,
   `tile_slopes_main`: each column's height, surface word and volume
   extent, and the footprint's measured ranges by quarter (each a child
   footprint's: a coarse footprint's whole range spans all its children's
   relief); for levels 0 to 3 the
   level-4 heights and block slopes materials read
   (`Planet::material_slope`), kept with the columns in the pool.
4. `tile_caves_main`, `tile_volumes_main`: the footprint's cave
   primitives from its regions' networks, then each column's volume
   extent (cliff band, caves over it) and the measured volume range
   ([`volumes.md`](../../world/docs/volumes.md)).
5. `tile_features_main`: the footprint's feature placements
   ([`features.md`](../../world/docs/features.md)), its ranges raised over them.
6. `chunk_columns_main`: each column's 64 cells in a chunk as a 64-bit mask
   (bit z: layer `64 cz + z`): the heightfield, cliff shapes and caves,
   features, then the edits in order (large brushes, baked cells, recent
   brushes), and the materials of its cells. A workgroup (8x8 columns)
   culls the feature placements over it and their parts together, a lane
   a square or part, so each column tests only those that can meet it.
7. `chunk_cells_main` (chunks with per-voxel materials, below): a lane a
   column, its exposed cells' materials; `chunk_build_main`: the chunk's
   64-tree, leaf pairs and slopes, detail pages, top plane and box
   height, into leaf pages off the free stack.

Results come back a frame later without waiting (a readback ring):
measured footprint ranges reclassify their nodes, empty chunks free their
slot (`FoundEmpty` keeps the plan in use, which still wants them, from
generating them again), and each chunk's occupied layers and mean top give its raster box.

## Edits

A `ChunkWorld` follows each volume's published planet edits by difference
(`ChunkWorld::sync_edits`), by the history's hash; each volume keeps its
own edit view, brushes, brick cache and urgent nodes, and its planner its
stand-ins:

- Brushes that came or went mark the nodes their bands cross at every
  level they apply at: drawn and visited ones regenerate (urgent), cached
  ones not in the cut are evicted. Urgent nodes go drawn in view first,
  nearest first (up to `EDITED_NOW` of them past the frame's budget, so a
  small dig shows the frame it is made), then drawn ones out of view, then
  the cut's ancestors.
- **What shows meanwhile.** An edited node keeps drawing its old chunk
  until its new one is generated; a node an edit made Mixed (a crater's
  floor, a mound over the ground) is drawn as it was (rock or air, handed
  down to its children) without holding its
  parent back; one too coarse for the eye in view hands that to its
  children instead, so the edit is generated at the level the eye wants.
  Rock an edit added where there was air (a mound's inside) stays air
  while its footprint's new surface is generated. So
  an edit never shows a coarse ancestor in its place (it once drew flat
  polygons hundreds of metres across for seconds after a big stroke).
  Rock a ray meets (Solid nodes) draws the brush that filled
  it or the volume's rock (`Planet::rock_material`, in the table entry):
  it drew material 0, magenta, where an edit uncovered it. Which rock that
  is takes terrain made at a spot (seconds on a busy processor): it is found
  off the frame, and the volume is drawn once it is, as with its pipelines.
- Changed baked columns regenerate the nodes over them within the budget.
- A brush whose layers would pass `grid::MAX_LAYER` (2^29, less a margin)
  is refused (`Brush::resolve`), and a sphere whose volume points would not
  fit their 31 bits: over a plane about 26 500 km up or down, over a planet
  two radii above its ground. Quarter layers and volume points past that
  wrap around to the other end.
- Sync is incremental: the large layer's faces live in shared runs
  (`Faces`) and their index in runs merged like a binary counter
  (`LargeIndex`), so a seal indexes its own large brushes; an edit
  rebuilds the recent brushes' index, diffs the lists past the large
  layer and writes the brush buffer's tail in place. Edits the change log
  cannot bridge (another history, or past `CHANGES_KEPT`) regenerate the
  volume's every resident node in place (`resync_edits`,
  `EditSync::Resynced`): pools, residency and measured footprints stay,
  drawn chunks show until replaced. Only another recipe adds the volume
  again.
- The render thread finds the brushes over a footprint through a
  `BrushIndex` (a loose grid per face, brushes kept apart by the levels
  they apply at, so a coarse footprint skips those baked cells hold). A
  chunk job lists its brush refs and a table of the baked bricks under it;
  baked bricks stay on the GPU across batches (`BrickCache`, 64 MB by
  default), so a regenerated chunk sends its table, not its bricks.

An evicted edited chunk is generated again when it is wanted: its table of
baked bricks and its large brushes come from the terrain's edit store, so a
save holds only the edits.

## Materials

`Planet::material` is the canonical material of a base cell (picks, a
dig's yield, gameplay). Generation evaluates `ground_material` with the
same inputs (its climate from the planet maps, [`planet-maps.md`](../../world/docs/planet-maps.md)):

- **Point.** Each evaluation (a column's top cell, its soil and rock
  samples) uses its cell's volume point.
- **Slope.** `Planet::material_slope`: level-4 heights two cells each way,
  the gradient's length (an exact integer root on both sides), block
  slopes interpolated in 32nds, one scale at whatever level draws it.
  For levels 0 to 3 a column reads the base column at its centre; coarser
  cells span many base columns and keep the gradient over 64 base cells (two
  of their own where those are more), of the heights themselves: between tops
  in whole cells one step reads as a slope of a half, and rock was strewn over
  gentle hills far off.
  (The larger of the two differences measured diagonal slopes short:
  slope thresholds traced squares on the face's grid, the Moon's rock
  specks ending at straight edges on crater walls.)
- **Surface word.** Its byte, as the CPU masks it.

Leaves draw their pair. Chunks of `DETAIL_LEVELS` (levels 0 and 1) take a
`cell_materials` slot (`DETAIL_JOBS` a batch; a job past them waits for the
next batch): `chunk_columns_main` writes each solid cell's edited material
and the column's natural top; `chunk_cells_main` gives each exposed cell
without one its natural material and clears the cells the leaf's pair
draws as they are, a lane a column (a lane a leaf column, as the build
has them, left most of its 256 lanes waiting on a few steep ones);
`chunk_build_main` gives every leaf page holding a leaf with cells left a
**detail page** (4 KiB: a byte a cell), off the stack of pages given
back, else past those ever taken up to the pool's capacity. Drawing reads
the cell's byte first (0: the pair); `slot_details` skips the lookup in
chunks without detail pages. Out of pages, a chunk keeps its pairs
(`UpdateStats::out_of_details`) and the world doubles the pool (8192 pages
at first, `Capacity::detail_pages` at most: 262144, 1 GiB, by default),
copying its pages and stack, then builds the starved chunks again. What a
view needs grows with the level 0-1 surface it shows: at 1600x900 a
meadow takes ~1.3k pages, the Moon's speckled regolith ~18k, inside an
Earth wood ~29k, an Earth mountain's snow and rock ~81k (its pages ~80%
full of leaves that need them).
Coarser chunks keep their pairs, and with nothing to correct them a pair
is what a leaf draws: its surface is one of its columns' tops, the one of
least hash (`vote_top`), not their majority. Over many leaves each
material then covers the share of the columns it tops, which is what the
finer levels' cells average to: a majority dropped every minority
material (the Moon's ejecta and rock specks, an edit's few blocks) at
every coarse level, so the ground changed colour where a detail level
met a coarser one. At detail levels the pair only decides which
cells need a byte of their own, so it stays the majority (fewest bytes).
A leaf's subsurface byte (what its cells under others draw: risers above
a lower neighbour show their column's surface, deeper cells soil or rock)
is read off its most exposed column, the one with the lowest terrain top
around it (`exposed_column`): read off its first column, a steep slope's
leaves drew their risers in an uphill corner's soil or rock, so far
forests' canopies on mountainsides showed the terrain as vertical
streaks.

## The drawn cut

`drawn.rs` keeps the cut and the GPU chunk table up to date by the nodes
that change. They are linked (`cut.rs`), each with its parent and children
at hand: a switch asks of thousands of nodes what is drawn and fading over
and under them. Only a frame's changed entries are uploaded, and
`chunk_table.wgsl` scatters them. The table holds every drawn node and
every ancestor of one, `(face | level << 8, cx, cy, cz) -> (slot, state,
kind, content)`:

- `state`: shown, an ancestor (look finer), or fading with its start frame
  (`drawn::choice`).
- `kind` (`KIND_*`): mixed, solid, or an ancestor not drawn itself.
- `content`: the box of its cells anything non-empty may occupy (a Mixed
  chunk's occupied layers over its footprint, a Solid node's
  whole box, an ancestor's the union of its children's). Empty nodes have
  no entry: a refined ancestor whose child has none is air there.

**Fades.** A switch between levels draws both sides for `FADE_SECONDS`
(0.25 s, and at least `FADE_MIN_FRAMES`), and each pixel shows one by a
dither in [0, 1024) that moves each frame, so TSR blends them. The fade's
progress comes from a clock the shader reads (`eye_domain.w`,
`ChunkWorld::set_frame_seconds`), so a fade lasts as long at any frame rate
and costs nothing while it runs. Incoming nodes show where the dither is
under the progress, outgoing ones where it is not: every point is shown
once. A plan that changes a switch under way ends it at once; a chunk that
is only read back during its fade goes on fading, and a node fading out is
not evicted before it is gone.

## Drawing

`ChunkWorld::draw`, after `update`:

0. **Cull** (`cull_bin`, `cull_offsets`, `cull_scatter`): the drawn chunks
   in view, against the frustum by their bounding spheres, binned by
   distance with those holding the eye first, into two indirect draws.
1. **Seed** (raster): every visible chunk draws its box (under its tilted
   top); a fragment writes only the box's index. Boxes overlap by their
   margins only, so with the depth test on box faces each pixel keeps the nearest box its
   ray enters and hidden boxes never run. Boxes holding the eye draw their
   back faces, at the nearest depth. The cull takes every box within twice
   the near plane's distance of the eye (the near plane may cut its front
   faces): with the near plane a quarter of the height over the ground,
   many boxes beside the eye, all tied at that depth, any of them winning a
   pixel over the boxes in front of it. A pixel such a box seeds
   (`INSIDE_SEED`) starts its walk where its ray starts, never at the seed.
   A box past the pixel's mesh (the scene's depth before the chunks
   publish, read by the fragment, not depth-tested: see Publish) is marked
   hidden (`BEHIND_MESH`) rather than discarded: the nearest still wins, and
   the pixel traces nothing.
2. **Trace** (compute): each pixel's ray walks the drawn cut from where it
   enters its seed's raster box as drawn (`seed_enter`, `walk`): on a small
   world that box stands cells off its chunk's cube of the grid, and a walk
   started at the cube would pass ground the box overhangs. `place_at`
   finds the drawn node there: the seed's own chunk, or a neighbour's or
   another level's where margins overlap. Inside a chunk, an integer DDA
   through the 64-tree: an empty child (or 2x2x2 of them, `empty_run`) crossed in one step, a full one a hit
   where the ray enters. Past a
   chunk, `place_at` finds the drawn node over the point (coarser while
   none, finer through refined ancestors and switches this pixel does not
   show): a shown chunk; Solid, a hit where the ray enters; Empty, or
   outside an ancestor's content box, air grown to the largest slab of the
   coarsest ancestor whose content the point is outside of, so open air and
   dug halls cross in a few steps (`open_air`: an ancestor's content holds
   its descendants', so that ancestor is found by halving the levels, 4 or 5
   lookups on an Earth however high the ray is). To the walk, a chunk over or
   under its occupied layers is air too: a ray over the ground crosses it with
   the air above, not chunk by chunk.
   Under the ground (a drawn chunk over the eye's column reaches above
   it: a cave, a dig, an overhang) the first round walks from the eye
   itself (`DrawParams::cut.z`): in a large chamber the chunks around the
   eye are air (freed) or hold it under their occupied layers, and the rock
   beside them (Solid nodes) has no box, so a ray seeded by the boxes
   started past them.
   Across a cube face's edge the walk continues on the face beyond
   (`across_edge`). Over
   the ceiling (`Planet::outer_radius` and 16 m) and rising, a ray meets
   nothing more and ends: the sky. So it does over everything drawn about
   it (`clear_from`): twelve rings about the eye's vertical, each twice as
   wide as the last, say how high the cut stands in them (`tops.rs`, from
   the table's content boxes; found again when the eye has moved a little,
   raised by the nodes drawn since; heights along that vertical, so that the
   far side of a planet, about the same vertical, is a diameter under the
   eye). It is the same answer sooner: a ray
   toward a sun 50 degrees up climbed 6 to 8 boxes of air to a ceiling the
   planet's highest mountain sets, and now ends after 2 or 3. A ray ends a thousandth past its
   pixel's mesh (`MESH_MARGIN`; the shading tells which of a mesh and a hit
   that close is in front): terrain behind meshes is neither drawn nor
   reported, and picks there find none.
3. **Direct light is not shaded here.** The frame's direct pass
   (Plugin_Lights) lights the terrain's G-buffer like any surface and asks
   whether a light is blocked through the frame's occlusion ray streams
   (`RayClass::Occlusion`), which the terrain answers as one tracer among
   the others ([Ray streams](#ray-streams)): the sun's rays from the sun's
   occlusion pages where they are resident, else by a walk; a local light's
   by a walk. The pages (planned by the lights' `helio_light_api::sun_pages`) are traced before the draw
   (`draw_sun_occlusion`), at most 48 a frame, and asked for by the frame's
   own pixels. The pages are shared with whatever else fills them in the
   graph: the terrain runs the frame's steps (readback, plan, upload) once,
   traces only the pages of its own layer, from the near plane it is given,
   and takes its shadows with it when its world goes
   (`helio_light_api::SunPageManager`).
4. **Shading normals** (`shade_normals`): the normal each hit is lit with
   (`hit_face`; zero where a mesh stands in front of it) and its sky sample.
5. **Sky visibility** (`sky_sample`): four cosine-weighted rays (setting
   `sky_rays`) about the planet's up from one hit a 4x4 block, 48 cells
   long (`sky_range_cells`), turned each frame; each hit takes its block's
   or a neighbour's sample. None are cast where the frame's indirect diffuse
   resolves occlusion nearer than half a voxel (Ray streams, "The pixels'
   sky rays").
6. **Denoising the sky** (`temporal`, `filter_first`, `filter_second`,
   `resolve`), of the terrain's own samples only. Each hit's visibility
   accumulates along its motion: the last frame's history at its point
   reprojected. A still camera reads the texel it lands on; a moving one
   reads sharp (Catmull-Rom less its corners) where all the texels are of
   the same surface (view depth within its slope, normal within 37 degrees),
   bilinear where some are not, none past a disocclusion. A long history (64
   frames, `sky_history_frames`) and a short one (8) are kept; where the
   short one leaves the long one by more than a quarter, the long one
   restarts from it. Two 3x3 à-trous passes (steps 1 and 2) filter the
   pixels not yet settled, weighing neighbours by their distance off the
   pixel's plane, their normal and how far their value lies in standard
   deviations; settled ones pass as they are. `resolve` reads the result
   where this frame's jitter put each pixel's sample (TSR takes a pixel's
   value as of that point). The denoiser's data are storage buffers (wgpu
   bounds-checks an image load with two size queries).
7. **Publish** (below): the G-buffer, its ambient occlusion the lesser of
   the surface's own and the sky's.

Steps near surfaces dominate: a step heatmap (debug mode 32; with
trace counters, `Capacity::counters`, also counted) is hot on
silhouettes and ridges, where rays skim pixel-sized cells.

### Publish

The publish pass writes Helio's gbuffer and depth through `voxel_surface`
(the one shading of a face, which ray streams' `Full` surfaces call at a
ray's footprint: Ray streams, below): material colour
(`material_albedo`: per-voxel pigment and the materials' patches, clumps
and blades from the appearance table, sampled at the cell centre's domain
point; a voxel's pigment is as much its 0.4 m clump's as its own, since a
hash per voxel read as a checkerboard wherever the light shapes nothing,
in shade and under cloud; where cells are a pixel or less, each face's material taken at a
point jittered up to a leaf across it each frame, so TSR averages the
leaves' materials into their mixture), corner occlusion from the cells
around the air in front of the face (across chunks by the chunk table)
times sky visibility, crisp edges
while a cell spans several pixels, and the shading normal. A natural step
(air above) is lit partly with the slope's normal (`detail.w`, step
softness: 0.75 by default) and its sky rays pass its own steps.
Lit by their own faces (step softness 0, the default from 2026-10-12 to
2026-10-26), the 10 cm steps of a gentle slope drew each riser and the
shadow it casts as a dark line: contour lines over every meadow, under
the grass and past it, near and from the air, and rings in lunar crater
bowls. Natural means the leaf stores the heightfield's slope (its columns
hold natural tops): features and edits keep their own faces (softened, a
rock field lost its form and its shadows).
Helio's deferred lighting, atmosphere and TSR do the rest.

It writes only the hits no mesh covers, as the shading pass found them
against the meshes' depth (a covered hit's normal is zero), and writes the
depth without testing it. One decision, not two: on NVIDIA's Vulkan driver
the publish's own depth test once read a depth surface that a copy read
correctly the moment before, let every hit through and left the depth
garbage for whole runs (black grass on Earth, 2026-10-22).

### Materials' looks and textures

A voxel material is a number (0 to 127: `terrain::MATERIALS`; 0 is air) with
a look and, on a host with a scene material table, textures:

- **The look** (`TerrainAppearance`, the volume's appearance table): colour,
  roughness, metalness, dry to lush patches, light let through, glow. The
  first `material::COUNT` numbers are built in (the generator names them);
  the rest are free for a world's own. A world hands its table with its
  frame (`VolumeFrame::appearance`; none: the generator's).
- **The textures** (`VolumeFrame::textures`, one `MaterialTextures` a
  textured material): for its top, sides and bottom a row of the scene's
  material table and the texture's mean colour, and the metres one repeat
  covers. They are per volume, in the volume's own table buffer
  (`VoxelFaces`), so two worlds may show a number differently; the rows and
  the bindless texture table are the scene's (`scene.rs`,
  `shaders/scene_materials.wgsl`; devices with texture binding arrays).

**One colour near, far and in bounced light.** A face's colour is the look's
(or the texture's mean, when the material takes its colour from it), times
the look's patches and clumps, times the texture's *relief*: its texel over
its last mip. The relief's mean is 1, so what reads no texture (rays' cheap
hits, the far leaves, the grass standing on the ground) shows the mean of
what the camera sees near.

**Blended by height.** The base colour's alpha is the texture's height.
Where smooth ground goes over from one material to another, the higher one
shows first (`height_share`), so grit fills the gaps between stones first. A
material without a texture is as high as its share, which is the plain blend.

**Sizes.** A texture is laid along the face's cell axes in whole base cells,
so it runs on across cells and levels; its mip follows the tile's size on
screen, never a derivative. The same mip is noted for the host's texture
residency (`scene_demand`).

**Repeats.** A material that asks for it (`MaterialTextures::scatter`) shows
another part of its texture, mirrored or not, in each patch of ground
(`ground_patch`: the nearest of jittered points half a texture apart, by whole
cells), so no row of a texture repeats to the horizon. It costs a few integer
hashes and no texture read: a blend of several reads (hex tiling, stochastic
sampling) would hide the patches' borders in a smooth ground, which voxels'
own edges and the noise of a natural ground do here. Off for bricks and other
patterns that must line up.

## Ray streams

The terrain is a tracer of the frame's ray streams
(`helio_frame_api::rays::stream`; `src/chunks/rays.rs`, chunk_draw.wgsl 8):
any consumer's rays (GI's probes, shadow rays from any kind's hits,
reflections, a radiance cache, a reference path tracer) against every
volume, from anywhere, without hardware ray tracing. `VoxelFeature`
registers it (`helio_pass_voxel_planet::tracer()`); a host without features
offers that to its graph (`stream::offer`).

- **The cut it walks.** Each camera draw writes, in command order with the
  draw, every drawn volume's ray parameters (its camera parameters, no seed
  chunk at the eye, `RAY_VOLUME_MOVABLE` once it has moved) and the eye
  they are relative to (`ray_eye`), and publishes the cut (`RayCut`: each
  volume's bind group, the kernels, the layouts) into the graph's
  `RayLink` (`SharedRayLink`, made by whichever of the chunk node and a
  tracer pass builds first). A tracer pass is a pass of the consumer's
  node: recorded before this frame's draw it walks the last frame's cut,
  after it this frame's; either way one whole cut, as the draw that wrote
  the parameters left the chunk storage and table (the update after it
  changes them in command order; a pool's growth makes new buffers and
  leaves the old ones to the passes that bound them). A moving volume's
  rays before the draw see it where the last frame drew it.
- **Where a ray starts.** A ray carries its frame-space origin only. It
  comes into each volume's frame by the frame's origin less the draw's eye
  (f64 high and low parts, `ray_frame`, `ray_eye`), then `enter_volume`:
  its start, or where it reaches the ceiling ball (a plane's band), and the
  walk finds the cell and the drawn chunk there (`grid_spot`, `place_at`),
  measured from the eye like every place. The origin itself is
  f32 frame space: its rounding is |origin| / 2^24, 24 um at GI's coarsest
  probes (400 m), 0.4 m at 6000 km, where the cut draws cells of kilometres.
  A tracer traces from the origin itself, with no offset of its own (the
  contract): a ray that starts in rock, or in a solid cell of the chunk it
  starts in, is a hit from inside at once (`SCENE_HIT_INSIDE`, t 1e-6, its
  face back along the ray: no walk), and so is one that starts on a solid
  cell's face, within `ON_FACE` (1/1024) of a cell of it but never more
  than half the contract's offset of a ray of no width there, whichever way
  it goes (`on_solid_face`: far past the grid's rounding, so the answer
  never depends on it; as GI's probes on a mesh's surface count as inside),
  while a ray started the contract's offset off the face walks. The chunk and
  the cell are the drawn cut's at the point, as the walk finds them, at
  every level.
  Consumers start rays off the surfaces they leave. A cell that lets light
  through (`lets_light_through`: its material's transmission, as
  `voxel_surface` shades it, a thin two-sided surface) is the exception: a
  ray from its face (the consumer lighting its back through it, a bounce
  through it) starts where it leaves the cell (`cell_exit`, a hundredth of
  a cell past its far face, by the grid's cell sides; `THROUGH` in the start's row,
  placed again there), and an occlusion
  ray's pages answer from there too. A leaf's back thus takes what reaches
  its far side; cells past it block as any.
- **Runs from one origin** (`Stream::run`: a stream whose rays share an
  origin, r2's camera rays first; GI's probe rays are not runs, each starts
  behind its probe along its own direction). Where a ray starts depends on its direction only when its origin
  is outside the volume; inside, placing the origin (`enter_volume`,
  the in-solid and on-face checks) is the run's, so `ray_enter_runs` does it once a run, a thread a run (its first
  ray's dither picks a fading level's side; the walks keep their own), and
  the walk's kernel reads the run's row. A run whose origin is outside the
  volume is marked `START_RAYS` and its rays enter one by one
  (`ray_enter_nearest`), as a stream without runs does.
- **Nearest** (`ray_nearest`): the walk (`walk`, the camera's and GI's)
  up to `scene_hit_reach`, the hit written where nearer. Payload: `a` bits
  0..17 the walk's hit pair (`ROCK_PAIR` a Solid node's), 17..19
  the face's axis, 19 its side; `b` the chunk's slot (NONE: none); `c` the
  cell (6 bits an axis) and the volume's index (bits 18..30).
- **Surfaces**, a pass of their own once every tracer traced, only for the
  hits that stayed the terrain's, by the detail the stream asks
  (`Stream::detail`; the kernel is picked when the graph builds). Both find
  the face again the same way (`stream_face`): the face's normal toward
  where the ray came from (a ray from inside: back along it), the normal it
  is lit with by `hit_face`'s rule (`face_rule`, `face_lit`: natural steps
  by their stored slope, smooth worlds by `smooth_normal`, cells under the
  ray's footprint, its width at the origin plus its spread times the
  distance (`scene_ray_footprint`), by the slope: the leaf's stored one,
  else the column tops' around, as a pixel's hit is lit: one description of
  a hit's slope for the screen and the rays), the cell's material
  (`shown_material`).
  - `Full` (`ray_surface_full`): `voxel_surface`, the one shading of a
    face, which the publish calls too (below), at the ray's footprint; the
    material boundaries' jitter keyed by the ray's row as a pixel's by the
    pixel. A hit and the G-buffer texel through the same pixel decode to
    the same surface (`full_stream_surfaces_are_the_gbuffer_texels`: 0 of
    4,649 differ in any field; worst normal cosine 0.9999999).
  - `Diffuse` (`ray_surface`, `diffuse_surface`): what a probe lights: the
    material's colour, patches and clumps at the footprint from the cell's
    centre, no pigment, corner occlusion or textures (at GI's footprints the
    publish fades those out too), the row's roughness, not metallic, its
    emission and the share it lets through. Written by the walk as it takes
    each hit instead (the contract allows it), the walk's kernel took 0.14
    ms more than walk and pass together on GI's rays in isolation and 0.16
    to 0.20 ms more in voxel_craft: the registers the shading holds slow the
    walk (as every walk kernel's lookups do).
- **One shading of a face** (`voxel_surface`): the publish's (material
  colour and patches, the cell's pigment, corner occlusion and edges,
  scene materials, the shore's swash, emission; not metallic; a
  dielectric's reflectance; a material that lets light through a thin
  two-sided surface letting its share through, tinted by its colour). The
  publish takes in the screen's sky samples where it casts them; a hit has none. Two of
  the publish's inputs moved to the surface, where a hit has them too: a
  natural step lights with its own stored slope before the slope a
  neighbouring shading sample lends (the lent one is its own cell's, a few
  degrees off); a leaf's share let through is in its surface
  (`subsurface_color`) and no longer in the shading pass's sun visibility
  of a back-lit leaf (the sun's light is the same; local lights and GI
  behind a leaf take the share now too).
- **Occlusion** (`ray_occlusion`): blocked rows are left; a walk that
  meets the terrain before `t_max` blocks the ray (voxels are opaque, leaf
  cells too, as the sun's walks see them).
- **Occlusion along the sun at the ray's footprint** (`paged_occlusion`).
  A ray along the epoch's sun (within half its width over its length to
  the pages' near plane, the sun's disc, and how far the sun is from the
  epoch's, `epoch_lag`, while also within the disc of the sun now), at least a finest texel wide, seeing every caster
  and every volume the pages hold (`RAY_VOLUME_PAGES_SHIFT`: their common
  space, or mixed), whose page at its origin is resident on a level up to
  the one whose texel is its width (the finest such), walks its first two
  texels of that level in every volume and takes what the pages let through
  past that, multiplied in by the cut's first volume's dispatch
  (`RAY_VOLUME_FIRST`), read a texel up the sun. A page whose ground just
  changed says so until it is traced again (`SUN_OCCLUSION_CHANGED`), and a
  ray there walks on instead: read, it shaded a falling tree with the crown
  that stood there. So does a page traced through a coarser cut the ground
  moved more than `OFF_TEXELS` of its texels from (a forest's far canopy, now
  its trees): read, it drew dark patches with straight edges in a flight.
  Such pages are traced again a view a frame, after the missing ones, also
  while the eye moves (`Stale::Off`); the others of a coarser cut wait until
  it rests. What refined marks the pages by its footprint's own corners
  between the heights it holds anything at: by a box along the planet's axes
  a patch 200 m away marked everything around the eye, and at 10 m/s none of
  718,000 near rays read a page (all 707,000 the walk lets by do now).
  Decided by the ray's footprint
  and page residency alone. Rays ask for no pages: the pixels' and the
  always-resident ones about the eye answer them (asked for at GI's
  footprints, the page tracer took 0.19 ms a frame on voxel_craft, where
  it takes 0.01; most rays find a resident level).
  - **Near pixels** (`banded_occlusion`). A pixel's ray narrower than a
    finest texel (within some 40 m at 1080 lines) walks its first 6.7 m and
    takes the pages past that. The sun's disc blurs what stands `a` along the
    ray by `2 a sin`: from there on a level 1 texel is as sharp as the shadow,
    four times farther level 3 is, and so on for four stretches
    (`sun_band`), each read once, down the column through the ray's own point
    at twice its start; only what stands within the stretch counts. So rays
    toward points of the disc spread as walked ones do and a far tree's
    penumbra stays (reading the wide rays' way, once along the disc's centre,
    draws it sharp). The ray walks up to the first stretch from which on every
    page is resident with its ground unchanged (the farthest is looked up
    first); pixels' rays ask for one stretch each, in turn. It is virtual shadow maps traced by the light's samples
    (Unreal's SMRT) with exact contact. Measured
    (`near_sun_rays_take_the_pages_past_their_first_metres`, trees and a roof
    20 m up): light 0.638 against 0.636 walked, 99.5 % of points within a
    quarter; over open ground with the sun at 50, 32 and 15 degrees every
    ray the same. A page holds the occluder nearest the sun, so a thick one's
    distance is its top's (as for the wide rays).
  - **Why the walked band.** r1 answered these rays from the pages alone
    and brightened voxel_craft's shade by 3 to 8 %. `sun_pages_under_a_canopy`
    (a forest planet, 2,573 GI-shaped receivers, every level 0..12)
    proves the cause: every texel's stored occluder is the walk's at its
    centre (99.8 to 100 %), and every receiver the pages light that the
    walk shades lies within the read's bias, a texel (plus the receiver's
    slope), of its occluder. That bias keeps a surface from shadowing
    itself across the 2x2 filter and is right for a receiver whose own
    surface is the texel's size (a pixel of the terrain's sub-pixel cells,
    which is how the shading pass reads them); from a GI hit, finer than
    its footprint, it hides every leaf less than a texel over it: the pages
    lit 0.75 (level 3) to 0.89 (level 5) of the receivers where the walk lit
    0.61. Walked two texels and read a texel up the sun, the band the bias
    hides was walked and the receiver's own surface (slopes up to 1.3 over
    the filter) stays its own: 0.600 lit against the walk's 0.607, 59 of
    2,573 receivers differ, every level within 0.02.
  - Cost: GI's 45,466 sun rays from its probe rays' hits, walked whole 0.60
    ms, answered so 0.14 to 0.15 (`stream_rays_cost`); in voxel_craft
    VoxelRays gi_shadow 0.20-0.23 ms against 0.41-0.42 walked (r1).
- **Answered short** (`stream::Answers`): while the frame holds volumes
  and the cut cannot answer for them (none of their chunks drawn yet since
  they came, or the kernels that stream needs still compiling:
  `RayLink::complete`;
  a later view that draws none, looking away, is no shortfall), the
  trace pass marks the stream short, so a consumer that keeps history
  (GI's probes) holds instead of learning a world without the terrain.
  `ChunkPass::settled` waits for it too: a host that renders until settled
  gets frames whose ray streams see the terrain. And the pass asks for
  frames while its ray kernels compile (`needs_frame`): a host that draws
  on demand would otherwise go idle with the residency settled and the
  streams still short, and nothing would wake it when the kernels arrive.
- **Kernels compiled in the order the streams need them** (`RayKernel`,
  `RayKernels::of`). Each ray kernel compiles as a job of its own
  (`helio_core::compile`), only if a scheduled stream needs it: the trace
  kernels (a nearest stream's entry and walk, a stream in runs' run
  entry, an occlusion stream's walk) and the `Diffuse` surfaces first,
  together, then the `Full` surfaces, the longest, which only a stream
  asking `Full` waits for. A stream answers once its own kernels are ready
  for every volume, and traces nothing before (its hits would get no
  surface).
- **Foliage's ground batches** are answered only when the probes ran
  (`ChunkWorld::probe_ground` says): while the pipelines compile or before
  the primary volume's cut is drawn the batch stays unanswered and
  placement asks again, rather than placing tiles from hits nothing wrote.
- **The pixels' sky rays** stop at the graph's
  `lighting::indirect_occlusion` distance (GI's probes: twice their finest
  spacing), read when the chunk node builds; without one, at the setting
  `sky_range_cells`. Where the indirect diffuse resolves occlusion
  nearer than half a voxel (GI's gather, whose rays leave the pixels
  themselves) the screen casts none: no samples, no denoiser, none of its
  44 bytes a pixel (`Targets::sky`), and the gbuffer's occlusion is the
  corners' and the materials' (`voxel_surface`), which has no noise. GI
  divides a traced surface's own occlusion out of its light anyway, so what
  the rays added there was their grain. A capture view follows its own
  graph's distance.
- **Every volume**: a dispatch a volume with drawn chunks, the stream's
  indirect groups each; a ray that misses a volume's ceiling ball costs it
  the test. Masks: a volume that has moved is `MASK_MOVABLE`, else
  `MASK_STATIC`.
- **Nearest: entry and walk apart.** A nearest-hit stream's entry
  (`ray_enter_nearest`) writes each ray's start (`RayStart`, 64 bytes, the
  tracer's own buffer) and the walk's kernel (`ray_nearest`) reads it, so
  the walk's kernel stays small: in one kernel the entry's code
  cost the walk 0.13 ms on GI's rays. An occlusion stream keeps its entry
  in its kernel (`ray_occlusion`): its short walks paid more for the row
  than for the registers.
- **Cost** (`stream_rays_cost`, RTX 3060, a frame of GI's 174 080 probe
  rays about a ball on the ground, each started behind its probe as GI
  starts them, pipelined frames, 2026-11-19): nearest 1.33 ms with its entry
  (the entry alone 0.19), the `Diffuse` surfaces 0.095, the `Full` ones
  0.18, the sun's rays from the probe rays' hits 0.60 walked whole and 0.14
  to 0.15 at their footprint. (2026-11-17, with the probe rays in runs from
  their probe: nearest 1.32, entry 0.17; in one kernel the nearest pass took 1.39 ms.)
- **Kernels** compile off the frame per form, each once a scheduled stream
  needs it (`ChunkWorld::want_rays` with the link's `RayKernels`; their
  order above), like the cross-volume passes; drawing never waits for
  them.

## Costs

A frame's profile names the pass's stages on the GPU beside `VoxelChunks`: `generate`, `sun occlusion`, `trace` (cull,
seed and walks of every volume), `shade` (sky samples and shading normals), `denoise`, `foliage ground` and `publish`
(`chunks::StageScopes`; the sun's shadows are the ray streams' passes).

1080p, RTX 3060, `mountain_slope` hold (2026-10-19): primary 3.06 ms.
Generation in the cruise stress flight: about
15.5 us a chunk (footprint columns most of it, chunk builds 3.5 us, chunk
columns 1.9 us). Settled test views take 3,000 to 10,000 detail pages.

Terrain behind meshes (2026-10-27, 1080p, RTX 3060): voxel_flight's
`ground` hold in grass, chunk draw 2.44 -> 1.76 ms and shadows 3.66 ->
2.89 ms (VoxelChunks 8.7 -> 7.2 ms); the same view bare, unchanged (2.44
-> 2.46 ms: the seed's depth load and the walk's runtime end). voxel_craft's
poses with grass, VoxelChunks 0.15 to 0.7 ms less; bare, within noise. A
wall covering the nearer half of a ground view
(`terrain_behind_meshes_is_not_traced`): half the walk steps.

Gates (`tests/chunks.rs`): drawn hits match CPU ray casts (ground, face
edges, cave networks 600 m deep, lava tubes, cliff shapes, planes, brushes, a 600 m shaft, a 3 km
crater, a hollowed core, an underground hall, 18 000 block edits, sealed
edits, features); `uniform_leaves_draw_canonical_materials`,
`dug_walls_draw_canonical_materials` and
`edited_cells_draw_their_own_materials` draw `Planet::material` exactly;
`edited_chunks_released_by_age_come_back_the_same`: an edited chunk that
was released is generated again as it was; `terrain_shadows_fall_on_meshes_in_front_of_it`;
`terrain_behind_meshes_is_not_traced` (hits in front of a mesh plane as
open, none past it, half the steps). Measurements,
ignored by default: `natural_cells_against_the_leaf_rule` (0 of 906k
pixels wrong), `edit_cost_against_history`, `feature_generation_cost`.

## Known driver issue

NVIDIA's Vulkan driver (616.64, RTX 3060) intermittently loses G-buffer
writes: after a frame, scattered 8x8 and 4x8 pixel blocks of every
G-buffer target and of depth still hold the G-buffer pass's clear, so
lighting takes them for sky (about one fixed-step descent in two, captured
every 0.25 s). The publish runs and finds a hit for every pixel. D3D12
never shows it; synchronization validation is clean; barriers, fences, a
single command buffer and the recording cache change nothing. It needs the
frame recorded while the GPU still runs the frame before, with generation
in it; waiting for the GPU before the voxel pass records removes it (at
+44 % frame time), as does not clearing the G-buffer when the publish
writes every pixel. Reported as NVIDIA bug 6939141; a forum report with
the same profile: https://forums.developer.nvidia.com/t/382912.

## Open work

- A footprint's first computation: progressive (parent-seeded) synthesis.
- Seed boxes wholly behind meshes still rasterize (each fragment one depth
  load): a HiZ cull of the boxes against the meshes' depth would save that
  once box counts make the seed cost (0.04 to 0.09 ms at 1080p) matter.

## References

Laine and Karras, *Efficient Sparse Voxel Octrees* (2010); Crassin et al.,
*GigaVoxels* (2009); Careil, Billeter and Eisemann, *Interactive Editing of
Large Sparse Voxel DAGs* (HashDAG, 2020); Fang et al., *Aokana: a GPU-driven
voxel rendering framework for open world games* (2025); Teardown's renderer
(Gustafsson, 2020-22); sparse 64-tree tracing (dubiousconst282, 2024);
Karis et al., virtualized-geometry talk, SIGGRAPH 2021 (Advances in Real-Time Rendering) for the screen-space cut; *Filtered Appearance for
Voxels* (HPG 2023); Distant Horizons for LOD crossfades.
