# Smooth ground

A world's `PlanetRecipe::surface` (the voxel component's **Surface**) says how
its ground is drawn, walked on and edited: `Blocks`, or `Smooth`. Both are the
same grid, levels, terrain, caves, features, edits and chunks. What changes is
what a sample is.

## The sample

In a block world a cell is solid or not. In a smooth one a sample sits on its
cell's lowest corner and keeps its signed distance to the surface, in 64ths of
its level's cell, positive in the ground, never 0 (`world/src/smooth.rs`,
`world/shaders/smooth.wgsl`). A cell has eight of them, one a corner, and the
surface in it is where their trilinear blend is zero.

- **Ground**: the height over the sample, times what its column's slope makes
  of it (`height_scale`: a slope's nearest point is nearer than the one
  below). Cliffs displace it as they do blocks.
- **Caves and brushes**: a shape's own depth (`carve`; `EditView::depth`).
  Digging takes the least of the two distances, building the greatest, so
  what a ball digs is round.
- **Features** fill whole cells: their distance is one cell in or out.

The sign is decided by the integer tests of a block world, so both kinds
agree about which samples are solid, and the CPU and GPU agree exactly. The
magnitude is f32 and agrees to a unit or two.

## In a chunk

A chunk's 64³ cells have their corners on 65³ samples (`chunk_smooth.wgsl`). A
cell is *occupied* where any corner is solid and *full* where all are, and the
64-tree of `chunk-octree.md` is built from those bits, so a ray skips empty
nodes as it does in a block world.

A leaf (4³ cells) keeps its 5³ samples in 32 words: a byte a sample, seven
bits of distance (steps of 1/32 cell, two cells each way) and a bit for which
of the leaf's two materials it has; the last bytes name the two. They live
where a block leaf's natural materials do, in detail pages, 32 leaves a page:
a leaf page needs two (`detail_pages[page * 2 + half]`). A smooth chunk whose
samples found no page is evicted and asked for again (a block chunk is shown
without its detail), the chunk budget counts their pages, and the pool grows
before it is full.

A smooth world refines at twice the pixels a cell a block world does
(`residency::SMOOTH_PIXELS`): a cell's surface is not flat across it, and has
no face edges to show.

## Drawing

`trace_chunk` and `trace_exact` walk the tree as ever and, in an occupied
cell, solve for where the ray meets the blend (`smooth_enter`): along the ray
it is a cubic, split where it turns and closed in on in the first piece that
crosses. A miss walks on.

- **Normals**: the distance's difference half a cell each way
  (`smooth_normal`, `wide`), which reads the cells beside and does not turn at
  a cell's side, where a cell covers more than 1.5 pixels; the blend's own
  gradient beyond.
- **Materials**: the solid corners' two materials blended by their shares
  (`smooth_look`), each projected along the three axes by the normal
  (`draped_look`).
- **Shadow, occlusion and ray stream hits** meet the same surface. A ray
  leaving it starts on it (`probe_start`).

## Rules

- The surface is the CPU's: `Planet::raycast` meets the drawn ground to a
  sixteenth of a cell (`smooth_ground_is_drawn_where_the_cpu_meets_it`).
- The terrain must be smooth to millimetres between neighbouring columns: a
  block world hides a step of a tenth of a cell, a smooth one shows a dent.
  Shares that multiply metres of relief are kept in 16 bits or more
  (`the_field_has_no_steps_between_neighbouring_columns`).
- A new sample source gives a distance, not a bit, and is right for two cells
  each way.
