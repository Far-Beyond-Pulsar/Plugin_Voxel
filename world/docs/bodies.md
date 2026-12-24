# Free-form bodies

An asteroid, a boulder, a piece that broke off the ground ([falling pieces](falling.md)): a small thing of voxels with no ground under it
(`helio_voxel_world::body`). A planet is a recipe evaluated where it is looked at; a body holds its cells.

## Data

A `VoxelBody` is a sparse box of chunks of 64 cells a side, each one material or 8x8x8 blocks of 8x8x8 cells. Blocks
are shared copy-on-write: a copy costs its table and a dig the blocks it touches. Every coarser level halves the
cells, one solid when half its eight children are. A chunk becomes the renderer's own 64-tree (`tree::ChunkTree`), the
same as a terrain's.

`split` gives the parts that no longer touch, by faces; `mass` what it weighs, its middle and its inertia, from what
each material weighs; `shell` the cells something can collide with; `rock::RockRecipe` an asteroid from a seed.

## Drawing

`helio_pass_voxel_planet::bodies`, from the `VOXEL_BODIES` payload. One buffer holds each distinct chunk once, however
many bodies show it, so 500 rocks of 24 shapes cost 24. A body is drawn whole at one level, by the size of its voxels
on the screen, fading over the last quarter to the next. One draw a look rasterises each body's hull (`body::hull`: its
box with the edges and corners cut to how far its voxels reach, some 90 triangles), near to
far, and walks the chunks' trees in the pixel: conservative depth, so what is behind a nearer rock is not walked.
Rays (shadows, GI, reflections, occlusion) go through a tree of the hulls' boxes built each frame (`bodies::bvh`: four
boxes a node, by surface area), nearest first, then the same walk. A frame uploads for at most 2 ms; a body that was
dug keeps its last look until the new one is up. A piece that is about to fall is whole on the GPU before it does: its
trees are made with its shape, off the frame (`VoxelBody::make_trees`), and its programs with the level.

How others do it: Teardown draws each object's box and marches its own volume; Unreal's Nanite and Space Engineers
mesh theirs. A mesh of a dug rock is made again on every dig; a walk of the cells only uploads the chunks that changed,
and the terrain, its shadows and its rays already have it.

Not there: smooth bodies, planar reflections of them, texture streaming asking for their textures.

## Asteroid fields

`voxel_component::asteroids`, on the store it shares with what falls off terrains (`voxel_component::bodies`). The seed places the rocks (`layout`), apart and many small to a few large; each has one
of the shapes, turned and scaled. A rock nothing is near turns by its `Motion`, worked out when asked for. A dig is
saved as a ball in its rock's own frame, so it stays in place on a rock that turns, and gives that rock its own shape.
What a dig cuts off is a rock of its own, up to 256 of them, which a level does not save.

Physics knows neither: it asks `pulsar_solids::loose` for the bodies near what moves, takes those in and says where
they went.
