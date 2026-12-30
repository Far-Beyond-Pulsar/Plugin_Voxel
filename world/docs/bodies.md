# Free-form bodies

An asteroid, a boulder, a piece that broke off the ground ([falling pieces](falling.md)): a small thing of voxels with no ground under it
(`helio_voxel_world::body`). A planet is a recipe evaluated where it is looked at; a body holds its cells.

## Data

A `VoxelBody` is a sparse box of chunks of 64 cells a side, each one material or 8x8x8 blocks of 8x8x8 cells. Blocks
are shared copy-on-write: a copy costs its table and a dig the blocks it touches. Every coarser level halves the
cells, one solid when half its eight children are. A chunk becomes the renderer's own 64-tree (`tree::ChunkTree`), the
same as a terrain's.

A **smooth** body (`Surface::Smooth`, `body::smooth`) is the same chunks and blocks, and each cell keeps its corner's
distance to the surface too, as smooth ground does ([smooth.md](../../feature/docs/smooth.md)): 64ths of its level's
cell, up to two cells away. A block is one material, or air, only where all of it is farther than that. A coarser level takes every other
sample; its surface stays within a twentieth of a cell of the finer one's. A dig moves the distances of the samples it
nears. It holds a second byte for each cell near the surface; on the graphics card a smooth rock takes about what its
blocks do (1.4 MB against 1.7 MB for three rocks with ore).

`split` gives the parts that no longer touch, by faces; `mass` what it weighs, its middle and its inertia, from what
each material weighs; `shell` the cells something can collide with and `skin` a smooth body's surface; `rock::RockRecipe` an asteroid from a seed.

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

Bodies of both kinds are drawn and traced by one shader that asks each which it is (`BODY_SMOOTH`). A frame without a
smooth body, nor smooth ground that may drop one, uses the same shader without the question, so blocks cost what they
did. A smooth leaf's samples lie in detail pages, as the terrain's do, and the surface, its normal, its materials and
how they are laid are the terrain's own functions (`chunk_tree.wgsl`, `chunk_look.wgsl`). Smooth bodies go to a coarser
level at two pixels a voxel, as smooth ground does.

How others do it: Teardown draws each object's box and marches its own volume; Unreal's Nanite and Space Engineers
mesh theirs. A mesh of a dug rock is made again on every dig; a walk of the cells only uploads the chunks that changed,
and the terrain, its shadows and its rays already have it.

Not there: planar reflections of them, texture streaming asking for their textures.

## What physics meets

Blocks collide as their cells. A smooth body collides as its skin, the triangles the terrain's smooth ground would have,
with the whole cells near it behind it: what got through the skin is stopped by those. The skin comes in one part a
chunk (`pulsar_solids::loose::Skin`). After a dig, the parts that are as they were are the same ones, so physics makes
again only what the dig changed. The largest rock there is, 256 voxels across, has 400,000 triangles in 56 parts; a
dig changes about a third of them, a rock of the usual size less.

## Asteroid fields

`voxel_component::asteroids`, on the store it shares with what falls off terrains (`voxel_component::bodies`). The seed places the rocks (`layout`), apart and many small to a few large; each has one
of the shapes, turned and scaled. A rock nothing is near turns by its `Motion`, worked out when asked for. A dig is
saved as a ball in its rock's own frame, so it stays in place on a rock that turns, and gives that rock its own shape.
What a dig cuts off is a rock of its own, up to 256 of them, which a level does not save. `voxel_surface` makes the
rocks blocks or smooth.

Physics knows neither: it asks `pulsar_solids::loose` for the bodies near what moves, takes those in and says where
they went.
