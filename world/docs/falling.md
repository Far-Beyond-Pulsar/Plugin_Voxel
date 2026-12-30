# Falling pieces

What a dig leaves hanging on nothing falls: a tree whose trunk is cut, an arch cut at both ends, a floor whose last
pillar goes. Only that: nothing breaks under its own weight, and what a level was made with stays where it is.

## Finding it (`helio_voxel_world::fall`)

The lowest run of solid cells of every column goes down to the world's core, so a cell holds when a way through faces
joins it to one of those. After a dig, `Planet::loose_after` starts at the solid cells beside it and fills bricks of
8x8x8 cells, the lowest first, a brick a few bit operations. On common ground the first brick holds and the search is
over; what is walked is what hangs. It ends, and the piece holds, past the terrain's largest piece, and over the edge
of a planet's face, where cells do not meet one to one. Nothing is looked for around a dig wider than 512 cells.

A tree of 36,754 cells is found and made a body in about 0.2 s, off the frame's thread, in a build that is hardly
optimised.

## Taking it out

One edit, `BrushOp::Fell`: "what hangs on this cell". It holds no cells: every copy of the world finds the same ones
from the edits before it. So a level, its edit file and a message grow by one record whatever falls, and when an
earlier dig is undone the piece holds again. In the edit store it is baked by itself, like no other brush.

## The piece (`voxel_component::falling`)

A system of the terrain, while the game runs:

1. each dig made here is looked around on a job, in the world that shows it;
2. what was found goes to the terrain's edits;
3. when the world without it is shown, a `VoxelBody` ([free-form bodies](bodies.md)) is where the ground had it, with
   its materials and their weight, and the ground's surface: blocks, or smooth. A planet's cells lie askew to a body's,
   so smooth ground is read between its samples: a fiftieth of a cell off on average, a seventh at sharp edges;
4. physics takes it in (`pulsar_solids::loose`, `LooseSource::falling`) once the ground around it is read again, and
   lets go of it when it lies still and nothing is near.

A piece under 8 voxels is a shard: it drops without physics and is gone in 1.5 s. A dig takes voxels out of the pieces
it meets, which may break them, and one under a piece that lies still has it fall again.

The terrain keeps, for each piece, which edit it is of, what was dug of it and where it lies (`FallenPiece`), and the
shapes are made again from the edits when a level loads. That applies the edits once more, on a job.

Settings, under **Falling** on the terrain: whether pieces fall, the largest (voxels), how many stay (the oldest go
first), and for how long.

## How others do it

Teardown finds what came apart of an object by filling its voxels, too, and gives each part a body; its ground is an
object that never falls. Minecraft-like games drop single blocks of some kinds. Here the ground is endless and is not
stored, so what holds is asked of the generator's columns, and what falls is an edit rather than data.

Not there: pieces that break when they land, damage or sound from a piece that hits, pieces dug in a game played over
the network (each machine looks only around its own digs), and pieces that go along while they fall on a planet that
moves.
