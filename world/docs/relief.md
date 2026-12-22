# Relief: the ground as water wears it

Noise gives each column a height of its own; nothing in it knows where
water goes. Ground made of noise alone has pits everywhere, ridges that
lead nowhere and no rivers. A stack's `Rivers` layer
(`layers::LayerKind::Rivers`) turns what lies before it into rock that rises
and is worn down by the rain running off it. The result is data, sampled
alike by the CPU and the GPU (`src/relief.rs`, `shaders/relief.wgsl`); the
layers after it (fine gullies, roughness, cliffs) add what is finer.

## Tiles

The six faces of a gnomonic cube (one square on a plane) each hold a
quadtree of tiles, `TILE` = 128 texels a side with a ring of two. The root
is the planet maps' worn ground ([`planet-maps.md`](planet-maps.md), a few
tens of kilometres a texel); each level halves the texel, down to about 50 m
(`FINEST_M`). Earth has eleven levels.

A tile starts as the level above, smooth between its texels (a cubic
B-spline), with bumps a tenth of a texel high. Near coasts and under the sea
it also takes the height the layers have at that wavelength, so coastlines
keep their detail. Then its water runs for `STEPS` = 20 steps. In each step

1. every texel drains to its steepest lower neighbour;
2. it gathers its own rain and the water of the texels draining to it;
3. rock rises, and the stream cuts it back in proportion to the square root
   of the water it carries (the stream power law, solved implicitly, so a
   step may be long);
4. a slope steeper than the rock holds falls to that slope, and soil creeps;
5. a pit fills to its rim.

Afterwards rivers plane the ground beside them into valley floors, as wide
as the water they carry makes them.

**A tile does not depend on its neighbours or on the order they are made
in.** A step reads one texel around, twice, so 20 steps read 40 texels: the
tile is made in a window that much larger (`APRON`) and cut out. Two tiles
have the same texels where they overlap, to the bit
(`neighbouring_tiles_agree_where_they_overlap`,
`a_tile_does_not_depend_on_what_was_made_before`).

**Streams go on across levels.** The level above's streams are laid into
the finer grid as chains of texels that keep their way and are no higher
than the line between their ends. Its water is the most a texel may gather,
so a river that enters a tile has its size at once, though its springs are
far outside the window.

**What keeps the grid from showing.** Water drains one of eight ways. Each
texel's eight ways are weighed unevenly (`UNEVEN`), the slope the rock holds
varies from texel to texel, and below `LIVELY_M` = 600 m rock rises less, so
faces are cut by gullies and do not all stand at the steepest slope.

**How high ranges end up.** Rock rises by the height its layers give it, up
to a rate set by the world's size (`most_uplift`): every halving of the
texels down to `LIVELY_M` adds about as much relief as the last, so a small
world, of fewer halvings, rises faster and its ranges end up as high as its
layers ask.

## Faces

Each face's tiles go on past its edges. Within `BLEND` = 8 texels of an edge
both faces' ground is mixed by weights that depend on the direction alone:
the ground is continuous across edges and corners (`faces_meet_without_a_step`).

## Streams under fifty metres

A texel's stream runs from its node to the node of the texel it drains to.
Nodes lie up to `NODE_REACH` from their texel's centre: their courses are
evened over the texels before and after (`Window::courses`), and swing on
valley floors. Segments are curves that leave and arrive along the stream's
way at each node, so a bend has no corner and a tributary joins along the
river. The bed falls evenly between the texels' heights; the channel's width
follows the square root of the water carried and its depth the width. A
stream shapes the ground up to `STREAM_REACH` around it, less than the
distance to any stream outside the sixteen texels a column reads. Rivers
wider than a texel are beds of texels.

## Sampling

A tile is two planes of `TILE_WORDS` words:

| word | bits |
|---|---|
| texel | height above -16 km in 1/16 m (19), the neighbour it drains to (3), flow class (6: half powers of two of a source's water), valley floor share (3), wide bed (1) |
| node | offset from the texel's centre (2 signed bytes, 1/256 texel), the stream's way (2 signed bytes, 1/128 texel) |

`Relief::sample` (`relief_ground` in WGSL) reads sixteen texels, and their
nodes where one carries water, with integer arithmetic only: the same bits
on both sides (`relief_is_bit_identical_to_cpu`). It gives the height, its
slope (which steers the finer layers' gullies), the valley floor's share
(which calms them), whether the point is in a channel, and the nearest
stream. A column reads the level whose texel its cell resolves
(`Reads::level`); streams show on the finest level.

On the GPU tiles are the program's regions (`terrain::TerrainRegions`): the
engine keeps the tiles its columns may read resident and has the missing ones
made on worker threads.

`TerrainField::drainage(p, level)` (`terrain_drainage` in WGSL) is what
others read: the flow class, whether `p` is under the sea or in a river's
channel (`DRAINS_OCEAN`, `DRAINS_RIVER`), and the distance and bed of the
nearest stream.

## Bounds

A tile's heights keep within `Relief::range`; a level's height differs from
the finest's by at most `REFINE` texels and a river's banks, and no ground is
steeper than `STEEPEST` (`levels_keep_their_bounds`,
`terrain::check_field`).

## Costs

One tile (6.2 km a side at the finest level) takes about 22 ms of one
processor core (`tile_costs`, `--ignored --nocapture`). A cold place needs
its tile of every level, about thirty tiles in all. A tile is 140 KB on the
GPU; the region pool keeps 64 MB.
