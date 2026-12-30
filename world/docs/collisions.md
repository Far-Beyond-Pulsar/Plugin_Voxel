# Collisions

What a body stands on is what is drawn: the terrain gives its surface as
triangles, a query brick (16³ base cells) at a time (`src/skin.rs`,
`WorldQueries::skin`), made from the bricks the world's queries sample off the
frame, features and edits included.

- **Blocks**: the faces between a solid cell and air, those of one plane
  merged into rectangles. They are the drawn faces exactly.
- **Smooth ground**: a surface net. Every cell the surface crosses has a
  vertex on it, every edge it crosses a quad of the four cells around. It cuts
  across the curve inside a cell: 2 cm from the drawn surface at 10 cm cells.
- **Whose face**: a face belongs to its solid cell's brick (blocks) or to the
  brick of its edge's lower sample (smooth), so bricks meet with nothing
  doubled or missing. Across a planet's cube edge a block looks at its real
  neighbour; smooth bricks reach one sample over it, since both faces may end
  there.
- **Triangles and not boxes**: a planet's cells are skewed by up to 30° near
  the corners of its cube, so boxes would leave gaps between them.

## Who asks

The terrain is a source of the engine's `pulsar_solids` contract
(`component/src/solids.rs`): `blocks` names the bricks around a place and
`block` gives one's triangles, or says it is still loading. Physics asks for
those around its bodies and characters only, and again where an edit was. It
knows no terrain, and the terrain no body.

Whoever waits before going somewhere asks `component/src/area_ready.rs`, which
has the bricks around a place made before a body is there.

An edit is in the queries a few milliseconds after it is made; until then a
block answers that it is loading and the old surface stays. A body never
moves into ground that has not been read yet: the simulation waits for it.

Navigation asks `footing` instead: the solid runs of each column with what
grows and lies on the ground (`Planet::solid_runs_with`, whose `Standing` lists
an area's features once). It reads the world itself, so it needs no resident
bricks and answers right after an edit.

Tests: `src/skin.rs` (rays against the triangles and the world, on a face and
over a cube edge), `component/src/solids.rs` (a turned and moved planet, before
and after a dig), and Pulsar-Native's `plugins/installed/tests/voxel_physics.rs`
(the physics plugin on voxel ground, 100,000 edits).
