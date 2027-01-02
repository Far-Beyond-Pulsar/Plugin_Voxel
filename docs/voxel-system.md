# Voxel worlds in a level

What a level, the editor and scripts have of a voxel world: its components, how its edits are saved, the tools and the
methods. How the world is made and drawn is in the [renderer's README](../feature/README.md), the
[chunk octree](../feature/docs/chunk-octree.md) and [`world/docs/`](../world/docs/).

1. [Where things are](#where-things-are)
2. [The terrain component](#the-terrain-component)
3. [Edits and how they are saved](#edits-and-how-they-are-saved)
4. [What follows a world: sky, haze, ground cover](#what-follows-a-world-sky-haze-ground-cover)
5. [From component to picture](#from-component-to-picture)
6. [Editor](#editor)
7. [Scripting](#scripting)
8. [Camera and coordinates](#camera-and-coordinates)
9. [Ready-made worlds and examples](#ready-made-worlds-and-examples)
10. [Decisions and pitfalls](#decisions-and-pitfalls)
11. [Diagnostics and tests](#diagnostics-and-tests)
12. [Extending](#extending)

## Where things are

| Part | Where | What |
|---|---|---|
| Registrations | `src/` | Everything the plugin contributes. `gpu` adds what draws (`rendering.rs`), `editor` the tools (`editor.rs`); a dedicated server has neither |
| Components | `component/src/component.rs`, `features.rs`, `materials.rs`, `shapes.rs` | `VoxelTerrainComponent`, the generator's settings component, features, materials, block shapes |
| Runtime | `component/src/runtime.rs`, `sync.rs`, `edit_files.rs` | One world a terrain, built off the game thread (`VoxelWorlds`, a scene subsystem); edits kept on their grid; edit files |
| Methods | `component/src/world.rs`, `sculpt.rs` | Blocks, rays, ground queries, sculpting: the same for scripts, Blueprints and the editor |
| Falling pieces | `component/src/falling.rs` | What a dig leaves hanging becomes a body ([how](../world/docs/falling.md)) |
| Asteroid fields | `component/src/asteroids/` | `AsteroidFieldComponent`: where its rocks are and what they look like from a seed, their digs ([how](../world/docs/bodies.md)) |
| Ready-made worlds | `component/src/presets.rs` | `VoxelWorldPreset`: an example level's world added to a level in one step |
| Other kinds | `component/src/others.rs` | Sky, wind, fog, water, foliage, sun and look are reached by class name and property: the plugin links none of their crates |
| Editor | `editor/src/` | Tool modes, the sculpt stroke, the save hook, inspectors for the layer stack and materials, the rule graph editor (`rule_graph/`), the Ground Textures pack |

## The terrain component

`VoxelTerrainComponent` is the whole description of a voxel world. The world is centred on its object, wherever that is
and however it is turned; the object's scale must be uniform (it multiplies all sizes). Its inspector categories:

- **World**: shape (`Sphere`, `Plane`, `InfinitePlane`), planet radius or plane size, voxel size (0.1 to 1 m), and
  **Surface**: `Blocks`, or smooth ground made of the same terrain and edits ([smooth.md](../feature/docs/smooth.md)).
- **Generation**: the generator (id and version) and the seed.
- **Features**: what grows and lies on the ground (below).
- **Environment**: gravity and how far it reaches, and the air (below).
- **Materials**: the terrain's materials, block shapes, and how strong patches, voxel contrast, edges and step
  softness are (below).
- **Editing**: whether it can be dug and built.
- **Falling**: whether loose pieces fall, the largest, how many and how long they stay.

`VoxelTerrainComponent::planet(radius)`, `::plane(size)` and `::infinite_plane()` make one in code. Fields of older
levels still load; saving drops them (`component/src/records.rs`).

**Generator settings** are a component of their own on the same object, named by the generator
(`VoxelTerrainLayersComponent` for the built-in `helio.terrain`). Choosing a generator in the inspector attaches it. A
change of settings rebuilds the world and recompiles no shader.

**Layer stacks.** `helio.terrain` makes every world from an ordered list of layers (warp, continents, mountains, hills,
roughness, erosion, craters, basins, plateau, cliffs, rivers), each with a mask, plus caves, overhangs, a climate and a
material style. A planet, a moon and a desert differ only in this data; `TerrainLayers::PRESETS` lists the ready ones.
The inspector edits the stack as one property: a preset or a reorder is one undoable edit, and a stack that is not valid
says why while the last good world stays on screen.

**Biomes.** The stack may carry a table of up to 32 biomes, each a place in the climate with its own material rules
and layer strengths. The inspector edits it under **Biomes**: [biomes.md](../world/docs/biomes.md).

**Features.** A list of spawns: what grows (trees, bushes, shrubs, cacti, boulders, craters, arches, spires, with their
materials and sizes) and where (spacing, density, ground materials, heights, slope). Its saved form is
`helio_voxel_world::feature_recipe::FeatureRecipe`, so a level saves a few kilobytes for forests to the horizon.
Features are part of the ground: a change rebuilds the world, and its edits stay. A list the world refuses (spawns out of
spacing order) keeps the last good world, with the error. How they are placed: [features.md](../world/docs/features.md).

**Materials.** A voxel holds a number from 0 (air) to 127. 1 to 28 are built in and have names (grass, stone, ...);
29 to 127 are the terrain's own. An entry of `materials` restyles a built-in one or adds one: a colour, or a scene
material (`.material`) for its top, sides and bottom. The sculpt tool, layers, features and Blueprints name materials
from this list. Scene materials are the scene's shared instances (`helio_mats::instance`), so a terrain and a mesh that
show the same `.material` hold it once and an edited material shows at once (`ground_look.rs`). An old level's
`appearance_parameters` (one JSON text) becomes list entries when the level loads.

**Slabs, stairs, panels and posts.** A block may fill only some of its cell's 2x2x2 half cells: one byte, a bit each
(`helio_voxel_world::shape::BlockShape`). A shape takes a material number of its own, as in a palette of block states:
`block_shapes` lists which number is what shape of what material, so cells know nothing
new. What the Sculpt tool and `set_block_shape` place is not added to it: the edit says what the block is, in its
material (`shapes::BlockName`), so servers that place new shapes at once mean the same. Each world gives these names
numbers, in the order in which its edits first use them, counting down from 127 while a level's own materials
count up from 29 (four ways to face, upright and upside down: eight numbers for one material's stairs). Walks,
colliders, navigation and the picture read the one table. Only blocks worlds have shapes. Past the finest level a shaped
block is drawn whole, and so it is in an asteroid or a falling piece. Do not change an entry blocks were built with.
An edit that comes in before others may change the numbers of shapes first used after it: a script that keeps a block
should keep its form and material. An engine from before there were names refuses such edits (the terrain does not build
and says so).

**Terrain rule graphs.** A `.terrainrules` file is a node graph that says which material the ground gets
(`component/src/rule_graph.rs`). The stack names one in `rule_graph`, and the graph then replaces the material style,
the rules and the rock. A graph is compiled into the generator's own material rules (the `Rules` style), so the CPU and
the GPU evaluate nothing new and a graph costs what its rules cost. Ground nodes are **Material** and **Paint** (one
ground where a condition holds, another elsewhere). Conditions are slope, height, depth, moisture, temperature,
erosion, river beds, dunes, patches, strata and specks, joined by **All of** and **Any of**. Compiling turns the
conditions into an ordered list in which the first rule that holds wins. A graph that makes more than 16 rules, mixes
two different patches, strata or specks in one rule, or wires a node into itself is refused with the node that is
wrong. The file is read once and kept. A save in the editor is published as an asset update
(`voxel.rule_graph_files`), the cache is dropped, and terrains are made again.

## Radius and voxel size

`world/src/grid.rs` accepts these and refuses the rest, saying why:

| | Planet (`Sphere`) | `Plane` |
|---|---|---|
| Size | radius 1 km to 34 044 km | 64 voxels to 13 421 km across |
| Voxel size | 0.01 m to about 1.5 m, in whole millimetres | 0.01 m to 64 m, in whole millimetres |
| Finest voxel | radius x pi/2 / 2^29 (an Earth of 6371 km: 0.019 m) | size / 2^30 |

The inspector offers 0.1 m to 1 m.

A cell's **radial thickness** is the voxel size exactly, everywhere. Its **width along the ground** is not: a planet is
an equal-angle cube sphere, so each face has the same number of cells along every row. A cell is within about 0.7 % of
the voxel size wide at the middle of a face, and narrows towards the face's edges and corners, down to about 0.71 of it
across the middle of an edge and 0.82 at a corner. Widths also grow with height, by (radius + height) / radius. A plane's
cells are the same everywhere.

## Edits and how they are saved

`edits` (`helio_voxel_data::VoxelEditJournal`) is the ordered list of brushes: sphere or cube, remove, add or paint, a
material, a centre. It is the one record of destruction and construction; the sculpt tool and scripts both append to it.
It is chunked and hashed, so a copy is nearly free and "equal" and "only grew" are answered at once.

- **On disk** the edits are in a file beside the level, one for each terrain and each size it had, and the level names
  the file (`edit_files.rs`). A save appends what was edited since the last one, so it costs what changed.
- **They belong to the grid** they were made on: form, size and voxel size (`grid_fingerprint`). Resizing a world sets
  its edits aside, and going back to the old size brings them back. The seed, generator, layers and features may change
  under them (`sync.rs`).
- **The world follows by difference.** A journal that only grew extends a copy of the world shown, an undo goes back to
  where the two part, and anything else rebuilds. All of it on the terrain's own worker thread; readers see the last
  world built until the next one lands.

## What follows a world: sky, haze, ground cover

- **Air.** `Custom` leaves the object's sky and fog as authored. `None` (a moon), `Earthlike`, `Thin` (Mars) and `Dense`
  (Titan) set them, scaled by air density, sky tint and haze, so hand edits to what they set revert. The plugin calls a
  method by name (`follow_ground`) on the components of the terrain's object; a sky or a fog that has it follows the
  ground. Clouds are the sky's and stay as authored.
- **Ground cover.** The engine's foliage grows on the voxel ground (`ChunkPass::foliage_ground`): a `FoliageVolume` whose
  plant types are `blocks` draws stacks of cubes and names the terrain materials it grows on.
- **Gravity.** A planet with gravity pulls towards its centre out to its reach (`pulsar_gravity`).

## From component to picture

1. The scene subsystem `VoxelWorlds` steps each terrain: keeps its journal on its grid, asks its worker for the world the
   component describes, and turns the edits a build applied into block events. Counting the blocks costs more than the
   edit, so a game that listens to none turns `block_events` off.
2. Each frame `runtime::publish_payload` hands the shown terrains to the renderer as the scene payload `VOXEL_FRAME` (a
   `PlanetFrame`: every world, its placement, look and requests). `bodies::publish_payload` does the same for rocks and
   fallen pieces (`VOXEL_BODIES`). The viewport keeps drawing while either is `settling`.
3. `VoxelFeature`'s chunk node reads the payload, streams and draws the chunks into the G-buffer. Helio, and the lights
   plugin, light them like any surface ([the frame](../feature/docs/chunk-octree.md#drawing)).
4. Answers (where a pick or a sculpt sample hit the drawn ground) come back into the terrain's inbox a few frames later.

The renderer and the cameras know no voxel: they meet it through that payload and the component's methods.

## Editor

- **Create.** Tool menu, **Terrain**: one click adds a ready-made world as one undo step: the terrain with its layers,
  features and look, sky, sun, haze, ground cover, wind and a post-process look, and the camera over the ground. A level
  has one sky, wind and sun, so the world's replace the level's. **Add a Planet** and **Add Asteroids** add to the sky of
  the worlds there are instead. The panel lists the level's terrains.
- **Textures.** The ready-made worlds name the pack **Ground Textures** (Tools > Starter Content, or the panel's button
  while the project lacks it): 12 CC0 Poly Haven textures, 138 MB, made into `assets/ground/<Name>.material`. Without it
  they draw in plain colours.
- **Sculpt.** Tool menu, **Voxel Sculpt**: dig, build, paint, flatten or smooth with a sphere or a cube, or one block, or
  a form; Shift swaps dig and build. Stamps fill the gaps between pointer samples (`stroke_fill`). A stroke is one undo
  step, closed 150 ms after its last stamp. While its stamps land within 40 m of the eye it stamps at once; farther, it asks the renderer
  what is drawn under the pointer, and without an answer walks the exact ground up to 500 m.
  Before a click the brush is outlined under the pointer (`sculpt::hover`, `sculpt::preview`), from the same
  renderer pick and `brush_commit` the stamp uses.
- **Focus** (F) frames a terrain from over the ground below the camera.
- **Picking** a terrain by its ground works from any distance: the ray is cast in f64.

## Scripting

World methods on `VoxelTerrainComponent`, for Blueprints and scripts. Positions are world metres; materials are the
numbers above.

| Method | Result |
|---|---|
| `get_block(x, y, z)`, `set_block(x, y, z, material)` | The material of the block there; 0 removes it |
| `set_block_shape(x, y, z, material, form, toward_x, toward_y, toward_z, upside_down)` | Makes that block a "slab", "stairs", "corner_stairs", "panel" or "post", its high side turned that way |
| `block_form(x, y, z)`, `block_material(block)` | The form of the block there ("cube"; "" for air); the material a block number is made of |
| `fill_sphere(x, y, z, radius, material)`, `fill_cube(x, y, z, half_size, material)` | Fills or clears every block within |
| `raycast_distance(x, y, z, dx, dy, dz, max_distance)` | Distance to the first solid block, or -1. On the calling thread: for short rays |
| `cast_ray(...)`, `ray_distance(ticket)` | The same asked for off the game thread: a ticket, and its answer a frame or so later (-1 none, -2 not yet) |
| `sculpt_stroke(...)` | One sample of a stroke, as the sculpt tool makes it |
| `is_world_ready()` | Whether the world described is the one built |
| `voxel_size()`, `world_shape()`, `is_smooth()`, `planet_radius()`, `plane_size()`, `seed()`, `gravity()`, `gravity_reach()`, `is_editable()` and their `set_*` | The world's settings |
| `use_feature_preset(name)`, `feature_spawn_count()` | Features: "earth", "moon", "desert", "volcanic", "ice", "red_desert", "islands" or "none" |
| `air()`, `air_density()`, `air_haze()`, `air_tint_red()` (green, blue) and their `set_*` | The air: "custom", "none", "earthlike", "thin" or "dense" |
| `biome_at(x, y, z)` | The name of the leading biome at a place; "" without a biome table |
| `eye_altitude`, `ground_altitude`, `ground_up_x` (y, z), `ground_lift`, `clip_near`, `clip_far` | What a camera or a placement asks of the ground at a point |

Setters refuse invalid values and leave the world as it was. The layers component has `use_preset`, `add_layer`,
`remove_layer`, `layer_count`, `set_layer_enabled`, `set_layer_height`, `set_layer_scale` and `set_layer_coverage`.

On an `AsteroidFieldComponent`: `dig_rocks(x, y, z, radius)` (how many it met), `fill_rocks(x, y, z, radius, material)`,
`rock_count()`, `rock_at(x, y, z)`, `rock_material(x, y, z)`, `rock_ray(x, y, z, dx, dy, dz, reach)`.

In a multiplayer game only the server digs: see the [README](../README.md#digging-in-a-multiplayer-game).

## Camera and coordinates

- **World space is f64.** Camera positions, queries and edits are f64 world metres. Every frame is drawn relative to the
  eye (`Renderer::origin_for`), voxels or not.
- **The horizon is level anywhere on a planet.** Cameras take their up from the ground (`ground_up_*`); yaw and pitch are
  relative to it.
- **Speed grows with altitude**: the viewport's speed times `clamp(altitude / 20 m, 1, 1e6)`.
- **The camera does not enter the ground.** A move that would end in solid voxels keeps the axes that stay in air, so it
  slides along walls and tunnels. Only an eye already buried is lifted out.

The engine's side is `camera_ground.rs` in Pulsar-Native's `engine_backend`: any component with these methods is ground.

## Ready-made worlds and examples

`VoxelWorldPreset` has eight worlds, each the level of an example project in Pulsar-Native's `assets/examples/`
(`just example voxel_planet` opens one): Earth `voxel_planet`, `voxel_moon`, `voxel_desert`, `voxel_volcanic`,
`voxel_ice`, `voxel_red_desert`, `voxel_islands` (in a round sea) and flat `voxel_blocks`. The first ones are
voxel_flight's setups (`examples/voxel_flight/worlds.rs`); `tests/voxel_example_levels.rs` compares each level with where
it comes from.

| Example | Shows |
|---|---|
| `voxel_worlds` | Earth with the Moon and the Desert added to its sky |
| `voxel_asteroids` | A field of 500 rocks |
| `voxel_falling` | Press Play, dig a post with the Sculpt tool, and what it held up falls |
| `voxel_sea` | A planet of 1 km with a round sea and a raft on it |
| `voxel_building` | A house of slabs, stairs, panels and posts |
| `random_world.blueprint.json` | A Blueprint that makes a planet, a moon or a desert from its `seed` |

## Decisions and pitfalls

- **Edits are a journal, not voxel data.** The ground is procedural, so a world is its recipe and its brushes: saves are
  small, CPU queries exact, and the GPU can make any chunk again at any level.
- **Altitude, not clearance, for speed.** `Planet::eye_clearance` is a lower bound (0 anywhere below the highest possible
  mountain): right for near planes, but it made a camera crawl kilometres above lowland.
- **Depth is reversed with no far plane.** Depth 0 is infinity, which unprojects to w = 0. Build rays towards it as
  `far.xyz - far.w * eye`, and read depth through the prelude (`helio_view_depth`, `helio_is_sky`,
  `helio_depth_nearest`).
- **A level's sun has one direction**, so it is overhead at one place of a planet and low elsewhere.

## Diagnostics and tests

- `PULSAR_SCENE_STATS=1` writes `SCENE_STATS` lines to `engine.log` twice a second: altitude, eye, viewport and the chunk
  pass's line (`ChunkPass::stats_line`). `waiting` that stays above 0 with a still camera, or `coarse` near 1 while
  moving, means generation does not keep up. The fields that end in `_mib` are the memory in MiB, now and at the most since
  the world was made: `gpu_mib` in all, then the chunk pools, the per-voxel materials, the footprints, the planet's maps and
  regions, and the edits, on the graphics card and in main memory (`edit_cpu_mib`). Batch buffers and the screen's targets
  are not counted.
- The profiler shows the pass as `VoxelChunks: ...` scopes (on the GPU: generate, sun occlusion, trace, shade, denoise, foliage ground, publish).
- The editor's own renderer without a window: `cargo run --release -p voxel_plugin --example voxel_editor_harness`
  (views, flights, strokes, per-pass GPU times; its module docs list the steps).
- Performance and correctness of the picture: `examples/voxel_flight`
  ([Measuring](../feature/README.md#measuring)).

| Test (`cargo test -p voxel_plugin --test <name>`) | Checks |
|---|---|
| `voxel_block_api` | Blocks, fills, rays |
| `voxel_component_schema`, `inspector` | What the inspector shows |
| `runtime`, `sync`, `edit_files` | Worlds built and followed, edits on their grid, edits saved and read |
| `presets`, `voxel_example_levels` | A ready-made world in a level is its example |
| `picking`, `meadow_foliage`, `ground_textures`, `graph_node` | A click on the ground, ground cover, the texture pack, the render graph's node |

`voxel_component` and `voxel_editor` have unit tests of their own, and Pulsar-Native's `plugins/installed/tests/voxel_*`
play voxel worlds with every plugin linked.

## Extending

- **A terrain generator**: implement and register it in the world crate ([how](../feature/README.md#extending)), with a
  settings component registered in `component_runtime.rs` and named in the generator's info.
- **A ready-made world**: an example project with the world in its level, a `VoxelWorldPreset` for it, and a check in
  `voxel_example_levels`.
- **A tool**: a tool mode whose pointer result is a ray, like `editor/src/level_editor/sculpt/`; it acts through the
  component's methods, which append to the journal, so undo works.
