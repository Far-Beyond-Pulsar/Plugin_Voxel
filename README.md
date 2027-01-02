# Voxel Worlds

Make solid ground that players can dig and build: landscapes and whole planets made of blocks or smooth terrain.

## Getting started

1. Open the tool mode menu, which says **Level Edit**, and choose **Terrain**.
2. Under **Create Voxel Terrain**, click a world. Its sky, sun, haze and ground cover come with it.
3. Choose **Voxel Sculpt** from the tool mode menu to dig. Hold **Shift** to build.

The [voxel worlds guide](https://github.com/Far-Beyond-Pulsar/docs/blob/main/public/docs/guides/game-dev/voxel-worlds.md) goes further.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.voxel" = false
```

- For the ground textures of the ready-made worlds, a 138 MB download that the Terrain panel offers. Without it the ground has plain colours.

## What a voxel world does

- **Is solid ground for the engine**: the terrain answers `pulsar_solids` (`voxel.terrain`), caves and edits
  included, so a fluid stands on it without knowing what it is, all the way round a planet
  (`round_columns`), and a body or a character collides with
  its surface, blocks and smooth ground alike ([collisions](world/docs/collisions.md)),
  and NPCs walk on it, around its trees and rocks. It says what it is made of at each place (grass, snow, the
  planks of a wall), so steps, impacts and walls sound of it; a world's own materials do not say yet. A planet also tells its floors all the way round (`round_footing`),
  so NPCs walk round all of it.
- **Is a place to stand, all the way round**: a planet pulls toward its centre out to its reach (`pulsar_gravity`),
  so bodies, characters, cameras and particles near it take its up, and ground that moves carries what stands on it.
  A level holds any number of worlds; **Add a Planet** in the terrain's panel puts one in the sky of the first, with
  its own gravity and air.
- **Builds with slabs, stairs, panels and posts**: a block fills some of its cell's eight half cells, for rays, bodies,
  walkers and the picture alike; the Sculpt tool and scripts place them (`VoxelTerrainComponent::block_shapes`).
- **Lets fall what a dig leaves hanging**: a felled tree, an undermined ledge. The piece is a body with the weight of its
  materials, can be dug and lies where it fell when the level is saved ([falling pieces](world/docs/falling.md)).
- **Has asteroid fields**: an `AsteroidFieldComponent` is a ball or a ring of up to 50,000 floating rocks of voxels that
  turn, share a few dozen shapes, are blocks or smooth, and are dug one at a time ([free-form bodies](world/docs/bodies.md)). Physics takes in
  those near something that moves (`pulsar_solids::loose`).

## Digging in a multiplayer game

The server digs and builds, and every player sees it, whoever joins late too: a terrain's edits and an asteroid field's
are logs `pulsar_game` sends piece by piece (`component/src/online.rs`). On a player's machine `set_block`,
`fill_sphere`, `dig_rocks` and the like return an error. To let a player dig, give their character an event that runs on
the server and dig in it. The server takes that event only from the player whose character it is, at most 60 calls a
second, but what is in it is theirs to say, so check it there: how far the point is from the character, how large the
hole is, and how long ago the last one was. Block events fire on every machine; give drops on the server.

In a world in zones, which several servers share, each server digs in its terrain at once and tells the others. All of
them, and all players, put the edits in the same order, so they get the same ground, also after a server was away. A
zone's server fires block events for the edits it made itself and not for those of the others, so a drop given there is
given once. The same goes for asteroid fields and for the shapes of placed blocks. Dunes stand still in such a world,
because each server has a wind of its own.

Not built: guessing a player's own dig before the server answers (it shows after the way there and back), and sharing
rocks that physics pushed or pieces cut off a rock (each machine moves its own).

## For developers

`pulsar.voxel` ("Voxel Worlds") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/voxel`.

### What it owns

The plugin brings everything about its kind: its data and methods, the contracts other plugins read, how it is
drawn, its settings and its editor UI. The engine and Helio do not know it by name.
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains this on one page.

| Crate | Path | What |
|---|---|---|
| `voxel_plugin` | `./` | The plugin's root crate, the one place it registers everything it contributes (runtime registrations always, the editor's with `editor`) |
| `helio-voxel-data` | `api/` | Renderer-independent voxel data and SceneDB publication contract |
| `voxel_component` | `component/` | The voxel terrain components, their methods and runtime, the voxel file formats, ready-made worlds, and the plugin's Helio feature set; the plugin's root crate registers them |
| `voxel_editor` | `editor/` | The editor crate: the voxel terrain's inspector editors and the level editor's voxel tools, over the plugin's component crate |
| `helio-voxel-examples` | `examples/` | The voxel plugin's standalone hosts on Helio: Voxel Craft, Voxel Flight and Water World |
| `helio-pass-voxel-planet` | `feature/` | Destructible voxel worlds, drawn: chunk-tree residency, generation, drawing and lighting as Helio passes over helio-voxel-world |
| `helio-voxel-world` | `world/` | Destructible voxel worlds, the data: grid, terrain generators, edits, queries, planet maps and features, mirrored bit for bit by WGSL. No GPU. |

- **Root crate**: `voxel_plugin`. It is the one place the plugin submits
  its contributions (component classes, features, scene seams, settings,
  editor tools), each naming it as origin, so the plugin gate and the
  plugin catalog see all of them. The other crates submit none (only type
  attachments, such as a component's GPU mirror, stay with their types). A
  game links the root without its `editor` feature; the editor links it with.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Works with, when they are enabled**: foliage, lights and materials, through
  `helio-foliage-api`, `helio-light-api`, `helio-mats`. All optional.
  Its ready-made worlds also place a sky, a sun, fog, ground cover, post settings and water where those plugins are on.
- **Its examples and GPU tests** draw whole scenes, so they also use the plugins for most other kinds.
  The plugin itself does not need them.

### Documentation

| Page | What |
|---|---|
| [`docs/voxel-system.md`](docs/voxel-system.md) | Voxel worlds in a level: the component, edits and saving, the tools, scripting, the example worlds. Start here |
| [`feature/README.md`](feature/README.md) | The world and its renderer: data model, invariants, settings, measuring, tests, load-in times |
| [`feature/docs/chunk-octree.md`](feature/docs/chunk-octree.md) | How chunks are generated, kept, drawn and traced; [`smooth.md`](feature/docs/smooth.md): smooth ground |
| [`world/docs/`](world/docs/) | How the ground is made: [columns](world/docs/two-rate-field.md), [caves and cliffs](world/docs/volumes.md), [climate](world/docs/planet-maps.md), [rivers](world/docs/relief.md), [dunes](world/docs/dunes.md), [features](world/docs/features.md); [bodies](world/docs/bodies.md), [falling pieces](world/docs/falling.md), [collisions](world/docs/collisions.md) |

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-voxel-data -p voxel_component -p voxel_plugin -p voxel_editor -p helio-voxel-examples -p helio-pass-voxel-planet -p helio-voxel-world --tests
cargo test -p helio-voxel-data -p voxel_plugin -p voxel_component -p helio-pass-voxel-planet
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/voxel` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`docs/public/docs/engine-dev/foundations/crates.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `docs/public/docs/engine-dev/foundations/plugin-system.md` and `docs/public/docs/engine-dev/foundations/crates.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/voxel`).

### License

Mozilla Public License 2.0, as `LICENSE` states. Every crate in this
repository carries the same licence (`license = "MPL-2.0"`).
