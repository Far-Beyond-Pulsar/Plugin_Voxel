# Dunes

`LayerKind::Dunes` heaps loose sand, or snow, into dunes on the gentle ground
of a world: a long windward side, a sharp crest, a slip face at the angle of
repose. They are part of the ground itself. It is walked on, dug, cast against
and drawn at every distance like the rest of it, as blocks or smooth. What
lies loose on top and takes footprints is another plugin's
(`plugins/vendor/loose_ground`), at most a metre deep.

Code: `src/dunes.rs`, mirrored to the bit by `shaders/dunes.wgsl`; the layer is
compiled in `src/layers.rs` and run in `src/landform.rs`.

## Requirements

- An infinite world or a planet of 6371 km: no state per dune, the same ground
  for every player, server and level of detail.
- Crests wander, join and end. No grid shows, whatever the wind's bearing.
- The wind can move them (below) without moving the regions they lie in, the
  ground under them or anything else.
- A world without dunes pays nothing, and a planet's columns outside its
  deserts pay one region mask.

## How others do it

- **Baked height maps** (most open-world games; tools such as Houdini and
  World Machine): any shape an artist wants, for a few kilometres. They hold
  still, and a planet does not fit.
- **Sand simulation** (Werner 1995, slabs that hop downwind and avalanche;
  *Desertscape Simulation*, Paris et al. 2019): the real thing, with barchans
  and star dunes, over a grid that holds the sand of every place. It has a
  state, so a place nobody has been to has to be simulated from the start, and
  neighbouring places depend on each other.
- **Noise** (ridged or warped sines): free of state, but its waves are straight
  or its crests lie anywhere, and its two sides are alike.
- **Phasor noise** (Tricard et al. 2019): the sum of waves with a phase each,
  whose own phase is then given any profile. Made for textures.

Dunes here are the last one, made a height field: waves on the corners of a
lattice, two to a spacing, each with its own phase, its bearing within 14
degrees of the wind's and its length within a fifth. The sum's *phase* gives
the place between two crests, and the profile (`profile`) is drawn once over
it, so crests stay sharp. The sum's *length* is how well the corners agree;
where they do not a crest ends and the dune is low, which gives the joins and
ends of a real field. It costs one erosion octave.

## Sand

How much sand lies about (`supply`) decides how high dunes stand and whether
they touch: a full field is a sea of them, a thin one is single dunes on bare
ground. It falls with

- the layer's region mask (`region_km`, `coverage`, the mountains' mask),
- the slope of the coarser ground: whole up to 0.15, none past 0.35,
- the climate's moisture at `ratio3`, so an Earth's dunes lie in its deserts.

A field lowers the ground by its dunes' mean height, so a level too coarse for
the waves shows the same height; it still knows where the sand is. The gullies
and bumps finer than the dunes fade under a metre of sand to an eighth. The
smaller dunes an eighth as long that ride on the large ones are the same
function again, and lie only on sand.

A column under 25 cm of sand or more has the surface word `DUNE_SAND`. The
Earthlike style makes it sand; a rule asks for it with `dunes: Only`.

## The wind

The wind of a layer has one bearing, counted from east (on a planet, about its
climate's pole; on a plane east is +X and north -Z). Every corner's phase turns
by the same `drift`, a share of a wave: all crests go downwind by it and are
back where they were after one. Regions, sand and bare ground stay.
`LandformConstants::materials[3]` holds it. Smaller dunes go twice as fast, over
the large ones.

### Storms move them

The terrain component keeps how far they came (`dunes_moved`, metres). It is
state of the level like its edits: saved, and told to the players of a server,
where alone it goes on. Twice a second the component asks for the wind where
somebody is among the dunes (`component/src/dunes.rs`: the streaming sources,
`pulsar_air`), and turns it into a speed: none under 6 m/s, then with the
wind's cube, `dune_speed` metres a minute at 20 m/s. Wind across the dunes does
nothing, wind against them moves them back, and wet sand stays; below freezing
it is snow, and dry. Where nobody is among dunes nothing moves and nothing
costs anything.

A level sees the drift in whole cells of its own (`dunes::carried`), so what is
generated depends on the drift and the level alone, on the GPU as on the CPU,
and a level twice as coarse changes half as often.

| Who follows | How | Cost |
|---|---|---|
| The world (`Planet::set_drift`) | A copy of the field with another constant; caches of heights go, those of caves stay | 0.04 ms on the terrain's builder thread |
| What bodies stand on (`queries::Reach::dunes`) | Bricks that hold the ground of either world, where dunes may lie, are sampled again and swapped at once | 44 ms on a worker for 150 bricks around one body |
| The picture (`feature/src/chunks/blown.rs`) | The drawn footprints of the levels that moved wait in a queue, nearest first, and are made again with what a frame's generation budget leaves after edits and new ground. Each shows its old chunk until then | About two footprints for each of the finest level's a step |
| Caves | Dug by the ground without waves (`TerrainField::still`), and none opens under dunes, so they stay as they are | None |

At 2 m a minute a step of a 10 cm cell comes every three seconds.

*How others do it.* Games that show moving dunes scroll a height map in the
material, which nothing stands on, or play a baked sequence. Simulations move
slabs of a grid that has to be kept everywhere. Here the ground itself moves,
with what is dug in it, at the price of the ground near the eye made again
now and then, and a place nobody has visited needs no history.

## Limits

- One Dunes layer a world, one bearing a layer: no star dunes, which need winds
  from several sides.
- Lengths are powers of two times 12.5 mm (102 m, 51 m, 205 m, ...), as every
  octave's.
- One drift a world: a storm at one player moves the dunes of all of it.
- Each step has whoever keeps the ground's shape read all of it that is near
  them again (physics, loose ground), not only where dunes lie.
- What a level places on dunes (objects, plants of the foliage plugin) stays
  where it was put while the sand goes by. Bodies follow the ground.
- What was dug stays where it was dug: a hole does not fill up, it is cut out of
  whatever dune comes over it.
- Slip faces are up to half as steep again where a crest bends sharply.
