# Planet maps: climate and worn ground

The terrain's octaves are local: each column is noise at its own point.
Nothing in them knows where the coast is, how far a place lies from the sea
or which way a continent drains. A stack's **planet maps** give it that:
baked once per world from its seed and layers, deterministic
(`src/planet_maps.rs`, `shaders/planet_maps.wgsl`).

- A `Climate` (`layers::Climate`) with `maps` bakes temperature and moisture
  over the planet; without, the climate of its `latitude_deg` holds
  everywhere (heights still cool it).
- A `Rivers` layer (`LayerKind::Rivers`) has the layers before it worn by
  their rain over the whole planet. This ground is the root of the tiles of
  [`relief.md`](relief.md), which refine it; it stays on the CPU.

Earth's preset has both. The Moon, the desert and flat worlds bake nothing.

## Layout

Maps cover the planet as six **gnomonic** cube faces (one square over a
plane), a power of two times 128 texels a side, near the climate's
`texel_km` at face centres, at most `MAX_MAP_TEXELS` (6 x 256²) in all:
larger worlds get larger texels, so a bake costs the same from the Moon's
size up. A lookup takes a domain point (any level's column, a cell's volume
point): its face is its largest component's, and its face coordinate
`u = (a . p) / (n . p)` comes from one Q30 reciprocal
(`landform::recip_q30`): no transcendental functions, the same bits on both
sides, the same map at every level and voxel size.

The program's table (`TerrainProgram::tables`, `terrain_tables`, binding 40)
is the climate: per face `(n + 2)²` words, a ring of one texel from the
neighbouring faces around each, sea-level annual mean temperature (1/128 °C,
low half) and moisture (Q16, high half), bilinear between texel centres. The
rings make the seams continuous. `LandformConstants::maps`
(`TerrainConstants::maps`) is the header (`MAP_HEADER`).

## Bake

`planet_maps::bake`, once per world: `planet_maps::maps` keeps bakes per
process and on disk, by a fingerprint of the stack's constants, map settings,
grid and the bake's own source (`planet_maps::fingerprint`; a changed bake
never loads an old file). Files go to `HELIO_PLANET_MAPS_CACHE` (empty:
none), `planet_maps::set_disk_cache`, else the user's cache directory
(`helio/planet-maps`); they are written whole and renamed, checksummed, and a
damaged or foreign file is baked again. The newest eight are kept.

1. **Heights**: the layers' height at each texel, at the level that resolves
   wavelengths of half a texel.
2. **Climate**:
   - temperature: Earth's zonal means between `equator_c` and `pole_c` by
     latitude (around `pole`; a plane's from `latitude_deg` at its origin,
     north along -Z), with a little noise;
   - moisture: the rain belts by latitude (wet tropics, dry subtropics,
     storm tracks, dry poles), times the way to the sea: marching against
     the prevailing wind (trades and polar easterlies, westerlies) to the
     first sea texel, and across the coast any way (Dijkstra); rain falls
     off with distance (`continentality_km`) and behind ground higher than
     the place (`rain_shadow_m`); noise; then the rivers add moisture to
     the ground along them.
3. **Worn ground** (`wear`): the heights are how fast the rock rises, and
   the water wears it with the same law as the tiles', on a quarter of the
   texels a side, then half, then all. The coarse grids carry rivers across
   continents, the finer ones only refine them. On these small grids every
   texel is routed exactly: a priority flood (Barnes et al. 2014) from the
   sea, a plane's edges and dry basins (local minima where little rain
   falls), then the wet area accumulated from the highest texel down.

Every quantity uses only IEEE basic operations and square roots (sines by
their series), in a fixed order: every machine bakes the same maps.

## Climate in materials and features

`terrain_climate(p, height)` (`TerrainField::climate`): the sea-level
temperature less the lapse rate at `height`, and the moisture.

- **Earthlike**: moisture under 0.18 is desert (sand, desert pavement on
  slopes), under 0.32 dry grassland, turf above, each border moved by noise
  and by valley floors, which are wetter; dry lowlands stand on banded
  sandstone in some provinces. The snowline is where the lapse rate brings
  the sea-level temperature to `snow_c` (lower toward the poles, under the
  tropics' 4 km), moved by moisture and noise, its alpine rock band under
  it.
- **Rules**: moisture and temperature ranges at the cell.
- **Features**: a spawn's temperature and moisture ranges at its ground
  (with its height wander); Earth's woods need rain, broadleaves give way
  to conifers below 7.5 °C, and the tree line is at 0.5 °C, so forests
  follow the climate and tree lines fall toward the poles.

## Costs

`planet_maps::tests::bake_costs` (`--ignored --nocapture`) prints them.
Earth's bake (393,216 texels of 50 km) takes 10 to 12 seconds on four slow
cores, more than half of it the heights, and makes a table of 1.6 MB. Later
runs load the disk cache instead of baking.
