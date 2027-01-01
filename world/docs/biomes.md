# Biomes

A terrain has an optional table of **biomes** (`TerrainLayers::biomes`, `world/src/biomes.rs`): up to 32 places in the
climate, each with its own ground materials and its own strength for each layer of the stack. A terrain without a table
is made exactly as before and writes nothing about biomes to its settings.

## Which biome a place is in

A place's **climate** here is its temperature and moisture at sea level. The temperature at the ground's own height
would depend on the shape, and the shape depends on the biome. Noise moves the climate a little (`border_noise`, bends
of `border_noise_km`), so borders do not follow the climate map's lines.

Distances are measured in climate units: the whole range of moisture is 1, and 50 °C weighs as much. The nearest biome
leads. Every biome whose distance is within a blend width of the nearest one shares the place, by how far inside the
width it is.

## Shape

`Biome::strengths` names layers by their place in the stack and gives each a strength from 0 to 4. Layers that are not
named are as authored. Where biomes share a place, their strengths are averaged over `shape_blend` (at least 0.01: a
narrower pass would be a wall). Strength scales mountains, hills, roughness, erosion, craters and plateaus, and the
share of basins and cliff terraces (at most all of it). It scales the sand supply of dunes, so "dunes only in the sand
desert" is a strength of 0 in every other biome. Warp, Continents and Rivers layers shape the whole world and ignore it.

Rivers wear the ground below them, and the planet maps' bake wears the shaped ground. The climate comes from the
ground, so a world with a table evaluates the layers twice: as authored for the climate, then as the biomes shape them
for the wear.

## Materials

A biome has at most 4 material rules, with the same conditions as the terrain's own rules. For each cell, one biome is
taken. Where several share the place within `material_blend`, each one's share is weighed by noise of its own and the
greatest wins, so the grounds mingle in patches of about `patch_m` metres with ragged edges. A blend width in climate
is often many kilometres of ground, which is why the patches are not single cells. The first rule of that biome that holds gives the material. If none holds, the terrain's own style and
rules give it, so cliffs, shores and river beds need no rule in every biome.

## Asking

`Planet::biome(p)` and the script method `biome_at(x, y, z)` give the name of the leading biome at a place, or an empty
string without a table.

## On the graphics card

The table is the last part of the terrain uniform (`BiomeTable`, `world/shaders/biomes.wgsl`): about 12 KB, so
`MAX_CONSTANT_BYTES` is 64 KiB, the uniform binding every WebGPU-class device takes. All of it is integer arithmetic,
mirrored bit for bit (`biomes_are_bit_identical_to_cpu`). Coarse levels widen their height bounds by how far the
strengths can pass within a cell.

The preset `biomes` (`TerrainLayers::many_biomes`) is a sample planet of 20 biomes.

Painting biomes by hand is not supported.
