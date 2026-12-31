//! Pluggable terrain generation.
//!
//! A [`TerrainGenerator`] turns a seed and its settings (JSON) into a
//! [`TerrainField`] for one world grid: the surface height and ground
//! material of every column. The field is evaluated twice, identically: on
//! the CPU for collision, ray casts, edits and gameplay queries, and by its
//! WGSL [`TerrainProgram`] on the GPU for streaming and rendering. Worlds
//! name their generator in a [`TerrainSource`]; generators register once
//! per process with [`register`], and [`generators`] lists them for editor
//! pickers.
//!
//! # Writing a generator
//!
//! The WGSL program defines its constants, its materials and a two-rate
//! column (`docs/two-rate-field.md`): its largest octaves evaluated at
//! nodes, the columns of a level whose indices are multiples of 16 on their
//! face, and blended. A column reads the bilinear blend of its four nodes'
//! words through the engine's `generation_node_word(slot)`,
//! `floor(sum w_c v_c / 256)` with weights `(16 - di)(16 - dj)`,
//! `di (16 - dj)`, `(16 - di) dj`, `di dj`, the high and low bytes of each
//! word summed apart (so every word blends exactly, wrapping). Generation
//! evaluates each tile's nodes once; a program without large octaves says
//! `terrain_has_nodes` false.
//!
//! ```wgsl
//! struct TerrainConstants { /* the bytes of TerrainProgram::constants */ }
//! fn ground_material(p: vec3<i32>, surface: u32, top_height: i32, depth: i32, slope: i32, layer: i32) -> u32
//! const TERRAIN_NODE_WORDS: u32 = /* words a node carries, at least 1 */;
//! fn terrain_has_nodes(level: u32) -> bool
//! fn terrain_node(p: vec3<i32>, level: u32) // a node at domain point p
//! fn terrain_node_word(slot: u32) -> i32 // of the node just evaluated
//! // (height, surface word); `display`: the program's coarse display
//! // variant, if it has one (may be ignored).
//! fn terrain_column_nodes(p: vec3<i32>, level: u32, display: bool) -> vec2<i32>
//! ```
//!
//! The engine has the column's nodes ready when `terrain_has_nodes`. The
//! surface word (8 bits, stored with each column cell) is whatever the
//! materials need besides height (biome, sediment, crater age), so shading
//! never runs the generator per pixel. It comes with the height
//! (`terrain_column_nodes(..).y`): nothing reads it apart.
//!
//! Its CPU field must blend the same way ([`TerrainField::height`] is by
//! [`Column`] for this).
//!
//! Volumetric shapes (caves, overhangs, ledges) are the engine's volume
//! layer over the field (`crate::volumes`, `docs/volumes.md`): a field
//! supplies its settings ([`TerrainField::volumes`]) and may gate cave
//! networks by its own inputs (planet maps, rock type) at a network's hub,
//! from the hub's reference column's surface word and height:
//!
//! ```wgsl
//! fn terrain_cave_gate(surface: u32, height: i32) -> i32 // Q8, 0..=256 (default 256)
//! ```
//!
//! The program reads its constants from the `terrain` uniform and its
//! tables (data too large for a uniform: a world's planet maps,
//! [`crate::planet_maps`]) from `terrain_tables` (a read-only storage
//! buffer of `vec4<u32>`, [`TerrainProgram::tables`]). It may call the
//! integer noise library (`shaders/noise.wgsl`, mirrored in
//! [`crate::noise`]) and the material ids (`M_*`, see [`material`]).
//!
//! A program with a climate defines
//!
//! ```wgsl
//! fn terrain_climate(p: vec3<i32>, height: i32) -> vec2<i32>
//! ```
//!
//! the temperature (1/128 °C) and moisture (Q16, 0 dry to 65535 wet) at
//! domain point `p` and height `height` (mm), as [`TerrainField::climate`]:
//! features grow by it (a spawn's climate ranges). Without it the climate is
//! 15 °C and half wet everywhere. A program with a drainage
//! (rivers: what caves near water or materials of wet ground read) defines
//!
//! ```wgsl
//! fn terrain_drainage(p: vec3<i32>, level: u32) -> vec4<i32> // (water, flags, stream distance, bed)
//! ```
//!
//! as [`TerrainField::drainage`].
//! Heights are integer [`HEIGHT_ONE`] units (millimetres) above the datum;
//! `p` is the column centre in domain units ([`crate::grid::DOMAIN_UNIT`],
//! 1.25 cm) on the sphere of the planet's radius (a plane: its horizontal
//! position), independent of the world's voxel size, and `level` the
//! column's footprint, `2^level`
//! reference cells wide, so a field can omit detail finer than it. The CPU
//! and GPU functions must return equal values for every input:
//! `helio_pass_voxel_planet::engine::verify_field` compares them, and [`check_field`] checks
//! the declared bounds against sampled columns.
use crate::grid::{Grid, PLANE_FACE};
use crate::planet::Planet;
use crate::volumes::VolumeLayer;
use glam::IVec3;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

/// Heights are integer millimetres above the datum (sea level).
pub const HEIGHT_ONE: i32 = 1000;
/// Climate of a field without one: 15 °C (1/128 °C), half wet (Q16).
pub const DEFAULT_CLIMATE: [i32; 2] = [15 * 128, 32_768];
/// Largest `TerrainConstants` uniform a program may declare: the uniform
/// binding every WebGPU-class device takes.
pub const MAX_CONSTANT_BYTES: usize = 65_536;

/// Engine material ids (`M_*` in WGSL). A ground material may carry
/// [`material::SPECK`].
pub mod material {
    pub const AIR: u32 = 0;
    pub const GRASS: u32 = 1;
    pub const DIRT: u32 = 2;
    pub const STONE: u32 = 3;
    pub const SAND: u32 = 4;
    pub const SNOW: u32 = 5;
    pub const WATER: u32 = 6;
    pub const GRAVEL: u32 = 7;
    pub const SANDSTONE: u32 = 8;
    pub const DARK_STONE: u32 = 9;
    pub const WOOD: u32 = 10;
    pub const LEAVES: u32 = 11;
    pub const CLAY: u32 = 12;
    pub const BRICK: u32 = 13;
    pub const PLANKS: u32 = 14;
    pub const COBBLE: u32 = 15;
    /// Lunar ground: fine regolith, dark mare plains, bright fresh ejecta,
    /// boulders, and the basalt and anorthosite bedrock under them.
    pub const REGOLITH: u32 = 16;
    pub const MARE: u32 = 17;
    pub const EJECTA: u32 = 18;
    pub const BOULDER: u32 = 19;
    pub const BASALT: u32 = 20;
    pub const ANORTHOSITE: u32 = 21;
    /// What the preset features grow: conifer needles, birch bark, dry
    /// shrubs' grey-green leaves and grey wood.
    pub const NEEDLES: u32 = 22;
    pub const BIRCH_BARK: u32 = 23;
    pub const SAGE: u32 = 24;
    pub const DRY_WOOD: u32 = 25;
    /// The turf of dry lands: steppe, savanna, prairie.
    pub const DRY_GRASS: u32 = 26;
    /// Glacier ice, and molten rock, which glows.
    pub const ICE: u32 = 27;
    pub const LAVA: u32 = 28;
    /// Built-in ids, air included (every terrain program shares them, so a
    /// painted material means the same on any world). A world's own
    /// materials take the ids from here to [`super::MATERIALS`].
    pub const COUNT: u32 = 29;
    /// Flag on a ground material: a single-voxel fleck of a surface (mud
    /// in a meadow) that blends into grass once its cell is about a pixel
    /// wide instead of tinting the distant ground.
    pub const SPECK: u32 = 0x100;
    /// Bits of the material id.
    pub const ID: u32 = 0xff;

    /// Names of the solid materials, in id order after air.
    pub const NAMES: [&str; COUNT as usize - 1] = [
        "Grass",
        "Dirt",
        "Stone",
        "Sand",
        "Snow",
        "Water",
        "Gravel",
        "Sandstone",
        "DarkStone",
        "Wood",
        "Leaves",
        "Clay",
        "Brick",
        "Planks",
        "Cobble",
        "Regolith",
        "Mare",
        "Ejecta",
        "Boulder",
        "Basalt",
        "Anorthosite",
        "Needles",
        "BirchBark",
        "Sage",
        "DryWood",
        "DryGrass",
        "Ice",
        "Lava",
    ];

    /// Whether `id` is a solid material's: a built-in one's or one a world
    /// may add.
    pub fn is_solid(id: u32) -> bool {
        id != AIR && (id as usize) < super::MATERIALS
    }

    /// What settings call material `id` ([`from_name`] reads it back): a
    /// built-in one by its name, a world's own by its number, which stays
    /// when the material is renamed.
    pub fn reference(id: u32) -> String {
        match (id as usize).checked_sub(1).and_then(|i| NAMES.get(i)) {
            Some(name) => (*name).to_owned(),
            None => id.to_string(),
        }
    }

    /// The material id settings name: a name in [`NAMES`] (ignoring case
    /// and `_`), or the number of any solid material.
    pub fn from_name(name: &str) -> Option<u32> {
        if let Ok(id) = name.trim().parse::<u32>() {
            return is_solid(id).then_some(id);
        }
        let key: String = name
            .chars()
            .filter(|c| *c != '_')
            .collect::<String>()
            .to_ascii_lowercase();
        NAMES
            .iter()
            .position(|n| n.to_ascii_lowercase() == key)
            .map(|i| i as u32 + 1)
    }
}

/// The GPU half of a [`TerrainField`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainProgram {
    /// Identity of `wgsl`: equal keys must mean equal source. Pipelines are
    /// compiled once per key, so a settings change that only changes
    /// `constants` never recompiles shaders.
    pub key: Cow<'static, str>,
    /// Defines `TerrainConstants`, `ground_material` and the two-rate column
    /// (see the module doc).
    pub wgsl: Cow<'static, str>,
    /// Bytes of the `TerrainConstants` uniform (WGSL uniform layout, at
    /// most [`MAX_CONSTANT_BYTES`]).
    pub constants: Vec<u8>,
    /// Words of the `terrain_tables` storage buffer (may be empty), shared
    /// by every program of the world.
    pub tables: Arc<[u32]>,
    /// Data the program reads by region, made on demand (`terrain_regions`;
    /// `None`: it reads none).
    pub regions: Option<Regions>,
}

/// Data a terrain program reads by region, too large to bake whole (a
/// planet's worn ground, [`crate::relief`]): fixed-size word blocks keyed by
/// two words, which the field makes on the CPU and the engine keeps
/// resident on the GPU wherever it evaluates the program
/// (`terrain_regions`, binding 41).
///
/// The program finds a region with `terrain_region(key: vec2<u32>) -> i32`
/// (its slot, -1 when not resident) and reads its words with
/// `terrain_region_word(slot: u32, i: u32) -> u32`. The engine keeps every
/// region [`TerrainRegions::keys`] names for a footprint resident while it
/// generates it, so a program reading only those reads what its CPU field
/// reads.
pub trait TerrainRegions: Send + Sync {
    /// Words of every region.
    fn words(&self) -> usize;
    /// Equal for sources that make the same regions (programs compare by
    /// it).
    fn identity(&self) -> u64;
    /// The regions the field reads at the columns `[i0, i1] x [j0, j1]` of
    /// `face` at grid level `level` of `grid` (and a margin around them of
    /// at least the program's reach at that level), appended to `out`.
    fn keys(
        &self,
        grid: &Grid,
        face: u8,
        level: u32,
        i: [i32; 2],
        j: [i32; 2],
        out: &mut Vec<[u32; 2]>,
    );
    /// The words of region `key` into `out` (`words()` of them).
    fn region(&self, key: [u32; 2], out: &mut [u32]);
}

/// A program's [`TerrainRegions`] (programs compare equal when they share
/// the same source).
#[derive(Clone)]
pub struct Regions(pub Arc<dyn TerrainRegions>);

impl std::fmt::Debug for Regions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Regions({} words)", self.0.words())
    }
}

impl PartialEq for Regions {
    fn eq(&self, other: &Self) -> bool {
        self.0.identity() == other.0.identity()
    }
}

impl Eq for Regions {}

/// A column of the world grid: its face, cell indices and level (grid
/// levels; its footprint is `2^(level + level_offset)` reference cells).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Column {
    pub face: u8,
    pub i: i32,
    pub j: i32,
    pub level: u32,
}

impl Column {
    /// The `wide` by `wide` columns from this one on, along `i` first.
    pub fn square(self, wide: i32) -> impl Iterator<Item = Self> {
        (0..wide).flat_map(move |j| {
            (0..wide).map(move |i| Self {
                i: self.i + i,
                j: self.j + j,
                ..self
            })
        })
    }
}

/// Surface height and ground material of every column of one world grid.
pub trait TerrainField: Send + Sync + 'static {
    /// Surface height ([`HEIGHT_ONE`] units above the datum) of `column`.
    /// A field may share work between neighbouring columns of a level
    /// (the two-rate field's nodes): it is a column's, not a point's.
    fn height(&self, column: Column) -> i32;
    /// Adds [`Self::height`] of each column of [`Column::square`]: a field that
    /// shares work between neighbours answers many at a fraction of their cost.
    fn heights(&self, first: Column, wide: i32, out: &mut Vec<i32>) {
        out.extend(first.square(wide).map(|column| self.height(column)));
    }

    /// The height and the surface word of `column` for a map of the land, near
    /// to what the ground there is close by: a coarse column's own height may
    /// be tens of metres off, for the valleys it has no room for.
    fn on_map(&self, column: Column) -> (i32, u32) {
        let height = self.height(column);
        (height, self.surface(column, height))
    }
    /// Whether [`Self::height`] of `column` answers at once. False where the
    /// field first has to make something that takes a frame or more (the
    /// tile of worn ground a column lies on, [`crate::relief`]): who must not
    /// wait takes a coarser level, and has a worker ask for this one.
    fn is_made(&self, _column: Column) -> bool {
        true
    }
    /// A height at least `column`'s, cheaper where the field can leave out
    /// terms that only lower it (a landform's streams): what bounds want
    /// without the exact surface.
    fn height_bound(&self, column: Column) -> i32 {
        self.height(column)
    }
    /// Material of a solid ground cell: `surface` is its column cell's
    /// surface word ([`Self::surface`]), `top_height` its column's top
    /// ([`HEIGHT_ONE`] units, a whole number of voxel layers), `depth` the
    /// cells below the column top (0 is the exposed top cell), `slope` the
    /// ground slope in eighths of a cell per cell (`Planet::material_slope`),
    /// and `layer` the cell's layer index (0 is the layer just above the
    /// datum); `p` is the cell's volume point.
    fn ground_material(
        &self,
        p: IVec3,
        surface: u32,
        top_height: i32,
        depth: i32,
        slope: i32,
        layer: i32,
    ) -> u32;
    /// Surface word (8 bits) of `column`, whose height is `height`
    /// (`terrain_column_nodes(..).y` in WGSL, stored per column cell at generation):
    /// inputs of the materials besides height. 0 when the program has none.
    fn surface(&self, _column: Column, _height: i32) -> u32 {
        0
    }
    /// The name of the biome that leads at `p` (none: the terrain has no
    /// biomes).
    fn biome(&self, _p: IVec3) -> Option<&str> {
        None
    }

    /// Climate at domain point `p` and height `height` (mm): temperature in
    /// 1/128 °C and moisture in Q16 (`terrain_climate` in WGSL; 15 °C and
    /// half wet without one).
    fn climate(&self, _p: IVec3, _height: i32) -> (i32, i32) {
        (DEFAULT_CLIMATE[0], DEFAULT_CLIMATE[1])
    }
    /// The drainage at domain point `p` for a column of reference level
    /// `level` (`terrain_drainage` in WGSL;
    /// [`crate::relief::Relief::drainage`]): the water draining through it
    /// (half powers of two of a river source's, 0: less), its flags
    /// ([`crate::relief::DRAINS_OCEAN`], [`crate::relief::DRAINS_RIVER`]),
    /// the nearest stream's distance (domain units, `i32::MAX`: none
    /// near) and its bed (mm).
    fn drainage(&self, _p: IVec3, _level: u32) -> [i32; 4] {
        [0, 0, i32::MAX, 0]
    }
    /// Lowest and highest height any column can have at any level.
    fn height_range(&self) -> (i32, i32);
    /// Per grid level `L >= 1`: how many level-`L` cells the top of any
    /// finer column inside a level-`L` column may rise above that column's
    /// own top, plus two. Coarse levels bound the terrain with this, so it
    /// must be conservative; [`check_field`] samples it.
    fn bound_margins(&self) -> [i32; 24];
    /// The terrain's volumetric shapes (caves, cliff shapes), compiled for
    /// this field's grid (`docs/volumes.md`).
    fn volumes(&self) -> Option<&VolumeLayer> {
        None
    }
    /// Share (Q8, 0 to 256) of cave networks allowed at a network's hub,
    /// by its reference column's surface word and height
    /// (`terrain_cave_gate` in WGSL).
    fn cave_gate(&self, _surface: u32, _height: i32) -> i32 {
        256
    }
    /// [`Self::height`] and [`Self::surface`] of `column` as caves are dug by
    /// them: without what moves over the ground (`terrain_still` in WGSL).
    fn still(&self, column: Column) -> (i32, u32) {
        let height = self.height(column);
        (height, self.surface(column, height))
    }
    /// How far the wind has carried its dunes ([`crate::dunes::carry`]).
    fn carry(&self) -> i32 {
        0
    }
    /// Where [`Self::carry`] lies in the program's constants (bytes). None
    /// without dunes.
    fn carry_at(&self) -> Option<u64> {
        None
    }
    /// The field with its dunes carried `drift` 65536ths of a wave
    /// ([`Self::dune_wave`]) from where they first lay. None without dunes.
    fn carried(&self, _drift: u32) -> Option<Arc<dyn TerrainField>> {
        None
    }
    /// Metres from one of its largest dunes to the next (0: it has none).
    fn dune_wave(&self) -> f64 {
        0.0
    }
    /// The way the wind that heaped its dunes goes at domain point `p`.
    fn dune_wind(&self, _p: IVec3) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    /// Whether dunes may lie at domain point `p`: false is certain.
    fn has_dunes(&self, _p: IVec3) -> bool {
        false
    }
    /// Whether a ground stamp keeps spawns off domain point `p`
    /// (`stamps_keep_off` in WGSL; [`crate::ground_stamps`]).
    fn keeps_spawns_off(&self, _p: IVec3) -> bool {
        false
    }
    /// The generator's own material table and detail (the renderer's
    /// appearance unless the world overrides it).
    fn appearance(&self) -> TerrainAppearance {
        TerrainAppearance::default()
    }
    fn program(&self) -> TerrainProgram;
}

/// How one terrain material looks. Shading knows materials only through
/// these properties (no material is special), so any generator can define
/// its own: regolith and basalt on a moon, coloured sands elsewhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialAppearance {
    /// sRGB colour in [0, 1] and perceptual roughness.
    pub colour: [f32; 4],
    /// Metallicity in [0, 1] (0: dielectric, 1: conductor).
    pub metallic: f32,
    /// Dry, middle and lush world-space patch colours (sRGB), when the
    /// material varies by patches (turf).
    pub patches: Option<[[f32; 3]; 3]>,
    /// The light on one side of a cell of this material that leaves the
    /// other, a multiple of its colour (foliage lets some through; 0:
    /// opaque), kept up to `helio_mats::TRANSMISSION_MAX`. Such a material
    /// is two-sided foliage: the sun from behind lights it through itself
    /// and the cells past it, and global illumination lights the shade
    /// under canopies with it.
    pub transmission: f32,
    /// Light the material gives off: its colour times this (scene-linear;
    /// 0: none). It glows, and global illumination lights its
    /// surroundings with it.
    pub emission: f32,
}

impl Default for MaterialAppearance {
    fn default() -> Self {
        Self {
            colour: [1.0, 0.0, 1.0, 0.9],
            metallic: 0.0,
            patches: None,
            transmission: 0.0,
            emission: 0.0,
        }
    }
}

/// Material slots of a world's appearance table (ids 0..MATERIALS; the
/// built-in ones are [`material::NAMES`], the rest a world's own). Seven
/// bits: what a drawn hit keeps of its material (`store_hit`,
/// chunk_draw.wgsl).
pub const MATERIALS: usize = 128;

/// Art controls, independent of occupancy, terrain recipes and edit journals.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainAppearance {
    /// Per material id, [`MATERIALS`] of them (see [`MaterialAppearance`]).
    pub materials: Box<[MaterialAppearance; MATERIALS]>,
    /// Patch contrast, voxel pigment contrast, edge darkening, step
    /// softness (share of the slope's normal in natural voxel steps' light).
    pub detail: [f32; 4],
}

impl Default for TerrainAppearance {
    /// The built-in generators' materials (`terrain::material`).
    fn default() -> Self {
        use crate::terrain::material::*;
        // Air and unused slots are magenta (a missing material shows).
        let colours: [[u8; 3]; COUNT as usize] = [
            [200, 0, 200],
            [106, 126, 68],
            [128, 96, 66],
            [133, 139, 142],
            [203, 188, 151],
            [217, 228, 236],
            [28, 72, 92],
            [116, 111, 102],
            [185, 142, 104],
            [82, 88, 95],
            [101, 75, 53],
            [59, 102, 52],
            [155, 113, 89],
            [148, 77, 63],
            [158, 119, 79],
            [121, 126, 130],
            [142, 140, 135],
            [84, 84, 86],
            [196, 194, 188],
            [112, 110, 106],
            [58, 59, 63],
            [168, 166, 158],
            [42, 68, 48],
            [212, 208, 196],
            [146, 150, 116],
            [110, 94, 78],
            [158, 143, 90],
            [164, 200, 216],
            [255, 104, 30],
        ];
        let roughness = [
            0.9, 0.94, 0.96, 0.84, 0.93, 0.78, 0.35, 0.9, 0.88, 0.82, 0.97, 0.94, 0.92, 0.86, 0.86,
            0.85, 0.95, 0.95, 0.93, 0.85, 0.8, 0.85, 0.9, 0.8, 0.92, 0.9, 0.94, 0.4, 0.8,
        ];
        let unit = |c: [u8; 3]| c.map(|v| f32::from(v) / 255.0);
        let mut materials: Box<[MaterialAppearance; MATERIALS]> =
            Box::new(std::array::from_fn(|i| match colours.get(i) {
                Some(&c) => {
                    let [r, g, b] = unit(c);
                    MaterialAppearance {
                        colour: [r, g, b, roughness[i]],
                        ..Default::default()
                    }
                }
                None => MaterialAppearance::default(),
            }));
        let turf = &mut materials[GRASS as usize];
        turf.patches = Some([
            unit([160, 150, 96]),
            unit([106, 126, 68]),
            unit([62, 98, 56]),
        ]);
        let dry = &mut materials[DRY_GRASS as usize];
        dry.patches = Some([
            unit([184, 166, 112]),
            unit([158, 143, 90]),
            unit([118, 122, 70]),
        ]);
        // Ice is white where it is weathered and blue where it is dense.
        materials[ICE as usize].patches = Some([
            unit([196, 216, 224]),
            unit([164, 200, 216]),
            unit([120, 172, 200]),
        ]);
        materials[LAVA as usize].emission = 5.0;
        // Weathered and fresh stone: lichen-warm, the rock's grey, darker.
        materials[STONE as usize].patches = Some([
            unit([160, 157, 149]),
            unit([133, 139, 142]),
            unit([98, 104, 110]),
        ]);
        // Dark stone lies in patches among stone: a shade darker.
        materials[DARK_STONE as usize].patches = Some([
            unit([140, 138, 131]),
            unit([110, 115, 119]),
            unit([82, 87, 94]),
        ]);
        // Lunar ground varies in maturity (fresh is brighter).
        materials[REGOLITH as usize].patches = Some([
            unit([158, 156, 150]),
            unit([142, 140, 135]),
            unit([118, 117, 113]),
        ]);
        materials[MARE as usize].patches =
            Some([unit([98, 98, 99]), unit([84, 84, 86]), unit([68, 68, 71])]);
        materials[BOULDER as usize].patches = Some([
            unit([130, 128, 123]),
            unit([112, 110, 106]),
            unit([90, 89, 86]),
        ]);
        // Leaves vary by patches over the land as the turf does, and a cell
        // of them (a cluster with gaps) passes part of the light on it.
        for (leaves, transmission, patches) in [
            (LEAVES, 0.65, [[86, 112, 50], [59, 102, 52], [40, 80, 40]]),
            (NEEDLES, 0.5, [[62, 84, 54], [42, 68, 48], [30, 54, 42]]),
            (
                SAGE,
                0.4,
                [[170, 164, 124], [146, 150, 116], [116, 126, 96]],
            ),
        ] {
            let leaves = &mut materials[leaves as usize];
            leaves.transmission = transmission;
            leaves.patches = Some(patches.map(unit));
        }
        // Natural steps are lit mostly by the slope they stand for (step
        // softness 0.75): lit by their own faces, every 10 cm step of a
        // gentle slope showed its riser and the shadow it casts as a dark
        // contour line ("sound waves" over meadows). Edges and corner
        // occlusion still draw the voxels.
        Self {
            materials,
            detail: [0.3, 0.4, 0.08, 0.75],
        }
    }
}

/// What a generator is, for registration and editor pickers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratorInfo {
    /// Stable id stored in worlds, e.g. `helio.terrain`.
    pub id: String,
    /// Output version: a change that alters any generated column is a new
    /// version, so saved worlds keep the terrain they were edited against.
    pub version: u32,
    pub name: String,
    pub description: String,
    /// Engine class name of the component that holds this generator's
    /// settings, if it has one; its serialized form is the settings JSON.
    pub settings_component: Option<String>,
}

pub trait TerrainGenerator: Send + Sync + 'static {
    fn info(&self) -> GeneratorInfo;
    /// The field of `grid` for `seed` and `settings` (JSON; empty means
    /// the generator's defaults).
    fn build(
        &self,
        grid: &Grid,
        seed: u64,
        settings: &str,
    ) -> Result<Arc<dyn TerrainField>, String>;
}

/// The generator a world uses: its id, version, seed and settings.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct TerrainSource {
    pub generator: String,
    /// Generator output version; 0 accepts the registered version, which
    /// `Planet::recipe` then names.
    pub version: u32,
    pub seed: u64,
    /// Generator settings (JSON); empty means its defaults.
    pub settings: String,
}

impl Default for TerrainSource {
    fn default() -> Self {
        Self {
            generator: crate::layers::ID.into(),
            version: 0,
            seed: 7,
            settings: String::new(),
        }
    }
}

type Registry = RwLock<BTreeMap<String, Arc<dyn TerrainGenerator>>>;

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut map: BTreeMap<String, Arc<dyn TerrainGenerator>> = BTreeMap::new();
        {
            let generator = Arc::new(crate::layers::LayersGenerator) as Arc<dyn TerrainGenerator>;
            map.insert(generator.info().id, generator);
        }
        RwLock::new(map)
    })
}

/// Make a generator available to every world in this process.
pub fn register(generator: Arc<dyn TerrainGenerator>) -> Result<(), String> {
    let info = generator.info();
    if info.id.is_empty() || info.version == 0 {
        return Err("a terrain generator needs an id and a nonzero version".into());
    }
    let mut map = registry()
        .write()
        .map_err(|_| "terrain registry poisoned")?;
    if map.contains_key(&info.id) {
        return Err(format!(
            "terrain generator {} is already registered",
            info.id
        ));
    }
    map.insert(info.id, generator);
    Ok(())
}

/// The generator registered as `id`, if it has `version` (0 accepts the
/// registered version). One version of each generator is registered.
pub fn find(id: &str, version: u32) -> Option<Arc<dyn TerrainGenerator>> {
    let generator = registry().read().ok()?.get(id).cloned()?;
    (version == 0 || generator.info().version == version).then_some(generator)
}

/// Every registered generator, by name.
pub fn generators() -> Vec<GeneratorInfo> {
    let mut list: Vec<_> = registry()
        .read()
        .map(|map| map.values().map(|g| g.info()).collect())
        .unwrap_or_default();
    list.sort_by(|a, b| a.name.cmp(&b.name));
    list
}

/// Build the field of `source` for `grid`.
pub fn build(source: &TerrainSource, grid: &Grid) -> Result<Arc<dyn TerrainField>, String> {
    let generator = find(&source.generator, source.version).ok_or_else(|| {
        format!(
            "unknown terrain generator {} v{}",
            source.generator, source.version
        )
    })?;
    let field = generator.build(grid, source.seed, &source.settings)?;
    let (lo, hi) = field.height_range();
    let program = field.program();
    if lo > hi || program.constants.len() > MAX_CONSTANT_BYTES || program.key.is_empty() {
        return Err(format!(
            "terrain generator {} built an invalid field",
            source.generator
        ));
    }
    Ok(field)
}

/// First air layer above a column of `height` at `level` (level cells): the
/// cells under it whose tops it reaches (blocks), or the samples it lies
/// over.
#[inline]
pub fn top_cells(grid: &Grid, height: i32, level: u32) -> i32 {
    let layer = grid.layer_mm() as i32;
    if grid.is_smooth() {
        return ((height - 1).div_euclid(layer) >> level) + 1;
    }
    height.div_euclid(layer) >> level
}

/// Heightfield terrain kind at a level cell before edits: 0 air, 1 solid.
#[inline]
pub fn terrain_kind(top: i32, k: i32) -> u32 {
    u32::from(k < top)
}

/// Random finest columns around a few random places. Ground computed in tiles
/// costs a column its tiles, so a check of a whole planet asks for many
/// columns at each place instead of one, and leaves a place before it goes to
/// the next. Every fourth place lies on an edge of its face.
pub struct Spots {
    rng: u64,
    cells: i32,
    reach: f64,
    places: Vec<(u8, i32, i32)>,
    /// Columns given, and how many each place gives.
    given: usize,
    each: usize,
}

/// How far (m) a column of [`Spots`] lies from its place at most.
const SPOT_M: f64 = 1_500.0;

impl Spots {
    /// `columns` columns around `places` places.
    pub fn new(grid: &Grid, places: usize, columns: usize, seed: u64) -> Self {
        let mut s = Self {
            rng: seed | 1,
            cells: grid.cells(),
            reach: SPOT_M * 1000.0 / f64::from(grid.layer_mm() as i32),
            places: Vec::new(),
            given: 0,
            each: columns.div_ceil(places.max(1)).max(1),
        };
        s.places = (0..places)
            .map(|n| {
                let face = if grid.is_plane() {
                    PLANE_FACE
                } else {
                    (s.next() % 6) as u8
                };
                let (i, j) = (s.below(s.cells), s.below(s.cells));
                match n % 8 {
                    3 => (face, 0, j),
                    7 => (face, i, s.cells - 1),
                    _ => (face, i, j),
                }
            })
            .collect();
        s
    }

    /// A random number.
    #[expect(
        clippy::should_implement_trait,
        reason = "it never ends, so it is no iterator"
    )]
    pub fn next(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    /// A random number in `0..n`.
    pub fn below(&mut self, n: i32) -> i32 {
        (self.next() % n.max(1) as u64) as i32
    }

    /// `(face, i, j)` of a random finest column, near and far of its place
    /// alike.
    pub fn column(&mut self) -> (u8, i32, i32) {
        let n = (self.given / self.each) % self.places.len();
        self.given += 1;
        let (face, i, j) = self.places[n];
        let most = self.cells - 1;
        let mut off = |c: i32| {
            let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            let far = self.reach.powf(2.0 * (u - 0.5).abs());
            (f64::from(c) + far.copysign(u - 0.5)).clamp(0.0, f64::from(most)) as i32
        };
        (face, off(i), off(j))
    }
}

/// Check a world's field against its declared bounds at `samples` random
/// columns around `samples / 250` places: every height inside
/// [`TerrainField::height_range`], and every finer column top within
/// [`TerrainField::bound_margins`] of the coarser column containing it.
/// Returns the worst margin use per level.
pub fn check_field(planet: &Planet, samples: u32) -> Result<Vec<i32>, String> {
    let grid = *planet.grid();
    let field = planet.field();
    let margins = field.bound_margins();
    let (lo, hi) = field.height_range();
    let mut spots = Spots::new(
        &grid,
        (samples as usize / 250).max(4),
        samples as usize,
        0x2545_F491_4F6C_DD1D,
    );
    let mut worst = vec![i32::MIN; grid.levels() as usize];
    for _ in 0..samples {
        let level = 1 + spots.below(grid.levels() as i32 - 1) as u32;
        let (face, i, j) = spots.column();
        let (ci, cj) = (i >> level, j >> level);
        let height = planet.column_height(face, ci, cj, level);
        if height < lo || height > hi {
            return Err(format!(
                "level {level} column ({face}, {ci}, {cj}): height {height} outside {lo}..={hi}"
            ));
        }
        let top = top_cells(&grid, height, level);
        for _ in 0..6 {
            let finer = spots.below(level as i32) as u32;
            // Another column of the coarse one, not further than a spot
            // reaches.
            let near = 1i32 << level.min(12);
            let fi = ((i & !(near - 1)) + spots.below(near)) >> finer;
            let fj = ((j & !(near - 1)) + spots.below(near)) >> finer;
            let shift = level - finer;
            let fine = planet.column_top(face, fi, fj, finer);
            let excess = (((fine - 1) >> shift) + 1) - top;
            worst[level as usize] = worst[level as usize].max(excess);
            if excess > margins[level as usize] {
                return Err(format!(
                    "level {level} column ({face}, {ci}, {cj}): a level {finer} top rises {excess} cells, margin {}",
                    margins[level as usize]
                ));
            }
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_generators_are_listed_and_duplicates_rejected() {
        let ids: Vec<_> = generators().into_iter().map(|g| g.id).collect();
        assert!(ids.contains(&crate::layers::ID.to_string()));
        assert!(register(Arc::new(crate::layers::LayersGenerator)).is_err());
        let grid = Grid::plane(crate::grid::Shape::Plane, 1024.0, 0.1).unwrap();
        let unknown = TerrainSource {
            generator: "example.none".into(),
            ..TerrainSource::default()
        };
        assert!(build(&unknown, &grid).is_err());
    }
}
