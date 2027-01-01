//! Reflected, SceneDB-owned authoring components for voxel terrain.
//!
//! These structs contain reflected configuration and runtime-only live data.
//! Voxel encodings, edit batches, and generation behavior belong to the
//! renderer-independent data API. No persistence behavior is implied by the
//! runtime data fields.

use crate::VoxelFeatureSpawn;
use crate::materials::{GroundDetail, VoxelMaterial, VoxelMaterialRef};
use crate::rule_graph::VoxelRuleGraphPath;
use crate::shapes::VoxelBlockShape;
use engine_class_derive::{component_events, engine_class};
use helio_component::components::reflected_list::ReflectedListItem;
use helio_voxel_data::{
    VOXEL_TERRAIN_GENERATOR, VOXEL_TERRAIN_GENERATOR_VERSION, VoxelEditJournal,
};
use helio_voxel_world::layers::TerrainLayers;
use helio_voxel_world::terrain::material;
use helio_voxel_world::volumes;

/// Typed payload for block lifecycle events. Coordinates are the exact
/// world-space centre of the base cell; `material` is the material present
/// when the event occurred (before a break, or after a placement). An edit
/// changing more than `helio_voxel_world::edit_yield::EXACT_CELLS`
/// cells reports regions instead: `count` cells of that material around a
/// brick's centre (1 for a single block).
#[engine_class(no_register)]
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BlockData {
    #[property]
    pub x: f64,
    #[property]
    pub y: f64,
    #[property]
    pub z: f64,
    #[property]
    pub material: u32,
    #[property]
    pub count: u64,
}

/// Typed payload for a terrain cell whose material changed from one solid
/// material to another (`count` cells of a region, as `BlockData`).
#[engine_class(no_register)]
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BlockMaterialChange {
    #[property]
    pub x: f64,
    #[property]
    pub y: f64,
    #[property]
    pub z: f64,
    #[property]
    pub previous_material: u32,
    #[property]
    pub material: u32,
    #[property]
    pub count: u64,
}

#[component_events(class = "VoxelTerrainComponent")]
pub trait TerrainEvents {
    #[bp_event]
    fn block_broken() -> BlockData {}
    #[bp_event]
    fn block_placed() -> BlockData {}
    #[bp_event]
    fn block_material_changed() -> BlockMaterialChange {}
}

fn one() -> f32 {
    1.0
}

/// Files without a version use the generator's registered version.
fn default_voxel_generator_version() -> u32 {
    0
}

/// The registered terrain generator that fills a world: its id and output
/// version. Serialized flat into the terrain component (`generator_id`,
/// `generator_version`); the editor shows it as a searchable picker of the
/// registered generators.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct VoxelGeneratorRef {
    /// Stable generator id; empty means externally supplied data only.
    #[serde(rename = "generator_id", default)]
    pub id: String,
    /// Output version; a new version may generate different terrain.
    #[serde(
        rename = "generator_version",
        default = "default_voxel_generator_version"
    )]
    pub version: u32,
}

impl VoxelGeneratorRef {
    pub fn new(id: impl Into<String>, version: u32) -> Self {
        Self {
            id: id.into(),
            version,
        }
    }
}

impl Default for VoxelGeneratorRef {
    /// The layered terrain generator.
    fn default() -> Self {
        Self::new(VOXEL_TERRAIN_GENERATOR, VOXEL_TERRAIN_GENERATOR_VERSION)
    }
}

fn serialize_generator_ref_json(
    value: &VoxelGeneratorRef,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_generator_ref_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelGeneratorRef> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

/// Registered for reflection; the picker editor is registered by the host
/// that knows the generator registry.
#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_generator_ref_json,
    deserialize_json_with = deserialize_generator_ref_json
)]
type RegisteredVoxelGeneratorRef = VoxelGeneratorRef;

/// Overall form of a voxel world.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelWorldShape {
    /// A planet centred on the entity origin (`planet_radius`).
    Sphere,
    /// A square plane of `plane_size` metres centred on the entity origin.
    #[default]
    Plane,
    /// A plane without edges within reach (about 13 400 km across).
    InfinitePlane,
}

/// What the ground of a voxel world, or its rocks, look and collide like.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelSurface {
    /// Blocks: each voxel is solid or air.
    #[default]
    Blocks,
    /// Smooth ground: each voxel corner keeps its distance to the surface.
    Smooth,
}

impl From<VoxelSurface> for helio_voxel_world::Surface {
    fn from(surface: VoxelSurface) -> Self {
        match surface {
            VoxelSurface::Blocks => Self::Blocks,
            VoxelSurface::Smooth => Self::Smooth,
        }
    }
}

/// The air of a voxel world (`VoxelTerrainComponent::air`): the sky the
/// level shows, its light on the ground and the haze in the distance.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelAir {
    /// The entity's `AtmosphereComponent` as authored, every property.
    #[default]
    Custom,
    /// No air (a moon, an asteroid): a black sky and only the sun's light.
    None,
    /// Earth's air: a blue sky.
    Earthlike,
    /// Thin dusty air (Mars): a pale butterscotch sky, blue sunsets.
    Thin,
    /// Thick hazy air (Titan): a deep, murky sky.
    Dense,
}

impl VoxelAir {
    /// Names of the presets, as scripts give them.
    pub const NAMES: [&'static str; 5] = ["custom", "none", "earthlike", "thin", "dense"];

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "custom" => Self::Custom,
            "none" => Self::None,
            "earthlike" | "earth" => Self::Earthlike,
            "thin" | "mars" => Self::Thin,
            "dense" | "titan" => Self::Dense,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

fn default_planet_radius() -> f64 {
    6_371_000.0
}

fn default_air_scale() -> f32 {
    1.0
}

fn default_gravity_reach() -> f64 {
    2.0
}

fn default_air_tint() -> [f32; 3] {
    [1.0; 3]
}

fn yes() -> bool {
    true
}
fn default_dune_speed() -> f32 {
    2.0
}
fn default_largest_piece() -> u32 {
    1 << 18
}
fn default_most_pieces() -> u32 {
    64
}
fn default_plane_size() -> f64 {
    4_096.0
}

/// A voxel world: a planet, a plane or an endless plane, whatever generates
/// it. Every property is the world's whole description, and every one is a
/// blueprint method too (`world_shape`/`set_world_shape`, `air`/`set_air`,
/// ...), so a game can build random worlds.
///
/// - **World**: shape and size, voxel size.
/// - **Generation**: the registered generator, its seed; its own settings
///   live in its settings component on the same entity (for the built-in
///   generator, [`VoxelTerrainLayersComponent`]), or in
///   `generator_parameters` for generators without one.
/// - **Features**: what grows and lies on the ground (trees, bushes,
///   shrubs, cacti, boulders, craters) and where, grown with the seed
///   ([`VoxelFeatureSpawn`]).
/// - **Environment**: the world's air. A preset derives the entity's
///   `AtmosphereComponent` (the level's sky; its clouds stay as authored)
///   and its `GlobalFogComponent` (a ground haze); `Custom` keeps both as
///   authored.
/// - **Materials**: its own materials and the looks of the built-in ones.
/// - **Editing**: whether it can be dug and built, and its edits: an
///   ordered brush journal saved in a file beside the level.
#[engine_class(category = "Voxel/Terrain", debug, serialize, deserialize)]
#[category("World", category_color = "#6FA86F")]
#[category("Generation", category_color = "#D1A73F")]
#[category("Features", category_color = "#7FAF5F")]
#[category("Environment", category_color = "#6F9FD1")]
#[category("Materials", category_color = "#B07FD1")]
#[category("Editing", category_color = "#D18F6F")]
#[category("Dunes", category_color = "#C79A5B")]
#[category("Falling", category_color = "#C79A5B")]
pub struct VoxelTerrainComponent {
    /// Runtime-only events committed by world methods and drained after the
    /// method releases its World borrow. Clones start with an empty outbox.
    #[serde(skip)]
    pub(crate) pending_block_broken: Vec<BlockData>,
    #[serde(skip)]
    pub(crate) pending_block_placed: Vec<BlockData>,
    #[serde(skip)]
    pub(crate) pending_block_material_changed: Vec<BlockMaterialChange>,
    /// Whether this terrain source participates in rendering and queries.
    #[property]
    pub enabled: bool,
    /// Planet, finite plane or infinite plane.
    #[serde(default)]
    #[property(category = "World")]
    pub shape: VoxelWorldShape,
    /// Planet radius in metres (sphere worlds). Over 26 800 km the terrain's
    /// noise has no coordinates left, and seams show.
    #[serde(default = "default_planet_radius")]
    #[property(
        min = 1000.0,
        max = 26800000.0,
        step = 1000.0,
        category = "World",
        label = "Planet radius (m)"
    )]
    pub planet_radius: f64,
    /// Edge length of a finite plane in metres.
    #[serde(default = "default_plane_size")]
    #[property(
        min = 16.0,
        max = 13000000.0,
        step = 16.0,
        category = "World",
        label = "Plane size (m)"
    )]
    pub plane_size: f64,
    /// Edge length of a base-resolution voxel in metres (0.1 to 1 for
    /// streamed terrain).
    #[property(
        min = 0.1,
        max = 1.0,
        step = 0.05,
        category = "World",
        label = "Voxel size (m)"
    )]
    pub voxel_size: f64,
    /// Blocks or smooth ground. The same terrain and edits, drawn, dug and
    /// collided with as either.
    #[serde(default)]
    #[property(category = "World")]
    pub surface: VoxelSurface,
    /// The registered terrain generator that fills the world. Its settings
    /// live in its settings component on the same entity.
    #[serde(flatten)]
    #[property(category = "Generation")]
    pub generator: VoxelGeneratorRef,
    /// Seed supplied to the generator.
    #[property(category = "Generation")]
    pub seed: u64,
    /// Settings (JSON) for a generator without a settings component; a
    /// settings component on the entity replaces them.
    #[serde(default)]
    pub generator_parameters: String,
    /// What grows on the ground and lies on it, spawn by spawn from the
    /// widest spacing to the narrowest: the engine's flora grown with the
    /// seed in cells of the voxel size. Part of the ground: a change
    /// rebuilds the world, its edits stay.
    #[serde(default)]
    #[property(category = "Features")]
    pub features: Vec<VoxelFeatureSpawn>,

    /// How strongly a planet pulls toward its own centre at its ground, in
    /// m/s² (Earth 9.81, the Moon 1.62). 0, and any plane: the level's own
    /// gravity acts here as everywhere.
    #[serde(default)]
    #[property(
        min = 0.0,
        max = 100.0,
        step = 0.01,
        category = "Environment",
        label = "Gravity (m/s²)"
    )]
    pub gravity: f32,
    /// How far from its centre a planet pulls, in its radii. It pulls less
    /// the farther away, and over the last fifth gives over to the level's
    /// gravity.
    #[serde(default = "default_gravity_reach")]
    #[property(
        min = 1.5,
        max = 100.0,
        step = 0.1,
        category = "Environment",
        label = "Gravity reach (radii)"
    )]
    pub gravity_reach: f64,

    /// The world's air: a preset, or `Custom` for the entity's
    /// `AtmosphereComponent` as authored.
    #[serde(default)]
    #[property(category = "Environment")]
    pub air: VoxelAir,
    /// How much air (1: the preset's; 0: none). It scales every scattering
    /// coefficient of the preset.
    #[serde(default = "default_air_scale")]
    #[property(
        min = 0.0,
        max = 10.0,
        step = 0.05,
        category = "Environment",
        label = "Air density"
    )]
    pub air_density: f32,
    /// The sky's colour: the preset's molecular scattering per channel.
    #[serde(default = "default_air_tint")]
    #[property(category = "Environment", label = "Sky tint")]
    pub air_tint: [f32; 3],
    /// Haze and dust: the preset's aerosol scattering and its ground haze,
    /// times this.
    #[serde(default = "default_air_scale")]
    #[property(
        min = 0.0,
        max = 20.0,
        step = 0.05,
        category = "Environment",
        label = "Haze"
    )]
    pub air_haze: f32,

    /// The terrain's own materials, and the built-in ones it gives textures
    /// or another look ([`VoxelMaterial`]).
    #[serde(default)]
    #[property(category = "Materials")]
    pub materials: Vec<VoxelMaterial>,
    /// The blocks that are no cubes ([`VoxelBlockShape`]): which number is
    /// what shape of what material. The sculpt tool and scripts add what
    /// they place. Blocks worlds only.
    #[serde(default)]
    #[property(category = "Materials")]
    pub block_shapes: Vec<VoxelBlockShape>,
    /// How strongly colours vary in patches over the land (1: the
    /// generator's own).
    #[serde(default = "one")]
    #[property(min = 0.0, max = 3.0, step = 0.05, category = "Materials")]
    pub patch_contrast: f32,
    /// How much voxels differ from their neighbours (1: the generator's own).
    #[serde(default = "one")]
    #[property(min = 0.0, max = 3.0, step = 0.05, category = "Materials")]
    pub voxel_contrast: f32,
    /// How dark voxels' edges are (1: the generator's own).
    #[serde(default = "one")]
    #[property(min = 0.0, max = 10.0, step = 0.05, category = "Materials")]
    pub edge_darkening: f32,
    /// How much blocks' natural steps are lit as the slope they stand for (1:
    /// the generator's own; 0: by their own faces).
    #[serde(default = "one")]
    #[property(min = 0.0, max = 1.5, step = 0.05, category = "Materials")]
    pub step_softness: f32,

    /// How far a storm (wind of 20 m/s) moves the dunes of its Dunes layer in
    /// a minute, in metres, where somebody is among them; less wind moves them
    /// far less, one against them back, and wet sand stays. 0: they lie still.
    #[serde(default = "default_dune_speed")]
    #[property(
        min = 0.0,
        max = 60.0,
        step = 0.1,
        category = "Dunes",
        label = "Dune speed (m/min)"
    )]
    pub dune_speed: f32,
    /// How far downwind the dunes came from where they first lay, in metres.
    #[serde(default)]
    #[property(category = "Dunes", label = "Dunes moved (m)")]
    pub dunes_moved: f64,

    /// Whether it can be dug and built (the sculpt tool, block methods).
    #[property(category = "Editing")]
    pub editable: bool,
    /// Whether the blocks that edits break, place and recolour are told as
    /// events. Counting them costs more than the edit itself: a game that
    /// listens to none of them turns it off.
    #[serde(default = "yes")]
    #[property(category = "Editing")]
    pub block_events: bool,
    /// Whether what a dig leaves hanging on nothing falls while the game
    /// runs.
    #[serde(default = "yes")]
    #[property(category = "Falling", label = "Loose pieces fall")]
    pub falling: bool,
    /// The most voxels a piece may have; what is larger stays.
    #[serde(default = "default_largest_piece")]
    #[property(
        min = 1,
        max = 4194304,
        step = 1000,
        category = "Falling",
        label = "Largest piece (voxels)"
    )]
    pub largest_piece: u32,
    /// How many pieces there may be; past it the oldest go.
    #[serde(default = "default_most_pieces")]
    #[property(min = 0, max = 1000, step = 1, category = "Falling")]
    pub most_pieces: u32,
    /// How long a piece stays; 0: for ever.
    #[serde(default)]
    #[property(
        min = 0.0,
        max = 86400.0,
        step = 1.0,
        category = "Falling",
        label = "Pieces stay (s)"
    )]
    pub piece_lifetime: f32,
    /// The pieces that fell and where they lie, saved with the level.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallen: Vec<crate::falling::FallenPiece>,

    /// Generator/configuration revision. It is serialized with authored
    /// config but omitted from the property editor.
    pub source_revision: u64,
    /// Ordered shape edits (destruction and construction), saved with the
    /// level. Append through the sculpt tool or the scripting methods, which
    /// also advance `source_revision`.
    #[serde(default)]
    pub edits: VoxelEditJournal,
}

impl Default for VoxelTerrainComponent {
    fn default() -> Self {
        Self {
            pending_block_broken: Vec::new(),
            pending_block_placed: Vec::new(),
            pending_block_material_changed: Vec::new(),
            enabled: true,
            shape: VoxelWorldShape::default(),
            planet_radius: default_planet_radius(),
            plane_size: default_plane_size(),
            voxel_size: 0.1,
            surface: VoxelSurface::default(),
            generator: VoxelGeneratorRef::default(),
            seed: 0,
            generator_parameters: String::new(),
            features: Vec::new(),
            gravity: 0.0,
            gravity_reach: default_gravity_reach(),
            air: VoxelAir::default(),
            air_density: default_air_scale(),
            air_tint: default_air_tint(),
            air_haze: default_air_scale(),
            materials: Vec::new(),
            block_shapes: Vec::new(),
            patch_contrast: 1.0,
            voxel_contrast: 1.0,
            edge_darkening: 1.0,
            step_softness: 1.0,
            editable: true,
            block_events: true,
            falling: true,
            largest_piece: default_largest_piece(),
            most_pieces: default_most_pieces(),
            dune_speed: default_dune_speed(),
            dunes_moved: 0.0,
            piece_lifetime: 0.0,
            fallen: Vec::new(),
            source_revision: 0,
            edits: VoxelEditJournal::default(),
        }
    }
}

impl VoxelTerrainComponent {
    /// The block-broken events queued for listeners that have not run yet
    /// (delivered on the component's next tick).
    pub fn pending_block_broken(&self) -> &[BlockData] {
        &self.pending_block_broken
    }

    /// How strongly the ground shows its detail.
    pub fn ground_detail(&self) -> GroundDetail {
        GroundDetail([
            self.patch_contrast,
            self.voxel_contrast,
            self.edge_darkening,
            self.step_softness,
        ])
    }

    /// A planet of `radius` metres with Helio's terrain generator and 0.1 m
    /// voxels. Add a [`VoxelTerrainLayersComponent`] to shape its continents and
    /// mountains.
    pub fn planet(radius: f64) -> Self {
        Self {
            shape: VoxelWorldShape::Sphere,
            planet_radius: radius,
            ..Self::default()
        }
    }
    /// A square plane of `size` metres with Helio's terrain generator.
    pub fn plane(size: f64) -> Self {
        Self {
            shape: VoxelWorldShape::Plane,
            plane_size: size,
            ..Self::default()
        }
    }
    /// A plane without edges within reach, with Helio's terrain generator.
    pub fn infinite_plane() -> Self {
        Self {
            shape: VoxelWorldShape::InfinitePlane,
            ..Self::default()
        }
    }
}

// Clone starts with an empty event outbox.
impl Clone for VoxelTerrainComponent {
    fn clone(&self) -> Self {
        Self {
            pending_block_broken: Vec::new(),
            pending_block_placed: Vec::new(),
            pending_block_material_changed: Vec::new(),
            enabled: self.enabled,
            shape: self.shape,
            planet_radius: self.planet_radius,
            plane_size: self.plane_size,
            voxel_size: self.voxel_size,
            surface: self.surface,
            generator: self.generator.clone(),
            seed: self.seed,
            generator_parameters: self.generator_parameters.clone(),
            features: self.features.clone(),
            gravity: self.gravity,
            gravity_reach: self.gravity_reach,
            air: self.air,
            air_density: self.air_density,
            air_tint: self.air_tint,
            air_haze: self.air_haze,
            materials: self.materials.clone(),
            block_shapes: self.block_shapes.clone(),
            patch_contrast: self.patch_contrast,
            voxel_contrast: self.voxel_contrast,
            edge_darkening: self.edge_darkening,
            step_softness: self.step_softness,
            dune_speed: self.dune_speed,
            dunes_moved: self.dunes_moved,
            editable: self.editable,
            block_events: self.block_events,
            falling: self.falling,
            largest_piece: self.largest_piece,
            most_pieces: self.most_pieces,
            piece_lifetime: self.piece_lifetime,
            fallen: self.fallen.clone(),
            source_revision: self.source_revision,
            edits: self.edits.clone(),
        }
    }
}

/// What a terrain layer adds (`helio_voxel_world::layers::LayerKind`).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelLayerKind {
    /// Rolling relief, bent by the warp (hills, highlands).
    #[default]
    Hills,
    /// Bends the layers after it (coastlines, ridge lines); first only.
    Warp,
    /// Continents and ocean basins: Height is the ocean depth, Base the
    /// lowland height. Provides the land masks.
    Continents,
    /// Ridged mountain ranges inside regions (Coverage, Region size).
    Mountains,
    /// Metre-scale detail; Ratio is its amplitude per wavelength.
    Roughness,
    /// Branching gullies down the slope of the coarser layers; full depth
    /// on slopes steeper than Ratio.
    Erosion,
    /// Crater sizes from Scale down: Coverage is the density of the
    /// largest, Persistence its growth per size, Ratio depth/diameter,
    /// Ratio 2 rim/depth, Ratio 3 the share of fresh craters.
    Craters,
    /// Smooth low plains covering Coverage of the surface, Height deep;
    /// they flatten the layers before them.
    Basins,
    /// A constant height (a flat world is one plateau).
    Plateau,
    /// Escarpments: inside regions of Scale covering Coverage, the layers
    /// before it step into terraces Height tall, joined by cliffs over the
    /// last Ratio of each step.
    Cliffs,
    /// Rain wears the layers before it: they rise as rock, and streams cut
    /// them into ranges, valleys and plains whose rivers reach the sea.
    /// Coverage is how hard the water cuts (1: Earth's). A stream's channel
    /// shows from Region size squared of wet land drained; channels are
    /// Ratio times as wide as Earth's and at most Base deep.
    Rivers,
    /// Dunes of loose sand or snow, Height tall and Scale apart, on the
    /// gentle ground of regions of Region size covering Coverage. Smaller
    /// ones, an eighth as long and Persistence times as tall, ride on them
    /// (Octaves sizes). Slip faces are as steep as Ratio, the wind blows
    /// towards Ratio 2 of a turn from east by north, and none form where the
    /// climate's moisture is above Ratio 3.
    Dunes,
}

/// Where a terrain layer applies.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelLayerMask {
    #[default]
    Everywhere,
    /// Land only (needs a Continents layer).
    Land,
    /// Everywhere but fading out under deep sea (needs a Continents layer).
    AboveDeepSea,
}

/// How generated cells get their materials.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelMaterialStyle {
    /// Meadows, dry lands, rock, strata and snow above the snowline.
    #[default]
    Earthlike,
    /// Regolith over bedrock, dark basins, bright young ejecta.
    Lunar,
    /// The surface material over Soil depth of soil over rock.
    Layered,
    /// The first material rule that holds, else the rock material: a
    /// game's own biomes.
    Rules,
}

/// Where a material rule holds: on river beds, on dunes
/// (`helio_voxel_world::layers::Presence`).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelPresence {
    #[default]
    Any,
    /// Only there.
    Only,
    /// Never there.
    Never,
}

/// One material rule: the material of a ground cell where every condition
/// holds (ranges are inclusive). Rules are tried in order.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelMaterialRule {
    #[property]
    pub material: VoxelMaterialRef,
    /// Column height above the datum.
    #[property(min = -100000.0, max = 100000.0, step = 10.0, label = "Min height (m)")]
    pub min_height_m: f64,
    #[property(min = -100000.0, max = 1000000.0, step = 10.0, label = "Max height (m)")]
    pub max_height_m: f64,
    /// Ground slope, rise over run (1 is 45 degrees).
    #[property(min = 0.0, max = 1000.0, step = 0.05)]
    pub min_slope: f64,
    #[property(min = 0.0, max = 1000.0, step = 0.05)]
    pub max_slope: f64,
    /// Depth below the column top; 0 is the exposed surface.
    #[property(min = 0.0, max = 1000000.0, step = 0.1, label = "Min depth (m)")]
    pub min_depth_m: f64,
    #[property(min = 0.0, max = 1000000.0, step = 0.1, label = "Max depth (m)")]
    pub max_depth_m: f64,
    /// Moisture, 0 (dry) to 1 (wet): the climate's.
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub min_moisture: f64,
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub max_moisture: f64,
    /// Annual mean temperature at the cell (the climate's, cooler higher).
    #[property(min = -1000.0, max = 1000.0, step = 0.5, label = "Min temperature (C)")]
    pub min_temperature_c: f64,
    #[property(min = -1000.0, max = 1000.0, step = 0.5, label = "Max temperature (C)")]
    pub max_temperature_c: f64,
    /// Where river beds count.
    #[property(label = "River beds")]
    pub river_bed: VoxelPresence,
    /// Where the sand of a Dunes layer counts.
    #[property(label = "Dunes")]
    pub dunes: VoxelPresence,
    /// Erosion, -1 (gully floors) to 1 (the ribs between gullies).
    #[property(min = -1.0, max = 1.0, step = 0.05)]
    pub min_erosion: f64,
    #[property(min = -1.0, max = 1.0, step = 0.05)]
    pub max_erosion: f64,
    /// Patches of this size (0: none) covering Patch share.
    #[property(min = 0.0, max = 10000.0, step = 0.01, label = "Patch size (km)")]
    pub patch_km: f64,
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub patch_share: f64,
    /// Strata bands of this thickness (0: none), odd or even ones.
    #[property(min = 0.0, max = 10000.0, step = 0.1, label = "Band (m)")]
    pub band_m: f64,
    #[property]
    pub odd_bands: bool,
    /// Share of the cells as single-cell specks (1: all cells).
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub speck_share: f64,
}

impl Default for VoxelMaterialRule {
    fn default() -> Self {
        Self {
            material: VoxelMaterialRef(material::STONE),
            min_height_m: -1.0e6,
            max_height_m: 1.0e6,
            min_slope: 0.0,
            max_slope: 1.0e3,
            min_depth_m: 0.0,
            max_depth_m: 1.0e6,
            min_moisture: 0.0,
            max_moisture: 1.0,
            min_temperature_c: -1.0e3,
            max_temperature_c: 1.0e3,
            river_bed: VoxelPresence::Any,
            dunes: VoxelPresence::Any,
            min_erosion: -1.0,
            max_erosion: 1.0,
            patch_km: 0.0,
            patch_share: 0.5,
            band_m: 0.0,
            odd_bands: false,
            speck_share: 1.0,
        }
    }
}

impl PartialEq for VoxelMaterialRule {
    fn eq(&self, other: &Self) -> bool {
        serde_json::to_value(self).ok() == serde_json::to_value(other).ok()
    }
}

impl VoxelMaterialRule {
    /// `material` everywhere (narrow it with the fields).
    pub fn new(material: u32) -> Self {
        Self {
            material: VoxelMaterialRef(material),
            ..Self::default()
        }
    }
}

fn serialize_material_rule_json(
    value: &VoxelMaterialRule,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_material_rule_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelMaterialRule> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_material_rule_json,
    deserialize_json_with = deserialize_material_rule_json
)]
type RegisteredVoxelMaterialRule = VoxelMaterialRule;

/// One layer of a terrain stack. Fields mean what the layer's kind says;
/// unused ones are ignored.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelTerrainLayer {
    #[property]
    pub kind: VoxelLayerKind,
    #[property]
    pub enabled: bool,
    #[property]
    pub mask: VoxelLayerMask,
    /// Main height: first octave amplitude, basin or ocean depth, plateau height.
    #[property(min = -100000.0, max = 100000.0, step = 1.0, label = "Height (m)")]
    pub height_m: f64,
    /// Secondary height: the lowlands of Continents.
    #[property(min = -100000.0, max = 100000.0, step = 1.0, label = "Base (m)")]
    pub base_m: f64,
    /// Wavelength of the first octave or the largest feature.
    #[property(min = 0.001, max = 100000.0, step = 0.1, label = "Scale (km)")]
    pub scale_km: f64,
    #[property(min = 0.0, max = 16.0, step = 1.0)]
    pub octaves: u32,
    /// Amplitude ratio between octaves (craters: density growth).
    #[property(min = 0.0, max = 3.0, step = 0.01)]
    pub persistence: f64,
    /// Share of the surface covered (mountain regions, basins, craters).
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub coverage: f64,
    /// Size of the regions the layer occupies.
    #[property(min = 0.1, max = 100000.0, step = 1.0, label = "Region size (km)")]
    pub region_km: f64,
    #[property(min = 0.0, max = 4.0, step = 0.005)]
    pub ratio: f64,
    #[property(min = 0.0, max = 4.0, step = 0.01, label = "Ratio 2")]
    pub ratio2: f64,
    #[property(min = 0.0, max = 1.0, step = 0.01, label = "Ratio 3")]
    pub ratio3: f64,
}

impl Default for VoxelTerrainLayer {
    fn default() -> Self {
        Self {
            kind: VoxelLayerKind::Hills,
            enabled: true,
            mask: VoxelLayerMask::Everywhere,
            height_m: 100.0,
            base_m: 0.0,
            scale_km: 10.0,
            octaves: 4,
            persistence: 0.5,
            coverage: 0.5,
            region_km: 100.0,
            ratio: 0.0,
            ratio2: 0.0,
            ratio3: 0.0,
        }
    }
}

impl PartialEq for VoxelTerrainLayer {
    fn eq(&self, other: &Self) -> bool {
        serde_json::to_value(self).ok() == serde_json::to_value(other).ok()
    }
}

impl VoxelTerrainLayer {
    /// A layer of `kind` with that kind's defaults (the generator's own
    /// table, `layers::Layer::new`): what the inspector shows when a layer
    /// is added or changes kind.
    pub fn new(kind: VoxelLayerKind) -> Self {
        use helio_voxel_world::layers::{Layer, LayerKind};
        serde_json::to_value(kind)
            .and_then(serde_json::from_value::<LayerKind>)
            .and_then(|kind| serde_json::to_value(Layer::new(kind)))
            .and_then(serde_json::from_value)
            .unwrap_or(Self {
                kind,
                ..Self::default()
            })
    }
}

fn serialize_terrain_layer_json(
    value: &VoxelTerrainLayer,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_terrain_layer_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelTerrainLayer> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_terrain_layer_json,
    deserialize_json_with = deserialize_terrain_layer_json
)]
type RegisteredVoxelTerrainLayer = VoxelTerrainLayer;

/// How strong one layer of the stack is in a biome.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelLayerStrength {
    /// The layer's place in the stack, from 0.
    #[property(min = 0.0, max = 63.0, step = 1.0)]
    pub layer: u32,
    /// 1 as authored, 0 none; Warp, Continents and Rivers ignore it.
    #[property(min = 0.0, max = 4.0, step = 0.05)]
    pub strength: f64,
}

impl Default for VoxelLayerStrength {
    fn default() -> Self {
        Self {
            layer: 0,
            strength: 1.0,
        }
    }
}

impl PartialEq for VoxelLayerStrength {
    fn eq(&self, other: &Self) -> bool {
        self.layer == other.layer && self.strength == other.strength
    }
}

fn serialize_layer_strength_json(
    value: &VoxelLayerStrength,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_layer_strength_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelLayerStrength> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_layer_strength_json,
    deserialize_json_with = deserialize_layer_strength_json
)]
#[allow(dead_code)]
type RegisteredVoxelLayerStrength = VoxelLayerStrength;

impl ReflectedListItem for VoxelLayerStrength {
    const CLASS_NAME: &'static str = "VoxelLayerStrength";
    const NOUN: &'static str = "layer strength";
    const MAX_ITEMS: usize = 16;

    fn title(&self, _index: usize) -> String {
        format!("Layer {}: {}", self.layer, self.strength)
    }

    fn added(items: &[Self]) -> Self {
        let layer = (0..).find(|n| items.iter().all(|i| i.layer != *n));
        Self {
            layer: layer.unwrap_or(0),
            ..Self::default()
        }
    }
}

impl ReflectedListItem for VoxelBiome {
    const CLASS_NAME: &'static str = "VoxelBiome";
    const NOUN: &'static str = "biome";
    const MAX_ITEMS: usize = helio_voxel_world::biomes::BIOMES;

    fn title(&self, index: usize) -> String {
        format!("{}. {}", index + 1, self.name)
    }

    fn added(items: &[Self]) -> Self {
        let name = (items.len() + 1..)
            .map(|n| format!("Biome {n}"))
            .find(|name| items.iter().all(|i| &i.name != name));
        Self {
            name: name.unwrap_or_default(),
            ..Self::default()
        }
    }
}

impl ReflectedListItem for VoxelMaterialRule {
    const CLASS_NAME: &'static str = "VoxelMaterialRule";
    const NOUN: &'static str = "material rule";
    // A biome's own: the terrain's rules are the stack editor's list.
    const MAX_ITEMS: usize = helio_voxel_world::biomes::BIOME_RULES;

    fn title(&self, index: usize) -> String {
        format!("Rule {}", index + 1)
    }
}

/// One biome of a terrain's table: a place in the climate with its own
/// ground and shape.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelBiome {
    #[property]
    pub name: String,
    /// Moisture at its centre, 0 (dry) to 1 (wet).
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub moisture: f64,
    /// Annual mean temperature at sea level at its centre.
    #[property(min = -100.0, max = 100.0, step = 0.5, label = "Temperature (C)")]
    pub temperature_c: f64,
    /// Its ground, tried before the terrain's own materials; at most 4.
    #[property(label = "Material rules")]
    pub rules: Vec<VoxelMaterialRule>,
    /// The layers that are stronger or weaker here.
    #[property(label = "Layer strengths")]
    pub strengths: Vec<VoxelLayerStrength>,
}

impl Default for VoxelBiome {
    fn default() -> Self {
        Self {
            name: "Biome".into(),
            moisture: 0.5,
            temperature_c: 15.0,
            rules: Vec::new(),
            strengths: Vec::new(),
        }
    }
}

impl PartialEq for VoxelBiome {
    fn eq(&self, other: &Self) -> bool {
        serde_json::to_value(self).ok() == serde_json::to_value(other).ok()
    }
}

fn serialize_biome_json(value: &VoxelBiome) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_biome_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelBiome> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_biome_json,
    deserialize_json_with = deserialize_biome_json
)]
#[allow(dead_code)]
type RegisteredVoxelBiome = VoxelBiome;

/// A terrain's biome table (`helio_voxel_world::biomes`); empty: none.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Biomes", category_color = "#B08A4A")]
#[derive(pulsar_reflection::Reflectable)]
#[serde(default)]
pub struct VoxelBiomes {
    /// At most 32.
    #[property(category = "Biomes", label = "Biomes")]
    pub list: Vec<VoxelBiome>,
    /// How far materials of neighbouring biomes mingle (1: the whole range
    /// of moisture, or 50 C).
    #[property(
        category = "Biomes",
        min = 0.0,
        max = 1.0,
        step = 0.005,
        label = "Material blend"
    )]
    pub material_blend: f64,
    /// How far the shape passes from one biome to the next.
    #[property(
        category = "Biomes",
        min = 0.0,
        max = 1.0,
        step = 0.005,
        label = "Shape blend"
    )]
    pub shape_blend: f64,
    /// How far noise moves the borders.
    #[property(
        category = "Biomes",
        min = 0.0,
        max = 1.0,
        step = 0.005,
        label = "Border noise"
    )]
    pub border_noise: f64,
    /// The size of the border noise's bends.
    #[property(
        category = "Biomes",
        min = 0.001,
        max = 10000.0,
        step = 0.1,
        label = "Noise size (km)"
    )]
    pub border_noise_km: f64,
    /// The size of the patches where materials mingle.
    #[property(
        category = "Biomes",
        min = 0.1,
        max = 1000.0,
        step = 0.5,
        label = "Patch size (m)"
    )]
    pub patch_m: f64,
}

impl Default for VoxelBiomes {
    fn default() -> Self {
        let generator = helio_voxel_world::biomes::Biomes::default();
        Self {
            list: Vec::new(),
            material_blend: generator.material_blend,
            shape_blend: generator.shape_blend,
            border_noise: generator.border_noise,
            border_noise_km: generator.border_noise_km,
            patch_m: generator.patch_m,
        }
    }
}

impl VoxelBiomes {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

impl PartialEq for VoxelBiomes {
    fn eq(&self, other: &Self) -> bool {
        serde_json::to_value(self).ok() == serde_json::to_value(other).ok()
    }
}

/// Cave networks (`volumes::Caves`): per region a hub, chambers joined to
/// it, tunnels linking neighbouring regions' hubs, and entrances.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Caves", category_color = "#7A6A9E")]
#[derive(pulsar_reflection::Reflectable)]
#[serde(default)]
pub struct VoxelCaves {
    #[property(category = "Caves")]
    pub enabled: bool,
    /// Region size: one network a region at most.
    #[property(
        min = 50.0,
        max = 5000.0,
        step = 10.0,
        category = "Caves",
        label = "Spacing (m)"
    )]
    pub spacing_m: f64,
    /// Keep the caves' spacing in metres at any voxel size. Off in a world
    /// saved before this setting, whose caves stay where they were. Turning
    /// it on or off moves the caves of a world of large voxels (over 0.28 m
    /// at a spacing of 200 m).
    #[property(category = "Caves", label = "Spacing at any voxel size")]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub regions_in_metres: bool,
    /// Share of regions with a network.
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Networks (share)"
    )]
    pub share: f64,
    /// Depth of hubs and chambers under the ground.
    #[property(
        min = 0.0,
        max = 1000.0,
        step = 1.0,
        category = "Caves",
        label = "Shallowest (m)"
    )]
    pub depth_min_m: f64,
    #[property(
        min = 0.0,
        max = 1000.0,
        step = 1.0,
        category = "Caves",
        label = "Deepest (m)"
    )]
    pub depth_max_m: f64,
    /// Cells deeper than this under the surface are never carved.
    #[property(
        min = 1.0,
        max = 4000.0,
        step = 1.0,
        category = "Caves",
        label = "Depth limit (m)"
    )]
    pub max_depth_m: f64,
    /// Rock kept over caves, except along entrances.
    #[property(
        min = 0.0,
        max = 100.0,
        step = 0.5,
        category = "Caves",
        label = "Cover (m)"
    )]
    pub cover_m: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Hub chambers (share)"
    )]
    pub hub_chambers: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Chambers (share)"
    )]
    pub chambers: f64,
    #[property(
        min = 0.5,
        max = 200.0,
        step = 0.5,
        category = "Caves",
        label = "Chamber radius min (m)"
    )]
    pub chamber_min_m: f64,
    #[property(
        min = 0.5,
        max = 200.0,
        step = 0.5,
        category = "Caves",
        label = "Chamber radius max (m)"
    )]
    pub chamber_max_m: f64,
    #[property(
        min = 0.1,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Chamber height (share)"
    )]
    pub chamber_height: f64,
    #[property(
        min = 0.2,
        max = 50.0,
        step = 0.1,
        category = "Caves",
        label = "Tunnel radius min (m)"
    )]
    pub tunnel_min_m: f64,
    #[property(
        min = 0.2,
        max = 50.0,
        step = 0.1,
        category = "Caves",
        label = "Tunnel radius max (m)"
    )]
    pub tunnel_max_m: f64,
    #[property(
        min = 0.1,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Tunnel height (share)"
    )]
    pub tunnel_height: f64,
    /// Share of a vertical radius under the axis kept as floor (1: none).
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Chamber floor"
    )]
    pub chamber_floor: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Tunnel floor"
    )]
    pub tunnel_floor: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Links (share)"
    )]
    pub links: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Caves",
        label = "Entrances (share)"
    )]
    pub entrances: f64,
    #[property(
        min = 0.0,
        max = 200.0,
        step = 1.0,
        category = "Caves",
        label = "Entrance lift (m)"
    )]
    pub entrance_lift_m: f64,
    #[property(
        min = 0.0,
        max = 100.0,
        step = 0.5,
        category = "Caves",
        label = "Bend (m)"
    )]
    pub bend_m: f64,
    #[property(
        min = 0.0,
        max = 0.5,
        step = 0.01,
        category = "Caves",
        label = "Roughness"
    )]
    pub roughness: f64,
    #[property(
        min = 0.2,
        max = 100.0,
        step = 0.1,
        category = "Caves",
        label = "Roughness size (m)"
    )]
    pub roughness_m: f64,
}

impl Default for VoxelCaves {
    fn default() -> Self {
        Self::from_volumes(&volumes::Caves::default())
    }
}

impl VoxelCaves {
    fn from_volumes(c: &volumes::Caves) -> Self {
        Self {
            enabled: c.enabled,
            spacing_m: c.spacing_m,
            regions_in_metres: c.regions_in_metres,
            share: c.share,
            depth_min_m: c.depth_min_m,
            depth_max_m: c.depth_max_m,
            max_depth_m: c.max_depth_m,
            cover_m: c.cover_m,
            hub_chambers: c.hub_chambers,
            chambers: c.chambers,
            chamber_min_m: c.chamber_min_m,
            chamber_max_m: c.chamber_max_m,
            chamber_height: c.chamber_height,
            tunnel_min_m: c.tunnel_min_m,
            tunnel_max_m: c.tunnel_max_m,
            tunnel_height: c.tunnel_height,
            chamber_floor: c.chamber_floor,
            tunnel_floor: c.tunnel_floor,
            links: c.links,
            entrances: c.entrances,
            entrance_lift_m: c.entrance_lift_m,
            bend_m: c.bend_m,
            roughness: c.roughness,
            roughness_m: c.roughness_m,
        }
    }
}

/// A world's climate (`helio_voxel_world::layers::Climate`):
/// temperature from latitude and height, moisture from the rain belts, the
/// way to the sea and rain shadows; baked over the whole planet with Maps,
/// else Latitude's everywhere.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Climate", category_color = "#5E9EA8")]
#[derive(pulsar_reflection::Reflectable)]
#[serde(default)]
pub struct VoxelClimate {
    /// Bake planet maps: climate over the whole planet.
    #[property(category = "Climate", label = "Maps")]
    pub maps: bool,
    /// The planet's axis (world direction): latitudes run around it.
    #[property(category = "Climate")]
    pub pole: [f32; 3],
    /// Latitude of a flat world's origin (north is -Z), and of an unmapped
    /// world's climate.
    #[property(min = -90.0, max = 90.0, step = 1.0, category = "Climate", label = "Latitude (deg)")]
    pub latitude_deg: f64,
    /// Annual mean temperatures at sea level.
    #[property(min = -100.0, max = 100.0, step = 0.5, category = "Climate", label = "Equator (C)")]
    pub equator_c: f64,
    #[property(min = -100.0, max = 100.0, step = 0.5, category = "Climate", label = "Poles (C)")]
    pub pole_c: f64,
    /// Cooling with height.
    #[property(
        min = 0.0,
        max = 20.0,
        step = 0.1,
        category = "Climate",
        label = "Lapse rate (C/km)"
    )]
    pub lapse_c_per_km: f64,
    /// Ground colder than this keeps its snow.
    #[property(min = -50.0, max = 50.0, step = 0.5, category = "Climate", label = "Snow (C)")]
    pub snow_c: f64,
    /// Scale of the rain (1: Earth's); an unmapped world's moisture is its
    /// latitude's rain belt times it.
    #[property(min = 0.0, max = 4.0, step = 0.05, category = "Climate")]
    pub wetness: f64,
    /// How far inland, upwind, the rain halves.
    #[property(
        min = 1.0,
        max = 20000.0,
        step = 10.0,
        category = "Climate",
        label = "Continentality (km)"
    )]
    pub continentality_km: f64,
    /// Height of ground upwind that halves the rain behind it.
    #[property(
        min = 1.0,
        max = 20000.0,
        step = 10.0,
        category = "Climate",
        label = "Rain shadow (m)"
    )]
    pub rain_shadow_m: f64,
    /// Ground under the datum is sea.
    #[property(category = "Climate")]
    pub ocean: bool,
    /// Size of the maps' texels at face centres.
    #[property(
        min = 0.1,
        max = 1000.0,
        step = 1.0,
        category = "Climate",
        label = "Map texel (km)"
    )]
    pub texel_km: f64,
}

impl VoxelClimate {
    /// The generator's climate as the component holds it. Field by field:
    /// a serde round trip would build `Self::default()` (`#[serde(default)]`),
    /// which is this.
    fn from_generator(c: helio_voxel_world::layers::Climate) -> Self {
        Self {
            maps: c.maps,
            pole: c.pole.map(|v| v as f32),
            latitude_deg: c.latitude_deg,
            equator_c: c.equator_c,
            pole_c: c.pole_c,
            lapse_c_per_km: c.lapse_c_per_km,
            snow_c: c.snow_c,
            wetness: c.wetness,
            continentality_km: c.continentality_km,
            rain_shadow_m: c.rain_shadow_m,
            ocean: c.ocean,
            texel_km: c.texel_km,
        }
    }
    /// Earth's: warm tropics, frozen poles, oceans, rain belts.
    pub fn earth() -> Self {
        Self::from_generator(helio_voxel_world::layers::Climate::earth())
    }
    /// `latitude_deg`'s climate everywhere, unbaked.
    pub fn uniform(latitude_deg: f64, wetness: f64) -> Self {
        Self::from_generator(helio_voxel_world::layers::Climate::uniform(
            latitude_deg,
            wetness,
        ))
    }
}

impl Default for VoxelClimate {
    fn default() -> Self {
        Self::earth()
    }
}

/// Cliff shapes (`volumes::Cliffs`): ledges, undercuts and overhangs on
/// steep ground.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Cliffs", category_color = "#A8826F")]
#[derive(pulsar_reflection::Reflectable)]
#[serde(default)]
pub struct VoxelCliffs {
    #[property(category = "Cliffs")]
    pub enabled: bool,
    /// Largest displacement along the surface's normal.
    #[property(
        min = 0.0,
        max = 40.0,
        step = 0.5,
        category = "Cliffs",
        label = "Depth (m)"
    )]
    pub depth_m: f64,
    /// Ledge spacing.
    #[property(
        min = 0.2,
        max = 100.0,
        step = 0.1,
        category = "Cliffs",
        label = "Strata (m)"
    )]
    pub strata_m: f64,
    /// Slope (rise over run) over which shapes fade in.
    #[property(
        min = 0.0,
        max = 10.0,
        step = 0.05,
        category = "Cliffs",
        label = "Slope from"
    )]
    pub slope_min: f64,
    #[property(
        min = 0.0,
        max = 10.0,
        step = 0.05,
        category = "Cliffs",
        label = "Slope to"
    )]
    pub slope_max: f64,
    /// Share of the displacement from 3D noise (the rest from strata).
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Cliffs",
        label = "Noise (share)"
    )]
    pub noise: f64,
    #[property(
        min = 0.1,
        max = 500.0,
        step = 0.1,
        category = "Cliffs",
        label = "Region size (km)"
    )]
    pub region_km: f64,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Cliffs",
        label = "Regions (share)"
    )]
    pub share: f64,
}

impl Default for VoxelCliffs {
    fn default() -> Self {
        Self::from_volumes(&volumes::Cliffs::default())
    }
}

impl VoxelCliffs {
    fn from_volumes(c: &volumes::Cliffs) -> Self {
        Self {
            enabled: c.enabled,
            depth_m: c.depth_m,
            strata_m: c.strata_m,
            slope_min: c.slope_min,
            slope_max: c.slope_max,
            noise: c.noise,
            region_km: c.region_km,
            share: c.share,
        }
    }
}

/// The terrain's volumetric shapes (`volumes::Volumes`, docs/volumes.md):
/// cave networks and cliff shapes.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[derive(pulsar_reflection::Reflectable)]
#[serde(default)]
pub struct VoxelVolumes {
    #[property]
    #[serde(default = "caves_before_metres")]
    pub caves: VoxelCaves,
    #[property]
    pub cliffs: VoxelCliffs,
}

/// A level saved without caves, or without any volumes, has the default ones
/// where they were then (`volumes::Caves::before_metres`).
fn caves_before_metres() -> VoxelCaves {
    VoxelCaves::from_volumes(&volumes::Caves::before_metres())
}

fn volumes_before_metres() -> VoxelVolumes {
    VoxelVolumes::from_volumes(&volumes::Volumes::before_metres())
}

impl Default for VoxelVolumes {
    fn default() -> Self {
        Self::from_volumes(&volumes::Volumes::default())
    }
}

impl VoxelVolumes {
    /// The engine's settings as the component holds them.
    pub fn from_volumes(v: &volumes::Volumes) -> Self {
        Self {
            caves: VoxelCaves::from_volumes(&v.caves),
            cliffs: VoxelCliffs::from_volumes(&v.cliffs),
        }
    }
}

/// An ordered terrain layer stack, its caves and cliff shapes and its
/// materials: the `helio.terrain` settings, edited as one value (the
/// inspector's stack editor), so a preset replaces all of it at once.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelTerrainStack {
    /// Applied in order; at most eight enabled, and eight more before its rivers.
    #[property]
    pub layers: Vec<VoxelTerrainLayer>,
    /// Caves and cliff shapes (docs/volumes.md).
    #[property]
    #[serde(default = "volumes_before_metres")]
    pub volumes: VoxelVolumes,
    #[property(label = "Material style")]
    pub materials: VoxelMaterialStyle,
    /// Temperature and moisture: the Earthlike snow and dry lands, rules'
    /// and features' climate ranges, and the maps rivers come from.
    #[property]
    pub climate: VoxelClimate,
    /// Depth of the soil (Earthlike, Layered) or regolith (Lunar).
    #[property(min = 0.0, max = 1000.0, step = 0.1, label = "Soil depth (m)")]
    pub soil_depth_m: f64,
    /// Layered: the surface, soil and rock materials (rock is also the
    /// Rules style's fallback).
    #[property]
    pub surface: VoxelMaterialRef,
    #[property]
    pub soil: VoxelMaterialRef,
    #[property]
    pub rock: VoxelMaterialRef,
    /// Rules style: tried in order, at most 16.
    #[property]
    pub rules: Vec<VoxelMaterialRule>,
    /// Places in the climate with their own ground and shape; no biomes:
    /// none.
    #[property]
    #[serde(skip_serializing_if = "VoxelBiomes::is_empty")]
    pub biomes: VoxelBiomes,
    /// A terrain rule graph (`.terrainrules`). When one is named, it decides
    /// the materials: the style and rules above are not used.
    #[property(label = "Rule graph")]
    pub rule_graph: VoxelRuleGraphPath,
}

impl Default for VoxelTerrainStack {
    fn default() -> Self {
        Self::earth()
    }
}

impl PartialEq for VoxelTerrainStack {
    fn eq(&self, other: &Self) -> bool {
        serde_json::to_value(self).ok() == serde_json::to_value(other).ok()
    }
}

fn serialize_terrain_stack_json(
    value: &VoxelTerrainStack,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_terrain_stack_json(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<VoxelTerrainStack> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

/// Registered for reflection; its inspector editor is the plugin's editor
/// crate's (`voxel_plugin::stack_editor`).
#[pulsar_reflection::pulsar_type(
    serialize_json_with = serialize_terrain_stack_json,
    deserialize_json_with = deserialize_terrain_stack_json
)]
type RegisteredVoxelTerrainStack = VoxelTerrainStack;

/// Settings of the layered terrain generator (`helio.terrain`): an ordered
/// stack of layers (continents, mountains, erosion, hills, craters,
/// basins, plateaus), cave networks, cliff shapes and materials. Any world is a stack:
/// an Earth-like planet, a cratered moon, a desert, a flat block world, or
/// one a game builds from a seed. It configures the [`VoxelTerrainComponent`]
/// on the same entity, whose seed varies it; its serialized form (the
/// stack's fields, flattened) is the generator's settings JSON.
#[engine_class(category = "Voxel/Terrain", clone, debug, serialize, deserialize)]
#[category("Terrain", category_color = "#6FA86F")]
#[serde(default)]
pub struct VoxelTerrainLayersComponent {
    #[serde(flatten)]
    #[property(category = "Terrain", label = "Terrain stack")]
    pub stack: VoxelTerrainStack,
}

impl Default for VoxelTerrainLayersComponent {
    fn default() -> Self {
        Self::earth()
    }
}

impl VoxelTerrainLayersComponent {
    pub fn earth() -> Self {
        Self {
            stack: VoxelTerrainStack::earth(),
        }
    }
    pub fn moon() -> Self {
        Self {
            stack: VoxelTerrainStack::moon(),
        }
    }
    pub fn desert() -> Self {
        Self {
            stack: VoxelTerrainStack::desert(),
        }
    }
    pub fn flat(height_m: f64) -> Self {
        Self {
            stack: VoxelTerrainStack::flat(height_m),
        }
    }
}

impl VoxelTerrainStack {
    /// The generator's presets by name.
    pub const PRESETS: [&'static str; TerrainLayers::PRESETS.len()] = TerrainLayers::PRESETS;

    /// A preset by name (case-insensitive).
    pub fn preset(name: &str) -> Option<Self> {
        TerrainLayers::preset(name).map(|layers| Self::from_generator(&layers))
    }

    /// The generator's stack as the component holds it. The struct itself
    /// field by field: a serde round trip of all of it would build
    /// `Self::default()` (`#[serde(default)]`), which is made by this.
    pub fn from_generator(layers: &TerrainLayers) -> Self {
        fn same<T: serde::de::DeserializeOwned>(value: &impl serde::Serialize) -> T {
            serde_json::to_value(value)
                .and_then(serde_json::from_value)
                .expect("the component has the generator's fields and names")
        }
        Self {
            layers: same(&layers.layers),
            volumes: VoxelVolumes::from_volumes(&layers.volumes),
            materials: same(&layers.materials),
            climate: VoxelClimate::from_generator(layers.climate.clone()),
            soil_depth_m: layers.soil_depth_m,
            surface: same(&layers.surface),
            soil: same(&layers.soil),
            rock: same(&layers.rock),
            rules: same(&layers.rules),
            biomes: if layers.biomes.is_empty() {
                VoxelBiomes::default()
            } else {
                same(&layers.biomes)
            },
            rule_graph: VoxelRuleGraphPath::default(),
        }
    }

    pub fn earth() -> Self {
        Self::from_generator(&TerrainLayers::earth())
    }

    pub fn desert() -> Self {
        Self::from_generator(&TerrainLayers::desert())
    }

    pub fn moon() -> Self {
        Self::from_generator(&TerrainLayers::moon())
    }

    /// Level ground at `height_m`: grass over a metre of dirt over stone.
    pub fn flat(height_m: f64) -> Self {
        Self::from_generator(&TerrainLayers::flat_at(height_m))
    }
}

#[pulsar_scenedb::component_methods]
impl VoxelTerrainComponent {
    #[world_method]
    fn paint_sample(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
        x: i64,
        y: i64,
        z: i64,
        material_slot: u8,
    ) -> Result<(), String> {
        validate_paint_slot(material_slot)?;
        edit_terrain_sample(world, entity, [x, y, z], material_slot)
    }

    #[world_method]
    fn paint_samples(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
        samples: Vec<[i64; 3]>,
        material_slot: u8,
    ) -> Result<(), String> {
        validate_paint_slot(material_slot)?;
        edit_terrain_samples(world, entity, &samples, material_slot)
    }

    #[world_method]
    fn erase_sample(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
        x: i64,
        y: i64,
        z: i64,
    ) -> Result<(), String> {
        edit_terrain_sample(world, entity, [x, y, z], 0)
    }

    #[world_method]
    fn erase_samples(
        world: &mut pulsar_scenedb::World,
        entity: pulsar_scenedb::Entity,
        samples: Vec<[i64; 3]>,
    ) -> Result<(), String> {
        edit_terrain_samples(world, entity, &samples, 0)
    }
}

fn edit_terrain_sample(
    world: &mut pulsar_scenedb::World,
    entity: pulsar_scenedb::Entity,
    xyz: [i64; 3],
    material_slot: u8,
) -> Result<(), String> {
    edit_terrain_samples(world, entity, &[xyz], material_slot)
}

fn edit_terrain_samples(
    world: &mut pulsar_scenedb::World,
    entity: pulsar_scenedb::Entity,
    samples: &[[i64; 3]],
    material_slot: u8,
) -> Result<(), String> {
    let component = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or_else(|| "voxel terrain component is absent".to_string())?;
    if !component.enabled || !component.editable {
        return Err("voxel terrain is disabled or not editable".into());
    }
    // Sample (x, y, z) is the block at ((x, y, z) + 0.5) voxels from the
    // origin, and the slot is a terrain material id: an edit in the journal.
    let grid = crate::world::entity_grid(world, entity, component)?;
    let voxel = grid.voxel_size();
    let edits = samples
        .iter()
        .map(|s| {
            let p =
                glam::DVec3::new(s[0] as f64 + 0.5, s[1] as f64 + 0.5, s[2] as f64 + 0.5) * voxel;
            crate::world::block_edit(&grid, p, u32::from(material_slot))
        })
        .collect();
    crate::world::append_edits(world, entity, edits)
}

fn validate_paint_slot(material_slot: u8) -> Result<(), String> {
    if material_slot == 0 {
        Err("material slot 0 is reserved for erase operations".into())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_reflection::EngineClass;

    #[test]
    fn climates_and_stacks_construct() {
        // `VoxelClimate`'s default is Earth's, built from the generator's:
        // not through serde, whose `#[serde(default)]` asks for the default.
        assert_eq!(VoxelClimate::default().snow_c, VoxelClimate::earth().snow_c);
        assert_eq!(VoxelTerrainStack::earth().climate.equator_c, 28.0);
        let _ = VoxelTerrainLayersComponent::default();
        for name in VoxelTerrainStack::PRESETS {
            assert!(VoxelTerrainStack::preset(name).is_some(), "{name}");
        }
        use helio_voxel_world::layers::Climate;
        for generator in [Climate::earth(), Climate::uniform(25.0, 0.2)] {
            let c = VoxelClimate::from_generator(generator.clone());
            assert_eq!(
                serde_json::to_value(&c).unwrap(),
                serde_json::to_value(Climate {
                    pole: c.pole.map(f64::from),
                    ..generator
                })
                .unwrap(),
                "every field carried over"
            );
            assert_eq!(c.pole, generator.pole.map(|v| v as f32));
        }
        // The component's presets are the generator's, exactly.
        for name in TerrainLayers::PRESETS {
            let generator = TerrainLayers::preset(name).unwrap();
            let component = VoxelTerrainStack::preset(name).unwrap();
            let parsed: TerrainLayers =
                serde_json::from_value(serde_json::to_value(&component).unwrap()).unwrap();
            assert_eq!(parsed, generator, "{name}");
        }
    }

    #[test]
    fn older_terrains_load_and_drop_their_chunk_fields() {
        // A level saved before the world description: chunk-domain fields,
        // a renderer and a palette.
        let mut value = serde_json::to_value(VoxelTerrainComponent::planet(1_737_400.0)).unwrap();
        let object = value.as_object_mut().unwrap();
        for field in ["air", "air_density", "air_tint", "air_haze"] {
            object.remove(field);
        }
        object.insert("domain_mode".into(), 1.into());
        object.insert("chunk_edge_voxels".into(), 8.into());
        object.insert("max_chunk_lod".into(), 16.into());
        object.insert("lod_scale".into(), 2.into());
        object.insert("renderer_id".into(), "helio.voxel-terrain".into());
        object.insert("material_ids".into(), serde_json::json!([0, 1]));
        object.insert("bounds_max_x".into(), 64.0.into());
        let restored: VoxelTerrainComponent = serde_json::from_value(value).unwrap();
        assert_eq!(restored.planet_radius, 1_737_400.0);
        assert_eq!(restored.air, VoxelAir::Custom, "the authored sky stays");
        assert_eq!(
            (restored.air_density, restored.air_tint, restored.air_haze),
            (1.0, [1.0; 3], 1.0)
        );
        let saved = serde_json::to_value(&restored).unwrap();
        for field in [
            "domain_mode",
            "chunk_edge_voxels",
            "max_chunk_lod",
            "lod_scale",
            "renderer_id",
            "material_ids",
            "bounds_max_x",
            "payloads",
        ] {
            assert!(saved.get(field).is_none(), "{field} is not saved");
        }
        let properties = restored.get_properties();
        for field in [
            "air",
            "air_density",
            "air_tint",
            "air_haze",
            "shape",
            "planet_radius",
            "voxel_size",
            "seed",
            "editable",
        ] {
            assert!(
                properties.iter().any(|property| property.name == field),
                "{field} is a property"
            );
        }
    }

    #[test]
    fn air_names_round_trip() {
        for name in VoxelAir::NAMES {
            assert_eq!(VoxelAir::from_name(name).unwrap().name(), name);
        }
        assert_eq!(VoxelAir::from_name("Mars"), Some(VoxelAir::Thin));
        assert_eq!(VoxelAir::from_name("vacuum"), None);
    }
}
