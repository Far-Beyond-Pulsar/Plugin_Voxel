//! A terrain's own materials (`VoxelTerrainComponent::materials`): the
//! list a level extends the built-in ones with, and restyles them by.
//!
//! Every material of a voxel world is a number
//! (`helio_voxel_world::terrain::material`): the built-in ones have
//! names and looks every world shares, a level's own take the free numbers
//! after them. An entry gives its number the scene materials its faces show
//! (top, sides, bottom), a tile size, and for a number of its own, or when
//! it restyles a built-in one, a look: a colour and how it varies over the
//! land, roughness, metal, light let through and light given off. What says
//! which material (a layer, a rule, the sculpt tool) holds a
//! [`VoxelMaterialRef`], saved as the material's name or number.
//!
//! [`terrain_appearance`] is the look they describe over the generator's
//! own; which scene materials are drawn, and their mean colours, are kept
//! by `crate::ground_look`.

use std::collections::BTreeMap;
use std::sync::Mutex;

use engine_class_derive::engine_class;
use helio_component::components::reflected_list::ReflectedListItem;
use helio_voxel_world::terrain::{MATERIALS, MaterialAppearance, TerrainAppearance, material};

/// A terrain material: its number, a built-in one or one the terrain's list
/// adds. Saved as the built-in name (`"Grass"`) or the number (`"40"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoxelMaterialRef(pub u32);

impl Default for VoxelMaterialRef {
    fn default() -> Self {
        Self(material::GRASS)
    }
}

impl std::fmt::Display for VoxelMaterialRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&material::reference(self.0))
    }
}

impl std::str::FromStr for VoxelMaterialRef {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        material::from_name(text)
            .map(Self)
            .ok_or_else(|| format!("unknown terrain material {text:?}"))
    }
}

impl serde::Serialize for VoxelMaterialRef {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for VoxelMaterialRef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

pub(crate) fn to_json<T: serde::Serialize>(
    value: &T,
) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    serde_json::to_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::SerializationFailed(e.to_string()))
}

pub(crate) fn from_json<T: serde::de::DeserializeOwned>(
    value: serde_json::Value,
) -> pulsar_reflection::ReflectResult<T> {
    serde_json::from_value(value)
        .map_err(|e| pulsar_reflection::ReflectError::DeserializationFailed(e.to_string()))
}

/// Registered for reflection; its picker is the plugin's editor crate's
/// (`voxel_editor::material_editor`).
#[pulsar_reflection::pulsar_type(
    serialize_json_with = to_json::<VoxelMaterialRef>,
    deserialize_json_with = from_json::<VoxelMaterialRef>
)]
#[allow(dead_code)]
type RegisteredVoxelMaterialRef = VoxelMaterialRef;

pulsar_world_registry::asset_path_type! {
    /// A scene material a voxel material shows: a material document or a
    /// shader-graph material's folder. Its picker is the plugin's editor
    /// crate's.
    pub VoxelMaterialPath, editor = elsewhere, extensions = ["mat"]
}

/// One entry of a terrain's material list.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct VoxelMaterial {
    /// Which material this is: a built-in one, which every world has, or a
    /// number of the terrain's own.
    #[property]
    pub material: VoxelMaterialRef,
    /// What the terrain's own material is called.
    #[property]
    pub name: String,
    /// The scene material it shows, on every face without its own (none:
    /// plain colour).
    #[property]
    pub texture: VoxelMaterialPath,
    #[property]
    pub side_texture: VoxelMaterialPath,
    #[property]
    pub bottom_texture: VoxelMaterialPath,
    /// How much ground one repeat of the textures covers.
    #[property(min = 0.1, max = 1000.0, step = 0.1, label = "Texture size (m)")]
    pub tile_m: f32,
    /// Show another part of the texture every metre or so, so its marks do
    /// not repeat in rows: for soil, grass and rock, not for planks or bricks.
    #[property(label = "Break up repeats")]
    pub scatter: bool,
    /// Take the colour from the texture, so near ground, far ground and the
    /// light it bounces agree with it. Off: the texture is tinted to the
    /// material's own colour.
    #[property]
    pub colour_from_texture: bool,
    /// Give a built-in material another look than its own.
    #[property]
    pub restyle: bool,
    #[property]
    pub colour: [f32; 4],
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub roughness: f32,
    #[property(min = 0.0, max = 1.0, step = 0.01)]
    pub metallic: f32,
    /// Whether its colour varies over the land, from dry to lush patches.
    #[property]
    pub varies: bool,
    #[property]
    pub dry_colour: [f32; 4],
    #[property]
    pub middle_colour: [f32; 4],
    #[property]
    pub lush_colour: [f32; 4],
    /// The share of the light on one side that leaves the other (leaves).
    #[property(min = 0.0, max = 1.0, step = 0.01, label = "Light let through")]
    pub transmission: f32,
    /// Light it gives off: its colour times this.
    #[property(min = 0.0, max = 64.0, step = 0.1, label = "Glow")]
    pub emission: f32,
}

impl Default for VoxelMaterial {
    fn default() -> Self {
        let grey = [0.5, 0.5, 0.5, 1.0];
        Self {
            material: VoxelMaterialRef::default(),
            name: String::new(),
            texture: VoxelMaterialPath::default(),
            side_texture: VoxelMaterialPath::default(),
            bottom_texture: VoxelMaterialPath::default(),
            tile_m: 2.0,
            scatter: false,
            colour_from_texture: true,
            restyle: false,
            colour: grey,
            roughness: 0.9,
            metallic: 0.0,
            varies: false,
            dry_colour: grey,
            middle_colour: grey,
            lush_colour: grey,
            transmission: 0.0,
            emission: 0.0,
        }
    }
}

impl PartialEq for VoxelMaterial {
    fn eq(&self, other: &Self) -> bool {
        self.material == other.material
            && self.name == other.name
            && self.texture == other.texture
            && self.side_texture == other.side_texture
            && self.bottom_texture == other.bottom_texture
            && self.tile_m == other.tile_m
            && self.scatter == other.scatter
            && self.colour_from_texture == other.colour_from_texture
            && self.restyle == other.restyle
            && self.look() == other.look()
            && self.varies == other.varies
            && [self.dry_colour, self.middle_colour, self.lush_colour]
                == [other.dry_colour, other.middle_colour, other.lush_colour]
    }
}

impl VoxelMaterial {
    /// The terrain's own material `id`, named `name`.
    pub fn own(id: u32, name: impl Into<String>) -> Self {
        Self {
            material: VoxelMaterialRef(id),
            name: name.into(),
            ..Self::default()
        }
    }

    /// Material `id` with the look `look`.
    pub fn styled(id: u32, look: &MaterialAppearance) -> Self {
        let opaque = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
        let [r, g, b, roughness] = look.colour;
        let patches = look.patches.unwrap_or([[r, g, b]; 3]);
        Self {
            material: VoxelMaterialRef(id),
            restyle: true,
            colour: [r, g, b, 1.0],
            roughness,
            metallic: look.metallic,
            varies: look.patches.is_some(),
            dry_colour: opaque(patches[0]),
            middle_colour: opaque(patches[1]),
            lush_colour: opaque(patches[2]),
            transmission: look.transmission,
            emission: look.emission,
            ..Self::default()
        }
    }

    /// It with the look `look`, its name, textures and number as they are.
    #[must_use]
    pub fn with_look(self, look: &MaterialAppearance) -> Self {
        Self {
            name: self.name,
            texture: self.texture,
            side_texture: self.side_texture,
            bottom_texture: self.bottom_texture,
            tile_m: self.tile_m,
            scatter: self.scatter,
            colour_from_texture: self.colour_from_texture,
            ..Self::styled(self.material.0, look)
        }
    }

    /// Whether it is one of the terrain's own materials, not a built-in one.
    pub fn is_own(&self) -> bool {
        self.material.0 >= material::COUNT
    }

    /// Whether its look is the entry's, not the built-in material's.
    pub fn has_look(&self) -> bool {
        self.restyle || self.is_own()
    }

    /// The look the entry's fields describe.
    pub fn look(&self) -> MaterialAppearance {
        let rgb = |c: [f32; 4]| [c[0], c[1], c[2]];
        MaterialAppearance {
            colour: [
                self.colour[0],
                self.colour[1],
                self.colour[2],
                self.roughness,
            ],
            metallic: self.metallic,
            patches: self
                .varies
                .then(|| [self.dry_colour, self.middle_colour, self.lush_colour].map(rgb)),
            transmission: self.transmission,
            emission: self.emission,
        }
    }

    /// The scene materials its top, sides and bottom show (empty: none).
    pub fn face_textures(&self) -> [&str; 3] {
        let or_all = |own: &'_ VoxelMaterialPath| own.trim().is_empty();
        let all = self.texture.trim();
        [
            all,
            if or_all(&self.side_texture) {
                all
            } else {
                self.side_texture.trim()
            },
            if or_all(&self.bottom_texture) {
                all
            } else {
                self.bottom_texture.trim()
            },
        ]
    }

    /// Whether its card shows the field `name`.
    pub fn reads(&self, name: &str) -> bool {
        let textured = self.face_textures().iter().any(|path| !path.is_empty());
        match name {
            "name" => self.is_own(),
            "restyle" => !self.is_own(),
            "tile_m" | "scatter" | "colour_from_texture" => textured,
            "colour" | "roughness" | "metallic" | "varies" | "transmission" | "emission" => {
                self.has_look()
            }
            "dry_colour" | "middle_colour" | "lush_colour" => self.has_look() && self.varies,
            _ => true,
        }
    }
}

/// The first number `materials` leaves free for another own material.
pub fn free_material(materials: &[VoxelMaterial]) -> Option<u32> {
    (material::COUNT..MATERIALS as u32)
        .find(|id| !materials.iter().any(|entry| entry.material.0 == *id))
}

impl ReflectedListItem for VoxelMaterial {
    const CLASS_NAME: &'static str = "VoxelMaterial";
    const NOUN: &'static str = "material";
    const MAX_ITEMS: usize = MATERIALS - 1;

    fn title(&self, _index: usize) -> String {
        if self.is_own() && !self.name.trim().is_empty() {
            format!("{} ({})", self.name.trim(), self.material)
        } else {
            self.material.to_string()
        }
    }

    /// A material of the terrain's own, at the first free number.
    fn added(items: &[Self]) -> Self {
        free_material(items).map_or_else(Self::default, |id| Self::own(id, ""))
    }

    fn shows(&self, prop: &pulsar_reflection::PropertyMetadata) -> bool {
        self.reads(prop.name)
    }

    /// A built-in material's restyling starts from its own look.
    fn apply_edit(&mut self, edited: Self) -> bool {
        let starts = edited.restyle && !self.restyle && !edited.is_own();
        *self = edited;
        if starts {
            let look = &TerrainAppearance::default().materials[self.material.0 as usize];
            *self = std::mem::take(self).with_look(look);
        }
        starts
    }
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = to_json::<VoxelMaterial>,
    deserialize_json_with = from_json::<VoxelMaterial>
)]
#[allow(dead_code)]
type RegisteredVoxelMaterial = VoxelMaterial;

// The list as a property value, compared by the properties card (see
// `features`' registration of its own list).
pulsar_reflection::inventory::submit! {
    pulsar_reflection::RuntimeTypeRegistration {
        type_info: <Vec<VoxelMaterial> as pulsar_reflection::Reflectable>::type_info,
        serialize_json: |value: &dyn std::any::Any| {
            let materials = value.downcast_ref::<Vec<VoxelMaterial>>().ok_or_else(|| {
                pulsar_reflection::ReflectError::TypeMismatch {
                    expected: "Vec<VoxelMaterial>",
                    found: format!("{:?}", value.type_id()),
                }
            })?;
            to_json(materials)
        },
        deserialize_json: |value: serde_json::Value| {
            from_json::<Vec<VoxelMaterial>>(value)
                .map(|materials| Box::new(materials) as Box<dyn std::any::Any>)
        },
    }
}

/// How strongly a terrain's ground shows its detail, over its generator's
/// own (1): what `TerrainAppearance::detail` is multiplied by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundDetail(pub [f32; 4]);

impl Default for GroundDetail {
    fn default() -> Self {
        Self([1.0; 4])
    }
}

/// `own`, the generator's look, as `materials` and `detail` change it.
pub fn terrain_appearance(
    mut own: TerrainAppearance,
    materials: &[VoxelMaterial],
    detail: GroundDetail,
) -> TerrainAppearance {
    for entry in materials {
        if entry.has_look() && material::is_solid(entry.material.0) {
            own.materials[entry.material.0 as usize] = entry.look();
        }
    }
    for (value, scale) in own.detail.iter_mut().zip(detail.0) {
        *value = (*value * scale.max(0.0)).min(1.0);
    }
    own
}

/// What material `id` is called on a terrain with `materials`: its own
/// name there, the built-in one, or its number.
pub fn name_of(materials: &[VoxelMaterial], id: u32) -> String {
    materials
        .iter()
        .find(|entry| entry.material.0 == id && entry.is_own() && !entry.name.trim().is_empty())
        .map_or_else(
            || material::reference(id),
            |entry| entry.name.trim().to_owned(),
        )
}

/// What a cubic metre of material `id` weighs, in kilograms, for the bodies
/// made of it; a level's own materials are as heavy as rock.
pub fn density(id: u32) -> f64 {
    match id {
        material::GRASS | material::DIRT | material::DRY_GRASS => 1500.0,
        material::SAND | material::REGOLITH | material::MARE | material::EJECTA => 1600.0,
        material::SNOW => 300.0,
        material::ICE => 917.0,
        material::WATER => 1000.0,
        material::GRAVEL | material::CLAY | material::BRICK => 1800.0,
        material::SANDSTONE => 2300.0,
        material::BASALT | material::DARK_STONE | material::LAVA => 2900.0,
        material::WOOD | material::PLANKS | material::BIRCH_BARK | material::DRY_WOOD => 700.0,
        material::LEAVES | material::NEEDLES | material::SAGE => 150.0,
        _ => 2700.0,
    }
}

/// What the built-in materials are to walk on, to hit and to hear through, in
/// id order after air: the surface types that physics materials name too.
const SURFACES: [&str; material::NAMES.len()] = [
    "grass",
    "dirt",
    "stone",
    "sand",
    "snow",
    // Water: cells of it are no body of water.
    pulsar_solids::UNNAMED,
    "gravel",
    // Sandstone and dark stone.
    "stone",
    "stone",
    "wood",
    // Leaves.
    "grass",
    // Clay.
    "mud",
    // Brick.
    "stone",
    // Planks.
    "wood",
    // Cobble.
    "stone",
    // The Moon's: dust, dust, rubble, and rock.
    "sand",
    "sand",
    "gravel",
    "stone",
    "stone",
    "stone",
    // Needles, birch bark, sage, dry wood, dry grass.
    "grass",
    "wood",
    "grass",
    "wood",
    "grass",
    "ice",
    // Lava that went cold.
    "stone",
];

/// The surface type of material `id` ([`pulsar_solids::Solid::surface`]). A
/// terrain's own materials have none.
pub fn surface_of(id: u32) -> &'static str {
    let index = (id as usize).checked_sub(1);
    index
        .and_then(|index| SURFACES.get(index).copied())
        .unwrap_or(pulsar_solids::UNNAMED)
}

/// The built-in solid materials: their numbers and names.
pub fn built_in() -> impl Iterator<Item = (u32, &'static str)> {
    (1..).zip(material::NAMES)
}

/// The own materials of the terrains this process last stepped, for pickers
/// that are handed a material and no terrain.
static OWN_NAMES: Mutex<BTreeMap<u32, String>> = Mutex::new(BTreeMap::new());

/// The materials the terrains in hand add, by number, with their names
/// (empty: none given). A hint for pickers; what a terrain shows is its own
/// list.
pub fn own_names() -> Vec<(u32, String)> {
    let names = OWN_NAMES.lock().unwrap_or_else(|p| p.into_inner());
    names.iter().map(|(id, name)| (*id, name.clone())).collect()
}

#[cfg(feature = "gpu")]
pub(crate) fn set_own_names<'a>(lists: impl Iterator<Item = &'a [VoxelMaterial]>) {
    let names = lists
        .flatten()
        .filter(|entry| entry.is_own())
        .map(|entry| (entry.material.0, entry.name.trim().to_owned()))
        .collect();
    *OWN_NAMES.lock().unwrap_or_else(|p| p.into_inner()) = names;
}

/// The solid materials a terrain with `materials` offers, in number order:
/// the built-in ones and its own.
pub fn offered(materials: &[VoxelMaterial]) -> Vec<u32> {
    let mut ids: Vec<u32> = (1..material::COUNT)
        .chain(
            materials
                .iter()
                .map(|entry| entry.material.0)
                .filter(|id| *id >= material::COUNT && material::is_solid(*id)),
        )
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reference_is_saved_as_its_name_or_number() {
        for (id, text) in [(material::GRASS, "\"Grass\""), (40, "\"40\"")] {
            let json = serde_json::to_string(&VoxelMaterialRef(id)).unwrap();
            assert_eq!(json, text);
            assert_eq!(
                serde_json::from_str::<VoxelMaterialRef>(&json).unwrap().0,
                id
            );
        }
        assert!(serde_json::from_str::<VoxelMaterialRef>("\"Cheese\"").is_err());
    }

    #[test]
    fn an_added_material_takes_the_first_free_number() {
        let first = VoxelMaterial::added(&[]);
        assert_eq!(first.material.0, material::COUNT);
        let list = [first, VoxelMaterial::own(material::COUNT + 2, "Lava")];
        assert_eq!(VoxelMaterial::added(&list).material.0, material::COUNT + 1);
        let full: Vec<_> = (material::COUNT..MATERIALS as u32)
            .map(|id| VoxelMaterial::own(id, ""))
            .collect();
        assert_eq!(free_material(&full), None);
    }

    /// A texture alone keeps a built-in material's look; restyling starts
    /// from it and replaces it; an own material is all its entry's.
    #[test]
    fn entries_restyle_and_extend_the_generators_look() {
        let own = TerrainAppearance::default();
        let textured = VoxelMaterial {
            texture: VoxelMaterialPath("grass.material".into()),
            ..VoxelMaterial::default()
        };
        assert_eq!(
            terrain_appearance(
                own.clone(),
                std::slice::from_ref(&textured),
                GroundDetail::default()
            ),
            own
        );

        let mut restyled = textured.clone();
        assert!(restyled.apply_edit(VoxelMaterial {
            restyle: true,
            ..textured.clone()
        }));
        assert_eq!(restyled.texture, textured.texture);
        assert_eq!(restyled.look(), own.materials[material::GRASS as usize]);
        restyled.colour = [1.0, 0.0, 0.0, 1.0];
        let lava = VoxelMaterial {
            emission: 4.0,
            ..VoxelMaterial::own(40, "Lava")
        };
        let list = [restyled, lava];
        let look = terrain_appearance(own.clone(), &list, GroundDetail([1.0, 0.5, 0.0, 9.0]));
        assert_eq!(look.materials[1].colour[..3], [1.0, 0.0, 0.0]);
        assert_eq!(look.materials[40].emission, 4.0);
        assert_eq!(look.materials[2], own.materials[2]);
        assert_eq!(look.detail[1], own.detail[1] * 0.5);
        assert_eq!(look.detail[2..], [0.0, 1.0]);
        assert_eq!(name_of(&list, 40), "Lava");
        assert_eq!(name_of(&list, 1), "Grass");
        assert_eq!(name_of(&list, 41), "41");
        assert_eq!(offered(&list).last(), Some(&40));
        assert_eq!(offered(&list).len(), material::COUNT as usize);
    }

    #[test]
    fn faces_without_a_texture_of_their_own_show_the_materials() {
        let entry = VoxelMaterial {
            texture: VoxelMaterialPath("a".into()),
            side_texture: VoxelMaterialPath("b".into()),
            ..VoxelMaterial::default()
        };
        assert_eq!(entry.face_textures(), ["a", "b", "a"]);
        assert!(entry.reads("tile_m") && entry.reads("scatter") && !entry.reads("colour"));
        assert!(!VoxelMaterial::default().reads("tile_m"));
        assert!(VoxelMaterial::own(50, "x").reads("colour"));
    }
}
