//! Blocks that are no cubes: slabs, stairs, panels and posts
//! (`VoxelTerrainComponent::block_shapes`).
//!
//! A shaped block is a material of its own, one number for each material, form
//! and way it faces, so cells, edits, saves and everything that reads them
//! stay as they are: a terrain's list says which number is what, as a palette
//! of block states does. The sculpt tool and `set_block_shape` add what they
//! place to the list ([`shape_material`]), counting down from the last number
//! while a terrain's own materials count up. An entry that blocks were built
//! with has to stay as it is.
//!
//! What a number is shaped like goes to the world
//! (`helio_voxel_world::shape::BlockShapes`), what it looks like is its
//! material's look ([`shown_materials`]).

use engine_class_derive::engine_class;
use helio_component::components::reflected_list::ReflectedListItem;
use helio_voxel_world::shape::{BlockShape, BlockShapes};
use helio_voxel_world::terrain::{MATERIALS, TerrainAppearance, material};

use crate::materials::{VoxelMaterial, VoxelMaterialRef, from_json, name_of, to_json};

/// What part of its cell a block fills.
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
pub enum VoxelBlockForm {
    /// The lower half.
    #[default]
    Slab,
    /// A slab with a step over half of it.
    Stairs,
    /// Stairs around an outer corner: a step over a quarter of it.
    CornerStairs,
    /// Half a block, standing.
    Panel,
    /// A quarter of a block, standing.
    Post,
}

impl VoxelBlockForm {
    pub const ALL: [Self; 5] = [
        Self::Slab,
        Self::Stairs,
        Self::CornerStairs,
        Self::Panel,
        Self::Post,
    ];

    /// Its name, as scripts give it.
    pub fn name(self) -> &'static str {
        ["slab", "stairs", "corner_stairs", "panel", "post"][self as usize]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|form| form.name() == name)
    }

    /// The form as placed: its high side is turned from the grid's first axis
    /// towards its second by `quarters`.
    pub fn placed(self, quarters: u32, upside_down: bool) -> BlockShape {
        let shape = match self {
            Self::Slab => BlockShape::SLAB,
            Self::Stairs => BlockShape::STAIRS,
            Self::CornerStairs => BlockShape::CORNER_STAIRS,
            Self::Panel => BlockShape::PANEL,
            Self::Post => BlockShape::POST,
        };
        let turned = shape.turned(quarters);
        if upside_down {
            turned.flipped()
        } else {
            turned
        }
    }
}

/// One entry of a terrain's block shapes: what blocks of material `block` are.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
#[derive(PartialEq)]
pub struct VoxelBlockShape {
    /// The number blocks of this shape have.
    #[property(label = "Block number")]
    pub block: VoxelMaterialRef,
    /// The material they look like.
    #[property]
    pub material: VoxelMaterialRef,
    #[property]
    pub form: VoxelBlockForm,
    /// Which of four ways it faces.
    #[property(min = 0, max = 3, step = 1, label = "Quarter turns")]
    pub turns: i32,
    #[property]
    pub upside_down: bool,
}

impl Default for VoxelBlockShape {
    fn default() -> Self {
        Self {
            block: VoxelMaterialRef(LAST),
            material: VoxelMaterialRef(material::STONE),
            form: VoxelBlockForm::Slab,
            turns: 0,
            upside_down: false,
        }
    }
}

/// The number a terrain's first shape takes.
const LAST: u32 = MATERIALS as u32 - 1;

impl VoxelBlockShape {
    pub fn shape(&self) -> BlockShape {
        let quarters = self.turns.rem_euclid(4) as u32;
        self.form.placed(quarters, self.upside_down)
    }

    /// Whether its number is one the built-in materials leave free.
    fn holds(&self) -> bool {
        (material::COUNT..=LAST).contains(&self.block.0)
    }
}

/// The last number neither list has: where the next shape goes.
fn free_block(materials: &[VoxelMaterial], shapes: &[VoxelBlockShape]) -> Option<u32> {
    let taken = |id: u32| {
        let own = materials.iter().any(|entry| entry.material.0 == id);
        own || shapes.iter().any(|entry| entry.block.0 == id)
    };
    (material::COUNT..=LAST).rev().find(|id| !taken(*id))
}

impl ReflectedListItem for VoxelBlockShape {
    const CLASS_NAME: &'static str = "VoxelBlockShape";
    const NOUN: &'static str = "block shape";
    const MAX_ITEMS: usize = MATERIALS - material::COUNT as usize;

    fn title(&self, _index: usize) -> String {
        format!(
            "{} {} ({})",
            self.material,
            self.form.name().replace('_', " "),
            self.block
        )
    }

    fn added(items: &[Self]) -> Self {
        let block = free_block(&[], items).map_or_else(Default::default, VoxelMaterialRef);
        Self {
            block,
            ..Self::default()
        }
    }
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = to_json::<VoxelBlockShape>,
    deserialize_json_with = from_json::<VoxelBlockShape>
)]
#[allow(dead_code)]
type RegisteredVoxelBlockShape = VoxelBlockShape;

// The list as a property value, as `materials` has its own.
pulsar_reflection::inventory::submit! {
    pulsar_reflection::RuntimeTypeRegistration {
        type_info: <Vec<VoxelBlockShape> as pulsar_reflection::Reflectable>::type_info,
        serialize_json: |value: &dyn std::any::Any| {
            let shapes = value.downcast_ref::<Vec<VoxelBlockShape>>().ok_or_else(|| {
                pulsar_reflection::ReflectError::TypeMismatch {
                    expected: "Vec<VoxelBlockShape>",
                    found: format!("{:?}", value.type_id()),
                }
            })?;
            to_json(shapes)
        },
        deserialize_json: |value: serde_json::Value| {
            from_json::<Vec<VoxelBlockShape>>(value)
                .map(|shapes| Box::new(shapes) as Box<dyn std::any::Any>)
        },
    }
}

/// The shapes a world has from `entries`.
pub fn block_shapes(entries: &[VoxelBlockShape]) -> BlockShapes {
    let held = entries.iter().filter(|entry| entry.holds());
    BlockShapes::new(held.map(|entry| (entry.block.0, entry.shape())))
}

/// The entry of `entries` for blocks of `id`, if they are shaped.
pub fn entry_of(entries: &[VoxelBlockShape], id: u32) -> Option<&VoxelBlockShape> {
    entries
        .iter()
        .rfind(|entry| entry.block.0 == id && entry.holds())
}

/// `materials` and, after them, what the blocks of `shapes` show: the look
/// and textures of the material each is made of, under its own number.
pub fn shown_materials(
    materials: &[VoxelMaterial],
    shapes: &[VoxelBlockShape],
) -> Vec<VoxelMaterial> {
    let mut shown = materials.to_vec();
    if shapes.is_empty() {
        return shown;
    }
    let built_in = TerrainAppearance::default().materials;
    for entry in shapes.iter().filter(|entry| entry.holds()) {
        let of = entry.material.0;
        let listed = materials.iter().rev().find(|m| m.material.0 == of);
        let mut material = listed.cloned().unwrap_or_default();
        if !listed.is_some_and(VoxelMaterial::has_look)
            && let Some(look) = built_in.get(of as usize)
        {
            material = material.with_look(look);
        }
        material.material = entry.block;
        material.name = format!(
            "{} {}",
            name_of(materials, of),
            entry.form.name().replace('_', " ")
        );
        shown.push(material);
    }
    shown
}

/// Gives the blocks of `shapes` the look `looks` has of what they are made of.
pub fn share_looks(looks: &mut TerrainAppearance, shapes: &[VoxelBlockShape]) {
    for entry in shapes.iter().filter(|entry| entry.holds()) {
        if let Some(look) = looks.materials.get(entry.material.0 as usize).copied() {
            looks.materials[entry.block.0 as usize] = look;
        }
    }
}

/// The number of blocks of `material` in the form `form`, facing `quarters`
/// and maybe upside down: of `shapes`, which it is added to where missing.
/// Another block's number for `material` means what that block is made of.
pub fn shape_material(
    materials: &[VoxelMaterial],
    shapes: &mut Vec<VoxelBlockShape>,
    material: u32,
    form: VoxelBlockForm,
    quarters: u32,
    upside_down: bool,
) -> Result<u32, String> {
    let material = entry_of(shapes, material).map_or(material, |entry| entry.material.0);
    if !material::is_solid(material) {
        return Err(format!(
            "material {material} is not a solid terrain material"
        ));
    }
    let shape = form.placed(quarters, upside_down);
    let same = |entry: &&VoxelBlockShape| {
        entry.holds() && entry.material.0 == material && entry.shape() == shape
    };
    if let Some(entry) = shapes.iter().find(same) {
        return Ok(entry.block.0);
    }
    let block = free_block(materials, shapes).ok_or_else(|| {
        format!(
            "the terrain has no number left for another block shape ({} are taken)",
            shapes.len()
        )
    })?;
    // Turning a slab changes nothing: the fewest turns that make the shape.
    let turns = (0..4).find(|turns| form.placed(*turns, upside_down) == shape);
    shapes.push(VoxelBlockShape {
        block: VoxelMaterialRef(block),
        material: VoxelMaterialRef(material),
        form,
        turns: turns.unwrap_or_default() as i32,
        upside_down,
    });
    Ok(block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxelMaterialPath;

    /// A shape is added once, whichever way says it, from the last number
    /// down, and never at one that is taken.
    #[test]
    fn a_shape_takes_one_number() {
        let own = [VoxelMaterial::own(LAST - 1, "Marble")];
        let mut shapes = Vec::new();
        let mut add = |material, form, quarters, flipped| {
            shape_material(&own, &mut shapes, material, form, quarters, flipped).unwrap()
        };
        let slab = add(material::STONE, VoxelBlockForm::Slab, 0, false);
        assert_eq!(slab, LAST);
        assert_eq!(add(material::STONE, VoxelBlockForm::Slab, 3, false), slab);
        let hung = add(material::STONE, VoxelBlockForm::Slab, 0, true);
        assert_eq!(hung, LAST - 2);
        let stairs = add(slab, VoxelBlockForm::Stairs, 1, false);
        assert_eq!(stairs, LAST - 3);
        let turned = add(material::STONE, VoxelBlockForm::Stairs, 2, false);
        assert_eq!(turned, LAST - 4);
        assert!(shape_material(&own, &mut shapes, 0, VoxelBlockForm::Slab, 0, false).is_err());

        let world = block_shapes(&shapes);
        assert_eq!(world.of(slab), BlockShape::SLAB);
        assert_eq!(world.of(hung), BlockShape::SLAB.flipped());
        assert_eq!(world.of(stairs), BlockShape::STAIRS.turned(1));
        assert_eq!(world.of(LAST - 1), BlockShape::CUBE);
        assert_eq!(shapes[2].material.0, material::STONE);
        // They are what is saved.
        let json = serde_json::to_value(&shapes).unwrap();
        assert_eq!(json[1]["material"], "Stone");
        assert_eq!(
            serde_json::from_value::<Vec<VoxelBlockShape>>(json).unwrap(),
            shapes
        );
        // Until none is left.
        let every = (0..MATERIALS as u32).map(|id| VoxelMaterial::own(id, ""));
        let full: Vec<_> = every.collect();
        let more = shape_material(&full, &mut shapes, 1, VoxelBlockForm::Post, 0, false);
        assert!(more.is_err());
    }

    /// A shaped block looks like its material: the built-in look, or what the
    /// terrain gives it.
    #[test]
    fn a_shape_shows_its_material() {
        let textured = VoxelMaterial {
            texture: VoxelMaterialPath("materials/brick.mat".into()),
            ..VoxelMaterial::own(material::BRICK, "")
        };
        let mut shapes = Vec::new();
        let slab = VoxelBlockForm::Slab;
        for id in [material::STONE, material::BRICK] {
            shape_material(&[], &mut shapes, id, slab, 0, false).unwrap();
        }
        let shown = shown_materials(std::slice::from_ref(&textured), &shapes);
        // A generator's own look of a built-in material is the shape's too.
        let mut own = TerrainAppearance::default();
        own.materials[material::STONE as usize].emission = 2.0;
        let mut look = crate::materials::terrain_appearance(own, &shown, Default::default());
        share_looks(&mut look, &shapes);
        for (entry, of) in shown[1..].iter().zip([material::STONE, material::BRICK]) {
            let id = entry.material.0 as usize;
            assert_eq!(look.materials[id], look.materials[of as usize]);
        }
        assert_eq!(shown[2].texture, textured.texture);
        assert_eq!(shown[1].name, "Stone slab");
    }
}
