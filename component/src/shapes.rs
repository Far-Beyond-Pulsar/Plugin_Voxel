//! Blocks that are no cubes: slabs, stairs, panels and posts
//! (`VoxelTerrainComponent::block_shapes`).
//!
//! A shaped block is a material of its own, one number for each material, form
//! and way it faces, so cells, edits, saves and everything that reads them
//! stay as they are: a terrain's list says which number is what, as a palette
//! of block states does. An entry that blocks were built with has to stay as
//! it is.
//!
//! What the sculpt tool and `set_block_shape` place and the list does not have
//! is no number in the terrain's edits but a name ([`BlockName`]), which says
//! what the block is. Several servers may place new shapes at once, and a name
//! is the same on all. Each world gives the names numbers of its own
//! ([`Blocks`]), in the order in which its edits first use them, counting down
//! from the last number while a terrain's own materials count up. So worlds
//! with the same edits have the same numbers. An edit that comes in between
//! may change those of names first used after it: the world makes all edits
//! after it again. Whoever keeps a number (a script, say) keeps what it was
//! made of then.
//!
//! What a number is shaped like goes to the world
//! (`helio_voxel_world::shape::BlockShapes`), what it looks like is its
//! material's look ([`shown_materials`]).

use std::collections::BTreeMap;

use engine_class_derive::engine_class;
use helio_component::components::reflected_list::ReflectedListItem;
use helio_voxel_data::MAX_MATERIAL;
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
fn free_block(materials: &[u32], shapes: &[VoxelBlockShape]) -> Option<u32> {
    let taken = |id: u32| materials.contains(&id) || shapes.iter().any(|entry| entry.block.0 == id);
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

/// What a shaped block is, as its edit says it: past every number, so that an
/// engine from before there were names refuses the edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockName {
    /// What it is made of.
    pub material: u32,
    pub form: VoxelBlockForm,
    pub quarters: u32,
    pub upside_down: bool,
}

/// Set in every name.
const NAMED: u32 = 1 << 14;
const _: () = assert!(NAMED > MAX_MATERIAL && MATERIALS as u32 <= MAX_MATERIAL + 1);

impl BlockName {
    /// Turning a slab changes nothing: the fewest turns that make the shape.
    fn new(material: u32, form: VoxelBlockForm, quarters: u32, upside_down: bool) -> Self {
        let shape = form.placed(quarters, upside_down);
        let turns = (0..4).find(|turns| form.placed(*turns, upside_down) == shape);
        Self {
            material,
            form,
            quarters: turns.unwrap_or_default(),
            upside_down,
        }
    }

    pub fn encode(self) -> u32 {
        let form = self.form as u32;
        NAMED | self.material | form << 8 | self.quarters << 11 | u32::from(self.upside_down) << 13
    }

    /// None: `name` is a number, or not of this engine.
    pub fn decode(name: u32) -> Option<Self> {
        let read = Self {
            material: name & MAX_MATERIAL,
            form: *VoxelBlockForm::ALL.get((name >> 8 & 7) as usize)?,
            quarters: name >> 11 & 3,
            upside_down: name >> 13 & 1 == 1,
        };
        (read.encode() == name && material::is_solid(read.material)).then_some(read)
    }
}

/// What a terrain gives numbers to besides the edits' names.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Listed {
    pub shapes: Vec<VoxelBlockShape>,
    /// The numbers of its own materials.
    pub materials: Vec<u32>,
}

impl Listed {
    pub fn new(materials: &[VoxelMaterial], shapes: &[VoxelBlockShape]) -> Self {
        Self {
            shapes: shapes.to_vec(),
            materials: materials.iter().map(|entry| entry.material.0).collect(),
        }
    }
}

/// The shaped blocks of one world: those its terrain lists, and those its edits
/// name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Blocks {
    entries: Vec<VoxelBlockShape>,
    /// The materials' numbers.
    taken: Vec<u32>,
    /// The number of each name.
    numbers: BTreeMap<u32, u32>,
}

impl Blocks {
    /// `names`: in the order in which the edits first use them.
    pub fn new(listed: &Listed, names: impl IntoIterator<Item = u32>) -> Self {
        let mut blocks = Self {
            entries: listed.shapes.clone(),
            taken: listed.materials.clone(),
            numbers: BTreeMap::new(),
        };
        for name in names {
            let Some(block) = BlockName::decode(name) else {
                continue;
            };
            let number = blocks.listed(block).or_else(|| blocks.add(block));
            // With no number left it is a whole block.
            blocks
                .numbers
                .insert(name, number.unwrap_or(block.material));
        }
        blocks
    }

    /// Every shape that has a number.
    pub fn entries(&self) -> &[VoxelBlockShape] {
        &self.entries
    }

    /// The number of an edit's material: of a name that no edit of this world
    /// uses, what the block is made of.
    pub fn number(&self, material: u32) -> u32 {
        let known = self.numbers.get(&material).copied();
        known.unwrap_or_else(|| plain(material))
    }

    /// The shape at `number` as every copy of the terrain understands it.
    fn listed(&self, block: BlockName) -> Option<u32> {
        let shape = block.form.placed(block.quarters, block.upside_down);
        let same = |entry: &&VoxelBlockShape| {
            entry_of(&self.entries, entry.block.0) == Some(*entry)
                && entry.material.0 == block.material
                && entry.shape() == shape
        };
        self.entries.iter().find(same).map(|entry| entry.block.0)
    }

    /// The last number nothing has: where the next shape goes.
    fn free(&self) -> Option<u32> {
        free_block(&self.taken, &self.entries)
    }

    fn add(&mut self, block: BlockName) -> Option<u32> {
        let number = self.free()?;
        self.entries.push(VoxelBlockShape {
            block: VoxelMaterialRef(number),
            material: VoxelMaterialRef(block.material),
            form: block.form,
            turns: block.quarters as i32,
            upside_down: block.upside_down,
        });
        Some(number)
    }

    /// What an edit says to put blocks of `material` in the form `form`, facing
    /// `quarters` and maybe upside down: a number of `listed`, or a name.
    /// Another block's number for `material` means what that block is made of.
    pub fn shaped(
        &self,
        listed: &[VoxelBlockShape],
        material: u32,
        form: VoxelBlockForm,
        quarters: u32,
        upside_down: bool,
    ) -> Result<u32, String> {
        let material = entry_of(&self.entries, material).map_or(material, |e| e.material.0);
        if !material::is_solid(material) {
            return Err(format!(
                "material {material} is not a solid terrain material"
            ));
        }
        let block = BlockName::new(material, form, quarters, upside_down);
        if self.listed(block).is_none() && self.free().is_none() {
            return Err(format!(
                "the terrain has no number left for another block shape ({} are taken)",
                self.entries.len()
            ));
        }
        Ok(self.lasting(listed, self.listed(block).unwrap_or(block.encode())))
    }

    /// `material` as an edit has to say it: a number that only this world has
    /// becomes a name.
    pub fn lasting(&self, listed: &[VoxelBlockShape], material: u32) -> u32 {
        if entry_of(listed, material).is_some() {
            return material;
        }
        entry_of(&self.entries, material).map_or(material, |entry| {
            let quarters = entry.turns.rem_euclid(4) as u32;
            BlockName::new(entry.material.0, entry.form, quarters, entry.upside_down).encode()
        })
    }
}

/// `material`, or what a named block is made of.
pub fn plain(material: u32) -> u32 {
    BlockName::decode(material).map_or(material, |block| block.material)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxelMaterialPath;

    fn named(blocks: &Blocks, material: u32, form: VoxelBlockForm, quarters: u32) -> u32 {
        blocks.shaped(&[], material, form, quarters, false).unwrap()
    }

    /// Whichever way says it, a shape has one name, which is no number, and in
    /// a world one number, from the last one down and never one that is taken.
    #[test]
    fn a_shape_has_one_name_and_one_number() {
        let own = Listed::new(&[VoxelMaterial::own(LAST - 1, "Marble")], &[]);
        let none = Blocks::new(&own, []);
        let slab = named(&none, material::STONE, VoxelBlockForm::Slab, 0);
        assert!(slab > MAX_MATERIAL);
        assert_eq!(named(&none, material::STONE, VoxelBlockForm::Slab, 3), slab);
        let hung = none.shaped(&[], material::STONE, VoxelBlockForm::Slab, 0, true);
        let hung = hung.unwrap();
        let stairs = named(&none, material::STONE, VoxelBlockForm::Stairs, 1);
        let world = Blocks::new(&own, [slab, hung, stairs]);
        let numbers = [slab, hung, stairs].map(|name| world.number(name));
        assert_eq!(numbers, [LAST, LAST - 2, LAST - 3]);
        let shapes = block_shapes(world.entries());
        assert_eq!(shapes.of(LAST), BlockShape::SLAB);
        assert_eq!(shapes.of(LAST - 2), BlockShape::SLAB.flipped());
        assert_eq!(shapes.of(LAST - 3), BlockShape::STAIRS.turned(1));
        assert_eq!(shapes.of(LAST - 1), BlockShape::CUBE);
        // A number of this world is said by its name, and shaped again it is of
        // the same material.
        assert_eq!(world.lasting(&[], LAST), slab);
        assert_eq!(world.lasting(&[], material::STONE), material::STONE);
        assert_eq!(named(&world, LAST, VoxelBlockForm::Stairs, 1), stairs);
        assert!(none.shaped(&[], 0, VoxelBlockForm::Slab, 0, false).is_err());
    }

    /// Every name says what it is, and nothing else is a name.
    #[test]
    fn a_name_says_what_the_block_is() {
        for form in VoxelBlockForm::ALL {
            for (quarters, upside_down) in (0..4).flat_map(|n| [(n, false), (n, true)]) {
                let block = BlockName::new(material::BRICK, form, quarters, upside_down);
                let read = BlockName::decode(block.encode()).unwrap();
                assert_eq!(read, block);
                let shape = read.form.placed(read.quarters, read.upside_down);
                assert_eq!(shape, form.placed(quarters, upside_down));
            }
        }
        for number in (0..=MAX_MATERIAL).chain([NAMED, NAMED | 1 | 7 << 8, NAMED | 1 | 1 << 20]) {
            assert_eq!(BlockName::decode(number), None, "{number}");
        }
    }

    /// What the level lists keeps its numbers, and is what an edit says for it.
    /// With no number left, a named block is a whole one.
    #[test]
    fn the_list_goes_first_and_the_numbers_end() {
        let none = Blocks::default();
        let slab = named(&none, material::STONE, VoxelBlockForm::Slab, 0);
        let post = named(&none, material::STONE, VoxelBlockForm::Post, 0);
        let mut listed = Listed::default();
        listed.shapes = Blocks::new(&listed, [post]).entries().to_vec();
        let world = Blocks::new(&listed, [slab, post]);
        assert_eq!(
            [post, slab].map(|name| world.number(name)),
            [LAST, LAST - 1]
        );
        let says = |form| world.shaped(&listed.shapes, material::STONE, form, 0, false);
        assert_eq!(says(VoxelBlockForm::Post), Ok(LAST));
        assert_eq!(says(VoxelBlockForm::Slab), Ok(slab));

        listed.materials = (0..LAST).collect();
        let full = Blocks::new(&listed, [slab, post]);
        assert_eq!(full.number(slab), material::STONE);
        assert_eq!(full.number(post), LAST);
        let more = full.shaped(&listed.shapes, 1, VoxelBlockForm::Slab, 0, false);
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
        let slabs = [material::STONE, material::BRICK]
            .map(|id| named(&Blocks::default(), id, VoxelBlockForm::Slab, 0));
        let shapes = Blocks::new(&Listed::default(), slabs).entries().to_vec();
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
