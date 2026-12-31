//! Asteroid fields: thousands of rocks as one component.
//!
//! An [`AsteroidFieldComponent`] says how many rocks there are, how large and
//! where; [`layout`] places them from its seed. They share a few dozen shapes
//! (`helio_voxel_world::body`), turned and scaled, so a field costs its
//! shapes; a rock gets voxels of its own when it is dug. Its runtime
//! ([`field::Field`]) keeps where each is, and gives them to the renderer
//! (`helio_pass_voxel_planet::bodies::VOXEL_BODIES`) and to physics
//! ([`pulsar_solids::loose`]), which takes in those near what moves.
//!
//! The rocks turn while the game runs. A field is where its object is; rocks
//! float unless it lets them fall.

pub mod field;
pub mod journal;
pub mod layout;
#[cfg(test)]
mod tests;
pub mod turning;

use engine_class_derive::{engine_class, world_component};
use glam::DVec3;
use helio_voxel_world::terrain::material;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::Ray;

use crate::component::VoxelSurface;
use crate::materials::{VoxelMaterial, VoxelMaterialRef};
use field::{Field, RockAt};
use journal::RockEdits;
use layout::{Layout, MAX_ROCKS, MAX_SHAPES};

/// The form of an asteroid field.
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
pub enum AsteroidForm {
    /// A ball of rocks.
    #[default]
    Cluster,
    /// A ring around the object, flat across its up.
    Ring,
}

/// A ball of voxels dug out of a rock or put on it, in the rock's own frame.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RockEdit {
    /// Which rock, from 0.
    pub rock: u32,
    /// Metres of the rock's shape: its size in the field is not in them.
    pub centre: [f32; 3],
    pub radius: f32,
    /// What is put there; 0: nothing, it is dug.
    pub material: u8,
}

/// A field of floating rocks that can be dug.
///
/// Saved data is version 2: in version 1 the edits had no order or author.
#[engine_class(
    version = 2,
    category = "Voxel/Asteroids",
    clone,
    debug,
    serialize,
    deserialize
)]
#[category("Field", category_color = "#6FA86F")]
#[category("Rocks", category_color = "#D1A73F")]
#[category("Motion", category_color = "#6F9FD1")]
#[category("Materials", category_color = "#B07FD1")]
#[category("Editing", category_color = "#D18F6F")]
#[serde(default)]
pub struct AsteroidFieldComponent {
    #[property]
    pub enabled: bool,
    /// A ball of rocks, or a ring.
    #[property(category = "Field")]
    pub form: AsteroidForm,
    /// Of the ball, or from the ring's centre to the middle of its band.
    #[property(
        min = 10.0,
        max = 100000000.0,
        step = 10.0,
        category = "Field",
        label = "Radius (m)"
    )]
    pub radius: f64,
    /// A ring's: across its band.
    #[property(
        min = 0.0,
        max = 100000000.0,
        step = 10.0,
        category = "Field",
        label = "Ring width (m)"
    )]
    pub width: f64,
    /// A ring's: from its lower to its upper side.
    #[property(
        min = 0.0,
        max = 1000000.0,
        step = 10.0,
        category = "Field",
        label = "Ring thickness (m)"
    )]
    pub thickness: f64,
    /// How many rocks. A field with no room for them has fewer.
    #[property(min = 1, max = 50000, step = 10, category = "Field")]
    pub count: u32,
    #[property(category = "Field")]
    pub seed: u64,

    /// Across the smallest rocks, which are the most.
    #[property(
        min = 1.0,
        max = 1000.0,
        step = 0.5,
        category = "Rocks",
        label = "Smallest (m)"
    )]
    pub smallest: f64,
    #[property(
        min = 1.0,
        max = 1000.0,
        step = 0.5,
        category = "Rocks",
        label = "Largest (m)"
    )]
    pub largest: f64,
    /// About how large voxels are; rocks more than 256 of them across have
    /// larger ones.
    #[property(
        min = 0.1,
        max = 4.0,
        step = 0.05,
        category = "Rocks",
        label = "Voxel size (m)"
    )]
    pub voxel_size: f64,
    /// Whether the rocks are made of blocks or have a smooth surface, as a
    /// voxel terrain's ground. Those of either are dug and built on alike.
    #[property(category = "Rocks", label = "Blocks or smooth")]
    pub voxel_surface: VoxelSurface,
    /// How many shapes the rocks share: more look less alike and take more
    /// memory.
    #[property(min = 1, max = 64, step = 1, category = "Rocks")]
    pub shapes: u32,
    /// How far from a smooth ellipsoid they are.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Rocks")]
    pub roughness: f32,
    /// Craters, from none to covered.
    #[property(min = 0.0, max = 1.0, step = 0.05, category = "Rocks")]
    pub craters: f32,

    /// How fast the fastest turn, in degrees a second.
    #[property(
        min = 0.0,
        max = 90.0,
        step = 0.5,
        category = "Motion",
        label = "Tumble (°/s)"
    )]
    pub tumble: f32,
    /// How soon a rock that was pushed is still again: the share of its speed
    /// it loses in a second.
    #[property(min = 0.0, max = 5.0, step = 0.05, category = "Motion")]
    pub drag: f32,
    /// Whether gravity acts on them once something is near.
    #[property(category = "Motion")]
    pub falls: bool,

    /// What the rocks are made of outside and inside.
    #[property(category = "Materials")]
    pub surface: VoxelMaterialRef,
    #[property(category = "Materials")]
    pub inside: VoxelMaterialRef,
    /// The lumps in them, and about how much of them they are.
    #[property(category = "Materials")]
    pub ore: VoxelMaterialRef,
    #[property(
        min = 0.0,
        max = 1.0,
        step = 0.01,
        category = "Materials",
        label = "Share of ore"
    )]
    pub ore_share: f32,
    /// The field's own materials, and the built-in ones it gives textures or
    /// another look, as a terrain's.
    #[property(category = "Materials")]
    pub materials: Vec<VoxelMaterial>,

    /// Whether the rocks can be dug and built on.
    #[property(category = "Editing")]
    pub editable: bool,
    /// What was dug and built, in order, saved with the level.
    pub edits: RockEdits,
}

impl Default for AsteroidFieldComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            form: AsteroidForm::default(),
            radius: 600.0,
            width: 400.0,
            thickness: 120.0,
            count: 500,
            seed: 0,
            smallest: 6.0,
            largest: 60.0,
            voxel_size: 0.5,
            voxel_surface: VoxelSurface::default(),
            shapes: 24,
            roughness: 0.6,
            craters: 0.4,
            tumble: 6.0,
            drag: 0.2,
            falls: false,
            surface: VoxelMaterialRef(material::REGOLITH),
            inside: VoxelMaterialRef(material::STONE),
            ore: VoxelMaterialRef(material::BASALT),
            ore_share: 0.08,
            materials: Vec::new(),
            editable: true,
            edits: RockEdits::default(),
        }
    }
}

#[world_component]
impl AsteroidFieldComponent {}

impl AsteroidFieldComponent {
    /// What its rocks are made from on an object of size `scale`, every
    /// number in range.
    pub fn layout(&self, scale: f64) -> Layout {
        let within = |v: f64, least: f64, most: f64| {
            if v.is_finite() {
                v.clamp(least, most)
            } else {
                least
            }
        };
        let solid = |material: VoxelMaterialRef| {
            if material::is_solid(material.0) {
                material.0 as u8
            } else {
                material::STONE as u8
            }
        };
        let smallest = within(self.smallest * scale, 1.0, 1000.0);
        Layout {
            form: self.form,
            radius: within(self.radius * scale, 10.0, 1.0e8),
            width: within(self.width * scale, 0.0, 1.0e8),
            thickness: within(self.thickness * scale, 0.0, 1.0e6),
            count: self.count.clamp(1, MAX_ROCKS),
            sizes: [smallest, within(self.largest * scale, smallest, 1000.0)],
            voxel: within(self.voxel_size, 0.1, 4.0),
            voxels: self.voxel_surface.into(),
            seed: self.seed,
            shapes: self.shapes.clamp(1, MAX_SHAPES),
            roughness: self.roughness.clamp(0.0, 1.0).into(),
            craters: self.craters.clamp(0.0, 1.0).into(),
            surface: solid(self.surface),
            inside: solid(self.inside),
            ore: solid(self.ore),
            ore_share: self.ore_share.clamp(0.0, 1.0).into(),
            tumble: within(self.tumble.into(), 0.0, 360.0).to_radians(),
        }
    }
}

/// The rocks of the field `entity`.
fn rocks_of(world: &World, entity: Entity) -> Result<std::sync::Arc<Field>, String> {
    Field::of(world, entity).ok_or_else(|| "the asteroid field is not in the scene yet".into())
}

fn point(x: f64, y: f64, z: f64) -> Result<DVec3, String> {
    let point = DVec3::new(x, y, z);
    if point.is_finite() {
        Ok(point)
    } else {
        Err("the point is not a finite number".into())
    }
}

/// Digs the ball at `centre` out of every rock it meets, or fills it with
/// `material` on them. Returns how many it met.
fn edit(
    world: &mut World,
    entity: Entity,
    centre: DVec3,
    radius: f64,
    material: u32,
) -> Result<i64, String> {
    if !(radius > 0.0 && radius <= 1000.0) {
        return Err("the radius is from 0 to 1000 metres".into());
    }
    crate::online::may_edit(world)?;
    if material != material::AIR && !material::is_solid(material) {
        return Err(format!("unknown voxel material {material}"));
    }
    let editable = world
        .get::<AsteroidFieldComponent>(entity)
        .is_some_and(|field| field.enabled && field.editable);
    if !editable {
        return Err("the asteroid field is disabled or not editable".into());
    }
    let rocks = rocks_of(world, entity)?;
    let mut edits = rocks.edits_at(centre, radius, material as u8);
    let met = edits.len() as i64;
    rocks.edit_pieces(&mut edits);
    append_rock_edits(world, entity, edits)?;
    Ok(met)
}

/// Adds `edits` after all others of the field `entity`: the server's, or a lone
/// game's.
pub fn append_rock_edits(
    world: &mut World,
    entity: Entity,
    edits: Vec<RockEdit>,
) -> Result<(), String> {
    crate::online::may_edit(world)?;
    if edits.is_empty() {
        return Ok(());
    }
    let rocks = Field::on(world, entity);
    let mut field = world
        .get_mut::<AsteroidFieldComponent>(entity)
        .ok_or("the entity has no asteroid field")?;
    rocks.write(&mut field.edits, edits);
    Ok(())
}

#[pulsar_scenedb::component_methods]
impl AsteroidFieldComponent {
    /// Dig a ball out of the rocks it meets; returns how many it met.
    #[world_method(category = "Voxel|Asteroids")]
    fn dig_rocks(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
    ) -> Result<i64, String> {
        edit(world, entity, point(x, y, z)?, radius, material::AIR)
    }

    /// Put a ball of `material` on the rocks it meets; returns how many it
    /// met.
    #[world_method(category = "Voxel|Asteroids")]
    #[allow(clippy::too_many_arguments)]
    fn fill_rocks(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        material: u32,
    ) -> Result<i64, String> {
        if material == material::AIR {
            return Err("air is dug, not put".into());
        }
        edit(world, entity, point(x, y, z)?, radius, material)
    }

    /// How many rocks there are, the pieces dug off them included.
    #[world_method(pure, category = "Voxel|Asteroids")]
    fn rock_count(world: &World, entity: Entity) -> Result<i64, String> {
        Ok(rocks_of(world, entity)?.len() as i64)
    }

    /// The rock at a point (from 0), -1 when there is none.
    #[world_method(pure, category = "Voxel|Asteroids")]
    fn rock_at(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<i64, String> {
        let at = rocks_of(world, entity)?.at(point(x, y, z)?);
        Ok(at.map_or(-1, |RockAt { rock, .. }| i64::from(rock)))
    }

    /// What the rock at a point is made of there, 0 when there is none.
    #[world_method(pure, category = "Voxel|Asteroids")]
    fn rock_material(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<u32, String> {
        let at = rocks_of(world, entity)?.at(point(x, y, z)?);
        Ok(at.map_or(material::AIR, |at| u32::from(at.material)))
    }

    /// How far a ray from (x, y, z) towards (dx, dy, dz) goes until it meets
    /// a rock; -1 when it meets none within `reach` metres.
    #[world_method(pure, category = "Voxel|Asteroids")]
    #[allow(clippy::too_many_arguments)]
    fn rock_ray(
        world: &World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        reach: f64,
    ) -> Result<f64, String> {
        let way = point(dx, dy, dz)?
            .try_normalize()
            .ok_or("the direction has no length")?;
        let from = point(x, y, z)?;
        let hit = rocks_of(world, entity)?.first_rock(&Ray { from, way, reach });
        Ok(hit.map_or(-1.0, |(distance, _)| distance))
    }
}
