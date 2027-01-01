//! The CPU voxel world of a terrain entity, and its scripting surface.
//!
//! A terrain component names a registered generator, its seed and settings,
//! and an ordered edit journal. [`entity_source`] turns that into the world
//! both the renderer and gameplay code use, so a block script, the sculpt
//! tool and the renderer always agree on every cell. Positions are world
//! metres; the terrain entity sits at the origin.
//!
//! Scripts (blueprints) call the world methods on
//! [`VoxelTerrainComponent`]: blocks (`get_block`, `set_block`,
//! `fill_sphere`, `fill_cube`, `raycast_distance`), and every setting of
//! the world, read and written: `world_shape`, `planet_radius`,
//! `plane_size`, `voxel_size`, `is_smooth`, `seed`, `air`, `air_density`, `air_tint_*`,
//! `air_haze`, `is_editable` and their `set_*`; its features by preset
//! (`use_feature_preset`). Material ids are the
//! engine terrain materials (`helio_voxel_world::terrain::material`);
//! 0 is air. They shape the built-in generator's layer stack through
//! [`VoxelTerrainLayersComponent`]: `use_preset`, `add_layer`,
//! `remove_layer`, `layer_count` and the per-layer setters; the world
//! rebuilds from the changed settings.

use std::sync::Arc;

use glam::DVec3;
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape, VoxelEditJournal};
use helio_voxel_world::eye::{EyeAnswer, Made};
use helio_voxel_world::queries::{Answer, Query, Ticket};
/// Terrain material ids (`material::GRASS`, ...) and their names.
pub use helio_voxel_world::terrain::material;
use helio_voxel_world::{
    Brush, BrushOp, BrushShape, Cell, Grid, Matter, Planet, PlanetRecipe, TerrainSource,
    VolumeTransform, grid::Shape, terrain,
};
use pulsar_scene_model::Transform;
use pulsar_scene_model::frames::world_pose_of;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::Ray;

use helio_voxel_world::feature_recipe::FeatureRecipe;

use crate::shapes::{Blocks, Listed, VoxelBlockForm, entry_of};
use crate::{
    VoxelAir, VoxelLayerKind, VoxelSurface, VoxelTerrainComponent, VoxelTerrainLayer,
    VoxelTerrainLayersComponent, VoxelTerrainStack, VoxelWorldShape, feature_recipe,
};

/// Base colour (sRGB, 0 to 1, as authored) of material `id` on a terrain
/// with the material list `materials`, for editor palettes: its own list's,
/// else the built-in look's.
pub fn material_colour(materials: &[crate::VoxelMaterial], id: u32) -> [f32; 3] {
    let own = materials
        .iter()
        .rev()
        .find(|entry| entry.material.0 == id && entry.has_look())
        .map(|entry| entry.look());
    let look = own.or_else(|| {
        terrain::TerrainAppearance::default()
            .materials
            .get(id as usize)
            .copied()
    });
    look.map_or([0.5; 3], |look| {
        [look.colour[0], look.colour[1], look.colour[2]]
    })
}

/// The world `component` describes at its owner's `scale`, filled by
/// `terrain`, without its features.
fn ground_recipe(
    component: &VoxelTerrainComponent,
    scale: f64,
    terrain: TerrainSource,
) -> PlanetRecipe {
    PlanetRecipe {
        shape: match component.shape {
            VoxelWorldShape::Sphere => Shape::Sphere,
            VoxelWorldShape::Plane => Shape::Plane,
            VoxelWorldShape::InfinitePlane => Shape::InfinitePlane,
        },
        surface: component.surface.into(),
        radius_m: component.planet_radius * scale,
        plane_size_m: component.plane_size * scale,
        voxel_size_m: component.voxel_size * scale,
        terrain,
        ..PlanetRecipe::default()
    }
}

/// A journal edit as a world brush.
/// A block that the edit names is a whole one of its material: which number it
/// has, only a world knows ([`block_brush`]).
pub fn planet_brush(edit: &VoxelBrushEdit) -> Brush {
    Brush {
        center: edit.center,
        radius: edit.radius,
        shape: match edit.shape {
            VoxelBrushShape::Sphere => BrushShape::Sphere,
            VoxelBrushShape::Cube => BrushShape::Cube,
            VoxelBrushShape::Tilted { up } => BrushShape::Tilted { up },
        },
        op: match edit.op {
            VoxelBrushOp::Remove => BrushOp::Remove,
            VoxelBrushOp::Add => BrushOp::Add,
            VoxelBrushOp::Paint => BrushOp::Paint,
            VoxelBrushOp::Fell => BrushOp::Fell,
        },
        material: crate::shapes::plain(edit.material),
        height: edit.height,
    }
}

/// `edit` in a world with `blocks`.
pub fn block_brush(blocks: &Blocks, edit: &VoxelBrushEdit) -> Brush {
    Brush {
        material: blocks.number(edit.material),
        ..planet_brush(edit)
    }
}

/// Engine class of the component holding a generator's settings, as the
/// generator declares it.
pub fn generator_settings_component(id: &str, version: u32) -> Option<String> {
    terrain::find(id, version).and_then(|generator| generator.info().settings_component)
}

/// Give the terrain `instance` (on `owner`) its generator's settings
/// component when the object has none, so the settings exist and show at
/// once (what choosing a generator does, in the editor or a script; other
/// settings components are kept).
pub fn ensure_generator_settings(
    world: &mut World,
    owner: Entity,
    instance: Entity,
) -> Result<(), String> {
    use pulsar_scene_model::{NewInstance, attachments};
    let Some(terrain) = world.get::<VoxelTerrainComponent>(instance) else {
        return Ok(());
    };
    let Some(class) =
        generator_settings_component(&terrain.generator.id, terrain.generator.version)
    else {
        return Ok(());
    };
    let held = attachments::instances(world, owner)
        .iter()
        .any(|other| attachments::meta(world, *other).is_some_and(|meta| meta.class_name == class));
    if held {
        return Ok(());
    }
    pulsar_world_registry::attach_component(
        world,
        owner,
        NewInstance::new(class.clone()),
        pulsar_world_registry::ComponentPayload::Default,
    )
    .map(|_| ())
    .map_err(|error| format!("Could not attach {class}: {error}"))
}

/// The generator settings (JSON) of a terrain instance: its owner object's
/// settings component serialized when present, else `generator_parameters`.
pub fn generator_settings(
    world: &World,
    entity: Entity,
    component: &VoxelTerrainComponent,
) -> String {
    let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
    generator_settings_component(&component.generator.id, component.generator.version)
        .and_then(|class| {
            let settings =
                pulsar_world_registry::instances::resolve_instance(world, owner, &class, 0)?;
            pulsar_world_registry::get_world_component_as_engine_class(&class, world, settings)
        })
        .and_then(|settings| settings.to_json().ok())
        .map(|json| json.to_string())
        .unwrap_or_else(|| component.generator_parameters.clone())
}

/// Whether the terrain is streamed from a registered terrain generator (as
/// opposed to externally supplied sample data).
pub fn is_generated(component: &VoxelTerrainComponent) -> bool {
    terrain::find(&component.generator.id, component.generator.version).is_some()
}

/// What a terrain's world is made from: its ground (the recipe without
/// features) and the features grown on it when a world is built.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldSource {
    pub recipe: PlanetRecipe,
    pub features: FeatureRecipe,
}

impl WorldSource {
    /// The recipe with its features grown with its seed in cells of its
    /// voxel size.
    pub fn grown(&self) -> PlanetRecipe {
        PlanetRecipe {
            features: self
                .features
                .grow(self.recipe.voxel_size_m, self.recipe.terrain.seed),
            ..self.recipe.clone()
        }
    }
}

/// The world-space rigid transform and positive uniform scale of a terrain
/// instance's owner: exactly where what stands on it is, on a frame that spins
/// too.
pub fn owner_transform(world: &World, entity: Entity) -> Result<(VolumeTransform, f64), String> {
    let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
    if world.get::<Transform>(owner).is_none() {
        return Ok((VolumeTransform::IDENTITY, 1.0));
    }
    // What is flat, or shrunk to nothing, has a pose and a scale of its own, but
    // no ground. Beside its sides, as a turn leaves a little of a volume of 0.
    let volume = world_matrix_of(world, owner).map_or(0.0, |there| {
        let sides = there.x_axis.length() * there.y_axis.length() * there.z_axis.length();
        there.determinant().abs() / sides
    });
    if volume.is_nan() || volume < 1.0e-6 {
        return Err("voxel worlds require a scale that is not zero".into());
    }
    let there = world_pose_of(world, owner)
        .filter(|there| there.pose.position.is_finite() && there.pose.rotation.is_finite())
        .ok_or("voxel worlds require a finite position and rotation")?;
    // As `f32`, which it is written in: a world is built for its scale, and
    // that of a parent that turns differs in the last bits every tick.
    let [sx, sy, sz] = there.scale.as_vec3().to_array().map(f64::from);
    if !sx.is_finite() || sx <= 0.0 || (sx - sy).abs() > 1.0e-5 || (sx - sz).abs() > 1.0e-5 {
        return Err("voxel worlds require a positive uniform scale".into());
    }
    let transform = VolumeTransform::new(there.pose.position, there.pose.rotation);
    Ok((transform, sx))
}

/// The world-space rigid transform of `entity`'s voxel terrain.
pub fn terrain_transform(world: &World, entity: Entity) -> Result<VolumeTransform, String> {
    let instance = terrain_instance(world, entity)?;
    owner_transform(world, instance).map(|(transform, _)| transform)
}

/// What the world of a terrain instance is made from, with its owner's
/// uniform scale.
pub fn entity_source(
    world: &World,
    entity: Entity,
    component: &VoxelTerrainComponent,
) -> Result<WorldSource, String> {
    let (_, scale) = owner_transform(world, entity)?;
    let source = TerrainSource {
        generator: component.generator.id.clone(),
        version: component.generator.version,
        seed: component.seed,
        // A rule graph the settings name becomes the rules it describes.
        settings: crate::rule_graph::apply(generator_settings(world, entity, component))?,
    };
    let mut recipe = ground_recipe(component, scale, source);
    if let Some(stamps) = world.get::<crate::stamps::TerrainStamps>(entity) {
        recipe.stamps = stamps.0.clone();
    }
    Ok(WorldSource {
        recipe,
        features: feature_recipe(&component.features),
    })
}

/// The grid of a terrain instance's world, from its form alone (no
/// generator settings, no world): what edits resolve against.
pub fn entity_grid(
    world: &World,
    entity: Entity,
    component: &VoxelTerrainComponent,
) -> Result<Grid, String> {
    let (_, scale) = owner_transform(world, entity)?;
    ground_recipe(component, scale, TerrainSource::default()).grid()
}

/// The world of a terrain instance entity: its generated terrain with its
/// journal's edits, as its runtime last built it
/// ([`crate::runtime`]). Worlds build off the game thread, so a
/// terrain just added (or whose recipe changed) answers from the world it
/// had, or not at all until its first world is built.
pub fn terrain_world(world: &World, entity: Entity) -> Result<Arc<Planet>, String> {
    let component = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    if !component.enabled || !pulsar_scene_model::attachments::is_enabled(world, entity) {
        return Err("the voxel terrain is disabled".into());
    }
    if !is_generated(component) {
        return Err(format!(
            "unknown terrain generator {} v{}",
            component.generator.id, component.generator.version
        ));
    }
    let runtime = crate::runtime::VoxelTerrainRuntime::of(world, entity)
        .ok_or("the voxel world is not built yet")?;
    runtime.world().ok_or_else(|| {
        runtime
            .error()
            .unwrap_or_else(|| "the voxel world is not built yet".into())
    })
}

/// The world of `recipe` with a journal's edits, which must be read.
pub fn journal_planet(
    recipe: PlanetRecipe,
    edits: &VoxelEditJournal,
    blocks: &Blocks,
) -> Result<Planet, String> {
    let mut planet = Planet::new(recipe)?;
    let brush = |edit| block_brush(blocks, edit);
    let brushes: Vec<Brush> = edits.iter_from(0).map(brush).collect();
    planet.apply_all(&brushes)?;
    Ok(planet)
}

/// Append edits to a terrain's journal after checking that each applies to its
/// grid: how scripts, gameplay and the editor's sculpt tool edit a terrain. The
/// terrain's runtime applies them to its world off the game thread
/// ([`crate::runtime`]); once that world is shown, the blocks each edit broke,
/// placed and recoloured become the terrain's block events (on a server that
/// has a part of the world, those of its own edits), counted from what it baked
/// (`Planet::edit_yield`): cell by cell for a small edit, by region past
/// `edit_yield::EXACT_CELLS` cells, so a planet-scale blast costs what a small
/// one does.
///
/// In a multiplayer game the server edits, and its players are told
/// ([`crate::online`]): on a player's machine this is an error.
pub fn append_edits(
    world: &mut World,
    entity: Entity,
    mut edits: Vec<VoxelBrushEdit>,
) -> Result<(), String> {
    crate::online::may_edit(world)?;
    let component = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    if !component.enabled {
        return Err("the voxel terrain is disabled".into());
    }
    if !component.editable {
        return Err("the voxel terrain is not editable".into());
    }
    let grid = entity_grid(world, entity, component)?;
    let blocks = shown_blocks(world, entity, component);
    for edit in &mut edits {
        let puts = matches!(edit.op, VoxelBrushOp::Add | VoxelBrushOp::Paint);
        if puts {
            edit.material = blocks.lasting(&component.block_shapes, edit.material);
        }
        if puts && !material::is_solid(crate::shapes::plain(edit.material)) {
            return Err(format!(
                "material {} is not a solid terrain material (1 to {})",
                edit.material,
                terrain::MATERIALS - 1
            ));
        }
        planet_brush(edit).resolve(&grid)?;
    }
    if edits.is_empty() {
        return Ok(());
    }
    change_edits(world, entity, |journal| {
        let first = journal.len();
        crate::write_edits(journal, edits);
        Ok(first)
    })
}

/// Change a terrain's journal by `change`, which returns the number of the
/// first edit that is another than before.
pub(crate) fn change_edits(
    world: &mut World,
    entity: Entity,
    change: impl FnOnce(&mut VoxelEditJournal) -> Result<usize, String>,
) -> Result<(), String> {
    let mut component = world
        .get_mut::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    let before = component.edits.len();
    let first = change(&mut component.edits)?;
    component.source_revision = component.source_revision.wrapping_add(1);
    // Those that came between others show with the world built with them.
    let new: Vec<Brush> = match first < before {
        true => Vec::new(),
        false => component.edits.iter_from(first).map(planet_brush).collect(),
    };
    drop(component);
    // Brick walks (sculpt samples near the last stamp) see the edits at
    // once, before the world built with them lands.
    if let Some(queries) = crate::runtime::VoxelTerrainRuntime::of(world, entity)
        .as_deref()
        .and_then(crate::runtime::TerrainWorld::queries)
    {
        queries.edit(&new);
    }
    Ok(())
}

/// The edit that makes the cell containing `p` exactly `material` (0 air).
pub fn block_edit(grid: &Grid, p: DVec3, material: u32) -> VoxelBrushEdit {
    let (cell, _) = grid.locate(p);
    VoxelBrushEdit {
        center: grid.cell_center(cell).to_array(),
        // Contains only its own cell centre.
        radius: grid.voxel_size() * 0.5,
        shape: VoxelBrushShape::Cube,
        op: if material == material::AIR {
            VoxelBrushOp::Remove
        } else {
            VoxelBrushOp::Add
        },
        material,
        height: 0.0,
    }
}

/// How many quarters a block at `cell` turns for its high side to be the way
/// `toward` points along the ground (0 where it points nowhere along it).
pub fn facing(grid: &Grid, cell: Cell, toward: DVec3) -> u32 {
    let middle = [cell.i, cell.j, cell.k].map(|v| f64::from(v) + 0.5);
    let along = |axis: usize| {
        let mut next = middle;
        next[axis] += 1.0;
        let way = grid.position(cell.face, next) - grid.position(cell.face, middle);
        way.dot(toward)
    };
    let (first, second) = (along(0), along(1));
    match (first.abs() >= second.abs(), first < 0.0, second < 0.0) {
        (true, false, _) => 0,
        (false, _, false) => 1,
        (true, true, _) => 2,
        (false, _, true) => 3,
    }
}

/// The material of an edit that puts blocks of `material` in the form `form` on
/// `entity`'s terrain ([`Blocks::shaped`]).
pub fn form_material(
    world: &World,
    entity: Entity,
    material: u32,
    form: VoxelBlockForm,
    quarters: u32,
    upside_down: bool,
) -> Result<u32, String> {
    let terrain = terrain(world, entity)?;
    if terrain.surface == VoxelSurface::Smooth {
        return Err("smooth ground has no blocks to shape".into());
    }
    if !terrain.editable {
        return Err("the voxel terrain is not editable".into());
    }
    let blocks = shown_blocks(world, entity, terrain);
    blocks.shaped(&terrain.block_shapes, material, form, quarters, upside_down)
}

/// The shaped blocks of the world shown, whose numbers its cells have. Before
/// there is one, those that `terrain` lists.
fn shown_blocks(world: &World, entity: Entity, terrain: &VoxelTerrainComponent) -> Arc<Blocks> {
    let runtime = crate::runtime::VoxelTerrainRuntime::of(world, entity);
    let shown = runtime.and_then(|runtime| runtime.shown());
    shown.map_or_else(
        || {
            let listed = Listed::new(&terrain.materials, &terrain.block_shapes);
            Arc::new(Blocks::new(&listed, []))
        },
        |shown| Arc::clone(&shown.blocks),
    )
}

/// The edit that fills (or, with material 0, clears) a sphere or cube.
pub fn shape_edit(
    center: DVec3,
    radius: f64,
    shape: VoxelBrushShape,
    material: u32,
) -> Result<VoxelBrushEdit, String> {
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return Err("a fill needs a finite centre and a positive radius".into());
    }
    Ok(VoxelBrushEdit {
        center: center.to_array(),
        radius,
        shape,
        op: if material == material::AIR {
            VoxelBrushOp::Remove
        } else {
            VoxelBrushOp::Add
        },
        material,
        height: 0.0,
    })
}

/// Sine of the height the sun has at least where a camera arrives on a planet
/// ([`frame_view`]).
const ARRIVAL_SUN: f64 = 0.4;

/// A camera pose framing a voxel world from `eye`: `height` metres above
/// the ground under the eye (on a finite plane, the nearest point well
/// inside it), looking along the local horizon in the direction of
/// `forward`, tilted slightly down. An eye that comes to a planet from more
/// than its radius away arrives by day: at the nearest place where `sun` (the
/// direction towards it) is up. Returns the position and view direction.
pub fn frame_view(
    planet: &Planet,
    eye: DVec3,
    forward: DVec3,
    height: f64,
    sun: Option<DVec3>,
) -> (DVec3, DVec3) {
    let grid = planet.grid();
    let column = match grid.shape() {
        Shape::Sphere => {
            let under = eye.try_normalize().unwrap_or(DVec3::Y);
            let from_afar = eye.length() > 2.0 * grid.radius();
            let day = sun
                .filter(|sun| from_afar && under.dot(*sun) < ARRIVAL_SUN)
                .map(|sun| {
                    // (Right opposite the sun every way is as short.)
                    let aside = under.reject_from_normalized(sun);
                    let aside = if aside.length_squared() > 1e-12 {
                        aside.normalize()
                    } else {
                        sun.any_orthonormal_vector()
                    };
                    sun * ARRIVAL_SUN + aside * (1.0 - ARRIVAL_SUN * ARRIVAL_SUN).sqrt()
                });
            day.unwrap_or(under) * grid.radius()
        }
        Shape::Plane => {
            let half = f64::from(grid.cells()) * grid.voxel_size() * 0.4;
            DVec3::new(eye.x.clamp(-half, half), 0.0, eye.z.clamp(-half, half))
        }
        Shape::InfinitePlane => DVec3::new(eye.x, 0.0, eye.z),
    };
    let position = planet.surface_point(column, height);
    let up = grid.up(position);
    let along = forward - up * forward.dot(up);
    let along = along
        .try_normalize()
        .unwrap_or_else(|| up.any_orthonormal_vector());
    let tilt = 0.2f64;
    (position, (along * tilt.cos() - up * tilt.sin()).normalize())
}

/// [`frame_view`] for a voxel volume placed in the scene by `transform`.
pub fn frame_view_in(
    planet: &Planet,
    transform: VolumeTransform,
    eye: DVec3,
    forward: DVec3,
    height: f64,
    sun: Option<DVec3>,
) -> (DVec3, DVec3) {
    let (pos, dir) = frame_view(
        planet,
        transform.to_local(eye),
        transform.dir_to_local(forward),
        height,
        sun.map(|sun| transform.dir_to_local(sun)),
    );
    (transform.to_world(pos), transform.dir_to_world(dir))
}

fn position(x: f64, y: f64, z: f64) -> Result<DVec3, String> {
    let p = DVec3::new(x, y, z);
    if p.is_finite() {
        Ok(p)
    } else {
        Err("positions must be finite".into())
    }
}

// Scripting surface. Blocks are the world's exact base cells.
#[pulsar_scenedb::component_methods]
impl VoxelTerrainComponent {
    /// Material of the block containing the point (0 when it is air).
    #[world_method(pure, category = "Voxel")]
    fn get_block(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<u32, String> {
        let planet = terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let (cell, _) = planet.grid().locate(transform.to_local(position(x, y, z)?));
        Ok(planet.material(cell))
    }

    /// Make the block containing the point `material` (0 removes it).
    #[world_method(category = "Voxel")]
    fn set_block(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        material: u32,
    ) -> Result<(), String> {
        let grid = terrain_grid(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let edit = block_edit(&grid, transform.to_local(position(x, y, z)?), material);
        append_edits(world, entity, vec![edit])
    }

    /// Make the block containing the point a slab, stairs, corner stairs, a
    /// panel or a post of `material`. `form`: "slab", "stairs",
    /// "corner_stairs", "panel" or "post". Its high side is turned towards
    /// (`toward_x`, `toward_y`, `toward_z`), a direction (where who builds
    /// looks, say; the zero direction: any way). Upside down, a slab is the
    /// upper half. Blocks worlds only.
    #[world_method(category = "Voxel")]
    #[expect(clippy::too_many_arguments)]
    fn set_block_shape(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        material: u32,
        form: String,
        toward_x: f64,
        toward_y: f64,
        toward_z: f64,
        upside_down: bool,
    ) -> Result<(), String> {
        let form = VoxelBlockForm::from_name(&form).ok_or_else(|| {
            let names = VoxelBlockForm::ALL.map(VoxelBlockForm::name);
            format!("unknown block form {form:?} ({})", names.join(", "))
        })?;
        let grid = terrain_grid(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let at = transform.to_local(position(x, y, z)?);
        let toward = transform.dir_to_local(position(toward_x, toward_y, toward_z)?);
        let quarters = facing(&grid, grid.locate(at).0, toward);
        let block = form_material(world, entity, material, form, quarters, upside_down)?;
        append_edits(world, entity, vec![block_edit(&grid, at, block)])
    }

    /// The form of the block containing the point: "slab", "stairs",
    /// "corner_stairs", "panel" or "post", "cube" for a whole one and
    /// nothing where there is air.
    #[world_method(pure, category = "Voxel")]
    fn block_form(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<String, String> {
        let id = Self::get_block(world, entity, x, y, z)?;
        let blocks = shown_blocks(world, entity, terrain(world, entity)?);
        let entry = entry_of(blocks.entries(), id);
        Ok(match entry {
            _ if id == material::AIR => "",
            Some(entry) => entry.form.name(),
            None => "cube",
        }
        .into())
    }

    /// The material a block of number `block` (`get_block`, a block event's)
    /// is made of: a shaped block has a number of its own, any other is its
    /// material's.
    #[world_method(pure, category = "Voxel")]
    fn block_material(world: &World, entity: Entity, block: u32) -> Result<u32, String> {
        let blocks = shown_blocks(world, entity, terrain(world, entity)?);
        let entry = entry_of(blocks.entries(), block);
        Ok(entry.map_or(block, |entry| entry.material.0))
    }

    /// Fill every block whose centre lies within `radius` of the point with
    /// `material` (0 digs a hole).
    #[world_method(category = "Voxel")]
    fn fill_sphere(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        material: u32,
    ) -> Result<(), String> {
        let transform = terrain_transform(world, entity)?;
        let edit = shape_edit(
            transform.to_local(position(x, y, z)?),
            radius,
            VoxelBrushShape::Sphere,
            material,
        )?;
        append_edits(world, entity, vec![edit])
    }

    /// Fill every block whose centre lies in the cube of half size
    /// `half_size` around the point, aligned with the ground.
    #[world_method(category = "Voxel")]
    fn fill_cube(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        half_size: f64,
        material: u32,
    ) -> Result<(), String> {
        let transform = terrain_transform(world, entity)?;
        let edit = shape_edit(
            transform.to_local(position(x, y, z)?),
            half_size,
            VoxelBrushShape::Cube,
            material,
        )?;
        append_edits(world, entity, vec![edit])
    }

    /// Distance along the ray to the first solid block, or -1 when none is
    /// hit within `max_distance`.
    #[world_method(pure, category = "Voxel")]
    #[expect(clippy::too_many_arguments)]
    fn raycast_distance(
        world: &World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        max_distance: f64,
    ) -> Result<f64, String> {
        let planet = terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let direction = position(dx, dy, dz)?;
        if direction.length_squared() == 0.0 {
            return Err("the ray direction is zero".into());
        }
        let origin = transform.to_local(position(x, y, z)?);
        let direction = transform.dir_to_local(direction);
        let runtime = crate::runtime::VoxelTerrainRuntime::of(world, entity);
        let queries = runtime.as_ref().and_then(|r| r.shared_queries());
        let ray = Ray {
            from: origin,
            way: direction.normalize(),
            reach: max_distance,
        };
        let hit = crate::solids::first_met(&planet, queries.map(|q| &**q), &ray);
        Ok(hit.map_or(-1.0, |hit| hit.distance))
    }

    /// Ask for the distance along a ray to the first solid block, answered
    /// off the game thread (over ground nobody was near yet a ray through a
    /// forest takes tens of milliseconds the first time): returns a ticket for
    /// `ray_distance`, which has the answer a frame or so later.
    #[world_method(category = "Voxel")]
    #[expect(clippy::too_many_arguments)]
    fn cast_ray(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        max_distance: f64,
    ) -> Result<i64, String> {
        terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let direction = position(dx, dy, dz)?;
        if direction.length_squared() == 0.0 {
            return Err("the ray direction is zero".into());
        }
        let origin = transform.to_local(position(x, y, z)?);
        let direction = transform.dir_to_local(direction);
        let runtime = crate::runtime::VoxelTerrainRuntime::of(world, entity)
            .ok_or("the voxel world is not built yet")?;
        let queries = runtime
            .queries()
            .ok_or("the voxel world is not built yet")?;
        let ticket = queries.ask(Query::Ray {
            origin,
            direction,
            max: max_distance,
            matter: Matter::All,
        });
        Ok(ticket.id() as i64)
    }

    /// The answer to a `cast_ray` ticket, once: the distance to the first
    /// solid block, -1 when the ray hit none, -2 while the answer is on its
    /// way (or the ticket is not one of this terrain's waiting answers).
    #[world_method(category = "Voxel")]
    fn ray_distance(world: &mut World, entity: Entity, ticket: i64) -> Result<f64, String> {
        let runtime = crate::runtime::VoxelTerrainRuntime::of(world, entity)
            .ok_or("the voxel world is not built yet")?;
        let queries = runtime
            .queries()
            .ok_or("the voxel world is not built yet")?;
        Ok(match queries.answer(Ticket::of(ticket as u64)) {
            Some(Answer::Ray(Some(hit))) => hit.distance,
            Some(Answer::Ray(None)) => -1.0,
            _ => -2.0,
        })
    }

    /// Edge length of one block in metres.
    #[world_method(pure, category = "Voxel")]
    fn voxel_size(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(terrain_grid(world, entity)?.voxel_size())
    }

    /// Whether the world is built and answers block queries (a terrain just
    /// added, or whose settings changed, builds off the game thread).
    #[world_method(pure, category = "Voxel")]
    fn is_world_ready(world: &World, entity: Entity) -> Result<bool, String> {
        Ok(terrain_world(world, entity).is_ok())
    }
}

// The ground under a point, for cameras, characters and scripts: every
// method answers from the terrain's world as last built (`terrain_world`).
// Hosts' cameras find these by name on any component that has them, the
// way scripts call them.
#[pulsar_scenedb::component_methods]
impl VoxelTerrainComponent {
    /// Height of the point above the ground directly below it, in metres
    /// (negative inside it). The ground is the terrain and its edits;
    /// features such as trees stand on it. Exact up to the height of the
    /// highest ground, off by a sixteenth of itself at most over that. A
    /// place nobody was near can take a second the first time.
    #[world_method(pure, category = "Voxel|Ground")]
    fn ground_altitude(
        world: &World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
    ) -> Result<f64, String> {
        let planet = terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let p = transform.to_local(position(x, y, z)?);
        // Over the highest ground its share of the distance will do: exact
        // ground would be made for every place passed over.
        if planet.grid().radial(p) > planet.outer_radius() {
            return Ok(planet.eye_height(p, Matter::Ground, Made::Wait).metres);
        }
        Ok(planet.ground_height_of(p, Matter::Ground))
    }

    /// The name of the biome the point stands over, of the terrain's biome
    /// table (the leading one where biomes blend); empty without a table.
    #[world_method(pure, category = "Voxel|Ground")]
    fn biome_at(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<String, String> {
        let planet = terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        let p = transform.to_local(position(x, y, z)?);
        Ok(planet.biome(p).unwrap_or_default().to_string())
    }

    /// [`Self::ground_altitude`] for a camera, which must not wait: off by a
    /// sixteenth of itself at most, or by more for the moment that ground
    /// nobody was near is being made.
    #[world_method(pure, category = "Voxel|Ground")]
    fn eye_altitude(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        let (planet, p) = eye_at(world, entity, x, y, z)?;
        let seen = planet.eye_height(p, Matter::Ground, Made::Now);
        Ok(eye_answer(world, entity, p, seen))
    }

    /// The local vertical at the point (a planet's radial, a plane's +Y):
    /// its x component.
    #[world_method(pure, category = "Voxel|Ground")]
    fn ground_up_x(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        Ok(local_up(world, entity, x, y, z)?.x)
    }

    /// The local vertical's y component ([`Self::ground_up_x`]).
    #[world_method(pure, category = "Voxel|Ground")]
    fn ground_up_y(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        Ok(local_up(world, entity, x, y, z)?.y)
    }

    /// The local vertical's z component ([`Self::ground_up_x`]).
    #[world_method(pure, category = "Voxel|Ground")]
    fn ground_up_z(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        Ok(local_up(world, entity, x, y, z)?.z)
    }

    /// How far the point must rise along the local vertical to stand just
    /// above the ground when it is inside it (0 in air: tunnels and caves
    /// dug into it are air). 0 too while the ground there is being made.
    #[world_method(pure, category = "Voxel|Ground")]
    fn ground_lift(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        let (planet, p) = eye_at(world, entity, x, y, z)?;
        let grid = planet.grid();
        if grid.radial(p) > planet.outer_radius() {
            return Ok(0.0);
        }
        if !planet.is_ground_made(p) {
            // Air around it needs no exact ground, and asks for none.
            let seen = planet.eye_clearance(p, Made::Now);
            eye_answer(world, entity, p, seen);
            return Ok(0.0);
        }
        if !planet.solid_point(p, Matter::Ground) {
            return Ok(0.0);
        }
        let lifted = planet.surface_point_of(p, 0.5, Matter::Ground);
        Ok((lifted - p).dot(grid.up(p)).max(0.0))
    }

    /// The nearest a camera at the point may clip, in metres: a quarter of
    /// the clear air around it (5 cm to 50 km), so depth precision follows
    /// the camera from the ground to orbit without clipping the terrain.
    #[world_method(pure, category = "Voxel|Ground")]
    fn clip_near(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        let (planet, p) = eye_at(world, entity, x, y, z)?;
        let seen = planet.eye_clearance(p, Made::Now);
        Ok((eye_answer(world, entity, p, seen) * 0.25).clamp(0.05, 50_000.0))
    }

    /// The farthest a camera at the point may need to see, in metres: the
    /// whole world and 40,000 km past it.
    #[world_method(pure, category = "Voxel|Ground")]
    fn clip_far(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<f64, String> {
        terrain_world(world, entity)?;
        let transform = terrain_transform(world, entity)?;
        Ok(transform.to_local(position(x, y, z)?).length() + 40_000_000.0)
    }
}

/// The world shown of the terrain `entity`, and a point in its frame.
fn eye_at(
    world: &World,
    entity: Entity,
    x: f64,
    y: f64,
    z: f64,
) -> Result<(Arc<Planet>, DVec3), String> {
    let planet = terrain_world(world, entity)?;
    let transform = terrain_transform(world, entity)?;
    Ok((planet, transform.to_local(position(x, y, z)?)))
}

/// What an eye at `p` was answered. Where finer ground waits to be made, the
/// world's workers make it, for a later frame.
fn eye_answer(world: &World, entity: Entity, p: DVec3, seen: EyeAnswer) -> f64 {
    /// Its watch among the world's queries: the latest eye that waits.
    const EYE: u64 = u64::MAX;
    if seen.waiting
        && let Some(queries) = crate::runtime::VoxelTerrainRuntime::of(world, entity)
            .as_ref()
            .and_then(|runtime| runtime.queries())
    {
        queries.watch(EYE, Query::Eye { at: p });
    }
    seen.metres
}

/// The world-space local vertical of the terrain `entity` at a point.
fn local_up(world: &World, entity: Entity, x: f64, y: f64, z: f64) -> Result<DVec3, String> {
    let p = position(x, y, z)?;
    let transform = terrain_transform(world, entity)?;
    let local_p = transform.to_local(p);
    let up = match terrain(world, entity)?.shape {
        VoxelWorldShape::Sphere => local_p.try_normalize().unwrap_or(DVec3::Y),
        VoxelWorldShape::Plane | VoxelWorldShape::InfinitePlane => DVec3::Y,
    };
    Ok(transform.dir_to_world(up))
}

/// The grid of the terrain `entity` (no world needed).
fn terrain_grid(world: &World, entity: Entity) -> Result<Grid, String> {
    let component = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    entity_grid(world, entity, component)
}

/// The terrain instance `entity` names: the instance itself, or the first
/// terrain instance of its owner object.
fn terrain_instance(world: &World, entity: Entity) -> Result<Entity, String> {
    if world.get::<VoxelTerrainComponent>(entity).is_some() {
        return Ok(entity);
    }
    let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
    pulsar_world_registry::instances::resolve_instance(world, owner, "VoxelTerrainComponent", 0)
        .ok_or_else(|| "the object has no voxel terrain".into())
}

fn terrain(world: &World, entity: Entity) -> Result<&VoxelTerrainComponent, String> {
    let instance = terrain_instance(world, entity)?;
    world
        .get::<VoxelTerrainComponent>(instance)
        .ok_or_else(|| "the object has no voxel terrain".into())
}

fn terrain_mut(
    world: &mut World,
    entity: Entity,
) -> Result<pulsar_scenedb::Mut<'_, VoxelTerrainComponent>, String> {
    let instance = terrain_instance(world, entity)?;
    world
        .get_mut::<VoxelTerrainComponent>(instance)
        .ok_or_else(|| "the object has no voxel terrain".into())
}

fn positive(value: f64, what: &str) -> Result<f64, String> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{what} must be positive and finite"))
    }
}

fn non_negative(value: f64, what: &str) -> Result<f32, String> {
    if value.is_finite() && value >= 0.0 {
        Ok(value as f32)
    } else {
        Err(format!("{what} must be zero or more"))
    }
}

// Every setting of the world, for scripts (a game's random worlds): the
// world rebuilds from the new settings, and its sky follows its air.
#[pulsar_scenedb::component_methods]
impl VoxelTerrainComponent {
    /// The world's shape: "sphere", "plane" or "infinite_plane".
    #[world_method(pure, category = "Voxel|World")]
    fn world_shape(world: &World, entity: Entity) -> Result<String, String> {
        Ok(match terrain(world, entity)?.shape {
            VoxelWorldShape::Sphere => "sphere",
            VoxelWorldShape::Plane => "plane",
            VoxelWorldShape::InfinitePlane => "infinite_plane",
        }
        .into())
    }

    #[world_method(category = "Voxel|World")]
    fn set_world_shape(world: &mut World, entity: Entity, shape: String) -> Result<(), String> {
        let shape = match shape.to_ascii_lowercase().as_str() {
            "sphere" | "planet" => VoxelWorldShape::Sphere,
            "plane" => VoxelWorldShape::Plane,
            "infinite_plane" | "infinite" => VoxelWorldShape::InfinitePlane,
            other => {
                return Err(format!(
                    "unknown world shape {other:?} (sphere, plane, infinite_plane)"
                ));
            }
        };
        terrain_mut(world, entity)?.shape = shape;
        Ok(())
    }

    /// Whether the ground is smooth (else blocks).
    #[world_method(pure, category = "Voxel|World")]
    fn is_smooth(world: &World, entity: Entity) -> Result<bool, String> {
        Ok(terrain(world, entity)?.surface == VoxelSurface::Smooth)
    }

    #[world_method(category = "Voxel|World")]
    fn set_smooth(world: &mut World, entity: Entity, smooth: bool) -> Result<(), String> {
        terrain_mut(world, entity)?.surface = if smooth {
            VoxelSurface::Smooth
        } else {
            VoxelSurface::Blocks
        };
        Ok(())
    }

    /// A sphere's radius in metres.
    #[world_method(pure, category = "Voxel|World")]
    fn planet_radius(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(terrain(world, entity)?.planet_radius)
    }

    #[world_method(category = "Voxel|World")]
    fn set_planet_radius(world: &mut World, entity: Entity, radius_m: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.planet_radius = positive(radius_m, "a planet's radius")?;
        Ok(())
    }

    /// A finite plane's edge in metres.
    #[world_method(pure, category = "Voxel|World")]
    fn plane_size(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(terrain(world, entity)?.plane_size)
    }

    #[world_method(category = "Voxel|World")]
    fn set_plane_size(world: &mut World, entity: Entity, size_m: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.plane_size = positive(size_m, "a plane's size")?;
        Ok(())
    }

    /// A base voxel's edge in metres, as authored (0.1 to 1).
    #[world_method(category = "Voxel|World")]
    fn set_voxel_size(world: &mut World, entity: Entity, size_m: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.voxel_size =
            positive(size_m, "a voxel's size")?.clamp(0.1, 1.0);
        Ok(())
    }

    /// The generator's seed.
    #[world_method(pure, category = "Voxel|Generation")]
    fn seed(world: &World, entity: Entity) -> Result<i64, String> {
        Ok(terrain(world, entity)?.seed as i64)
    }

    #[world_method(category = "Voxel|Generation")]
    fn set_seed(world: &mut World, entity: Entity, seed: i64) -> Result<(), String> {
        terrain_mut(world, entity)?.seed = seed as u64;
        Ok(())
    }

    /// Replace the world's features with a preset's: "earth", "moon",
    /// "desert", "volcanic", "ice", "red_desert", "islands" or "none"
    /// (`FeatureRecipe::PRESETS`).
    #[world_method(category = "Voxel|Features")]
    fn use_feature_preset(world: &mut World, entity: Entity, name: String) -> Result<(), String> {
        let preset = FeatureRecipe::preset(&name).ok_or_else(|| {
            format!(
                "unknown feature preset {name:?} ({})",
                FeatureRecipe::PRESETS.join(", ")
            )
        })?;
        terrain_mut(world, entity)?.features = crate::feature_spawns(&preset);
        Ok(())
    }

    /// Number of feature spawns (what grows where).
    #[world_method(pure, category = "Voxel|Features")]
    fn feature_spawn_count(world: &World, entity: Entity) -> Result<u32, String> {
        Ok(terrain(world, entity)?.features.len() as u32)
    }

    /// The world's air: "custom" (the authored sky), "none", "earthlike",
    /// "thin" or "dense".
    /// How strongly the planet pulls at its ground, m/s² (0: the level's
    /// gravity acts here too).
    #[world_method(pure, category = "Voxel|Environment")]
    fn gravity(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.gravity))
    }

    #[world_method(category = "Voxel|Environment")]
    fn set_gravity(world: &mut World, entity: Entity, gravity: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.gravity = non_negative(gravity, "gravity")?;
        Ok(())
    }

    /// How far from its centre the planet pulls, in its radii.
    #[world_method(pure, category = "Voxel|Environment")]
    fn gravity_reach(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(terrain(world, entity)?.gravity_reach)
    }

    #[world_method(category = "Voxel|Environment")]
    fn set_gravity_reach(world: &mut World, entity: Entity, radii: f64) -> Result<(), String> {
        let radii = f64::from(non_negative(radii, "a reach")?);
        terrain_mut(world, entity)?.gravity_reach = radii;
        Ok(())
    }

    #[world_method(pure, category = "Voxel|Environment")]
    fn air(world: &World, entity: Entity) -> Result<String, String> {
        Ok(terrain(world, entity)?.air.name().into())
    }

    #[world_method(category = "Voxel|Environment")]
    fn set_air(world: &mut World, entity: Entity, air: String) -> Result<(), String> {
        let air = VoxelAir::from_name(&air)
            .ok_or_else(|| format!("unknown air {air:?} ({})", VoxelAir::NAMES.join(", ")))?;
        terrain_mut(world, entity)?.air = air;
        Ok(())
    }

    /// How much air (1: the preset's).
    #[world_method(pure, category = "Voxel|Environment")]
    fn air_density(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.air_density))
    }

    #[world_method(category = "Voxel|Environment")]
    fn set_air_density(world: &mut World, entity: Entity, density: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.air_density = non_negative(density, "air density")?;
        Ok(())
    }

    /// The sky's tint (each channel times the preset's).
    #[world_method(category = "Voxel|Environment")]
    fn set_air_tint(
        world: &mut World,
        entity: Entity,
        red: f64,
        green: f64,
        blue: f64,
    ) -> Result<(), String> {
        let tint = [
            non_negative(red, "a tint")?,
            non_negative(green, "a tint")?,
            non_negative(blue, "a tint")?,
        ];
        terrain_mut(world, entity)?.air_tint = tint;
        Ok(())
    }

    #[world_method(pure, category = "Voxel|Environment")]
    fn air_tint_red(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.air_tint[0]))
    }

    #[world_method(pure, category = "Voxel|Environment")]
    fn air_tint_green(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.air_tint[1]))
    }

    #[world_method(pure, category = "Voxel|Environment")]
    fn air_tint_blue(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.air_tint[2]))
    }

    /// Haze and dust (1: the preset's).
    #[world_method(pure, category = "Voxel|Environment")]
    fn air_haze(world: &World, entity: Entity) -> Result<f64, String> {
        Ok(f64::from(terrain(world, entity)?.air_haze))
    }

    #[world_method(category = "Voxel|Environment")]
    fn set_air_haze(world: &mut World, entity: Entity, haze: f64) -> Result<(), String> {
        terrain_mut(world, entity)?.air_haze = non_negative(haze, "haze")?;
        Ok(())
    }

    /// Whether the world can be dug and built.
    #[world_method(pure, category = "Voxel|Editing")]
    fn is_editable(world: &World, entity: Entity) -> Result<bool, String> {
        Ok(terrain(world, entity)?.editable)
    }

    #[world_method(category = "Voxel|Editing")]
    fn set_editable(world: &mut World, entity: Entity, editable: bool) -> Result<(), String> {
        terrain_mut(world, entity)?.editable = editable;
        Ok(())
    }
}

/// The layers instance `entity` names: the instance itself, or the first
/// layers instance of its owner object (a sibling component or the object).
fn layers_instance(world: &World, entity: Entity) -> Result<Entity, String> {
    if world.get::<VoxelTerrainLayersComponent>(entity).is_some() {
        return Ok(entity);
    }
    let owner = pulsar_scene_model::attachments::owner_of(world, entity).unwrap_or(entity);
    pulsar_world_registry::instances::resolve_instance(
        world,
        owner,
        "VoxelTerrainLayersComponent",
        0,
    )
    .ok_or_else(|| "the object has no terrain layers".into())
}

fn layers_mut(
    world: &mut World,
    entity: Entity,
) -> Result<pulsar_scenedb::Mut<'_, VoxelTerrainLayersComponent>, String> {
    let instance = layers_instance(world, entity)?;
    world
        .get_mut::<VoxelTerrainLayersComponent>(instance)
        .ok_or_else(|| "the object has no terrain layers".into())
}

fn layer_mut(stack: &mut VoxelTerrainStack, index: u32) -> Result<&mut VoxelTerrainLayer, String> {
    let count = stack.layers.len();
    stack
        .layers
        .get_mut(index as usize)
        .ok_or_else(|| format!("layer {index} out of {count}"))
}

// Scripting surface of the layer stack: a game shapes (or randomizes) its
// worlds by changing layers; the terrain rebuilds from the new settings.
#[pulsar_scenedb::component_methods]
impl VoxelTerrainLayersComponent {
    /// Replace the stack with a preset: "earth", "moon", "desert",
    /// "volcanic", "ice", "red_desert", "islands", "biomes" or "flat"
    /// (`VoxelTerrainStack::PRESETS`).
    #[world_method(category = "Voxel")]
    fn use_preset(world: &mut World, entity: Entity, name: String) -> Result<(), String> {
        let preset = VoxelTerrainStack::preset(&name).ok_or_else(|| {
            format!(
                "unknown terrain preset {name:?} ({})",
                VoxelTerrainStack::PRESETS.join(", ")
            )
        })?;
        layers_mut(world, entity)?.stack = preset;
        Ok(())
    }

    /// Number of layers in the stack (enabled or not).
    #[world_method(pure, category = "Voxel")]
    fn layer_count(world: &World, entity: Entity) -> Result<u32, String> {
        let instance = layers_instance(world, entity)?;
        let stack = world
            .get::<VoxelTerrainLayersComponent>(instance)
            .ok_or("the object has no terrain layers")?;
        Ok(stack.stack.layers.len() as u32)
    }

    /// Append a layer of `kind` (Hills, Mountains, Craters, ...) with its
    /// default parameters; returns its index.
    #[world_method(category = "Voxel")]
    fn add_layer(world: &mut World, entity: Entity, kind: String) -> Result<u32, String> {
        let kind: VoxelLayerKind = serde_json::from_value(serde_json::Value::String(kind.clone()))
            .map_err(|_| format!("unknown layer kind {kind:?}"))?;
        let mut component = layers_mut(world, entity)?;
        component.stack.layers.push(VoxelTerrainLayer::new(kind));
        Ok(component.stack.layers.len() as u32 - 1)
    }

    #[world_method(category = "Voxel")]
    fn remove_layer(world: &mut World, entity: Entity, index: u32) -> Result<(), String> {
        let mut component = layers_mut(world, entity)?;
        layer_mut(&mut component.stack, index)?;
        component.stack.layers.remove(index as usize);
        Ok(())
    }

    /// Remove every layer of `kind` (Hills, Mountains, Craters, ...), as a
    /// script does before adding its own; returns how many it removed.
    #[world_method(category = "Voxel")]
    fn remove_layers_of_kind(
        world: &mut World,
        entity: Entity,
        kind: String,
    ) -> Result<u32, String> {
        let kind: VoxelLayerKind = serde_json::from_value(serde_json::Value::String(kind.clone()))
            .map_err(|_| format!("unknown layer kind {kind:?}"))?;
        let mut component = layers_mut(world, entity)?;
        let before = component.stack.layers.len();
        component.stack.layers.retain(|l| l.kind != kind);
        Ok((before - component.stack.layers.len()) as u32)
    }

    #[world_method(category = "Voxel")]
    fn set_layer_enabled(
        world: &mut World,
        entity: Entity,
        index: u32,
        enabled: bool,
    ) -> Result<(), String> {
        layer_mut(&mut layers_mut(world, entity)?.stack, index)?.enabled = enabled;
        Ok(())
    }

    /// The layer's main height in metres (amplitude, depth or plateau height).
    #[world_method(category = "Voxel")]
    fn set_layer_height(
        world: &mut World,
        entity: Entity,
        index: u32,
        height_m: f64,
    ) -> Result<(), String> {
        layer_mut(&mut layers_mut(world, entity)?.stack, index)?.height_m = height_m;
        Ok(())
    }

    /// The layer's scale in kilometres (first wavelength or largest feature).
    #[world_method(category = "Voxel")]
    fn set_layer_scale(
        world: &mut World,
        entity: Entity,
        index: u32,
        scale_km: f64,
    ) -> Result<(), String> {
        layer_mut(&mut layers_mut(world, entity)?.stack, index)?.scale_km = scale_km;
        Ok(())
    }

    /// The share of the surface the layer covers (regions, basins, craters).
    #[world_method(category = "Voxel")]
    fn set_layer_coverage(
        world: &mut World,
        entity: Entity,
        index: u32,
        coverage: f64,
    ) -> Result<(), String> {
        layer_mut(&mut layers_mut(world, entity)?.stack, index)?.coverage = coverage;
        Ok(())
    }
}
