//! Voxel tools for an assistant: the level's voxel worlds, the ground at a
//! point, sculpting at given points, and the ready-made worlds.
//!
//! They add no brush and no command of their own. A sculpt call makes the
//! brush's stamps (`voxel_component::sculpt::stamp_at`) as one stroke
//! ([`as_stroke`]), and adding a world runs the Terrain panel's command
//! ([`super::add_world`]): each is one undo step.
//!
//! A call runs on a worker thread. It takes the level's locks only for a
//! moment at a time and works the stamps out without them, so neither the
//! editor nor its viewport waits for it. Where it has to wait, for a world to
//! be built or a person's stroke to end, it asks again until its time is up.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use engine_backend::scene::{Name, SceneWorldExt, attachments, level_instances};
use glam::DVec3;
use helio_voxel_world::VolumeTransform;
use helio_voxel_world::planet::Planet;
use parking_lot::{RwLockReadGuard, RwLockWriteGuard};
use pulsar_scenedb::{Entity, World};
use rust_i18n::t;
use serde_json::{Value, json};
use tool_registry::ToolContext;
use tool_registry_macros::tool;
use ui_level_editor::LevelEditorState;
use ui_level_editor::ai_tools::{StateArc, edit_scene, open_scene};
use ui_level_editor::commands::{SceneCommand, execute_command};
use ui_level_editor::extend::ExtensionCommand;
use voxel_component::data::{VoxelBrushEdit, VoxelBrushOp};
use voxel_component::ground::{WorldStatus, check_point, ground_at, reaches_ground, world_status};
use voxel_component::materials::{name_of, offered};
use voxel_component::presets::VoxelWorldPreset;
use voxel_component::sculpt::{
    MIN_STRENGTH, VoxelBrushRequest, VoxelBrushTool, script_brush, stamp_at,
};
use voxel_component::shapes::entry_of;
use voxel_component::world::{append_edits, material, terrain_transform};
use voxel_component::{
    AsteroidFieldComponent, VoxelBlockShape, VoxelMaterial, VoxelSurface, VoxelTerrainComponent,
    VoxelWorldShape,
};

use super::add_world::{AddToSky, AddVoxelWorld, SkyObject};
use super::state::{MIN_RADIUS_M, VoxelSculptDomain, VoxelStroke, as_stroke, in_progress};

/// Where the `#[tool]` macro lists the tools of this file (the root registers
/// it as an `ui_level_editor::extend::AiToolNamespace`).
pub const AI_TOOL_NAMESPACE: &str = module_path!();

/// The most points one call takes. The tools' texts say the number.
const MAX_POINTS: usize = 256;
/// The largest brush one call takes, in metres. The tools' texts say it.
const MAX_CALL_RADIUS_M: f64 = 500.0;
/// How long a call waits, in seconds: usually, and at most.
const WAIT_S: f64 = 20.0;
const LONGEST_WAIT_S: f64 = 120.0;
/// How often a waiting call looks again.
const POLL: Duration = Duration::from_millis(25);

const ASTEROIDS: &str = "asteroids";
const STILL_BUILDING: &str = "The voxel world is still being built. Its level's viewport builds \
     it while it is drawn: keep the level visible, and call again, or give a longer \
     `timeout_seconds`.";
const SOMEONE_SCULPTS: &str =
    "Somebody is sculpting in this level right now. Call again when their stroke has ended.";

// ── The level a call is for ─────────────────────────────────────────────────

/// The level that was open when a call began. An editor's state outlives it:
/// another level may open in it while the call waits, and the call must not
/// touch that one.
struct Level<'a> {
    state: &'a StateArc,
    epoch: u64,
}

impl<'a> Level<'a> {
    fn of(state: &'a StateArc) -> Result<Self> {
        let epoch = state.read().scene.level_epoch;
        let level = Self { state, epoch };
        level.read()?;
        Ok(level)
    }

    /// Whether `state` still has it. While a level loads, the world may be
    /// either one's.
    fn is_open_in(&self, state: &LevelEditorState) -> bool {
        state.scene.level_epoch == self.epoch && !state.scene.is_loading()
    }

    fn check(&self, state: &LevelEditorState) -> Result<()> {
        if !self.is_open_in(state) {
            bail!(
                "Another level was opened, or one is being loaded, so the call stopped. Nothing \
                 was changed. Call again for the level that is open then."
            );
        }
        Ok(())
    }

    fn read(&self) -> Result<RwLockReadGuard<'a, LevelEditorState>> {
        let state = self.state.read();
        self.check(&state)?;
        Ok(state)
    }

    fn write(&self) -> Result<RwLockWriteGuard<'a, LevelEditorState>> {
        let state = self.state.write();
        self.check(&state)?;
        Ok(state)
    }
}

// ── Waiting ─────────────────────────────────────────────────────────────────

/// One look at something a call may have to wait for.
enum Look<T> {
    Done(T),
    /// Not yet, and what for.
    Wait(&'static str),
}

/// `look` until it is done, or what it still waits for at `deadline`.
fn until<T>(
    deadline: Instant,
    mut look: impl FnMut() -> Result<Look<T>>,
) -> Result<std::result::Result<T, &'static str>> {
    loop {
        let why = match look()? {
            Look::Done(done) => return Ok(Ok(done)),
            Look::Wait(why) => why,
        };
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(Err(why));
        }
        std::thread::sleep(POLL.min(left));
    }
}

/// When a call that may wait `timeout_seconds` gives up.
fn deadline(timeout_seconds: Option<f64>) -> Result<Instant> {
    let seconds = timeout_seconds.unwrap_or(WAIT_S);
    if !(0.0..=LONGEST_WAIT_S).contains(&seconds) {
        bail!("`timeout_seconds` must be 0 to {LONGEST_WAIT_S}");
    }
    Ok(Instant::now() + Duration::from_secs_f64(seconds))
}

// ── The level's worlds ──────────────────────────────────────────────────────

/// Every voxel terrain on an object, by the object's id.
fn terrains(world: &World) -> Vec<(String, Entity, Entity)> {
    let mut found: Vec<_> = world
        .query::<&VoxelTerrainComponent>()
        .filter_map(|(terrain, _)| {
            let owner = attachments::owner_of(world, terrain)?;
            Some((world.stable_id_of(owner)?.to_string(), owner, terrain))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.bits().cmp(&b.2.bits())));
    found
}

fn name_in(world: &World, object: Entity) -> String {
    let name = world.get::<Name>(object);
    name.map(|name| name.0.clone()).unwrap_or_default()
}

fn is_on(world: &World, terrain: Entity) -> bool {
    attachments::is_enabled(world, terrain)
        && world
            .get::<VoxelTerrainComponent>(terrain)
            .is_some_and(|terrain| terrain.enabled)
}

/// The voxel world a call is for: that of the object `id`, or the level's
/// only one.
fn find_world(world: &World, id: Option<&str>) -> Result<(String, Entity, Entity)> {
    let mut all = terrains(world);
    let Some(id) = id else {
        all.retain(|(_, _, terrain)| is_on(world, *terrain));
        return match all.len() {
            0 => bail!(
                "The level has no voxel world that is on. Add one with voxel_add_world or \
                 voxel_add_to_sky."
            ),
            1 => Ok(all.remove(0)),
            _ => {
                let ids: Vec<String> = all
                    .iter()
                    .map(|(id, owner, _)| format!("{id} ({})", name_in(world, *owner)))
                    .collect();
                bail!(
                    "The level has several voxel worlds; pass the `world_id` of one: {}",
                    ids.join(", ")
                )
            }
        };
    };
    if world.entity_for(id).is_none() {
        bail!("No object with id '{id}'. Use voxel_list_worlds to find ids.");
    }
    all.retain(|(owner, _, _)| owner == id);
    let on = all
        .iter()
        .position(|(_, _, terrain)| is_on(world, *terrain));
    match on {
        Some(at) => Ok(all.swap_remove(at)),
        None if all.is_empty() => {
            bail!("The object '{id}' has no voxel world. Use voxel_list_worlds to find ids.")
        }
        None => bail!("The voxel world of '{id}' is disabled."),
    }
}

/// A built world, as a call works on it without the level's locks.
struct Ready {
    id: String,
    owner: Entity,
    terrain: Entity,
    planet: Arc<Planet>,
    place: VolumeTransform,
    materials: Vec<VoxelMaterial>,
    shapes: Vec<VoxelBlockShape>,
}

impl Ready {
    /// The material the block `block` is made of.
    fn material_of(&self, block: u32) -> u32 {
        entry_of(&self.shapes, block).map_or(block, |entry| entry.material.0)
    }

    /// Whether the terrain still shows this world, in this place.
    fn holds(&self, world: &World) -> bool {
        matches!(world_status(world, self.terrain),
            WorldStatus::Ready(planet) if Arc::ptr_eq(&planet, &self.planet))
            && terrain_transform(world, self.terrain) == Ok(self.place)
    }
}

/// The world a call is for, once it is built with its newest edits.
fn ready(world: &World, id: Option<&str>) -> Result<Look<Ready>> {
    let (id, owner, terrain) = find_world(world, id)?;
    let planet = match world_status(world, terrain) {
        WorldStatus::Ready(planet) => planet,
        WorldStatus::Building => return Ok(Look::Wait(STILL_BUILDING)),
        WorldStatus::Failed(why) => bail!("The voxel world of '{id}' cannot be built: {why}"),
    };
    let component = world
        .get::<VoxelTerrainComponent>(terrain)
        .ok_or_else(|| anyhow!("The object '{id}' has no voxel world."))?;
    Ok(Look::Done(Ready {
        id,
        owner,
        terrain,
        planet,
        place: terrain_transform(world, terrain).map_err(|why| anyhow!(why))?,
        materials: component.materials.clone(),
        shapes: component.block_shapes.clone(),
    }))
}

// ── Arguments ───────────────────────────────────────────────────────────────

fn points_of(points: Vec<[f64; 3]>) -> Result<Vec<DVec3>> {
    if points.is_empty() {
        bail!("Pass at least one point.");
    }
    if points.len() > MAX_POINTS {
        bail!(
            "One call takes at most {MAX_POINTS} points and got {}. Nothing was done. Split them \
             over several calls.",
            points.len()
        );
    }
    Ok(points.into_iter().map(DVec3::from).collect())
}

/// The number of the material `name`: a name or a number the terrain offers.
fn material_id(materials: &[VoxelMaterial], name: &str) -> Result<u32> {
    let ids = offered(materials);
    let name = name.trim();
    let own = ids
        .iter()
        .copied()
        .find(|id| name_of(materials, *id).eq_ignore_ascii_case(name));
    own.or_else(|| material::from_name(name).filter(|id| ids.contains(id)))
        .ok_or_else(|| {
            let names: Vec<String> = ids.iter().map(|id| name_of(materials, *id)).collect();
            anyhow!(
                "This voxel world has no material '{name}'. It has: {}",
                names.join(", ")
            )
        })
}

/// What a sculpt call asks for.
struct Sculpt {
    world_id: Option<String>,
    points: Vec<DVec3>,
    /// The brush, but for its material.
    brush: VoxelBrushRequest,
    material: Option<String>,
}

impl Sculpt {
    fn new(
        tool: &str,
        points: Vec<[f64; 3]>,
        world_id: Option<String>,
        radius: Option<f64>,
        shape: Option<&str>,
        strength: Option<f64>,
        falloff: Option<f64>,
        material: Option<String>,
    ) -> Result<Self> {
        let usual = VoxelSculptDomain::default();
        let radius = radius.unwrap_or(f64::from(usual.radius_m));
        if radius > MAX_CALL_RADIUS_M {
            bail!(
                "One call takes a radius of at most {MAX_CALL_RADIUS_M} m and got {radius}. \
                 Nothing was changed."
            );
        }
        // As the panel's slider ends.
        if radius < f64::from(MIN_RADIUS_M) - 1.0e-6 {
            bail!("`radius` must be at least {MIN_RADIUS_M} m.");
        }
        let brush = script_brush(tool, shape.unwrap_or("sphere"), radius, usual.material)
            .map_err(|why| anyhow!(why))?;
        let least = f64::from(MIN_STRENGTH);
        let strength = strength.unwrap_or(1.0);
        if !(least - 1.0e-6..=1.0).contains(&strength) {
            bail!("`strength` must be {MIN_STRENGTH} to 1.");
        }
        let falloff = falloff.unwrap_or(0.0);
        if !(0.0..=1.0).contains(&falloff) {
            bail!("`falloff` must be 0 to 1.");
        }
        Ok(Self {
            world_id,
            points: points_of(points)?,
            brush: VoxelBrushRequest {
                strength: strength as f32,
                falloff: falloff as f32,
                ..brush
            },
            material,
        })
    }

    /// The brush for `ready`'s world. Without a material, what it puts down is
    /// the ground's own at the first point.
    fn brush_in(&self, ready: &Ready) -> Result<VoxelBrushRequest> {
        let material = match &self.material {
            Some(name) => material_id(&ready.materials, name)?,
            None if self.brush.op == VoxelBrushOp::Paint => {
                bail!("`paint` needs a `material`; voxel_list_worlds lists them.")
            }
            None if self.brush.op == VoxelBrushOp::Remove => self.brush.material,
            None => {
                let ground = ground_at(&ready.planet, &ready.place, self.points[0]);
                let block = ground.map_err(|why| anyhow!(why))?.block;
                let of = ready.material_of(block);
                // Nothing to go by where everything is dug away.
                if material::is_solid(of) {
                    of
                } else {
                    self.brush.material
                }
            }
        };
        Ok(VoxelBrushRequest {
            material,
            ..self.brush
        })
    }
}

/// What the stamps of a sculpt call edit, and the points, counted from 0,
/// whose stamp does not come to the ground.
type Stamps = (Vec<VoxelBrushEdit>, Vec<usize>);

impl Sculpt {
    /// The brush would take a point past the edge of the world to its border.
    fn check_points(&self, ready: &Ready) -> Result<()> {
        for (at, point) in self.points.iter().enumerate() {
            check_point(&ready.planet, &ready.place, *point).map_err(|why| {
                anyhow!("points[{at}], {point}, is no place to sculpt: {why}. Nothing was changed.")
            })?;
        }
        Ok(())
    }

    /// The stamps of `brush` on `ready`'s world. Each sees the ground as it is
    /// now, without those before it.
    fn stamps(&self, ready: &Ready, brush: VoxelBrushRequest, deadline: Instant) -> Result<Stamps> {
        let (planet, place) = (&*ready.planet, &ready.place);
        // As a stroke does, flatten keeps its first point's height.
        let level = planet.grid().radial(place.to_local(self.points[0]));
        let level = (brush.tool == VoxelBrushTool::Flatten).then_some(level);
        let (mut edits, mut off_ground) = (Vec::new(), Vec::new());
        for (at, point) in self.points.iter().enumerate() {
            if at > 0 && Instant::now() >= deadline {
                bail!(
                    "The time ran out with {at} of {} stamps worked out. Nothing was changed. \
                     Pass fewer points, or a longer `timeout_seconds`.",
                    self.points.len()
                );
            }
            let stamp = stamp_at(planet, place, *point, level, brush)
                .map_err(|why| anyhow!("points[{at}], {point}: {why}. Nothing was changed."))?;
            edits.extend(stamp);
            if !reaches_ground(planet, place, *point, level, brush) {
                off_ground.push(at);
            }
        }
        Ok((edits, off_ground))
    }

    fn off_ground_note(&self) -> &'static str {
        match (self.brush.tool, self.brush.op) {
            (VoxelBrushTool::Flatten, _) => {
                "At the `off_ground` points the first point's height is farther from the ground \
                 than the brush's radius, so the ground there was not leveled: the stamp cut or \
                 filled above or below it. Undo, and use a larger radius or a nearer height."
            }
            (_, VoxelBrushOp::Add) => {
                "The stamps at the `off_ground` points hang in the air. Undo if that is not meant; \
                 voxel_read_ground gives points on the ground."
            }
            _ => {
                "The stamps at the `off_ground` points are in the air, so they most likely changed \
                 nothing. voxel_read_ground gives points on the ground."
            }
        }
    }
}

// ── Changing the level ──────────────────────────────────────────────────────

/// Whether the level can be changed right now. A call that waited asks again:
/// Play may have started, or a person begun a stroke. One that has ended is
/// finished here, as the viewport's next frame would.
fn may_change(state: &mut LevelEditorState) -> Result<Look<()>> {
    if !state.scene.is_edit_mode() {
        bail!("Play-In-Editor started, so nothing was changed. Call again when it has stopped.");
    }
    if let Some(why) = state.scene.why_edits_are_refused() {
        bail!("The level cannot be changed now. {why} Nothing was changed.");
    }
    VoxelStroke::finish(state, false);
    Ok(match in_progress(state) {
        Some(_) => Look::Wait(SOMEONE_SCULPTS),
        None => Look::Done(()),
    })
}

fn sculpt(level: &Level, asked: &Sculpt, deadline: Instant) -> Result<Value> {
    let done = until(deadline, || {
        // First the stroke: what it digs is ground this one starts from.
        if let Look::Wait(why) = may_change(&mut *level.write()?)? {
            return Ok(Look::Wait(why));
        }
        let ready = {
            let state = level.read()?;
            let world = state.scene.world();
            let ready = match ready(&world, asked.world_id.as_deref())? {
                Look::Done(ready) => ready,
                Look::Wait(why) => return Ok(Look::Wait(why)),
            };
            if level_instances::is_member(&world, ready.owner) {
                bail!(
                    "The voxel world '{}' belongs to a sublevel. Open the sublevel's own level \
                     to edit it.",
                    ready.id
                );
            }
            let editable = world
                .get::<VoxelTerrainComponent>(ready.terrain)
                .is_some_and(|terrain| terrain.editable);
            if !editable {
                bail!(
                    "The voxel world '{}' is not editable (`editable` is off).",
                    ready.id
                );
            }
            ready
        };
        asked.check_points(&ready)?;
        let brush = asked.brush_in(&ready)?;
        let (edits, off_ground) = asked.stamps(&ready, brush, deadline)?;

        let mut state = level.write()?;
        if let Look::Wait(why) = may_change(&mut state)? {
            return Ok(Look::Wait(why));
        }
        if !ready.holds(&state.scene.world()) {
            return Ok(Look::Wait(
                "The voxel world keeps changing while the call works on it. Call again.",
            ));
        }
        as_stroke(&mut state, |world| {
            append_edits(world, ready.terrain, edits)
        })
        .map_err(|why| anyhow!("{why}. Nothing was changed."))?;
        Ok(Look::Done((ready, brush, off_ground)))
    })?;
    let (ready, brush, off_ground) = done.map_err(|why| anyhow!("{why} Nothing was changed."))?;

    // The edit is made; what is left is to see it.
    let shown = until(deadline, || {
        let state = level.state.read();
        if !level.is_open_in(&state) {
            return Ok(Look::Done(Some(
                "The change was made. Another level was opened, or one is being loaded, before \
                 the ground showed it."
                    .to_owned(),
            )));
        }
        let world = state.scene.world();
        Ok(match world_status(&world, ready.terrain) {
            WorldStatus::Ready(_) => Look::Done(None),
            WorldStatus::Failed(why) => Look::Done(Some(format!(
                "The change is made and can be undone, but the world cannot be built: {why}"
            ))),
            WorldStatus::Building => Look::Wait(
                "The change is made and can be undone, but the ground does not show it yet. Do \
                 not repeat the call. voxel_read_ground waits for it.",
            ),
        })
    })?;
    let mut answer = json!({
        "changed": true,
        "world_id": ready.id,
        "stamps": asked.points.len(),
        "undo_steps": 1,
        "ground_is_updated": matches!(shown, Ok(None)),
    });
    if brush.op != VoxelBrushOp::Remove && brush.tool != VoxelBrushTool::Smooth {
        answer["material"] = json!(name_of(&ready.materials, brush.material));
    }
    let mut notes = Vec::new();
    if !off_ground.is_empty() {
        notes.push(asked.off_ground_note().to_owned());
        answer["off_ground"] = json!(off_ground);
    }
    notes.extend(shown.unwrap_or_else(|why| Some(why.to_owned())));
    if !notes.is_empty() {
        answer["note"] = json!(notes.join(" "));
    }
    Ok(answer)
}

/// Run a command of the Terrain panel.
fn run<C: ExtensionCommand + 'static>(
    level: &Level,
    deadline: Instant,
    make: impl Fn() -> C,
) -> Result<Value> {
    let done = until(deadline, || {
        let mut state = level.write()?;
        if let Look::Wait(why) = may_change(&mut state)? {
            return Ok(Look::Wait(why));
        }
        let command = SceneCommand::Extension(Box::new(make()));
        Ok(Look::Done(execute_command(&mut state, command)))
    })?;
    let result = done.map_err(|why| anyhow!("{why} Nothing was changed."))?;
    if !result.changed {
        bail!("Nothing was added: {}", result.no_op_reason);
    }
    Ok(json!({
        "changed": true,
        // Both commands name the new world's object first.
        "world_id": result.affected_ids.first(),
        "affected_ids": result.affected_ids,
        "undo_steps": 1,
        "note": "The world is being built now. voxel_list_worlds says when it is ready.",
    }))
}

// ── Ready-made worlds ───────────────────────────────────────────────────────

/// What a call names a preset by: `red_desert`.
fn preset_id(preset: VoxelWorldPreset) -> String {
    preset.name().to_ascii_lowercase().replace(' ', "_")
}

/// The one of `presets` that `id` names.
fn preset(presets: impl Iterator<Item = VoxelWorldPreset>, id: &str) -> Result<VoxelWorldPreset> {
    let presets: Vec<_> = presets.collect();
    let wanted = id.trim().to_ascii_lowercase().replace([' ', '-'], "_");
    let found = presets.iter().find(|preset| preset_id(**preset) == wanted);
    found.copied().ok_or_else(|| {
        let ids: Vec<String> = presets.iter().map(|preset| preset_id(*preset)).collect();
        anyhow!("'{id}' cannot be added here. There are: {}", ids.join(", "))
    })
}

fn sky_object(id: &str) -> Result<SkyObject> {
    if id.trim().eq_ignore_ascii_case(ASTEROIDS) {
        return Ok(SkyObject::Asteroids);
    }
    preset(VoxelWorldPreset::planets(), id)
        .map(SkyObject::Planet)
        .map_err(|why| anyhow!("{why}, {ASTEROIDS}"))
}

// ── The answers ─────────────────────────────────────────────────────────────

fn world_json(world: &World, id: &str, owner: Entity, terrain: Entity) -> Option<Value> {
    let component = world.get::<VoxelTerrainComponent>(terrain)?;
    let (shape, size) = match component.shape {
        VoxelWorldShape::Sphere => ("planet", Some(("radius_m", component.planet_radius))),
        VoxelWorldShape::Plane => ("plane", Some(("size_m", component.plane_size))),
        VoxelWorldShape::InfinitePlane => ("infinite_plane", None),
    };
    let (status, problem) = match world_status(world, terrain) {
        WorldStatus::Ready(_) => ("ready", None),
        WorldStatus::Building => ("building", None),
        WorldStatus::Failed(why) if is_on(world, terrain) => ("failed", Some(why)),
        WorldStatus::Failed(_) => ("disabled", None),
    };
    let own: Vec<Value> = offered(&component.materials)
        .into_iter()
        .filter(|id| *id >= material::COUNT)
        .map(|id| json!({ "id": id, "name": name_of(&component.materials, id) }))
        .collect();
    let mut out = json!({
        "world_id": id,
        "name": name_in(world, owner),
        "status": status,
        "shape": shape,
        "voxel_size_m": component.voxel_size,
        "surface": match component.surface {
            VoxelSurface::Blocks => "blocks",
            VoxelSurface::Smooth => "smooth",
        },
        "position": terrain_transform(world, terrain).ok().map(|at| at.position.to_array()),
        "editable": component.editable,
        // Its own level is the one to edit.
        "in_sublevel": level_instances::is_member(world, owner),
        "edits": component.edits.len(),
        "own_materials": own,
    });
    if let Some((key, metres)) = size {
        out[key] = json!(metres);
    }
    if let Some(why) = problem {
        out["problem"] = json!(why);
    }
    Some(out)
}

fn worlds_json(world: &World) -> Value {
    let worlds: Vec<Value> = terrains(world)
        .into_iter()
        .filter_map(|(id, owner, terrain)| world_json(world, &id, owner, terrain))
        .collect();
    let mut fields: Vec<(String, String)> = world
        .query::<&AsteroidFieldComponent>()
        .filter_map(|(field, _)| {
            let owner = attachments::owner_of(world, field)?;
            Some((
                world.stable_id_of(owner)?.to_string(),
                name_in(world, owner),
            ))
        })
        .collect();
    fields.sort();
    let fields: Vec<Value> = fields
        .into_iter()
        .map(|(id, name)| json!({ "object_id": id, "name": name }))
        .collect();
    json!({
        "count": worlds.len(),
        "worlds": worlds,
        "built_in_materials": material::NAMES,
        "asteroid_fields": fields,
    })
}

fn read_ground(
    level: &Level,
    world_id: Option<&str>,
    points: &[DVec3],
    deadline: Instant,
) -> Result<Value> {
    let ready = until(deadline, || ready(&level.read()?.scene.world(), world_id))?
        .map_err(|why| anyhow!(why))?;
    let round = |value: f64| (value * 1000.0).round() / 1000.0;
    let mut rows = Vec::with_capacity(points.len());
    let mut unread = 0;
    for point in points {
        // Ground nobody was near is made as it is read.
        if !rows.is_empty() && Instant::now() >= deadline {
            unread = points.len() - rows.len();
            break;
        }
        rows.push(match ground_at(&ready.planet, &ready.place, *point) {
            Ok(ground) => {
                let of = ready.material_of(ground.block);
                let named = material::is_solid(of).then(|| name_of(&ready.materials, of));
                json!({
                    "ground": ground.point.to_array().map(round),
                    "height_m": round(ground.height),
                    "point_above_ground_m": round(ground.above),
                    "slope_degrees": round(ground.slope_degrees()),
                    "normal": ground.normal.to_array().map(round),
                    "up": ground.up.to_array().map(round),
                    "material": named,
                })
            }
            Err(why) => json!({ "problem": why }),
        });
    }
    let mut answer = json!({ "world_id": ready.id, "points": rows });
    if unread > 0 {
        answer["unread"] = json!(unread);
        answer["note"] =
            json!("The time ran out before the last points were read. Ask for them again.");
    }
    Ok(answer)
}

// ── The tools ───────────────────────────────────────────────────────────────

/// List the open level's voxel worlds: their id, whether each is built
/// (`ready`, `building`, `failed` or `disabled`), shape and size, voxel size,
/// whether it can be sculpted, and the materials there are. Lists its asteroid
/// fields too.
#[tool(category = "level_editor", effect = "read_only")]
pub fn voxel_list_worlds(ctx: &ToolContext) -> Result<Value> {
    let state = open_scene(ctx)?;
    let state = state.read();
    Ok(worlds_json(&state.scene.world()))
}

/// List the ready-made voxel worlds, and which tools add each to a level.
#[tool(category = "level_editor", effect = "read_only")]
pub fn voxel_list_presets() -> Result<Value> {
    let planets: Vec<_> = VoxelWorldPreset::planets().collect();
    let mut presets: Vec<Value> = VoxelWorldPreset::ALL
        .into_iter()
        .map(|preset| {
            // The Terrain panel's texts.
            let key = format!("LevelEditor.TerrainPanel.Preset.{preset:?}Desc");
            let mut added_by = vec!["voxel_add_world"];
            if planets.contains(&preset) {
                added_by.push("voxel_add_to_sky");
            }
            json!({
                "preset": preset_id(preset),
                "description": t!(key.as_str(), locale = "en"),
                "added_by": added_by,
            })
        })
        .collect();
    presets.push(json!({
        "preset": ASTEROIDS,
        "description": t!("LevelEditor.TerrainPanel.AsteroidsDesc", locale = "en"),
        "added_by": ["voxel_add_to_sky"],
    }));
    Ok(json!({ "presets": presets }))
}

/// Make a ready-made voxel world the level's own, as one undo step: its
/// terrain, sky, sun, haze, ground cover, wind and look. It REPLACES the
/// level's: the first voxel world with all that was sculpted in it, the sky,
/// haze, wind and ground cover go, and the sun and post-process look change.
/// The camera moves over the new ground. To keep what the level has, use
/// voxel_add_to_sky.
///
/// # Arguments
/// * `preset` - One of voxel_list_presets: earth, moon, desert, volcanic, ice,
///   red_desert, islands or blocks (flat and endless, to build on).
/// * `timeout_seconds` - How long to wait while somebody is sculpting.
///   Default 20, at most 120.
#[tool(category = "level_editor", effect = "destructive")]
pub fn voxel_add_world(
    ctx: &ToolContext,
    preset: String,
    timeout_seconds: Option<f64>,
) -> Result<Value> {
    let preset = self::preset(VoxelWorldPreset::ALL.into_iter(), &preset)?;
    let deadline = deadline(timeout_seconds)?;
    let state = edit_scene(ctx)?;
    run(&Level::of(&state)?, deadline, || AddVoxelWorld { preset })
}

/// Add a ready-made planet or a field of asteroids beside the worlds the level
/// has, out in the sky of the first, as one undo step. The level keeps what it
/// has. The camera stays, except that a field in a level with no voxel world
/// brings its own.
///
/// # Arguments
/// * `preset` - One of voxel_list_presets: earth, moon, desert, volcanic, ice,
///   red_desert, islands or asteroids.
/// * `timeout_seconds` - How long to wait while somebody is sculpting.
///   Default 20, at most 120.
#[tool(category = "level_editor", effect = "writes")]
pub fn voxel_add_to_sky(
    ctx: &ToolContext,
    preset: String,
    timeout_seconds: Option<f64>,
) -> Result<Value> {
    let object = sky_object(&preset)?;
    let deadline = deadline(timeout_seconds)?;
    let state = edit_scene(ctx)?;
    let mut answer = run(&Level::of(&state)?, deadline, || AddToSky(object))?;
    if let (SkyObject::Asteroids, Some(fields)) = (object, answer.as_object_mut()) {
        // A field is no world to sculpt or read.
        let id = fields.remove("world_id");
        fields.insert("object_id".into(), json!(id));
        fields.remove("note");
    }
    Ok(answer)
}

/// Read the ground of a voxel world straight below or above points: where it
/// is, its height (over a planet's radius, or a plane's zero), its slope over
/// about 2 metres, its material, and the way up. Trees and rocks that stand on
/// it are not ground, and it finds the top ground, not a cave's floor. Changes
/// nothing. Where the world has edits it does not show yet, it waits for them.
///
/// # Arguments
/// * `points` - World positions `[x, y, z]` in metres, 1 to 256.
/// * `world_id` - The world's id, from voxel_list_worlds. Omit it when the
///   level has one.
/// * `timeout_seconds` - How long to wait for a world that is being built.
///   Default 20, at most 120.
#[tool(category = "level_editor", effect = "read_only")]
pub fn voxel_read_ground(
    ctx: &ToolContext,
    points: Vec<[f64; 3]>,
    world_id: Option<String>,
    timeout_seconds: Option<f64>,
) -> Result<Value> {
    let points = points_of(points)?;
    let deadline = deadline(timeout_seconds)?;
    let state = open_scene(ctx)?;
    let level = Level::of(&state)?;
    read_ground(&level, world_id.as_deref(), &points, deadline)
}

/// Sculpt a voxel world with the Voxel Sculpt brush, one stamp at each point.
/// The whole call is one undo step. Find points on the ground with
/// voxel_read_ground. Stamps are not joined up: for a trench or a ridge, put
/// the points about half a radius apart. All stamps start from the ground as it
/// was before the call, so to smooth further, call again. When it answers with
/// `ground_is_updated` false the change is made all the same: do not repeat it.
/// `off_ground` lists the points, counted from 0, whose stamps are too far from
/// the ground to touch it. A point past the edge of a flat world is refused.
///
/// # Arguments
/// * `tool` - `dig` removes, `build` adds, `paint` changes the material of
///   what is there, `flatten` levels the ground to the height of the first
///   point (it digs above it and fills below it), `smooth` eases the ground to
///   the average height around each point.
/// * `points` - The middle of each stamp, as world positions `[x, y, z]` in
///   metres, 1 to 256.
/// * `world_id` - The world's id, from voxel_list_worlds. Omit it when the
///   level has one.
/// * `radius` - The brush's radius in metres (half the side of a cube), 0.1 to
///   500. Default 1.5.
/// * `shape` - For dig, build and paint: `sphere` (default), `cube` (level),
///   `ground cube` (lying on the slope) or `axes cube` (along the terrain's own
///   axes).
/// * `strength` - For flatten and smooth: how far the ground goes towards its
///   new height, 0.05 to 1. Default 1.
/// * `falloff` - For flatten and smooth: the share of the brush over which the
///   effect fades to its edge, 0 to 1. Default 0.
/// * `material` - What build, paint and flatten put down: a name or number (as
///   text) from voxel_list_worlds. paint needs one; else the default is the ground's own
///   at the first point.
/// * `timeout_seconds` - How long to wait for a world that is being built or
///   for somebody's stroke to end, and then for the ground to show the change.
///   Default 20, at most 120.
#[tool(category = "level_editor", effect = "writes")]
pub fn voxel_sculpt(
    ctx: &ToolContext,
    tool: String,
    points: Vec<[f64; 3]>,
    world_id: Option<String>,
    radius: Option<f64>,
    shape: Option<String>,
    strength: Option<f64>,
    falloff: Option<f64>,
    material: Option<String>,
    timeout_seconds: Option<f64>,
) -> Result<Value> {
    let asked = Sculpt::new(
        &tool,
        points,
        world_id,
        radius,
        shape.as_deref(),
        strength,
        falloff,
        material,
    )?;
    let deadline = deadline(timeout_seconds)?;
    let state = edit_scene(ctx)?;
    sculpt(&Level::of(&state)?, &asked, deadline)
}

#[cfg(test)]
mod tests;
