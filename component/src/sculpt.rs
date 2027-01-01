//! Sculpt strokes: brush samples along rays from a camera's eye, stamped
//! where the ray hits the terrain as drawn.
//!
//! [`sculpt`] (the editor's sculpt tool, a script's `sculpt_stroke`) takes
//! one sample of a stroke. Near the stroke's last stamp it stamps at once,
//! walking the exact terrain's bricks around the eye; elsewhere it asks the
//! renderer for the surface drawn under the ray (a pick the terrain's
//! runtime publishes to the voxel pass) and stamps when the answer comes,
//! in order, on a later scene step ([`resolve_strokes`]); a sample with no
//! answer in time walks the exact terrain within a bounded reach. Stamps of
//! one stroke fill the gaps between samples, so a fast drag carves a
//! continuous trench. Every stamp is an edit through
//! [`append_edits`](crate::world::append_edits).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use glam::DVec3;
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};
use helio_voxel_world::edits::encode_up;
use helio_voxel_world::frame::PickHit;
use helio_voxel_world::queries::Resident;
use helio_voxel_world::terrain::material;
use helio_voxel_world::{Grid, Matter, Planet};
use pulsar_scenedb::{Entity, World};

use crate::VoxelTerrainComponent;
use crate::runtime::{TerrainWorld, VoxelTerrainRuntime};
use crate::shapes::VoxelBlockForm;
use crate::world::{append_edits, facing, form_material, planet_brush};

/// One sculpt stroke sample's brush.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelBrushRequest {
    /// Remove digs into the hit block; Add builds on the face in front of
    /// it; Paint recolours solid blocks.
    pub op: VoxelBrushOp,
    pub shape: VoxelBrushShape,
    /// Brush radius (half size for a cube) in metres.
    pub radius: f32,
    /// Terrain material for Add and Paint.
    pub material: u32,
    /// The form of the blocks Add and Paint make (none: whole ones), facing
    /// away from the eye, and upside down against a ceiling or the upper half
    /// of a wall.
    pub form: Option<VoxelBlockForm>,
    /// Edit exactly one block, whatever the radius.
    pub single_block: bool,
    /// What a stamp does with the brush (see [`VoxelBrushTool`]).
    pub tool: VoxelBrushTool,
    /// How a cube is turned. Spheres, single blocks, flatten and smooth
    /// take no notice.
    pub align: VoxelBrushAlign,
    /// How far one flatten or smooth stamp moves the ground towards its
    /// level, from [`MIN_STRENGTH`] to 1 (all the way). Digging, building and
    /// painting set whole blocks, so they ignore it.
    pub strength: f32,
    /// The share of a flatten or smooth footprint, from its edge inwards,
    /// over which the effect fades in steps: 0 for none, up to 1. Ignored
    /// like [`Self::strength`].
    pub falloff: f32,
}

/// The least [`VoxelBrushRequest::strength`].
pub const MIN_STRENGTH: f32 = 0.05;
/// The steps a falloff fades through, the middle one included.
const FALLOFF_STEPS: u32 = 3;

/// How a cube brush is turned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelBrushAlign {
    /// Level with the world's cells: flat on the ground of a flat world or a
    /// planet's sphere.
    #[default]
    Level,
    /// Lying on the slope of the ground where it lands.
    Ground,
    /// Along the terrain's own X, Y and Z, wherever on it.
    Axes,
}

/// What a sculpt stamp does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxelBrushTool {
    /// The brush itself, with its op (dig, build, paint).
    #[default]
    Stamp,
    /// Level the ground under the brush to the height where the stroke
    /// started: carve above it, fill below it.
    Flatten,
    /// Ease the ground under the brush to its local average height.
    Smooth,
}

/// Where a brush ray hits the terrain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoxelRayHint {
    /// The renderer's hit for this ray: what the user aimed at.
    Drawn(PickHit),
    /// The exact terrain's loaded bricks, walked this far: nothing where
    /// the ray crosses ground still loading, so the renderer can be asked.
    Reach(f64),
    /// The exact terrain itself, walked this far whether or not it is loaded:
    /// for a sample with no later chance (no answer in time, the stroke
    /// closing).
    Exact(f64),
}

/// A stamp a brush ray makes: its edits and where.
#[derive(Clone, Debug)]
pub struct VoxelBrushCommit {
    pub distance: f64,
    pub edit: VoxelBrushEdit,
    /// Edits of the same stamp after `edit` (flatten and smooth: the fill
    /// below the level after the carve above it).
    pub then: Vec<VoxelBrushEdit>,
    /// The ground height (radial, m) the stamp leveled to or hit: a
    /// flatten stroke keeps its first.
    pub level: f64,
}

/// Without a renderer hit, an exact brush ray walks at most this far.
pub const UNPICKED_REACH_M: f64 = 500.0;
/// How long a brush sample waits for the renderer's hit before it walks the
/// exact terrain without one.
const PICK_TIMEOUT: Duration = Duration::from_millis(150);
/// After a stamp within this distance, samples stamp at once: the exact walk
/// from the eye to twice that distance costs under a millisecond, where a
/// renderer pick takes frames.
const INSTANT_STAMP_M: f64 = 40.0;
/// The query focus that follows a sculpting camera, and its radius: stamps
/// within it walk the world's bricks at once, farther ones take the pick.
const SCULPT_FOCUS: u64 = 1;
const SCULPT_FOCUS_M: f64 = 16.0;

/// A sample waiting for the renderer's hit under it.
struct Sample {
    pick: u64,
    requested: Instant,
    stroke: u64,
    origin: DVec3,
    direction: DVec3,
    brush: VoxelBrushRequest,
}

/// A terrain's strokes: the stroke in progress, its last stamp and level,
/// and samples waiting for picks. Kept by the terrain's runtime.
#[derive(Default)]
pub struct Strokes {
    stroke: u64,
    last: Option<(u64, VoxelBrushCommit)>,
    level: Option<(u64, f64)>,
    pending: VecDeque<Sample>,
    /// Why the latest sample stamped nothing, for the editor's status.
    error: Option<String>,
    hover: Hover,
    /// The newest stroke that was cancelled or recorded: samples of it that
    /// still arrive do nothing.
    closed: Option<u64>,
}

/// The ray under the pointer, for the brush's outline ([`hover`],
/// [`preview`]).
#[derive(Default)]
struct Hover {
    /// The pick asked for and not yet answered, when, and its ray.
    asked: Option<(u64, Instant, DVec3, DVec3)>,
    /// The latest ray, asked once `asked` is answered.
    next: Option<(DVec3, DVec3)>,
    /// The last answered ray and the renderer's hit under it.
    hit: Option<(DVec3, DVec3, PickHit)>,
}

impl Strokes {
    /// Whether samples wait for picks.
    pub fn waiting(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Whether the scene step has picks to look for.
    pub(crate) fn due(&self) -> bool {
        self.waiting() || self.hover.asked.is_some()
    }
}

/// One sample of a sculpt stroke on terrain `entity`: the brush stamps where
/// the ray from `origin` (a camera's eye) along `direction` hits the
/// terrain. `start` begins a stroke (pointer down).
pub fn sculpt(
    world: &mut World,
    entity: Entity,
    origin: DVec3,
    direction: DVec3,
    brush: VoxelBrushRequest,
    start: bool,
) -> Result<(), String> {
    let terrain = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    if !terrain.editable {
        return Err("the voxel terrain is not editable".into());
    }
    let direction = direction
        .try_normalize()
        .filter(|_| origin.is_finite())
        .ok_or("a sculpt ray needs a finite origin and a direction")?;
    let runtime = built_runtime(world, entity)?;
    let (stroke, near) = {
        let mut strokes = runtime.strokes();
        if start {
            strokes.stroke += 1;
        } else if strokes.closed == Some(strokes.stroke) {
            return Ok(());
        }
        let near = strokes
            .last
            .as_ref()
            .map(|(_, last)| last.distance)
            .filter(|&d| d <= INSTANT_STAMP_M && strokes.pending.is_empty());
        (strokes.stroke, near)
    };
    // Near the last stamp (any stroke's), with no older sample waiting (it
    // must land first): stamp now, walking the exact terrain from the eye
    // to twice that distance. A surface beyond it takes the renderer's pick.
    if let Some(distance) = near {
        let hint = VoxelRayHint::Reach(distance * 2.0);
        if stamp(
            world, entity, &runtime, stroke, origin, direction, brush, hint,
        )? {
            return Ok(());
        }
    }
    let pick = runtime.request_pick(origin, direction);
    runtime.strokes().pending.push_back(Sample {
        pick,
        requested: Instant::now(),
        stroke,
        origin,
        direction,
        brush,
    });
    Ok(())
}

/// Follow the pointer over terrain `entity`, along the ray from `origin` (a
/// camera's eye) along `direction`: asks the renderer for the surface drawn
/// under it, which [`preview`] outlines the brush at once answered. One pick
/// is out at a time; the latest ray waits for it.
pub fn hover(world: &World, entity: Entity, origin: DVec3, direction: DVec3) -> Result<(), String> {
    let direction = direction
        .try_normalize()
        .filter(|_| origin.is_finite())
        .ok_or("a sculpt ray needs a finite origin and a direction")?;
    let runtime =
        VoxelTerrainRuntime::of(world, entity).ok_or("the voxel world is not built yet")?;
    let mut strokes = runtime.strokes();
    if strokes.hover.asked.is_some() {
        strokes.hover.next = Some((origin, direction));
    } else {
        let pick = runtime.request_pick(origin, direction);
        strokes.hover.asked = Some((pick, Instant::now(), origin, direction));
    }
    Ok(())
}

/// The hover pick's answer, if it came, and the next pick.
fn resolve_hover(runtime: &TerrainWorld) {
    let mut strokes = runtime.strokes();
    let Some((pick, requested, origin, direction)) = strokes.hover.asked else {
        return;
    };
    match runtime.pick_answer(pick) {
        Some(answer) => strokes.hover.hit = answer.map(|hit| (origin, direction, hit)),
        None if requested.elapsed() >= PICK_TIMEOUT => {
            runtime.forget_pick(pick);
            strokes.hover.hit = None;
        }
        None => return,
    }
    strokes.hover.asked = strokes.hover.next.take().map(|(origin, direction)| {
        let pick = runtime.request_pick(origin, direction);
        (pick, Instant::now(), origin, direction)
    });
}

/// The outline of what `brush` would stamp on terrain `entity` under the
/// pointer ([`hover`]), as world space line segments; none while the pointer
/// is over the sky or another terrain. `stroking` keeps a flatten stroke's
/// level.
pub fn preview(
    world: &World,
    entity: Entity,
    brush: VoxelBrushRequest,
    stroking: bool,
) -> Option<Vec<[DVec3; 2]>> {
    let runtime = VoxelTerrainRuntime::of(world, entity)?;
    let (origin, direction, pick, level) = {
        let strokes = runtime.strokes();
        let (origin, direction, pick) = strokes.hover.hit?;
        let level = strokes
            .level
            .filter(|(s, _)| stroking && *s == strokes.stroke)
            .map(|(_, level)| level);
        (origin, direction, pick, level)
    };
    if pick.volume != 0 && pick.volume != entity.bits() {
        return None;
    }
    let planet = runtime.world()?;
    let transform = crate::world::terrain_transform(world, entity).ok()?;
    let commit = brush_commit(
        &planet,
        &runtime,
        transform.to_local(origin),
        transform.dir_to_local(direction),
        VoxelRayHint::Drawn(pick),
        brush,
        level.filter(|_| brush.tool == VoxelBrushTool::Flatten),
    )
    .ok()??;
    Some(
        std::iter::once(&commit.edit)
            .chain(&commit.then)
            .flat_map(|edit| outline(planet.grid(), edit))
            .map(|line| line.map(|p| transform.to_world(p)))
            .collect(),
    )
}

/// The edges of what `edit` covers, in the terrain's frame: three circles of
/// a ball, or the twelve edges of a box, which follow the voxel grid as the
/// stamp does. A box reaching past a quarter turn or the planet's centre is
/// cut there.
pub fn outline(grid: &Grid, edit: &VoxelBrushEdit) -> Vec<[DVec3; 2]> {
    /// Segments per box edge and per circle.
    const EDGE: u32 = 16;
    const CIRCLE: u32 = 64;
    let center = DVec3::from_array(edit.center);
    if edit.shape == VoxelBrushShape::Sphere {
        let up = grid.up(center);
        let side = up.any_orthonormal_vector();
        let ahead = up.cross(side);
        return [(side, ahead), (side, up), (ahead, up)]
            .into_iter()
            .flat_map(|(a, b)| {
                let at = move |n: u32| {
                    let turn = f64::from(n) / f64::from(CIRCLE) * std::f64::consts::TAU;
                    center + (a * turn.cos() + b * turn.sin()) * edit.radius
                };
                (0..CIRCLE).map(move |n| [at(n), at(n + 1)])
            })
            .collect();
    }
    let voxel = grid.voxel_size();
    let cell = grid.locate(center).0;
    let Some(middle) = grid.face_coords(cell.face, center) else {
        return Vec::new();
    };
    // Whole half cells, as the stamp resolves them.
    let half_cells = |metres: f64| (2.0 * metres / voxel).round().max(1.0) / 2.0;
    let across = half_cells(edit.radius);
    let tall = if edit.height > 0.0 {
        half_cells(edit.height)
    } else {
        across
    };
    let n = f64::from(grid.cells());
    let corner = |signs: [f64; 3]| {
        let mut at = [
            middle[0] + signs[0] * across,
            middle[1] + signs[1] * across,
            middle[2] + signs[2] * tall,
        ];
        if !grid.is_plane() {
            at[0] = at[0].clamp(1.0 - n / 2.0, 1.5 * n - 1.0);
            at[1] = at[1].clamp(1.0 - n / 2.0, 1.5 * n - 1.0);
            at[2] = at[2].max(-grid.radius() / voxel);
        }
        at
    };
    let mut lines = Vec::new();
    for axis in 0..3 {
        for (u, v) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let mut signs = [0.0; 3];
            signs[(axis + 1) % 3] = u;
            signs[(axis + 2) % 3] = v;
            signs[axis] = -1.0;
            let from = corner(signs);
            signs[axis] = 1.0;
            let to = corner(signs);
            let at = |k: u32| {
                let t = f64::from(k) / f64::from(EDGE);
                grid.position(
                    cell.face,
                    std::array::from_fn(|i| from[i] + (to[i] - from[i]) * t),
                )
            };
            lines.extend((0..EDGE).map(|k| [at(k), at(k + 1)]));
        }
    }
    lines
}

/// The terrain's runtime, once it has a world to edit.
fn built_runtime(world: &World, entity: Entity) -> Result<std::sync::Arc<TerrainWorld>, String> {
    let runtime =
        VoxelTerrainRuntime::of(world, entity).ok_or("the voxel world is not built yet")?;
    if runtime.world().is_none() {
        return Err(match runtime.error() {
            Some(error) => format!("the voxel world could not be built: {error}"),
            None => "the voxel world is still building".into(),
        });
    }
    Ok(runtime)
}

/// Whether samples of a stroke on `entity` still wait for the renderer.
pub fn samples_waiting(world: &World, entity: Entity) -> bool {
    VoxelTerrainRuntime::of(world, entity).is_some_and(|runtime| runtime.strokes().waiting())
}

/// Stamp the samples that still wait, now, on the exact terrain, and close
/// the stroke: nothing of it lands later. Call it before recording a stroke
/// as an undo step.
pub fn flush_stroke(world: &mut World, entity: Entity) {
    let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
        return;
    };
    let waiting: Vec<Sample> = runtime.strokes().pending.drain(..).collect();
    for sample in waiting {
        runtime.forget_pick(sample.pick);
        let hint = VoxelRayHint::Exact(UNPICKED_REACH_M);
        let applied = stamp(
            world,
            entity,
            &runtime,
            sample.stroke,
            sample.origin,
            sample.direction,
            sample.brush,
            hint,
        );
        if let Err(error) = applied {
            tracing::warn!("Voxel sculpt: {error}");
            runtime.strokes().error = Some(error);
        }
    }
    close_stroke(&runtime);
}

/// Keep what [`sculpt`] answered for `entity`, for [`last_error`].
pub fn note_result(world: &World, entity: Entity, result: Result<(), String>) {
    if let Some(runtime) = VoxelTerrainRuntime::of(world, entity) {
        runtime.strokes().error = result.err();
    }
}

/// Why the latest sculpt on `entity` changed nothing, if it failed.
pub fn last_error(world: &World, entity: Entity) -> Option<String> {
    VoxelTerrainRuntime::of(world, entity)?
        .strokes()
        .error
        .clone()
}

/// Drop the stroke in progress on `entity`: its waiting samples, and any
/// sample of it that arrives later. What it already stamped stays in the
/// journal, for the caller to take out.
pub fn cancel_stroke(world: &mut World, entity: Entity) {
    let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
        return;
    };
    let waiting: Vec<Sample> = runtime.strokes().pending.drain(..).collect();
    for sample in waiting {
        runtime.forget_pick(sample.pick);
    }
    close_stroke(&runtime);
}

fn close_stroke(runtime: &TerrainWorld) {
    let mut strokes = runtime.strokes();
    strokes.closed = Some(strokes.stroke);
    strokes.last = None;
}

/// One stamp of `brush` at the world point `point`, with no ray and no camera,
/// so the same request always makes the same edit. Dig, build and paint
/// centre on the block holding the point, in the request's form. Flatten
/// levels to the point's height, smooth to the average ground around it.
pub fn sculpt_at(
    world: &mut World,
    entity: Entity,
    point: DVec3,
    brush: VoxelBrushRequest,
) -> Result<(), String> {
    let terrain = world
        .get::<VoxelTerrainComponent>(entity)
        .ok_or("the entity has no voxel terrain")?;
    if !terrain.editable {
        return Err("the voxel terrain is not editable".into());
    }
    if !point.is_finite() {
        return Err("a sculpt point needs finite coordinates".into());
    }
    let runtime = built_runtime(world, entity)?;
    let planet = runtime.world().ok_or("the voxel world is still building")?;
    let transform = crate::world::terrain_transform(world, entity)?;
    let local = transform.to_local(point);
    let (cell, _) = planet.grid().locate(local);
    let material = stamp_material(brush)?;
    let commit = if brush.tool == VoxelBrushTool::Stamp {
        cell_stamp(&planet, cell, 0.0, brush, material)?
    } else {
        // They start from the ground below or above the point, not from the
        // point's own block, which may be air.
        let grid = planet.grid();
        let surface = planet.surface_point(local, 0.0);
        let inside = surface - grid.up(surface) * (grid.voxel_size() * 0.5);
        let level = (brush.tool == VoxelBrushTool::Flatten).then(|| grid.radial(local));
        level_stamp(&planet, grid.locate(inside).0, 0.0, brush, level, material)?
    };
    let commit = match brush.form {
        // With no eye to face away from, the high side faces the terrain's +Z.
        Some(form) if brush.tool == VoxelBrushTool::Stamp && brush.op != VoxelBrushOp::Remove => {
            shaped(
                (world, entity, planet.grid()),
                commit,
                form,
                DVec3::Z,
                false,
            )?
        }
        _ => commit,
    };
    let mut edits = vec![commit.edit];
    edits.extend(commit.then);
    append_edits(world, entity, edits)
}

/// Stamp the samples whose picks were answered (or timed out), in order:
/// where the renderer drew the surface under them. A sample over the sky
/// stamps nothing. The terrains' scene step runs it.
pub(crate) fn resolve_strokes(world: &mut World, entity: Entity, runtime: &TerrainWorld) {
    resolve_hover(runtime);
    loop {
        let (hint, sample) = {
            let mut strokes = runtime.strokes();
            let Some(front) = strokes.pending.front() else {
                return;
            };
            let hint = match runtime.pick_answer(front.pick) {
                Some(Some(hit)) => Some(VoxelRayHint::Drawn(hit)),
                Some(None) => None,
                None if front.requested.elapsed() >= PICK_TIMEOUT => {
                    runtime.forget_pick(front.pick);
                    Some(VoxelRayHint::Exact(UNPICKED_REACH_M))
                }
                None => return,
            };
            (hint, strokes.pending.pop_front().expect("front checked"))
        };
        if let Some(hint) = hint {
            let applied = stamp(
                world,
                entity,
                runtime,
                sample.stroke,
                sample.origin,
                sample.direction,
                sample.brush,
                hint,
            );
            if let Err(error) = applied {
                tracing::warn!("Voxel sculpt: {error}");
                runtime.strokes().error = Some(error);
            }
        }
    }
}

/// Stamp `brush` where the ray hits; returns whether it did.
#[expect(clippy::too_many_arguments)]
fn stamp(
    world: &mut World,
    entity: Entity,
    runtime: &TerrainWorld,
    stroke: u64,
    origin: DVec3,
    direction: DVec3,
    brush: VoxelBrushRequest,
    hint: VoxelRayHint,
) -> Result<bool, String> {
    let Some(planet) = runtime.world() else {
        return Ok(false);
    };
    let transform = crate::world::terrain_transform(world, entity)?;
    if let VoxelRayHint::Drawn(pick) = hint
        && pick.volume != 0
        && pick.volume != entity.bits()
    {
        return Ok(false);
    }
    let local_origin = transform.to_local(origin);
    let local_direction = transform.dir_to_local(direction);
    // Flatten levels every stamp of a stroke to its first stamp's ground.
    let level = match brush.tool {
        VoxelBrushTool::Flatten => runtime
            .strokes()
            .level
            .filter(|(s, _)| *s == stroke)
            .map(|(_, level)| level),
        _ => None,
    };
    let Some(commit) = brush_commit(
        &planet,
        runtime,
        local_origin,
        local_direction,
        hint,
        brush,
        level,
    )?
    else {
        return Ok(false);
    };
    let commit = match brush.form {
        Some(form) if brush.op != VoxelBrushOp::Remove => {
            let at = local_origin + local_direction * commit.distance;
            let grid = planet.grid();
            let hanging = hangs(grid, &commit.edit, at);
            shaped(
                (world, entity, grid),
                commit,
                form,
                local_direction,
                hanging,
            )?
        }
        _ => commit,
    };
    let voxel = planet.grid().voxel_size();
    let fill = {
        let mut strokes = runtime.strokes();
        if brush.tool == VoxelBrushTool::Flatten && level.is_none() {
            strokes.level = Some((stroke, commit.level));
        }
        // Stamps fill the gap from the stroke's previous one; flatten and
        // smooth stamps overlap by their footprint.
        let fill = strokes
            .last
            .as_ref()
            .filter(|(s, _)| *s == stroke && brush.tool == VoxelBrushTool::Stamp)
            .map(|(_, last)| stroke_fill(&last.edit, &commit.edit, voxel))
            .unwrap_or_default();
        strokes.last = Some((stroke, commit.clone()));
        fill
    };
    let edits = fill
        .into_iter()
        .chain(std::iter::once(commit.edit))
        .chain(commit.then)
        .collect();
    append_edits(world, entity, edits)?;
    Ok(true)
}

/// Whether a block built by `edit` where the ray met the ground, `at`, hangs:
/// it was put against what is over it, or the upper half of what is beside it.
fn hangs(grid: &Grid, edit: &VoxelBrushEdit, at: DVec3) -> bool {
    let cell = grid.locate(DVec3::from(edit.center)).0;
    let within = grid.face_coords(cell.face, at);
    within.is_some_and(|within| within[2] - f64::from(cell.k) > 0.5)
}

/// `commit` with the blocks it makes in the form `form`, their high side
/// `toward`.
fn shaped(
    (world, entity, grid): (&mut World, Entity, &Grid),
    mut commit: VoxelBrushCommit,
    form: VoxelBlockForm,
    toward: DVec3,
    hanging: bool,
) -> Result<VoxelBrushCommit, String> {
    let edits = std::iter::once(&mut commit.edit).chain(&mut commit.then);
    for edit in edits.filter(|edit| edit.op != VoxelBrushOp::Remove) {
        let cell = grid.locate(DVec3::from(edit.center)).0;
        let quarters = facing(grid, cell, toward);
        edit.material = form_material(world, entity, edit.material, form, quarters, hanging)?;
    }
    Ok(commit)
}

/// The stamp a brush ray makes on `planet` (the world shown), if its ray
/// hits ([`VoxelRayHint`]). `level` is a flatten stroke's ground height.
fn brush_commit(
    planet: &Planet,
    runtime: &TerrainWorld,
    origin: DVec3,
    direction: DVec3,
    hint: VoxelRayHint,
    request: VoxelBrushRequest,
    level: Option<f64>,
) -> Result<Option<VoxelBrushCommit>, String> {
    let d = direction.normalize();
    let hit = match hint {
        VoxelRayHint::Drawn(pick) => Some(planet.drawn_hit(
            origin,
            d,
            pick.distance,
            pick.cell,
            pick.level,
            pick.entered,
        )),
        VoxelRayHint::Exact(reach) => planet.raycast(origin, d, reach),
        // The world's bricks around the sculpting camera: a ray past them
        // stamps nothing now (the renderer's pick takes it).
        VoxelRayHint::Reach(reach) => {
            let Some(queries) = runtime.queries() else {
                return Ok(None);
            };
            queries.focus(SCULPT_FOCUS, origin, SCULPT_FOCUS_M);
            let wait = runtime.waits_for_bricks();
            // Stamps show to reads a few milliseconds after they were
            // appended; a waiting runtime (tests) waits for them, as for
            // the bricks.
            while wait && queries.editing() > 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            loop {
                match queries.raycast(origin, d, reach, Matter::All) {
                    Resident::Ready(hit) => break hit,
                    Resident::Pending if wait => std::thread::sleep(Duration::from_millis(1)),
                    Resident::Pending => return Ok(None),
                }
            }
        }
    };
    let Some(hit) = hit else {
        return Ok(None);
    };
    let material = stamp_material(request)?;
    // Building fills the empty block in front of the hit face.
    let cell = if request.op == VoxelBrushOp::Add {
        hit.previous
    } else {
        hit.cell
    };
    let commit = if request.tool == VoxelBrushTool::Stamp {
        cell_stamp(planet, cell, hit.distance, request, material)?
    } else {
        level_stamp(planet, hit.cell, hit.distance, request, level, material)?
    };
    Ok(Some(commit))
}

/// The material a request puts down, if it can put it down.
fn stamp_material(request: VoxelBrushRequest) -> Result<u32, String> {
    let material = material::ID & request.material;
    if request.op != VoxelBrushOp::Remove && !material::is_solid(material) {
        return Err(format!(
            "material {} is not a solid terrain material",
            request.material
        ));
    }
    Ok(material)
}

/// Which way the ground faces under a brush of `radius` at `cell`, in the
/// terrain's axes: the slope between its heights across the footprint.
fn ground_normal(planet: &Planet, cell: helio_voxel_world::grid::Cell, radius: f64) -> DVec3 {
    let grid = planet.grid();
    let centre = grid.cell_center(cell);
    let up = grid.up(centre);
    let side = up.any_orthonormal_vector();
    let ahead = up.cross(side);
    let reach = radius.max(grid.voxel_size() * 2.0);
    let at = |offset: DVec3| planet.surface_point(centre + offset * reach, 0.0);
    let normal = (at(side) - at(-side)).cross(at(ahead) - at(-ahead));
    let normal = normal.normalize_or(up);
    if normal.dot(up) < 0.0 {
        -normal
    } else {
        normal
    }
}

/// The shape a request's stamp at `cell` takes: its own, a cube turned as
/// the request asks.
fn aligned_shape(
    planet: &Planet,
    cell: helio_voxel_world::grid::Cell,
    request: VoxelBrushRequest,
) -> VoxelBrushShape {
    let up = match (request.shape, request.align) {
        (VoxelBrushShape::Cube, VoxelBrushAlign::Ground) => {
            ground_normal(planet, cell, f64::from(request.radius))
        }
        (VoxelBrushShape::Cube, VoxelBrushAlign::Axes) => DVec3::Y,
        (shape, _) => return shape,
    };
    encode_up(up).map_or(request.shape, |up| VoxelBrushShape::Tilted { up })
}

/// The brush itself, centred on `cell`.
fn cell_stamp(
    planet: &Planet,
    cell: helio_voxel_world::grid::Cell,
    distance: f64,
    request: VoxelBrushRequest,
    material: u32,
) -> Result<VoxelBrushCommit, String> {
    let grid = planet.grid();
    let (radius, shape) = if request.single_block {
        (grid.voxel_size() * 0.5, VoxelBrushShape::Cube)
    } else {
        (
            f64::from(request.radius).max(grid.voxel_size() * 0.5),
            aligned_shape(planet, cell, request),
        )
    };
    let edit = VoxelBrushEdit {
        center: grid.cell_center(cell).to_array(),
        radius,
        shape,
        op: request.op,
        material: if request.op == VoxelBrushOp::Remove {
            0
        } else {
            material
        },
        height: Default::default(),
    };
    planet_brush(&edit).resolve(grid)?;
    Ok(VoxelBrushCommit {
        distance,
        edit,
        then: Vec::new(),
        level: grid.layer_radius(f64::from(cell.k + 1)),
    })
}

/// A flatten or smooth stamp on the block `cell`: the ground under the brush's
/// square footprint moves to a layer boundary, carved above it and filled
/// below, a box each as tall as the brush. Flatten levels to `level` (the
/// stroke's first ground, this block's for the first stamp); smooth to the
/// average ground height around the block, filling with the ground's own
/// material. A strength under 1 goes part of the way (a flatten's first stamp
/// leaves a band of unevenness instead), and a falloff adds smaller, stronger
/// boxes inside a weaker rim.
fn level_stamp(
    planet: &Planet,
    cell: helio_voxel_world::grid::Cell,
    distance: f64,
    request: VoxelBrushRequest,
    level: Option<f64>,
    material: u32,
) -> Result<VoxelBrushCommit, String> {
    let grid = planet.grid();
    let voxel = grid.voxel_size();
    let centre = grid.cell_center(cell);
    // The ground's height as a layer boundary (k: layers above the datum).
    let layer_of = |radial: f64| ((radial - grid.layer_radius(0.0)) / voxel).round();
    let top = f64::from(cell.k + 1);
    let target = match request.tool {
        VoxelBrushTool::Smooth => {
            let up = grid.up(centre);
            let side = up.any_orthonormal_vector();
            let ahead = up.cross(side);
            let r = f64::from(request.radius) * 0.7;
            let mut sum = 0.0;
            let mut n = 0.0;
            for (a, b) in [
                (0.0, 0.0),
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, 1.0),
                (0.0, -1.0),
                (0.7, 0.7),
                (-0.7, 0.7),
                (0.7, -0.7),
                (-0.7, -0.7),
            ] {
                let ground = planet.surface_point(centre + (side * a + ahead * b) * r, 0.0);
                sum += layer_of(grid.radial(ground));
                n += 1.0;
            }
            (sum / n).round()
        }
        _ => level.map_or(top, layer_of),
    };
    // Whole cells tall, so the boxes meet exactly on the level.
    let cells = (f64::from(request.radius) / voxel).round().max(1.0);
    let half = cells * voxel / 2.0;
    let fill_material = match request.tool {
        VoxelBrushTool::Smooth => match planet.material(cell) {
            0 => material,
            m => m,
        },
        _ => material,
    };
    let radius = f64::from(request.radius).max(voxel * 0.5);
    let strength = f64::from(request.strength.clamp(MIN_STRENGTH, 1.0));
    let falloff = f64::from(request.falloff.clamp(0.0, 1.0));
    let steps = if falloff > 0.0 { FALLOFF_STEPS } else { 1 };
    let mut edits = Vec::with_capacity(2 * steps as usize);
    let mut reached = 0.0;
    // Outside in: each smaller box overwrites the middle of the one before.
    for step in 0..steps {
        let inner = f64::from(step) / f64::from((steps - 1).max(1));
        let width = (radius * (1.0 - falloff * inner)).max(voxel * 0.5);
        let weight = f64::from(step + 1) / f64::from(steps);
        let k = top + ((target - top) * strength * weight).round();
        reached = grid.layer_radius(k);
        // A flatten with no ground of its stroke to move towards levels to the
        // block it hit, so strength sets how much unevenness is left.
        let slack = if request.tool == VoxelBrushTool::Flatten && level.is_none() {
            ((1.0 - strength * weight) * cells).round() * voxel
        } else {
            0.0
        };
        let at = |radial: f64| grid.at_radial(centre, radial).to_array();
        let carve = VoxelBrushEdit {
            center: at(reached + slack + half),
            radius: width,
            shape: VoxelBrushShape::Cube,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: half,
        };
        let fill = VoxelBrushEdit {
            center: at(reached - slack - half),
            op: VoxelBrushOp::Add,
            material: fill_material,
            ..carve
        };
        planet_brush(&carve).resolve(grid)?;
        planet_brush(&fill).resolve(grid)?;
        edits.extend([carve, fill]);
    }
    let edit = edits.remove(0);
    Ok(VoxelBrushCommit {
        distance,
        edit,
        then: edits,
        // A flatten stroke keeps its target, not how far one stamp got.
        level: if request.tool == VoxelBrushTool::Flatten {
            grid.layer_radius(target)
        } else {
            reached
        },
    })
}

/// Stamps filling the gap between two consecutive samples of one stroke,
/// so a fast drag carves a continuous trench (or, with one-block cubes, a
/// continuous line of blocks) however few samples the frame rate allows.
/// Stamps are `spacing` apart (a fraction of the brush, never below a
/// voxel); the endpoints are not repeated. Samples of different brushes, or
/// farther apart than a plausible drag step (the pointer jumped to other
/// ground), start a new stroke segment instead.
pub fn stroke_fill(
    previous: &VoxelBrushEdit,
    next: &VoxelBrushEdit,
    voxel_size: f64,
) -> Vec<VoxelBrushEdit> {
    let same_brush = previous.op == next.op
        // A turned cube follows the ground along a stroke.
        && std::mem::discriminant(&previous.shape) == std::mem::discriminant(&next.shape)
        && previous.material == next.material
        && (previous.radius - next.radius).abs() < 1e-9;
    let (a, b) = (
        DVec3::from_array(previous.center),
        DVec3::from_array(next.center),
    );
    let distance = a.distance(b);
    let spacing = (next.radius * 0.6).max(voxel_size);
    if !same_brush || distance <= spacing || distance > (next.radius * 16.0).max(voxel_size * 32.0)
    {
        return Vec::new();
    }
    let steps = (distance / spacing).ceil() as usize;
    (1..steps)
        .map(|k| VoxelBrushEdit {
            center: a.lerp(b, k as f64 / steps as f64).to_array(),
            ..*next
        })
        .collect()
}

/// The brush a script names: tool "dig", "build", "paint", "flatten" or
/// "smooth"; shape "sphere", "cube", "ground cube" or "axes cube".
fn script_brush(
    tool: &str,
    shape: &str,
    radius: f64,
    material: u32,
) -> Result<VoxelBrushRequest, String> {
    let (op, tool) = match tool.to_ascii_lowercase().as_str() {
        "dig" => (VoxelBrushOp::Remove, VoxelBrushTool::Stamp),
        "build" => (VoxelBrushOp::Add, VoxelBrushTool::Stamp),
        "paint" => (VoxelBrushOp::Paint, VoxelBrushTool::Stamp),
        "flatten" => (VoxelBrushOp::Add, VoxelBrushTool::Flatten),
        "smooth" => (VoxelBrushOp::Add, VoxelBrushTool::Smooth),
        other => {
            return Err(format!(
                "unknown sculpt tool {other:?} (dig, build, paint, flatten, smooth)"
            ));
        }
    };
    let (shape, align) = match shape.to_ascii_lowercase().as_str() {
        "sphere" => (VoxelBrushShape::Sphere, VoxelBrushAlign::Level),
        "cube" => (VoxelBrushShape::Cube, VoxelBrushAlign::Level),
        "ground cube" => (VoxelBrushShape::Cube, VoxelBrushAlign::Ground),
        "axes cube" => (VoxelBrushShape::Cube, VoxelBrushAlign::Axes),
        other => {
            return Err(format!(
                "unknown brush shape {other:?} (sphere, cube, ground cube, axes cube)"
            ));
        }
    };
    if !radius.is_finite() || radius <= 0.0 {
        return Err("a brush needs a positive radius".into());
    }
    Ok(VoxelBrushRequest {
        op,
        shape,
        radius: radius as f32,
        material,
        form: None,
        single_block: false,
        tool,
        align,
        strength: 1.0,
        falloff: 0.0,
    })
}

// Sculpting for scripts: the same strokes the editor's sculpt tool makes.
#[pulsar_scenedb::component_methods]
impl VoxelTerrainComponent {
    /// One sample of a sculpt stroke along the ray from (x, y, z) towards
    /// (dx, dy, dz) (a camera's eye and view ray): `tool` is "dig",
    /// "build", "paint", "flatten" or "smooth", `shape` "sphere", "cube",
    /// "ground cube" (lying on the slope) or "axes cube" (along the
    /// terrain's axes);
    /// `start` begins a new stroke. The stamp lands where the ray hits the
    /// terrain as drawn, a few frames later.
    #[world_method(category = "Voxel|Sculpt")]
    #[expect(clippy::too_many_arguments)]
    fn sculpt_stroke(
        world: &mut World,
        entity: Entity,
        x: f64,
        y: f64,
        z: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        tool: String,
        shape: String,
        radius: f64,
        material: u32,
        start: bool,
    ) -> Result<(), String> {
        let brush = script_brush(&tool, &shape, radius, material)?;
        sculpt(
            world,
            entity,
            DVec3::new(x, y, z),
            DVec3::new(dx, dy, dz),
            brush,
            start,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strokes_fill_gaps_between_samples_and_break_on_jumps() {
        let edit = |x: f64| VoxelBrushEdit {
            center: [x, 0.0, 0.0],
            radius: 1.0,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: Default::default(),
        };
        // 3 m apart with 0.6 m spacing: stamps at 0.6 m steps between them.
        let fill = stroke_fill(&edit(0.0), &edit(3.0), 0.1);
        assert_eq!(fill.len(), 4);
        assert!(
            fill.windows(2)
                .all(|w| (w[1].center[0] - w[0].center[0] - 0.6).abs() < 1e-9)
        );
        assert!(
            stroke_fill(&edit(0.0), &edit(0.5), 0.1).is_empty(),
            "close samples need no fill"
        );
        assert!(
            stroke_fill(&edit(0.0), &edit(40.0), 0.1).is_empty(),
            "a jump starts a new segment"
        );
        let paint = VoxelBrushEdit {
            op: VoxelBrushOp::Paint,
            material: 5,
            ..edit(3.0)
        };
        assert!(
            stroke_fill(&edit(0.0), &paint, 0.1).is_empty(),
            "another brush starts a new segment"
        );
        // One-block cubes: a stamp per voxel.
        let block = |x: f64| VoxelBrushEdit {
            shape: VoxelBrushShape::Cube,
            radius: 0.05,
            op: VoxelBrushOp::Add,
            material: 13,
            ..edit(x)
        };
        assert_eq!(stroke_fill(&block(0.0), &block(1.0), 0.1).len(), 9);
    }
}

#[cfg(test)]
mod align_tests {
    use super::*;

    #[test]
    fn scripts_name_how_a_cube_is_turned() {
        let align = |shape| script_brush("dig", shape, 1.0, 1).map(|b| (b.shape, b.align));
        assert_eq!(
            align("cube"),
            Ok((VoxelBrushShape::Cube, VoxelBrushAlign::Level))
        );
        assert_eq!(
            align("Ground Cube"),
            Ok((VoxelBrushShape::Cube, VoxelBrushAlign::Ground))
        );
        assert_eq!(
            align("axes cube"),
            Ok((VoxelBrushShape::Cube, VoxelBrushAlign::Axes))
        );
        assert!(align("sideways cube").is_err());
    }
}

#[cfg(test)]
mod ground_tests {
    use super::*;
    use helio_voxel_world::edits::decode_up;

    /// On level ground the slope is straight up, so the three alignments
    /// differ only where the ground or the world curves.
    #[test]
    fn a_cube_takes_the_turn_its_request_names() {
        let planet = Planet::new(Default::default()).expect("a planet");
        let surface = planet.surface_point(DVec3::new(0.3, 0.9, 0.25), 0.0);
        let cell = planet.grid().locate(surface).0;
        let request = |align| VoxelBrushRequest {
            align,
            ..script_brush("dig", "cube", 4.0, 1).expect("a brush")
        };
        assert_eq!(
            aligned_shape(&planet, cell, request(VoxelBrushAlign::Level)),
            VoxelBrushShape::Cube
        );
        let VoxelBrushShape::Tilted { up } =
            aligned_shape(&planet, cell, request(VoxelBrushAlign::Axes))
        else {
            panic!("an axes cube is turned");
        };
        assert!(decode_up(up).distance(DVec3::Y) < 1.0e-4);
        let VoxelBrushShape::Tilted { up } =
            aligned_shape(&planet, cell, request(VoxelBrushAlign::Ground))
        else {
            panic!("a ground cube is turned");
        };
        // Within a right angle of the world's up, and along the slope the
        // ground has under the brush.
        let radial = planet.grid().up(planet.grid().cell_center(cell));
        assert!(decode_up(up).dot(radial) > 0.0);
        assert!(decode_up(up).distance(ground_normal(&planet, cell, 4.0)) < 1.0e-4);
    }
}
