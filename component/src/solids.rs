//! Where a terrain is solid, for plugins that simulate on it
//! ([`pulsar_solids`]): its ground and edits, with its features for what
//! walks there ([`SolidSource::footing`]) and without them for the rest, read
//! from the world its runtime shows.
//!
//! Columns are vertical, so a planet answers them only around its top, where
//! its own vertical is the world's. What goes on all the way round it asks for
//! columns out of its middle ([`SolidSource::round_columns`],
//! [`SolidSource::round_footing`]). Its surface, for what collides with it, it
//! answers everywhere: a block is a query brick, features included, as the
//! world's queries hold it ([`WorldQueries::skin`]). Blocks are in the
//! terrain's own frame, so one that moves keeps them.

use std::collections::HashMap;
use std::slice;
use std::sync::{Arc, Mutex, MutexGuard};

use glam::{DVec3, Vec3};
use helio_voxel_world::queries::{BrickKey, QUERY_BRICK, Resident, WorldQueries, changed_places};
use helio_voxel_world::smooth;
use helio_voxel_world::terrain::material;
use helio_voxel_world::{
    Cell, ColumnSolids, Grid, Matter, Planet, RayHit, Standing, VolumeTransform,
};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::round::{Ball, RoundArea, Top};
use pulsar_solids::{
    Block, BlockId, ChangeLog, ColumnArea, Footing, Met, Owner, PlacedSource, Placement, Ray,
    Region, SolidColumns, SolidSource, Surface, UNNAMED,
};

use crate::materials::surface_of;
use crate::runtime::VoxelTerrainRuntime;
use crate::{VoxelTerrainComponent, VoxelWorldShape};

/// The most a terrain's vertical may lean from the world's where it answers:
/// the sine of one degree.
const LEAN: f64 = 0.017_452;

/// Metres under its top that a solid stretch of a column is what it is said to
/// be made of.
const DEEP: f64 = 0.5;

/// A terrain's solid ground, and what changed in it.
#[derive(Default)]
pub struct TerrainSolids(Mutex<State>);

#[derive(Default)]
struct State {
    shown: Option<(Arc<Planet>, VolumeTransform)>,
    /// The cells of the world shown, kept where they are asked for.
    queries: Option<Arc<WorldQueries>>,
    /// Where the world will be, before there is one.
    coming: Option<Region>,
    /// Its ground was not on a screen yet, and will be.
    undrawn: bool,
    /// In the world.
    changes: ChangeLog,
    /// In its own frame.
    block_changes: ChangeLog,
}

fn placement(transform: VolumeTransform) -> Placement {
    Placement {
        position: transform.position,
        rotation: transform.rotation,
    }
}

impl TerrainSolids {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Its first world, still being built, will be in `place`.
    fn expect(&self, place: Region) {
        self.state().coming = Some(place);
    }

    /// Whether its ground is still to be drawn for the first time.
    fn set_undrawn(&self, undrawn: bool) {
        self.state().undrawn = undrawn;
    }

    /// Answers for `planet`, placed by `transform`, from now on; its surface
    /// from `queries`, which were given it before.
    pub fn show(
        &self,
        planet: &Arc<Planet>,
        transform: VolumeTransform,
        queries: Option<&Arc<WorldQueries>>,
    ) {
        let state = &mut *self.state();
        if state.queries.is_none() {
            state.queries = queries.cloned();
        }
        let (moved, edited) = match &state.shown {
            Some((old, at)) if Arc::ptr_eq(old, planet) => (*at != transform, Some(Vec::new())),
            Some((old, at)) => (*at != transform, changed_places(old, planet)),
            None => (true, None),
        };
        if moved || edited.is_none() {
            state.changes.push(Region::EVERYWHERE);
        }
        match edited {
            Some(places) => {
                for (centre, reach) in places {
                    let reach = DVec3::splat(reach);
                    state.block_changes.push(Region::around(centre, reach));
                    if !moved {
                        let centre = transform.to_world(centre);
                        state.changes.push(Region::around(centre, reach));
                    }
                }
            }
            None => state.block_changes.push(Region::EVERYWHERE),
        }
        state.shown = Some((planet.clone(), transform));
    }
}

/// A column of the terrain that somebody asked for.
struct Column {
    /// Its index in what was asked.
    index: usize,
    cell: Cell,
    /// Where in the cell, along its two sides.
    at: [f64; 2],
    /// How far it is from the vertical through the planet's middle, squared.
    /// 0 where it runs out from there, and on a plane.
    aside: f64,
}

/// Adds what is solid of `matter` in each column of `area`. False, and
/// nothing added, where the terrain's vertical is not the world's.
fn fill(
    planet: &Planet,
    transform: VolumeTransform,
    area: &ColumnArea,
    matter: Matter,
    out: &mut SolidColumns,
) -> bool {
    let grid = planet.grid();
    let centre = transform.position;
    if grid.is_plane() && transform.dir_to_world(DVec3::Y).y < (1.0 - LEAN * LEAN).sqrt() {
        return false;
    }
    let mut columns = Vec::with_capacity(area.len());
    for (index, [x, z]) in area.centres() {
        let mut aside = 0.0;
        let mut point = DVec3::new(x, centre.y, z);
        if !grid.is_plane() {
            aside = (x - centre.x).powi(2) + (z - centre.z).powi(2);
            let radius = grid.radius();
            if aside > (radius * LEAN).powi(2) {
                return false;
            }
            point.y += (radius * radius - aside).sqrt();
        }
        columns.extend(column(grid, index, transform.to_local(point), aside));
    }
    fill_columns(planet, &columns, centre.y, matter, out);
    true
}

/// Adds what is solid of `matter` in each column of `area`, from the
/// planet's middle. False, and nothing added, on a plane.
fn fill_round(planet: &Planet, area: &RoundArea, matter: Matter, out: &mut SolidColumns) -> bool {
    let grid = planet.grid();
    if grid.is_plane() {
        return false;
    }
    let columns = area
        .centres()
        .filter_map(|(index, there)| column(grid, index, there.up() * grid.radius(), 0.0));
    fill_columns(planet, &columns.collect::<Vec<_>>(), 0.0, matter, out);
    true
}

/// The column through `point` of the terrain's frame, if there is ground.
fn column(grid: &Grid, index: usize, point: DVec3, aside: f64) -> Option<Column> {
    let (cell, [i, j, _]) = grid.locate(point);
    let edge = f64::from(grid.cells());
    if grid.is_plane() && !((0.0..edge).contains(&i) && (0.0..edge).contains(&j)) {
        return None;
    }
    let at = [i - f64::from(cell.i), j - f64::from(cell.j)];
    Some(Column {
        index,
        cell,
        at,
        aside,
    })
}

/// Adds what is solid of `matter` in each of `columns`, the terrain's middle
/// at height `middle`.
fn fill_columns(
    planet: &Planet,
    columns: &[Column],
    middle: f64,
    matter: Matter,
    out: &mut SolidColumns,
) {
    let grid = planet.grid();
    // The features are listed once for each face the area is on.
    let mut standing: Vec<(u8, Standing)> = Vec::new();
    if matter == Matter::All {
        for Column { cell, .. } in columns {
            let face = cell.face;
            if standing.iter().any(|(known, _)| *known == face) {
                continue;
            }
            let on = || columns.iter().map(|c| &c.cell).filter(|c| c.face == face);
            let range = |along: fn(&Cell) -> i32| {
                let (low, high) = on().fold((i32::MAX, i32::MIN), |(low, high), cell| {
                    (low.min(along(cell)), high.max(along(cell)))
                });
                // A smooth world's column takes from the ones after it.
                [low, high + 1 + i32::from(grid.is_smooth())]
            };
            standing.push((face, planet.standing(face, range(|c| c.i), range(|c| c.j))));
        }
    }
    let nothing = Standing::default();
    // The layers down to where a run is asked what it is made of.
    let deep = (DEEP / grid.voxel_size()).ceil().max(1.0);
    // By patches of a metre, this many cells wide.
    let wide = (1.0 / grid.voxel_size()).round().max(1.0) as i32;
    let mut land: HashMap<(u8, [i32; 2]), &'static str> = HashMap::new();
    let mut surface = |made_of: Cell| {
        // A smooth world's cell is made of its corners, some of them air.
        let corners = grid.is_smooth().then(|| smooth::corner_cells(made_of));
        let corners = corners
            .as_ref()
            .map_or(slice::from_ref(&made_of), |all| all);
        let mut given = corners.iter().map(|corner| planet.given_material(*corner));
        match given.find(|given| *given != Some(material::AIR)) {
            Some(Some(given)) => surface_of(given),
            // The land's own changes little from one to the next, and takes
            // as long to tell as all the rest.
            _ => {
                let patch = [made_of.i, made_of.j].map(|v| v.div_euclid(wide));
                *land
                    .entry((made_of.face, patch))
                    .or_insert_with(|| surface_of(planet.terrain_material(made_of)))
            }
        }
    };
    // Columns closer together than cells are many to one.
    let mut told: HashMap<Cell, ColumnSolids> = HashMap::new();
    let mut surfaces: HashMap<Cell, &'static str> = HashMap::new();
    let mut runs = Vec::new();
    for &Column {
        index,
        cell,
        at,
        aside,
    } in columns
    {
        let height = |layer: f64| {
            let radial = grid.layer_radius(layer);
            middle
                + if aside == 0.0 {
                    radial
                } else {
                    (radial * radial - aside).max(0.0).sqrt()
                }
        };
        let features = standing.iter().find(|(face, _)| *face == cell.face);
        let features = features.map_or(&nothing, |(_, standing)| standing);
        told.entry(Cell { k: 0, ..cell })
            .or_insert_with(|| planet.column_solids(features, cell))
            .runs(at, &mut runs);
        for &(bottom, top) in &runs {
            // A wall on the ground is one run with it: what counts is what
            // stands out, and not the turf on top of it.
            let half = bottom.map_or(top - deep, |bottom| (top - deep).max((bottom + top) / 2.0));
            let made_of = Cell {
                k: half.floor() as i32,
                ..cell
            };
            let surface = *surfaces.entry(made_of).or_insert_with(|| surface(made_of));
            let bottom = bottom.map_or(f64::NEG_INFINITY, height);
            out.add_of(index, bottom, height(top), surface);
        }
    }
}

impl SolidSource for TerrainSolids {
    fn columns(&self, area: &ColumnArea, out: &mut SolidColumns) -> bool {
        // The world is shared, so edits go on while it is read.
        let shown = self.state().shown.clone();
        shown.is_some_and(|(planet, at)| fill(&planet, at, area, Matter::Ground, out))
    }

    fn footing(&self, area: &ColumnArea, out: &mut SolidColumns) -> Footing {
        let Some((planet, at)) = self.state().shown.clone() else {
            return Footing::Loading;
        };
        // Down a planet's side nothing stands on it by the world's vertical.
        fill(&planet, at, area, Matter::All, out);
        Footing::Known
    }

    fn ball(&self) -> Option<Ball> {
        let state = self.state();
        let grid = state.shown.as_ref()?.0.grid();
        (!grid.is_plane()).then(|| Ball {
            radius: grid.radius(),
        })
    }

    fn round_columns(&self, area: &RoundArea, out: &mut SolidColumns) -> bool {
        let shown = self.state().shown.clone();
        shown.is_some_and(|(planet, _)| fill_round(&planet, area, Matter::Ground, out))
    }

    fn round_map(&self, area: &RoundArea, tops: &mut Vec<Option<Top>>) -> bool {
        let Some((planet, _)) = self.state().shown.clone() else {
            return false;
        };
        let radius = planet.grid().radius();
        tops.clear();
        tops.extend(area.centres().map(|(_, there)| {
            let (height, material) = planet.ground_on_map(there.up() * radius, area.cell * radius);
            Some(Top {
                height: radius + height,
                surface: surface_of(material),
            })
        }));
        true
    }

    fn round_footing(&self, area: &RoundArea, out: &mut SolidColumns) -> Footing {
        let Some((planet, _)) = self.state().shown.clone() else {
            return Footing::Loading;
        };
        if fill_round(&planet, area, Matter::All, out) {
            Footing::Known
        } else {
            Footing::Components
        }
    }

    fn changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
        self.state().changes.since(cursor, out)
    }

    fn frame(&self) -> Option<Placement> {
        let state = self.state();
        let (_, transform) = state.shown.as_ref()?;
        Some(placement(*transform))
    }

    fn coming(&self) -> Option<Region> {
        let state = self.state();
        state.coming.filter(|_| state.shown.is_none())
    }

    fn undrawn(&self) -> Option<Region> {
        let state = self.state();
        if !state.undrawn {
            return None;
        }
        let Some((planet, transform)) = &state.shown else {
            return state.coming;
        };
        let reach = DVec3::splat(planet.outer_radius());
        (!planet.grid().is_plane()).then(|| Region::around(transform.position, reach))
    }

    fn block_changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
        self.state().block_changes.since(cursor, out)
    }

    fn surface_at(&self, point: DVec3, out: Vec3) -> &'static str {
        let (planet, queries) = {
            let state = self.state();
            let Some((planet, _)) = &state.shown else {
                return UNNAMED;
            };
            (planet.clone(), state.queries.clone())
        };
        let grid = planet.grid();
        let into = -out.as_dvec3() * grid.voxel_size();
        // Half a cell in is the one that was hit. A smooth surface may lie
        // further from the centres it goes around.
        let mut cells = [0.5, 1.0, 1.5]
            .into_iter()
            .map(|depth| grid.locate(point + into * depth).0);
        let material = |cell: Cell| match queries.as_ref().map(|q| q.material(cell)) {
            Some(Resident::Ready(material)) => material,
            _ => planet.material(cell),
        };
        let solid = cells.find_map(|cell| Some(material(cell)).filter(|m| *m != material::AIR));
        solid.map_or(UNNAMED, surface_of)
    }

    fn blocks(&self, region: &Region, out: &mut Vec<(BlockId, Region)>) {
        let Some((planet, _)) = self.state().shown.clone() else {
            return;
        };
        let grid = planet.grid();
        for key in helio_voxel_world::queries::boxed(&planet, region.min, region.max) {
            if !may_reach(grid, key, region) {
                continue;
            }
            let bounds = brick_bounds(grid, key);
            if bounds.meets(region) {
                out.push((BlockId([key.face.into(), key.i, key.j, key.k]), bounds));
            }
        }
    }

    fn block(&self, BlockId([face, i, j, k]): BlockId) -> Block {
        let queries = self.state().queries.clone();
        let Some(queries) = queries else {
            return Block::Loading;
        };
        // The cells of an edit are changed a few milliseconds after it.
        if queries.editing() > 0 {
            return Block::Loading;
        }
        let key = BrickKey {
            face: face as u8,
            i,
            j,
            k,
        };
        match queries.skin(key, Matter::All) {
            Resident::Pending => Block::Loading,
            Resident::Ready(None) => Block::Open,
            Resident::Ready(Some(skin)) => Block::Surface(Surface {
                origin: skin.origin,
                vertices: skin.vertices,
                triangles: skin.triangles,
            }),
        }
    }

    fn raycast(&self, ray: &Ray) -> Option<Met> {
        let (planet, queries) = {
            let state = self.state();
            (state.shown.as_ref()?.0.clone(), state.queries.clone())
        };
        let hit = first_met(&planet, queries.as_deref(), ray)?;
        let inside = hit.distance == 0.0;
        Some(Met {
            distance: hit.distance,
            normal: if inside { DVec3::ZERO } else { hit.normal },
        })
    }
}

/// Where a line of `planet`'s frame first meets something solid. The cells
/// `queries` keep around what plays answer it where they hold exactly this
/// world, which costs next to nothing; past them the terrain does
/// ([`Planet::long_ray`]), about a millisecond for each new kilometre close to
/// the ground, and more among trees nobody was near yet.
pub(crate) fn first_met(
    planet: &Planet,
    queries: Option<&WorldQueries>,
    ray: &Ray,
) -> Option<RayHit> {
    let Ray { from, way, reach } = *ray;
    let kept = queries.filter(|q| q.editing() == 0 && std::ptr::eq(&*q.planet(), planet));
    if let Some(Resident::Ready(hit)) = kept.map(|q| q.raycast(from, way, reach, Matter::All)) {
        return hit;
    }
    planet.long_ray(from, way, reach, Matter::All)
}

/// Whether brick `key` may reach into `region`, told by its middle alone: false
/// only where [`brick_bounds`] does not meet it.
fn may_reach(grid: &Grid, key: BrickKey, region: &Region) -> bool {
    let half = f64::from(QUERY_BRICK) * 0.5;
    let first = key.origin().map(f64::from);
    let middle = grid.position(key.face, first.map(|first| first + half));
    // A planet's cells are wider the higher they are.
    let wide = if grid.is_plane() {
        1.0
    } else {
        (middle.length() / grid.radius()).max(1.0)
    };
    // With the cell around it, and one for how a planet bends them.
    let reach = (half + 2.0) * grid.voxel_size() * wide * 3.0_f64.sqrt();
    let away = middle - middle.clamp(region.min, region.max);
    away.length_squared() <= reach * reach
}

/// A box around brick `key`'s surface, in the terrain's frame: a smooth one's
/// reaches a cell out of it.
fn brick_bounds(grid: &Grid, key: BrickKey) -> Region {
    let low = key.origin().map(f64::from);
    let (mut min, mut max) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for corner in 0..8 {
        let at = [0, 1, 2].map(|axis| {
            let end = f64::from(QUERY_BRICK) + 1.0;
            low[axis] + if corner >> axis & 1 == 1 { end } else { -1.0 }
        });
        let at = grid.position(key.face, at);
        (min, max) = (min.min(at), max.max(at));
    }
    Region { min, max }
}

/// Where the ground of a terrain that has no world yet will be.
pub(crate) fn coming(world: &World, entity: Entity, terrain: &VoxelTerrainComponent) -> Region {
    match crate::world::owner_transform(world, entity) {
        Ok((at, scale)) if terrain.shape == VoxelWorldShape::Sphere => {
            let reach = terrain.planet_radius * scale * crate::gravity::NEAREST;
            Region::around(at.position, DVec3::splat(reach))
        }
        Ok((at, scale))
            if terrain.shape == VoxelWorldShape::Plane && at.rotation.is_near_identity() =>
        {
            let half = terrain.plane_size * scale / 2.0;
            Region::around(at.position, DVec3::new(half, f64::INFINITY, half))
        }
        _ => Region::EVERYWHERE,
    }
}

/// The scene's enabled terrains (`SolidsRegistration::sources`). One whose
/// first world is still being built is there, and does not know yet, also while
/// its edits' file is late, for 30 s; one whose world cannot be built is not.
pub fn sources(world: &World, out: &mut Vec<PlacedSource>) {
    for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
        if !terrain.enabled || !attachments::is_enabled(world, entity) {
            continue;
        }
        let owner = attachments::owner_of(world, entity).unwrap_or(entity);
        // (A hidden terrain's ground is on its way to no screen.)
        let is_shown = pulsar_scene_model::shown::is_shown(world, owner);
        let source = match VoxelTerrainRuntime::of(world, entity) {
            Some(runtime) => {
                let planet = runtime.world();
                if planet.is_none() {
                    if runtime.has_failed() {
                        continue;
                    }
                    runtime.solids().expect(coming(world, entity, terrain));
                }
                if let (Some(planet), Ok(transform)) =
                    (planet, crate::world::terrain_transform(world, entity))
                {
                    runtime
                        .solids()
                        .show(&planet, transform, runtime.shared_queries());
                }
                runtime
                    .solids()
                    .set_undrawn(is_shown && runtime.is_undrawn());
                runtime.solids().clone()
            }
            // Its runtime comes with the scene's next step.
            None if crate::world::is_generated(terrain) => {
                let solids = TerrainSolids::default();
                solids.expect(coming(world, entity, terrain));
                solids.set_undrawn(is_shown);
                Arc::new(solids)
            }
            None => continue,
        };
        out.push(PlacedSource {
            id: entity.bits(),
            of: Some(Owner {
                object: attachments::object_of(world, entity),
                component: entity,
            }),
            source,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use helio_voxel_world::PlanetRecipe;
    use helio_voxel_world::edits::{Brush, BrushOp, BrushShape};
    use pulsar_scene_model::attachments::ComponentOwner;
    use pulsar_solids::round::OnFace;

    fn planet() -> Planet {
        Planet::new(PlanetRecipe::default()).unwrap()
    }

    fn dig(planet: &Planet, at: DVec3, radius: f64) -> Planet {
        let mut dug = planet.clone();
        dug.apply(Brush {
            center: at.to_array(),
            radius,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
        dug
    }

    fn floors(solids: &TerrainSolids, area: ColumnArea) -> Option<Vec<Vec<[f64; 2]>>> {
        let mut out = SolidColumns::default();
        let mut columns = Vec::new();
        solids.columns(&area, &mut out).then(|| {
            out.open(area.len(), |spans| columns.push(spans.to_vec()));
            columns
        })
    }

    /// What falls waits for a world that is being built, until it is there.
    #[test]
    fn a_world_is_coming_until_it_is_shown() {
        let solids = TerrainSolids::default();
        assert!(solids.coming().is_none(), "nobody said where");
        let place = Region::around(DVec3::X, DVec3::splat(3.0));
        solids.expect(place);
        assert_eq!(solids.coming(), Some(place));
        assert!(solids.frame().is_none());
        let planet = Arc::new(planet());
        solids.show(&planet, VolumeTransform::IDENTITY, None);
        assert!(solids.coming().is_none() && solids.frame().is_some());
    }

    /// Its sea is not shown until its ground was drawn.
    #[test]
    fn a_planet_is_undrawn_until_its_ground_was_on_a_screen() {
        let solids = TerrainSolids::default();
        assert_eq!(solids.undrawn(), None, "nobody draws it");
        let place = Region::around(DVec3::X, DVec3::splat(3.0));
        solids.expect(place);
        solids.set_undrawn(true);
        assert_eq!(solids.undrawn(), Some(place));
        let planet = Arc::new(planet());
        let at = VolumeTransform::new(DVec3::Y * 50.0, DQuat::IDENTITY);
        solids.show(&planet, at, None);
        let place = solids
            .undrawn()
            .expect("its world is there, not its ground");
        assert_eq!((place.min + place.max) * 0.5, DVec3::Y * 50.0);
        solids.set_undrawn(false);
        assert_eq!(solids.undrawn(), None);
    }

    /// Before its first step too: a lake on it would be laid flat.
    #[test]
    fn a_terrain_with_no_runtime_is_coming() {
        let mut world = World::new();
        let planet = world.spawn();
        let terrain = VoxelTerrainComponent::planet(1200.0);
        world.spawn_bundle((terrain, ComponentOwner::new(planet, true)));
        let mut found = Vec::new();
        sources(&world, &mut found);
        let [source] = found.as_slice() else {
            panic!("{} sources", found.len())
        };
        let place = source.source.coming().expect("on its way");
        assert!(place.holds(&Region::around(DVec3::X * 1200.0, DVec3::ONE)));
        assert_eq!(source.source.undrawn(), Some(place));
    }

    /// Around a planet's top, columns are open above the ground its own
    /// queries find, and a buried room opens a second span.
    #[test]
    fn a_planets_columns_follow_its_ground_and_its_rooms() {
        let planet = planet();
        let radius = planet.grid().radius();
        let place = VolumeTransform::new(
            DVec3::new(100.0, -radius, -50.0),
            DQuat::from_rotation_y(0.7),
        );
        let area = ColumnArea {
            min: [90.0, -60.0],
            cell: 0.5,
            size: [32, 32],
        };
        let surface = |x: f64, z: f64| {
            let above = DVec3::new(x, planet.max_terrain_height() + 10.0, z);
            above.y
                - planet.ground_height_of(place.to_local(above), helio_voxel_world::Matter::Ground)
        };
        let solids = TerrainSolids::default();
        assert!(
            floors(&solids, area).is_none(),
            "unknown before a world is shown"
        );
        let room = DVec3::new(100.0, surface(100.0, -50.0) - 8.0, -50.0);
        let dug = Arc::new(dig(&planet, place.to_local(room), 2.0));
        solids.show(&dug, place, None);
        let columns = floors(&solids, area).unwrap();
        let voxel = planet.grid().voxel_size();
        for (column, [x, z]) in area.centres() {
            let top = columns[column].last().unwrap();
            assert_eq!(top[1], f64::INFINITY);
            let expected = surface(x, z);
            assert!(
                (top[0] - expected).abs() < 2.0 * voxel,
                "{x} {z}: {} for {expected}",
                top[0]
            );
            let aside = ((x - room.x).powi(2) + (z - room.z).powi(2)).sqrt();
            if aside < 1.5 {
                let half = (4.0 - aside * aside).sqrt();
                let inside = columns[column]
                    .iter()
                    .find(|span| span[0] < room.y && room.y < span[1])
                    .unwrap_or_else(|| panic!("no room at {x} {z}: {:?}", columns[column]));
                assert!(
                    (inside[0] - (room.y - half)).abs() < 2.0 * voxel,
                    "{inside:?}"
                );
                assert!(
                    (inside[1] - (room.y + half)).abs() < 2.0 * voxel,
                    "{inside:?}"
                );
            }
        }
        // Where the planet's vertical leans too far, it does not answer.
        let far = ColumnArea {
            min: [100.0 + radius * 0.1, 0.0],
            ..area
        };
        assert!(floors(&solids, far).is_none());
    }

    /// The columns out of a planet's middle are open above the ground its own
    /// queries find, on every face, across their edges and in a dug room.
    #[test]
    fn a_planets_round_columns_follow_its_ground_everywhere() {
        let planet = planet();
        let radius = planet.grid().radius();
        let voxel = planet.grid().voxel_size();
        let cell = 0.5 / radius;
        let room = OnFace {
            face: 3,
            angles: [0.2, 0.1],
        };
        let room = planet.surface_point(room.up(), 0.0) - room.up() * 8.0;
        let dug = Arc::new(dig(&planet, room, 2.0));
        let solids = TerrainSolids::default();
        let mut out = SolidColumns::default();
        let area = |face, min| RoundArea {
            face,
            min,
            cell,
            size: [16, 16],
        };
        let anywhere = area(0, [0.0; 2]);
        assert_eq!(solids.round_footing(&anywhere, &mut out), Footing::Loading);
        assert!(!solids.round_columns(&anywhere, &mut out));
        assert!(solids.ball().is_none());
        let place = VolumeTransform::new(DVec3::X * 7.0e6, DQuat::from_rotation_x(2.0));
        solids.show(&dug, place, None);
        assert_eq!(solids.ball(), Some(Ball { radius }));
        let half = 8.0 * cell;
        let edge = RoundArea::EDGE - half;
        let mut rooms = 0;
        for face in 0..6 {
            // In the middle, over an edge, and where the room is.
            for min in [[-half; 2], [edge, 0.3], [0.2 - half, 0.1 - half]] {
                let area = area(face, min);
                out.clear();
                assert_eq!(solids.round_footing(&area, &mut out), Footing::Known);
                let mut columns = Vec::new();
                out.open(area.len(), |spans| columns.push(spans.to_vec()));
                // Without what stands on the ground it is no higher.
                out.clear();
                assert!(solids.round_columns(&area, &mut out));
                let mut index = 0;
                out.open(area.len(), |spans| {
                    assert!(spans.last().unwrap()[0] <= columns[index].last().unwrap()[0]);
                    index += 1;
                });
                for (index, there) in area.centres() {
                    let up = there.up();
                    let above = up * (radius + planet.max_terrain_height() + 10.0);
                    let ground = above.length() - dug.ground_height(above);
                    let [floor, sky] = *columns[index].last().unwrap();
                    assert_eq!(sky, f64::INFINITY);
                    assert!((floor - ground).abs() < 2.0 * voxel, "{floor} for {ground}");
                    let aside = (room - up * room.dot(up)).length();
                    if face == 3 && aside < 1.5 {
                        let depth = room.dot(up);
                        let inside = |span: &&[f64; 2]| span[0] < depth && depth < span[1];
                        let span = columns[index].iter().find(inside).expect("the room");
                        let half = (4.0 - aside * aside).sqrt();
                        assert!((span[0] - (depth - half)).abs() < 2.0 * voxel);
                        assert!((span[1] - (depth + half)).abs() < 2.0 * voxel);
                        rooms += 1;
                    }
                }
            }
        }
        assert!(rooms > 10, "{rooms} columns through the room");
    }

    /// The contract cuts a ball into faces as the terrain's own grid does, so
    /// a column asked for at a cell's middle is that cell's.
    #[test]
    fn round_columns_are_the_grids_own() {
        let planet = planet();
        let grid = planet.grid();
        for face in 0..6 {
            let area = RoundArea {
                face,
                min: [grid.angle(40.0), grid.angle(900.0)],
                cell: grid.delta(),
                size: [3, 2],
            };
            for (index, there) in area.centres() {
                let Column { cell, at, .. } =
                    column(grid, index, there.up() * grid.radius(), 0.0).unwrap();
                let expected = [40 + index as i32 % 3, 900 + index as i32 / 3];
                assert_eq!((cell.face, [cell.i, cell.j]), (face, expected));
                assert!(at.iter().all(|at| (at - 0.5).abs() < 1.0e-3), "{at:?}");
            }
        }
    }

    /// Up close the map is the ground, and from far away it is about as high.
    #[test]
    fn the_map_of_a_planet_shows_its_ground() {
        let planet = Arc::new(planet());
        let solids = TerrainSolids::default();
        let near = RoundArea {
            face: 4,
            min: [planet.grid().angle(5000.0); 2],
            cell: planet.grid().delta(),
            size: [64; 2],
        };
        let mut map = Vec::new();
        assert!(!solids.round_map(&near, &mut map), "not known yet");
        let place = VolumeTransform::from_position(DVec3::new(1.0e7, 0.0, 0.0));
        solids.show(&planet, place, None);
        let mean = |area: &RoundArea, map: &mut Vec<Option<Top>>| {
            assert!(solids.round_map(area, map));
            assert_eq!(map.len(), area.len());
            let heights = map.iter().map(|top| top.unwrap().height);
            heights.sum::<f64>() / area.len() as f64
        };
        let height = mean(&near, &mut map);
        let mut columns = SolidColumns::default();
        assert!(solids.round_columns(&near, &mut columns));
        let (mut index, mut off) = (0, 0);
        columns.solid(near.len(), |solid| {
            let (top, map) = (solid.last().unwrap(), map[index].unwrap());
            // A cave may open there, or a cliff hang over.
            let same = (top.top - map.height).abs() <= 2.0 * planet.grid().voxel_size();
            off += usize::from(!same);
            // A column says what is under the turf.
            assert_eq!((top.surface, map.surface), ("stone", "grass"));
            index += 1;
        });
        assert!(off * 10 < near.len(), "{off} of {}", near.len());
        let far = RoundArea {
            cell: near.cell * 64.0,
            size: [1; 2],
            ..near
        };
        let away = (mean(&far, &mut map) - height).abs();
        assert!(away < 0.1 * 64.0 * planet.grid().voxel_size(), "{away} m");
    }

    /// What stands on the ground is footing, and not the ground's own.
    #[test]
    fn trees_are_footing_and_not_ground() {
        let recipe = PlanetRecipe::default();
        let woods = serde_json::from_value(serde_json::json!([{
            "growths": [{ "form": "Tree" }], "spacing_m": 8.0, "density": 1.0
        }]));
        let woods: helio_voxel_world::feature_recipe::FeatureRecipe = woods.unwrap();
        let features = woods.grow(recipe.voxel_size_m, 7);
        let planet = Arc::new(Planet::new(PlanetRecipe { features, ..recipe }).unwrap());
        let solids = TerrainSolids::default();
        let area = ColumnArea {
            min: [-16.0; 2],
            cell: 0.25,
            size: [128; 2],
        };
        let mut out = SolidColumns::default();
        assert_eq!(solids.footing(&area, &mut out), Footing::Loading);
        let place = VolumeTransform::from_position(DVec3::Y * -planet.grid().radius());
        solids.show(&planet, place, None);
        assert_eq!(solids.footing(&area, &mut out), Footing::Known);
        let mut footing = Vec::new();
        out.open(area.len(), |spans| footing.push(spans.to_vec()));
        let ground = floors(&solids, area).unwrap();
        let top = |spans: &Vec<[f64; 2]>| spans.last().unwrap()[0];
        let higher = ground.iter().zip(&footing).filter(|(ground, footing)| {
            assert!(top(footing) >= top(ground));
            top(footing) > top(ground) + 1.0
        });
        let trees = higher.count();
        assert!(trees > 100, "{trees} columns under trees");
        // Down the planet's side it is known that nothing stands on it.
        let aside = ColumnArea {
            min: [planet.grid().radius() * 0.1, 0.0],
            ..area
        };
        let mut out = SolidColumns::default();
        assert_eq!(solids.footing(&aside, &mut out), Footing::Known);
        out.open(aside.len(), |spans| assert!(spans.is_empty()));
    }

    /// An edit, and its undo, name where they were; a move names everything.
    #[test]
    fn changes_name_the_edited_place() {
        let first = Arc::new(planet());
        let place = VolumeTransform::from_position(DVec3::new(5.0, 0.0, 0.0));
        let solids = TerrainSolids::default();
        let mut regions = Vec::new();
        solids.show(&first, place, None);
        let cursor = solids.changes(0, &mut regions);
        assert_eq!(std::mem::take(&mut regions), [Region::EVERYWHERE]);

        let at = DVec3::new(0.0, first.grid().radius(), 0.0);
        let dug = Arc::new(dig(&first, at, 3.0));
        for shown in [&dug, &dug, &first] {
            solids.show(shown, place, None);
        }
        let cursor = solids.changes(cursor, &mut regions);
        assert_eq!(regions.len(), 2, "the dig and its undo");
        for region in std::mem::take(&mut regions) {
            let size = region.max - region.min;
            assert!(size.max_element() < 12.0, "{region:?}");
            assert!(
                (region.min + size / 2.0 - at - place.position).length() < 1e-6,
                "{region:?}"
            );
        }

        solids.show(&first, VolumeTransform::IDENTITY, None);
        solids.changes(cursor, &mut regions);
        assert_eq!(std::mem::take(&mut regions), [Region::EVERYWHERE]);

        // Its blocks know no move.
        let cursor = solids.block_changes(0, &mut regions);
        assert_eq!(std::mem::take(&mut regions), [Region::EVERYWHERE]);
        solids.show(&first, place, None);
        solids.block_changes(cursor, &mut regions);
        assert!(regions.is_empty(), "{regions:?}");
        solids.show(&dug, VolumeTransform::IDENTITY, None);
        solids.block_changes(cursor, &mut regions);
        let [dug] = regions[..] else {
            panic!("{regions:?}");
        };
        assert!(((dug.min + dug.max) * 0.5).distance(at) < 1.0e-6, "{dug:?}");
    }

    /// Turf is grass, what is built on it is what it is built of, and what is
    /// dug away shows what is under it: for what hits it and for what is
    /// heard through it, however the planet is turned.
    #[test]
    fn a_place_says_what_it_is_made_of() {
        let up = DVec3::Y;
        for surface in [
            helio_voxel_world::grid::Surface::Blocks,
            helio_voxel_world::grid::Surface::Smooth,
        ] {
            let recipe = PlanetRecipe {
                surface,
                ..PlanetRecipe::default()
            };
            let mut planet = Planet::new(recipe).unwrap();
            let top = planet.surface_point(up, 0.0);
            let voxel = planet.grid().voxel_size();
            let brush = |centre: DVec3, op, material| Brush {
                center: centre.to_array(),
                radius: 2.0,
                shape: BrushShape::Cube,
                op,
                material,
                height: 0.0,
            };
            // Snow all around, a wooden block in it, and a hole.
            planet
                .apply(Brush {
                    radius: 12.0,
                    ..brush(top, BrushOp::Paint, material::SNOW)
                })
                .unwrap();
            let block = top + up * 1.0;
            planet
                .apply(brush(block, BrushOp::Add, material::PLANKS))
                .unwrap();
            let place = VolumeTransform::from_position(DVec3::Y * -planet.grid().radius());
            let planet = Arc::new(planet);
            let solids = TerrainSolids::default();
            let at = |solids: &TerrainSolids, from: DVec3, along: DVec3| {
                let hit = planet.raycast(from, along, 20.0).expect("a hit");
                solids.surface_at(from + along * hit.distance, -along.as_vec3())
            };
            assert_eq!(solids.surface_at(DVec3::ZERO, Vec3::Y), UNNAMED);
            solids.show(&planet, place, None);
            let aside = top + DVec3::X * 7.0 + up * 6.0;
            assert_eq!(at(&solids, aside, -up), "snow", "{surface:?}");
            assert_eq!(at(&solids, block + up * 8.0, -up), "wood", "{surface:?}");
            let beside = block + DVec3::X * 8.0 + up * 1.0;
            assert_eq!(at(&solids, beside, -DVec3::X), "wood", "{surface:?}");

            // One column through the block, and one through the snow.
            let world = place.to_world(top);
            let area = ColumnArea {
                min: [world.x - 3.5, world.z - 3.5],
                cell: 7.0,
                size: [2, 1],
            };
            let mut out = SolidColumns::default();
            assert!(solids.columns(&area, &mut out));
            let mut made_of = Vec::new();
            out.solid(area.len(), |column| {
                made_of.push(column.last().unwrap().surface)
            });
            assert_eq!(made_of, ["wood", "snow"], "{surface:?} {voxel}");
        }
    }

    /// The blocks around a place hold the ground there, wherever the planet
    /// is and however it is turned, before and after it is dug.
    #[test]
    fn blocks_hold_the_ground_around_a_place() {
        let first = Arc::new(planet());
        let place = VolumeTransform::new(
            DVec3::new(-3000.0, 500.0, 70.0),
            DQuat::from_euler(glam::EulerRot::XYZ, 0.4, 1.3, -0.8),
        );
        let top = first.surface_point(DVec3::new(0.3, -0.2, 1.0).normalize(), 0.0);
        let up = place.dir_to_world(first.grid().up(top));
        let (a, b) = up.any_orthonormal_pair();
        let region = Region::around(top, DVec3::splat(1.5));
        let queries = Arc::new(WorldQueries::new(first.clone(), 2));
        let solids = TerrainSolids::default();
        let dug = Arc::new(dig(&first, top, 0.8));
        for shown in [&first, &dug] {
            queries.publish(shown.clone());
            solids.show(shown, place, Some(&queries));
            let mut blocks = Vec::new();
            solids.blocks(&region, &mut blocks);
            assert!((4..=64).contains(&blocks.len()), "{} blocks", blocks.len());
            let mut triangles = Vec::new();
            for (id, bounds) in blocks {
                let surface = loop {
                    match solids.block(id) {
                        Block::Loading => std::thread::sleep(std::time::Duration::from_millis(1)),
                        Block::Open => break Surface::default(),
                        Block::Surface(surface) => break surface,
                    }
                };
                let corner = |v: u32| surface.origin + surface.vertices[v as usize].as_dvec3();
                let frame = solids.frame().expect("a world is shown");
                for triangle in &surface.triangles {
                    let corners = triangle.map(corner);
                    let inside = |p: &DVec3| bounds.holds(&Region::around(*p, DVec3::ZERO));
                    assert!(corners.iter().all(inside), "{bounds:?} holds {corners:?}");
                    triangles.push(corners.map(|corner| frame.to_world(corner)));
                }
            }
            for n in 0..64 {
                let aside =
                    a * (f64::from(n % 8) * 0.31 - 1.1) + b * (f64::from(n / 8) * 0.29 - 1.0);
                let from = place.to_world(top) + aside + up * 1.4;
                let hit = triangles
                    .iter()
                    .filter_map(|&[a, b, c]| {
                        let n = (b - a).cross(c - a);
                        let t = (a - from).dot(n) / -up.dot(n);
                        let p = from - up * t;
                        let within = [(a, b), (b, c), (c, a)]
                            .iter()
                            .all(|&(a, b)| (b - a).cross(p - a).dot(n) >= -1.0e-12);
                        (n.dot(up) > 0.0 && within && t > 0.0).then_some(t)
                    })
                    .min_by(f64::total_cmp);
                let expected = shown.raycast(place.to_local(from), place.dir_to_local(-up), 2.6);
                if let Some(expected) = expected.filter(|hit| hit.distance > 0.0) {
                    let hit = hit.expect("ground under it");
                    assert!(
                        (hit - expected.distance).abs() < 1.0e-3,
                        "{hit} for {expected:?}"
                    );
                }
            }
        }
    }
}
