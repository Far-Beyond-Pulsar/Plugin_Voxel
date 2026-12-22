//! Where a terrain is solid, for plugins that simulate on it
//! ([`pulsar_solids`]): its ground and edits, features left out, read from
//! the world its runtime shows.
//!
//! Answers are given in vertical columns, so a planet answers only around
//! its top, where its own vertical is the world's.

use std::sync::{Arc, Mutex, MutexGuard};

use glam::DVec3;
use helio_pass_voxel_planet::edits::BrushOp;
use helio_pass_voxel_planet::queries::changed_brushes;
use helio_pass_voxel_planet::{Planet, VolumeTransform};
use pulsar_scenedb::World;
use pulsar_solids::{ChangeLog, ColumnArea, PlacedSource, Region, SolidColumns, SolidSource};

use crate::runtime::VoxelTerrainRuntime;
use crate::VoxelTerrainComponent;

/// The most a terrain's vertical may lean from the world's where it answers:
/// the sine of one degree.
const LEAN: f64 = 0.017_452;

/// A terrain's solid ground, and what changed in it.
#[derive(Default)]
pub struct TerrainSolids(Mutex<State>);

#[derive(Default)]
struct State {
    shown: Option<(Arc<Planet>, VolumeTransform)>,
    changes: ChangeLog,
}

impl TerrainSolids {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Answers for `planet`, placed by `transform`, from now on.
    pub fn show(&self, planet: &Arc<Planet>, transform: VolumeTransform) {
        let state = &mut *self.state();
        let edited = match &state.shown {
            Some((old, at)) if *at == transform => {
                if Arc::ptr_eq(old, planet) {
                    return;
                }
                changed_brushes(old, planet)
            }
            _ => None,
        };
        match edited {
            Some(brushes) => {
                for brush in brushes.iter().filter(|brush| brush.op != BrushOp::Paint) {
                    // A box brush reaches its corners, and turns with the ground.
                    let reach =
                        brush.radius * 3f64.sqrt() + brush.height + planet.grid().voxel_size();
                    let centre = transform.to_world(DVec3::from_array(brush.center));
                    state
                        .changes
                        .push(Region::around(centre, DVec3::splat(reach)));
                }
            }
            None => state.changes.push(Region::EVERYWHERE),
        }
        state.shown = Some((planet.clone(), transform));
    }
}

impl SolidSource for TerrainSolids {
    fn columns(&self, area: &ColumnArea, out: &mut SolidColumns) -> bool {
        // The world is shared, so edits go on while it is read.
        let Some((planet, transform)) = self.state().shown.clone() else {
            return false;
        };
        let grid = planet.grid();
        let centre = transform.position;
        if grid.is_plane() && transform.dir_to_world(DVec3::Y).y < (1.0 - LEAN * LEAN).sqrt() {
            return false;
        }
        for (column, [x, z]) in area.centres() {
            // How far the column is from the vertical through the planet's
            // centre, squared (0 on a plane, whose layers are flat).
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
            let local = transform.to_local(point);
            let (cell, [i, j, _]) = grid.locate(local);
            let edge = f64::from(grid.cells());
            if grid.is_plane() && !((0.0..edge).contains(&i) && (0.0..edge).contains(&j)) {
                continue;
            }
            let height = |layer: i32| {
                let radial = grid.layer_radius(f64::from(layer));
                centre.y
                    + if grid.is_plane() {
                        radial
                    } else {
                        (radial * radial - aside).max(0.0).sqrt()
                    }
            };
            for (bottom, top) in planet.solid_runs(cell.face, cell.i, cell.j) {
                out.add(
                    column,
                    bottom.map_or(f64::NEG_INFINITY, height),
                    height(top),
                );
            }
        }
        true
    }

    fn changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
        self.state().changes.since(cursor, out)
    }
}

/// The scene's enabled terrains (`SolidsRegistration::sources`). One whose
/// first world is still being built is there, and does not know yet.
pub fn sources(world: &World, out: &mut Vec<PlacedSource>) {
    for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
        if !terrain.enabled || !pulsar_scene_model::attachments::is_enabled(world, entity) {
            continue;
        }
        let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
            continue;
        };
        if let (Some(planet), Ok(transform)) = (
            runtime.world(),
            crate::world::terrain_transform(world, entity),
        ) {
            runtime.solids().show(&planet, transform);
        }
        out.push(PlacedSource {
            id: entity.bits(),
            source: runtime.solids().clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use helio_pass_voxel_planet::edits::{Brush, BrushShape};
    use helio_pass_voxel_planet::PlanetRecipe;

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
                - planet.ground_height_of(
                    place.to_local(above),
                    helio_pass_voxel_planet::Matter::Ground,
                )
        };
        let solids = TerrainSolids::default();
        assert!(
            floors(&solids, area).is_none(),
            "unknown before a world is shown"
        );
        let room = DVec3::new(100.0, surface(100.0, -50.0) - 8.0, -50.0);
        let dug = Arc::new(dig(&planet, place.to_local(room), 2.0));
        solids.show(&dug, place);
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

    /// An edit, and its undo, name where they were; a move names everything.
    #[test]
    fn changes_name_the_edited_place() {
        let first = Arc::new(planet());
        let place = VolumeTransform::from_position(DVec3::new(5.0, 0.0, 0.0));
        let solids = TerrainSolids::default();
        let mut regions = Vec::new();
        solids.show(&first, place);
        let cursor = solids.changes(0, &mut regions);
        assert_eq!(std::mem::take(&mut regions), [Region::EVERYWHERE]);

        let at = DVec3::new(0.0, first.grid().radius(), 0.0);
        let dug = Arc::new(dig(&first, at, 3.0));
        for shown in [&dug, &dug, &first] {
            solids.show(shown, place);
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

        solids.show(&first, VolumeTransform::IDENTITY);
        solids.changes(cursor, &mut regions);
        assert_eq!(regions, [Region::EVERYWHERE]);
    }
}
