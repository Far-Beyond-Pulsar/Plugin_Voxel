//! Whether the ground of a place is made, for whoever waits before somebody
//! goes there (`engine_backend`'s `AreaReadyRegistration`).
//!
//! Physics makes a terrain's colliders around bodies only, from the bricks the
//! world's queries keep ([`crate::solids`]), and holds a body until they are
//! there, for 30 s at most. A place nobody is at yet has no such bricks, so asking for it here
//! has them made: the first body to arrive finds its ground.
//!
//! The answer is about the ground within `REACH` of the place. It leaves out
//! what lies further away, how the ground looks, the rocks of asteroid fields
//! and what fell off a terrain. A place high above the ground is ready, and a
//! body that falls from it is held near the ground as any other is. Edits that
//! arrive later, from another player for one, change ground that was ready.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use engine_backend::scene::level_streaming::sources::StreamingSource;
use glam::DVec3;
use helio_voxel_world::Planet;
use helio_voxel_world::queries::{BrickKey, QUERY_BRICK, WorldQueries, region};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::Region;

use crate::VoxelTerrainComponent;
use crate::runtime::VoxelTerrainRuntime;
use crate::solids::coming;

/// Metres around a place in which its ground is made. Physics asks for the
/// blocks up to about 3 m around a character that stands there; the rest is
/// [`SLACK`].
const REACH: f64 = 4.0;

/// Metres a place may be from one that was looked at and count as the same.
const SLACK: f64 = 1.0;

/// How long the ground of a place, or the file of a terrain's edits, may take.
/// The place counts as ready after it, so that nobody waits for ever. Of ground
/// that is not made only the log tells: `AreaReadyRegistration` has no answer for
/// "it will not come". Physics holds a body that goes there for as long again,
/// then lets it fall. A terrain whose edits' file does not come is left out by
/// physics after this time: a body there falls at once.
pub(crate) const LONGEST: Duration = Duration::from_secs(30);

/// How long a place is remembered after it was last asked for. A guess: whoever
/// waits asks every tick, and one who comes back later starts a new wait.
const REMEMBERED: Duration = Duration::from_secs(5);

/// Bricks of a place that are asked for at a time, so that what physics needs
/// under a body waits for these and not for the whole place. A guess. Past 64
/// wanted bricks the queries make those they have sorted before any that is
/// asked for later. Several places at once may still get there together.
const AT_ONCE: usize = 32;

/// The places of one terrain that were asked for lately.
#[derive(Default)]
pub(crate) struct Areas(Mutex<Vec<Area>>);

/// A place and what of its ground is still to be made.
struct Area {
    /// The recipe of the world it was looked at in: another one has other
    /// ground.
    recipe: u64,
    /// In the world, metres.
    place: DVec3,
    /// In the terrain's own frame, metres.
    local: DVec3,
    /// When it was first asked for.
    since: Instant,
    /// When it was last asked for.
    asked: Instant,
    /// The bricks that are not made yet.
    missing: Vec<BrickKey>,
}

impl Area {
    fn new(planet: &Planet, place: DVec3, local: DVec3) -> Self {
        // The surface in a brick takes cells of the bricks beside it: two
        // bricks further hold all of those, across a brick's diagonal too.
        let brick = f64::from(QUERY_BRICK) * planet.grid().voxel_size();
        let mut bricks = region(planet, local, REACH + 2.0 * brick);
        // It leaves out what is over all ground, which the highest surface
        // borders on.
        let above = |key: &BrickKey| BrickKey {
            k: key.k + 1,
            ..*key
        };
        let above: Vec<BrickKey> = bricks.iter().map(above).collect();
        bricks.extend(above);
        let now = Instant::now();
        Self {
            recipe: planet.recipe_fingerprint(),
            place,
            local,
            since: now,
            asked: now,
            missing: bricks.into_iter().collect(),
        }
    }
}

impl Areas {
    /// Whether the ground of `planet` around `place` is made, which is at
    /// `local` in its frame. What is not made is asked for. The bricks of a
    /// place are listed once, on this thread: that locates some thousand points
    /// on the grid at 0.1 m voxels and about four times as many at half of that.
    /// Asking again allocates nothing.
    fn is_made(&self, queries: &WorldQueries, planet: &Planet, place: DVec3, local: DVec3) -> bool {
        let recipe = planet.recipe_fingerprint();
        // The queries take over another world a few milliseconds after it is
        // shown, and drop the bricks of the one before.
        if queries.planet().recipe_fingerprint() != recipe {
            return false;
        }
        let mut areas = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        areas.retain(|area| area.recipe == recipe && area.asked.elapsed() < REMEMBERED);
        // Ground may pass under the same place faster than it is made. What was
        // asked for there first is finished, or it would never be ready. The
        // answer is then about the ground that was there at the first ask: a
        // source that is to stay over one spot has to move with the ground.
        let known = areas.iter().position(|area| {
            area.local.distance(local) <= SLACK || area.place == place && !area.missing.is_empty()
        });
        let index = known.unwrap_or_else(|| {
            areas.push(Area::new(planet, place, local));
            areas.len() - 1
        });
        let area = &mut areas[index];
        area.asked = Instant::now();
        if area.missing.is_empty() {
            return true;
        }
        queries.want_missing(&mut area.missing, AT_ONCE);
        if !area.missing.is_empty() && area.since.elapsed() >= LONGEST {
            tracing::warn!(
                "the ground at {place} is not made after {LONGEST:?}: the place counts as ready \
                 without it, and a body there may fall"
            );
            area.missing.clear();
        }
        area.missing.is_empty()
    }
}

/// Whether every terrain has made the ground around `source`
/// (`AreaReadyRegistration::is_ready`). True where there is no terrain.
pub fn is_ready(world: &World, source: &StreamingSource) -> bool {
    let place = DVec3::from_array(source.position);
    let terrains = world.query::<&VoxelTerrainComponent>();
    // Every terrain is asked, also after one that is not ready, so that they
    // make their ground at the same time.
    terrains.fold(true, |ready, (entity, terrain)| {
        is_ground_ready(world, entity, terrain, place) && ready
    })
}

fn is_ground_ready(
    world: &World,
    entity: Entity,
    terrain: &VoxelTerrainComponent,
    place: DVec3,
) -> bool {
    if !terrain.enabled || !attachments::is_enabled(world, entity) {
        return true;
    }
    // A terrain that cannot be placed is nowhere, and says so itself.
    let Ok((at, _)) = crate::world::owner_transform(world, entity) else {
        return true;
    };
    let Some(runtime) = VoxelTerrainRuntime::of(world, entity) else {
        // Its runtime comes with the scene's next step, unless nothing
        // generates it.
        return !crate::world::is_generated(terrain) || !may_come(world, entity, terrain, place);
    };
    let (Some(planet), Some(queries)) = (runtime.world(), runtime.queries()) else {
        // One that does not build holds nobody up.
        return runtime.has_failed() || !may_come(world, entity, terrain, place);
    };
    // What is shown is about to go.
    if runtime.is_replacing() {
        return !may_come(world, entity, terrain, place);
    }
    let local = at.to_local(place);
    if planet.grid().radial(local) > planet.outer_radius() + REACH {
        return true;
    }
    runtime.areas().is_made(queries, &planet, place, local)
}

/// Whether a terrain without a world may have ground around `place` once it is
/// built.
fn may_come(world: &World, entity: Entity, terrain: &VoxelTerrainComponent, place: DVec3) -> bool {
    coming(world, entity, terrain).meets(&Region::around(place, DVec3::splat(REACH)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use helio_voxel_world::PlanetRecipe;

    use super::*;

    /// A planet, its queries and a place on its ground.
    fn planet() -> (Arc<Planet>, WorldQueries, DVec3) {
        let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
        let queries = WorldQueries::new(planet.clone(), 1);
        let ground = planet.surface_point(DVec3::Y, 1.0);
        (planet, queries, ground)
    }

    /// What physics asks for meanwhile has to get its turn.
    #[test]
    fn a_place_asks_for_a_few_bricks_at_a_time() {
        let (planet, queries, place) = planet();
        let areas = Areas::default();
        assert!(!areas.is_made(&queries, &planet, place, place));
        assert!(areas.0.lock().unwrap()[0].missing.len() > 2 * AT_ONCE);
        assert!(queries.loading() <= AT_ONCE);
    }

    /// However many places are waited for in turn, the bricks of each are
    /// listed once and its time goes on.
    #[test]
    fn many_places_are_remembered_together() {
        let (planet, queries, place) = planet();
        let areas = Areas::default();
        let ask = || {
            for n in 0..20 {
                let place = place + DVec3::X * 50.0 * f64::from(n);
                areas.is_made(&queries, &planet, place, place);
            }
            let areas = areas.0.lock().unwrap();
            areas.iter().map(|area| area.since).collect::<Vec<_>>()
        };
        let first = ask();
        assert_eq!(first.len(), 20);
        assert_eq!(ask(), first);
    }

    /// The time a place was given does not run while nobody waits for it.
    #[test]
    fn a_place_asked_for_again_later_starts_a_new_wait() {
        let (planet, queries, place) = planet();
        let areas = Areas::default();
        areas.is_made(&queries, &planet, place, place);
        let long_ago = Instant::now().checked_sub(LONGEST);
        let long_ago = long_ago.expect("the clock runs for longer");
        {
            let mut areas = areas.0.lock().unwrap();
            (areas[0].since, areas[0].asked) = (long_ago, long_ago);
        }
        areas.is_made(&queries, &planet, place, place);
        let areas = areas.0.lock().unwrap();
        assert!(areas.len() == 1 && areas[0].since > long_ago);
    }
}
