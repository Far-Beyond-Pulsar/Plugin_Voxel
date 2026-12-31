//! Storms move a terrain's dunes, of sand and of snow (`docs/dunes.md`).
//!
//! The wind at whoever is among them carries them ([`run`]): how far they came
//! is a property of the terrain, which a level keeps and a server tells its
//! players. The terrain's world follows it in steps of a cell
//! ([`crate::runtime`]), as it follows edits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use glam::DVec3;
use pulsar_air::weather::{self, Weather};
use pulsar_scene_model::attachments;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;

use crate::VoxelTerrainComponent;
use crate::runtime::VoxelTerrainRuntime;
use crate::world::terrain_transform;
use engine_backend::scene::level_streaming::sources::streaming_sources;

/// How often the wind is asked for, s.
const ASKS: f64 = 0.5;
/// The wind (m/s, 10 m up) that moves dunes at a terrain's dune speed.
const STORM: f64 = 20.0;
const FREEZES: f32 = 273.15;

/// What the wind does to a terrain's dunes, beside the terrain. The wind is
/// behind a lock so that a tick that only counts time changes nothing in the
/// scene: a write would have every terrain read again that frame.
#[derive(Default)]
struct Blows {
    wind: Mutex<Wind>,
    /// How far they came as the players were last told (its bits).
    told: AtomicU64,
}

#[derive(Default)]
struct Wind {
    /// Metres a second downwind, and seconds since that was asked for.
    speed: f64,
    asked: Option<f64>,
    /// Metres they came that the terrain does not say yet, and how many are
    /// worth saying: a voxel, less than which the ground does not show.
    owed: f64,
    step: f64,
}

/// Loose grains that a wind of `speed` m/s carries over the ground, as a share
/// of what a storm does: none under 6 m/s, then with its cube (Lettau and
/// Lettau, 1978).
fn carries(speed: f64) -> f64 {
    let goes = |wind: f64| {
        let drags = 0.04 * wind;
        drags * drags * (drags - 0.25).max(0.0)
    };
    goes(speed) / goes(STORM)
}

/// How much of the ground's grains is loose: wet sand holds together, frozen
/// ground is snow and dry.
fn loose(weather: &Weather) -> f64 {
    if weather.warmth < FREEZES {
        return 1.0;
    }
    (1.0 - 10.0 * f64::from(weather.soaked)).clamp(0.0, 1.0)
}

/// How fast (of the terrain's dune speed) a wind of `velocity` moves dunes that
/// lie across `downwind`: back, where it blows against them.
fn pushes(velocity: DVec3, downwind: DVec3) -> f64 {
    carries(velocity.length()) * velocity.normalize_or_zero().dot(downwind)
}

/// The strongest push on the dunes of `terrain` where somebody is among them,
/// and the terrain's voxel (m). None where it has no dunes.
fn strongest(world: &World, terrain: Entity) -> Option<(f64, f64)> {
    let ground = VoxelTerrainRuntime::of(world, terrain)?.world()?;
    let dunes = ground.dunes();
    if dunes.wave() <= 0.0 {
        return None;
    }
    let transform = terrain_transform(world, terrain).ok()?;
    let level_wind = pulsar_air::wind(world).map(|wind| wind.velocity.as_dvec3());
    let sources = streaming_sources(world);
    let pushed = sources.iter().filter_map(|source| {
        let place = DVec3::from_array(source.position);
        let downwind = dunes.downwind(transform.to_local(place))?;
        let here = weather::at(world, place);
        // A weather that stands still blows nothing.
        let loose = here
            .as_ref()
            .map_or(1.0, |here| if here.runs > 0.0 { loose(here) } else { 0.0 });
        let wind = level_wind.or(here.map(|here| here.wind.as_dvec3()))?;
        Some(loose * pushes(wind, transform.rotation * downwind))
    });
    let push = pushed.fold(
        0.0,
        |most: f64, push| {
            if push.abs() > most.abs() { push } else { most }
        },
    );
    Some((push, ground.grid().voxel_size()))
}

/// The dunes go on while the game runs: the terrains' system. Where a server
/// does it, its players are told.
pub fn run(ctx: &mut SystemContext<'_>) {
    let world = &mut *ctx.world;
    if !pulsar_class::replication::has_authority(world) {
        return;
    }
    let terrains = world.query::<&VoxelTerrainComponent>();
    let moving = terrains.filter(|(_, terrain)| terrain.enabled && terrain.dune_speed > 0.0);
    let moving: Vec<(Entity, f64)> = moving
        .map(|(entity, terrain)| (entity, f64::from(terrain.dune_speed) / 60.0))
        .collect();
    if !moving.is_empty() && pulsar_class::replication::is_shared_out(world) {
        // Each server has a wind of its own, and the ground must be the same.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("Dunes stand still in a world in zones");
        });
        return;
    }
    for (entity, storm) in moving {
        step(world, entity, storm, ctx.delta_seconds.into());
    }
}

/// `seconds` more of wind for the dunes of `terrain`, which a storm moves by
/// `storm` m/s.
fn step(world: &mut World, terrain: Entity, storm: f64, seconds: f64) {
    if world.get::<Blows>(terrain).is_none() {
        world.insert(terrain, Blows::default());
    }
    let is_time = world.get::<Blows>(terrain).is_some_and(|blows| {
        let wind = blows.wind.lock().unwrap_or_else(PoisonError::into_inner);
        wind.asked.is_none_or(|asked| asked >= ASKS)
    });
    let push = is_time.then(|| strongest(world, terrain));
    let owed = {
        let Some(blows) = world.get::<Blows>(terrain) else {
            return;
        };
        let mut wind = blows.wind.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(push) = push {
            (wind.speed, wind.step) = push.unwrap_or_default();
            wind.asked = Some(0.0);
        }
        wind.asked = wind.asked.map(|asked| asked + seconds);
        wind.owed += wind.speed * storm * seconds;
        if wind.speed == 0.0 || wind.owed.abs() < wind.step {
            return;
        }
        std::mem::take(&mut wind.owed)
    };
    if let Some(mut terrain) = world.get_mut::<VoxelTerrainComponent>(terrain) {
        terrain.dunes_moved += owed;
    }
}

/// How far the server's dunes came, for its players.
pub fn news(world: &World, anew: bool, say: &mut dyn FnMut(u64, Vec<u8>)) {
    for (entity, blows) in world.query::<&Blows>() {
        let Some(terrain) = world.get::<VoxelTerrainComponent>(entity) else {
            continue;
        };
        let moved = terrain.dunes_moved.to_bits();
        let told = blows.told.swap(moved, Ordering::Relaxed);
        if (anew || told != moved)
            && let Some(terrain) = attachments::shared_key(world, entity)
        {
            say(
                entity.bits(),
                [moved, terrain].map(u64::to_le_bytes).concat(),
            );
        }
    }
}

/// How far the server says its dunes came, on a player's machine.
pub fn hear(world: &mut World, _: u64, piece: &[u8]) -> Result<bool, String> {
    let read = || {
        let (moved, terrain) = piece.split_first_chunk()?;
        let moved = Some(f64::from_le_bytes(*moved)).filter(|moved| moved.is_finite())?;
        Some((moved, u64::from_le_bytes(terrain.try_into().ok()?)))
    };
    let (moved, key) = read().ok_or("this is not how far dunes came")?;
    let mut all = world.query::<&VoxelTerrainComponent>().into_iter();
    let terrain = all.find(|(it, _)| attachments::shared_key(world, *it) == Some(key));
    let terrain = terrain.map(|(it, _)| it);
    let Some(mut ours) = terrain.and_then(|it| world.get_mut::<VoxelTerrainComponent>(it)) else {
        return Ok(false);
    };
    ours.dunes_moved = moved;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_storm_moves_dunes_and_a_breeze_does_not() {
        assert_eq!(carries(5.0), 0.0);
        assert!((carries(STORM) - 1.0).abs() < 1e-12);
        assert!(carries(10.0) < 0.1 && carries(30.0) > 2.0);
    }

    #[test]
    fn wind_against_dunes_moves_them_back_and_wind_along_them_not_at_all() {
        let downwind = DVec3::X;
        assert!((pushes(DVec3::X * STORM, downwind) - 1.0).abs() < 1e-12);
        assert!((pushes(DVec3::NEG_X * STORM, downwind) + 1.0).abs() < 1e-12);
        assert_eq!(pushes(DVec3::Z * STORM, downwind), 0.0);
        assert_eq!(pushes(DVec3::ZERO, downwind), 0.0);
    }

    #[test]
    fn wet_sand_stays_and_snow_flies() {
        let at = |warmth: f32, soaked: f32| {
            loose(&Weather {
                warmth,
                soaked,
                ..Weather::default()
            })
        };
        assert_eq!(at(300.0, 0.0), 1.0);
        assert_eq!(at(300.0, 0.2), 0.0);
        assert_eq!(at(260.0, 0.9), 1.0);
    }
}
