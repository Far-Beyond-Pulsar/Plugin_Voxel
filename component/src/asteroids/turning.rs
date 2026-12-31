//! For how long the rocks of a world's fields have been turning, which says how
//! each stands: one and the same on every server and for every player.
//!
//! Every server goes on with it by itself. Of several that share a world, the
//! one whose rocks turn the longest is right ([`hear`]): one that starts later
//! takes it from the others. Players follow what they were told last
//! ([`hear_server`]).
//!
//! What is told is so when it is told, and old a moment later. So it is told
//! again every [`AGAIN`] seconds, and who joins is behind by no more than that,
//! until the next time.

use std::hash::Hasher;
use std::sync::Arc;

use pulsar_class::replication::has_authority;
use pulsar_scene_model::{SceneWorldExt, attachments};
use pulsar_scenedb::World;

use super::field::{Field, fields};

/// The name of it, both as what servers share and as what players are told.
pub const NAME: &str = "voxel.rocks";
/// After how many seconds it is told again.
pub(super) const AGAIN: f64 = 2.0;
/// Rocks this many seconds apart, or less, are left so: about a degree and a
/// half of the fastest rocks of a field as it comes.
pub(super) const LATE: f64 = 0.25;
/// A server that says so many seconds less than what a player has did not fall
/// behind: it has just started, and will hear from the others.
const STARTED: f64 = 60.0;

/// The world's fields, each by a number for its object that is the same on
/// every machine.
fn known(world: &World) -> Vec<(u64, Arc<Field>)> {
    let of_object = |(entity, field)| {
        let object = attachments::owner_of(world, entity)?;
        let mut hash = Fnv::default();
        hash.write(world.stable_id_of(object)?.as_bytes());
        Some((hash.finish(), field))
    };
    fields(world).into_iter().filter_map(of_object).collect()
}

/// What std's hashers give may be another number in another build.
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// What to say of the fields: the same until it is time to say it again, and
/// then what is so now, of all of them.
fn said(world: &World) -> Vec<(u64, Arc<Field>, f64)> {
    let fields = known(world);
    let is_time = fields.iter().any(|(_, field)| field.is_time_to_say());
    let said = |(object, field): (u64, Arc<Field>)| {
        let age = field.say(is_time)?;
        Some((object, field, age))
    };
    fields.into_iter().filter_map(said).collect()
}

/// For the other servers (`SharedStateRegistration::now`).
pub fn now(world: &World) -> Option<Vec<u8>> {
    let mut said: Vec<_> = said(world)
        .into_iter()
        .map(|(object, _, age)| (object, age))
        .collect();
    said.sort_by_key(|(object, _)| *object);
    let bytes = said
        .iter()
        .flat_map(|(object, age)| [object.to_le_bytes(), age.to_le_bytes()]);
    let bytes: Vec<u8> = bytes.flatten().collect();
    (!bytes.is_empty()).then_some(bytes)
}

/// From another server (`SharedStateRegistration::hear`).
pub fn hear(world: &World, bytes: &[u8]) -> Result<(), String> {
    let (words, rest) = bytes.as_chunks::<8>();
    let (pairs, odd) = words.as_chunks::<2>();
    if !rest.is_empty() || !odd.is_empty() {
        return Err("no ages of asteroid fields".into());
    }
    let here = known(world);
    for [object, age] in pairs {
        let (object, age) = (u64::from_le_bytes(*object), age_of(*age)?);
        for (_, field) in here.iter().filter(|(here, _)| *here == object) {
            if field.age().is_none_or(|here| age > here + LATE) {
                field.turn_since(age);
            }
        }
    }
    Ok(())
}

fn age_of(bytes: [u8; 8]) -> Result<f64, String> {
    let age = f64::from_le_bytes(bytes);
    if age.is_finite() && age >= 0.0 {
        Ok(age)
    } else {
        Err("no age of an asteroid field".into())
    }
}

/// For the players (`ReplicatedStateRegistration::news`).
pub fn news(world: &World, anew: bool, say: &mut dyn FnMut(u64, Vec<u8>)) {
    for (object, field, age) in said(world) {
        if field.tell(age) || anew {
            say(object, age.to_le_bytes().to_vec());
        }
    }
}

/// On a player's machine (`ReplicatedStateRegistration::hear`).
pub fn hear_server(world: &mut World, object: u64, bytes: &[u8]) -> Result<bool, String> {
    debug_assert!(!has_authority(world));
    let age = age_of(
        bytes
            .try_into()
            .map_err(|_| "no age of an asteroid field")?,
    )?;
    let mut is_here = false;
    for (_, field) in known(world).iter().filter(|(here, _)| *here == object) {
        is_here = true;
        let behind = field.age().map_or(f64::INFINITY, |here| age - here);
        if behind.abs() > LATE && behind > -STARTED {
            field.turn_since(age);
        }
    }
    Ok(is_here)
}
