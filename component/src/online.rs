//! Digging in a multiplayer game. The server edits a terrain as a game alone
//! does ([`crate::world::append_edits`]); its journal is the log its players
//! are told of ([`terrain`]), and each builds the same world from it. Where
//! several servers have a part of the world each, all of them edit, and each
//! has the edits of all. What falls off is found by the server that dug, whose
//! edits take it out of the ground: every other server and every player lets
//! the piece fall for themselves.
//!
//! In a save the edits are apart from the terrain ([`terrain::saved`]).
//!
//! An asteroid field's edits go the same way ([`rocks`]). How long its rocks
//! have been turning is a state that all have
//! ([`crate::asteroids::turning`]).

use std::any::Any;
use std::sync::Arc;

use helio_voxel_data::{MAX_ENTRIES_BYTES, VoxelEditJournal};
use pulsar_class::replication::{Entries, Heads, MAX_PIECE, has_authority};
use pulsar_scenedb::{Entity, World};
use serde::Deserialize as _;

use crate::VoxelTerrainComponent;
use crate::world::change_edits;

const _: () = assert!(MAX_ENTRIES_BYTES <= MAX_PIECE);

/// Refuses an edit on a player's machine: the server makes them.
pub(crate) fn may_edit(world: &World) -> Result<(), String> {
    if has_authority(world) {
        return Ok(());
    }
    Err("only the server digs and builds in a multiplayer game: \
         do it in an event that runs on the server"
        .into())
}

/// The terrains' edits ([`VoxelEditJournal::entries_since`]).
pub mod terrain {
    use super::*;

    fn journal(world: &World, entity: Entity) -> Option<&VoxelEditJournal> {
        Some(&world.get::<VoxelTerrainComponent>(entity)?.edits)
    }

    /// Those that know their size: an edit is somewhere on it.
    pub fn each(world: &World, log: &mut dyn FnMut(Entity)) {
        for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
            if terrain.edits.grid() != 0 {
                log(entity);
            }
        }
    }

    pub fn base(world: &World, entity: Entity) -> u64 {
        journal(world, entity).map_or(0, VoxelEditJournal::brought)
    }

    fn heads_of(journal: Option<&VoxelEditJournal>) -> Arc<Heads> {
        let counts = journal.map(VoxelEditJournal::counts);
        let counts = counts.into_iter().flat_map(|counts| counts.iter());
        Arc::new(counts.map(|(author, count)| (*author, *count)).collect())
    }

    pub fn heads(world: &World, entity: Entity) -> Arc<Heads> {
        heads_of(journal(world, entity))
    }

    pub fn since(world: &World, entity: Entity, from: &Heads, say: &mut dyn FnMut(Entries)) {
        if let Some(journal) = journal(world, entity) {
            say_since(journal, from, say);
        }
    }

    fn say_since(journal: &VoxelEditJournal, from: &Heads, say: &mut dyn FnMut(Entries)) {
        journal.entries_since(
            |author| from.of(author),
            |entries| {
                say(Entries {
                    author: entries.author,
                    first: entries.first,
                    count: entries.count,
                    bytes: entries.bytes,
                });
            },
        );
    }

    pub fn hear(
        world: &mut World,
        entity: Entity,
        anew: bool,
        all: &[Entries],
    ) -> Result<(), String> {
        change_edits(world, entity, |journal| match anew {
            true => journal.restart(records(all)),
            false => journal.merge(records(all)),
        })
    }

    fn records(all: &[Entries]) -> impl Iterator<Item = helio_voxel_data::Entries<&[u8]>> {
        all.iter().map(|entries| helio_voxel_data::Entries {
            author: entries.author,
            first: entries.first,
            count: entries.count,
            bytes: &entries.bytes[..],
        })
    }

    pub fn digest(world: &World, entity: Entity) -> u64 {
        journal(world, entity).map_or(0, VoxelEditJournal::digest)
    }

    /// The edits of a terrain's value, for a save
    /// (`pulsar_class::replication::SavedLogRegistration`).
    pub mod saved {
        use super::*;

        fn of(value: &dyn Any) -> Option<&VoxelTerrainComponent> {
            value.downcast_ref()
        }

        pub fn heads(value: &dyn Any) -> Arc<Heads> {
            heads_of(of(value).map(|terrain| &terrain.edits))
        }

        pub fn digest(value: &dyn Any) -> u64 {
            of(value).map_or(0, |terrain| terrain.edits.digest())
        }

        /// With the edits the level brought, and those set aside of them.
        pub fn rest(value: &dyn Any) -> Option<Box<dyn Any + Send + Sync>> {
            let mut terrain = of(value)?.clone();
            terrain.edits = terrain.edits.uncounted();
            Some(Box::new(terrain))
        }

        pub fn check(edits: &serde_json::Value, all: &[Entries]) -> Result<u64, String> {
            let journal = VoxelEditJournal::deserialize(edits);
            let mut journal = journal.map_err(|error| error.to_string())?;
            journal.merge(records(all))?;
            Ok(journal.digest())
        }

        pub fn since(value: &dyn Any, from: &Heads, say: &mut dyn FnMut(Entries)) {
            if let Some(terrain) = of(value) {
                say_since(&terrain.edits, from, say);
            }
        }

        pub fn join(value: &mut dyn Any, all: &[Entries]) -> Result<(), String> {
            let terrain = value.downcast_mut::<VoxelTerrainComponent>();
            let terrain = terrain.ok_or("it is no terrain")?;
            terrain.edits.merge(records(all)).map(|_| ())
        }
    }
}

/// The asteroid fields' edits ([`crate::asteroids::journal::RockEdits`]).
pub mod rocks {
    use super::*;
    use crate::AsteroidFieldComponent;
    use crate::asteroids::journal::RockEdits;

    fn edits(world: &World, entity: Entity) -> Option<&RockEdits> {
        Some(&world.get::<AsteroidFieldComponent>(entity)?.edits)
    }

    pub fn each(world: &World, log: &mut dyn FnMut(Entity)) {
        let fields = world.query::<&AsteroidFieldComponent>();
        fields.for_each(|(entity, _)| log(entity));
    }

    /// The level's edits are entries like the others: a save from before edits
    /// had authors has more of them than the level.
    pub fn base(_: &World, _: Entity) -> u64 {
        0
    }

    pub fn heads(world: &World, entity: Entity) -> Arc<Heads> {
        edits(world, entity).map_or_else(Default::default, |edits| edits.heads().clone())
    }

    pub fn since(world: &World, entity: Entity, from: &Heads, say: &mut dyn FnMut(Entries)) {
        if let Some(edits) = edits(world, entity) {
            edits.since(from, say);
        }
    }

    pub fn hear(
        world: &mut World,
        entity: Entity,
        anew: bool,
        all: &[Entries],
    ) -> Result<(), String> {
        let mut field = world
            .get_mut::<AsteroidFieldComponent>(entity)
            .ok_or("the entity has no asteroid field")?;
        match anew {
            true => field.edits.restart(all),
            false => field.edits.merge(all),
        }
    }

    pub fn digest(world: &World, entity: Entity) -> u64 {
        edits(world, entity).map_or(0, RockEdits::digest)
    }

    /// The edits of a field's value, for a save
    /// (`pulsar_class::replication::SavedLogRegistration`).
    pub mod saved {
        use super::*;

        fn of(value: &dyn Any) -> Option<&AsteroidFieldComponent> {
            value.downcast_ref()
        }

        pub fn heads(value: &dyn Any) -> Arc<Heads> {
            of(value).map_or_else(Default::default, |field| field.edits.heads().clone())
        }

        pub fn digest(value: &dyn Any) -> u64 {
            of(value).map_or(0, |field| field.edits.digest())
        }

        /// Every edit is counted, so none stays.
        pub fn rest(value: &dyn Any) -> Option<Box<dyn Any + Send + Sync>> {
            let mut field = of(value)?.clone();
            field.edits = RockEdits::default();
            Some(Box::new(field))
        }

        pub fn check(edits: &serde_json::Value, all: &[Entries]) -> Result<u64, String> {
            let edits = RockEdits::deserialize(edits);
            let mut edits = edits.map_err(|error| error.to_string())?;
            edits.merge(all)?;
            Ok(edits.digest())
        }

        pub fn since(value: &dyn Any, from: &Heads, say: &mut dyn FnMut(Entries)) {
            if let Some(field) = of(value) {
                field.edits.since(from, say);
            }
        }

        pub fn join(value: &mut dyn Any, all: &[Entries]) -> Result<(), String> {
            let field = value.downcast_mut::<AsteroidFieldComponent>();
            field.ok_or("it is no asteroid field")?.edits.merge(all)
        }
    }
}

#[cfg(test)]
mod tests;
