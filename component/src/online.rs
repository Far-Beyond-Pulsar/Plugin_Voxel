//! Digging in a multiplayer game. The server edits a terrain as a game alone
//! does ([`crate::world::append_edits`]); its journal is the log its players
//! are told of ([`terrain`]), and each builds the same world from it. Where
//! several servers have a part of the world each, all of them edit, and each
//! has the edits of all. What falls off is found by the server that dug, whose
//! edits take it out of the ground: every other server and every player lets
//! the piece fall for themselves.
//!
//! An asteroid field's edits go the same way ([`rocks`]). How long its rocks
//! have been turning is a state that all have
//! ([`crate::asteroids::turning`]).

use std::sync::Arc;

use helio_voxel_data::{MAX_ENTRIES_BYTES, VoxelEditJournal};
use pulsar_class::replication::{Entries, Heads, MAX_PIECE, has_authority};
use pulsar_scenedb::{Entity, World};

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

    pub fn heads(world: &World, entity: Entity) -> Arc<Heads> {
        let counts = journal(world, entity).map(VoxelEditJournal::counts);
        let counts = counts.into_iter().flat_map(|counts| counts.iter());
        Arc::new(counts.map(|(author, count)| (*author, *count)).collect())
    }

    pub fn since(world: &World, entity: Entity, from: &Heads, say: &mut dyn FnMut(Entries)) {
        let Some(journal) = journal(world, entity) else {
            return;
        };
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
        let all = all.iter().map(|entries| helio_voxel_data::Entries {
            author: entries.author,
            first: entries.first,
            count: entries.count,
            bytes: &entries.bytes[..],
        });
        change_edits(world, entity, |journal| match anew {
            true => journal.restart(all),
            false => journal.merge(all),
        })
    }

    pub fn digest(world: &World, entity: Entity) -> u64 {
        journal(world, entity).map_or(0, VoxelEditJournal::digest)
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
}
