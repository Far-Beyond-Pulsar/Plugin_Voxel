//! Digging in a multiplayer game. The server edits a terrain as a game alone
//! does ([`crate::world::append_edits`]); its journal is the log its players
//! are told of ([`terrain`]), and each builds the same world from it. Where
//! several servers have a part of the world each, all of them edit, and each
//! has the edits of all. What falls off is found by the server that dug, whose
//! edits take it out of the ground: every other server and every player lets
//! the piece fall for themselves.
//!
//! An asteroid field's edits go the same way ([`rocks`]), with how long the
//! rocks have been turning.

use std::sync::Arc;

use helio_voxel_data::{MAX_ENTRIES_BYTES, VoxelEditJournal};
use pulsar_class::replication::{Entries, Heads, MAX_PIECE, has_authority, is_shared_out};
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

/// The asteroid fields' edits, each piece with how long the rocks have been
/// turning. The first entry is that alone, so that it is told of a field
/// nobody dug in.
///
/// An edit of a rock does not say who made it, so all are one author's, and
/// the servers of a world in zones have no log of them.
pub mod rocks {
    use super::*;
    use crate::asteroids::field::Field;
    use crate::{AsteroidFieldComponent, RockEdit};

    const EDIT_BYTES: usize = 21;
    const HEAD_BYTES: usize = 8;
    const PIECE_EDITS: usize = 2000;
    const _: () = assert!(HEAD_BYTES + PIECE_EDITS * EDIT_BYTES <= MAX_PIECE);

    fn write(edit: &RockEdit, out: &mut Vec<u8>) {
        out.extend(edit.rock.to_le_bytes());
        for value in edit.centre.into_iter().chain([edit.radius]) {
            out.extend(value.to_le_bytes());
        }
        out.push(edit.material);
    }

    fn read(bytes: &[u8]) -> Option<RockEdit> {
        let bytes: &[u8; EDIT_BYTES] = bytes.try_into().ok()?;
        let (words, material) = bytes.as_chunks::<4>();
        let number = |n: usize| f32::from_le_bytes(words[n]);
        let edit = RockEdit {
            rock: u32::from_le_bytes(words[0]),
            centre: [number(1), number(2), number(3)],
            radius: number(4),
            material: material[0],
        };
        let numbers = edit.centre.into_iter().chain([edit.radius]);
        numbers.into_iter().all(f32::is_finite).then_some(edit)
    }

    /// Those whose rocks are there, for how long they turn.
    pub fn each(world: &World, log: &mut dyn FnMut(Entity)) {
        if is_shared_out(world) {
            return;
        }
        for (entity, _) in world.query::<&AsteroidFieldComponent>() {
            if age(world, entity).is_some() {
                log(entity);
            }
        }
    }

    /// Whose the edits are: a level that is loaded again has another field.
    fn author(entity: Entity) -> u32 {
        let bits = entity.bits();
        ((bits ^ (bits >> 32)) as u32).max(1)
    }

    fn age(world: &World, entity: Entity) -> Option<f64> {
        Field::of(world, entity)?.age()
    }

    fn edits(world: &World, entity: Entity) -> &[RockEdit] {
        let field = world.get::<AsteroidFieldComponent>(entity);
        field.map_or(&[], |field| &field.edits)
    }

    /// A player is told of all edits, those of the level too.
    pub fn base(_: &World, _: Entity) -> u64 {
        0
    }

    pub fn heads(world: &World, entity: Entity) -> Arc<Heads> {
        let count = edits(world, entity).len() as u32 + 1;
        Arc::new([(author(entity), count)].into_iter().collect())
    }

    pub fn since(world: &World, entity: Entity, from: &Heads, say: &mut dyn FnMut(Entries)) {
        let Some(age) = age(world, entity) else {
            return;
        };
        let known = from.of(author(entity));
        let mut tell = |first: u32, count: u32, edits: &[RockEdit]| {
            let mut bytes = age.to_le_bytes().to_vec();
            edits.iter().for_each(|edit| write(edit, &mut bytes));
            say(Entries {
                author: author(entity),
                first,
                count,
                bytes,
            });
        };
        if known == 0 {
            tell(1, 1, &[]);
        }
        let had = known.saturating_sub(1) as usize;
        let new = edits(world, entity).get(had..).unwrap_or_default();
        let mut first = had as u32 + 2;
        for piece in new.chunks(PIECE_EDITS) {
            tell(first, piece.len() as u32, piece);
            first += piece.len() as u32;
        }
    }

    /// The first entry takes all edits back, so it does not matter whether the
    /// log began again.
    pub fn hear(world: &mut World, entity: Entity, _: bool, all: &[Entries]) -> Result<(), String> {
        for entries in all {
            let (age, edits) = (entries.bytes.split_first_chunk()).ok_or("no edits of rocks")?;
            let age = f64::from_le_bytes(*age);
            let edits: Option<Vec<_>> = edits.chunks(EDIT_BYTES).map(read).collect();
            let edits = edits.ok_or("an edit of a rock that cannot be read")?;
            let mut component = world
                .get_mut::<AsteroidFieldComponent>(entity)
                .ok_or("the entity has no asteroid field")?;
            // The level may have brought some that are told again.
            let had = entries.first.saturating_sub(2) as usize;
            if had > component.edits.len() || !age.is_finite() {
                return Err("the edits before it are not here".into());
            }
            component.edits.truncate(had);
            component.edits.extend(edits);
            drop(component);
            Field::on(world, entity).turn_since(age);
        }
        Ok(())
    }

    pub fn digest(world: &World, entity: Entity) -> u64 {
        let mut bytes = Vec::new();
        let edits = edits(world, entity).iter();
        edits.for_each(|edit| write(edit, &mut bytes));
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        })
    }
}
