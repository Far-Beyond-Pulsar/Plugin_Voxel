//! Digging in a multiplayer game. The server edits a terrain as a game alone
//! does ([`crate::world::append_edits`]); its journal is the log its players
//! are told of ([`terrain`]), and each builds the same world from it. What
//! falls off is found by the server alone, whose edits take it out of the
//! ground: every player lets the piece fall for themselves.
//!
//! An asteroid field's edits go the same way ([`rocks`]), with how long the
//! rocks have been turning.

use std::collections::HashMap;

use helio_voxel_data::{MAX_PIECE_BYTES, VoxelEditJournal};
use pulsar_class::replication::{MAX_PIECE, Told, has_authority};
use pulsar_scenedb::{Entity, World};

use crate::VoxelTerrainComponent;
use crate::world::change_edits;

const _: () = assert!(MAX_PIECE_BYTES <= MAX_PIECE);

/// Refuses an edit on a player's machine: the server makes them.
pub(crate) fn may_edit(world: &World) -> Result<(), String> {
    if has_authority(world) {
        return Ok(());
    }
    Err("only the server digs and builds in a multiplayer game: \
         do it in an event that runs on the server"
        .into())
}

/// What `told` is, which is a `T` of whoever asks.
fn remembered<T: Default + Send + Sync + 'static>(told: &mut Told) -> Option<&mut T> {
    told.get_or_insert_with(|| Box::new(T::default()))
        .downcast_mut()
}

/// The terrains' edits ([`VoxelEditJournal::pieces_since`]).
pub mod terrain {
    use super::*;

    /// What is new since `told`, which has the journals as the players have
    /// them. Copies share their edits.
    pub fn news(world: &World, told: &mut Told, say: &mut dyn FnMut(Entity, Vec<u8>)) {
        let Some(told) = remembered::<HashMap<Entity, VoxelEditJournal>>(told) else {
            return;
        };
        told.retain(|terrain, _| world.is_alive(*terrain));
        for (entity, terrain) in world.query::<&VoxelTerrainComponent>() {
            let before = told.get(&entity);
            if before == Some(&terrain.edits) {
                continue;
            }
            let pieces = terrain.edits.pieces_since(before);
            pieces.for_each(|piece| say(entity, piece));
            told.insert(entity, terrain.edits.clone());
        }
    }

    pub fn hear(world: &mut World, entity: Entity, piece: &[u8]) -> Result<(), String> {
        change_edits(world, entity, |journal| journal.take_piece(piece))
    }
}

/// The asteroid fields' edits: how many of them hold, how long the rocks have
/// been turning, and the edits after those.
pub mod rocks {
    use super::*;
    use crate::asteroids::field::Field;
    use crate::{AsteroidFieldComponent, RockEdit};

    const EDIT_BYTES: usize = 21;
    const HEAD_BYTES: usize = 4 + 8;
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

    pub fn news(world: &World, told: &mut Told, say: &mut dyn FnMut(Entity, Vec<u8>)) {
        let Some(told) = remembered::<HashMap<Entity, Vec<RockEdit>>>(told) else {
            return;
        };
        told.retain(|field, _| world.is_alive(*field));
        for (entity, component) in world.query::<&AsteroidFieldComponent>() {
            // Said once the rocks are there, for how long they turn.
            let Some(age) = Field::of(world, entity).and_then(|field| field.age()) else {
                continue;
            };
            let edits = &component.edits;
            let before = told.get(&entity);
            if before == Some(edits) {
                continue;
            }
            let before = before.map_or(&[][..], Vec::as_slice);
            let alike = before.iter().zip(edits).take_while(|(a, b)| a == b).count();
            let mut first = alike;
            loop {
                let last = edits.len().min(first + PIECE_EDITS);
                let mut piece = (first as u32).to_le_bytes().to_vec();
                piece.extend(age.to_le_bytes());
                (edits[first..last].iter()).for_each(|edit| write(edit, &mut piece));
                say(entity, piece);
                first = last;
                if first == edits.len() {
                    break;
                }
            }
            told.insert(entity, edits.clone());
        }
    }

    pub fn hear(world: &mut World, entity: Entity, piece: &[u8]) -> Result<(), String> {
        let (keep, rest) = piece.split_first_chunk().ok_or("no edits of rocks")?;
        let (age, edits) = rest.split_first_chunk().ok_or("no edits of rocks")?;
        let (keep, age) = (u32::from_le_bytes(*keep) as usize, f64::from_le_bytes(*age));
        let edits: Option<Vec<_>> = edits.chunks(EDIT_BYTES).map(read).collect();
        let edits = edits.ok_or("an edit of a rock that cannot be read")?;
        let mut component = world
            .get_mut::<AsteroidFieldComponent>(entity)
            .ok_or("the entity has no asteroid field")?;
        if keep > component.edits.len() || !age.is_finite() {
            return Err("the edits before it are not here".into());
        }
        component.edits.truncate(keep);
        component.edits.extend(edits);
        drop(component);
        Field::on(world, entity).turn_since(age);
        Ok(())
    }
}
