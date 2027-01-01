//! A level's edit file: a terrain's edits as binary records in a file beside
//! the level, only ever appended to.
//!
//! The file is a header (a magic word and the fingerprint of the grid the
//! edits are on) and records of [`RECORD_BYTES`]. A record says where in the
//! list of edits it goes: one at the list's end extends it, one before the
//! end takes the list back to there first (an undo, then other edits). What
//! a file held at any time is therefore still in it, and a level names the
//! state it means by its length and hash ([`Filed`]): a save that wrote the
//! file and not the level, or a level that is older than its file, reads
//! the edits it had.
//!
//! A record carries a checksum. One that does not hold (a torn write) is
//! passed over, and the list goes on at the next that fits.

use crate::brush::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};
use crate::journal::edit_hash;

/// The file name's extension.
pub const EXTENSION: &str = "voxeledits";
/// Bytes of a record.
pub const RECORD_BYTES: usize = 56;
const MAGIC: [u8; 8] = *b"PVEDITS1";
const HEADER_BYTES: usize = 16;

/// The first `edits` edits of a journal, whose hash is `hash`, are in
/// `file` (relative to the project).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Filed {
    /// Saved as `asset`, so packaging a level takes the file with it.
    #[serde(rename = "asset")]
    pub file: String,
    pub edits: usize,
    pub hash: u64,
}

/// `edit` as the record of place `at` in its list, little-endian: shape,
/// operation, material, centre, radius, height, place, checksum. A tilted
/// cube's height is 32 bits, and its turn takes the other 32.
pub fn encode(at: u32, edit: &VoxelBrushEdit) -> [u8; RECORD_BYTES] {
    let mut out = [0u8; RECORD_BYTES];
    out[0] = 1;
    out[1] = match edit.shape {
        VoxelBrushShape::Sphere => 0,
        VoxelBrushShape::Cube => 1,
        VoxelBrushShape::Tilted { .. } => 2,
    };
    out[2] = edit.op as u8;
    out[4..8].copy_from_slice(&edit.material.to_le_bytes());
    for (axis, v) in edit.center.iter().enumerate() {
        out[8 + axis * 8..16 + axis * 8].copy_from_slice(&v.to_le_bytes());
    }
    out[32..40].copy_from_slice(&edit.radius.to_le_bytes());
    if let VoxelBrushShape::Tilted { up } = edit.shape {
        out[40..44].copy_from_slice(&(edit.height as f32).to_le_bytes());
        out[44..46].copy_from_slice(&up[0].to_le_bytes());
        out[46..48].copy_from_slice(&up[1].to_le_bytes());
    } else {
        out[40..48].copy_from_slice(&edit.height.to_le_bytes());
    }
    out[48..52].copy_from_slice(&at.to_le_bytes());
    let sum = checksum(&out[..52]);
    out[52..].copy_from_slice(&sum.to_le_bytes());
    out
}

/// The place and edit of a record, if it is one.
pub fn decode(record: &[u8]) -> Option<(u32, VoxelBrushEdit)> {
    if record.len() != RECORD_BYTES || record[0] != 1 {
        return None;
    }
    let u32_at = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
    let f64_at = |at: usize| f64::from_le_bytes(record[at..at + 8].try_into().unwrap());
    if u32_at(52) != checksum(&record[..52]) {
        return None;
    }
    let edit = VoxelBrushEdit {
        center: [f64_at(8), f64_at(16), f64_at(24)],
        radius: f64_at(32),
        shape: match record[1] {
            0 => VoxelBrushShape::Sphere,
            1 => VoxelBrushShape::Cube,
            2 => VoxelBrushShape::Tilted {
                up: [44, 46].map(|at| i16::from_le_bytes([record[at], record[at + 1]])),
            },
            _ => return None,
        },
        op: match record[2] {
            0 => VoxelBrushOp::Remove,
            1 => VoxelBrushOp::Add,
            2 => VoxelBrushOp::Paint,
            3 => VoxelBrushOp::Fell,
            _ => return None,
        },
        material: u32_at(4),
        height: if record[1] == 2 {
            f64::from(f32::from_le_bytes(record[40..44].try_into().unwrap()))
        } else {
            f64_at(40)
        },
    };
    edit.validate().ok()?;
    Some((u32_at(48), edit))
}

fn checksum(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c_9dc5u32, |h, b| {
        (h ^ u32::from(*b)).wrapping_mul(0x0100_0193)
    })
}

/// The edits of a file and the journal hash after each.
pub(crate) type Read = Vec<(VoxelBrushEdit, u64)>;

/// Walk `bytes`' records as the list they make, until `done` says so after
/// one (the list as it was then) or they end.
fn walk(bytes: &[u8], grid: u64, mut done: impl FnMut(&Read) -> bool) -> Result<Read, String> {
    let header = bytes.get(..HEADER_BYTES).ok_or("not an edit file")?;
    if header[..8] != MAGIC {
        return Err("not an edit file".into());
    }
    if header[8..] != grid.to_le_bytes() {
        return Err("the file's edits are on another size of terrain".into());
    }
    let mut list = Read::new();
    for record in bytes[HEADER_BYTES..].chunks_exact(RECORD_BYTES) {
        let Some((at, edit)) = decode(record).filter(|(at, _)| *at as usize <= list.len()) else {
            continue;
        };
        list.truncate(at as usize);
        let seed = list.last().map_or(0, |(_, hash)| *hash);
        list.push((edit, edit_hash(seed, &edit)));
        if done(&list) {
            break;
        }
    }
    Ok(list)
}

/// The edits `filed` names, from its file's `bytes`.
pub(crate) fn read(bytes: &[u8], grid: u64, filed: &Filed) -> Result<Read, String> {
    if filed.edits == 0 {
        return Ok(Read::new());
    }
    let is = |list: &Read| {
        list.len() == filed.edits && list.last().is_some_and(|(_, hash)| *hash == filed.hash)
    };
    let list = walk(bytes, grid, is)?;
    if is(&list) {
        Ok(list)
    } else {
        Err(format!(
            "{} does not hold the level's {} edits",
            filed.file, filed.edits
        ))
    }
}

/// What to append to a file of `bytes` (none yet: `None`) so that it holds
/// `edits`: a header if it is new, a torn record's missing bytes, and the
/// records past those it ends with that are the same.
pub(crate) fn append<'a>(
    bytes: Option<&[u8]>,
    grid: u64,
    edits: impl Iterator<Item = (&'a VoxelBrushEdit, u64)> + Clone,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let held = match bytes {
        Some(bytes) => {
            let torn = (bytes.len() - HEADER_BYTES.min(bytes.len())) % RECORD_BYTES;
            if torn != 0 {
                out.resize(RECORD_BYTES - torn, 0);
            }
            walk(bytes, grid, |_| false)?
        }
        None => {
            out.extend(MAGIC);
            out.extend(grid.to_le_bytes());
            Read::new()
        }
    };
    let same = held
        .iter()
        .zip(edits.clone())
        .take_while(|((_, a), (_, b))| a == b)
        .count();
    for (at, (edit, _)) in edits.enumerate().skip(same) {
        out.extend(encode(at as u32, edit));
    }
    Ok(out)
}

/// A file holding the lists `states` name and nothing else, made from the
/// `bytes` of one that holds them among others: the same format, ending with
/// the last state's list. Errors when `bytes` do not hold one of them.
pub fn compacted(bytes: &[u8], states: &[Filed]) -> Result<Vec<u8>, String> {
    let grid = bytes
        .get(8..HEADER_BYTES)
        .ok_or("not an edit file")?
        .try_into()
        .map(u64::from_le_bytes)
        .expect("eight bytes");
    let mut out = Vec::new();
    for state in states {
        let list = read(bytes, grid, state)?;
        let edits = list.iter().map(|(edit, hash)| (edit, *hash));
        let held = (!out.is_empty()).then_some(out.as_slice());
        let more = append(held, grid, edits)?;
        out.extend(more);
    }
    Ok(out)
}

#[cfg(test)]
mod compaction_tests {
    use super::*;

    fn edit(x: f64) -> VoxelBrushEdit {
        VoxelBrushEdit {
            center: [x, 0.0, 0.0],
            radius: 1.0,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        }
    }

    /// The edits at `x`, as a file holds them and as a level names them.
    fn list(x: &[f64]) -> (Vec<(VoxelBrushEdit, u64)>, Filed) {
        let mut hash = 0;
        let list: Vec<_> = x
            .iter()
            .map(|&x| {
                hash = edit_hash(hash, &edit(x));
                (edit(x), hash)
            })
            .collect();
        let filed = Filed {
            file: "a.voxeledits".into(),
            edits: list.len(),
            hash,
        };
        (list, filed)
    }

    fn write(bytes: &mut Vec<u8>, x: &[f64]) -> Filed {
        let (edits, filed) = list(x);
        let held = (!bytes.is_empty()).then_some(bytes.as_slice());
        let more = append(held, 7, edits.iter().map(|(e, h)| (e, *h))).unwrap();
        bytes.extend(more);
        filed
    }

    #[test]
    fn a_compacted_file_holds_the_named_lists_and_drops_the_rest() {
        let mut bytes = Vec::new();
        let old = write(&mut bytes, &[1.0, 2.0, 3.0]);
        let undone = write(&mut bytes, &[1.0, 4.0, 5.0, 6.0]);
        let now = write(&mut bytes, &[1.0, 7.0]);
        bytes.extend([1, 2, 3]);

        let small = compacted(&bytes, std::slice::from_ref(&now)).unwrap();
        assert_eq!(small.len(), HEADER_BYTES + 2 * RECORD_BYTES);
        assert_eq!(read(&small, 7, &now).unwrap(), list(&[1.0, 7.0]).0);
        assert!(read(&small, 7, &undone).is_err());

        let both = compacted(&bytes, &[old.clone(), now.clone()]).unwrap();
        assert!(both.len() < bytes.len());
        assert_eq!(read(&both, 7, &old).unwrap().len(), 3);
        assert_eq!(read(&both, 7, &now).unwrap().len(), 2);
        // The next save goes on from the last state.
        let mut after = small.clone();
        let next = write(&mut after, &[1.0, 7.0, 8.0]);
        assert_eq!(after.len(), small.len() + RECORD_BYTES);
        assert_eq!(read(&after, 7, &next).unwrap().len(), 3);
    }

    #[test]
    fn a_list_the_file_does_not_hold_stops_the_compaction() {
        let mut bytes = Vec::new();
        write(&mut bytes, &[1.0]);
        assert!(compacted(&bytes, &[list(&[9.0]).1]).is_err());
        assert!(compacted(b"short", &[]).is_err());
    }
}

#[cfg(test)]
mod tilted_tests {
    use super::*;

    #[test]
    fn a_turned_cube_is_read_back_as_it_was_written() {
        let edit = VoxelBrushEdit {
            center: [1.5, -2.0, 6_371_000.25],
            radius: 3.0,
            shape: VoxelBrushShape::Tilted {
                up: [-32767, 12345],
            },
            op: VoxelBrushOp::Add,
            material: 7,
            height: 0.5,
        };
        assert_eq!(decode(&encode(4, &edit)), Some((4, edit)));
        let level = VoxelBrushEdit {
            shape: VoxelBrushShape::Cube,
            height: 0.1,
            ..edit
        };
        assert_eq!(decode(&encode(5, &level)), Some((5, level)));
        assert_ne!(edit_hash(0, &edit), edit_hash(0, &level));
    }
}

#[cfg(test)]
mod damaged_records {
    use super::*;

    #[test]
    fn a_damaged_record_is_refused_not_crashed_on() {
        pulsar_fuzz::survives(&pulsar_fuzz::bytes(&[7; RECORD_BYTES], 2000), |record| {
            let _ = decode(record);
        });
    }
}
