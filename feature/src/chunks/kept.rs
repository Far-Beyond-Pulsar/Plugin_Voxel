use super::{NodeKey, Quarters, Ranges};

/// Kept chunks' bytes (`KeptChunks::to_bytes`): magic, and the pack format
/// (bump with `pack_main`'s layout).
const KEPT_MAGIC: [u8; 4] = *b"HVPK";
pub(super) const KEPT_FORMAT: u16 = 2;

/// An edited chunk kept across eviction: its packed tree (`pack_main`; none:
/// it is empty), its job result's flags, its footprint's measurement, the
/// frame it was last restored or kept.
pub(super) struct Kept {
    pub(super) pack: std::sync::Arc<[u32]>,
    pub(super) flags: i32,
    pub(super) measured: Option<Quarters>,
    pub(super) used: u64,
}

/// Kept chunks out of a world ([`super::ChunkWorld::kept_chunks`]) for the edits
/// that made them: what a save stores ([`Self::to_bytes`]) and a new world
/// for those edits restores ([`super::ChunkWorld::load_kept`]).
#[derive(Clone, Debug)]
pub struct KeptChunks {
    /// Of the generation shaders, terrain and world (`ChunkWorld`'s).
    pub(super) fingerprint: u64,
    /// The history's length and hash.
    pub(super) history: (u64, u64),
    /// Each node, its result flags, its footprint's measurement and its
    /// pack, in node order.
    pub(super) chunks: Vec<(NodeKey, i32, Option<Quarters>, std::sync::Arc<[u32]>)>,
}

impl KeptChunks {
    /// Chunks held.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// As bytes: a header (magic, format, fingerprint, the history's length
    /// and hash, the chunk count), then each chunk (node, result flags, its
    /// pack's length; its footprint's measured quarters: a byte of those
    /// present, bit 4 for any, then 16 words; its pack's words) deflated,
    /// then a checksum of it all.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&KEPT_MAGIC);
        out.extend_from_slice(&KEPT_FORMAT.to_le_bytes());
        for v in [
            self.fingerprint,
            self.history.0,
            self.history.1,
            self.chunks.len() as u64,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let mut body = Vec::new();
        for (key, flags, measured, pack) in &self.chunks {
            body.push(key.face);
            body.push(key.level as u8);
            for v in [key.cx, key.cy, key.cz, *flags, pack.len() as i32] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let quarters = measured.unwrap_or_default();
            body.push(
                quarters
                    .iter()
                    .enumerate()
                    .fold(u8::from(measured.is_some()) << 4, |m, (q, r)| {
                        m | (u8::from(r.is_some()) << q)
                    }),
            );
            for r in quarters {
                let r = r.unwrap_or(Ranges {
                    volume: (0, 0),
                    surface: (0, 0),
                });
                for v in [r.volume.0, r.volume.1, r.surface.0, r.surface.1] {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
            body.extend_from_slice(bytemuck::cast_slice(pack));
        }
        out.extend_from_slice(&miniz_oxide::deflate::compress_to_vec(&body, 6));
        let sum = crate::record::fnv64(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// From [`Self::to_bytes`]; refused when they are not kept chunks of
    /// this pack format, or damaged.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 46 || bytes[..4] != KEPT_MAGIC {
            return Err("not kept chunks".into());
        }
        let (body, sum) = bytes.split_at(bytes.len() - 8);
        if crate::record::fnv64(body) != u64::from_le_bytes(sum.try_into().unwrap()) {
            return Err("kept chunks: checksum".into());
        }
        let format = u16::from_le_bytes(body[4..6].try_into().unwrap());
        if format != KEPT_FORMAT {
            return Err(format!("kept chunks of pack format {format}"));
        }
        let u64_at = |n: usize| u64::from_le_bytes(body[6 + 8 * n..14 + 8 * n].try_into().unwrap());
        let (fingerprint, history, count) = (u64_at(0), (u64_at(1), u64_at(2)), u64_at(3));
        let body = miniz_oxide::inflate::decompress_to_vec(&body[38..])
            .map_err(|e| format!("kept chunks: {e:?}"))?;
        let mut at = 0;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let out = body.get(at..at + n).ok_or("kept chunks: cut short")?;
            at += n;
            Ok(out)
        };
        let mut chunks = Vec::with_capacity(count.min(1 << 20) as usize);
        for _ in 0..count {
            let head = take(22)?;
            let i32_at =
                |n: usize| i32::from_le_bytes(head[2 + 4 * n..6 + 4 * n].try_into().unwrap());
            let key = NodeKey {
                volume: 0,
                face: head[0],
                level: u32::from(head[1]),
                cx: i32_at(0),
                cy: i32_at(1),
                cz: i32_at(2),
            };
            let (flags, len) = (i32_at(3), i32_at(4).max(0) as usize);
            let present = take(1)?[0];
            let words = take(64)?;
            let word = |n: usize| i32::from_le_bytes(words[4 * n..4 * n + 4].try_into().unwrap());
            let quarters: Quarters = std::array::from_fn(|q| {
                (present >> q & 1 != 0).then(|| Ranges {
                    volume: (word(4 * q), word(4 * q + 1)),
                    surface: (word(4 * q + 2), word(4 * q + 3)),
                })
            });
            let measured = (present & 16 != 0).then_some(quarters);
            let pack: std::sync::Arc<[u32]> = take(len * 4)?
                .chunks(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            chunks.push((key, flags, measured, pack));
        }
        if at != body.len() {
            return Err("kept chunks: trailing data".into());
        }
        Ok(Self {
            fingerprint,
            history,
            chunks,
        })
    }
}

/// A frame's packs on their way back: each node's slot in the directory
/// and its result flags.
pub(super) struct PackReadback {
    pub(super) buffer: helio_core::gpu_cache::PooledBuffer,
    pub(super) ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Each node, its result flags, its footprint's measurement, and its
    /// serial when packed resident.
    pub(super) nodes: Vec<(NodeKey, i32, Option<Quarters>, Option<u64>)>,
}
