//! How long a test waits for a voxel world. Not in `common`, which the crate's own tests
//! include too.

use helio_pass_voxel_planet::chunks::{ChunkWorld, UpdateStats};
use std::time::{Duration, Instant};

/// How long a wait for a world goes on: while the world does something. How
/// many frames that is depends on the machine (a frame on a fast card is
/// short beside a plan on a busy processor), so frames are not counted.
pub struct Patience {
    started: Instant,
    /// When the world last did something.
    moved: Instant,
}

impl Patience {
    /// Without a plan, a chunk or a footprint made, evicted or shown, or a
    /// fade.
    const STALLED: Duration = Duration::from_secs(60);
    /// In all: a world that makes the same chunks again and again is busy
    /// without getting anywhere.
    const LONGEST: Duration = Duration::from_secs(600);

    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            started: now,
            moved: now,
        }
    }

    /// After a frame that did `stats`: fails when the wait is over.
    pub fn wait(&mut self, chunks: &ChunkWorld, stats: &UpdateStats) {
        let did = stats.generated_footprints
            + stats.cached_footprints
            + stats.blown_footprints
            + stats.generated_chunks
            + stats.evicted_chunks
            + stats.shown_chunks
            + stats.fading_nodes;
        if stats.planned || did > 0 {
            self.moved = Instant::now();
        }
        let (still, all) = (self.moved.elapsed(), self.started.elapsed());
        assert!(
            still < Self::STALLED && all < Self::LONGEST,
            "did not settle in {all:.0?}, nothing done for {still:.0?}: {}; {stats:?}",
            chunks.settle_report()
        );
    }
}
