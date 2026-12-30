//! Says when the volumes' coarsest chunks alone fill the chunk budget.

use std::time::{Duration, Instant};

/// How long that has to last before it is said: a world that just came counts
/// more chunks for its roots until they are measured.
const LASTING: Duration = Duration::from_secs(20);

/// Since when the volumes' roots take more chunks than the budget, and
/// whether it was said. A volume's roots are drawn however small or far it
/// is, and whatever the budget: with no room beside them no ground is
/// refined, near the eye neither.
#[derive(Default)]
pub(super) struct RootsOver {
    since: Option<Instant>,
    said: bool,
}

impl RootsOver {
    /// Logs a warning, once each time the `roots` chunks have passed the
    /// `budget` for long.
    pub fn check(&mut self, roots: usize, budget: usize, now: Instant) {
        if self.is_due(roots > budget, now) {
            log::warn!(
                "VOXEL warning: the coarsest chunks of the voxel worlds here ({roots}) are more than \
                 `voxels.memory_mb` has room for ({budget}): the ground stays coarse, near the eye too"
            );
        }
    }

    fn is_due(&mut self, over: bool, now: Instant) -> bool {
        if !over {
            *self = Self::default();
            return false;
        }
        let since = *self.since.get_or_insert(now);
        let due = !self.said && now.saturating_duration_since(since) >= LASTING;
        self.said |= due;
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Said once when it lasts: not while a world comes, and again after
    /// there was room.
    #[test]
    fn it_is_said_once_when_it_lasts() {
        let mut over = RootsOver::default();
        let start = Instant::now();
        assert!(!over.is_due(true, start));
        assert!(!over.is_due(true, start + LASTING / 2));
        assert!(!over.is_due(false, start + LASTING));
        let again = start + LASTING * 2;
        assert!(!over.is_due(true, again));
        assert!(over.is_due(true, again + LASTING));
        assert!(!over.is_due(true, again + LASTING * 2));
    }
}
