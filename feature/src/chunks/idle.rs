//! How long something the GPU keeps has gone unused.

use std::time::{Duration, Instant};

/// Measures how long a pool has gone unused, in time: a count of frames is
/// minutes on a card short of memory, whose frames are long just because of
/// what such pools hold. Asked once an update at most; an update that finds
/// the pool used starts it over, so one long frame between two uses counts
/// for nothing.
pub(super) struct IdleTimer {
    /// The frame of the last use it was told of, and when it was told.
    used: u64,
    since: Instant,
}

impl IdleTimer {
    pub fn new(now: Instant) -> Self {
        Self {
            used: 0,
            since: now,
        }
    }

    /// How long the pool, last used in frame `used`, has gone unused at `now`.
    pub fn idle_for(&mut self, used: u64, now: Instant) -> Duration {
        if used != self.used {
            (self.used, self.since) = (used, now);
        }
        now.saturating_duration_since(self.since)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idleness_is_time_since_the_last_use_was_seen() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut timer = IdleTimer::new(start);
        assert_eq!(timer.idle_for(0, at(2)), Duration::from_secs(2));
        // Used in frame 7, whose next one came ten seconds later.
        assert_eq!(timer.idle_for(7, at(12)), Duration::ZERO);
        // However many or few frames pass meanwhile.
        assert_eq!(timer.idle_for(7, at(15)), Duration::from_secs(3));
        assert_eq!(timer.idle_for(8, at(15)), Duration::ZERO);
    }
}
