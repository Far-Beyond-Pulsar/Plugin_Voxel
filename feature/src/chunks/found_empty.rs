//! Nodes generated and found to hold nothing, until a plan knows it.

use super::NodeKey;
use rustc_hash::FxHashSet;

/// The nodes a volume generated and found empty: no chunk is held for them,
/// so to a plan made before they were found they still look missing. The
/// planner is told by an event, whose plan comes a job or two later; until
/// then these are not generated again.
#[derive(Default)]
pub(super) struct FoundEmpty {
    /// Found since the last job was given to the planner.
    untold: FxHashSet<NodeKey>,
    /// Told in the job under way, whose plan is still to come.
    told: FxHashSet<NodeKey>,
}

impl FoundEmpty {
    pub fn insert(&mut self, key: NodeKey) {
        self.untold.insert(key);
    }

    pub fn contains(&self, key: &NodeKey) -> bool {
        self.untold.contains(key) || self.told.contains(key)
    }

    /// The planner was given a job with all of them.
    pub fn job_sent(&mut self) {
        self.told.extend(self.untold.drain());
    }

    /// The plan of the job under way came: it knows those told in it.
    pub fn plan_came(&mut self) {
        self.told.clear();
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node is known until the plan that was told of it comes, not only
    /// until the next one: that may have been under way when it was found.
    #[test]
    fn a_node_is_known_until_the_plan_told_of_it_comes() {
        let [early, late] = [1, 2].map(|cz| NodeKey {
            volume: 0,
            face: 0,
            level: 3,
            cx: 5,
            cy: 6,
            cz,
        });
        let mut empty = FoundEmpty::default();
        empty.insert(early);
        empty.job_sent();
        empty.insert(late);
        assert!(empty.contains(&early) && empty.contains(&late));
        empty.plan_came();
        assert!(!empty.contains(&early) && empty.contains(&late));
        empty.job_sent();
        assert!(empty.contains(&late));
        empty.plan_came();
        assert!(!empty.contains(&late));
    }
}
