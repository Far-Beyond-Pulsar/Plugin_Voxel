//! The threads that make terrain regions ([`crate::terrain::TerrainRegions`])
//! off the frame, one set for every world of the process.
//!
//! A pool says every frame which regions it waits for, the ones it needs
//! first before the others ([`Wanted::ask`]). A thread that becomes free takes
//! the first of the latest frame's: after a fast flight the ground in view is
//! made before what was passed on the way, and what nobody has asked for in
//! [`KEEP`] frames is not made at all. Pools take turns.
//!
//! They are not rayon's: ground is not generated before its regions are
//! made, and jobs spawned on rayon's pool wait until its workers are done
//! with what they do, so a long bake anywhere in the program would hold up
//! every terrain. The other way around, a frame's own parallel work does not
//! wait behind a queue of regions, and the threads stand back for it
//! ([`helio_tasks::let_others_go_first`]).
use crate::terrain::Regions;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};

/// Frames a region stays wanted without being asked for again: who waits for
/// one asks every frame, and a frame that asks for less (its plan is being
/// made) does not cost the regions of the one before.
const KEEP: u64 = 30;

/// Regions made: their keys and words.
pub(crate) type Made = Vec<([u32; 2], Vec<u32>)>;

/// What one pool waits for.
struct Queue {
    id: u64,
    source: Regions,
    /// Words of the pool's region (the source's, padded).
    words: usize,
    /// The frames that asked.
    frame: u64,
    /// Asked for and not begun: the frame that asked last, and how many it
    /// asked for before.
    waiting: FxHashMap<[u32; 2], (u64, Reverse<u32>)>,
    making: FxHashSet<[u32; 2]>,
    made: Made,
}

impl Queue {
    fn ask(&mut self, keys: impl Iterator<Item = [u32; 2]>) {
        self.frame += 1;
        let frame = self.frame;
        for (key, before) in keys.zip(0..) {
            // Asked for twice in a frame: the first counts.
            let asked = self.waiting.get(&key).is_some_and(|w| w.0 == frame);
            if !asked && !self.making.contains(&key) {
                self.waiting.insert(key, (frame, Reverse(before)));
            }
        }
        self.waiting.retain(|_, asked| asked.0 + KEEP > frame);
    }

    fn next(&mut self) -> Option<[u32; 2]> {
        let key = *self.waiting.iter().max_by_key(|(_, asked)| **asked)?.0;
        self.waiting.remove(&key);
        self.making.insert(key);
        Some(key)
    }
}

#[derive(Default)]
struct Queues {
    all: Vec<Queue>,
    ids: u64,
    /// Whose turn it is.
    turn: usize,
}

struct Job {
    queue: u64,
    source: Regions,
    key: [u32; 2],
    words: usize,
}

impl Queues {
    fn of(&mut self, id: u64) -> Option<&mut Queue> {
        self.all.iter_mut().find(|q| q.id == id)
    }

    fn next(&mut self) -> Option<Job> {
        let pools = self.all.len();
        for _ in 0..pools {
            self.turn = (self.turn + 1) % pools;
            let queue = &mut self.all[self.turn];
            if let Some(key) = queue.next() {
                return Some(Job {
                    queue: queue.id,
                    source: queue.source.clone(),
                    key,
                    words: queue.words,
                });
            }
        }
        None
    }
}

#[derive(Default)]
struct Makers {
    queues: Mutex<Queues>,
    asked: Condvar,
}

static MAKERS: LazyLock<Makers> = LazyLock::new(|| {
    spawn();
    Makers::default()
});

impl Makers {
    fn queues(&self) -> MutexGuard<'_, Queues> {
        self.queues.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn job(&self) -> Job {
        let mut queues = self.queues();
        loop {
            if let Some(job) = queues.next() {
                return job;
            }
            queues = self
                .asked
                .wait(queues)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// The regions one pool waits for. Dropped, none of them is made any more.
pub(crate) struct Wanted {
    id: u64,
}

impl Wanted {
    /// For a pool of `source`'s regions, `words` words each.
    pub(crate) fn new(source: Regions, words: usize) -> Self {
        let mut queues = MAKERS.queues();
        queues.ids += 1;
        let id = queues.ids;
        queues.all.push(Queue {
            id,
            source,
            words,
            frame: 0,
            waiting: FxHashMap::default(),
            making: FxHashSet::default(),
            made: Vec::new(),
        });
        Self { id }
    }

    /// What this frame waits for, the first first.
    pub(crate) fn ask(&self, keys: impl Iterator<Item = [u32; 2]>) {
        let waiting = {
            let mut queues = MAKERS.queues();
            let queue = queues.of(self.id).expect("a pool's queue");
            queue.ask(keys);
            !queue.waiting.is_empty()
        };
        if waiting {
            MAKERS.asked.notify_all();
        }
    }

    /// What was made since the last call.
    pub(crate) fn made(&self) -> Made {
        let mut queues = MAKERS.queues();
        let queue = queues.of(self.id).expect("a pool's queue");
        std::mem::take(&mut queue.made)
    }
}

impl Drop for Wanted {
    fn drop(&mut self) {
        MAKERS.queues().all.retain(|q| q.id != self.id);
    }
}

fn spawn() {
    for n in 0..helio_tasks::parallelism().max(1) {
        helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new(
                format!("Voxel terrain regions {n}"),
                format!("voxel-regions-{n}"),
            )
            .owner("voxel")
            .role(helio_tasks::Role::Compute)
            .pool("voxel-regions"),
            |ctx| {
                helio_tasks::let_others_go_first();
                loop {
                    let job = ctx.wait(|| MAKERS.job());
                    let mut words = vec![0u32; job.words];
                    let source = &job.source.0;
                    source.region(job.key, &mut words[..source.words()]);
                    // Its pool may be gone.
                    if let Some(queue) = MAKERS.queues().of(job.queue) {
                        queue.making.remove(&job.key);
                        queue.made.push((job.key, words));
                    }
                }
            },
        )
        .expect("spawn a voxel region maker");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    struct Ramp;

    impl crate::terrain::TerrainRegions for Ramp {
        fn words(&self) -> usize {
            3
        }
        fn identity(&self) -> u64 {
            0
        }
        fn keys(
            &self,
            _: &crate::grid::Grid,
            _: u8,
            _: u32,
            _: [i32; 2],
            _: [i32; 2],
            _: &mut Vec<[u32; 2]>,
        ) {
        }
        fn region(&self, key: [u32; 2], out: &mut [u32]) {
            for (n, word) in out.iter_mut().enumerate() {
                *word = key[0] + n as u32;
            }
        }
    }

    /// Every worker of rayon's pool is held by work that does not end: the
    /// regions are made all the same.
    #[test]
    fn regions_do_not_wait_for_other_work() {
        let (held, holding) = mpsc::channel();
        let gate = Arc::new(Mutex::new(()));
        let closed = gate.lock().unwrap();
        for _ in 0..rayon::current_num_threads() {
            let (gate, held) = (gate.clone(), held.clone());
            rayon::spawn(move || {
                held.send(()).unwrap();
                drop(gate.lock());
            });
        }
        for _ in 0..rayon::current_num_threads() {
            holding.recv().unwrap();
        }
        let wanted = Wanted::new(Regions(Arc::new(Ramp)), 4);
        wanted.ask((0..100).map(|key| [key, 0]));
        let started = Instant::now();
        let mut made = Vec::new();
        while made.len() < 100 {
            assert!(started.elapsed() < Duration::from_secs(30), "still waiting");
            std::thread::sleep(Duration::from_millis(1));
            made.extend(wanted.made());
        }
        drop(closed);
        made.sort_unstable();
        for (key, (at, words)) in made.into_iter().enumerate() {
            let key = key as u32;
            assert_eq!((at, words), ([key, 0], vec![key, key + 1, key + 2, 0]));
        }
    }

    fn queue(id: u64) -> Queue {
        Queue {
            id,
            source: Regions(Arc::new(Ramp)),
            words: 4,
            frame: 0,
            waiting: FxHashMap::default(),
            making: FxHashSet::default(),
            made: Vec::new(),
        }
    }

    fn keys(keys: std::ops::Range<u32>) -> impl Iterator<Item = [u32; 2]> {
        keys.map(|key| [key, 0])
    }

    /// After a flight from one place to another, what is asked for there is
    /// made first and in its order, then what is left of the first place; and
    /// that not at all once nobody has asked for it a while.
    #[test]
    fn the_latest_frame_goes_first_and_places_left_are_dropped() {
        let mut queue = queue(1);
        queue.ask(keys(0..4));
        assert_eq!(queue.next(), Some([0, 0]));
        // 0 is being made: not again.
        queue.ask([[9, 0], [8, 0], [9, 0], [0, 0], [2, 0]].into_iter());
        let order: Vec<_> = std::iter::from_fn(|| queue.next()).collect();
        assert_eq!(order, [[9, 0], [8, 0], [2, 0], [1, 0], [3, 0]]);

        queue.ask(keys(20..24));
        for _ in 1..KEEP {
            queue.ask(keys(20..21));
        }
        assert_eq!(queue.waiting.len(), 4);
        queue.ask(keys(20..21));
        assert_eq!(queue.next(), Some([20, 0]));
        assert_eq!(queue.next(), None);
    }

    /// Several worlds share the threads: none waits for another's queue.
    #[test]
    fn pools_take_turns() {
        let mut queues = Queues::default();
        queues.all.extend([queue(1), queue(2), queue(3)]);
        queues.all[0].ask(keys(0..100));
        queues.all[2].ask(keys(0..2));
        let turns: Vec<u64> = std::iter::from_fn(|| queues.next())
            .take(6)
            .map(|job| job.queue)
            .collect();
        assert_eq!(turns, [3, 1, 3, 1, 1, 1]);
    }
}
