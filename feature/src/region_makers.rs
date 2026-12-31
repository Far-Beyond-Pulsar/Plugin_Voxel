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
//! wait behind a queue of regions, and most of the threads stand back for it
//! ([`helio_tasks::let_others_go_first`]). Not all: the view waits for these
//! regions, and on a processor that is full with other work a thread that
//! stands back gets almost no turn. A share of them ([`steady`]) keeps the
//! usual priority, and takes over what one that stands back has held for
//! [`LATE`] frames.
use crate::terrain::Regions;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError, TryLockError};

/// Frames a region stays wanted without being asked for again: who waits for
/// one asks every frame, and a frame that asks for less (its plan is being
/// made) does not cost the regions of the one before.
const KEEP: u64 = 30;

/// Frames after which a region still being made by a thread that stands back
/// is made again by one that does not: making one takes far less, unless its
/// thread gets no turn.
const LATE: u64 = 8;

/// Regions made: their keys and words.
pub(crate) type Made = Vec<([u32; 2], Vec<u32>)>;

/// What one pool waits for.
///
/// The frames' asks are kept whole and in order, and looked at only by the
/// thread that takes the next: a frame hands its own over without a look at
/// each key, and nobody holds the lock for long, for a frame must not wait
/// until a thread that stands back for others has run.
struct Queue {
    id: u64,
    source: Regions,
    /// Words of the pool's region (the source's, padded).
    words: usize,
    /// The frames that asked.
    frame: u64,
    /// What each frame asked for and is not begun, the latest last.
    asks: VecDeque<Ask>,
    /// Begun: the frame it was.
    begun: FxHashMap<[u32; 2], u64>,
    making: FxHashMap<[u32; 2], Holder>,
    /// Those whose making panicked: not made again.
    lost: FxHashSet<[u32; 2]>,
    made: Made,
}

/// Who makes a region.
#[derive(Clone, Copy)]
struct Holder {
    /// The frame it was begun in.
    since: u64,
    stands_back: bool,
}

/// One frame's.
struct Ask {
    frame: u64,
    keys: std::vec::IntoIter<[u32; 2]>,
}

impl Queue {
    fn new(id: u64, source: Regions, words: usize) -> Self {
        Self {
            id,
            source,
            words,
            frame: 0,
            asks: VecDeque::new(),
            begun: FxHashMap::default(),
            making: FxHashMap::default(),
            lost: FxHashSet::default(),
            made: Vec::new(),
        }
    }

    /// A frame asks for `keys`: the asks too old to keep.
    fn ask(&mut self, keys: Vec<[u32; 2]>) -> impl Drop {
        self.frame += 1;
        let frame = self.frame;
        if !keys.is_empty() {
            let keys = keys.into_iter();
            self.asks.push_back(Ask { frame, keys });
        }
        let old = self.asks.partition_point(|a| a.frame + KEEP <= frame);
        self.begun.retain(|_, begun| *begun + KEEP > frame);
        self.asks.drain(..old).collect::<Vec<_>>()
    }

    /// The next region for a thread that `stands_back` or does not.
    fn next(&mut self, stands_back: bool) -> Option<[u32; 2]> {
        let frame = self.frame;
        while let Some(ask) = self.asks.back_mut() {
            // (One begun since that frame, for a later one or for its own.)
            let key = ask.keys.find(|k| match self.making.get(k) {
                _ if self.lost.contains(k) => false,
                None => self.begun.get(k).is_none_or(|&b| b < ask.frame),
                Some(by) => !stands_back && by.stands_back && by.since + LATE <= frame,
            });
            if let Some(key) = key {
                self.begun.insert(key, frame);
                self.making.insert(
                    key,
                    Holder {
                        since: frame,
                        stands_back,
                    },
                );
                return Some(key);
            }
            self.asks.pop_back();
        }
        None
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

    fn next(&mut self, stands_back: bool) -> Option<Job> {
        let pools = self.all.len();
        for _ in 0..pools {
            self.turn = (self.turn + 1) % pools;
            let queue = &mut self.all[self.turn];
            if let Some(key) = queue.next(stands_back) {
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

    /// For a frame: `None` while a maker has them. One that stands back for
    /// others may not run for seconds on a full processor, and what it holds
    /// then would hold up the frame.
    fn queues_at_once(&self) -> Option<MutexGuard<'_, Queues>> {
        match self.queues.try_lock() {
            Ok(queues) => Some(queues),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn job(&self, stands_back: bool) -> Job {
        let mut queues = self.queues();
        loop {
            if let Some(job) = queues.next(stands_back) {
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
        queues.all.push(Queue::new(id, source, words));
        Self { id }
    }

    /// What this frame waits for, the first first. Never waits for a maker:
    /// the next frame asks again.
    pub(crate) fn ask(&self, keys: Vec<[u32; 2]>) {
        let waiting = !keys.is_empty();
        let old = {
            let Some(mut queues) = MAKERS.queues_at_once() else {
                return;
            };
            queues.of(self.id).expect("a pool's queue").ask(keys)
        };
        // (Freed with the lock given back.)
        drop(old);
        if waiting {
            MAKERS.asked.notify_all();
        }
    }

    /// What was made since the last call (nothing yet while a maker has the
    /// queues: it is there for the next).
    pub(crate) fn made(&self) -> Made {
        let Some(mut queues) = MAKERS.queues_at_once() else {
            return Vec::new();
        };
        let queue = queues.of(self.id).expect("a pool's queue");
        std::mem::take(&mut queue.made)
    }
}

impl Drop for Wanted {
    fn drop(&mut self) {
        MAKERS.queues().all.retain(|q| q.id != self.id);
    }
}

/// How many make regions: as many as there are cores where two threads share
/// one. A flight keeps them all busy, and one on every hardware thread leaves
/// none for the frame: it is slowed by the one it shares its core with, and
/// waits for its turn after every pause.
fn makers() -> usize {
    helio_tasks::parallelism().div_ceil(2)
}

/// How many of `makers` keep the usual priority: a quarter, one at least.
fn steady(makers: usize) -> usize {
    (makers / 4).max(1)
}

fn spawn() {
    let makers = makers();
    for n in 0..makers {
        let stands_back = n >= steady(makers);
        helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new(
                format!("Voxel terrain regions {n}"),
                format!("voxel-regions-{n}"),
            )
            .owner("voxel")
            .role(helio_tasks::Role::Compute)
            .pool("voxel-regions"),
            move |ctx| {
                if stands_back {
                    helio_tasks::let_others_go_first();
                }
                loop {
                    let job = ctx.wait(|| MAKERS.job(stands_back));
                    let mut words = vec![0u32; job.words];
                    let source = &job.source.0;
                    // A panic costs the region, not the thread.
                    let is_made = catch_unwind(AssertUnwindSafe(|| {
                        source.region(job.key, &mut words[..source.words()]);
                    }))
                    .is_ok();
                    // Its pool may be gone.
                    if let Some(queue) = MAKERS.queues().of(job.queue) {
                        queue.making.remove(&job.key);
                        if is_made {
                            queue.made.push((job.key, words));
                        } else if queue.lost.insert(job.key) {
                            // Its ground stays unmade: there are no right words to stand in.
                            log::error!(
                                "voxel: terrain region {:?} could not be made and is given up",
                                job.key
                            );
                        }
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
        let started = Instant::now();
        let mut made = FxHashMap::default();
        while made.len() < 100 {
            assert!(started.elapsed() < Duration::from_secs(30), "still waiting");
            // As frames do: what is not there yet is asked for again.
            let missing = keys(0..100).into_iter().filter(|k| !made.contains_key(k));
            wanted.ask(missing.collect());
            std::thread::sleep(Duration::from_millis(1));
            made.extend(wanted.made());
        }
        drop(closed);
        for ([key, _], words) in made {
            assert_eq!(words, [key, key + 1, key + 2, 0]);
        }
    }

    /// Makes every region but the first, which panics.
    #[derive(Default)]
    struct Broken(std::sync::atomic::AtomicUsize);

    impl crate::terrain::TerrainRegions for Broken {
        fn words(&self) -> usize {
            1
        }
        fn identity(&self) -> u64 {
            1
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
            if key[0] == 0 {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                panic!("expected by the test");
            }
            out[0] = key[0];
        }
    }

    #[test]
    fn a_region_whose_making_panics_is_given_up() {
        let source = Arc::new(Broken::default());
        let wanted = Wanted::new(Regions(source.clone()), 1);
        let tries = || source.0.load(std::sync::atomic::Ordering::Relaxed);
        let started = Instant::now();
        let mut made = FxHashMap::default();
        // Asked for every frame, far past the time another maker may take one over.
        let mut frames = 0;
        while made.len() < 99 || tries() == 0 || frames < 4 * KEEP {
            assert!(started.elapsed() < Duration::from_secs(30), "still waiting");
            let missing = keys(0..100).into_iter().filter(|k| !made.contains_key(k));
            wanted.ask(missing.collect());
            std::thread::sleep(Duration::from_millis(1));
            made.extend(wanted.made());
            frames += 1;
        }
        assert_eq!(tries(), 1, "not made again");
    }

    /// A maker that got the queues and then no turn on a full processor does
    /// not hold up a frame.
    #[test]
    fn a_frame_does_not_wait_for_a_maker() {
        let wanted = Wanted::new(Regions(Arc::new(Ramp)), 4);
        let (held, holding) = mpsc::channel();
        let (done, finished) = mpsc::channel::<()>();
        let maker = std::thread::spawn(move || {
            let _queues = MAKERS.queues();
            held.send(()).unwrap();
            finished.recv().unwrap();
        });
        holding.recv().unwrap();
        wanted.ask(keys(0..1));
        assert!(wanted.made().is_empty());
        done.send(()).unwrap();
        maker.join().unwrap();
    }

    fn queue(id: u64) -> Queue {
        Queue::new(id, Regions(Arc::new(Ramp)), 4)
    }

    fn keys(keys: std::ops::Range<u32>) -> Vec<[u32; 2]> {
        keys.map(|key| [key, 0]).collect()
    }

    /// After a flight from one place to another, what is asked for there is
    /// made first and in its order, then what is left of the first place; and
    /// that not at all once nobody has asked for it a while.
    #[test]
    fn the_latest_frame_goes_first_and_places_left_are_dropped() {
        let mut queue = queue(1);
        queue.ask(keys(0..4));
        assert_eq!(queue.next(true), Some([0, 0]));
        // 0 is being made: not again.
        queue.ask(vec![[9, 0], [8, 0], [9, 0], [0, 0], [2, 0]]);
        let order: Vec<_> = std::iter::from_fn(|| queue.next(true)).collect();
        assert_eq!(order, [[9, 0], [8, 0], [2, 0], [1, 0], [3, 0]]);

        queue.ask(keys(20..24));
        for _ in 1..KEEP {
            queue.ask(keys(20..21));
        }
        // The first of these asks is let go with this one.
        queue.ask(keys(20..21));
        assert_eq!(queue.next(true), Some([20, 0]));
        assert_eq!(queue.next(true), None);
        // Made, lost and asked for again: made again.
        queue.making.clear();
        queue.ask(keys(20..21));
        assert_eq!(queue.next(true), Some([20, 0]));
        assert_eq!(queue.next(true), None);
        for _ in 0..KEEP {
            queue.ask(Vec::new());
        }
        assert!(queue.asks.is_empty() && queue.begun.is_empty());
    }

    /// On a full processor a thread that stands back may hold a region for
    /// seconds: one that does not makes it again, so the view is not held up.
    #[test]
    fn a_region_held_by_a_thread_without_a_turn_is_made_by_another() {
        let mut queue = queue(1);
        queue.ask(keys(0..1));
        assert_eq!(queue.next(true), Some([0, 0]));
        for _ in 1..LATE {
            queue.ask(keys(0..1));
            assert_eq!(queue.next(false), None);
        }
        queue.ask(keys(0..1));
        assert_eq!(queue.next(true), None, "not for one that stands back");
        queue.ask(keys(0..1));
        assert_eq!(queue.next(false), Some([0, 0]));
        // Held by one that gets its turns now: by nobody else.
        for _ in 0..2 * LATE {
            queue.ask(keys(0..1));
        }
        assert_eq!(queue.next(false), None);
    }

    /// Some thread always keeps the usual priority.
    #[test]
    fn a_share_of_the_threads_does_not_stand_back() {
        for makers in 1..=128 {
            assert!((1..=makers).contains(&steady(makers)));
        }
    }

    /// Several worlds share the threads: none waits for another's queue.
    #[test]
    fn pools_take_turns() {
        let mut queues = Queues::default();
        queues.all.extend([queue(1), queue(2), queue(3)]);
        queues.all[0].ask(keys(0..100));
        queues.all[2].ask(keys(0..2));
        let turns: Vec<u64> = std::iter::from_fn(|| queues.next(true))
            .take(6)
            .map(|job| job.queue)
            .collect();
        assert_eq!(turns, [3, 1, 3, 1, 1, 1]);
    }
}
