//! The threads that make terrain regions ([`crate::terrain::TerrainRegions`])
//! off the frame, one set for every world of the process.
//!
//! They are not rayon's: ground is not generated before its regions are
//! made, and jobs spawned on rayon's pool wait until its workers are done
//! with what they do, so a long bake anywhere in the program would hold up
//! every terrain. The other way around, a frame's own parallel work does not
//! wait behind a queue of regions.
use crate::terrain::Regions;
use std::sync::{mpsc, Arc, LazyLock, Mutex, PoisonError, Weak};

/// Regions made and not yet collected: their keys and words.
pub(crate) type Made = Mutex<Vec<([u32; 2], Vec<u32>)>>;

struct Job {
    source: Regions,
    key: [u32; 2],
    /// Words of the pool's region (the source's, padded).
    words: usize,
    made: Weak<Made>,
}

/// Make region `key` of `source` in `words` words, into `made` (not when it
/// is dropped before: its world is gone).
pub(crate) fn make(source: Regions, key: [u32; 2], words: usize, made: &Arc<Made>) {
    static JOBS: LazyLock<mpsc::Sender<Job>> = LazyLock::new(spawn);
    let job = Job {
        source,
        key,
        words,
        made: Arc::downgrade(made),
    };
    JOBS.send(job).expect("region makers run");
}

fn spawn() -> mpsc::Sender<Job> {
    let (jobs, inbox) = mpsc::channel::<Job>();
    let inbox = Arc::new(Mutex::new(inbox));
    for n in 0..helio_tasks::parallelism().max(1) {
        let inbox = inbox.clone();
        helio_tasks::spawn_service(
            helio_tasks::ServiceSpec::new(
                format!("Voxel terrain regions {n}"),
                format!("voxel-regions-{n}"),
            )
            .owner("voxel")
            .role(helio_tasks::Role::Compute)
            .pool("voxel-regions"),
            move |ctx| {
                let next = || inbox.lock().unwrap_or_else(PoisonError::into_inner).recv();
                while let Ok(job) = ctx.wait(next) {
                    if job.made.strong_count() == 0 {
                        continue;
                    }
                    let mut w = vec![0u32; job.words];
                    job.source.0.region(job.key, &mut w[..job.source.0.words()]);
                    if let Some(made) = job.made.upgrade() {
                        made.lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push((job.key, w));
                    }
                }
            },
        )
        .expect("spawn a voxel region maker");
    }
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let made = Arc::new(Made::default());
        for key in 0..100 {
            make(Regions(Arc::new(Ramp)), [key, 0], 4, &made);
        }
        let started = Instant::now();
        while made.lock().unwrap().len() < 100 {
            assert!(started.elapsed() < Duration::from_secs(30), "still waiting");
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(closed);
        let mut made = std::mem::take(&mut *made.lock().unwrap());
        made.sort_unstable();
        for (key, (at, words)) in made.into_iter().enumerate() {
            let key = key as u32;
            assert_eq!((at, words), ([key, 0], vec![key, key + 1, key + 2, 0]));
        }
    }
}
