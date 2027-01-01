//! What a [`ChunkWorld`] keeps on the GPU and in which order it makes it,
//! seen from inside: the stored trees against the CPU's cells, results that
//! come back too late, and edits that never stop.
#[path = "../../tests/common/mod.rs"]
mod common;

use super::classify::{Footprint, NodeKey};
use super::*;
use crate::layers::{Layer, LayerKind, TerrainLayers};
use crate::{Brush, BrushOp, BrushShape, Cell, Planet, PlanetRecipe};
use common::{gpu, Gpu};
use rayon::prelude::*;

const SIZE: [u32; 2] = [128, 72];
const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;
const NEAR: f32 = 0.05;

/// A small planet of 1 m voxels with hills.
fn hills() -> Planet {
    let mut terrain = TerrainLayers::flat().heightfield();
    terrain.layers = vec![Layer {
        height_m: 60.0,
        scale_km: 0.7,
        octaves: 5,
        persistence: 0.45,
        ..Layer::new(LayerKind::Hills)
    }];
    Planet::new(PlanetRecipe {
        radius_m: 2_000.0,
        voxel_size_m: 1.0,
        terrain: terrain.source(5),
        ..Default::default()
    })
    .unwrap()
}

fn cube(at: DVec3, radius: f64, op: BrushOp) -> Brush {
    Brush {
        center: at.to_array(),
        radius,
        shape: BrushShape::Cube,
        op,
        material: 7,
        height: 0.0,
    }
}

/// A world of one planet and the eye it is drawn for.
struct Rig {
    gpu: &'static Gpu,
    world: ChunkWorld,
    frame: u64,
    eye: DVec3,
    forward: DVec3,
    config: ResidencyConfig,
}

impl Rig {
    fn new(planet: &Planet, eye: DVec3, forward: DVec3) -> Option<Self> {
        let capacity = Capacity {
            chunks: 8192,
            detail_pages: 8192,
            footprints: 1024,
            bricks: 16384,
            counters: false,
        };
        Self::with_capacity(planet, eye, forward, capacity)
    }

    fn with_capacity(
        planet: &Planet,
        eye: DVec3,
        forward: DVec3,
        capacity: Capacity,
    ) -> Option<Self> {
        let gpu = gpu()?;
        let mut config = ResidencyConfig {
            footprints_per_frame: TILE_BATCH,
            generate_ms: None,
            ..Default::default()
        };
        config.plan.pixel_angle = 2.0 * f64::from((FOV_Y * 0.5).tan()) / f64::from(SIZE[1]);
        let mut world = ChunkWorld::of_planet(&gpu.device, &gpu.queue, planet, capacity);
        world.wait_for_pipelines().unwrap();
        Some(Self {
            gpu,
            world,
            frame: 0,
            eye,
            forward: forward.normalize(),
            config,
        })
    }

    fn frame(&mut self) -> UpdateStats {
        let up = self.eye.normalize().as_vec3();
        let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, self.forward.as_vec3(), up);
        let aspect = SIZE[0] as f32 / SIZE[1] as f32;
        let view_proj = helio_core::depth::perspective(FOV_Y, aspect, NEAR) * view;
        let tan_y = (FOV_Y * 0.5).tan();
        let cone = residency::View {
            forward: self.forward,
            cos_half: f64::from((tan_y * aspect).hypot(tan_y).atan().cos()),
        };
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        let (frame, eye) = (self.frame, self.eye);
        let stats = self.world.update(
            &mut recorder,
            eye,
            DVec3::ZERO,
            Some(cone),
            frame,
            &self.config,
        );
        self.world.draw(
            &mut recorder,
            frame,
            eye,
            view_proj,
            view_proj,
            [Vec2::ZERO; 2],
            NEAR,
            Vec3::Y,
            SIZE,
            None,
        );
        drop(recorder);
        self.gpu.queue.submit([encoder.finish()]);
        self.world.submitted();
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        self.frame += 1;
        stats
    }

    fn settle(&mut self) {
        let clock = std::time::Instant::now();
        while {
            self.frame();
            !self.world.settled()
        } {
            assert!(
                clock.elapsed().as_secs() < 300,
                "did not settle: {}",
                self.world.settle_report()
            );
        }
    }

    fn sync(&mut self, planet: &Planet) {
        self.world.sync_edits(VolumeId(0), planet).unwrap();
    }
}

/// The chunk trees as the shaders read them (`chunk_tree.wgsl`).
struct Trees {
    meta: Vec<[u32; 12]>,
    mids: Vec<[u32; 4]>,
    mid_leaves: Vec<u32>,
    leaves: Vec<[u32; 2]>,
    leaf_pages: Vec<u32>,
    free_pages: Vec<u32>,
    detail_pages: Vec<[u32; 2]>,
    detail_cells: Vec<u32>,
}

fn mask([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn bits(mask: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |b| mask >> b & 1 != 0)
}

/// Child `n` of a 4x4x4 node, along each axis.
fn child(n: usize) -> [usize; 3] {
    [n & 3, n >> 2 & 3, n >> 4]
}

impl Trees {
    fn read(world: &ChunkWorld) -> Self {
        let slots = world.slot_capacity;
        let leaves = world.leaf_capacity as usize;
        let pages = leaves / LEAF_PAGE as usize;
        let free = world.read::<i32>(&world.leaf_alloc, 1)[0];
        Self {
            meta: world.read(&world.chunk_meta, slots),
            mids: world.read(&world.mids, slots * 64),
            mid_leaves: world.read(&world.mid_leaves, slots * 64),
            leaves: world.read(&world.leaves, leaves),
            leaf_pages: world.read(&world.leaf_pages, slots * LEAF_PAGES as usize),
            free_pages: world.read(&world.free_pages, free as usize),
            detail_pages: world.read(&world.detail_pages, pages),
            detail_cells: world.read(
                &world.detail_cells,
                (world.detail_capacity * DETAIL_WORDS) as usize,
            ),
        }
    }

    fn root(&self, slot: usize) -> (u64, u64) {
        let m = &self.meta[slot];
        (mask([m[0], m[1]]), mask([m[2], m[3]]))
    }

    fn mid(&self, slot: usize, m: usize) -> (u64, u64) {
        let node = self.mids[slot * 64 + m];
        (mask([node[0], node[1]]), mask([node[2], node[3]]))
    }

    fn pages(&self, slot: usize) -> &[u32] {
        let at = slot * LEAF_PAGES as usize;
        &self.leaf_pages[at..at + self.meta[slot][7] as usize]
    }

    /// Where the stored leaf of number `n` among the chunk's lies.
    fn leaf(&self, slot: usize, n: usize) -> usize {
        self.pages(slot)[n >> 6] as usize * 64 + (n & 63)
    }

    /// Whether edits or its ground gave any cell of stored leaf `index` a
    /// material of its own.
    fn detailed(&self, index: usize) -> bool {
        let page = self.detail_pages[index >> 6][0];
        let at = page as usize * DETAIL_WORDS as usize + (index & 63) * 16;
        page != u32::MAX && self.detail_cells[at..at + 16].iter().any(|&w| w != 0)
    }
}

/// The cells of a chunk by the CPU, as leaves' masks (`[mid][leaf]`), and the
/// leaves some column of the chunk tops in.
fn dense(planet: &Planet, key: NodeKey) -> (Vec<[u64; 64]>, Vec<u64>) {
    let (mut cells, mut topped) = (vec![[0u64; 64]; 64], vec![0u64; 64]);
    let across = planet.grid().cells() >> key.level;
    let place = |x: usize, y: usize, z: usize| {
        let of = |by: usize| (x / by % 4) + (y / by % 4) * 4 + (z / by % 4) * 16;
        (of(16), of(4), of(1))
    };
    for y in 0..64 {
        for x in 0..64 {
            let (i, j) = (key.cx * CHUNK + x as i32, key.cy * CHUNK + y as i32);
            // (A coarse chunk may reach past its face: nothing is there.)
            if i >= across || j >= across {
                continue;
            }
            let mut top = None;
            for z in 0..64 {
                let k = key.cz * CHUNK + z as i32;
                if planet.sample_kind(key.level, key.face, i, j, k).0 != 0 {
                    let (mid, leaf, cell) = place(x, y, z);
                    cells[mid][leaf] |= 1 << cell;
                    top = Some((mid, leaf));
                }
            }
            if let Some((mid, leaf)) = top {
                topped[mid] |= 1 << leaf;
            }
        }
    }
    (cells, topped)
}

/// The tree of chunk `key` in `slot` holds the CPU's cells: every mask, every
/// leaf's rank, and whole nodes left out only where they are whole.
fn assert_tree(trees: &Trees, planet: &Planet, key: NodeKey, slot: usize) -> [usize; 3] {
    let (cells, topped) = dense(planet, key);
    let (root_occ, root_full) = trees.root(slot);
    let (mut stored, mut whole) = (0, 0);
    let (mut lo, mut hi) = (64, 0);
    for m in 0..64 {
        let (occ, full) = trees.mid(slot, m);
        assert_eq!(root_occ >> m & 1 != 0, occ != 0, "{key:?}: mid {m}");
        assert_eq!(
            root_full >> m & 1 != 0,
            full == u64::MAX,
            "{key:?}: mid {m}"
        );
        assert_eq!(full & !occ, 0, "{key:?}: mid {m} is full of nothing");
        assert_eq!(
            trees.mid_leaves[slot * 64 + m] as usize,
            stored,
            "{key:?}: mid {m}'s first leaf"
        );
        for l in 0..64 {
            let expected = cells[m][l];
            let at = format!("{key:?}: leaf {l} of mid {m}");
            assert_eq!(occ >> l & 1 != 0, expected != 0, "{at}");
            for c in bits(expected) {
                let z = child(m)[2] * 16 + child(l)[2] * 4 + child(c)[2];
                (lo, hi) = (lo.min(z), hi.max(z + 1));
            }
            if full >> l & 1 != 0 {
                assert_eq!(expected, u64::MAX, "{at} is said to be full");
                whole += 1;
            } else if occ >> l & 1 != 0 {
                let index = trees.leaf(slot, stored);
                assert_eq!(mask(trees.leaves[index]), expected, "{at}");
                // Full ones are kept only for what their cells look like.
                assert!(
                    expected != u64::MAX
                        || topped[m] >> l & 1 != 0
                        || key.level < DETAIL_LEVELS && trees.detailed(index),
                    "{at} is full, and stored"
                );
                stored += 1;
            }
        }
    }
    let meta = &trees.meta[slot];
    assert_eq!(meta[6] as usize, stored, "{key:?}: leaves");
    assert_eq!(meta[7] as usize, stored.div_ceil(64), "{key:?}: pages");
    assert_eq!(
        [meta[4], meta[5]],
        [lo as u32, hi as u32],
        "{key:?}: layers"
    );
    [stored, whole, root_full.count_ones() as usize]
}

/// Every leaf page belongs to one chunk or is free, and every detail page to
/// one leaf page of a chunk.
fn assert_pages(world: &ChunkWorld, trees: &Trees) {
    let count = (world.leaf_capacity / LEAF_PAGE) as usize;
    let mut owner = vec![None; count];
    let mut details = FxHashSet::default();
    for (key, chunk) in &world.nodes {
        for &page in trees.pages(chunk.slot as usize) {
            let before = owner[page as usize].replace(*key);
            assert_eq!(before, None, "page {page} is {key:?}'s too");
            for detail in trees.detail_pages[page as usize] {
                assert!(
                    detail == u32::MAX || details.insert(detail),
                    "detail page {detail} is another's than {key:?}'s"
                );
            }
        }
    }
    let mut free = vec![false; count];
    for &page in &trees.free_pages {
        assert_eq!(owner[page as usize], None, "page {page} is free and taken");
        assert!(!std::mem::replace(&mut free[page as usize], true));
    }
    let taken = owner.iter().flatten().count();
    assert_eq!(taken + trees.free_pages.len(), count, "pages lost");
}

/// The trees the GPU makes are the CPU's cells, over natural ground, a dug
/// hall, a tower and single blocks, at every level drawn; and after edits put
/// chunks in others' places, no page has two owners and none is lost.
#[test]
fn stored_trees_are_the_cpus_cells() {
    let mut planet = hills();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let side = up.any_orthonormal_vector();
    let ground = planet.surface_point(up, 0.0);
    let eye = planet.surface_point(up, 12.0);
    let Some(mut rig) = Rig::new(&planet, eye, side - up * 0.4) else {
        return;
    };
    rig.settle();
    for n in 0..3 {
        let at = ground + side * (30.0 + 25.0 * f64::from(n));
        planet
            .apply(cube(at - up * 20.0, 14.0, BrushOp::Remove))
            .unwrap();
        planet
            .apply(cube(at + up * 25.0, 9.0, BrushOp::Add))
            .unwrap();
        for step in 0..20 {
            let turn = f64::from(step) * 0.7;
            let off = side * turn.cos() + up.cross(side) * turn.sin();
            let op = [BrushOp::Add, BrushOp::Remove][step as usize % 2];
            planet
                .apply(cube(at + off * (12.0 + turn) + up * 3.0, 0.5, op))
                .unwrap();
        }
        rig.sync(&planet);
        rig.settle();
    }
    let trees = Trees::read(&rig.world);
    assert_pages(&rig.world, &trees);

    // Some of every level, the nearest to the edits first.
    let grid = *planet.grid();
    let mut nodes: Vec<_> = rig
        .world
        .nodes
        .iter()
        .map(|(key, chunk)| {
            let half = f64::from(CHUNK) / 2.0;
            let size = f64::from(1u32 << key.level);
            let at = [key.cx, key.cy, key.cz].map(|c| (f64::from(c * CHUNK) + half) * size);
            let away = (grid.position(key.face, at) - ground).length() / size;
            (*key, chunk.slot as usize, away)
        })
        .collect();
    nodes.sort_by(|a, b| a.0.level.cmp(&b.0.level).then(a.2.total_cmp(&b.2)));
    let checked: Vec<_> = nodes
        .chunk_by(|a, b| a.0.level == b.0.level)
        .flat_map(|level| &level[..level.len().min(24)])
        .collect();
    let sums = checked
        .par_iter()
        .map(|(key, slot, _)| assert_tree(&trees, &planet, *key, *slot))
        .reduce(|| [0; 3], |a, b| std::array::from_fn(|n| a[n] + b[n]));
    eprintln!(
        "{} chunks: stored, full leaves, full mids {sums:?}",
        checked.len()
    );
    assert!(
        checked.len() > 60 && sums.iter().all(|&n| n > 0),
        "{sums:?}"
    );
}

/// What a node's masks call empty or full is all a ray reads of it: with
/// everything stored under such nodes, and every page no chunk has, turned
/// into something else, the view stays the same to the last pixel.
#[test]
fn empty_and_full_nodes_are_answered_by_their_masks() {
    let mut planet = hills();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let side = up.any_orthonormal_vector();
    // A pit whose far wall is drawn at levels that keep no cells' materials
    // (as on a small screen): its rock is full leaves.
    let ground = planet.surface_point(up, 0.0);
    let pit = Brush {
        height: 50.0,
        ..cube(ground + side * 260.0, 250.0, BrushOp::Remove)
    };
    planet.apply(pit).unwrap();
    let eye = ground + side * 10.0 - up * 25.0;
    let Some(mut rig) = Rig::new(&planet, eye, side - up * 0.1) else {
        return;
    };
    rig.config.plan.lod_pixels = 32.0;
    rig.settle();
    let hits = rig.world.read_hits();
    let trees = Trees::read(&rig.world);

    let (mut empty, mut in_full) = (0, 0);
    let slot_of = |hit: &crate::engine::PickHit| {
        let c = hit.cell;
        let [cx, cy, cz] = [c.i, c.j, c.k].map(|v| v.div_euclid(CHUNK));
        let (volume, face, level) = (0, c.face, hit.level as u8);
        let key = Footprint {
            volume,
            face,
            level: level.into(),
            cx,
            cy,
        }
        .node(cz);
        rig.world.nodes.get(&key).map(|chunk| chunk.slot as usize)
    };
    for hit in &hits {
        let Some(hit) = hit else {
            empty += 1;
            continue;
        };
        let Some(slot) = slot_of(hit) else { continue };
        let at = [hit.cell.i, hit.cell.j, hit.cell.k].map(|v| v.rem_euclid(CHUNK) as usize);
        let of = |by: usize| at[0] / by % 4 + at[1] / by % 4 * 4 + at[2] / by % 4 * 16;
        in_full += usize::from(trees.mid(slot, of(16)).1 >> of(4) & 1 != 0);
    }
    let mut levels = [[0; 2]; 12];
    for hit in hits.iter().flatten() {
        levels[hit.level as usize][usize::from(slot_of(hit).is_some())] += 1;
    }
    eprintln!("{empty} pixels of sky, {in_full} on full leaves {levels:?}");
    assert!(empty > 100 && in_full > 50);

    let write = |buffer: &wgpu::Buffer, index: usize, words: &[u32]| {
        let at = (index * std::mem::size_of_val(words)) as u64;
        rig.gpu
            .queue
            .write_buffer(buffer, at, bytemuck::cast_slice(words));
    };
    // A page that is some chunk's: what is read by it is no zero.
    let taken = rig
        .world
        .nodes
        .values()
        .find_map(|c| trees.pages(c.slot as usize).first().copied())
        .unwrap();
    for chunk in rig.world.nodes.values() {
        let slot = chunk.slot as usize;
        let (occ, full) = trees.root(slot);
        for m in 0..64 {
            let (some, all) = (occ >> m & 1 != 0, full >> m & 1 != 0);
            if some && !all {
                continue;
            }
            // Of an empty node, what says it is solid; of a full one, what
            // says it is empty.
            let node = if all {
                [0; 4]
            } else {
                [u32::MAX, u32::MAX, 0, 0]
            };
            write(&rig.world.mids, slot * 64 + m, &node);
            write(&rig.world.mid_leaves, slot * 64 + m, &[7]);
            if !some {
                write(&rig.world.mid_materials, slot * 64 + m, &[0x0303]);
            }
        }
        for page in trees.pages(slot).len()..LEAF_PAGES as usize {
            let at = slot * LEAF_PAGES as usize + page;
            write(&rig.world.leaf_pages, at, &[taken]);
        }
    }
    for &page in &trees.free_pages {
        for leaf in 0..64 {
            write(&rig.world.leaves, page as usize * 64 + leaf, &[u32::MAX; 2]);
        }
        write(&rig.world.detail_pages, page as usize, &[0, 0]);
    }
    rig.frame();
    assert!(rig.world.settled());
    let same = |a: &[Option<crate::engine::PickHit>], b: &[Option<crate::engine::PickHit>]| {
        a.iter().zip(b).filter(|(a, b)| a == b).count()
    };
    assert_eq!(same(&hits, &rig.world.read_hits()), hits.len());

    // And what is stored under the others is read.
    for chunk in rig.world.nodes.values() {
        let slot = chunk.slot as usize;
        let (occ, full) = trees.root(slot);
        for m in bits(occ & !full) {
            write(&rig.world.mids, slot * 64 + m, &[0; 4]);
        }
    }
    rig.frame();
    assert!(same(&hits, &rig.world.read_hits()) < hits.len() * 9 / 10);
}

/// A chunk's result that comes back after the chunk was made anew says
/// nothing any more: not that it is empty now that something was built in it
/// again, nor how high it reached before, nor that there is one once it is
/// gone.
#[test]
fn a_result_that_comes_too_late_changes_nothing() {
    let mut planet = hills();
    let grid = *planet.grid();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let side = up.any_orthonormal_vector();
    let eye = planet.surface_point(up, 100.0);
    let Some(mut rig) = Rig::new(&planet, eye, side) else {
        return;
    };
    // The middle of a chunk of nothing but air, before the eye.
    let near = grid.locate(eye + side * 60.0).0;
    let middle = |v: i32| v.div_euclid(CHUNK) * CHUNK + CHUNK / 2;
    let block = |high: i32| {
        let [i, j, k] = [near.i, near.j, near.k].map(middle);
        grid.cell_center(Cell::new(near.face, i, j, k + high))
    };
    let key = Footprint {
        volume: 0,
        face: near.face,
        level: 0,
        cx: near.i.div_euclid(CHUNK),
        cy: near.j.div_euclid(CHUNK),
    }
    .node(near.k.div_euclid(CHUNK));
    planet.apply(cube(block(0), 1.0, BrushOp::Add)).unwrap();
    rig.sync(&planet);
    rig.settle();
    assert!(rig.world.nodes.contains_key(&key));

    // The frames until `key` is made again, whose result is held back.
    let withheld = |rig: &mut Rig| {
        for _ in 0..200 {
            rig.frame();
            let mine = |r: &Readback| r.chunks.iter().any(|chunk| chunk.0 == key);
            if rig.world.readbacks.back().is_some_and(mine) {
                return rig.world.readbacks.pop_back().unwrap();
            }
        }
        panic!("the chunk was not made again");
    };
    let state = |rig: &Rig| {
        let nodes: std::collections::BTreeMap<_, _> = rig
            .world
            .nodes
            .iter()
            .map(|(k, c)| (k.table_key(), (c.slot, c.serial, c.z, c.flags)))
            .collect();
        (nodes, rig.world.read_hits())
    };
    let emptied = {
        planet.apply(cube(block(0), 1.0, BrushOp::Remove)).unwrap();
        rig.sync(&planet);
        withheld(&mut rig)
    };
    let taller = {
        planet.apply(cube(block(20), 3.0, BrushOp::Add)).unwrap();
        rig.sync(&planet);
        withheld(&mut rig)
    };
    planet.apply(cube(block(20), 3.0, BrushOp::Remove)).unwrap();
    planet.apply(cube(block(0), 1.0, BrushOp::Add)).unwrap();
    rig.sync(&planet);
    rig.settle();
    let settled = state(&rig);
    let z = rig.world.nodes[&key].z.unwrap();
    assert!(z.1 < CHUNK / 2 + 4, "{z:?}");

    let deliver = |rig: &mut Rig, late: Readback| {
        assert!(late.ready.load(std::sync::atomic::Ordering::Acquire));
        rig.world.readbacks.push_front(late);
        rig.frame();
        rig.settle();
    };
    deliver(&mut rig, emptied);
    assert!(state(&rig) == settled, "said to be empty");
    // Made again and gone since.
    let whole = {
        planet.apply(cube(block(0), 2.0, BrushOp::Add)).unwrap();
        rig.sync(&planet);
        withheld(&mut rig)
    };
    planet.apply(cube(block(0), 1.0, BrushOp::Paint)).unwrap();
    rig.sync(&planet);
    rig.settle();
    let settled = state(&rig);
    deliver(&mut rig, taller);
    assert!(state(&rig) == settled, "said to be taller");
    planet.apply(cube(block(0), 4.0, BrushOp::Remove)).unwrap();
    rig.sync(&planet);
    rig.settle();
    assert!(!rig.world.nodes.contains_key(&key));
    let settled = state(&rig);
    deliver(&mut rig, whole);
    assert!(state(&rig) == settled, "said to be there");
}

/// Edits that go on every frame, more than a frame generates, do not keep the
/// view from getting fine where the eye goes: the plan's requests have their
/// own share of each frame.
#[test]
fn edits_that_never_stop_do_not_starve_the_view() {
    let mut planet = hills();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let side = up.any_orthonormal_vector();
    let eye = planet.surface_point(up, 30.0);
    let Some(mut rig) = Rig::new(&planet, eye, side - up * 0.5) else {
        return;
    };
    // The least a frame generates.
    rig.config.generate_ms = Some(0.01);
    rig.settle();
    // On to a place far off, with ground under the brush all the way there.
    rig.eye = planet.surface_point((up + side * 0.5).normalize(), 30.0);
    let up = rig.eye.normalize();
    let (mut edited, mut coarse) = (Vec::new(), Vec::new());
    for n in 0..400 {
        for m in 0..4 {
            let turn = f64::from(n * 4 + m) * 0.9;
            let off = side * turn.cos() + up.cross(side) * turn.sin();
            let at = planet.surface_point(rig.eye + off * 60.0, 0.0);
            let op = [BrushOp::Remove, BrushOp::Add][n as usize % 2];
            planet.apply(cube(at, 20.0, op)).unwrap();
        }
        rig.sync(&planet);
        let stats = rig.frame();
        edited.push(stats.generated_edited);
        coarse.push(stats.coarse_share);
        if n > 30 && stats.coarse_share < 0.02 {
            break;
        }
    }
    edited.sort_unstable();
    let most = coarse.iter().copied().fold(0.0, f64::max);
    let last = *coarse.last().unwrap();
    let usual = edited[edited.len() / 2];
    eprintln!(
        "{} frames of {usual} edited chunks: coarse {most:.2} to {last:.2}",
        coarse.len()
    );
    assert!(usual >= 8, "the edits fill no frame: {usual} chunks");
    assert!(most > 0.04, "nothing to refine: {most}");
    assert!(last < 0.02, "still coarse: {last}");
}

/// A dig asks for the lamp whose face it is inside, not for one it cannot
/// reach, and a still view asks for none (`shadow`).
#[test]
fn changed_ground_asks_for_only_the_lamps_it_is_inside() {
    let mut planet = hills();
    let up = DVec3::Y;
    let at = planet.surface_point(up * 2_000.0, 0.0);
    let Some(mut rig) = Rig::new(&planet, at + up * 30.0, DVec3::new(0.3, -1.0, 0.0)) else {
        return;
    };
    rig.world
        .want_rays(rays::RayKernels::NONE.with(rays::RayKernel::ShadowFace));
    rig.sync(&planet);
    rig.settle();
    for _ in 0..30 {
        rig.frame();
    }
    rig.world.take_lamp_changes();
    rig.frame();
    assert!(rig.world.take_lamp_changes().is_empty(), "a still view");

    planet.apply(cube(at, 4.0, BrushOp::Remove)).unwrap();
    rig.sync(&planet);
    rig.settle();
    let changes = rig.world.take_lamp_changes();
    assert!(!changes.is_empty(), "the dig");

    // Two lamps 3 m up looking down with 20 m of reach, one over the dig and
    // one 500 m along the ground, as face rows 0 and 7.
    let gpu = rig.gpu;
    let row = |light: DVec3| {
        let eye = (light - at).as_vec3();
        let view = glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Y, Vec3::X);
        let proj = glam::camera::rh::proj::directx::perspective(
            std::f32::consts::FRAC_PI_2,
            1.0,
            0.05,
            20.0,
        );
        let mut row = [0.0f32; 24];
        row[..16].copy_from_slice(&(proj * view).to_cols_array());
        row
    };
    let mut rows = [[0.0f32; 24]; 8];
    rows[0] = row(at + up * 3.0);
    rows[7] = row(at + up * 3.0 + DVec3::X * 500.0);
    let matrices = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: std::mem::size_of_val(&rows) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&matrices, 0, bytemuck::cast_slice(&rows));

    let mut reach = super::shadow::LampReach::new(&gpu.device);
    let groups = helio_core::gpu_cache::GpuCache::new();
    reach.upload(&gpu.device, &[0, 7], &changes, at, |buffer, bytes| {
        gpu.queue.write_buffer(buffer, 0, bytes)
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let test = reach.record(
        &gpu.device,
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        &groups,
        &matrices,
        vec![0, 7],
    );
    gpu.queue.submit([encoder.finish()]);
    test.answer.map_read(test.ready.clone());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert_eq!(test.answered(), Some(vec![0]));
}

/// A world that wants more detail pages than its pool may hold: it grows to
/// its most, says it ran short, still settles its pages with one owner each,
/// and digging gives pages back and takes them again. A smooth world, whose
/// chunks all want detail pages.
#[test]
fn a_full_detail_pool_loses_and_crosses_no_page() {
    let mut recipe = hills().recipe().clone();
    recipe.surface = helio_voxel_world::grid::Surface::Smooth;
    let mut planet = Planet::new(recipe).unwrap();
    let up = DVec3::new(0.3, 1.0, 0.2).normalize();
    let side = up.any_orthonormal_vector();
    let ground = planet.surface_point(up, 0.0);
    let eye = planet.surface_point(up, 12.0);
    let capacity = Capacity {
        chunks: 8192,
        detail_pages: 64,
        footprints: 1024,
        bricks: 16384,
        counters: false,
    };
    let Some(mut rig) = Rig::with_capacity(&planet, eye, side - up * 0.4, capacity) else {
        return;
    };
    let mut short = false;
    for round in 0..4 {
        for _ in 0..200 {
            short |= rig.frame().out_of_details;
            if short && rig.world.settled() {
                break;
            }
        }
        let trees = Trees::read(&rig.world);
        assert_pages(&rig.world, &trees);
        let at = ground + side * (20.0 + 10.0 * f64::from(round));
        planet
            .apply(cube(at - up * 6.0, 8.0, BrushOp::Remove))
            .unwrap();
        rig.sync(&planet);
    }
    assert!(short, "the detail pages did not run out");
}
