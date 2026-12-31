//! A dig that leaves something hanging, in a scene whose game runs; where
//! physics would take the pieces is told by hand.

use std::time::{Duration, Instant};

use pulsar_scene_model::{NewInstance, Transform, attachments};
use pulsar_scenedb::replication::SharedChangeTracker;

use super::*;
use crate::runtime::{VoxelTerrainRuntime, VoxelWorlds};
use helio_voxel_world::terrain::material::{self, STONE};

struct Scene {
    world: World,
    worlds: VoxelWorlds,
    terrain: Entity,
}

fn cube(center: [f64; 3], radius: f64, op: VoxelBrushOp) -> VoxelBrushEdit {
    VoxelBrushEdit {
        center,
        radius,
        shape: VoxelBrushShape::Cube,
        op,
        material: if op == VoxelBrushOp::Add { STONE } else { 0 },
        height: 0.0,
    }
}

/// The ground is the generator's own, whose top is between these heights here.
const GROUND: [f64; 2] = [-3.0, 2.0];

/// Cubes of `radius` from in the ground up to `top`, on one another.
fn stem(at: [f64; 2], radius: f64, top: f64) -> impl Iterator<Item = VoxelBrushEdit> {
    let count = ((top - GROUND[0]) / (2.0 * radius)).ceil() as i32;
    (0..count).map(move |n| {
        let y = top - radius - f64::from(n) * 2.0 * radius;
        cube([at[0], y, at[1]], radius, VoxelBrushOp::Add)
    })
}

/// A block of stone 2 m wide, from 3 m to 5 m, on a stem of 1 m.
fn block() -> VoxelTerrainComponent {
    let mut terrain = VoxelTerrainComponent::plane(256.0);
    terrain.voxel_size = 0.25;
    terrain.edits.extend(
        0,
        stem([0.0, 0.0], 0.5, 3.0).chain([cube([0.0, 4.0, 0.0], 1.0, VoxelBrushOp::Add)]),
    );
    terrain
}

const STEM: [f64; 3] = [0.0, 2.5, 0.0];
/// The block's voxels.
const BLOCK: usize = 8 * 8 * 8;

impl Scene {
    fn new(component: VoxelTerrainComponent) -> Self {
        let mut world = World::new();
        world.attach_change_tracker(SharedChangeTracker::new());
        let object = world.spawn();
        world.insert(object, Transform::default());
        let instance = NewInstance::new("VoxelTerrainComponent");
        let terrain = attachments::spawn_instance(&mut world, object, instance).unwrap();
        world.insert(terrain, component);
        let mut scene = Self {
            world,
            worlds: VoxelWorlds::default(),
            terrain,
        };
        scene.until("its world was never built", |scene| {
            !scene.worlds.step(&mut scene.world)
        });
        scene.settle();
        scene
    }

    fn until(&mut self, what: &str, mut done: impl FnMut(&mut Self) -> bool) {
        let end = Instant::now() + Duration::from_secs(60);
        while !done(self) {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Nothing is on its way; the game does not go on.
    fn settle(&mut self) {
        self.until("the pieces never came", |scene| {
            let builds = scene.worlds.step(&mut scene.world);
            !builds && !scene.fallen().settling()
        });
    }

    fn runtime(&self) -> Arc<TerrainWorld> {
        VoxelTerrainRuntime::of(&self.world, self.terrain).unwrap()
    }

    fn fallen(&self) -> Arc<Fallen> {
        self.runtime().fallen().clone()
    }

    fn terrain(&self) -> &VoxelTerrainComponent {
        self.world.get(self.terrain).unwrap()
    }

    fn change<T>(&mut self, change: impl FnOnce(&mut VoxelTerrainComponent) -> T) -> T {
        change(&mut self.world.get_mut(self.terrain).unwrap())
    }

    fn frame(&mut self) {
        let gravity = Gravity::level(DVec3::NEG_Y * 9.81);
        let runtime = self.runtime();
        step(
            &mut self.world,
            self.terrain,
            &runtime,
            1.0 / 60.0,
            &gravity,
        );
        self.worlds.step(&mut self.world);
    }

    /// The game runs until nothing is on its way.
    fn play(&mut self) {
        let mut quiet = 0;
        self.until("the game never came to rest", |scene| {
            scene.frame();
            let fallen = scene.fallen();
            let waits = !fallen.state().digs.is_empty();
            let goes = scene.runtime().building() || fallen.settling() || waits;
            quiet = if goes { 0 } else { quiet + 1 };
            quiet > 3
        });
    }

    fn dig(&mut self, at: [f64; 3], radius: f64) {
        let edit = cube(at, radius, VoxelBrushOp::Remove);
        append_edits(&mut self.world, self.terrain, vec![edit]).unwrap();
        self.play();
    }

    fn solid(&self, at: [f64; 3]) -> bool {
        let planet = self.runtime().world().unwrap();
        planet.solid_point(DVec3::from_array(at), helio_voxel_world::Matter::All)
    }

    /// The pieces' voxels, the largest first.
    fn voxels(&self) -> Vec<usize> {
        let fallen = self.fallen();
        let state = fallen.state();
        let voxels = |body: &Body| Some(body.shape.as_ref()?.voxels as usize);
        let mut all: Vec<_> = state.bodies.list().iter().filter_map(voxels).collect();
        all.sort_by_key(|n| std::cmp::Reverse(*n));
        all
    }

    /// What physics is told falls.
    fn falling(&self) -> Vec<LooseId> {
        let mut placed = Vec::new();
        sources(&self.world, &mut placed);
        let mut falling = Vec::new();
        for source in placed {
            source.source.falling(&mut falling);
        }
        falling
    }

    /// Physics left piece `id` `down` metres lower, still.
    fn lands(&mut self, id: LooseId, down: f64) {
        let fallen = self.fallen();
        let mut at = fallen.body(id).unwrap().at;
        at.position.y -= down;
        fallen.moved(&[LooseMoved {
            id,
            at,
            velocity: glam::Vec3::ZERO,
            spin: glam::Vec3::ZERO,
            rests: true,
            left: true,
        }]);
    }
}

#[test]
fn a_block_falls_when_its_stem_is_dug_and_holds_again_when_that_is_undone() {
    let mut scene = Scene::new(block());
    scene.play();
    assert!(scene.voxels().is_empty() && scene.solid([0.0, 4.0, 0.0]));
    let before = scene.terrain().edits.len();
    scene.dig(STEM, 0.5);
    assert_eq!(scene.voxels(), [BLOCK]);
    assert!(!scene.solid([0.0, 4.0, 0.0]), "it left the ground");
    assert_eq!(scene.terrain().edits.len(), before + 2, "a dig and a fall");

    // It is where it was, whole.
    let [id] = scene.falling()[..] else {
        panic!("{:?}", scene.falling());
    };
    let body = scene.fallen().body(id).unwrap();
    let middle = body.at.to_world(body.weight.centre.as_dvec3());
    assert!(middle.distance(DVec3::Y * 4.0) < 1e-3, "{middle}");
    assert!((body.weight.mass / body.weight.mass.round() - 1.0).abs() < 1e-3);
    assert_eq!((body.velocity, body.gravity), (glam::Vec3::ZERO, 1.0));

    // At rest nobody is told of it, until it is dug under.
    scene.lands(id, 1.0);
    scene.play();
    assert!(scene.falling().is_empty());
    scene.dig([0.0, 1.5, 0.0], 0.5);
    assert_eq!(scene.falling(), [id]);

    // The dig under the block undone, and the others with it.
    let keys = scene.terrain().edits.keys_from(before);
    assert!(scene.change(|terrain| terrain.edits.remove(&keys)));
    scene.play();
    assert!(scene.voxels().is_empty() && scene.solid([0.0, 4.0, 0.0]));
    assert!(scene.terrain().fallen.is_empty());
}

/// What draws a piece hears of its shape before it is out of the ground, and
/// of a level that may drop some before the game begins.
#[cfg(feature = "gpu")]
#[test]
fn a_piece_is_told_of_before_it_falls() {
    let mut scene = Scene::new(block());
    let frame = |scene: &Scene| {
        let payload = crate::bodies::publish_payload(&scene.world, &mut Vec::new())?;
        Some(payload.downcast_ref::<BodiesFrame>().unwrap().clone())
    };
    let first = frame(&scene).expect("a level whose ground may break");
    assert!(first.expects.is_some() && first.bodies.is_empty());
    scene.frame();
    let dig = cube(STEM, 0.6, VoxelBrushOp::Remove);
    append_edits(&mut scene.world, scene.terrain, vec![dig]).unwrap();
    let mut before = first;
    scene.until("the block never fell", |scene| {
        scene.frame();
        let now = frame(scene).unwrap();
        if let [block] = &now.bodies[..] {
            let told = before.coming.iter();
            assert_eq!(told.filter(|s| Arc::ptr_eq(s, &block.shape)).count(), 1);
            return true;
        }
        before = now;
        false
    });
}

#[test]
fn a_piece_breaks_where_it_is_dug_and_comes_back_with_the_level() {
    let mut scene = Scene::new(block());
    scene.play();
    scene.dig(STEM, 0.5);
    let [id] = scene.falling()[..] else {
        panic!("{:?}", scene.falling());
    };
    scene.lands(id, 1.0);
    // Through its middle, all across: two halves are left.
    let across = |n: i32| {
        let ball = |z: i32| VoxelBrushEdit {
            center: [0.0, 2.0 + f64::from(n) * 0.25, f64::from(z) * 0.25],
            radius: 0.4,
            shape: VoxelBrushShape::Sphere,
            op: VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        (-5..=5).map(ball).collect::<Vec<_>>()
    };
    let cut: Vec<_> = (-1..=9).flat_map(across).collect();
    append_edits(&mut scene.world, scene.terrain, cut).unwrap();
    scene.play();
    let halves = scene.voxels();
    assert_eq!(halves.len(), 2, "{halves:?}");
    assert!(halves[1] > BLOCK / 5 && halves[0] + halves[1] < BLOCK);
    for (n, id) in scene.falling().into_iter().enumerate() {
        scene.lands(id, 0.25 * (n + 1) as f64);
    }
    scene.play();

    let kept = scene.terrain().clone();
    assert_eq!(kept.fallen.len(), 2);
    assert!(kept.fallen.iter().all(|piece| piece.rests));
    let text = serde_json::to_string(&kept).unwrap();
    let again = Scene::new(serde_json::from_str(&text).unwrap());
    assert_eq!(again.voxels(), halves);
    assert_eq!(again.terrain().fallen, kept.fallen);
    let places = |scene: &Scene| {
        let state = scene.fallen();
        let state = state.state();
        let mut places: Vec<_> = state
            .there()
            .filter_map(|n| state.bodies.origin(n))
            .collect();
        places.sort_by(|a, b| a.position.y.total_cmp(&b.position.y));
        places
    };
    for (a, b) in places(&scene).into_iter().zip(places(&again)) {
        assert!(a.position.distance(b.position) < 1e-9, "{a:?} {b:?}");
    }
    assert!(again.falling().is_empty());
}

/// A block of eight materials, one in each eighth of it.
const EIGHTHS: [u32; 8] = [
    material::GRASS,
    material::DIRT,
    material::SAND,
    material::SNOW,
    material::GRAVEL,
    material::SANDSTONE,
    material::CLAY,
    material::BRICK,
];

/// Which eighth of the block at [0, 4, 0] a point is in.
fn eighth(at: DVec3) -> usize {
    usize::from(at.x > 0.0) | usize::from(at.y > 4.0) << 1 | usize::from(at.z > 0.0) << 2
}

/// Every voxel of the only piece is of the material that was where it is now,
/// `dropped` metres above.
fn assert_materials(scene: &Scene, dropped: f64) {
    let fallen = scene.fallen();
    let state = fallen.state();
    let pieces: Vec<_> = state.there().collect();
    let [n] = pieces[..] else {
        panic!("{pieces:?}");
    };
    let (place, shape, scale) = state.bodies.placed(n).unwrap();
    let voxel = shape.body.voxel();
    let [low, high] = shape
        .body
        .bounds()
        .unwrap()
        .map(|corner| (corner / voxel).round().as_ivec3());
    let mut found = [0; 8];
    for z in low.z..high.z {
        for y in low.y..high.y {
            for x in low.x..high.x {
                let cell = IVec3::new(x, y, z);
                let Some(of) = shape.body.material(cell) else {
                    continue;
                };
                let middle = (cell.as_dvec3() + DVec3::splat(0.5)) * voxel * scale;
                let was = place.to_world(middle) + DVec3::Y * dropped;
                let expected = EIGHTHS[eighth(was)];
                assert_eq!(u32::from(of), expected, "{cell} was at {was}");
                found[eighth(was)] += 1;
            }
        }
    }
    assert_eq!(found, [BLOCK / 8; 8]);
}

/// The voxels of a piece keep their materials, each where it was: as it
/// falls, where it comes to rest and when the level is read again.
#[test]
fn a_fallen_piece_keeps_the_material_of_each_voxel() {
    let mut terrain = block();
    let eighths = (0..8usize).map(|n| {
        let side = |bit: usize| if n & bit == 0 { -0.5 } else { 0.5 };
        let mut part = cube([side(1), 4.0 + side(2), side(4)], 0.5, VoxelBrushOp::Add);
        part.material = EIGHTHS[n];
        part
    });
    terrain.edits.extend(0, eighths);
    let mut scene = Scene::new(terrain);
    scene.play();
    scene.dig(STEM, 0.5);
    assert_eq!(scene.voxels(), [BLOCK]);
    assert_materials(&scene, 0.0);

    let [id] = scene.falling()[..] else {
        panic!("{:?}", scene.falling());
    };
    scene.lands(id, 1.0);
    scene.play();
    assert_materials(&scene, 1.0);

    let text = serde_json::to_string(scene.terrain()).unwrap();
    let again = Scene::new(serde_json::from_str(&text).unwrap());
    assert_materials(&again, 1.0);
}

#[test]
fn what_is_small_drops_and_is_gone_and_only_so_many_pieces_stay() {
    let mut terrain = block();
    // Crumbs of a voxel on stalks of one, and a row of small blocks on stems.
    let crumb = GROUND[1] + 0.625;
    for n in 0..4 {
        let x = 6.0 + f64::from(n) * 2.0;
        let stalk = stem([x + 0.125, 0.125], 0.125, crumb + 0.125);
        terrain.edits.extend(0, stalk);
        terrain.edits.extend(0, stem([x, 6.0], 0.25, 2.5));
        let small = cube([x, 3.0, 6.0], 0.5, VoxelBrushOp::Add);
        terrain.edits.push(0, small);
    }
    terrain.most_pieces = 3;
    let mut scene = Scene::new(terrain);
    scene.play();
    for n in 0..4 {
        let x = 6.0 + f64::from(n) * 2.0;
        scene.dig([x + 0.125, crumb - 0.25, 0.125], 0.1);
        assert_eq!(scene.fallen().state().shards.len(), 1, "crumb {n}");
        assert!(!scene.solid([x + 0.125, crumb, 0.125]));
        for _ in 0..95 {
            scene.frame();
        }
        assert_eq!(scene.fallen().state().shards.len(), 0, "crumb {n}");
    }
    assert!(scene.voxels().is_empty() && scene.falling().is_empty());
    for n in 0..4 {
        let x = 6.0 + f64::from(n) * 2.0;
        scene.dig([x, 2.25, 6.0], 0.25);
        assert_eq!(scene.voxels().len(), (n as usize + 1).min(3));
    }

    // A terrain that says so lets things hang.
    scene.change(|terrain| terrain.falling = false);
    scene.play();
    scene.dig(STEM, 0.5);
    assert!(scene.solid([0.0, 4.0, 0.0]) && scene.voxels().len() == 3);
}

/// What falls off smooth ground is smooth: what draws it hears of that before
/// anything falls, and physics is given its skin.
#[test]
fn a_piece_of_smooth_ground_is_smooth() {
    let mut terrain = block();
    terrain.surface = crate::component::VoxelSurface::Smooth;
    let mut scene = Scene::new(terrain);
    #[cfg(feature = "gpu")]
    {
        let payload = crate::bodies::publish_payload(&scene.world, &mut Vec::new()).unwrap();
        assert!(payload.downcast_ref::<BodiesFrame>().unwrap().smooth());
    }
    scene.play();
    scene.dig([0.0, 2.25, 0.0], 0.75);
    let [id] = scene.falling()[..] else {
        panic!("{:?}", scene.falling());
    };
    let body = scene.fallen().body(id).unwrap();
    assert!(!body.cells.skin.is_empty() && !body.cells.cells.is_empty());
    let middle = body.at.to_world(body.weight.centre.as_dvec3());
    assert!(middle.distance(DVec3::Y * 4.0) < 0.1, "{middle}");
}

/// The edits of another server that had the same and then made `edits`.
fn others(scene: &Scene, edits: Vec<VoxelBrushEdit>) -> VoxelEditJournal {
    let text = serde_json::to_string(&scene.terrain().edits).unwrap();
    let mut journal: VoxelEditJournal = serde_json::from_str(&text).unwrap();
    crate::write_edits(&mut journal, edits);
    journal
}

fn hear(scene: &mut Scene, from: &VoxelEditJournal) {
    let mut all = Vec::new();
    let has = scene.terrain().edits.counts().clone();
    let has = |author| has.get(&author).copied().unwrap_or(0);
    from.entries_since(has, |entries| all.push(entries));
    let all = all.iter().map(|entries| helio_voxel_data::Entries {
        author: entries.author,
        first: entries.first,
        count: entries.count,
        bytes: &entries.bytes[..],
    });
    let terrain = scene.terrain;
    crate::world::change_edits(&mut scene.world, terrain, |journal| journal.merge(all)).unwrap();
}

/// How many of a terrain's edits take something out of the ground.
fn fells(scene: &Scene) -> usize {
    let edits = scene.terrain().edits.iter_from(0);
    edits.filter(|edit| edit.op == VoxelBrushOp::Fell).count()
}

/// An edit that lands before the one that took a piece out changes its number
/// and not the piece, and one that a `Fell` was made with drops it here too.
#[test]
fn a_piece_falls_whatever_comes_before_the_edit_that_took_it_out() {
    let mut there = Scene::new(block());
    let mut here = Scene::new(block());
    there.play();
    here.play();
    // Both go on at once: one far off, for longer, the other at the stem.
    let far = |n: i32| cube([60.0 + f64::from(n), 0.0, 0.0], 0.5, VoxelBrushOp::Remove);
    let far = others(&here, (0..3).map(far).collect());
    there.dig(STEM, 0.5);
    assert_eq!((there.voxels(), fells(&there)), (vec![BLOCK], 1));
    let journal = there.terrain().edits.clone();

    hear(&mut there, &far);
    there.play();
    assert_eq!((there.voxels(), fells(&there)), (vec![BLOCK], 1));
    assert_eq!(there.terrain().fallen.len(), 1);

    // Who has the far ones first hears of the dig and the fall between them.
    hear(&mut here, &far);
    here.play();
    hear(&mut here, &journal);
    here.play();
    assert_eq!(here.terrain().edits, there.terrain().edits);
    assert_eq!((here.voxels(), fells(&here)), (vec![BLOCK], 1));
    assert!(!here.solid([0.0, 4.0, 0.0]));

    // It comes back with the level, by its name and by an old level's number.
    let kept = there.terrain().clone();
    let mut edits = kept.edits.iter_from(0);
    let at = edits
        .position(|edit| edit.op == VoxelBrushOp::Fell)
        .unwrap();
    let mut old = serde_json::to_value(&kept).unwrap();
    old["fallen"][0]["edit"] = serde_json::json!(at);
    for level in [serde_json::to_value(&kept).unwrap(), old] {
        let mut again = Scene::new(serde_json::from_value(level).unwrap());
        assert_eq!(again.voxels(), [BLOCK]);
        again.play();
        assert_eq!(again.terrain().fallen[0].edit, kept.fallen[0].edit);
    }
}

/// Two digs that cut a block loose only together: the server whose dig comes
/// later looks again, and only it.
#[test]
fn one_of_two_servers_finds_what_both_cut_loose() {
    // The block is on two stems.
    let mut terrain = VoxelTerrainComponent::plane(256.0);
    terrain.voxel_size = 0.25;
    let stems = [-1.5, 1.5].map(|x| [x, 0.0]);
    let beam = (-4..=4).map(|n| cube([f64::from(n) * 0.5, 3.5, 0.0], 0.5, VoxelBrushOp::Add));
    let stood = stems.into_iter().flat_map(|at| stem(at, 0.5, 3.0));
    terrain.edits.extend(0, stood.chain(beam));
    let digs = [-1.5, 1.5].map(|x| cube([x, 2.5, 0.0], 0.5, VoxelBrushOp::Remove));

    let mut scenes = [Scene::new(terrain.clone()), Scene::new(terrain)];
    for (scene, dig) in scenes.iter_mut().zip(digs) {
        scene.play();
        append_edits(&mut scene.world, scene.terrain, vec![dig]).unwrap();
        scene.play();
        assert_eq!(fells(scene), 0, "it is on the other stem");
    }
    let [a, b] = &mut scenes;
    let of = [&*a, &*b].map(|scene| scene.terrain().edits.clone());
    hear(a, &of[1]);
    hear(b, &of[0]);
    a.play();
    b.play();
    let found = [fells(a), fells(b)];
    let later = usize::from(of[1].last_key() > of[0].last_key());
    assert_eq!((found[later], found[1 - later]), (1, 0));
    let of = [&*a, &*b].map(|scene| scene.terrain().edits.clone());
    hear(a, &of[1]);
    hear(b, &of[0]);
    a.play();
    b.play();
    assert_eq!(a.terrain().edits, b.terrain().edits);
    assert_eq!((a.voxels().len(), a.voxels()), (1, b.voxels()));
}
