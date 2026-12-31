//! A field in a scene, as the game and physics use it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{DQuat, DVec3};
use pulsar_scene_model::{NewInstance, SceneWorldExt, SpawnObject, Transform, attachments};
use pulsar_scenedb::replication::SharedChangeTracker;
use pulsar_scenedb::{Entity, World};
use pulsar_solids::loose::{LooseBody, LooseId, LooseMoved, LooseSource};
use pulsar_solids::{Placement, Ray, Region};

use super::field::{self, Field};
use super::*;
use crate::runtime::VoxelWorlds;

struct Scene {
    world: World,
    worlds: VoxelWorlds,
    object: Entity,
    entity: Entity,
}

impl Scene {
    fn new(component: AsteroidFieldComponent) -> Self {
        let mut world = World::new();
        // As every scene: a change is what the worlds step for.
        world.attach_change_tracker(SharedChangeTracker::new());
        let object = world
            .spawn_object(SpawnObject::new("rocks").with_id("rocks"))
            .unwrap();
        let instance = NewInstance::new("AsteroidFieldComponent");
        let entity = attachments::spawn_instance(&mut world, object, instance).unwrap();
        world.insert(entity, component);
        let mut scene = Self {
            world,
            worlds: VoxelWorlds::default(),
            object,
            entity,
        };
        scene.settle();
        scene
    }

    fn settle(&mut self) {
        let until = Instant::now() + Duration::from_secs(60);
        while self.worlds.step(&mut self.world) {
            assert!(Instant::now() < until, "the rocks were never built");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn rocks(&self) -> Arc<Field> {
        Field::of(&self.world, self.entity).unwrap()
    }

    /// Where a ray from outside first meets a rock, how far along it.
    fn hit(&self) -> (DVec3, DVec3, u32) {
        let rocks = self.rocks();
        let way = DVec3::new(-1.0, 0.03, 0.02).normalize();
        (0..200)
            .find_map(|n| {
                let from = DVec3::new(500.0, f64::from(n) - 100.0, 0.0);
                let reach = 1000.0;
                let (distance, at) = rocks.first_rock(&Ray { from, way, reach })?;
                Some((from + way * distance, way, at.rock))
            })
            .unwrap()
    }
}

/// Rocks of blocks, and smooth ones.
const BOTH: [VoxelSurface; 2] = [VoxelSurface::Blocks, VoxelSurface::Smooth];

fn small() -> AsteroidFieldComponent {
    AsteroidFieldComponent {
        radius: 150.0,
        count: 60,
        smallest: 8.0,
        largest: 24.0,
        shapes: 4,
        voxel_size: 1.0,
        ..AsteroidFieldComponent::default()
    }
}

fn dig(scene: &mut Scene, at: DVec3, radius: f64) -> i64 {
    let met = edit(&mut scene.world, scene.entity, at, radius, 0).unwrap();
    scene.settle();
    met
}

#[test]
fn a_dig_changes_one_rock_and_can_be_undone() {
    BOTH.into_iter().for_each(dig_and_undo);
}

fn dig_and_undo(voxel_surface: VoxelSurface) {
    let mut scene = Scene::new(AsteroidFieldComponent {
        voxel_surface,
        ..small()
    });
    let rocks = scene.rocks();
    let count = rocks.len();
    assert!(count > 50, "{count}");
    let (at, way, rock) = scene.hit();
    let inside = at + way * 0.5;
    assert_eq!(rocks.at(inside).unwrap().rock, rock);

    let others = |rocks: &Field| -> Vec<_> {
        (0..count as u64)
            .filter(|&n| n != u64::from(rock))
            .filter_map(|n| LooseSource::body(rocks, id(rocks, n)))
            .map(|body| (body.at, body.weight.mass))
            .collect()
    };
    let before = others(&rocks);
    let weighed = |rocks: &Field| {
        let body = LooseSource::body(rocks, id(rocks, rock.into())).unwrap();
        body.weight.mass
    };
    let mass = weighed(&rocks);
    assert_eq!(dig(&mut scene, at, 3.0), 1);
    assert!(rocks.at(inside).is_none(), "dug");
    assert!(weighed(&rocks) < mass);
    assert_eq!(others(&rocks), before, "the rest are as they were");

    // What a level keeps makes the same rock again.
    let saved = serde_json::to_value(
        scene
            .world
            .get::<AsteroidFieldComponent>(scene.entity)
            .unwrap(),
    )
    .unwrap();
    let loaded = Scene::new(serde_json::from_value(saved).unwrap());
    assert_eq!(weighed(&loaded.rocks()), weighed(&rocks));

    scene
        .world
        .get_mut::<AsteroidFieldComponent>(scene.entity)
        .unwrap()
        .edits = journal::RockEdits::default();
    scene.settle();
    assert_eq!(rocks.at(inside).unwrap().rock, rock);
    assert!((weighed(&rocks) / mass - 1.0).abs() < 1.0e-5);
}

/// The name physics has for rock `n`: from what is near it.
fn id(rocks: &Field, n: u64) -> LooseId {
    let mut all = Vec::new();
    rocks.near(&Region::EVERYWHERE, &mut all);
    all.into_iter()
        .find(|id| id.0 & u64::from(u32::MAX) == n)
        .unwrap()
}

/// Version 1 listed the edits bare, in the order they were made.
#[test]
fn a_field_saved_before_shared_edits_keeps_its_edits() {
    use pulsar_world_registry::schema::Versioned;
    let edits = serde_json::json!([
        { "rock": 3, "centre": [1.5, -2.0, 0.25], "radius": 2.0, "material": 0 },
        { "rock": 0, "centre": [0.0, 4.0, 0.0], "radius": 1.5, "material": 2 },
    ]);
    let mut data = serde_json::json!({ "seed": 7, "edits": edits });
    assert_eq!(
        AsteroidFieldComponent::SCHEMA.upgrade(&mut data),
        Ok(Some(1))
    );
    let loaded: AsteroidFieldComponent = serde_json::from_value(data).unwrap();
    assert_eq!(loaded.seed, 7);
    assert_eq!(serde_json::to_value(&loaded.edits).unwrap(), edits);
}

/// A rock cut in two is two, where it was, that weigh what it did but for
/// the cut.
#[test]
fn a_rock_cut_through_is_two() {
    BOTH.into_iter().for_each(cut_through);
}

fn cut_through(voxel_surface: VoxelSurface) {
    let mut scene = Scene::new(AsteroidFieldComponent {
        voxel_surface,
        count: 1,
        radius: 10.0,
        smallest: 24.0,
        largest: 24.0,
        shapes: 1,
        ..small()
    });
    let rocks = scene.rocks();
    let mut all = Vec::new();
    rocks.near(&Region::EVERYWHERE, &mut all);
    let whole = rocks.body(all[0]).unwrap();
    let middle = whole.at.to_world(whole.weight.centre.as_dvec3());
    // Balls that leave no way through the plane across its y.
    let along = DVec3::Y;
    for x in -7..=7 {
        for z in -7..=7 {
            let aside = DVec3::new(f64::from(x), 0.0, f64::from(z)) * 2.0;
            dig(&mut scene, middle + aside, 1.8);
        }
    }
    assert!(rocks.len() >= 2, "{} parts", rocks.len());
    all.clear();
    rocks.near(&Region::EVERYWHERE, &mut all);
    let parts: Vec<_> = all.iter().map(|&id| rocks.body(id).unwrap()).collect();
    let mass: f32 = parts.iter().map(|part| part.weight.mass).sum();
    assert!((0.5..0.95).contains(&(mass / whole.weight.mass)), "{mass}");
    let sides = parts.iter().map(|part| {
        let centre = part.at.to_world(part.weight.centre.as_dvec3());
        (centre - middle).dot(along)
    });
    let (low, high) = sides.fold((0.0f64, 0.0f64), |(l, h), s| (l.min(s), h.max(s)));
    assert!(low < -2.0 && high > 2.0, "{low} {high}");
}

#[test]
fn rocks_turn_while_the_game_runs_and_go_on_from_where_physics_left_them() {
    let mut scene = Scene::new(small());
    let rocks = scene.rocks();
    let name = id(&rocks, 3);
    let start = rocks.body(name).unwrap();
    field_runs(&mut scene, 10.0);
    let turned = rocks.body(name).unwrap();
    let middle =
        |body: &pulsar_solids::loose::LooseBody| body.at.to_world(body.weight.centre.as_dvec3());
    assert!(middle(&start).distance(middle(&turned)) < 1.0e-6);
    let angle = start.at.rotation.angle_between(turned.at.rotation);
    let said = f64::from(start.spin.length()) * 10.0;
    assert!((angle - said).abs() < 1.0e-3, "{angle} {said}");

    let left = |at: Placement, left: bool| LooseMoved {
        id: name,
        at,
        velocity: glam::Vec3::X,
        spin: glam::Vec3::ZERO,
        rests: false,
        left,
    };
    let there = Placement {
        position: start.at.position + 40.0,
        rotation: DQuat::from_rotation_x(1.0),
    };
    rocks.moved(&[left(there, false)]);
    field_runs(&mut scene, 1.0);
    let held = rocks.body(name).unwrap();
    assert!(held.at.position.distance(there.position) < 1.0e-6, "held");
    // The field's object moves: what physics has does not.
    scene
        .world
        .get_mut::<Transform>(scene.object)
        .unwrap()
        .get_mut()
        .position = [5.0, 6.0, 7.0];
    scene.settle();
    let held = rocks.body(name).unwrap();
    assert!(held.at.position.distance(there.position) < 1.0e-6, "held");
    rocks.moved(&[left(there, true)]);
    field_runs(&mut scene, 2.0);
    let free = rocks.body(name).unwrap();
    // At a metre a second, of which it loses the field's drag.
    let drag = f64::from(small().drag);
    let on = there.position + DVec3::X * (1.0 - (-drag * 2.0).exp()) / drag;
    assert!(free.at.position.distance(on) < 1.0e-5, "{free:?}");
    for _ in 0..60 {
        field_runs(&mut scene, 1.0);
    }
    let free = rocks.body(name).unwrap();
    let gone = free.at.position.distance(there.position);
    assert_eq!(free.velocity, glam::Vec3::ZERO);
    assert!((4.0..=1.0 / drag).contains(&gone), "{gone}");
    let mut near = Vec::new();
    rocks.near(&Region::around(middle(&free), DVec3::ONE), &mut near);
    assert!(near.contains(&name));
}

fn field_runs(scene: &mut Scene, seconds: f32) {
    for (_, field) in field::fields(&scene.world) {
        field.advance(seconds);
    }
}

/// Where a dug rock is follows from what was dug and for how long it turns, not
/// from when it was dug: who hears of it late has it where the others do.
#[test]
fn a_dug_rock_is_where_it_is_whenever_it_was_dug() {
    let [mut early, mut late] = [Scene::new(small()), Scene::new(small())];
    let half = |rock: u32| RockEdit {
        rock,
        centre: [6.0, 0.0, 0.0],
        radius: 6.0,
        material: 0,
    };
    let write = |scene: &mut Scene, edits: Vec<RockEdit>| {
        append_rock_edits(&mut scene.world, scene.entity, edits).unwrap();
        scene.settle();
    };
    let of = |scene: &Scene, rock: u64| {
        let rocks = scene.rocks();
        rocks.body(id(&rocks, rock)).unwrap()
    };
    let whole = of(&early, 3);
    write(&mut early, vec![half(3)]);
    let dug = of(&early, 3);
    let is_at = |one: &LooseBody, other: &LooseBody| {
        one.at.position.distance(other.at.position) < 1.0e-6
            && one.at.rotation.angle_between(other.at.rotation) < 1.0e-6
    };
    assert!(is_at(&dug, &whole));
    let moved = dug.weight.centre.distance(whole.weight.centre);
    assert!(
        moved > 0.2 && dug.velocity.length() > 0.0,
        "its middle is another"
    );
    for _ in 0..40 {
        for scene in [&mut early, &mut late] {
            field_runs(scene, 1.0);
        }
    }
    write(&mut late, vec![half(3)]);
    let (one, other) = (of(&early, 3), of(&late, 3));
    assert!(is_at(&one, &other));
    // What physics looks for where its middle is, it finds.
    let middle = one.at.to_world(one.weight.centre.as_dvec3());
    let mut near = Vec::new();
    let rocks = early.rocks();
    rocks.near(&Region::around(middle, DVec3::splat(0.1)), &mut near);
    assert!(near.contains(&id(&rocks, 3)));
}

/// An edit that others made before one made here comes to the same rocks, and
/// leaves the pieces of other rocks alone.
#[test]
fn an_edit_that_comes_late_is_in_its_place() {
    let [mut one, mut other] = [Scene::new(small()), Scene::new(small())];
    let ball = |rock, x: f32, material| RockEdit {
        rock,
        centre: [x, 0.0, 0.0],
        radius: 3.0,
        material,
    };
    let write = |scene: &mut Scene, edits: Vec<RockEdit>| {
        append_rock_edits(&mut scene.world, scene.entity, edits).unwrap();
        scene.settle();
    };
    write(&mut one, vec![ball(1, 0.0, 0), ball(2, 1.0, 0)]);
    write(&mut other, vec![ball(1, 1.0, 3)]);
    let edits = |scene: &Scene| {
        let field = scene.world.get::<AsteroidFieldComponent>(scene.entity);
        field.unwrap().edits.clone()
    };
    let (of_one, of_other) = (edits(&one), edits(&other));
    for (scene, had, news) in [
        (&mut one, &of_one, &of_other),
        (&mut other, &of_other, &of_one),
    ] {
        let mut all = Vec::new();
        news.since(had.heads(), &mut |entries| all.push(entries));
        let field = scene.world.get_mut::<AsteroidFieldComponent>(scene.entity);
        field.unwrap().edits.merge(&all).unwrap();
        scene.settle();
    }
    assert_eq!(edits(&one), edits(&other));
    let weights = |scene: &Scene| -> Vec<f32> {
        let rocks = scene.rocks();
        let mass = |n| rocks.body(id(&rocks, n)).unwrap().weight.mass;
        (0..4).map(mass).collect()
    };
    assert_eq!(weights(&one), weights(&other));
    assert_eq!(one.rocks().len(), other.rocks().len());
}

/// The oldest is right between servers. A player follows the server, but not
/// one that has just started.
#[test]
fn rocks_turn_as_long_as_the_others_say() {
    use pulsar_class::replication::mirror_server;
    use turning::{LATE, hear, hear_server, news, now};
    let [mut old, mut young] = [Scene::new(small()), Scene::new(small())];
    let age = |scene: &Scene| scene.rocks().age().unwrap();
    field_runs(&mut old, 90.0);
    field_runs(&mut young, 1.0);
    let of_young = now(&young.world).unwrap();
    hear(&old.world, &of_young).unwrap();
    assert!((age(&old) - 90.0).abs() < 1.0e-6);
    let of_old = now(&old.world).unwrap();
    hear(&young.world, &of_old).unwrap();
    assert!((age(&young) - 90.0).abs() < 1.0e-6);
    // It is the same to say until some time went by, and then what is so.
    field_runs(&mut old, 1.0);
    assert_eq!(now(&old.world), Some(of_old));
    field_runs(&mut old, 1.5);
    let mut told = Vec::new();
    news(&old.world, false, &mut |key, bytes| told.push((key, bytes)));
    assert_eq!(told.len(), 1);
    news(&old.world, false, &mut |_, _| panic!("nothing is new"));

    let mut player = Scene::new(small());
    mirror_server(&mut player.world, 1);
    let (key, bytes) = &told[0];
    assert!(!hear_server(&mut player.world, key + 1, bytes).unwrap());
    assert!(hear_server(&mut player.world, *key, bytes).unwrap());
    assert!((age(&player) - 92.5).abs() < 1.0e-6);
    // The server fell behind; another one began.
    for (said, is) in [(90.0f64, 90.0), (90.0 + LATE / 2.0, 90.0), (0.0, 90.0)] {
        hear_server(&mut player.world, *key, &said.to_le_bytes()).unwrap();
        assert!((age(&player) - is).abs() < 1.0e-6, "{said}");
    }
}

/// `near`, by the grid, is what looking at every rock finds.
#[test]
fn near_finds_what_is_near() {
    let scene = Scene::new(small());
    let rocks = scene.rocks();
    let mut all = Vec::new();
    rocks.near(&Region::EVERYWHERE, &mut all);
    assert_eq!(all.len(), rocks.len());
    let bodies: Vec<_> = all
        .iter()
        .map(|&id| (id, rocks.body(id).unwrap()))
        .collect();
    let mut found = 0;
    for n in 0..100 {
        let at = DVec3::new(
            f64::from(n * 37 % 300),
            f64::from(n * 53 % 300),
            f64::from(n * 71 % 300),
        );
        let region = Region::around(at - 150.0, DVec3::splat(12.0));
        let mut near = Vec::new();
        rocks.near(&region, &mut near);
        found += near.len();
        for (id, body) in &bodies {
            // A cell of it is in the region.
            let cell = f64::from(body.cell);
            let there = body.cells.cells.iter().any(|c| {
                let p = body.at.to_world((c.as_dvec3() + 0.5) * cell);
                p.cmpge(region.min).all() && p.cmple(region.max).all()
            });
            assert!(!there || near.contains(id), "{id:?}");
        }
    }
    assert!(found > 10, "{found}");
}

/// Rocks change between blocks and smooth ones where they are, weigh about
/// the same, and a smooth one is met by physics at its skin, inside which its
/// whole cells lie.
#[test]
fn rocks_are_blocks_or_smooth_as_the_field_says() {
    let mut scene = Scene::new(small());
    let first = |scene: &Scene| {
        let rocks = scene.rocks();
        rocks.body(id(&rocks, 0)).unwrap()
    };
    let blocks = first(&scene);
    assert!(blocks.cells.skin.is_empty());
    scene
        .world
        .get_mut::<AsteroidFieldComponent>(scene.entity)
        .unwrap()
        .voxel_surface = VoxelSurface::Smooth;
    scene.settle();
    let smooth = first(&scene);
    let ratio = smooth.weight.mass / blocks.weight.mass;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    let skin = smooth.cells.skin.iter().flat_map(|part| &part.vertices);
    let far = |points: &mut dyn Iterator<Item = glam::Vec3>| {
        points
            .map(|p| (p * smooth.cell - smooth.weight.centre).length())
            .fold(0.0, f32::max)
    };
    let out = far(&mut skin.copied());
    let inner = far(&mut smooth.cells.cells.iter().map(|c| c.as_vec3() + 0.5));
    assert!(
        inner < out && out - inner < 3.0 * smooth.cell,
        "{inner} {out}"
    );
}

/// What a field of the largest rocks, 256 voxels across, takes to make, of
/// blocks and smooth.
#[test]
#[ignore = "benchmark"]
fn what_large_rocks_cost() {
    use helio_voxel_world::body::{VoxelBody, rock::RockRecipe};
    for voxels in BOTH {
        let took = |what: &str, since: Instant| {
            let ms = since.elapsed().as_secs_f64() * 1e3;
            println!("{voxels:?} {what}: {ms:.1} ms");
        };
        let start = Instant::now();
        let body = VoxelBody::rock(RockRecipe {
            seed: 7,
            size: 128.0,
            voxel: 0.5,
            roughness: 0.6,
            craters: 0.4,
            surface: material::REGOLITH as u8,
            inside: material::STONE as u8,
            ore: material::BASALT as u8,
            ore_share: 0.08,
            voxels: voxels.into(),
        });
        took("made", start);
        let start = Instant::now();
        body.make_trees();
        took("trees", start);
        let start = Instant::now();
        let shape = crate::bodies::Shape::new(body).unwrap();
        took("weighed", start);
        let start = Instant::now();
        let cells = shape.cells();
        took("shape for physics", start);
        let skin: usize = cells.skin.iter().map(|part| part.triangles.len()).sum();
        println!("  {} cells, {skin} triangles", cells.cells.len());
        let start = Instant::now();
        let mut dug = (*shape.body).clone();
        took("copied", start);
        let start = Instant::now();
        let [_, top] = dug.bounds().unwrap();
        assert!(
            !dug.ball(DVec3::new(0.0, top.y - 4.0, 0.0), 6.0, None)
                .is_empty()
        );
        took("dug", start);
        let dug = crate::bodies::Shape::cut_from(dug, Some(&shape)).unwrap();
        let start = Instant::now();
        let again = dug.cells();
        took("shape for physics after the dig", start);
        let same = again
            .skin
            .iter()
            .filter(|part| cells.skin.iter().any(|p| Arc::ptr_eq(p, part)));
        println!(
            "  {} of {} parts are the same",
            same.count(),
            again.skin.len()
        );
    }
}
