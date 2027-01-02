//! Volumes (docs/chunk-octree.md#volumes): worlds placed by f64 transforms
//! in one chunk world, against the CPU's casts in each world's own frame
//! (`Volumes`): a turned Earth far from the origin draws as in its own
//! frame, a moon and a ship-sized block draw beside a planet with the
//! nearest hit winning, a moving and spinning volume draws where it is each
//! frame, picks name the volume they hit, a turned volume is lit as in its
//! own frame, and volumes light each other: their sun shadows and the GI
//! probes' rays cross from one into another as CPU rays over every volume
//! do.
mod common;
#[path = "common/patience.rs"]
mod patience;
use common::{gpu, Gpu};
use glam::{DQuat, DVec3, Mat4, Vec3};
use helio_pass_voxel_planet::chunks::{Capacity, ChunkWorld, ResidencyConfig, VolumeId};
use helio_pass_voxel_planet::engine::{PickHit, PickResult, VolumeAnswers};
use helio_pass_voxel_planet::grid::Shape;
use helio_pass_voxel_planet::layers::TerrainLayers;
use helio_pass_voxel_planet::planet::Matter;
use helio_pass_voxel_planet::terrain::material;
use helio_pass_voxel_planet::{
    Brush, BrushOp, BrushShape, Cell, Planet, PlanetRecipe, VolumeTransform, Volumes, VoxelVolume,
};
use patience::Patience;
use std::sync::Arc;

const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;

/// The GI probes' finest spacing the tests place probes at: open ground's
/// (`GiSettings::probe_spacing` over terrain), whatever GI's default is.
const PROBE_SPACING: f64 = 1.0;

/// As `tests/chunks.rs`'s: parallel tests fit a 12 GB GPU.
const CAPACITY: Capacity = Capacity {
    chunks: 16384,
    detail_pages: 16384,
    footprints: 1024,
    bricks: 65536,
    counters: false,
};

/// A camera in the world (eye in world coordinates, its axes the world's).
#[derive(Clone, Copy)]
struct Camera {
    eye: DVec3,
    forward: Vec3,
    up: Vec3,
    size: [u32; 2],
}

impl Camera {
    /// A camera at `eye` looking along `forward` in volume frame `t`
    /// (`up` there), placed in the world.
    fn placed(t: &VolumeTransform, eye: DVec3, forward: DVec3, up: DVec3, size: [u32; 2]) -> Self {
        Self {
            eye: t.to_world(eye),
            forward: t.dir_to_world(forward).normalize().as_vec3(),
            up: t.dir_to_world(up).normalize().as_vec3(),
            size,
        }
    }

    fn view_proj(&self) -> Mat4 {
        let up = if self.forward.dot(self.up).abs() > 0.99 {
            self.up.any_orthonormal_vector()
        } else {
            self.up
        };
        let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, self.forward, up);
        let proj =
            helio_core::depth::perspective(FOV_Y, self.size[0] as f32 / self.size[1] as f32, 0.05);
        proj * view
    }

    /// The ray through pixel (x, y)'s centre (world).
    fn pixel_dir(&self, view_proj: Mat4, x: u32, y: u32) -> DVec3 {
        let ndc = glam::Vec4::new(
            (x as f32 + 0.5) / self.size[0] as f32 * 2.0 - 1.0,
            1.0 - (y as f32 + 0.5) / self.size[1] as f32 * 2.0,
            0.5,
            1.0,
        );
        let w = view_proj.inverse() * ndc;
        (w.truncate() / w.w).as_dvec3().normalize()
    }

    fn pixel_angle(&self) -> f64 {
        2.0 * f64::from((FOV_Y * 0.5).tan()) / f64::from(self.size[1])
    }

    fn config(&self) -> ResidencyConfig {
        let mut config = ResidencyConfig {
            footprints_per_frame: 512,
            generate_ms: None,
            ..Default::default()
        };
        config.plan.pixel_angle = self.pixel_angle();
        config
    }

    fn cone(&self) -> helio_pass_voxel_planet::chunks::residency::View {
        let tan_y = f64::from((FOV_Y * 0.5).tan());
        let tan_x = tan_y * f64::from(self.size[0]) / f64::from(self.size[1]);
        helio_pass_voxel_planet::chunks::residency::View {
            forward: self.forward.as_dvec3(),
            cos_half: (tan_x * tan_x + tan_y * tan_y).sqrt().atan().cos(),
        }
    }
}

/// A chunk world of several volumes and its frame counter.
/// A tool's picks waiting to be copied (request id, view point 0..1 from
/// the top left) and the inbox they are answered into.
#[derive(Default)]
struct Picks {
    waiting: Vec<(u64, [f32; 2])>,
    answers: Arc<VolumeAnswers>,
}

impl Picks {
    /// The answers so far.
    fn results(&self) -> Vec<PickResult> {
        self.answers.take()
    }
}

struct Scene {
    world: ChunkWorld,
    ids: Vec<VolumeId>,
    frame: u64,
    /// The direction to the sun (world).
    sun: Vec3,
    last: Option<Mat4>,
    /// Frames draw the sun's occlusion pages before the volumes, as the
    /// pass does.
    sun_occlusion: bool,
}

impl Scene {
    fn new(gpu: &Gpu, volumes: &Volumes) -> Self {
        Self::with_capacity(gpu, volumes, CAPACITY)
    }

    fn with_capacity(gpu: &Gpu, volumes: &Volumes, capacity: Capacity) -> Self {
        let mut world = ChunkWorld::with_capacity(&gpu.device, &gpu.queue, capacity);
        // The volumes added, then their pipelines compiled off the frame
        // (each form's, the passes lighting across volumes), timed.
        let ids = volumes
            .volumes
            .iter()
            .map(|v| world.add_volume(v.id, &v.planet, v.transform))
            .collect();
        let clock = std::time::Instant::now();
        world
            .wait_for_pipelines()
            .expect("the volumes' pipelines compile");
        eprintln!(
            "pipelines compiled in {:.1} s",
            clock.elapsed().as_secs_f64()
        );
        Self {
            world,
            ids,
            frame: 0,
            sun: Vec3::new(0.3, 0.8, 0.4).normalize(),
            last: None,
            sun_occlusion: false,
        }
    }

    /// The volumes' transforms now.
    fn place(&mut self, volumes: &Volumes) {
        for (id, v) in self.ids.iter().zip(&volumes.volumes) {
            self.world.set_transform(*id, v.transform);
        }
    }

    /// One frame: residency, the draw, `picks` copied; its residency.
    fn frame(
        &mut self,
        gpu: &Gpu,
        camera: &Camera,
        picks: Option<&mut Picks>,
    ) -> helio_pass_voxel_planet::chunks::UpdateStats {
        let view_proj = camera.view_proj();
        let prev = self.last.replace(view_proj).unwrap_or(view_proj);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        let stats = self.world.update(
            &mut recorder,
            camera.eye,
            DVec3::ZERO,
            Some(camera.cone()),
            self.frame,
            &camera.config(),
        );
        if self.sun_occlusion {
            self.world
                .draw_sun_occlusion(&mut recorder, self.frame, camera.eye, self.sun);
        }
        self.world.draw(
            &mut recorder,
            self.frame,
            camera.eye,
            view_proj,
            prev,
            [glam::Vec2::ZERO; 2],
            0.05,
            self.sun,
            camera.size,
            None,
        );
        if let Some(picks) = picks {
            let taken = self
                .world
                .copy_picks(&mut recorder, &picks.waiting, &picks.answers);
            picks.waiting.drain(..taken);
        }
        drop(recorder);
        gpu.queue.submit([encoder.finish()]);
        self.world.submitted();
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        self.frame += 1;
        stats
    }

    /// Frames until residency settles; every pixel's hit then.
    fn settle(&mut self, gpu: &Gpu, camera: &Camera) -> Vec<Option<PickHit>> {
        let started = self.frame;
        let mut patience = Patience::new();
        loop {
            let stats = self.frame(gpu, camera, None);
            if self.world.settled() {
                break;
            }
            if (self.frame - started).is_multiple_of(500) {
                eprintln!(
                    "frame {}: volumes (id, tag, resident, drawn, waiting) {:?}; {stats:?}",
                    self.frame - started,
                    self.world.volume_stats()
                );
            }
            patience.wait(&self.world, &stats);
        }
        eprintln!(
            "settled in {} frames: {} chunks drawn",
            self.frame - started,
            self.world.chunk_count()
        );
        self.world.read_hits()
    }
}

/// How drawn hits compare with the CPU's nearest over the volumes: pixels
/// compared, mismatched, and compared by volume (`Volumes::volumes` order).
#[derive(Debug, Default)]
struct Agreement {
    compared: usize,
    mismatched: usize,
    by_volume: Vec<usize>,
    /// Pixels whose drawn hit is in another volume than the CPU's (or none
    /// where it has one, or the reverse), of those checked coarsely.
    other_volume: usize,
    coarse: usize,
}

/// Drawn hits against CPU casts (`Volumes::raycast`, each in its world's
/// frame) at every second pixel. A hit within the level-0 range of its
/// volume (cells of a pixel or more) must be drawn at level 0 in the same
/// volume at the same cell (or its neighbour across an edge the ray runs
/// along) and distance; one past it but within the casts' reach (the
/// farthest volume's level-0 range), in the same volume within a few of the
/// drawn level's cells. Past the casts' reach a drawn hit must lie in the
/// bounds of the volume it names, along the ray.
fn compare(hits: &[Option<PickHit>], volumes: &Volumes, camera: &Camera) -> Agreement {
    let view_proj = camera.view_proj();
    let mut out = Agreement {
        by_volume: vec![0; volumes.volumes.len()],
        ..Default::default()
    };
    let near_of = |v: &VoxelVolume| 0.7 * v.planet.grid().voxel_size() / camera.pixel_angle();
    let reach = volumes.volumes.iter().map(near_of).fold(0.0, f64::max);
    for y in (0..camera.size[1]).step_by(2) {
        for x in (0..camera.size[0]).step_by(2) {
            let dir = camera.pixel_dir(view_proj, x, y);
            let cpu = volumes.raycast(camera.eye, dir, reach, Matter::All);
            let drawn = hits[(y * camera.size[0] + x) as usize];
            let Some(cpu) = cpu else {
                // Past the casts' reach: the named volume's bounds hold the
                // drawn hit.
                out.coarse += 1;
                let plausible = drawn.is_none_or(|h| {
                    h.distance >= reach * 0.99
                        && volumes
                            .volumes
                            .iter()
                            .filter(|v| v.id == h.volume)
                            .any(|v| {
                                let r = helio_pass_voxel_planet::volume::bounding_radius(&v.planet)
                                    .unwrap_or(f64::INFINITY);
                                helio_pass_voxel_planet::volume::ray_ball(
                                    camera.eye,
                                    dir,
                                    v.transform.position,
                                    r,
                                )
                                .is_some_and(|(enter, leave)| {
                                    h.distance >= enter - 1.0 && h.distance <= leave + 1.0
                                })
                            })
                });
                if !plausible && out.other_volume < 4 {
                    eprintln!("pixel {x},{y}: drawn {drawn:?} past the casts' reach");
                }
                out.other_volume += usize::from(!plausible);
                continue;
            };
            let v = &volumes.volumes[cpu.index];
            let planet = &v.planet;
            let voxel = planet.grid().voxel_size();
            if cpu.hit.distance >= near_of(v) {
                out.coarse += 1;
                let same = drawn.is_some_and(|h| {
                    let cell = voxel * f64::from(1u32 << h.level);
                    h.volume == cpu.id
                        && (h.distance - cpu.hit.distance).abs()
                            <= 4.0 * cell + 1e-4 * cpu.hit.distance
                });
                if !same && out.other_volume < 4 {
                    eprintln!(
                        "pixel {x},{y}: drawn {drawn:?}, cpu volume {} at {} (coarse)",
                        cpu.id, cpu.hit.distance
                    );
                }
                out.other_volume += usize::from(!same);
                continue;
            }
            out.compared += 1;
            out.by_volume[cpu.index] += 1;
            let frame = if planet.grid().is_plane() {
                0.0
            } else {
                4.0 * 512.0 * voxel * voxel / planet.grid().radius()
            };
            // A ray along the edge between two solid cells meets both at
            // once: either is exact.
            let tie = |c: Cell| {
                c.face == cpu.hit.cell.face
                    && (c.i - cpu.hit.cell.i).abs()
                        + (c.j - cpu.hit.cell.j).abs()
                        + (c.k - cpu.hit.cell.k).abs()
                        == 1
                    && planet.solid(c)
            };
            let exact = drawn.is_some_and(|h| {
                h.volume == cpu.id
                    && h.level == 0
                    && (h.cell == cpu.hit.cell || tie(h.cell))
                    && (h.distance - cpu.hit.distance).abs()
                        <= 2e-3 + cpu.hit.distance * 1e-5 + frame
            });
            if !exact {
                out.mismatched += 1;
                if out.mismatched < 8 {
                    eprintln!(
                        "pixel {x},{y}: drawn {drawn:?}, cpu volume {} {:?} at {}",
                        cpu.id, cpu.hit.cell, cpu.hit.distance
                    );
                }
            }
        }
    }
    eprintln!("{out:?}");
    out
}

/// A land direction (surface above sea level) near `face` coordinates.
fn land(planet: &Planet, face: u8, fi: f64, fj: f64) -> DVec3 {
    let grid = planet.grid();
    let n = f64::from(grid.cells());
    for step in 0..400 {
        let a = fi + 0.013 * f64::from(step % 20);
        let b = fj + 0.017 * f64::from(step / 20);
        let (i, j) = ((a.fract() * n) as i32, (b.fract() * n) as i32);
        if planet.column_top(face, i, j, 0) > 40 {
            return grid.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
        }
    }
    panic!("no land found");
}

/// A transform far from the origin, turned about an oblique axis.
fn far_turned() -> VolumeTransform {
    VolumeTransform::new(
        DVec3::new(2.0e7, -1.3e7, 4.1e6),
        DQuat::from_axis_angle(DVec3::new(0.3, 0.8, -0.5).normalize(), 2.1),
    )
}

/// An Earth turned and moved 2.4e7 m from the origin draws its ground view
/// as an Earth at the origin does: level 0 at the same cells and distances
/// (the eye's f64 position, the frame's rotation and the chunks' frames
/// composed without losing the Earth's precision).
#[test]
fn a_turned_earth_far_from_the_origin_renders_exactly() {
    let Some(gpu) = gpu() else { return };
    let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let t = far_turned();
    let dir = land(&planet, 4, 0.37, 0.61);
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    let forward = (up.any_orthonormal_vector() - up * 0.35).normalize();
    let camera = Camera::placed(&t, eye, forward, up, [320, 180]);
    let volumes = Volumes::new(vec![VoxelVolume::new(3, planet, t)]);
    let mut scene = Scene::new(gpu, &volumes);
    let hits = scene.settle(gpu, &camera);
    let a = compare(&hits, &volumes, &camera);
    assert!(a.compared > 1000, "{a:?}");
    assert!(a.mismatched * 1000 <= a.compared, "{a:?}");
}

/// A ship-sized block: a 12.8 m plane of 0.1 m voxels, its ground a slab
/// 1.2 m thick, a cabin 2.4 m across on it.
fn block() -> Planet {
    let mut planet = Planet::new(PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 12.8,
        terrain: TerrainLayers::flat_at(1.2).source(3),
        ..Default::default()
    })
    .unwrap();
    planet
        .apply(Brush {
            center: [0.0, 2.4, 0.0],
            radius: 1.2,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::PLANKS,
            height: 0.0,
        })
        .unwrap();
    planet
}

/// A moon 600 km across, 0.5 m voxels, the Moon's ground. (A sphere keeps
/// about 1024 cells across a face at its coarsest level, all its roots
/// resident: a 10 km moon with the Moon's kilometres of relief held 30 000
/// root chunks.)
fn moon() -> Planet {
    Planet::new(PlanetRecipe {
        radius_m: 300_000.0,
        voxel_size_m: 0.5,
        terrain: TerrainLayers::moon().source(11),
        ..Default::default()
    })
    .unwrap()
}

/// A planet, a moon high over its horizon and a block hovering a few
/// metres in front of the eye, each placed and turned: every pixel is the
/// nearest volume's hit (the CPU's, in each one's frame), the block's and
/// the ground's exactly.
#[test]
fn a_planet_a_moon_and_a_block_draw_as_one_scene() {
    let Some(gpu) = gpu() else { return };
    let earth = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let dir = land(&earth, 4, 0.37, 0.61);
    let eye = earth.surface_point(dir, 3.0);
    let up = eye.normalize();
    let across = up.any_orthonormal_vector();
    // Looking out over the ground, a little down.
    let forward = (across - up * 0.15).normalize();
    // The moon 1 800 km away, high over the horizon, turned.
    let moon_at = eye + (across + up * 0.35).normalize() * 1_800_000.0;
    let moon = VoxelVolume::new(
        2,
        Arc::new(moon()),
        VolumeTransform::new(
            moon_at,
            DQuat::from_rotation_z(0.4) * DQuat::from_rotation_x(1.1),
        ),
    );
    // The block set into the ground 9 m ahead and 5 m to the right, turned
    // and leaning a little: its slab's top, sides and cabin show, and the
    // ground to its left whatever the ground's relief. (A plane's underside
    // is no world's: the CPU's casts clip a plane to its terrain's band, the
    // draw to its root chunks.)
    let right = forward.cross(up).normalize();
    let ground = earth.surface_point(eye + across * 9.0 + right * 5.0, 0.0);
    let block_at = ground - up * 2.0;
    let block = VoxelVolume::new(
        5,
        Arc::new(block()),
        VolumeTransform::new(
            block_at,
            DQuat::from_rotation_arc(DVec3::Y, (up + across * 0.05).normalize())
                * DQuat::from_rotation_y(0.6),
        ),
    );
    let volumes = Volumes::new(vec![
        VoxelVolume::new(1, earth, VolumeTransform::IDENTITY),
        moon,
        block,
    ]);
    let camera = Camera {
        eye,
        forward: forward.as_vec3(),
        up: up.as_vec3(),
        size: [320, 180],
    };
    // The horizon's chunks, the moon's and the block's: twice the slots.
    let mut scene = Scene::with_capacity(
        gpu,
        &volumes,
        Capacity {
            chunks: 2 * CAPACITY.chunks,
            ..CAPACITY
        },
    );
    let hits = scene.settle(gpu, &camera);
    let a = compare(&hits, &volumes, &camera);
    assert!(a.by_volume[0] > 500 && a.by_volume[2] > 500, "{a:?}");
    assert!(a.mismatched * 1000 <= a.compared, "{a:?}");
    // The moon's pixels (and the sky's) are the moon's (none) but at its
    // coarse silhouette.
    let moon_pixels = hits.iter().flatten().filter(|h| h.volume == 2).count();
    assert!(moon_pixels > 400, "{moon_pixels} moon pixels");
    assert!(a.other_volume * 50 <= a.coarse.max(1), "{a:?}");
}

/// A block flying and spinning past a camera that rides with it: each
/// frame its hits are where this frame's transform puts it (no frame of
/// lag), level 0 at its cells; then still, with the camera standing, its
/// hits after each move are its cells at its new place.
#[test]
fn a_moving_spinning_volume_renders_where_it_is_each_frame() {
    let Some(gpu) = gpu() else { return };
    let planet = Arc::new(block());
    // The camera 6 m off the block, looking at its cabin, in its frame.
    let eye = DVec3::new(4.5, 4.5, 4.5);
    let forward = (DVec3::new(0.0, 2.0, 0.0) - eye).normalize();
    let mut volumes = Volumes::new(vec![VoxelVolume::new(9, planet, VolumeTransform::IDENTITY)]);
    let mut scene = Scene::new(gpu, &volumes);
    let at = |frame: u32| {
        let s = f64::from(frame) * 0.05;
        VolumeTransform::new(
            DVec3::new(1.0e6 + 400.0 * s, 25.0 * s.sin(), -3.0e5 - 90.0 * s),
            DQuat::from_rotation_y(s * 1.3) * DQuat::from_rotation_x(s * 0.4),
        )
    };
    // Settled at the first place.
    volumes.volumes[0].transform = at(0);
    scene.place(&volumes);
    let camera = Camera::placed(&at(0), eye, forward, DVec3::Y, [256, 160]);
    let settled = scene.settle(gpu, &camera);
    let first = compare(&settled, &volumes, &camera);
    assert!(first.compared > 2000 && first.mismatched == 0, "{first:?}");
    // Flying: every frame's hits are the CPU's at that frame's place.
    for frame in 1..12 {
        volumes.volumes[0].transform = at(frame);
        scene.place(&volumes);
        let camera = Camera::placed(&at(frame), eye, forward, DVec3::Y, [256, 160]);
        scene.frame(gpu, &camera, None);
        let a = compare(&scene.world.read_hits(), &volumes, &camera);
        assert!(
            a.compared > 2000 && a.mismatched == 0,
            "frame {frame}: {a:?}"
        );
    }
    // A standing camera: the block moved and turned under it.
    let standing = Camera::placed(&at(11), eye, forward, DVec3::Y, [256, 160]);
    for frame in [13, 17] {
        // Turned as at `frame`, moved so the camera's point of the block's
        // frame stays where it was: the block in view.
        let mut t = at(frame);
        t.position += standing.eye - t.to_world(eye);
        volumes.volumes[0].transform = t;
        scene.place(&volumes);
        let hits = scene.settle(gpu, &standing);
        let a = compare(&hits, &volumes, &standing);
        assert!(
            a.compared > 500 && a.mismatched * 200 <= a.compared,
            "frame {frame}: {a:?}"
        );
    }
}

/// A swarm over a planet's ground, some of it dug and built on while all of it
/// flies and turns and the planet turns under it: every volume shows its own
/// edits at its place, none waits for the others' to end.
#[test]
fn many_moving_volumes_are_dug_at_once() {
    let Some(gpu) = gpu() else { return };
    let mut terrain = TerrainLayers::flat().heightfield();
    terrain.layers[0].height_m = 2.0;
    let planet = Arc::new(
        Planet::new(PlanetRecipe {
            radius_m: 3_000.0,
            voxel_size_m: 0.5,
            terrain: terrain.source(3),
            ..Default::default()
        })
        .unwrap(),
    );
    let eye = planet.surface_point(DVec3::new(0.2, 1.0, 0.1).normalize(), 30.0);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let forward = (side - up * 0.3).normalize();
    let right = forward.cross(up).normalize();
    let mut volumes = vec![VoxelVolume::new(1, planet, VolumeTransform::IDENTITY)];
    volumes.extend((0..16).map(|n| VoxelVolume::new(10 + n, Arc::new(block()), far_turned())));
    let mut volumes = Volumes::new(volumes);
    // Eight pairs one behind the other, each a little higher, over the ground.
    let place = |n: u32, frame: u32| {
        let s = f64::from(frame) * 0.04;
        let (row, column) = (f64::from(n / 2), f64::from(n % 2) - 0.5);
        let sway = 0.3 * (s + f64::from(n)).sin();
        let at = eye + side * (11.0 + 14.0 * row) + right * (column * 19.0 + sway)
            - up * (8.0 - 0.9 * row - sway);
        let turn = DQuat::from_rotation_y(s * (1.0 + f64::from(n) * 0.1))
            * DQuat::from_rotation_z(0.1 * sway);
        VolumeTransform::new(at, DQuat::from_rotation_arc(DVec3::Y, up) * turn)
    };
    let spin = |frame: u32| DQuat::from_axis_angle(up, f64::from(frame) * 0.002);
    let set = |volumes: &mut Volumes, frame: u32| {
        volumes.volumes[0].transform = VolumeTransform::new(DVec3::ZERO, spin(frame));
        for n in 0..16 {
            volumes.volumes[1 + n as usize].transform = place(n, frame);
        }
    };
    let camera = Camera {
        eye,
        forward: forward.as_vec3(),
        up: up.as_vec3(),
        size: [480, 270],
    };
    set(&mut volumes, 0);
    let mut scene = Scene::new(gpu, &volumes);
    scene.settle(gpu, &camera);
    let brush = |center: DVec3, radius: f64, op| Brush {
        center: center.to_array(),
        radius,
        shape: BrushShape::Cube,
        op,
        material: material::BRICK,
        height: 0.0,
    };
    for frame in 1..=40 {
        set(&mut volumes, frame);
        // The ground and five blocks a frame, each in turn.
        let hole = eye + side * (30.0 + f64::from(frame)) + right * f64::from(frame % 9);
        let ground = &volumes.volumes[0];
        let hole = ground.transform.to_local(hole);
        let hole = ground.planet.surface_point(hole, 0.0);
        let mut dig = |index: usize, brushes: &[Brush]| {
            let volume = &mut volumes.volumes[index];
            let planet = Arc::make_mut(&mut volume.planet);
            brushes.iter().for_each(|b| {
                planet.apply(*b).unwrap();
            });
            scene.world.sync_edits(scene.ids[index], planet).unwrap();
        };
        dig(0, &[brush(hole, 2.0, BrushOp::Remove)]);
        for n in 0..5 {
            let index = 1 + (frame * 5 + n) as usize % 16;
            let x = f64::from(frame % 8) - 4.0;
            let post = DVec3::new(x, 1.8, f64::from(n) * 1.5 - 3.0);
            dig(
                index,
                &[
                    brush(post, 0.3, BrushOp::Add),
                    brush(post - DVec3::new(0.0, 0.8, 0.6), 0.25, BrushOp::Remove),
                ],
            );
        }
        scene.place(&volumes);
        scene.frame(gpu, &camera, None);
    }
    let hits = scene.settle(gpu, &camera);
    let a = compare(&hits, &volumes, &camera);
    let pixels = |v: &VoxelVolume| hits.iter().flatten().filter(|h| h.volume == v.id).count();
    let seen: Vec<usize> = volumes.volumes.iter().map(pixels).collect();
    eprintln!("{seen:?} {a:?}");
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    let near = a.by_volume.iter().filter(|&&n| n > 100).count();
    assert!(a.compared > 5000 && near >= 3, "{a:?}");
    // The CPU's casts clip a plane to its terrain's band, so they pass the
    // foot of a block's sides.
    assert!(a.mismatched * 20 <= a.compared, "{a:?}");
    assert!(a.other_volume * 20 <= a.coarse, "{a:?}");
    // What is drawn is what each holds now: solid cells, open before them.
    let (mut cells, mut old) = (0, 0);
    for hit in hits.iter().flatten().filter(|h| h.level == 0) {
        let volume = volumes.volumes.iter().find(|v| v.id == hit.volume);
        let planet = &volume.unwrap().planet;
        let side = hit.entered.map_or([0; 3], |code| {
            let mut side = [0; 3];
            side[(code >> 1) as usize] = if code & 1 == 1 { -1 } else { 1 };
            side
        });
        let c = hit.cell;
        let before = Cell::new(c.face, c.i + side[0], c.j + side[1], c.k + side[2]);
        let n = planet.grid().cells();
        let outside = |v: i32| !(0..n).contains(&v);
        let open = outside(before.i) || outside(before.j) || !planet.solid(before);
        cells += 1;
        old += usize::from(!planet.solid(c) || !open);
    }
    eprintln!("{old} of {cells} cells not as they are");
    assert!(cells > 20_000 && old * 1000 <= cells, "{old} of {cells}");
}

/// Picks name the volume they hit, at the hit the draw shows.
#[test]
fn picks_name_the_volume_they_hit() {
    let Some(gpu) = gpu() else { return };
    let earth = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let dir = land(&earth, 4, 0.37, 0.61);
    let eye = earth.surface_point(dir, 3.0);
    let up = eye.normalize();
    let across = up.any_orthonormal_vector();
    let forward = (across - up * 0.2).normalize();
    // The block on the ground ahead and to the right, the ground beside it.
    let block_at = eye + across * 14.0 + across.cross(up) * 5.0 - up * 2.5;
    let volumes = Volumes::new(vec![
        VoxelVolume::new(1, earth, VolumeTransform::IDENTITY),
        VoxelVolume::new(
            5,
            Arc::new(block()),
            VolumeTransform::new(block_at, DQuat::from_rotation_arc(DVec3::Y, up)),
        ),
    ]);
    let camera = Camera {
        eye,
        forward: forward.as_vec3(),
        up: up.as_vec3(),
        size: [256, 160],
    };
    let mut scene = Scene::new(gpu, &volumes);
    let hits = scene.settle(gpu, &camera);
    let mut picks = Picks::default();
    // A pixel each volume shows, by the middle of the most it shows.
    let at: Vec<[f32; 2]> = [1u64, 5]
        .iter()
        .map(|&id| {
            let shown: Vec<usize> = (0..hits.len())
                .filter(|&n| hits[n].is_some_and(|h| h.volume == id))
                .collect();
            assert!(
                shown.len() > 100,
                "volume {id} shows {} pixels",
                shown.len()
            );
            let n = shown[shown.len() / 2];
            [
                ((n % 256) as f32 + 0.5) / 256.0,
                ((n / 256) as f32 + 0.5) / 160.0,
            ]
        })
        .collect();
    picks.waiting = at
        .iter()
        .enumerate()
        .map(|(n, uv)| (n as u64, *uv))
        .collect();
    for _ in 0..6 {
        scene.frame(gpu, &camera, Some(&mut picks));
    }
    let results = picks.results();
    assert_eq!(results.len(), at.len(), "{results:?}");
    let mut volumes_hit = std::collections::BTreeSet::new();
    for r in results {
        let [u, v] = at[r.id as usize];
        let (x, y) = (((u * 256.0) as u32).min(255), ((v * 160.0) as u32).min(159));
        let drawn = hits[(y * 256 + x) as usize];
        assert_eq!(
            r.hit.map(|h| (h.volume, h.cell)),
            drawn.map(|h| (h.volume, h.cell)),
            "pick {r:?}"
        );
        if let Some(h) = r.hit {
            volumes_hit.insert(h.volume);
        }
    }
    assert_eq!(volumes_hit.into_iter().collect::<Vec<_>>(), vec![1, 5]);
}

/// Channel `channel` of an Rgba16Float target, row by row.
fn read_rgba16(gpu: &Gpu, texture: &wgpu::Texture, channel: usize) -> Vec<f32> {
    let [w, h] = [texture.width(), texture.height()];
    let row = (w * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    let half = |bits: u16| {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * match exponent {
            0 => mantissa / 1024.0 * 2f32.powi(-14),
            31 => f32::INFINITY,
            e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
        }
    };
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let at = (y * row + x * 8) as usize + channel * 2;
            half(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
        })
        .collect()
}

/// A volume turned and moved is lit as in its own frame: the same ground
/// A volume turned and moved is lit as in its own frame: a settled ground
/// view of a planet at the origin, sun `s`, and of the planet turned and
/// moved, sun turned with it, shows the same hits, the same `RayClass::Occlusion`
/// sun visibility, and normals turned with it.
#[test]
fn a_turned_volume_is_lit_as_in_its_own_frame() {
    use helio_frame_api::rays::stream::{RayClass, SceneHit, SceneRay, MASK_ALL};
    let Some(gpu) = gpu() else { return };
    let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let dir = land(&planet, 2, 0.41, 0.33);
    let eye = planet.surface_point(dir, 2.0);
    let up = eye.normalize();
    let forward = (up.any_orthonormal_vector() - up * 0.4).normalize();
    // A low sun: long shadows.
    let sun = (up * 0.25 + up.any_orthonormal_vector().cross(up)).normalize();
    let mut images = Vec::new();
    for t in [VolumeTransform::IDENTITY, far_turned()] {
        let volumes = Volumes::new(vec![VoxelVolume::new(1, planet.clone(), t)]);
        let camera = Camera::placed(&t, eye, forward, up, [256, 160]);
        let mut scene = Scene::new(gpu, &volumes);
        scene
            .world
            .want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
        scene
            .world
            .wait_for_pipelines()
            .expect("the ray kernels compile");
        let world_sun = t.dir_to_world(sun).normalize();
        scene.sun = world_sun.as_vec3();
        let hits = scene.settle(gpu, &camera);
        let targets = scene.world.targets().unwrap();
        let world_normals: Vec<DVec3> = (0..3)
            .map(|c| read_rgba16(gpu, &targets.normal, c))
            .collect::<Vec<_>>()
            .chain_normals();
        let view_proj = camera.view_proj();
        let mut rays = Vec::new();
        let mut ray_pixels = Vec::new();
        for y in 0..camera.size[1] {
            for x in 0..camera.size[0] {
                let i = (y * camera.size[0] + x) as usize;
                let Some(h) = hits[i] else { continue };
                let p = camera.eye + camera.pixel_dir(view_proj, x, y) * h.distance;
                let n = world_normals[i].normalize_or_zero();
                let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                    (p - camera.eye).as_vec3().to_array(),
                    0.0,
                ));
                let mut r = common::scene_ray(camera.eye, p + n * off, world_sun, 1000.0, 0.0);
                r.cone = SceneRay::cone(0.0, 0.0, MASK_ALL);
                rays.push(r);
                ray_pixels.push(i);
            }
        }
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        let gpu_hits = common::trace_stream(
            gpu,
            &scene.world,
            RayClass::Occlusion,
            camera.eye,
            &rays,
            Some(&rows),
            0,
        )
        .0;
        let mut lit = vec![false; hits.len()];
        for (k, &px) in ray_pixels.iter().enumerate() {
            lit[px] = gpu_hits[k].t <= 0.0;
        }
        // Back into the volume's frame.
        let normals: Vec<DVec3> = world_normals.iter().map(|n| t.dir_to_local(*n)).collect();
        images.push((hits, lit, normals));
    }
    let (a, b) = (&images[0], &images[1]);
    let (mut hits, mut same_hit, mut same_sun, mut same_normal) = (0, 0, 0, 0);
    for i in 0..a.0.len() {
        let (Some(ha), Some(hb)) = (a.0[i], b.0[i]) else {
            continue;
        };
        hits += 1;
        same_hit += usize::from(ha.cell == hb.cell && (ha.distance - hb.distance).abs() < 1e-2);
        same_sun += usize::from(a.1[i] == b.1[i]);
        same_normal += usize::from(a.2[i].dot(b.2[i]) > 0.999);
    }
    eprintln!("hits {hits}: same hit {same_hit}, sun {same_sun}, normal {same_normal}");
    assert!(hits > 10_000);
    assert!(same_hit * 1000 >= hits * 995, "{same_hit}/{hits}");
    assert!(same_sun * 1000 >= hits * 990, "{same_sun}/{hits}");
    assert!(same_normal * 1000 >= hits * 990, "{same_normal}/{hits}");
}

/// The sun's share the occlusion pages of `scene` give each of `points`
/// (ground's frame `t`) once every page asked for is traced (none: no page).
fn page_light(
    gpu: &Gpu,
    scene: &mut Scene,
    camera: &Camera,
    t: &VolumeTransform,
    points: &[DVec3],
) -> Vec<Option<f32>> {
    scene.settle(gpu, camera);
    for n in 0.. {
        scene.frame(gpu, camera, None);
        let s = scene.world.sun_page_stats().expect("drawn");
        if n > 8 && s.missing + s.stale + s.coarse == 0 && s.epochs == 1 {
            break;
        }
        assert!(n < 2000, "the sun's pages did not settle: {s:?}");
    }
    let pages = scene.world.read_sun_occlusion().expect("drawn");
    points
        .iter()
        .map(|&p| {
            let p = (t.to_world(p) - camera.eye).as_vec3();
            pages
                .read(
                    p.to_array(),
                    [0.0; 3],
                    p.length() * camera.pixel_angle() as f32,
                )
                .map(|r| r.lit)
        })
        .collect()
}

/// The ground keeps its shadows when its planet turns, and when another
/// volume passes over it: after a second of either, held still, the sun's
/// occlusion pages give the ground the light they give it in a scene built
/// as it ends (Pulsar-Native #2385: a planet that had turned once stayed
/// dark where its shadows had been).
#[test]
fn moved_volumes_keep_no_old_shadows() {
    let Some(gpu) = gpu() else { return };
    let (earth, at, ground, up, side) = wall_and_block();
    let fwd = up.cross(side);
    let sun = (side + up * 0.364).normalize();
    // The ground beside the wall and under the block.
    let points: Vec<DVec3> = (0..40)
        .flat_map(|i| (0..40).map(move |j| (i, j)))
        .map(|(i, j)| {
            let p = ground + side * (f64::from(i) * 0.6 - 16.0) + fwd * (f64::from(j) * 0.4 - 8.0);
            earth.surface_point(p.normalize(), 0.05)
        })
        .collect();
    let spun =
        move |angle: f64| VolumeTransform::new(DVec3::ZERO, DQuat::from_axis_angle(fwd, angle));
    let passed = move |x: f64| VolumeTransform::new(at.position + fwd * x, at.rotation);
    type Places = Box<dyn Fn(f64) -> [VolumeTransform; 2]>;
    let moves: [(&str, Places); 2] = [
        (
            "the planet turns",
            Box::new(move |f| [spun(0.05 * f), passed(0.0)]),
        ),
        (
            "the block passes",
            Box::new(move |f| [spun(0.0), passed(6.0 - 6.0 * f)]),
        ),
    ];
    for (name, places) in moves {
        let volumes = |f: f64| {
            let [a, b] = places(f);
            Volumes::new(vec![
                VoxelVolume::new(1, earth.clone(), a),
                VoxelVolume::new(5, Arc::new(block()), b),
            ])
        };
        let camera = |f: f64| {
            let t = places(f)[0];
            Camera::placed(
                &t,
                ground - fwd * 18.0 + up * 12.0 - side * 2.0,
                (fwd * 18.0 - up * 12.0).normalize(),
                up,
                [320, 180],
            )
        };
        let scene = |f: f64| {
            let mut scene = Scene::new(gpu, &volumes(f));
            scene.sun_occlusion = true;
            scene.sun = sun.as_vec3();
            scene
        };
        let (end, view) = (places(1.0)[0], camera(1.0));
        let built = page_light(gpu, &mut scene(1.0), &view, &end, &points);
        let mut moving = scene(0.0);
        let first = page_light(gpu, &mut moving, &camera(0.0), &places(0.0)[0], &points);
        for n in 1..=60 {
            let f = f64::from(n) / 60.0;
            moving.place(&volumes(f));
            moving.frame(gpu, &camera(f), None);
        }
        let moved = page_light(gpu, &mut moving, &view, &end, &points);
        let differ = |a: &[Option<f32>], b: &[Option<f32>]| {
            let read = a.iter().zip(b).filter_map(|(a, b)| Some(((*a)?, (*b)?)));
            read.fold((0usize, 0usize), |(n, d), (a, b)| {
                (n + 1, d + usize::from((a - b).abs() > 0.5))
            })
        };
        let (read, wrong) = differ(&moved, &built);
        let (_, changed) = differ(&first, &built);
        eprintln!("{name}: {read} points read, {wrong} differ, {changed} changed by the move");
        assert!(read > 1000, "{name}");
        // Or the test shows nothing.
        assert!(changed > 60, "{name}: the shadows did not move");
        assert!(
            wrong * 50 <= read,
            "{name}: {wrong} of {read} points differ"
        );
    }
}

/// Three channels' rows as vectors.
trait ChainNormals {
    fn chain_normals(self) -> Vec<DVec3>;
}

impl ChainNormals for Vec<Vec<f32>> {
    fn chain_normals(self) -> Vec<DVec3> {
        (0..self[0].len())
            .map(|i| {
                DVec3::new(
                    f64::from(self[0][i]),
                    f64::from(self[1][i]),
                    f64::from(self[2][i]),
                )
            })
            .collect()
    }
}

/// A world with a wall of brick on the sun's side of a spot of land, and a
/// ship-sized block (`block`) hovering a few metres over the ground beside
/// it: the ground's world, the block's transform, the land's point, up, and
/// the direction to the wall.
fn wall_and_block() -> (Arc<Planet>, VolumeTransform, DVec3, DVec3, DVec3) {
    let mut earth = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&earth, 4, 0.37, 0.61);
    let ground = earth.surface_point(dir, 0.0);
    let up = earth.grid().up(ground);
    let side = up.any_orthonormal_vector();
    earth
        .apply(Brush {
            center: (ground + side * 10.5 + up * 2.0).to_array(),
            radius: 3.0,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    // The block's underside in its frame (its slab's), then 2.5 m over the
    // ground.
    let bottom = block()
        .raycast_of(DVec3::new(0.3, -50.0, 0.2), DVec3::Y, 100.0, Matter::All)
        .map_or(0.0, |h| h.distance - 50.0);
    let at = VolumeTransform::new(
        ground + up * (2.5 - bottom),
        DQuat::from_rotation_arc(DVec3::Y, up),
    );
    (Arc::new(earth), at, ground, up, side)
}

/// The sun at the hits of a settled view of `volumes` against CPU rays over
/// every volume: of hits facing the sun within the level-0 range whose
/// drawn place is the CPU's (same volume, distance within a few
/// centimetres), those compared, those whose drawn sun (steady shadows:
/// each hit's walks over the sun's disk) differs from the CPU ray's by more
/// than half (by receiver: lit, shadowed by itself, by another volume), and
/// those the CPU finds shadowed by another volume than their own, by
/// receiver. Hits whose CPU ray meets its caster farther than `reach` are
/// left out (casters out of the view: the drawn cut holds them coarse, or
/// not at all).
#[derive(Debug, Default)]
struct CrossShadows {
    compared: usize,
    wrong: usize,
    wrong_by: Vec<[usize; 3]>,
    shadowed_by_other: Vec<usize>,
}

fn cross_shadows(
    gpu: &Gpu,
    volumes: &Volumes,
    camera: &Camera,
    sun: DVec3,
    reach: f64,
) -> CrossShadows {
    use helio_frame_api::rays::stream::{RayClass, SceneHit, SceneRay, MASK_ALL};
    let mut scene = Scene::with_capacity(
        gpu,
        volumes,
        Capacity {
            chunks: 2 * CAPACITY.chunks,
            ..CAPACITY
        },
    );
    scene
        .world
        .want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    scene
        .world
        .wait_for_pipelines()
        .expect("the ray kernels compile");
    scene.sun = sun.as_vec3();
    let hits = scene.settle(gpu, camera);
    let view_proj = camera.view_proj();
    let near = 0.7 * 0.1 / camera.pixel_angle();
    let mut out = CrossShadows {
        wrong_by: vec![[0; 3]; volumes.volumes.len()],
        shadowed_by_other: vec![0; volumes.volumes.len()],
        ..Default::default()
    };
    let mut rays = Vec::new();
    let mut samples = Vec::new();
    for y in (0..camera.size[1]).step_by(2) {
        for x in (0..camera.size[0]).step_by(2) {
            let i = (y * camera.size[0] + x) as usize;
            let dir = camera.pixel_dir(view_proj, x, y);
            let (Some(drawn), Some(cpu)) =
                (hits[i], volumes.raycast(camera.eye, dir, near, Matter::All))
            else {
                continue;
            };
            if drawn.volume != cpu.id
                || (drawn.distance - cpu.hit.distance).abs() > 0.03 + 1e-3 * cpu.hit.distance
                || cpu.normal.dot(sun) < 0.15
            {
                continue;
            }
            let p = camera.eye + dir * cpu.hit.distance;
            let at = p + cpu.normal * 1e-3;
            let blocker = volumes.raycast(at, sun, 1000.0, Matter::All);
            if blocker.is_some_and(|b| b.hit.distance > reach) {
                continue;
            }
            let cpu_lit = blocker.is_none();
            let by = blocker.map_or(0, |b| if b.index == cpu.index { 1 } else { 2 });
            let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                (p - camera.eye).as_vec3().to_array(),
                0.0,
            ));
            let mut r = common::scene_ray(camera.eye, p + cpu.normal * off, sun, 1000.0, 0.0);
            r.cone = SceneRay::cone(0.0, 0.0, MASK_ALL);
            rays.push(r);
            samples.push((
                x,
                y,
                cpu.index,
                cpu.id,
                at,
                cpu_lit,
                by,
                blocker.map(|b| b.id),
            ));
        }
    }
    let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
    let gpu_hits = common::trace_stream(
        gpu,
        &scene.world,
        RayClass::Occlusion,
        camera.eye,
        &rays,
        Some(&rows),
        0,
    )
    .0;
    for (k, &(x, y, cpu_index, cpu_id, at, cpu_lit, by, blocker_id)) in samples.iter().enumerate() {
        out.compared += 1;
        out.shadowed_by_other[cpu_index] += usize::from(by == 2);
        let gpu_lit = gpu_hits[k].t <= 0.0;
        if gpu_lit != cpu_lit {
            out.wrong += 1;
            out.wrong_by[cpu_index][by] += 1;
            if by == 0 && out.wrong_by[cpu_index][by] <= 12 {
                // Where the sun ray passes the other volumes (their
                // frames): its nearest point to each one's origin.
                for v in &volumes.volumes {
                    let (o, d) = (v.transform.to_local(at), v.transform.dir_to_local(sun));
                    let t = (-o.dot(d)).max(0.0);
                    eprintln!(
                        "  vs {}: local origin {o:.2} dir {d:.3} nearest {:.2}",
                        v.id,
                        o + d * t
                    );
                }
            }
            if out.wrong_by[cpu_index][by] <= 3 {
                eprintln!(
                    "pixel {x},{y}: volume {cpu_id} ray_occlusion {} cpu {} (blocker {blocker_id:?})",
                    u8::from(gpu_lit),
                    u8::from(cpu_lit),
                );
            }
        }
    }
    eprintln!("{out:?}");
    out
}

/// Volumes shadow each other: under a low sun a wall of the ground's
/// shades the block hovering beside it, and the block shades the ground
/// under it; every sunward hit near the eye is in the sun where a CPU ray
/// toward it over every volume meets nothing, but a fiftieth (cells along
/// a shadow's edge, the sun's disk).
#[test]
fn volumes_shadow_each_other() {
    let Some(gpu) = gpu() else { return };
    let (earth, at, ground, up, side) = wall_and_block();
    let volumes = Volumes::new(vec![
        VoxelVolume::new(1, earth, VolumeTransform::IDENTITY),
        VoxelVolume::new(5, Arc::new(block()), at),
    ]);
    // The sun 20 degrees up over the wall; the eye back and up, looking
    // down at the block and the ground its shadow falls on.
    let sun = (side + up * 0.364).normalize();
    let fwd = up.cross(side);
    let eye = ground - fwd * 18.0 + up * 12.0 - side * 2.0;
    let camera = Camera {
        eye,
        forward: ((ground - side * 2.0) - eye).normalize().as_vec3(),
        up: up.as_vec3(),
        size: [640, 360],
    };
    let c = cross_shadows(gpu, &volumes, &camera, sun, 40.0);
    assert!(c.compared > 10_000, "{c:?}");
    assert!(
        c.shadowed_by_other[0] > 300 && c.shadowed_by_other[1] > 50,
        "{c:?}"
    );
    assert!(c.wrong * 50 <= c.compared, "{c:?}");
    for (wrong, shadowed) in c.wrong_by.iter().zip(&c.shadowed_by_other) {
        assert!(wrong[2] * 50 <= *shadowed, "{c:?}");
    }
}

fn xorshift(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// Ray streams cross every volume (`chunks::rays`: a dispatch a volume, the
/// nearer hit kept): rays from the probes' places about a block hovering
/// over the ground, in the frame's space off the eye, hit the nearest
/// volume as CPU casts over every volume do, at its distance and face, the
/// block's and the ground's alike, each hit naming its volume.
#[test]
fn stream_rays_cross_every_volume() {
    use helio_frame_api::rays::stream::{unpack_unit, RayClass, SceneRay};
    let Some(gpu) = gpu() else { return };
    let (earth, at, ground, up, side) = wall_and_block();
    let volumes = Volumes::new(vec![
        VoxelVolume::new(1, earth, VolumeTransform::IDENTITY),
        VoxelVolume::new(5, Arc::new(block()), at),
    ]);
    let fwd = up.cross(side);
    let eye = ground - fwd * 9.0 + up * 2.0 - side * 3.0;
    let camera = Camera {
        eye,
        forward: (at.position - eye).normalize().as_vec3(),
        up: up.as_vec3(),
        size: [320, 180],
    };
    let mut scene = Scene::new(gpu, &volumes);
    scene
        .world
        .want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    scene
        .world
        .wait_for_pipelines()
        .expect("the ray kernels compile");
    scene.settle(gpu, &camera);
    let origins: Vec<DVec3> = (0..24 * 24 * 24)
        .map(|n| probe_place(eye, 0, glam::I64Vec3::new(n % 24, (n / 24) % 24, n / 576)))
        .filter(|&o| o.distance(at.position) < 8.0 && !volumes.solid(o, Matter::All))
        .take(400)
        .collect();
    let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
    let mut unit = || loop {
        let v =
            DVec3::new(next() as f64, next() as f64, next() as f64) / u64::MAX as f64 * 2.0 - 1.0;
        if v.length_squared() > 1e-4 && v.length_squared() <= 1.0 {
            return v.normalize();
        }
    };
    let rays: Vec<(DVec3, DVec3)> = origins
        .iter()
        .flat_map(|&o| std::iter::repeat_n(o, 64))
        .map(|o| (o, unit()))
        .collect();
    let frame = eye + DVec3::new(-3.0, 1.25, 0.5);
    let stream: Vec<SceneRay> = rays
        .iter()
        .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.0))
        .collect();
    let (hits, surfaces) = common::trace_stream(
        gpu,
        &scene.world,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let view_proj = camera.view_proj();
    let near = 0.7 * 0.1 / camera.pixel_angle();
    let (mut compared, mut wrong, mut by_volume) = (0, 0, [0usize; 2]);
    for (k, &(o, d)) in rays.iter().enumerate() {
        let Some(cpu) = volumes.raycast(o, d, 30.0, Matter::All) else {
            continue;
        };
        let hit_at = o + d * cpu.hit.distance;
        let clip = view_proj * (hit_at - eye).as_vec3().extend(1.0);
        let ndc = clip.truncate() / clip.w;
        if clip.w <= 0.0
            || ndc.x.abs() > 0.95
            || ndc.y.abs() > 0.95
            || (hit_at - eye).length() > near
        {
            continue;
        }
        compared += 1;
        by_volume[cpu.index] += 1;
        let h = &hits[k];
        let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
        let exact = h.t > 0.0
            && h.tracer().0 == common::VOXEL_TRACER
            && !h.inside()
            && (h.c >> 18) == u32::from(scene.ids[cpu.index].0)
            && (f64::from(h.t) - cpu.hit.distance).abs() <= 2e-3 + cpu.hit.distance * 1e-5
            && face.dot(cpu.normal) > 0.99;
        if !exact {
            wrong += 1;
            if wrong < 8 {
                eprintln!(
                    "ray {k}: traced {h:?} face {face}, cpu volume {} at {} n {}",
                    cpu.id, cpu.hit.distance, cpu.normal
                );
            }
        }
    }
    eprintln!(
        "stream rays: compared {compared} (ground {}, block {}), wrong {wrong}",
        by_volume[0], by_volume[1]
    );
    assert!(by_volume[0] > 500 && by_volume[1] > 500, "{by_volume:?}");
    assert!(wrong * 100 <= compared, "{wrong} of {compared}");
}

/// Coordinate spaces in ray streams (the skill's rules): two blocks placed
/// at the same place in authored spaces 2 and 3 (a pocket's content and
/// another's: one cabin, then the same block with a second cabin beside
/// it), over the ground in the world's space (0). A ray in a space sees only
/// that space's volumes, the CPU's casts over them alone deciding: the
/// world's rays go through both blocks to the ground, space 2's and 3's
/// meet their own block and never the ground or the other block; a direct
/// ray (every space, an unrestricted camera's) meets the nearest of all
/// three (where both blocks meet it at one distance, either). Every hit
/// names its volume.
#[test]
fn stream_rays_see_only_volumes_of_their_space() {
    use helio_frame_api::rays::stream::{space_of_slot, RayClass, SceneRay, SPACE_ANY};
    let Some(gpu) = gpu() else { return };
    let (earth, at, ground, up, side) = wall_and_block();
    let mut second = block();
    second
        .apply(Brush {
            center: [3.5, 2.0, 1.0],
            radius: 0.8,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    let all = [
        VoxelVolume::new(1, earth, VolumeTransform::IDENTITY),
        VoxelVolume::new(5, Arc::new(block()), at).in_space(2),
        VoxelVolume::new(7, Arc::new(second), at).in_space(3),
    ];
    let volumes = Volumes::new(all.to_vec());
    let fwd = up.cross(side);
    let eye = ground - fwd * 9.0 + up * 2.0 - side * 3.0;
    let camera = Camera {
        eye,
        forward: (at.position - eye).normalize().as_vec3(),
        up: up.as_vec3(),
        size: [320, 180],
    };
    let mut scene = Scene::new(gpu, &volumes);
    // Each volume's space, as the chunk pass sets it from its component.
    for (id, v) in scene.ids.clone().into_iter().zip(&all) {
        scene.world.set_space(id, v.space);
    }
    scene
        .world
        .want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    scene
        .world
        .wait_for_pipelines()
        .expect("the ray kernels compile");
    scene.settle(gpu, &camera);
    let origins: Vec<DVec3> = (0..24 * 24 * 24)
        .map(|n| probe_place(eye, 0, glam::I64Vec3::new(n % 24, (n / 24) % 24, n / 576)))
        .filter(|&o| o.distance(at.position) < 8.0 && !volumes.solid(o, Matter::All))
        .take(300)
        .collect();
    let mut next = xorshift(0x51ed_270b_2c1b_3c6d);
    let mut unit = || loop {
        let v =
            DVec3::new(next() as f64, next() as f64, next() as f64) / u64::MAX as f64 * 2.0 - 1.0;
        if v.length_squared() > 1e-4 && v.length_squared() <= 1.0 {
            return v.normalize();
        }
    };
    let rays: Vec<(DVec3, DVec3)> = origins
        .iter()
        .flat_map(|&o| std::iter::repeat_n(o, 32))
        .map(|o| (o, unit()))
        .collect();
    let frame = eye + DVec3::new(-3.0, 1.25, 0.5);
    let view_proj = camera.view_proj();
    let near = 0.7 * 0.1 / camera.pixel_angle();
    // (ray space, the volumes it sees by index into `all`).
    let cases = [
        (space_of_slot(0), vec![0usize]),
        (space_of_slot(2), vec![1]),
        (space_of_slot(3), vec![2]),
        (SPACE_ANY, vec![0, 1, 2]),
    ];
    for (space, seen) in cases {
        let visible = Volumes::new(seen.iter().map(|&i| all[i].clone()).collect());
        let stream: Vec<SceneRay> = rays
            .iter()
            .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.0).in_space(space))
            .collect();
        let (hits, _) = common::trace_stream(
            gpu,
            &scene.world,
            RayClass::Nearest,
            frame,
            &stream,
            None,
            0,
        );
        let (mut compared, mut wrong, mut by_volume) = (0, 0, [0usize; 3]);
        for (k, &(o, d)) in rays.iter().enumerate() {
            let h = &hits[k];
            let Some(cpu) = visible.raycast(o, d, 30.0, Matter::All) else {
                // Nothing of its space within 30 m: no hit nearer.
                if h.t > 0.0 && f64::from(h.t) < 29.0 {
                    wrong += 1;
                }
                continue;
            };
            let hit_at = o + d * cpu.hit.distance;
            let clip = view_proj * (hit_at - eye).as_vec3().extend(1.0);
            let ndc = clip.truncate() / clip.w;
            if clip.w <= 0.0
                || ndc.x.abs() > 0.95
                || ndc.y.abs() > 0.95
                || (hit_at - eye).length() > near
            {
                continue;
            }
            let index = seen[cpu.index];
            compared += 1;
            by_volume[index] += 1;
            // The two blocks share their slab and cabin: where both are seen
            // and meet the ray at one distance, either volume's hit is it.
            let tie = |traced: usize| {
                traced != index
                    && seen.contains(&traced)
                    && Volumes::new(vec![all[traced].clone()])
                        .raycast(o, d, 30.0, Matter::All)
                        .is_some_and(|other| (other.hit.distance - cpu.hit.distance).abs() <= 2e-3)
            };
            let traced = scene.ids.iter().position(|id| u32::from(id.0) == h.c >> 18);
            let exact = h.t > 0.0
                && !h.inside()
                && traced.is_some_and(|t| t == index || tie(t))
                && (f64::from(h.t) - cpu.hit.distance).abs() <= 2e-3 + cpu.hit.distance * 1e-5;
            if !exact {
                wrong += 1;
                if wrong < 6 {
                    eprintln!(
                        "space {space} ray {k}: traced {h:?}, cpu volume {} at {}",
                        cpu.id, cpu.hit.distance
                    );
                }
            }
        }
        eprintln!("space {space}: compared {compared} by volume {by_volume:?}, wrong {wrong}");
        // (The blocks' common surfaces count as the CPU's nearer one.)
        assert!(
            seen.iter()
                .all(|&i| i == 0 || seen.len() > 1 || by_volume[i] > 200)
                && (!seen.contains(&0) || by_volume[0] > 200)
                && (seen == [0] || by_volume[1] + by_volume[2] > 200),
            "space {space}: {by_volume:?}"
        );
        assert!(
            wrong * 100 <= compared,
            "space {space}: {wrong} of {compared}"
        );
    }
}

/// Level `level`'s probe `at` (0..24 an axis) of GI's probe clipmap about
/// `eye` as GI lays it out (24 a side, each level twice as far apart as the
/// one inside it, `PROBE_SPACING` the finest): a set of ray origins in open
/// air and in rock, as GI's probe rays have.
fn probe_place(eye: DVec3, level: u32, at: glam::I64Vec3) -> DVec3 {
    let spacing = PROBE_SPACING * f64::from(1u32 << level);
    let first = (eye / spacing).floor().as_i64vec3() - 11;
    (first + at).as_dvec3() * spacing
}

fn read_r32f(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<f32> {
    let size = texture.size();
    let bytes_per_row = (size.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read_r32f"),
        size: u64::from(bytes_per_row) * u64::from(size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((size.width * size.height) as usize);
    for y in 0..size.height {
        let row_start = (y * bytes_per_row) as usize;
        let row = &mapped[row_start..row_start + (size.width * 4) as usize];
        for px in row.chunks_exact(4) {
            out.push(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
        }
    }
    drop(mapped);
    staging.unmap();
    out
}

#[test]
fn capture_view_renders_mirrored_clipped_reflection_without_disturbing_primary() {
    use helio_pass_voxel_planet::chunks::{CaptureState, CaptureView};
    use helio_voxel_world::{Brush, BrushOp, BrushShape};

    let Some(gpu) = gpu() else {
        return;
    };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 2, 0.41, 0.33);
    let ground = planet.surface_point(dir, 0.0);
    let up = planet.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let plane_point = ground + up * 8.0;
    planet
        .apply(Brush {
            center: (ground + up * 12.0).to_array(),
            radius: 10.0,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 18.0,
        })
        .unwrap();
    let volumes = Volumes::new(vec![VoxelVolume::new(
        1,
        Arc::new(planet),
        VolumeTransform::IDENTITY,
    )]);

    let eye = ground + up * 20.0 - side * 40.0;
    let forward = (side - up * 0.35).normalize().as_vec3();
    let cam = Camera {
        eye,
        forward,
        up: up.as_vec3(),
        size: [128, 96],
    };
    let mut scene = Scene::new(gpu, &volumes);
    scene.settle(gpu, &cam);

    scene.frame(gpu, &cam, None);
    let primary_before = read_r32f(
        gpu,
        &scene.world.targets().expect("primary targets").distance,
    );
    assert!(primary_before.iter().any(|&d| d > 0.0));

    // Mirror camera across tangent plane at `plane_point` with camera-relative clip plane
    // keeping points where `dot(up, p - plane_point) >= 0`.
    let n = up.as_vec3();
    let mirrored_eye = eye - up * (2.0 * up.dot(eye - plane_point));
    let reflection = glam::Mat4::from_mat3(
        glam::Mat3::IDENTITY - 2.0 * glam::Mat3::from_cols(n * n.x, n * n.y, n * n.z),
    );
    let view_m =
        glam::camera::rh::view::look_to_mat4(Vec3::ZERO, forward, up.as_vec3()) * reflection;
    let proj_m =
        helio_core::depth::perspective(FOV_Y, cam.size[0] as f32 / cam.size[1] as f32, 0.05);
    let mirrored_vp = proj_m * view_m;
    let inv_mirrored_vp = mirrored_vp.inverse();
    let clip_plane = [n.x, n.y, n.z, -(up.dot(plane_point - mirrored_eye) as f32)];

    let mut capture = CaptureState::new(&gpu.device, cam.size);
    let mut raw_encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut encoder = helio_core::CommandRecorder::from_encoder(&mut raw_encoder);
        scene.world.draw_capture(
            &mut encoder,
            &mut capture,
            &CaptureView {
                frame: scene.frame + 1,
                eye: mirrored_eye,
                eye_frame: Vec3::ZERO,
                view_proj: mirrored_vp,
                prev_view_proj: mirrored_vp,
                jitter: [glam::Vec2::ZERO; 2],
                near: 0.05,
                sun: scene.sun,
                size: cam.size,
                mirrored: true,
                clip_plane,
                space: None,
                sky_reach: None,
                scene_depth: None,
            },
        );
    }
    gpu.queue.submit([raw_encoder.finish()]);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

    // Verify hits stay on the kept side (`dot(up, hit_pos - plane_point) >= -0.5`) and
    // primary distance buffer was untouched.
    let capture_dists = read_r32f(gpu, capture.distance_texture());
    let mut hits = 0usize;
    let mut below_plane = 0usize;
    for y in 0..cam.size[1] {
        for x in 0..cam.size[0] {
            let d = capture_dists[(y * cam.size[0] + x) as usize];
            if d > 0.0 {
                hits += 1;
                let ndc_x = ((x as f32 + 0.5) / cam.size[0] as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / cam.size[1] as f32) * 2.0;
                let p_near = inv_mirrored_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                let p_mid = inv_mirrored_vp * glam::Vec4::new(ndc_x, ndc_y, 0.5, 1.0);
                let ray_dir = (p_mid.truncate() / p_mid.w - p_near.truncate() / p_near.w)
                    .normalize()
                    .as_dvec3();
                let hit_pos = mirrored_eye + ray_dir * f64::from(d);
                if up.dot(hit_pos - plane_point) < -0.5 {
                    below_plane += 1;
                }
            }
        }
    }
    assert!(
        hits > 50,
        "expected mirrored capture hits above clip plane, got {hits}"
    );
    assert_eq!(below_plane, 0, "clipped side should have zero hits");

    let primary_after = read_r32f(
        gpu,
        &scene.world.targets().expect("primary targets").distance,
    );
    assert_eq!(primary_before, primary_after);

    // Space-filtered capture pointing at an empty coordinate space draws zero hits cleanly.
    let mut empty_capture = CaptureState::new(&gpu.device, cam.size);
    let mut empty_encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut encoder = helio_core::CommandRecorder::from_encoder(&mut empty_encoder);
        scene.world.draw_capture(
            &mut encoder,
            &mut empty_capture,
            &CaptureView {
                frame: scene.frame + 2,
                eye: mirrored_eye,
                eye_frame: Vec3::ZERO,
                view_proj: mirrored_vp,
                prev_view_proj: mirrored_vp,
                jitter: [glam::Vec2::ZERO; 2],
                near: 0.05,
                sun: scene.sun,
                size: cam.size,
                mirrored: true,
                clip_plane,
                space: Some(99),
                sky_reach: None,
                scene_depth: None,
            },
        );
    }
    gpu.queue.submit([empty_encoder.finish()]);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let empty_dists = read_r32f(gpu, empty_capture.distance_texture());
    assert!(
        empty_dists.iter().all(|&d| d <= 0.0),
        "empty space capture should have zero hits"
    );
    assert_eq!(empty_capture.distance_texture().size().width, cam.size[0]);
}

/// A volume added as another goes, while plans and readbacks of the one gone
/// are still to come, streams in as its own: every pixel is its hit, from
/// its nodes alone.
#[test]
fn a_volume_added_as_another_goes_takes_nothing_of_it() {
    let Some(gpu) = gpu() else { return };
    let placed = |tag: u64, height: f64| {
        let mut planet = Planet::new(PlanetRecipe {
            shape: Shape::Plane,
            plane_size_m: 51.2,
            terrain: TerrainLayers::flat_at(height).source(3),
            ..Default::default()
        })
        .unwrap();
        for n in 0..12 {
            planet
                .apply(Brush {
                    center: [
                        f64::from(n % 4) * 7.0 - 9.0,
                        height,
                        f64::from(n / 4) * 8.0 - 9.0,
                    ],
                    radius: 1.1,
                    shape: BrushShape::Sphere,
                    op: BrushOp::Remove,
                    material: 0,
                    height: 0.0,
                })
                .unwrap();
        }
        VoxelVolume::new(tag, Arc::new(planet), VolumeTransform::IDENTITY)
    };
    let (gone, stays) = (placed(1, 70.0), placed(2, 1.2));
    let eye = stays.planet.surface_point(DVec3::ZERO, 2.5);
    let camera = Camera {
        eye,
        forward: Vec3::new(0.8, -0.35, 0.5).normalize(),
        up: Vec3::Y,
        size: [320, 180],
    };
    let volumes = Volumes::new(vec![stays.clone()]);
    let mut alone = Scene::new(gpu, &volumes);
    alone.settle(gpu, &camera);
    let expected = alone.frame(gpu, &camera, None).drawn_nodes;
    for frames in 1..4 {
        let mut scene = Scene::new(gpu, &Volumes::new(vec![gone.clone()]));
        for _ in 0..frames {
            scene.frame(gpu, &camera, None);
        }
        let old = scene.ids.remove(0);
        scene.world.remove_volume(old);
        let new = scene
            .world
            .add_volume(stays.id, &stays.planet, stays.transform);
        scene.ids.push(new);
        scene
            .world
            .wait_for_pipelines()
            .expect("the volume's pipelines compile");
        let hits = scene.settle(gpu, &camera);
        let a = compare(&hits, &volumes, &camera);
        assert!(a.compared > 1000, "{a:?}");
        assert!(a.mismatched * 1000 <= a.compared, "{frames}: {a:?}");
        let drawn = scene.frame(gpu, &camera, None).drawn_nodes;
        eprintln!("{frames}: {drawn} nodes, {expected} alone");
        assert_eq!(drawn, expected, "nodes of the volume gone are drawn");
        // What is gone names its index no more: the next takes it.
        let next = scene
            .world
            .add_volume(gone.id, &gone.planet, gone.transform);
        assert!(new == old || next == old, "indices are taken again");
        eprintln!("{frames} frames: {old:?}, then {new:?}");
    }
}

/// A volume has ground once it fills the view, not before: what lies on it
/// waits for that (`VolumeAnswers::set_drawn`).
#[test]
fn a_volume_has_ground_once_it_shows() {
    let Some(gpu) = gpu() else { return };
    let earth = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let dir = land(&earth, 4, 0.37, 0.61);
    let eye = earth.surface_point(dir, 3.0);
    let up = eye.normalize();
    let forward = (up.any_orthonormal_vector() - up * 0.2).normalize();
    let volumes = Volumes::new(vec![VoxelVolume::new(1, earth, VolumeTransform::IDENTITY)]);
    let camera = Camera {
        eye,
        forward: forward.as_vec3(),
        up: up.as_vec3(),
        size: [128, 80],
    };
    let mut scene = Scene::new(gpu, &volumes);
    let ground = scene.ids[0];
    let shown = |scene: &Scene| scene.world.read_hits().iter().flatten().count();
    let mut frames = 0;
    let mut patience = Patience::new();
    while !scene.world.has_ground(ground) {
        let stats = scene.frame(gpu, &camera, None);
        frames += 1;
        patience.wait(&scene.world, &stats);
    }
    let at_first = shown(&scene);
    scene.settle(gpu, &camera);
    let at_last = shown(&scene);
    eprintln!("ground after {frames} frames: {at_first} of {at_last} pixels");
    assert!(
        at_last > 1000 && at_first * 10 > at_last * 9,
        "{at_first} of {at_last} pixels show it"
    );
}

/// So has a small planet, whose heights are a guess at first by which every
/// tile is as near as any other.
#[test]
fn a_small_planet_has_the_ground_in_view() {
    let Some(gpu) = gpu() else { return };
    let recipe = PlanetRecipe {
        radius_m: 1000.0,
        ..PlanetRecipe::default()
    };
    let planet = Arc::new(Planet::new(recipe).unwrap());
    let eye = planet.surface_point(DVec3::new(0.3, 0.8, 0.5).normalize(), 200.0);
    let down = -eye.normalize();
    let volumes = Volumes::new(vec![VoxelVolume::new(1, planet, VolumeTransform::IDENTITY)]);
    let camera = Camera {
        eye,
        forward: down.as_vec3(),
        up: down.any_orthonormal_vector().as_vec3(),
        size: [128, 80],
    };
    let mut scene = Scene::new(gpu, &volumes);
    let distances = |scene: &Scene| -> Vec<Option<f64>> {
        let hits = scene.world.read_hits();
        hits.iter()
            .map(|h| h.as_ref().map(|h| h.distance))
            .collect()
    };
    let mut patience = Patience::new();
    while !scene.world.has_ground(scene.ids[0]) {
        let stats = scene.frame(gpu, &camera, None);
        patience.wait(&scene.world, &stats);
    }
    let at_first = distances(&scene);
    scene.settle(gpu, &camera);
    let at_last = distances(&scene);
    let same = |(a, b): &(&Option<f64>, &Option<f64>)| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() < 0.05 * b,
        (a, b) => a.is_none() && b.is_none(),
    };
    let right = at_first.iter().zip(&at_last).filter(same).count();
    let all = at_last.len();
    assert!(right * 100 > all * 97, "{right} of {all} pixels are right");
}
