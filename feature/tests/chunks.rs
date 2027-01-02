//! Chunk trees against the canonical CPU planet: the WGSL terrain programs
//! bit for bit, and drawn hits near the eye (level 0) against exact CPU ray
//! casts, over natural terrain, caves, overhangs, planes, features and
//! edits.
mod common;
#[path = "common/patience.rs"]
mod patience;
use common::{gpu, Gpu};
use glam::{DVec3, Mat4, Vec3};
use helio_pass_voxel_planet::chunks::{
    self, pass, residency, Capacity, ChunkWorld, ResidencyConfig, UpdateStats, VolumeId,
};
use helio_pass_voxel_planet::engine::{PickHit, PickResult, VolumeAnswers};
use helio_pass_voxel_planet::features::{FeatureSet, Spawn};
use helio_pass_voxel_planet::grid::{Shape, Surface};
use helio_pass_voxel_planet::layers::{
    Layer, LayerKind, MaterialRule, MaterialStyle, TerrainLayers,
};
use helio_pass_voxel_planet::queries::{Resident, WorldQueries};
use helio_pass_voxel_planet::shape::{BlockShape, BlockShapes};
use helio_pass_voxel_planet::stamp::{Part, Shape as Form, Stamp};
use helio_pass_voxel_planet::terrain::material;
use helio_voxel_world::edits::encode_up;
use helio_pass_voxel_planet::{
    Brush, BrushOp, BrushShape, Cell, Matter, Planet, PlanetRecipe, RayHit, TerrainSource,
};
use patience::Patience;
use rayon::prelude::*;
use std::sync::Arc;

const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;

/// The GI probes' finest spacing the tests place probes at: open ground's
/// (`GiSettings::probe_spacing` over terrain), whatever GI's default is.
const PROBE_SPACING: f64 = 1.0;

/// A camera at the eye (camera-relative) looking along `forward`.
struct View {
    eye: DVec3,
    forward: Vec3,
    size: [u32; 2],
    /// The near plane (m).
    near: f32,
}

impl View {
    fn new(eye: DVec3, forward: Vec3, size: [u32; 2]) -> Self {
        Self {
            eye,
            forward: forward.normalize(),
            size,
            near: 0.05,
        }
    }
    fn view_proj(&self, planet: &Planet) -> Mat4 {
        let up = planet.grid().up(self.eye).as_vec3();
        let up = if self.forward.dot(up).abs() > 0.99 {
            up.any_orthonormal_vector()
        } else {
            up
        };
        let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, self.forward, up);
        let proj = helio_core::depth::perspective(
            FOV_Y,
            self.size[0] as f32 / self.size[1] as f32,
            self.near,
        );
        proj * view
    }
    /// The ray through pixel (x, y)'s centre.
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
    /// A pixel's angle.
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
}

/// Chunks of one planet and their frame counter.
/// A test world's capacity: past the chunks the largest view settles with
/// (12901, the hollowed core; the others 8683 at most) and the detail pages
/// natural per-voxel materials take (10076 at most), so tests running in
/// parallel fit in a 12 GB GPU (1.2 GB a test; a game's
/// default world, 2.9 GB, paged eight parallel tests out of device memory
/// and stalled them).
const TEST_CAPACITY: Capacity = Capacity {
    chunks: 16384,
    detail_pages: 16384,
    footprints: 1024,
    bricks: 65536,
    counters: false,
};

/// A smooth test world's: every leaf page holds samples (two detail pages).
const SMOOTH_CAPACITY: Capacity = Capacity {
    detail_pages: 65536,
    ..TEST_CAPACITY
};

/// A tool's picks waiting to be copied (request id, view point 0..1 from
/// the top left) and the inbox they are answered into.
#[derive(Default)]
struct Picks {
    waiting: Vec<(u64, [f32; 2])>,
    answers: std::sync::Arc<VolumeAnswers>,
}

impl Picks {
    /// The answers so far.
    fn results(&self) -> Vec<PickResult> {
        self.answers.take()
    }
}

struct World {
    chunks: ChunkWorld,
    frame: u64,
    /// The direction to the sun (eye-relative).
    sun: Vec3,
    /// The meshes' depth the draws shade (none: no meshes).
    scene_depth: Option<wgpu::TextureView>,
    /// Whether each frame draws the sun's occlusion pages it lacks.
    sun_occlusion: bool,
    /// The projection jittered each frame as Helio's (`r1_r2_jitter`): the
    /// next frame's place in the jitter's sequence.
    jitter: Option<u64>,
    /// How fast the eye moves (m/s), as the pass tells the planner.
    velocity: DVec3,
    /// The last frame's view-projection and jitter (NDC).
    last: Option<(Mat4, glam::Vec2)>,
    /// Milliseconds the last frame took: its update, its draw recorded, its
    /// submit, and the wait for the graphics card.
    spent: [f64; 4],
}

impl World {
    fn new(gpu: &Gpu, planet: &Planet) -> Self {
        let capacity = if planet.grid().is_smooth() {
            SMOOTH_CAPACITY
        } else {
            TEST_CAPACITY
        };
        Self::with_capacity(gpu, planet, capacity)
    }

    fn with_capacity(gpu: &Gpu, planet: &Planet, capacity: Capacity) -> Self {
        Self {
            chunks: ChunkWorld::of_planet(&gpu.device, &gpu.queue, planet, capacity),
            frame: 0,
            sun: Vec3::new(0.3, 0.8, 0.4).normalize(),
            scene_depth: None,
            sun_occlusion: false,
            jitter: None,
            velocity: DVec3::ZERO,
            last: None,
            spent: [0.0; 4],
        }
    }

    /// The planet's edits now.
    fn sync(&mut self, _gpu: &Gpu, planet: &Planet) {
        self.chunks
            .sync_edits(VolumeId(0), planet)
            .expect("the world's volume");
    }

    /// One frame: residency, the draw, `picks` copied; its residency.
    fn frame(
        &mut self,
        gpu: &Gpu,
        planet: &Planet,
        view: &View,
        picks: Option<&mut Picks>,
    ) -> UpdateStats {
        self.frame_picked(gpu, planet, view, &view.config(), picks)
    }

    /// One frame with residency `config`.
    fn frame_with(
        &mut self,
        gpu: &Gpu,
        planet: &Planet,
        view: &View,
        config: &ResidencyConfig,
    ) -> UpdateStats {
        self.frame_picked(gpu, planet, view, config, None)
    }

    fn frame_picked(
        &mut self,
        gpu: &Gpu,
        planet: &Planet,
        view: &View,
        config: &ResidencyConfig,
        picks: Option<&mut Picks>,
    ) -> UpdateStats {
        let mut view_proj = view.view_proj(planet);
        let mut jitter = glam::Vec2::ZERO;
        if let Some(n) = self.jitter.as_mut() {
            jitter = glam::Vec2::from(helio_core::temporal::r1_r2_jitter(*n)) * 2.0
                / glam::Vec2::new(view.size[0] as f32, view.size[1] as f32);
            *n += 1;
            view_proj = Mat4::from_translation(jitter.extend(0.0)) * view_proj;
        }
        let (prev_view_proj, prev_jitter) = self
            .last
            .replace((view_proj, jitter))
            .unwrap_or((view_proj, jitter));
        let tan_y = f64::from((FOV_Y * 0.5).tan());
        let tan_x = tan_y * f64::from(view.size[0]) / f64::from(view.size[1]);
        let cone = residency::View {
            forward: view.forward.as_dvec3(),
            cos_half: (tan_x * tan_x + tan_y * tan_y).sqrt().atan().cos(),
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        let mut clock = std::time::Instant::now();
        let mut lap = || {
            (std::mem::replace(&mut clock, std::time::Instant::now()))
                .elapsed()
                .as_secs_f64()
                * 1e3
        };
        let stats = self.chunks.update(
            &mut recorder,
            view.eye,
            self.velocity,
            Some(cone),
            self.frame,
            config,
        );
        let update = lap();
        // As the pass: the sun's occlusion before the draw.
        if self.sun_occlusion {
            self.chunks
                .draw_sun_occlusion(&mut recorder, self.frame, view.eye, self.sun);
        }
        self.chunks.draw(
            &mut recorder,
            self.frame,
            view.eye,
            view_proj,
            prev_view_proj,
            [jitter, prev_jitter],
            view.near,
            self.sun,
            view.size,
            self.scene_depth.as_ref(),
        );
        if let Some(picks) = picks {
            let taken = self
                .chunks
                .copy_picks(&mut recorder, &picks.waiting, &picks.answers);
            picks.waiting.drain(..taken);
        }
        drop(recorder);
        let draw = lap();
        gpu.queue.submit([encoder.finish()]);
        self.chunks.submitted();
        let submit = lap();
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        self.spent = [update, draw, submit, lap()];
        self.frame += 1;
        stats
    }

    /// Frames until the sun's occlusion pages the pixels asked for are all
    /// traced (and current).
    fn settle_sun_pages(&mut self, gpu: &Gpu, planet: &Planet, view: &View) {
        for n in 0.. {
            self.frame(gpu, planet, view, None);
            let s = self.chunks.sun_page_stats().expect("drawn");
            if n >= 3 && s.missing == 0 && s.stale == 0 && s.coarse == 0 {
                eprintln!("sun pages settled in {n} frames: {s:?}");
                return;
            }
            assert!(n < 160, "sun pages did not settle: {s:?}");
        }
    }

    /// Frames until residency settles; every pixel's hit then.
    fn settle(&mut self, gpu: &Gpu, planet: &Planet, view: &View) -> Vec<Option<PickHit>> {
        self.settle_as_fine(gpu, planet, view, 1.0)
    }

    /// [`Self::settle`] with cells `finer` times as fine as the view's pixels
    /// ask: those a screen of so many times the pixels draws.
    fn settle_as_fine(
        &mut self,
        gpu: &Gpu,
        planet: &Planet,
        view: &View,
        finer: f64,
    ) -> Vec<Option<PickHit>> {
        let mut config = view.config();
        config.plan.pixel_angle /= finer;
        let started = self.frame;
        let clock = std::time::Instant::now();
        let mut patience = Patience::new();
        let stats = loop {
            let stats = self.frame_with(gpu, planet, view, &config);
            if self.chunks.settled() {
                break stats;
            }
            if (self.frame - started) % 500 == 0 {
                eprintln!(
                    "settling: {} frames, {:.1} s",
                    self.frame - started,
                    clock.elapsed().as_secs_f64()
                );
            }
            patience.wait(&self.chunks, &stats);
        };
        eprintln!(
            "settled in {} frames: {} chunks drawn; {stats:?}",
            self.frame - started,
            self.chunks.chunk_count()
        );
        self.chunks.read_hits()
    }
}

/// Drawn hits against CPU ray casts: every second pixel whose CPU hit lies
/// within the level-0 range (cells of a pixel or more) must be drawn at
/// level 0 at the same cell (or its neighbour across an edge the ray runs
/// along) and distance. A chunk is drawn in an affine frame, off the curved
/// grid by up to 512 voxel^2 / radius (a millionth of a millimetre on Earth,
/// 2 mm on a 3 km world): within that a ray grazing a step's corner may meet
/// its neighbour. In a smooth world the hit lies on the CPU's surface to a
/// sixteenth of a cell (a drawn sample's distance keeps every other unit of
/// 64 a cell). (compared, mismatched).
fn compare(gpu: &Gpu, world: &mut World, planet: &Planet, view: &View) -> (usize, usize) {
    let hits = world.settle(gpu, planet, view);
    let view_proj = view.view_proj(planet);
    let pixels = if planet.grid().is_smooth() {
        residency::SMOOTH_PIXELS
    } else {
        1.0
    };
    let near = 0.7 * planet.grid().voxel_size() / view.pixel_angle() / pixels;
    let voxel = planet.grid().voxel_size();
    let frame = if planet.grid().is_plane() {
        0.0
    } else {
        4.0 * 512.0 * voxel * voxel / planet.grid().radius()
    };
    let (mut compared, mut mismatched) = (0, 0);
    for y in (0..view.size[1]).step_by(2) {
        for x in (0..view.size[0]).step_by(2) {
            let Some(cpu) = planet
                .raycast(view.eye, view.pixel_dir(view_proj, x, y), near)
                .filter(|c| c.distance < near)
            else {
                continue;
            };
            compared += 1;
            let drawn = hits[(y * view.size[0] + x) as usize];
            // A ray along the edge between two solid cells meets both at
            // once: either is exact.
            let tie = |cpu: Cell, c: Cell| {
                c.face == cpu.face
                    && (c.i - cpu.i).abs() + (c.j - cpu.j).abs() + (c.k - cpu.k).abs() == 1
                    && planet.solid(c)
            };
            let dir = view.pixel_dir(view_proj, x, y);
            let meets = |cpu: &RayHit| {
                drawn.is_some_and(|h| {
                    let off = (h.distance - cpu.distance).abs();
                    if planet.grid().is_smooth() {
                        let facing = cpu.normal.dot(dir).abs();
                        return h.level == 0
                            && off * facing <= voxel / 16.0 + cpu.distance * 1e-5 + frame;
                    }
                    h.level == 0
                        && (h.cell == cpu.cell || tie(cpu.cell, h.cell))
                        && off <= 2e-3 + cpu.distance * 1e-5 + frame
                })
            };
            // A ray through a corner of a cell for less than the walk's
            // positions round by (f32, about the eye) may miss it, and then
            // meets what the CPU's ray meets past it.
            let past = cpu.distance * (1.0 + 4.0 * f64::from(f32::EPSILON));
            let beyond = || {
                let from = view.eye + dir * past;
                if planet.grid().is_smooth() || planet.grid().locate(from).0 == cpu.cell {
                    return None;
                }
                let mut next = planet.raycast(from, dir, near)?;
                next.distance += past;
                Some(next)
            };
            let exact = meets(&cpu) || beyond().is_some_and(|next| meets(&next));
            if !exact {
                mismatched += 1;
                if mismatched < 8 {
                    eprintln!(
                        "pixel {x},{y}: drawn {drawn:?}, cpu {:?} at {}",
                        cpu.cell, cpu.distance
                    );
                }
            }
        }
    }
    eprintln!("compared {compared}, mismatched {mismatched}");
    (compared, mismatched)
}

/// [`compare`] with a new world: at most one pixel in a thousand differs.
fn matches(gpu: &Gpu, planet: &Planet, view: View) {
    let (compared, mismatched) = compare(gpu, &mut World::new(gpu, planet), planet, &view);
    assert!(compared > 1000, "{compared} pixels compared");
    assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
}

/// [`compare`] with a new world: every pixel agrees.
fn matches_exactly(gpu: &Gpu, planet: &Planet, view: View, at_least: usize) {
    let (compared, mismatched) = compare(gpu, &mut World::new(gpu, planet), planet, &view);
    assert!(compared > at_least, "{compared} pixels compared");
    assert_eq!(mismatched, 0);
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

/// Standing on the ground at `dir`, looking out and down.
fn ground_view(planet: &Planet, dir: DVec3, size: [u32; 2]) -> View {
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    View::new(
        eye,
        (up.any_orthonormal_vector() - up * 0.35)
            .normalize()
            .as_vec3(),
        size,
    )
}

fn xorshift(mut state: u64) -> impl FnMut() -> u64 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// Every world's terrain program on the GPU makes the CPU's ground.
fn programs_match(worlds: impl IntoIterator<Item = (Shape, f64, TerrainSource)>) {
    let Some(gpu) = gpu() else { return };
    for (shape, size, terrain) in worlds {
        let planet = Planet::new(PlanetRecipe {
            shape,
            voxel_size_m: size,
            plane_size_m: 5_000.0,
            terrain: terrain.clone(),
            ..Default::default()
        })
        .unwrap();
        let started = std::time::Instant::now();
        helio_pass_voxel_planet::engine::verify_field(&gpu.device, &gpu.queue, &planet, 20_000)
            .unwrap_or_else(|e| panic!("{} on {shape:?} at {size} m: {e}", terrain.generator));
        eprintln!(
            "{} on {shape:?} at {size} m: {:.1} s",
            terrain.generator,
            started.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn an_earths_program_is_bit_identical_to_cpu() {
    programs_match([
        (Shape::Sphere, 0.1, TerrainSource::default()),
        (Shape::Sphere, 0.3, TerrainSource::default()),
        (Shape::Sphere, 1.0, TerrainSource::default()),
        (Shape::Plane, 0.1, TerrainSource::default()),
        (Shape::InfinitePlane, 0.1, TerrainSource::default()),
        (Shape::InfinitePlane, 1.0, TerrainSource::default()),
    ]);
}

#[test]
fn deep_caves_and_cliffs_are_bit_identical_to_cpu() {
    let mut deep = TerrainLayers::earth();
    deep.volumes.caves.depth_max_m = 700.0;
    deep.volumes.caves.max_depth_m = 900.0;
    let mut cliffs = TerrainLayers::earth();
    cliffs.layers.push(Layer {
        coverage: 0.6,
        ..Layer::new(LayerKind::Cliffs)
    });
    let cliffs = cliffs.source(7);
    programs_match([
        (Shape::Sphere, 0.1, deep.source(7)),
        (Shape::Sphere, 0.1, cliffs.clone()),
        (Shape::Plane, 0.3, cliffs.clone()),
        (Shape::InfinitePlane, 1.0, cliffs),
    ]);
}

/// Biomes: their shape and ground on the GPU are the CPU's, on a planet
/// with baked climate maps, on a plane of one uniform climate between biomes
/// and on a full table of 32.
#[test]
fn biomes_are_bit_identical_to_cpu() {
    let many = TerrainLayers::many_biomes();
    // Between two biomes everywhere, so every cell blends.
    let mut between = many.clone();
    between.climate = helio_voxel_world::layers::Climate::uniform(33.0, 0.6);
    between.biomes.material_blend = 0.3;
    between.biomes.shape_blend = 0.4;
    between.biomes.border_noise = 0.2;
    between.biomes.border_noise_km = 0.2;
    let mut full = many.clone();
    for n in 0..12 {
        let mut biome = full.biomes.list[n].clone();
        biome.name = format!("{} again", biome.name);
        biome.moisture = (biome.moisture + 0.04).min(1.0);
        biome.temperature_c += 2.0;
        full.biomes.list.push(biome);
    }
    assert_eq!(full.biomes.list.len(), 32);
    programs_match([
        (Shape::Sphere, 0.1, many.source(7)),
        (Shape::Sphere, 1.0, many.source(7)),
        (Shape::Plane, 0.1, between.source(7)),
        (Shape::InfinitePlane, 0.3, between.source(11)),
        (Shape::Sphere, 0.3, full.source(7)),
    ]);
}

/// Ground stamps (circle, rectangle, road, flat, with a top material) on the
/// GPU are the CPU's, over and around each of them, at every level.
#[test]
fn ground_stamps_are_bit_identical_to_cpu() {
    use helio_voxel_world::ground_stamps::{centimetres, GroundStamp, Outline, Stamps};
    let Some(gpu) = gpu() else { return };
    for (shape, radius) in [
        (Shape::Sphere, 1_000.0),
        (Shape::Sphere, 6_371_000.0),
        (Shape::Plane, 0.0),
    ] {
        let top = match shape {
            Shape::Sphere => radius,
            _ => 0.0,
        };
        let stamp = |x: f64, outline: Outline, flat: bool, material: u32| GroundStamp {
            place: [centimetres(x), centimetres(top), 0],
            heading: [23_000, 0, 23_000],
            outline,
            height: centimetres(25.0),
            border: centimetres(15.0),
            flat,
            material,
            thickness: centimetres(2.0),
            keep_off: true,
        };
        let circle = Outline::Circle {
            radius: centimetres(30.0),
        };
        let rectangle = Outline::Rectangle {
            half: [centimetres(40.0), centimetres(15.0)],
        };
        let road = Outline::Path {
            points: vec![
                [0, 0],
                [centimetres(700.0), centimetres(50.0)],
                [centimetres(700.0), centimetres(200.0)],
            ],
            width: centimetres(9.0),
        };
        let planet = Planet::new(PlanetRecipe {
            shape,
            voxel_size_m: 0.5,
            radius_m: if radius > 0.0 { radius } else { 1_000.0 },
            plane_size_m: 5_000.0,
            terrain: TerrainSource::default(),
            stamps: Stamps::new(vec![
                stamp(0.0, circle.clone(), false, 13),
                stamp(20.0, rectangle, true, 0),
                stamp(100.0, road, false, 15),
                stamp(130.0, circle, true, 0),
            ]),
            ..Default::default()
        })
        .unwrap();
        let grid = *planet.grid();
        let mut columns = Vec::new();
        for level in 0..grid.levels().min(10) {
            let mut next = xorshift(0x1234_5678 + u64::from(level));
            for _ in 0..600 {
                let x = (next() % 90_000) as f64 / 100.0 - 60.0;
                let z = (next() % 30_000) as f64 / 100.0 - 60.0;
                let at = match shape {
                    Shape::Sphere => DVec3::new(x, radius, z).normalize() * radius,
                    _ => DVec3::new(x, 0.0, z),
                };
                let (cell, _) = grid.locate(at);
                columns.push([
                    i32::from(cell.face),
                    cell.i >> level,
                    cell.j >> level,
                    level as i32,
                ]);
            }
        }
        helio_pass_voxel_planet::engine::verify_columns(&gpu.device, &gpu.queue, &planet, &columns)
            .unwrap_or_else(|e| panic!("stamps on {shape:?} {radius}: {e}"));
    }
}

/// Dunes that the wind moved, at every level.
#[test]
fn moved_dunes_are_bit_identical_to_cpu() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe {
        terrain: TerrainLayers::desert().source(7),
        ..Default::default()
    })
    .unwrap();
    planet.set_dunes_moved(123.4);
    helio_pass_voxel_planet::engine::verify_field(&gpu.device, &gpu.queue, &planet, 20_000)
        .unwrap();
}

#[test]
fn every_presets_program_is_bit_identical_to_cpu() {
    let moon = TerrainLayers::moon().source(7);
    let flat = TerrainLayers {
        soil_depth_m: 2.0,
        ..TerrainLayers::flat_at(-1.25)
    }
    .source(7);
    let desert = TerrainLayers::desert();
    // Its wind blows towards the north-west.
    let mut blown = desert.clone();
    for l in &mut blown.layers {
        if l.kind == LayerKind::Dunes {
            l.ratio2 = 0.37;
        }
    }
    let presets = ["volcanic", "ice", "red_desert", "islands", "biomes"].map(|name| {
        let terrain = TerrainLayers::preset(name).unwrap().source(7);
        (Shape::Sphere, 0.1, terrain)
    });
    programs_match(
        [
            (Shape::Plane, 0.1, flat.clone()),
            (Shape::Sphere, 0.1, flat),
            (Shape::Sphere, 0.1, moon.clone()),
            (Shape::Sphere, 1.0, moon.clone()),
            (Shape::Plane, 0.1, moon.clone()),
            (Shape::InfinitePlane, 0.1, moon),
            (Shape::Sphere, 0.1, desert.source(7)),
            (Shape::Plane, 0.3, desert.source(7)),
            (Shape::Plane, 0.1, blown.source(7)),
        ]
        .into_iter()
        .chain(presets),
    );
}

/// The ground rivers wear (the relief's tiles, their streams and wide beds)
/// on the GPU is the CPU's: columns of every level around spots inland, on
/// face edges and at a cube corner, on spheres, an infinite plane and at the edge
/// of a finite one.
#[test]
fn relief_is_bit_identical_to_cpu() {
    let Some(gpu) = gpu() else { return };
    for (shape, size) in [
        (Shape::Plane, 0.1),
        (Shape::Sphere, 0.1),
        (Shape::Sphere, 1.0),
        (Shape::InfinitePlane, 0.1),
    ] {
        let planet = Planet::new(PlanetRecipe {
            shape,
            voxel_size_m: size,
            plane_size_m: 5_000.0,
            ..Default::default()
        })
        .unwrap();
        let grid = *planet.grid();
        let mut next = xorshift(0x57_7ea_3);
        let spots: Vec<DVec3> = if shape == Shape::Plane {
            vec![DVec3::ZERO, DVec3::new(-2_499.0, 0.0, -585.0)]
        } else if grid.is_plane() {
            vec![DVec3::ZERO, DVec3::new(9_000.0, 0.0, -31_000.0)]
        } else {
            [
                DVec3::Y,
                DVec3::new(-0.111, -0.684, -0.721),
                DVec3::new(1.0, 1.0, 0.31),
                DVec3::new(-1.0, 0.27, 1.0),
                DVec3::ONE,
            ]
            .map(|d| d.normalize() * grid.radius())
            .to_vec()
        };
        let mut columns = Vec::new();
        for &world in &spots {
            let (cell, _) = grid.locate(world);
            for level in 0..18u32 {
                // As far as a level's chunks go around an eye.
                let reach = ((64 << level) as f64).min(1_500.0 / grid.voxel_size()) as u64;
                for _ in 0..200 {
                    let d = |v: u64| (v % (2 * reach)) as i32 - reach as i32;
                    let last = grid.cells() - 1;
                    let (i, j) = (cell.i + d(next()), cell.j + d(next()));
                    columns.push([
                        i32::from(cell.face),
                        i.clamp(0, last) >> level,
                        j.clamp(0, last) >> level,
                        level as i32,
                    ]);
                }
            }
        }
        eprintln!("{shape:?} {size} m: {} columns", columns.len());
        helio_pass_voxel_planet::engine::verify_columns(&gpu.device, &gpu.queue, &planet, &columns)
            .unwrap_or_else(|e| panic!("relief on {shape:?} at {size} m: {e}"));
    }
}

/// A smooth, flat world is lit by its up everywhere, over a cube face's edge
/// too: the cells across it are the next face's (they were read as air, and
/// the row along every edge was lit as the side of a cliff).
#[test]
fn a_smooth_flat_world_is_lit_flat_across_a_face_edge() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        radius_m: 1_000.0,
        voxel_size_m: 1.0,
        surface: Surface::Smooth,
        terrain: TerrainLayers::flat_at(20.0).source(7),
        ..Default::default()
    })
    .unwrap();
    let cells = planet.grid().cells();
    // Over an edge, a little beside it: rays in the plane of the edge and
    // the centre run between the two faces.
    for toward in [
        DVec3::new(1.0, 1.02, 0.3),
        DVec3::new(0.2, -1.02, 1.0),
        DVec3::new(-1.0, 0.1, -1.02),
    ] {
        let eye = toward.normalize() * 1_170.0;
        let view = View::new(eye, -eye.as_vec3(), [320, 180]);
        let mut world = World::new(gpu, &planet);
        let hits = world.settle(gpu, &planet, &view);
        let normals = &world.chunks.targets().expect("drawn").normal;
        let [nx, ny, nz] = [0, 1, 2].map(|c| read_rgba16(gpu, normals, c));
        let view_proj = view.view_proj(&planet);
        let (mut beside, mut leaning) = (0, Vec::new());
        for (k, hit) in hits.iter().enumerate() {
            let hit = hit.as_ref().expect("the ground fills the view");
            let (x, y) = (k as u32 % view.size[0], k as u32 / view.size[0]);
            let up = (eye + view.pixel_dir(view_proj, x, y) * f64::from(hit.distance)).normalize();
            let last = (cells >> hit.level) - 1;
            let edge = [hit.cell.i, hit.cell.j]
                .iter()
                .any(|&c| c == 0 || c == last);
            beside += usize::from(edge);
            if Vec3::new(nx[k], ny[k], nz[k]).as_dvec3().dot(up) < 0.99 {
                leaning.push((hit.cell, edge));
            }
        }
        assert!(beside > 100, "{beside} pixels beside the edge");
        assert!(
            leaning.is_empty(),
            "{toward}: {} pixels lean, the first {:?}",
            leaning.len(),
            &leaning[..leaning.len().min(8)]
        );
    }
}

/// A smooth world's ground, a hole dug and a ball built in it are where the
/// CPU's rays meet them.
#[test]
fn smooth_ground_is_drawn_where_the_cpu_meets_it() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe {
        surface: Surface::Smooth,
        ..Default::default()
    })
    .unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let ahead = planet
        .raycast(view.eye, view.forward.as_dvec3(), 200.0)
        .expect("ground ahead");
    let at = view.eye + view.forward.as_dvec3() * ahead.distance;
    let side = view.forward.as_dvec3().cross(view.eye).normalize();
    for (centre, op) in [
        (at - side * 1.2, BrushOp::Remove),
        (at + side * 1.2, BrushOp::Add),
    ] {
        planet
            .apply(Brush {
                center: centre.to_array(),
                radius: 0.9,
                shape: BrushShape::Sphere,
                op,
                material: 3,
                height: 0.0,
            })
            .unwrap();
    }
    matches(&gpu, &planet, view);
}

/// Dunes that the wind carries under a running world are drawn where the CPU
/// has them once it caught up, and until then as they were: no pixel near by
/// shows a coarser level or a hole. The ground that bodies stand on (the
/// world's queries) and its materials move with what is drawn.
fn dunes_move_under_a_running_world(surface: Surface) {
    use helio_pass_voxel_planet::layers::{Layer, LayerKind, MaterialRule, TerrainLayers};
    let Some(gpu) = gpu() else { return };
    let mut stack = TerrainLayers::desert();
    stack.layers = vec![Layer {
        height_m: 5.0,
        scale_km: 0.05,
        coverage: 1.0,
        octaves: 2,
        ratio3: 1.0,
        ..Layer::new(LayerKind::Dunes)
    }];
    // Stripes of gravel up the sand: a place's material changes as its ground
    // rises and falls.
    stack.rules = (0..12)
        .map(|n| MaterialRule {
            min_height_m: f64::from(n) - 4.0,
            max_height_m: f64::from(n) - 3.5,
            ..MaterialRule::new("Gravel")
        })
        .collect();
    stack.rock = "Sand".into();
    let mut planet = Planet::new(PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 5_000.0,
        surface,
        terrain: stack.source(7),
        ..Default::default()
    })
    .unwrap();
    let size = [320, 180];
    let stand = planet.surface_point(DVec3::new(31.0, 0.0, 17.0), 0.0) + DVec3::Y * 3.0;
    let view = View::new(stand, Vec3::new(0.8, -0.6, 0.3).normalize(), size);
    let mut world = World::new(&gpu, &planet);
    world.settle(&gpu, &planet, &view);
    let queries = WorldQueries::new(Arc::new(planet.clone()), 4);
    queries.focus(1, stand, 14.0);
    let mut other_materials = 0;
    for drift in [300, 900, 2_400] {
        let before = planet.clone();
        planet.set_drift(drift);
        let moved = (0..200)
            .filter(|n| {
                let at = |p: &Planet| p.surface_point(DVec3::new(f64::from(*n), 0.0, 0.0), 0.0);
                at(&before).distance(at(&planet)) > 1e-3
            })
            .count();
        assert!(moved > 40, "the wind moves {moved} of 200 places");
        world.sync(&gpu, &planet);
        let held = world.chunks.read_hits();
        let (mut made, mut coarser, mut frames) = (0, 0, 0);
        let mut patience = Patience::new();
        while !world.chunks.settled() {
            let stats = world.frame(&gpu, &planet, &view, None);
            made += stats.blown_footprints;
            frames += 1;
            patience.wait(&world.chunks, &stats);
            let now = world.chunks.read_hits();
            coarser += (held.iter().zip(&now))
                .filter(|(old, new)| {
                    let was = old.as_ref().filter(|h| h.distance < 40.0);
                    was.is_some_and(|h| new.as_ref().is_none_or(|n| n.level > h.level + 1))
                })
                .count();
        }
        let (compared, mismatched) = compare(&gpu, &mut world, &planet, &view);
        eprintln!("{surface:?} {drift}: {made} footprints in {frames} frames, {coarser} coarser");
        assert!(
            made > 0 && compared > 1000,
            "{made} made, {compared} compared"
        );
        assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
        assert!(coarser * 1000 <= frames * held.len(), "{coarser} coarser");

        queries.publish(Arc::new(planet.clone()));
        let asked = std::time::Instant::now();
        while queries.editing() + queries.loading() > 0 {
            assert!(asked.elapsed().as_secs() < 60, "the queries never settle");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let view_proj = view.view_proj(&planet);
        let mut stood_on = 0;
        for y in (0..size[1]).step_by(4) {
            for x in (0..size[0]).step_by(4) {
                let dir = view.pixel_dir(view_proj, x, y);
                let Some(cpu) = planet.raycast(view.eye, dir, 10.0) else {
                    continue;
                };
                stood_on += 1;
                assert_eq!(
                    queries.raycast(view.eye, dir, 10.0, Matter::All),
                    Resident::Ready(Some(cpu)),
                    "{surface:?} {drift}: pixel {x},{y}"
                );
                let own = planet.material(cpu.cell);
                assert_eq!(queries.material(cpu.cell), Resident::Ready(own));
                other_materials += usize::from(before.terrain_material(cpu.cell) != own);
            }
        }
        assert!(stood_on > 500, "{stood_on} rays meet the ground near by");
        if surface == Surface::Blocks {
            let mut confusions = std::collections::HashMap::new();
            let now = world.chunks.read_hits();
            let [(tops, wrong), ..] = material_agreement_of(&now, &planet, &view, &mut confusions);
            assert!(
                tops > 1000 && wrong == 0,
                "{wrong} of {tops}: {confusions:?}"
            );
        }
    }
    assert!(other_materials > 100, "{other_materials} changed material");
}

#[test]
fn dunes_of_blocks_move_under_a_running_world() {
    dunes_move_under_a_running_world(Surface::Blocks);
}

#[test]
fn smooth_dunes_move_under_a_running_world() {
    dunes_move_under_a_running_world(Surface::Smooth);
}

/// Pictures of block and smooth ground from the same eyes (a report:
/// `SURFACES=<dir>`, `--ignored`).
#[test]
#[ignore = "writes pictures to compare by eye; needs a GPU and SURFACES=<dir>"]
fn surfaces_side_by_side() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::var("SURFACES").expect("SURFACES");
    let views = std::env::var("VIEWS").unwrap_or("14.702,131.972,240,3,-0.15".into());
    for surface in [Surface::Smooth, Surface::Blocks] {
        for (n, v) in views.split_whitespace().enumerate() {
            let v: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
            let mut planet = Planet::new(PlanetRecipe {
                surface,
                ..Default::default()
            })
            .unwrap();
            let (lat, lon) = (v[0].to_radians(), v[1].to_radians());
            let up = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin());
            let eye = planet.surface_point(up, v[3]);
            let east = DVec3::Y.cross(up).normalize();
            let north = up.cross(east);
            let yaw = v[2].to_radians();
            let forward = (north * yaw.cos() + east * yaw.sin() + up * v[4]).normalize();
            if v.len() > 5 {
                if let Some(hit) = planet.raycast(eye, forward, 200.0) {
                    let at = eye + forward * hit.distance;
                    let side = forward.cross(up).normalize();
                    for (o, op) in [(-1.3 * v[5], BrushOp::Remove), (1.3 * v[5], BrushOp::Add)] {
                        planet
                            .apply(Brush {
                                center: (at + side * o).to_array(),
                                radius: v[5],
                                shape: BrushShape::Sphere,
                                op,
                                material: 3,
                                height: 0.0,
                            })
                            .unwrap();
                    }
                }
            }
            let view = View::new(eye, forward.as_vec3(), [960, 540]);
            let mut world = World::new(&gpu, &planet);
            world.sun = (up * 0.6 + east * 0.7 + north * 0.3).normalize().as_vec3();
            world.settle(&gpu, &planet, &view);
            let pixels = read_rgba8(gpu, &world.chunks.targets().unwrap().colour);
            let rgb = pixels
                .into_iter()
                .flat_map(|p| [p[0], p[1], p[2]].map(|c| c.saturating_mul(3)))
                .collect();
            image::RgbImage::from_raw(view.size[0], view.size[1], rgb)
                .unwrap()
                .save(std::path::Path::new(&dir).join(format!("{surface:?}-{n}.png")))
                .unwrap();
        }
    }
}

#[test]
fn ground_view_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    matches(&gpu, &planet, view);
}

/// Level-0 columns near a face's far corner (indices past 2^26), looking
/// across the face's edge 3 m away.
#[test]
fn ground_view_across_a_face_edge_matches_cpu_ray_casts() {
    across_a_face_edge(PlanetRecipe::default().voxel_size_m, false);
}

/// The same on an Earth of the smallest voxels it may have: just under 2^29
/// cells a face, the most there are (`grid::MAX_FACE_CELLS`).
#[test]
fn the_largest_grid_matches_cpu_ray_casts_across_a_face_edge() {
    across_a_face_edge(0.019, false);
}

/// The same over a face's first columns, where the ground reads columns of
/// negative number, at a voxel size that is no whole number of 0.1 m cells.
#[test]
fn ground_view_across_a_low_face_edge_matches_cpu_ray_casts() {
    across_a_face_edge(0.25, true);
}

fn across_a_face_edge(voxel_size_m: f64, low: bool) {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        voxel_size_m,
        ..PlanetRecipe::default()
    })
    .unwrap();
    let grid = *planet.grid();
    let n = grid.cells();
    let i = if low { 29 } else { n - 30 };
    let j = (n - n / 10..n)
        .step_by(997)
        .find(|&j| planet.column_top(4, i, j, 0) > 40)
        .expect("land near the edge");
    assert!(low || (i >= 1 << 26 && j >= 1 << 26));
    let dir = grid.direction(4, f64::from(i) + 0.5, f64::from(j) + 0.5);
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    // Toward the edge: across it, the neighbouring face.
    let past = if low { -30.0 } else { f64::from(n) + 30.0 };
    let toward = grid.direction(4, past, f64::from(j) + 0.5) - dir;
    let forward = ((toward - up * toward.dot(up)).normalize() - up * 0.35).normalize();
    matches(&gpu, &planet, View::new(eye, forward.as_vec3(), [320, 180]));
}

/// An eye inside a cave network (`docs/volumes.md`): over the floor of a
/// passage or chamber near the test sites, an air cell with air around it,
/// walls, floor and ceiling within 12 m, looking along the passage.
fn find_cave(planet: &Planet) -> Option<(DVec3, Vec3)> {
    let grid = *planet.grid();
    let shift = planet.volumes()?.region_shift();
    let sites = (0..6u8)
        .flat_map(|face| [(0.37, 0.61), (0.2, 0.3), (0.7, 0.45)].map(|(a, b)| (face, a, b)));
    for (face, a, b) in sites {
        let (base, _) = grid.locate(planet.surface_point(land(planet, face, a, b), 0.0));
        for n in 0..25 {
            let (ri, rj) = ((base.i >> shift) + n % 5 - 2, (base.j >> shift) + n / 5 - 2);
            for p in planet.cave_network(base.face, ri, rj).iter() {
                for t in [1, 2, 3] {
                    let at = |c: usize| (p.a[c] * (4 - t) + p.b[c] * t) / 4;
                    let k = ((at(2) + i64::from(p.rv) / 3) >> 2) as i32;
                    let (i, j) = ((at(0) >> 2) as i32, (at(1) >> 2) as i32);
                    let air = |di: i32, dj: i32, dk: i32| {
                        !planet.solid(Cell::new(base.face, i + di, j + dj, k + dk))
                    };
                    if !(-1..=1).all(|a| (-1..=1).all(|b| (-1..=1).all(|c| air(a, b, c)))) {
                        continue;
                    }
                    let eye = grid.cell_center(Cell::new(base.face, i, j, k));
                    let up = eye.normalize();
                    let end = grid.cell_center(Cell::new(
                        base.face,
                        (p.b[0] >> 2) as i32,
                        (p.b[1] >> 2) as i32,
                        k,
                    ));
                    let along = end - eye - up * (end - eye).dot(up);
                    let ahead = if along.length() > 1.0 {
                        along.normalize()
                    } else {
                        up.any_orthonormal_vector()
                    };
                    let forward = (ahead - up * 0.15).normalize();
                    if [-up, up]
                        .iter()
                        .all(|d| planet.raycast(eye, *d, 12.0).is_some())
                    {
                        return Some((eye, forward.as_vec3()));
                    }
                }
            }
        }
    }
    None
}

/// [`matches`] for an eye in a cave, printing what each side has there on
/// a mismatch: the CPU's cells and primitives over the eye's column, the
/// GPU's resident chunks over it.
fn cave_matches(gpu: &Gpu, planet: &Planet, eye: DVec3, forward: Vec3, capacity: Capacity) {
    let view = View::new(eye, forward, [320, 180]);
    let mut world = World::with_capacity(gpu, planet, capacity);
    let (compared, mismatched) = compare(gpu, &mut world, planet, &view);
    if mismatched * 1000 > compared {
        let (cell, _) = planet.grid().locate(eye);
        let column = planet.volume_column(cell.face, cell.i, cell.j, 0);
        eprintln!(
            "eye {cell:?}: top {} below {} above {} primitives {:?}",
            column.top, column.below, column.above, column.primitives
        );
        let kinds: String = (cell.k - 40..cell.k + 40)
            .map(|k| {
                if planet.solid(Cell::new(cell.face, cell.i, cell.j, k)) {
                    '#'
                } else {
                    '.'
                }
            })
            .collect();
        eprintln!("cpu cells k {}..: {kinds}", cell.k - 40);
        for (key, occupied, drawn) in
            world
                .chunks
                .chunks_over(VolumeId(0), cell.face, cell.i, cell.j)
        {
            eprintln!("gpu {key:?} occupied {occupied:?} drawn {drawn}");
        }
    }
    assert!(compared > 1000, "{compared} pixels compared");
    assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
}

/// Cave networks render exactly from inside: walls, floor and ceiling.
#[test]
fn cave_view_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let (eye, forward) = find_cave(&planet).expect("a cave near the test sites");
    cave_matches(&gpu, &planet, eye, forward, TEST_CAPACITY);
}

/// Caves 600 m deep: networks far under the ground.
#[test]
fn deep_cave_view_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let mut stack = TerrainLayers::earth();
    stack.volumes.caves.depth_min_m = 400.0;
    stack.volumes.caves.depth_max_m = 600.0;
    stack.volumes.caves.max_depth_m = 900.0;
    let planet = Planet::new(PlanetRecipe {
        terrain: stack.source(7),
        ..Default::default()
    })
    .unwrap();
    let (eye, forward) = find_cave(&planet).expect("a cave near the test sites");
    // The view wants more chunks than TEST_CAPACITY holds, whose scale (3)
    // then lets cells in the compared range be coarser than level 0.
    let capacity = Capacity {
        chunks: 49152,
        ..TEST_CAPACITY
    };
    cave_matches(&gpu, &planet, eye, forward, capacity);
}

/// Lava tubes on the Moon: wide flat-floored passages under the regolith.
#[test]
fn lava_tube_view_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        terrain: TerrainLayers::moon().source(7),
        ..Default::default()
    })
    .unwrap();
    let (eye, forward) = find_cave(&planet).expect("a lava tube near the test sites");
    cave_matches(&gpu, &planet, eye, forward, TEST_CAPACITY);
}

/// The same in voxels of 1 m, whose cave regions are 2^8 cells (the least):
/// their networks, read on finer reference ground than 2^10 cells had.
#[test]
fn a_cave_of_metre_voxels_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        voxel_size_m: 1.0,
        ..Default::default()
    })
    .unwrap();
    let caves = TerrainLayers::earth().volumes.caves;
    assert_eq!(caves.region_shift(1.0), 8);
    let (eye, forward) = find_cave(&planet).expect("a cave near the test sites");
    cave_matches(gpu, &planet, eye, forward, TEST_CAPACITY);
}

/// An eye over a cliff shape, looking up the slope: a column whose cells
/// the cliff layer moved off the heightfield by two cells or more.
fn find_overhang(planet: &Planet) -> Option<(DVec3, Vec3)> {
    let grid = *planet.grid();
    let mut next = xorshift(0x1D8E_4E27_C47D_124F);
    let sites = (0..6u8)
        .flat_map(|face| [(0.37, 0.61), (0.2, 0.3), (0.7, 0.45)].map(|(a, b)| (face, a, b)));
    for (face, a, b) in sites {
        let (base, _) = grid.locate(planet.surface_point(land(planet, face, a, b), 0.0));
        for _ in 0..20_000 {
            let i = base.i + (next() % 40_000) as i32 - 20_000;
            let j = base.j + (next() % 40_000) as i32 - 20_000;
            let column = planet.volume_column(base.face, i, j, 0);
            if column.cliff.cells < 20 {
                continue;
            }
            let top = |di: i32, dj: i32| planet.column_top(base.face, i + di, j + dj, 0);
            let (si, sj) = (top(20, 0) - top(-20, 0), top(0, 20) - top(0, -20));
            let t = top(0, 0);
            let above = column.cliff.cells;
            if (t - above..t + above)
                .filter(|&k| planet.solid(Cell::new(base.face, i, j, k)) != (k < t))
                .count()
                < 2
            {
                continue;
            }
            let eye = planet.surface_point(grid.cell_center(Cell::new(base.face, i, j, t)), 2.0);
            let up = eye.normalize();
            let (di, dj) = if si.abs() >= sj.abs() {
                (si.signum(), 0)
            } else {
                (0, sj.signum())
            };
            let along = grid.cell_center(Cell::new(base.face, i + di, j + dj, t))
                - grid.cell_center(Cell::new(base.face, i, j, t));
            let forward = ((along - up * along.dot(up)).normalize() - up * 0.3).normalize();
            return Some((eye, forward.as_vec3()));
        }
    }
    None
}

/// Cliff shapes render exactly: ledges and undercuts on steep ground.
#[test]
fn overhang_view_matches_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let mut stack = TerrainLayers::earth();
    stack.volumes.caves.enabled = false;
    stack.layers.push(Layer {
        coverage: 0.6,
        ..Layer::new(LayerKind::Cliffs)
    });
    let planet = Planet::new(PlanetRecipe {
        terrain: stack.source(7),
        ..Default::default()
    })
    .unwrap();
    let (eye, forward) = find_overhang(&planet).expect("an overhang near the test sites");
    matches(&gpu, &planet, View::new(eye, forward, [320, 180]));
}

/// Small worlds seen whole from orbit: every ray that meets the ground on the
/// CPU meets it as drawn. A chunk's raster box stands cells off its cube of
/// the grid there, and a walk started at the cube passed the ground the
/// seeding box overhung.
#[test]
fn a_small_world_seen_from_orbit_has_no_holes() {
    let Some(gpu) = gpu() else { return };
    let mut terrain = TerrainLayers::flat().heightfield();
    terrain.layers = vec![Layer {
        height_m: 110.0,
        scale_km: 0.9,
        octaves: 5,
        persistence: 0.45,
        ..Layer::new(LayerKind::Hills)
    }];
    for (radius, seed, toward, off) in [
        (1_100.0, 11, DVec3::new(1.0, 1.0, 0.3), 1_000.0),
        (1_100.0, 11, DVec3::ONE, 1_700.0),
        (1_000.0, 12, DVec3::new(-1.0, 0.1, 1.0), 3_000.0),
    ] {
        let planet = Planet::new(PlanetRecipe {
            radius_m: radius,
            voxel_size_m: 1.0,
            terrain: terrain.source(seed),
            ..Default::default()
        })
        .unwrap();
        let up = toward.normalize();
        let eye = up * (radius + off);
        let view = View::new(eye, -up.as_vec3(), [640, 360]);
        let hits = World::new(gpu, &planet).settle(gpu, &planet, &view);
        let view_proj = view.view_proj(&planet);
        let (mut compared, mut holes) = (0, Vec::new());
        for y in (0..view.size[1]).step_by(2) {
            for x in (0..view.size[0]).step_by(2) {
                let ray = view.pixel_dir(view_proj, x, y);
                // Not the outline: a coarse cell's hill may let a ray by.
                if eye.cross(ray).length() > 0.85 * radius {
                    continue;
                }
                let cpu = planet.raycast(eye, ray, off + radius).expect("ground");
                compared += 1;
                let drawn = hits[(y * view.size[0] + x) as usize];
                if !drawn.is_some_and(|h| (h.distance - cpu.distance).abs() < 60.0) {
                    holes.push((x, y, cpu.cell, cpu.distance, drawn));
                }
            }
        }
        assert!(compared > 5_000, "{compared} pixels compared");
        assert!(
            holes.is_empty(),
            "{off} m over {up:.2}: {} of {compared} pixels, the first {:?}",
            holes.len(),
            &holes[..holes.len().min(8)]
        );
    }
}

/// Three sizes of world under the same hills: the ground at a walker's feet is
/// as fine on a world a kilometre in radius as on the Moon and on Earth, cell for
/// cell the CPU's, and from there or from far away no cell past the finest
/// covers more than a pixel.
#[test]
fn the_ground_is_as_fine_on_a_small_world_as_on_an_earth() {
    /// Where cells of 10 cm cover a pixel and more (m).
    const FINEST_WITHIN: f64 = 32.0;
    let Some(gpu) = gpu() else { return };
    let mut hills = TerrainLayers::flat().heightfield();
    hills.layers = vec![Layer {
        height_m: 6.0,
        scale_km: 0.2,
        octaves: 4,
        persistence: 0.4,
        ..Layer::new(LayerKind::Hills)
    }];
    let dir = DVec3::new(0.31, 0.87, 0.38).normalize();
    // The mean size of a cell (pixels) at 2 to 4 m, to 8, to 16 and to 32.
    let mut near = Vec::new();
    // How many pixels of a thousand may meet a neighbour of the CPU's cell: a
    // chunk's affine frame is off the curved grid by 5 mm on the smallest
    // world (`compare`), which a ray grazing the ground 15 m off passes 4 cm
    // along it.
    for (name, radius, neighbours) in [
        ("kilometre", 1_000.0, 3),
        ("Moon", 1_737_400.0, 1),
        ("Earth", 6_371_000.0, 1),
    ] {
        let planet = Planet::new(PlanetRecipe {
            radius_m: radius,
            terrain: hills.source(7),
            ..Default::default()
        })
        .unwrap();
        let mut world = World::new(gpu, &planet);
        // A cell of a hit in pixels.
        let covers = |view: &View, h: &PickHit| {
            planet.grid().voxel_size() * f64::from(1u32 << h.level)
                / (h.distance * view.pixel_angle())
        };
        let coarse_fit = |view: &View, hits: &[Option<PickHit>], from: &str| {
            let coarse = hits.iter().flatten().filter(|h| h.level > 0);
            let worst = coarse.map(|h| covers(view, h)).fold(0.0, f64::max);
            assert!(
                worst <= 1.0,
                "{name} from {from}: a cell covers {worst:.2} pixels"
            );
        };

        let walker = ground_view(&planet, dir, [320, 180]);
        let (compared, mismatched) = compare(gpu, &mut world, &planet, &walker);
        assert!(compared > 1_000, "{name}: {compared} pixels compared");
        assert!(
            mismatched * 1000 <= compared * neighbours,
            "{name}: {mismatched}/{compared}"
        );
        let hits = world.chunks.read_hits();
        coarse_fit(&walker, &hits, "the ground");
        let mut rings = [(0u32, 0.0f64); 4];
        for h in hits.iter().flatten().filter(|h| h.distance < FINEST_WITHIN) {
            assert_eq!(h.level, 0, "{name}: {h:?}");
            let ring = &mut rings[(h.distance.log2() as usize).clamp(1, 4) - 1];
            ring.0 += 1;
            ring.1 += covers(&walker, h);
        }
        near.push((name, rings.map(|(n, sum)| sum / f64::from(n))));

        // A tenth of the radius up, over the horizon's curve.
        let eye = planet.surface_point(dir, radius * 0.1);
        let ahead = dir.any_orthonormal_vector();
        let far = View::new(eye, (ahead - dir).as_vec3(), walker.size);
        let hits = world.settle(gpu, &planet, &far);
        let drawn = hits.iter().flatten().count();
        assert!(drawn > 40_000, "{name}: ground in {drawn} pixels");
        coarse_fit(&far, &hits, "far away");
    }
    let (_, earth) = near[2];
    for (name, rings) in &near {
        for (cell, wanted) in rings.iter().zip(earth) {
            assert!(
                (cell / wanted - 1.0).abs() < 0.05,
                "{name}: cells of {rings:.2?} pixels, {earth:.2?} on Earth"
            );
        }
    }
}

/// A planet and its asteroids get as fine as wanted soon after they come. The
/// roots of smooth worlds, not measured yet, can pass the chunk budget alone,
/// which makes the cut the coarsest there is; that goes with their count, not
/// 2% a plan.
#[test]
fn worlds_that_just_came_get_fine_soon() {
    /// At 2% a plan the scale alone takes 550 from the coarsest.
    const PLANS: usize = 300;
    let Some(gpu) = gpu() else { return };
    let recipe = |radius_m, height_m, scale_km, seed| {
        let mut terrain = TerrainLayers::flat().heightfield();
        terrain.layers = vec![Layer {
            height_m,
            scale_km,
            octaves: 5,
            persistence: 0.4,
            ..Layer::new(LayerKind::Hills)
        }];
        PlanetRecipe {
            radius_m,
            voxel_size_m: 0.25,
            surface: Surface::Smooth,
            terrain: terrain.source(seed),
            ..Default::default()
        }
    };
    let planet = Planet::new(recipe(20_000.0, 44.0, 0.48, 1)).unwrap();
    let mut world = World::with_capacity(gpu, &planet, Capacity::default());
    for n in 0..6u32 {
        let rock = Planet::new(recipe(1_000.0, 110.0, 0.9, 11 + u64::from(n))).unwrap();
        world.chunks.add_volume(
            u64::from(n) + 1,
            &rock,
            helio_pass_voxel_planet::volume::VolumeTransform {
                position: DVec3::new(f64::from(n) * 4_000.0, 0.0, -60_000.0),
                ..Default::default()
            },
        );
    }
    world.chunks.wait_for_pipelines().unwrap();
    let eye = planet.surface_point(DVec3::new(-0.6, 0.35, -0.7), 400.0);
    let view = View::new(eye, -eye.as_vec3(), [640, 360]);
    // Counted in plans, not frames: only a plan changes the scale, and how
    // many frames one takes is the machine's speed.
    let (mut coarsest, mut scale, mut plans) = (1.0f64, 0.0, 0);
    let mut patience = Patience::new();
    while !world.chunks.settled() {
        let stats = world.frame(gpu, &planet, &view, None);
        scale = stats.scale;
        coarsest = coarsest.max(scale);
        plans += usize::from(stats.planned);
        patience.wait(&world.chunks, &stats);
    }
    eprintln!(
        "scale {coarsest:.0}, then {scale:.2} after {plans} plans, {} frames",
        world.frame
    );
    assert!(
        coarsest > 1000.0,
        "the roots alone pass the budget: {coarsest}"
    );
    assert!(
        plans <= PLANS && scale == 1.0,
        "scale {scale:.2} after {plans} plans, {} frames",
        world.frame
    );
}

/// Rays that skim the ground: an eye a hand over a plain and over hills,
/// looking level, whose rays pass hundreds of cells beside the surface.
#[test]
fn grazing_views_match_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let plain = Planet::new(PlanetRecipe {
        terrain: TerrainLayers::flat().source(3),
        ..Default::default()
    })
    .unwrap();
    let earth = Planet::new(PlanetRecipe::default()).unwrap();
    for (planet, over, turn) in [(&plain, 0.15, 0.0), (&plain, 0.6, 1.1), (&earth, 0.3, 0.0)] {
        let dir = if over == 0.3 {
            land(planet, 4, 0.37, 0.61)
        } else {
            planet.grid().direction(1, 1.0e7 + 0.3, 2.0e7 + 0.6)
        };
        let eye = planet.surface_point(dir, over);
        let up = eye.normalize();
        let along = up.any_orthonormal_vector();
        let level = along * f64::cos(turn) + up.cross(along) * f64::sin(turn);
        matches(gpu, planet, View::new(eye, level.as_vec3(), [240, 135]));
    }
}

/// Thin floors over each other with air between, seen from between them along
/// them: a ray crosses many empty slabs, and only the cells of a floor's edge
/// stop it.
#[test]
fn rays_between_thin_floors_match_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let ground = planet.surface_point(dir, 0.0);
    let up = ground.normalize();
    let side = up.any_orthonormal_vector();
    for n in 0..20 {
        let floor = Brush {
            center: (ground + side * 14.0 + up * (4.0 + 0.7 * f64::from(n))).to_array(),
            radius: 9.0,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.05,
        };
        planet.apply(floor).unwrap();
    }
    // From outside, and from between the tenth and the next.
    let mut world = World::new(gpu, &planet);
    for (away, tilt) in [(0.0, 0.0), (0.0, 0.35), (12.0, 0.0), (12.0, -0.02)] {
        let eye = ground + side * away + up * (4.0 + 0.7 * 9.5);
        let view = View::new(eye, (side + up * tilt).as_vec3(), [240, 135]);
        let (compared, mismatched) = compare(gpu, &mut world, &planet, &view);
        assert!(compared > 1000, "{compared} pixels compared");
        assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
    }
}

/// Into a cave from outside: a slanting tunnel into a hall, its mouth, its
/// walls beside the rays and the hall's far wall.
#[test]
fn rays_that_enter_a_cave_match_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let mouth = planet.surface_point(dir, 0.0);
    let up = mouth.normalize();
    let down = (up.any_orthonormal_vector() - up * 0.7).normalize();
    let mut dig = |at: DVec3, radius: f64| {
        planet
            .apply(Brush {
                center: at.to_array(),
                radius,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
    };
    for n in 0..24 {
        dig(mouth + down * f64::from(n), 1.4);
    }
    dig(mouth + down * 30.0, 8.0);
    let mut world = World::new(gpu, &planet);
    for (back, turn) in [(3.0, 0.0), (0.0, 0.0), (0.0, 0.05)] {
        let eye = mouth - down * back;
        let forward = down + down.any_orthonormal_vector() * turn;
        let view = View::new(eye, forward.as_vec3(), [240, 135]);
        let (compared, mismatched) = compare(gpu, &mut world, &planet, &view);
        assert!(compared > 1000, "{compared} pixels compared");
        assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
    }
}

/// A flight over a cube face's edge and past a corner, up and down through
/// the levels, not waited for: in every frame each ray that meets the ground
/// on the CPU meets it as drawn, within the cells drawn there.
#[test]
fn a_flight_over_face_edges_and_levels_has_no_holes() {
    let Some(gpu) = gpu() else { return };
    let radius = 2_500.0;
    let mut terrain = TerrainLayers::flat().heightfield();
    terrain.layers = vec![Layer {
        height_m: 60.0,
        scale_km: 0.9,
        octaves: 5,
        persistence: 0.45,
        ..Layer::new(LayerKind::Hills)
    }];
    let planet = Planet::new(PlanetRecipe {
        radius_m: radius,
        voxel_size_m: 0.5,
        terrain: terrain.source(11),
        ..Default::default()
    })
    .unwrap();
    let grid = *planet.grid();
    // From face 4 over its edge to face 0, close by the corner of face 2.
    let from = DVec3::new(0.75, 0.70, 1.0).normalize();
    let to = DVec3::new(1.0, 0.80, 0.70).normalize();
    let pose = |t: f64| {
        let high = 150.0 + 130.0 * (t * 9.0).cos();
        let eye = planet.surface_point(from.lerp(to, t).normalize(), high);
        let up = eye.normalize();
        let on = (to - from).normalize();
        let on = (on - up * on.dot(up)).normalize();
        View::new(eye, (on - up * 0.55).as_vec3(), [160, 90])
    };
    let mut world = World::new(gpu, &planet);
    world.settle(gpu, &planet, &pose(0.0));
    let (mut compared, mut off) = (0, 0);
    let mut faces = std::collections::BTreeSet::new();
    let mut levels = std::collections::BTreeSet::new();
    let mut switched = 0;
    for n in 0..=48 {
        let view = pose(f64::from(n) / 48.0);
        switched += world.frame(gpu, &planet, &view, None).fading_nodes;
        let hits = world.chunks.read_hits();
        let view_proj = view.view_proj(&planet);
        let pixels: Vec<(u32, u32)> = (0..view.size[1])
            .step_by(3)
            .flat_map(|y| (0..view.size[0]).step_by(3).map(move |x| (x, y)))
            .collect();
        let rays = pixels.par_iter().filter_map(|&(x, y)| {
            let ray = view.pixel_dir(view_proj, x, y);
            let cpu = planet.raycast(view.eye, ray, 1_500.0)?;
            let met = view.eye + ray * cpu.distance;
            // Not those that skim it: a coarse cell's hill may let them by.
            if ray.dot(met.normalize()) > -0.2 {
                return None;
            }
            let hit = hits[(y * view.size[0] + x) as usize];
            let hit = hit.unwrap_or_else(|| panic!("frame {n}: a hole at {x},{y}, {cpu:?}"));
            let met = view.eye + ray * hit.distance;
            let cell = grid.locate(met).0;
            let top = planet.column_top(cell.face, cell.i, cell.j, 0);
            let over = grid.height(met) - f64::from(top) * grid.voxel_size();
            Some((hit, over.abs() / grid.level_size(hit.level)))
        });
        for (hit, cells) in rays.collect::<Vec<_>>() {
            compared += 1;
            off += usize::from(cells > 3.0);
            faces.insert(hit.cell.face);
            levels.insert(hit.level);
        }
    }
    eprintln!("{compared} rays, {off} off, {switched} switching, {faces:?}, {levels:?}");
    assert!(compared > 20_000 && switched > 100);
    assert!(
        faces.len() >= 3 && levels.len() >= 3,
        "{faces:?}, {levels:?}"
    );
    assert!(
        off * 500 <= compared,
        "{off} of {compared} not on the ground"
    );
}

/// Built and dug where the numbers of layers are the largest a world has: a
/// tower and a hall millions of metres over and under a plane of 1 cm voxels,
/// and at a large planet's core.
#[test]
fn edits_at_the_last_layers_render_exactly() {
    let Some(gpu) = gpu() else { return };
    for high in [5_000_000.0, -5_000_000.0] {
        let mut planet = Planet::new(PlanetRecipe {
            shape: Shape::InfinitePlane,
            voxel_size_m: 0.01,
            terrain: TerrainLayers::flat().source(3),
            ..Default::default()
        })
        .unwrap();
        let at = DVec3::new(3.0, high, -4.0);
        let cube = |by: DVec3, radius: f64, op| Brush {
            center: (at + by).to_array(),
            radius,
            shape: BrushShape::Cube,
            op,
            material: material::BRICK,
            height: 0.0,
        };
        if high < 0.0 {
            planet
                .apply(cube(DVec3::ZERO, 1.5, BrushOp::Remove))
                .unwrap();
        }
        for (by, radius) in [
            (DVec3::new(0.1, -0.35, 0.0), 0.25),
            (DVec3::new(-0.15, -0.05, 0.1), 0.08),
            (DVec3::new(0.1, 0.0, -0.1), 0.05),
        ] {
            planet.apply(cube(by, radius, BrushOp::Add)).unwrap();
        }
        let eye = at + DVec3::new(0.3, 0.2, 0.4);
        let view = View::new(eye, (at - eye - DVec3::Y * 0.1).as_vec3(), [240, 135]);
        let (compared, mismatched) = compare(gpu, &mut World::new(gpu, &planet), &planet, &view);
        assert!(compared > 1000, "{compared} pixels compared at {high}");
        assert!(mismatched * 1000 <= compared, "{mismatched}/{compared}");
    }
}

/// Finite and infinite planes, from the ground and from above.
#[test]
fn plane_views_match_canonical_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    for shape in [Shape::Plane, Shape::InfinitePlane] {
        let planet = Planet::new(PlanetRecipe {
            shape,
            plane_size_m: 3_000.0,
            ..Default::default()
        })
        .unwrap();
        for (x, z, height, pitch) in [(12.3, -45.6, 1.7, -0.35), (-300.0, 250.0, 8.0, -1.2)] {
            let eye = planet.surface_point(DVec3::new(x, 0.0, z), height);
            matches(
                &gpu,
                &planet,
                View::new(eye, Vec3::new(0.8, pitch, 0.6), [320, 180]),
            );
        }
    }
}

/// A plan's nodes are generated once: those found empty (a plane's estimated
/// layers are mostly air) not again each frame until the next plan, which
/// kept the planner reading their events for seconds.
#[test]
fn a_plan_is_generated_once() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 3_000.0,
        ..Default::default()
    })
    .unwrap();
    let eye = planet.surface_point(DVec3::new(12.3, 0.0, -45.6), 1.7);
    let view = View::new(eye, Vec3::new(0.8, -0.35, 0.6), [320, 180]);
    let mut world = World::new(gpu, &planet);
    let (mut since_plan, mut emptied) = (0, 0);
    let mut patience = Patience::new();
    loop {
        let stats = world.frame(gpu, &planet, &view, None);
        if stats.planned {
            since_plan = 0;
        }
        since_plan += stats.generated_chunks;
        emptied += stats.emptied_chunks;
        assert!(
            since_plan <= stats.requests,
            "frame {}: {since_plan} chunks generated for a plan of {}",
            world.frame,
            stats.requests
        );
        if world.chunks.settled() {
            break;
        }
        patience.wait(&world.chunks, &stats);
    }
    eprintln!("settled in {} frames, {emptied} found empty", world.frame);
    // About 4200; 5659 when those a plan still wanted were generated again
    // each frame until the next.
    assert!(
        (100..4_900).contains(&emptied),
        "{emptied} chunks found empty"
    );
}

/// A dug sphere and a raised cube.
#[test]
fn brushes_render_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let eye = planet.surface_point(dir, 3.0);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let ground = planet.surface_point(dir, 0.0) + side * 4.0;
    planet
        .apply(Brush {
            center: ground.to_array(),
            radius: 2.5,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    planet
        .apply(Brush {
            center: (ground + side * 3.0 + up * 1.5).to_array(),
            radius: 0.8,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    matches_exactly(
        &gpu,
        &planet,
        View::new(eye, (side - up * 0.6).normalize().as_vec3(), [320, 180]),
        1000,
    );
}

/// Cubes turned against the ground, dug and built: the GPU's integer test
/// takes the same cells as the CPU's, on a world of cells and on a smooth one.
#[test]
fn tilted_brushes_are_drawn_where_the_cpu_meets_them() {
    let Some(gpu) = gpu() else { return };
    for surface in [Surface::Blocks, Surface::Smooth] {
        let mut planet = Planet::new(PlanetRecipe {
            surface,
            ..Default::default()
        })
        .unwrap();
        let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
        let ahead = planet
            .raycast(view.eye, view.forward.as_dvec3(), 200.0)
            .expect("ground ahead");
        let at = view.eye + view.forward.as_dvec3() * ahead.distance;
        let up = at.normalize();
        let side = view.forward.as_dvec3().cross(view.eye).normalize();
        for (centre, turned, op) in [
            (at - side * 1.6, (up + side).normalize(), BrushOp::Remove),
            // Lying along the world's axes, whatever the ground does.
            (at + side * 1.6, DVec3::Y, BrushOp::Add),
            (at + side * 4.0 + up, (up * 2.0 - side).normalize(), BrushOp::Add),
        ] {
            planet
                .apply(Brush {
                    center: centre.to_array(),
                    radius: 1.0,
                    shape: BrushShape::Tilted {
                        up: encode_up(turned).expect("a direction"),
                    },
                    op,
                    material: material::BRICK,
                    height: 0.0,
                })
                .unwrap();
        }
        match surface {
            Surface::Blocks => matches_exactly(&gpu, &planet, view, 1000),
            _ => matches(&gpu, &planet, view),
        }
    }
}

/// The floor of a ball 10 km across, dug from the surface: from a few metres
/// over it, looking across it.
#[test]
fn a_planet_scale_dig_renders_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 2, 0.47, 0.52);
    let ground = planet.surface_point(dir, 0.0);
    let up = ground.normalize();
    planet
        .apply(Brush {
            center: ground.to_array(),
            radius: 10_000.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    let side = up.any_orthonormal_vector();
    for (off, height, pitch) in [(0.0, 3.0, -0.5), (2_500.0, 4.0, -0.4), (6_000.0, 3.0, -0.3)] {
        let floor = ground - up * 10_000.0 + side * off;
        let floor = planet.surface_point(floor + up * 9_000.0, 0.0);
        let eye = floor + up * height;
        let view = View::new(
            eye,
            (up.cross(side) + up * pitch).normalize().as_vec3(),
            [320, 180],
        );
        let (compared, mismatched) = compare(&gpu, &mut World::new(&gpu, &planet), &planet, &view);
        eprintln!("off {off}: {mismatched}/{compared}");
        assert!(compared > 1000, "{compared} pixels compared");
        assert_eq!(mismatched, 0, "off {off}");
    }
}

/// The floor of a ball dug from the surface, seen from its centre across
/// it: every pixel's ray enters its nearest box. Far boxes lie metres apart
/// in depth, where a standard (not reversed) depth, precise to
/// distance^2 / near 2^-24, cannot tell them apart: a ray seeded in the
/// farther box entered it by its side, under the nearer one's cells. A 2 mm
/// near plane: 1.5 km away, ties 70 m deep.
#[test]
fn a_dug_floor_seen_from_afar_shows_its_nearest_cells() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 2, 0.47, 0.52);
    let ground = planet.surface_point(dir, 0.0);
    let up = ground.normalize();
    let radius = 1_500.0;
    planet
        .apply(Brush {
            center: ground.to_array(),
            radius,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    let side = up.any_orthonormal_vector();
    let view = View {
        near: 0.002,
        ..View::new(
            ground + up * 6.0,
            (side - up * 0.5).normalize().as_vec3(),
            [480, 270],
        )
    };
    let hits = World::new(&gpu, &planet).settle(&gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let (mut compared, mut beyond) = (0, 0);
    for y in (0..view.size[1]).step_by(12) {
        for x in (0..view.size[0]).step_by(12) {
            let dir = view.pixel_dir(view_proj, x, y);
            let Some(cpu) = planet.raycast(view.eye, dir, 4.0 * radius) else {
                continue;
            };
            // The ball's wall and floor, well under the natural ground: at
            // the rim the ground left over the ball thins to slivers a
            // coarse cell does not hold.
            let at = view.eye + dir * cpu.distance;
            let under = planet.column_top(cpu.cell.face, cpu.cell.i, cpu.cell.j, 0) - cpu.cell.k;
            if ((at - ground).length() - radius).abs() > 1.0
                || f64::from(under) * planet.grid().voxel_size() < 30.0
            {
                continue;
            }
            let Some(drawn) = hits[(y * view.size[0] + x) as usize] else {
                continue;
            };
            compared += 1;
            // A level's cells sit within a cell or so of the exact ground.
            let cell = planet.grid().voxel_size() * f64::from(1u32 << drawn.level);
            if (drawn.distance - cpu.distance).abs() > 3.0 * cell + 0.5 {
                beyond += 1;
                if beyond < 8 {
                    eprintln!(
                        "pixel {x},{y}: drawn {:.2} m at level {} entered {:?}, cpu {:.2} m",
                        drawn.distance, drawn.level, drawn.entered, cpu.distance
                    );
                }
            }
        }
    }
    eprintln!("compared {compared}, {beyond} beyond three cells");
    assert!(compared > 500, "{compared} compared");
    assert_eq!(beyond, 0);
}

/// Flat-topped boxes (what Flatten stamps): a slab removed above a level
/// and one filled below it, across a hillside.
#[test]
fn box_brushes_render_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let ground = planet.surface_point(dir, 0.0);
    for n in 0..6 {
        let at = ground + side * (f64::from(n) * 2.5);
        planet
            .apply(Brush {
                center: (at + up * 1.5).to_array(),
                radius: 1.3,
                shape: BrushShape::Cube,
                op: BrushOp::Remove,
                material: 0,
                height: 1.5,
            })
            .unwrap();
        planet
            .apply(Brush {
                center: (at - up * 0.75).to_array(),
                radius: 1.3,
                shape: BrushShape::Cube,
                op: BrushOp::Add,
                material: material::BRICK,
                height: 0.75,
            })
            .unwrap();
    }
    let eye = ground + up * 4.0 - side * 5.0 + up.cross(side) * 3.0;
    let forward = ((ground + side * 6.0) - eye).normalize().as_vec3();
    matches_exactly(&gpu, &planet, View::new(eye, forward, [320, 180]), 1000);
}

/// Heaps of slabs, stairs and posts, turned each way, seen from outside and
/// from between them, on a planet and a plane.
#[test]
fn shaped_blocks_render_exactly() {
    let Some(gpu) = gpu() else { return };
    let plane = PlanetRecipe {
        shape: Shape::Plane,
        voxel_size_m: 0.5,
        ..PlanetRecipe::default()
    };
    for recipe in [PlanetRecipe::default(), plane] {
        let mut planet = Planet::new(recipe).unwrap();
        let voxel = planet.grid().voxel_size();
        let dir = match planet.grid().is_plane() {
            true => DVec3::new(20.0, 0.0, 30.0),
            false => land(&planet, 1, 0.52, 0.48),
        };
        let up = planet.grid().up(dir);
        let side = up.any_orthonormal_vector();
        let ground = planet.surface_point(dir, 0.0);
        let forms = [
            BlockShape::SLAB,
            BlockShape::SLAB.flipped(),
            BlockShape::STAIRS,
            BlockShape::STAIRS.turned(1),
            BlockShape::STAIRS.turned(2).flipped(),
            BlockShape::CORNER_STAIRS.turned(3),
            BlockShape::POST,
            BlockShape::PANEL.turned(1),
        ];
        planet.set_shapes(BlockShapes::new((100..).zip(forms)));
        for n in 0..24u32 {
            let along = side * f64::from(n % 6) + up.cross(side) * f64::from(n / 6);
            planet
                .apply(Brush {
                    center: (ground + along * voxel * 5.0 + up * voxel).to_array(),
                    radius: voxel * (1.2 + 0.3 * f64::from(n % 4)),
                    shape: BrushShape::Sphere,
                    op: BrushOp::Add,
                    material: 100 + n % forms.len() as u32,
                    height: 0.0,
                })
                .unwrap();
        }
        let mut world = World::new(&gpu, &planet);
        let middle = ground + (side * 12.0 + up.cross(side) * 7.0) * voxel;
        for eye in [
            ground - side * voxel * 14.0 + up * voxel * 12.0,
            middle + up * voxel * 2.2,
        ] {
            let look = (middle + up * voxel - eye + side * voxel * 6.0).normalize();
            let view = View::new(eye, look.as_vec3(), [320, 180]);
            let (compared, mismatched) = compare(&gpu, &mut world, &planet, &view);
            assert!(compared > 1000, "{compared} pixels compared");
            // A ray through the corner between two half cells may round to
            // either side of it.
            assert!(mismatched * 2000 <= compared, "{mismatched}/{compared}");
        }
    }
}

/// Destruction to any depth: at the bottom of a 600 m shaft, and 300 m up
/// it with the same world.
#[test]
fn a_deep_shaft_renders_exactly_at_any_depth() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 3, 0.41, 0.57);
    let ground = planet.surface_point(dir, 0.0);
    let up = planet.grid().up(ground);
    let mut depth = -10.0;
    while depth < 600.0 {
        planet
            .apply(Brush {
                center: (ground - up * depth).to_array(),
                radius: 2.0,
                shape: BrushShape::Cube,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
        depth += 3.0;
    }
    let mut world = World::new(&gpu, &planet);
    let side = up.any_orthonormal_vector();
    for (depth, pitch) in [(590.0, -0.6), (290.0, 0.4)] {
        let view = View::new(
            ground - up * depth + side * 0.7,
            (side + up * pitch).normalize().as_vec3(),
            [256, 144],
        );
        let (compared, mismatched) = compare(&gpu, &mut world, &planet, &view);
        assert!(compared > 1000, "{depth} m: {compared} compared");
        assert_eq!(mismatched, 0, "{depth} m");
    }
}

/// A crater 3 km wide: on its floor.
#[test]
fn a_planet_scale_crater_renders_exactly_on_its_floor() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let ground = planet.surface_point(land(&planet, 5, 0.33, 0.52), 0.0);
    let up = planet.grid().up(ground);
    planet
        .apply(Brush {
            center: ground.to_array(),
            radius: 3_000.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    let eye = ground - up * (3_000.0 - 1.7);
    assert!(
        !planet.solid(planet.grid().locate(eye).0),
        "the eye is in the crater"
    );
    let forward = (up.any_orthonormal_vector() - up * 0.4)
        .normalize()
        .as_vec3();
    matches_exactly(&gpu, &planet, View::new(eye, forward, [256, 144]), 1000);
}

/// The whole planet is destructible: a 3 km world with its core hollowed
/// out, seen from inside the hollow. The rock between the hollow's wall and
/// the surface takes no chunks (each tile's solid gap), the hollow is air
/// under each tile's chunks. On a world this small the chunks' affine
/// frames bend from the grid enough that a few grazing rays meet a corner's
/// neighbour.
#[test]
fn a_hollowed_core_renders_exactly_from_inside() {
    let Some(gpu) = gpu() else { return };
    let recipe = PlanetRecipe {
        radius_m: 3_000.0,
        terrain: TerrainLayers::earth().heightfield().source(7),
        ..Default::default()
    };
    let mut planet = Planet::new(recipe).unwrap();
    planet
        .apply(Brush {
            center: [0.0; 3],
            radius: 1_500.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    let up = DVec3::new(0.3, 0.9, 0.2).normalize();
    let eye = up * (1_500.0 - 1.7);
    assert!(
        !planet.solid(planet.grid().locate(eye).0),
        "the eye is in the hollow"
    );
    assert!(
        planet.solid(planet.grid().locate(up * 1_500.5).0),
        "the hollow has a wall"
    );
    let forward = (up.any_orthonormal_vector() + up * 0.5)
        .normalize()
        .as_vec3();
    matches(&gpu, &planet, View::new(eye, forward, [256, 144]));
}

/// A hall 40 m across dug 300 m under the ground: from its floor, its walls
/// and ceiling render exactly, and the rock between it and the surface takes
/// no chunks (a solid gap in each tile over it).
#[test]
fn an_underground_hall_renders_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let ground = planet.surface_point(land(&planet, 2, 0.43, 0.57), 0.0);
    let up = planet.grid().up(ground);
    let centre = ground - up * 300.0;
    planet
        .apply(Brush {
            center: centre.to_array(),
            radius: 20.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    let eye = centre - up * 18.0;
    assert!(
        !planet.solid(planet.grid().locate(eye).0),
        "the eye is in the hall"
    );
    let forward = (up.any_orthonormal_vector() + up * 0.3)
        .normalize()
        .as_vec3();
    matches_exactly(&gpu, &planet, View::new(eye, forward, [256, 144]), 1000);
}

/// A building of single 0.1 m blocks and a field of single-block holes
/// (about 18 000 block edits).
#[test]
fn thousands_of_block_edits_render_exactly() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let grid = *planet.grid();
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let ground = planet.surface_point(dir, 0.0);
    let block = |p: DVec3, op: BrushOp| {
        let (cell, _) = grid.locate(p);
        Brush {
            center: grid.cell_center(cell).to_array(),
            radius: grid.voxel_size() * 0.5,
            shape: BrushShape::Cube,
            op,
            material: if op == BrushOp::Add {
                material::BRICK
            } else {
                0
            },
            height: 0.0,
        }
    };
    let at = |x: i32, y: i32, z: i32| {
        ground
            + side * (f64::from(x) * 0.1)
            + fwd * (f64::from(z) * 0.1 + 6.0)
            + up * (f64::from(y) * 0.1 + 0.55)
    };
    let mut count = 0;
    for y in 0..60 {
        for x in -20..20 {
            for z in -20..20 {
                let wall = x == -20 || x == 19 || z == -20 || z == 19;
                if y % 10 == 0 || (wall && (x + z + y) % 7 != 0) {
                    planet.apply(block(at(x, y, z), BrushOp::Add)).unwrap();
                    count += 1;
                }
            }
        }
    }
    for x in -40..40 {
        for z in -30..-10 {
            if (x * 3 + z) % 2 == 0 {
                planet
                    .apply(block(
                        ground + side * (f64::from(x) * 0.1) + fwd * (f64::from(z) * 0.1)
                            - up * 0.05,
                        BrushOp::Remove,
                    ))
                    .unwrap();
                count += 1;
            }
        }
    }
    assert!(count > 12_000, "{count}");
    let eye = ground - fwd * 6.0 + up * 14.0 - side * 3.0;
    let forward = ((ground + fwd * 6.0) - eye).normalize().as_vec3();
    matches_exactly(&gpu, &planet, View::new(eye, forward, [320, 180]), 400);
}

/// Blocks of many materials over ground with single cells painted: every
/// pixel whose CPU hit is an edited cell draws that cell's own material, not
/// its leaf's.
#[test]
fn edited_cells_draw_their_own_materials() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let grid = *planet.grid();
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let ground = planet.surface_point(dir, 0.0);
    let kinds = [
        material::BRICK,
        material::PLANKS,
        material::COBBLE,
        material::WOOD,
        material::CLAY,
        material::SNOW,
        material::BASALT,
        material::SAND,
    ];
    let mut edited = std::collections::HashMap::new();
    let mut cell_brush = |planet: &mut Planet, cell: Cell, op: BrushOp, material: u32| {
        planet
            .apply(Brush {
                center: grid.cell_center(cell).to_array(),
                radius: grid.voxel_size() * 0.5,
                shape: BrushShape::Cube,
                op,
                material,
                height: 0.0,
            })
            .unwrap();
        edited.insert(cell, material);
    };
    // A wall of blocks, each cell its own material.
    for y in 0..24i32 {
        for x in -16..16 {
            let (cell, _) = grid.locate(
                ground + side * (f64::from(x) * 0.1) + fwd * 4.0 + up * (f64::from(y) * 0.1 + 0.55),
            );
            cell_brush(
                &mut planet,
                cell,
                BrushOp::Add,
                kinds[((x * 7 + y * 3).rem_euclid(8)) as usize],
            );
        }
    }
    // Ground cells painted in a checkerboard in front of it.
    for x in -16..16 {
        for z in 0..30i32 {
            if (x + z) % 2 != 0 {
                continue;
            }
            let (c, _) = grid
                .locate(ground + side * (f64::from(x) * 0.1) + fwd * (f64::from(z) * 0.1 + 0.5));
            let cell = Cell::new(c.face, c.i, c.j, planet.column_top(c.face, c.i, c.j, 0) - 1);
            assert!(planet.solid(cell));
            cell_brush(
                &mut planet,
                cell,
                BrushOp::Paint,
                kinds[((x + z * 5).rem_euclid(8)) as usize],
            );
        }
    }
    let eye = ground - fwd * 2.0 + up * 3.0;
    let view = View::new(
        eye,
        ((ground + fwd * 3.0 + up * 0.8) - eye)
            .normalize()
            .as_vec3(),
        [320, 180],
    );
    let hits = World::new(&gpu, &planet).settle(&gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let (mut compared, mut wrong) = (0, 0);
    for y in 0..view.size[1] {
        for x in 0..view.size[0] {
            let Some(cpu) = planet.raycast(view.eye, view.pixel_dir(view_proj, x, y), 50.0) else {
                continue;
            };
            let Some(&want) = edited.get(&cpu.cell) else {
                continue;
            };
            assert_eq!(planet.material(cpu.cell), want);
            let Some(drawn) = hits[(y * view.size[0] + x) as usize]
                .filter(|h| h.level == 0 && h.cell == cpu.cell)
            else {
                continue;
            };
            compared += 1;
            if drawn.material != want {
                wrong += 1;
                if wrong < 8 {
                    eprintln!(
                        "pixel {x},{y}: {:?} drawn {}, edited {want}",
                        cpu.cell, drawn.material
                    );
                }
            }
        }
    }
    eprintln!("compared {compared}, wrong {wrong}");
    assert!(compared > 3000, "{compared} pixels compared");
    assert_eq!(wrong, 0);
}

/// Land columns picked for relief and mixed top materials (flat grassland
/// shows one material everywhere): the `steep` with the greatest top
/// difference over 16 cells, then the `mixed` with the most distinct top
/// materials around them, of `candidates` random ones.
fn varied_spots(
    planet: &Planet,
    candidates: usize,
    steep: usize,
    mixed: usize,
) -> Vec<(String, u8, i32, i32)> {
    let n = planet.grid().cells() as u64;
    let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
    // Twenty five to a country, within 200 m: worn ground comes in tiles,
    // which each place would make by itself.
    let near = 2_000.min(n / 4);
    let countries: Vec<(u8, i32, i32)> = (0..candidates.div_ceil(25))
        .map(|_| {
            let face = (next() % 6) as u8;
            let i = (next() % (n - 2 * near - 64)) as i32 + 32;
            (face, i, (next() % (n - 2 * near - 64)) as i32 + 32)
        })
        .collect();
    let places: Vec<(u8, i32, i32)> = (0..candidates)
        .map(|c| {
            let (face, i, j) = countries[c / 25];
            let [a, b] = [next(), next()].map(|v| (v % (2 * near)) as i32);
            (face, i + a, j + b)
        })
        // Seas by a coarse level: a place's own needs the worn ground there.
        .filter(|&(face, i, j)| planet.column_top(face, i >> 10, j >> 10, 10) > 0)
        .collect();
    let look = |&(face, i, j): &(u8, i32, i32)| {
        if planet.column_top(face, i, j, 0) <= 40 {
            return None;
        }
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        let mut kinds = std::collections::HashSet::new();
        for a in (-8..8).step_by(4) {
            for b in (-8..8).step_by(4) {
                let top = planet.column_top(face, i + a, j + b, 0);
                lo = lo.min(top);
                hi = hi.max(top);
                kinds.insert(planet.material(Cell::new(face, i + a, j + b, top - 1)));
            }
        }
        Some((hi - lo, kinds.len() as i32 * 1000 + hi - lo, face, i, j))
    };
    let found: Vec<_> = places.par_iter().filter_map(look).collect();
    let mut by_relief: Vec<_> = found.iter().map(|s| (s.0, s.2, s.3, s.4)).collect();
    let mut by_kinds: Vec<_> = found.iter().map(|s| (s.1, s.2, s.3, s.4)).collect();
    by_relief.sort_by(|a, b| b.0.cmp(&a.0));
    by_kinds.sort_by(|a, b| b.0.cmp(&a.0));
    let mut spots: Vec<(String, u8, i32, i32)> = by_relief
        .iter()
        .take(steep)
        .map(|s| (format!("steep {} cells", s.0), s.1, s.2, s.3))
        .collect();
    for s in &by_kinds {
        if spots.len() < steep + mixed && !spots.iter().any(|t| (t.1, t.2, t.3) == (s.1, s.2, s.3))
        {
            spots.push((format!("{} materials", s.0 / 1000), s.1, s.2, s.3));
        }
    }
    spots
}

/// The surface material of the leaf (4x4x4 cells) holding natural cell `c`
/// when every one of its 16 columns tops in it with the same canonical
/// material: what the leaf's vote must draw on its top faces.
fn uniform_leaf_top(planet: &Planet, c: Cell) -> Option<u32> {
    let (li, lj, lk) = (
        c.i.div_euclid(4) * 4,
        c.j.div_euclid(4) * 4,
        c.k.div_euclid(4) * 4,
    );
    let mut material = None;
    for a in 0..4 {
        for b in 0..4 {
            let (i, j) = (li + a, lj + b);
            let top = planet.generated_top(c.face, i, j, 0);
            if !(lk..lk + 4).contains(&(top - 1)) {
                return None;
            }
            let m = planet.material(Cell::new(c.face, i, j, top - 1));
            if material.is_some_and(|x| x != m) {
                return None;
            }
            material = Some(m);
        }
    }
    material
}

/// The drawn material against `Planet::material` over a view's level-0
/// pixels, as (pixels, wrong): top faces of uniform leaves, other cells
/// under air, cells under solid ground. Each wrong (canonical, drawn) pair
/// is counted into `confusions`.
fn material_agreement(
    gpu: &Gpu,
    planet: &Planet,
    view: &View,
    confusions: &mut std::collections::HashMap<(u32, u32), usize>,
) -> [(usize, usize); 3] {
    let hits = World::new(gpu, planet).settle(gpu, planet, view);
    material_agreement_of(&hits, planet, view, confusions)
}

/// [`material_agreement`] of what a settled world drew.
fn material_agreement_of(
    hits: &[Option<PickHit>],
    planet: &Planet,
    view: &View,
    confusions: &mut std::collections::HashMap<(u32, u32), usize>,
) -> [(usize, usize); 3] {
    let view_proj = view.view_proj(planet);
    let near = 0.7 * planet.grid().voxel_size() / view.pixel_angle();
    let mut counts = [(0, 0); 3];
    // Uniform leaves by leaf (16 columns' tops each).
    let mut leaves = std::collections::HashMap::new();
    for y in 0..view.size[1] {
        for x in 0..view.size[0] {
            let Some(cpu) = planet
                .raycast(view.eye, view.pixel_dir(view_proj, x, y), near)
                .filter(|c| c.distance < near)
            else {
                continue;
            };
            let Some(drawn) = hits[(y * view.size[0] + x) as usize]
                .filter(|h| h.level == 0 && h.cell == cpu.cell)
            else {
                continue;
            };
            let c = cpu.cell;
            let own = planet.material(c);
            let covered = planet.solid(Cell::new(c.face, c.i, c.j, c.k + 1));
            // A top face: the ray stepped down k into the cell.
            let kind = if covered {
                2
            } else if drawn.entered == Some(4)
                && leaves
                    .entry((
                        c.face,
                        c.i.div_euclid(4),
                        c.j.div_euclid(4),
                        c.k.div_euclid(4),
                    ))
                    .or_insert_with(|| uniform_leaf_top(planet, c))
                    .is_some()
            {
                0
            } else {
                1
            };
            counts[kind].0 += 1;
            if drawn.material != own {
                counts[kind].1 += 1;
                *confusions.entry((own, drawn.material)).or_default() += 1;
            }
        }
    }
    counts
}

/// Natural ground draws `Planet::material` exactly where the leaf's
/// materials leave no choice: the top faces of leaves whose 16 columns all
/// top in them with one material (the generation kernel evaluates
/// `ground_material` at each cell's volume point, with
/// `Planet::material_slope`).
#[test]
fn uniform_leaves_draw_canonical_materials() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *planet.grid();
    let mut confusions = std::collections::HashMap::new();
    let (mut compared, mut wrong) = (0, 0);
    for (label, face, i, j) in varied_spots(&planet, 600, 2, 1) {
        let dir = grid.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
        let eye = planet.surface_point(dir, 1.7);
        let up = eye.normalize();
        let view = View::new(
            eye,
            (up.any_orthonormal_vector() - up * 0.35)
                .normalize()
                .as_vec3(),
            [320, 180],
        );
        let [uniform, ..] = material_agreement(&gpu, &planet, &view, &mut confusions);
        eprintln!(
            "{label}: {} of {} uniform-leaf top pixels wrong",
            uniform.1, uniform.0
        );
        compared += uniform.0;
        wrong += uniform.1;
    }
    assert!(compared > 2000, "{compared} pixels compared");
    assert_eq!(wrong, 0, "{confusions:?}");
}

/// A pit's walls and floor draw `Planet::material` exactly: chunks under
/// edits give exposed cells their own natural materials where their leaf's
/// pair would draw them wrong (soil a cell deep drawn as rock).
#[test]
fn dug_walls_draw_canonical_materials() {
    let Some(gpu) = gpu() else { return };
    let natural = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *natural.grid();
    let radius = 2.5;
    let (mut compared, mut wrong, mut pages) = (0, 0, 0);
    let mut confusions: std::collections::HashMap<(u32, u32), usize> =
        std::collections::HashMap::new();
    for (label, face, i, j) in varied_spots(&natural, 600, 2, 1) {
        let dir = grid.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
        let eye = natural.surface_point(dir, 1.7);
        let up = eye.normalize();
        let side = up.any_orthonormal_vector();
        let centre = natural.surface_point(dir, 0.0) + side * 4.0;
        let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
        planet
            .apply(Brush {
                center: centre.to_array(),
                radius,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
        let view = View::new(eye, (side - up * 0.35).normalize().as_vec3(), [320, 180]);
        let mut world = World::new(&gpu, &planet);
        let hits = world.settle(&gpu, &planet, &view);
        pages += world.frame(&gpu, &planet, &view, None).detail_pages.0;
        let view_proj = view.view_proj(&planet);
        let near = 0.7 * grid.voxel_size() / view.pixel_angle();
        let (mut n, mut w) = (0, 0);
        for y in 0..view.size[1] {
            for x in 0..view.size[0] {
                let Some(cpu) = planet
                    .raycast(view.eye, view.pixel_dir(view_proj, x, y), near)
                    .filter(|c| c.distance < near)
                else {
                    continue;
                };
                // The pit's cells: within a cell of its sphere.
                if (grid.cell_center(cpu.cell) - centre).length() > radius + 2.0 * grid.voxel_size()
                {
                    continue;
                }
                let Some(drawn) = hits[(y * view.size[0] + x) as usize]
                    .filter(|h| h.level == 0 && h.cell == cpu.cell)
                else {
                    continue;
                };
                let own = planet.material(cpu.cell);
                n += 1;
                if drawn.material != own {
                    w += 1;
                    *confusions.entry((own, drawn.material)).or_default() += 1;
                }
            }
        }
        eprintln!("{label}: {w} of {n} pit pixels wrong");
        compared += n;
        wrong += w;
    }
    eprintln!("detail pages in use, summed over views: {pages}");
    assert!(compared > 5000, "{compared} pixels compared");
    assert_eq!(wrong, 0, "{confusions:?}");
}

/// How often unedited voxels draw another material than their own
/// (`Planet::material`): over level-0 pixels of views at spots picked for
/// relief and mixed materials, from 1.7 m and 6 m, then with a pit dug in
/// front (a removal sets no materials: natural cells in its walls). Split
/// by what decides the drawn material: top faces of uniform leaves (exact),
/// other cells under air (the leaf's surface vote), cells under ground
/// (the leaf's subsurface byte). A report, not a gate:
/// `cargo test --release --test chunks natural_cells -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn natural_cells_against_the_leaf_rule() {
    let Some(gpu) = gpu() else { return };
    let natural = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *natural.grid();
    let name = |m: u32| {
        if m == 0 || m as usize > material::NAMES.len() {
            format!("#{m}")
        } else {
            material::NAMES[m as usize - 1].to_string()
        }
    };
    let pct = |(n, w): (usize, usize)| 100.0 * w as f64 / n.max(1) as f64;
    let sum = |c: &[(usize, usize); 3]| c.iter().fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1));
    let mut confusions = std::collections::HashMap::new();
    let mut all = [(0, 0); 3];
    for (label, face, i, j) in varied_spots(&natural, 1500, 4, 4) {
        let dir = grid.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
        for (lift, pit) in [(1.7, false), (6.0, false), (1.7, true)] {
            let eye = natural.surface_point(dir, lift);
            let up = eye.normalize();
            let side = up.any_orthonormal_vector();
            let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
            if pit {
                let ground = natural.surface_point(dir, 0.0) + side * 4.0;
                planet
                    .apply(Brush {
                        center: ground.to_array(),
                        radius: 2.5,
                        shape: BrushShape::Sphere,
                        op: BrushOp::Remove,
                        material: 0,
                        height: 0.0,
                    })
                    .unwrap();
            }
            let view = View::new(
                eye,
                (side - up * if lift > 2.0 { 0.6 } else { 0.35 })
                    .normalize()
                    .as_vec3(),
                [320, 180],
            );
            let counts = material_agreement(&gpu, &planet, &view, &mut confusions);
            let total = sum(&counts);
            eprintln!(
                "{label} at {lift} m{}: {}/{} pixels wrong ({:.1}%); uniform tops {:.1}% of {}, other surface {:.1}% of {}, under ground {:.1}% of {}",
                if pit { ", pit" } else { "" },
                total.1,
                total.0,
                pct(total),
                pct(counts[0]),
                counts[0].0,
                pct(counts[1]),
                counts[1].0,
                pct(counts[2]),
                counts[2].0
            );
            for (a, c) in all.iter_mut().zip(counts) {
                *a = (a.0 + c.0, a.1 + c.1);
            }
        }
    }
    let total = sum(&all);
    eprintln!(
        "ALL: {}/{} pixels wrong ({:.2}%); uniform tops {:.2}% of {}, other surface {:.2}% of {}, under ground {:.2}% of {}",
        total.1,
        total.0,
        pct(total),
        pct(all[0]),
        all[0].0,
        pct(all[1]),
        all[1].0,
        pct(all[2]),
        all[2].0
    );
    let mut top: Vec<_> = confusions.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    for ((own, drawn), count) in top.iter().take(12) {
        eprintln!(
            "  own {} drawn {}: {count} pixels ({:.2}%)",
            name(*own),
            name(*drawn),
            100.0 * *count as f64 / total.0.max(1) as f64
        );
    }
}

/// What one more edit costs a running world as the history grows: the CPU
/// of `sync_edits` and of the frame that regenerates what it marked, after
/// `n` small digs (sealed into the baked store) and after `n` large ones
/// (kept analytic). A report, not a gate:
/// `cargo test --release --test chunks edit_cost -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn edit_cost_against_history() {
    let Some(gpu) = gpu() else { return };
    let base = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&base, 1, 0.52, 0.48);
    let ground = base.surface_point(dir, 0.0);
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let view = ground_view(&base, dir, [320, 180]);
    for (label, radius, spread) in [
        ("small digs (0.4 m)", 0.4, 0.5),
        ("large digs (8 m)", 8.0, 9.0),
    ] {
        for n in [0usize, 100, 1000, 10000] {
            let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
            let mut next = xorshift(0x2545_f491_4f6c_dd1d);
            let mut dig = |planet: &mut Planet| {
                let a = (next() % 2001) as f64 / 1000.0 - 1.0;
                let b = (next() % 2001) as f64 / 1000.0 - 1.0;
                let centre =
                    ground + side * (a * 40.0 * spread) + fwd * (b * 40.0 * spread) + up * 6.0;
                planet
                    .apply(Brush {
                        center: centre.to_array(),
                        radius,
                        shape: BrushShape::Sphere,
                        op: BrushOp::Remove,
                        material: 0,
                        height: 0.0,
                    })
                    .unwrap();
            };
            for _ in 0..n {
                dig(&mut planet);
            }
            let mut world = World::new(&gpu, &planet);
            world.settle(&gpu, &planet, &view);
            // Ten more edits, each synced and its frame run: the update's
            // CPU, the generation's GPU (`FrameTimings`), the chunks it
            // generated.
            let (mut sync_ms, mut frame_ms, mut update_ms, mut gen_ms, mut chunks) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            world.chunks.take_timings();
            for _ in 0..10 {
                dig(&mut planet);
                let t = std::time::Instant::now();
                world.sync(&gpu, &planet);
                sync_ms.push(t.elapsed().as_secs_f64() * 1e3);
                let t = std::time::Instant::now();
                let stats = world.frame(&gpu, &planet, &view, None);
                frame_ms.push(t.elapsed().as_secs_f64() * 1e3);
                update_ms.push(stats.cpu_ms.iter().sum::<f64>());
                chunks.push(stats.generated_chunks as f64);
                // The frame's GPU times come back with the next frame's.
                world.frame(&gpu, &planet, &view, None);
                gen_ms.push(
                    world
                        .chunks
                        .take_timings()
                        .iter()
                        .map(|t| t.generate)
                        .sum::<f64>(),
                );
            }
            for v in [
                &mut sync_ms,
                &mut frame_ms,
                &mut update_ms,
                &mut gen_ms,
                &mut chunks,
            ] {
                v.sort_by(f64::total_cmp);
            }
            eprintln!("EDITPARTS history {n}: update CPU p50 {:.2} ms, generation GPU p50 {:.2} ms, chunks p50 {}", update_ms[5], gen_ms[5], chunks[5]);
            eprintln!(
                "EDITCOST {label}, history {n}: analytic brushes {}, sealed {}; sync p50 {:.2} max {:.2} ms; frame p50 {:.2} max {:.2} ms",
                planet.edits().len() - planet.edits().sealed_len(),
                planet.edits().sealed_len(),
                sync_ms[5],
                sync_ms[9],
                frame_ms[5],
                frame_ms[9]
            );
        }
    }
}

/// A site under 2000 digs 8 m across, a few metres ahead of the ground at
/// a land direction: the planet, the direction, and its frame (ground, up,
/// forward).
fn dug_site() -> (Planet, DVec3, [DVec3; 3]) {
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let ground = planet.surface_point(dir, 0.0);
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let mut next = xorshift(0x5eed_1234_9876_abcd);
    for _ in 0..2000 {
        let a = (next() % 2001) as f64 / 1000.0 - 1.0;
        let b = (next() % 2001) as f64 / 1000.0 - 1.0;
        let centre = ground + side * (a * 20.0) + fwd * (b * 20.0 + 12.0) + up * 5.0;
        planet
            .apply(Brush {
                center: centre.to_array(),
                radius: 8.0,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
    }
    (planet, dir, [ground, up, fwd])
}

/// Without slot pressure, chunks the cut left are released once unvisited
/// for `RELEASE_FRAMES`: the dug site left for a far view goes, residency
/// falls to the far view's own, and the site seen again is generated again,
/// every pixel as before.
#[test]
fn edited_chunks_released_by_age_come_back_the_same() {
    let Some(gpu) = gpu() else { return };
    let (planet, dir, _) = dug_site();
    let here = ground_view(&planet, dir, [320, 180]);
    let far = ground_view(&planet, land(&planet, 4, 0.3, 0.7), [320, 180]);
    let release = residency::RELEASE_FRAMES;
    let config = here.config();
    let mut world = World::new(&gpu, &planet);
    let settle = |world: &mut World,
                  view: &View,
                  config: &ResidencyConfig|
     -> (Vec<Option<PickHit>>, usize) {
        let mut patience = Patience::new();
        let mut generated = 0;
        loop {
            let stats = world.frame_with(&gpu, &planet, view, config);
            generated += stats.generated_edited;
            if world.chunks.settled() {
                return (world.chunks.read_hits(), generated);
            }
            patience.wait(&world.chunks, &stats);
        }
    };
    let (first, _) = settle(&mut world, &here, &config);
    let (_, _) = settle(&mut world, &far, &config);
    let settled_far = world.frame(&gpu, &planet, &far, None).resident_chunks;
    let (mut evicted, mut stats) = (0, None);
    for _ in 0..release + 200 {
        let s = world.frame_with(&gpu, &planet, &far, &config);
        evicted += s.evicted_chunks;
        stats = Some(s);
    }
    let stats = stats.unwrap();
    let mut fresh = World::new(&gpu, &planet);
    let (_, _) = settle(&mut fresh, &far, &config);
    let wanted = fresh.frame(&gpu, &planet, &far, None).resident_chunks;
    eprintln!("RELEASE far view: {settled_far} resident settled, {} after {} frames ({evicted} evicted); a fresh world {wanted}", stats.resident_chunks, release + 200);
    let (again, generated) = settle(&mut world, &here, &config);
    let same = first
        .iter()
        .zip(&again)
        .filter(|(a, b)| {
            a.map(|h| (h.cell, h.level, h.material, h.distance.to_bits()))
                == b.map(|h| (h.cell, h.level, h.material, h.distance.to_bits()))
        })
        .count();
    eprintln!(
        "RELEASE back: {generated} edited chunks generated; {same}/{} pixels as before",
        first.len()
    );
    assert!(
        stats.resident_chunks * 5 <= wanted * 6,
        "{} resident after release, a fresh world {wanted}",
        stats.resident_chunks
    );
    assert!(generated > 200, "{generated} edited chunks generated again");
    assert_eq!(same, first.len(), "every pixel as before");
}

/// What the pools take is counted by what it is for, stays under what the
/// world may take, and the most it took stays once edits are gone.
#[test]
fn the_memory_of_the_pools_and_the_edits_is_counted() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let ground = planet.surface_point(dir, 0.0);
    let up = dir.normalize();
    let view = View::new(
        ground + up * 9.0,
        up.any_orthonormal_vector().as_vec3() - up.as_vec3(),
        [160, 90],
    );
    let (memory, budget) = (1u64 << 30, Capacity::of_memory(1 << 30));
    let mut world = World::with_capacity(&gpu, &planet, budget);
    world.settle(&gpu, &planet, &view);
    let before = world.chunks.memory();
    let part = |used: chunks::MemoryUse| [used.chunks, used.details, used.footprints];
    assert!(part(before.now).iter().all(|&b| b > 0), "{before}");
    assert_eq!(before.now.edits_cpu, 0);
    assert!(before.peak_device <= memory, "{before}");

    let dig = |planet: &mut Planet, at: DVec3| {
        planet
            .apply(Brush {
                center: at.to_array(),
                radius: 6.0,
                shape: BrushShape::Sphere,
                op: BrushOp::Remove,
                material: 0,
                height: 0.0,
            })
            .unwrap();
    };
    let untouched = planet.clone();
    dig(&mut planet, ground - up);
    world.sync(&gpu, &planet);
    world.settle(&gpu, &planet, &view);
    let dug = world.chunks.memory();
    assert!(dug.now.edits_cpu > 0 && dug.now.edits >= before.now.edits);

    world.sync(&gpu, &untouched);
    world.settle(&gpu, &untouched, &view);
    let after = world.chunks.memory();
    assert_eq!(after.now.edits_cpu, 0, "{after}");
    assert_eq!(after.peak.edits_cpu, dug.now.edits_cpu, "{after}");
    assert!(after.peak_device >= after.now.device() && after.peak_device >= dug.now.device());
}

/// Edits sealed under a running world: a crater and a mound too large to
/// bake, blocks baked between them, then undo across seals. After each
/// change the kept world matches CPU ray casts exactly.
#[test]
fn sealed_edits_render_exactly_under_a_running_world() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let grid = *planet.grid();
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let ground = planet.surface_point(dir, 0.0);
    let block = |p: DVec3| {
        let (cell, _) = grid.locate(p);
        Brush {
            center: grid.cell_center(cell).to_array(),
            radius: grid.voxel_size() * 0.5,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        }
    };
    let layer = |planet: &mut Planet, height: f64, every: i32| {
        for x in -12i32..12 {
            for z in -12..12 {
                if (x + z).rem_euclid(every) == 0 {
                    planet
                        .apply(block(
                            ground
                                + side * (f64::from(x) * 0.1)
                                + fwd * (f64::from(z) * 0.1)
                                + up * height,
                        ))
                        .unwrap();
                }
            }
        }
    };
    let eye = ground + up * 9.0 - fwd * 7.0;
    let view = View::new(
        eye,
        ((ground - up * 4.0) - eye).normalize().as_vec3(),
        [320, 180],
    );
    let mut world = World::new(&gpu, &planet);
    let mut check = |planet: &Planet| {
        world.sync(&gpu, planet);
        let (compared, mismatched) = compare(&gpu, &mut world, planet, &view);
        assert!(compared > 400, "{compared} compared");
        assert_eq!(mismatched, 0, "{} edits", planet.edits().len());
    };
    check(&planet);
    planet
        .apply(Brush {
            center: (ground - up).to_array(),
            radius: 6.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    layer(&mut planet, -5.0, 3);
    check(&planet);
    planet
        .apply(Brush {
            center: (ground - up * 5.5 + side * 2.5).to_array(),
            radius: 4.0,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    layer(&mut planet, -3.5, 2);
    layer(&mut planet, -2.5, 2);
    assert_eq!(planet.edits().large.len(), 2, "both large brushes sealed");
    assert!(!planet.edits().baked.is_empty());
    check(&planet);
    // Undo across seals: their bricks and large brushes come back undone.
    let sealed = planet.edits().sealed_len();
    for _ in 0..300 {
        planet.undo().unwrap();
    }
    assert!(planet.edits().sealed_len() < sealed);
    check(&planet);
}

/// From orbit (300 km up) every pixel is drawn as the planet's shape
/// allows: a hit wherever the ray meets the sphere 20 km below the datum,
/// sky wherever it misses the sphere 20 km above it (no relief reaches
/// either).
/// The editor's sculpt strokes on the Moon (a drag lays a ball 120 m across
/// every few metres, built then dug) settle, seen from 300 m: residency
/// stops asking for chunks a few hundred frames after the last stroke. Two
/// such strokes once kept the Pulsar editor generating for 20 000 frames.
#[test]
fn large_sculpt_strokes_settle() {
    let Some(gpu) = gpu() else { return };
    let voxel = 0.1;
    let mut planet = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        voxel_size_m: voxel,
        terrain: TerrainLayers::moon().source(75),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::moon().grow(voxel, 75),
        ..Default::default()
    })
    .unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let ground = planet.surface_point(dir, 0.0);
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let view = View::new(
        ground + up * 300.0 - fwd * 300.0,
        (fwd - up * 0.7).normalize().as_vec3(),
        [480, 270],
    );
    let mut world = World::new(&gpu, &planet);
    world.jitter = Some(0);
    world.settle(&gpu, &planet, &view);
    for (op, material) in [(BrushOp::Add, material::COBBLE), (BrushOp::Remove, 0)] {
        for n in 0..40 {
            let along = (n as f64 - 20.0) * 4.0;
            let centre = planet.surface_point((ground + side * along).normalize(), 0.0);
            planet
                .apply(Brush {
                    center: centre.to_array(),
                    radius: 60.0,
                    shape: BrushShape::Sphere,
                    op,
                    material,
                    height: 0.0,
                })
                .unwrap();
            // A brush a frame, as a drag lays them.
            world.sync(&gpu, &planet);
            world.frame(&gpu, &planet, &view, None);
        }
    }
    let started = world.frame;
    let mut patience = Patience::new();
    let mut cpu = Vec::new();
    loop {
        let t = std::time::Instant::now();
        let stats = world.frame(&gpu, &planet, &view, None);
        cpu.push(t.elapsed().as_secs_f64() * 1e3);
        if world.chunks.settled() {
            break;
        }
        if (world.frame - started) % 250 == 0 {
            eprintln!(
                "frame {}: {} ms, {}",
                world.frame - started,
                cpu.last().unwrap(),
                world.chunks.settle_report()
            );
            eprintln!("  {stats:?}");
        }
        patience.wait(&world.chunks, &stats);
    }
    cpu.sort_by(f64::total_cmp);
    eprintln!(
        "settled {} frames after the strokes; frame ms p50 {:.1} max {:.1}",
        world.frame - started,
        cpu[cpu.len() / 2],
        cpu[cpu.len() - 1]
    );
}

/// What a burst of sculpt strokes looks like while it happens, under a
/// host's generation budget (a report: `--ignored --nocapture`). Every
/// frame's hits (every fourth pixel each way) are kept, then judged
/// against the burst's own settled frame (CPU ray casts of the Moon cost
/// a third of a second each): coarse pixels (drawn three levels or more
/// coarser than their distance wants), wrong ones after the last stroke (off by
/// more than a metre and 2%, or a hit where there is none or none where
/// there is one), pixels drawing material 0 (magenta), and the frames
/// after the last stroke until the view is right again (`BURST_FRAMES=<dir>`
/// saves some frames).
#[test]
#[ignore = "a report to read; needs a GPU"]
fn sculpt_bursts_while_they_happen() {
    let Some(gpu) = gpu() else { return };
    let voxel = 0.1;
    let mut planet = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        voxel_size_m: voxel,
        terrain: TerrainLayers::moon().source(75),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::moon().grow(voxel, 75),
        ..Default::default()
    })
    .unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let ground = planet.surface_point(dir, 0.0);
    let up = dir.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let view = View::new(
        ground + up * 120.0 - fwd * 160.0,
        (fwd - up * 0.7).normalize().as_vec3(),
        [480, 270],
    );
    let mut config = ResidencyConfig::default();
    config.plan.pixel_angle = view.pixel_angle();
    let mut world = World::new(&gpu, &planet);
    world.jitter = Some(0);
    world.settle(&gpu, &planet, &view);
    let pixels: Vec<usize> = (0..view.size[1])
        .step_by(4)
        .flat_map(|y| {
            (0..view.size[0])
                .step_by(4)
                .map(move |x| (y * view.size[0] + x) as usize)
        })
        .collect();
    let sample = |world: &World| -> Vec<Option<PickHit>> {
        let hits = world.chunks.read_hits();
        pixels.iter().map(|&p| hits[p]).collect()
    };
    let save = |world: &World, name: String| {
        let Some(dir) = std::env::var_os("BURST_FRAMES") else {
            return;
        };
        let pixels = read_rgba8(gpu, &world.chunks.targets().unwrap().colour);
        image::RgbaImage::from_raw(
            view.size[0],
            view.size[1],
            // Brightened: the plain colour is dim.
            pixels
                .into_iter()
                .flat_map(|p| {
                    [p[0], p[1], p[2]]
                        .map(|c| c.saturating_mul(3))
                        .into_iter()
                        .chain([255])
                })
                .collect(),
        )
        .unwrap()
        .save(std::path::Path::new(&dir).join(format!("{name}.png")))
        .unwrap();
    };
    let wrong = |a: &Option<PickHit>, b: &Option<PickHit>| match (a, b) {
        (Some(a), Some(b)) => (a.distance - b.distance).abs() > 1.0f64.max(b.distance * 0.02),
        (None, None) => false,
        _ => true,
    };
    let bursts: [(&str, f64, BrushOp, u32, f64); 4] = [
        ("dig_3m", 3.0, BrushOp::Remove, 0, 1.0),
        ("dig_12m", 12.0, BrushOp::Remove, 0, 4.0),
        ("build_60m", 60.0, BrushOp::Add, material::COBBLE, 4.0),
        ("dig_60m", 60.0, BrushOp::Remove, 0, 4.0),
    ];
    let strokes = 40;
    for (label, radius, op, material, step) in bursts {
        let mut frames: Vec<Vec<Option<PickHit>>> = Vec::new();
        let mut cpu = Vec::new();
        let mut frame = 0;
        loop {
            if frame < strokes {
                let along = (frame as f64 - 20.0) * step;
                let centre = planet.surface_point((ground + side * along).normalize(), 0.0);
                planet
                    .apply(Brush {
                        center: centre.to_array(),
                        radius,
                        shape: BrushShape::Sphere,
                        op,
                        material,
                        height: 0.0,
                    })
                    .unwrap();
                world.sync(&gpu, &planet);
            }
            let t = std::time::Instant::now();
            world.frame_with(&gpu, &planet, &view, &config);
            cpu.push(t.elapsed().as_secs_f64() * 1e3);
            frames.push(sample(&world));
            if [4, 12, 24, 39, strokes + 8].contains(&frame) {
                save(&world, format!("{label}_{frame:03}"));
            }
            frame += 1;
            if frame >= strokes && (world.chunks.settled() || frame > strokes + 900) {
                break;
            }
        }
        let settled = frames.last().unwrap().clone();
        save(&world, format!("{label}_settled"));
        let (mut coarse_sum, mut coarse_max, mut magenta_sum) = (0, 0, 0);
        let (mut wrong_after, mut right_after) = (0, None);
        for (n, hits) in frames.iter().enumerate() {
            // Three levels or more coarser than its distance wants.
            let coarse = hits
                .iter()
                .flatten()
                .filter(|h| {
                    let wanted = (h.distance * view.pixel_angle() / voxel)
                        .log2()
                        .floor()
                        .max(0.0);
                    f64::from(h.level) >= wanted + 3.0
                })
                .count();
            coarse_sum += coarse;
            coarse_max = coarse_max.max(coarse);
            magenta_sum += hits.iter().flatten().filter(|h| h.material == 0).count();
            if n >= strokes {
                let w = hits
                    .iter()
                    .zip(&settled)
                    .filter(|(a, b)| wrong(a, b))
                    .count();
                wrong_after += w;
                if right_after.is_none() && w * 200 <= pixels.len() {
                    right_after = Some(n - strokes);
                }
            }
        }
        cpu.sort_by(f64::total_cmp);
        eprintln!(
            "BURST {label}: {frame} frames ({} after the strokes); coarse pixel-frames {coarse_sum} (most a frame {coarse_max} of {}), magenta pixel-frames {magenta_sum}; after the strokes wrong pixel-frames {wrong_after}, right {:?} frames after; frame ms p50 {:.1} p95 {:.1} max {:.1}",
            frame - strokes,
            pixels.len(),
            right_after,
            cpu[cpu.len() / 2],
            cpu[cpu.len() * 95 / 100],
            cpu[cpu.len() - 1]
        );
    }
}

/// The Moon's pole at seed 75 (Pulsar's Moon example), 300 m over the
/// ground. Capsule parts once held cells far outside their box (the
/// distance test overflowed i32 there): the CPU met a boulder floating
/// 290 m over its anchor that the GPU, bounding stamps by their boxes,
/// never drew, and every shadow ray toward it came back black.
#[test]
fn moon_pole_view_matches_cpu_ray_casts() {
    let Some(gpu) = gpu() else { return };
    let voxel = 0.1;
    let planet = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        voxel_size_m: voxel,
        terrain: TerrainLayers::moon().source(75),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::moon().grow(voxel, 75),
        ..Default::default()
    })
    .unwrap();
    let eye = DVec3::new(0.0, 1_738_104.0, 0.0);
    let up = eye.length() - planet.surface_point(eye.normalize(), 0.0).length();
    let view = View::new(
        eye,
        Vec3::new(-0.07329183, -0.57357645, 0.81586665),
        [320, 180],
    );
    // The top-left pixel's ray once met the floating boulder 9 m away.
    let wall = planet
        .raycast(eye, view.pixel_dir(view.view_proj(&planet), 0, 0), 2000.0)
        .expect("ground");
    assert!(
        wall.distance > up * 0.5,
        "the top-left ray met {:?} {:.1} m away, {up:.0} m over the ground",
        wall.cell,
        wall.distance
    );
    // Nothing here is near enough for level 0 (`compare`): the drawn
    // levels must meet the exact ground within a few of their cells.
    let hits = World::new(&gpu, &planet).settle(&gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let (mut compared, mut mismatched) = (0, 0);
    for y in (0..view.size[1]).step_by(12) {
        for x in (0..view.size[0]).step_by(12) {
            let Some(cpu) = planet.raycast(eye, view.pixel_dir(view_proj, x, y), 2000.0) else {
                continue;
            };
            compared += 1;
            let drawn = hits[(y * view.size[0] + x) as usize];
            let near = drawn.is_some_and(|h| {
                (h.distance - cpu.distance).abs()
                    <= 8.0 * voxel * f64::from(1u32 << h.level) + cpu.distance * 0.02
            });
            if !near {
                mismatched += 1;
                eprintln!(
                    "pixel {x},{y}: drawn {drawn:?}, cpu {:?} at {:.1}",
                    cpu.cell, cpu.distance
                );
            }
        }
    }
    eprintln!("compared {compared}, mismatched {mismatched}");
    assert!(compared > 100, "{compared} pixels compared");
    assert!(mismatched * 50 <= compared, "{mismatched} of {compared}");
}

#[test]
fn orbital_view_has_complete_coverage() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *planet.grid();
    let dir = grid.direction(
        2,
        f64::from(grid.cells()) * 0.3,
        f64::from(grid.cells()) * 0.7,
    );
    let eye = dir * (grid.radius() + 300_000.0);
    let view = View::new(
        eye,
        (-dir + dir.any_orthonormal_vector() * 0.5)
            .normalize()
            .as_vec3(),
        [256, 144],
    );
    let hits = World::new(&gpu, &planet).settle(&gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let meets = |d: DVec3, r: f64| {
        let b = eye.dot(d);
        b * b - (eye.length_squared() - r * r) >= 0.0 && b < 0.0
    };
    let (mut ground, mut wrong) = (0, 0);
    for y in 0..view.size[1] {
        for x in 0..view.size[0] {
            let d = view.pixel_dir(view_proj, x, y);
            let hit = hits[(y * view.size[0] + x) as usize].is_some();
            if meets(d, grid.radius() - 20_000.0) {
                ground += 1;
                wrong += usize::from(!hit);
            } else if !meets(d, grid.radius() + 20_000.0) {
                wrong += usize::from(hit);
            }
        }
    }
    assert!(ground > hits.len() / 3, "{ground} ground pixels");
    assert_eq!(wrong, 0);
}

/// No view's rays run out of boxes (`walk`'s budget): the ones that walk
/// longest graze the ground to the horizon, over plains, hills and mountains,
/// from eye height, a tower and a plane, on a planet and a flat world, drawn
/// as fine as a 1440p screen asks; and one looks along a dug tunnel, whose
/// rays start at the eye. A ray that ran out would show the sky.
#[test]
fn no_ray_runs_out_of_boxes() {
    let Some(gpu) = gpu() else { return };
    let capacity = Capacity {
        chunks: 65536,
        ..TEST_CAPACITY
    };
    let mut worst = Vec::new();
    let mut check = |name: &str, planet: &Planet, view: View| {
        let mut world = World::with_capacity(gpu, planet, capacity);
        world.settle_as_fine(gpu, planet, &view, 1440.0 / f64::from(view.size[1]));
        let left = world.chunks.unfinished_rays();
        eprintln!("{name}: {} rays unfinished, {:?}", left.len(), left.first());
        if !left.is_empty() {
            worst.push((name.to_string(), left.len(), left[0]));
        }
    };
    let size = [192, 108];
    let earth = Planet::new(PlanetRecipe::default()).unwrap();
    let flat = Planet::new(PlanetRecipe {
        shape: Shape::InfinitePlane,
        ..Default::default()
    })
    .unwrap();
    for (name, planet, at) in [
        ("planet", &earth, land(&earth, 4, 0.37, 0.61)),
        ("mountains", &earth, land(&earth, 2, 0.31, 0.62)),
        ("plane", &flat, DVec3::new(12.3, 0.0, -45.6)),
    ] {
        for (height, down) in [(1.7, 0.02), (30.0, 0.03), (2_000.0, 0.08)] {
            let eye = planet.surface_point(at, height);
            let up = planet.grid().up(eye);
            let forward = up.any_orthonormal_vector() - up * down;
            check(
                &format!("{name} from {height} m"),
                planet,
                View::new(eye, forward.normalize().as_vec3(), size),
            );
        }
    }
    // A tunnel 300 m long, 60 m under the ground.
    let mut dug = Planet::new(PlanetRecipe::default()).unwrap();
    let from = dug.surface_point(land(&dug, 4, 0.37, 0.61), -60.0);
    let up = from.normalize();
    let along = up.any_orthonormal_vector();
    for step in 0..200 {
        dug.apply(Brush {
            center: (from + along * (1.5 * f64::from(step))).to_array(),
            radius: 2.5,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    }
    check("tunnel", &dug, View::new(from, along.as_vec3(), size));
    assert!(worst.is_empty(), "rays ran out of boxes: {worst:?}");
}

/// Heavy digging under a running world whose pools are too small for it: 1024
/// chunk slots, their leaf pages and 64 detail pages (the least a world
/// makes). The ground in view is dug full of holes and painted in many
/// materials at once, whose chunks are made again whatever the budget says:
/// both pools run out. The world settles all the same, coarser, with no hole
/// where the ground is and every hit near the CPU's; and with the view turned
/// to plain ground it has pages again and draws exactly.
#[test]
fn pools_that_run_out_leave_no_holes() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 1_000.0,
        terrain: TerrainLayers::flat().source(7),
        ..Default::default()
    })
    .unwrap();
    let ground = planet.surface_point(DVec3::ZERO, 0.0);
    let tiny = Capacity {
        chunks: 1024,
        detail_pages: 64,
        footprints: 256,
        bricks: 4096,
        counters: false,
    };
    let mut world = World::with_capacity(gpu, &planet, tiny);
    let away = planet.surface_point(DVec3::new(300.0, 0.0, -300.0), 1.7);
    let plain = View::new(away, Vec3::new(0.8, -0.35, 0.6), [320, 180]);
    let eye = ground + DVec3::Y * 6.0;
    let view = View::new(eye, Vec3::new(0.8, -0.5, 0.6), [320, 180]);
    // As fine as a screen of three times the pixels asks.
    let mut config = view.config();
    config.plan.pixel_angle /= 3.0;
    world.settle_as_fine(gpu, &planet, &view, 3.0);
    // Holes a metre apart, 40 m around, three deep; blocks of many materials
    // between them.
    let mut brush = |center: DVec3, radius: f64, shape, op, material| {
        let brush = Brush {
            center: center.to_array(),
            radius,
            shape,
            op,
            material,
            height: 0.0,
        };
        planet.apply(brush).unwrap();
    };
    for (x, z) in (-40..40i32).flat_map(|x| (-40..40i32).map(move |z| (x, z))) {
        let at = ground + DVec3::new(f64::from(x), 0.0, f64::from(z));
        for deep in 0..3 {
            brush(
                at - DVec3::Y * f64::from(deep),
                0.42,
                BrushShape::Sphere,
                BrushOp::Remove,
                0,
            );
        }
        let paint =
            [material::BRICK, material::PLANKS, material::BASALT][(x + z).rem_euclid(3) as usize];
        brush(
            at + DVec3::new(0.5, 0.05, 0.5),
            0.05,
            BrushShape::Cube,
            BrushOp::Add,
            paint,
        );
    }
    world.sync(gpu, &planet);
    let (mut no_leaves, mut no_details) = (false, false);
    let mut patience = Patience::new();
    let arrived = world.frame;
    while !world.chunks.settled() || world.frame < arrived + 8 {
        let stats = world.frame_with(gpu, &planet, &view, &config);
        eprintln!(
            "leaf pages {:?}, detail pages {:?}, scale {:.2}",
            stats.leaf_pages, stats.detail_pages, stats.scale
        );
        no_leaves |= stats.out_of_leaves;
        no_details |= stats.out_of_details;
        patience.wait(&world.chunks, &stats);
    }
    let stats = world.frame_with(gpu, &planet, &view, &config);
    eprintln!(
        "out of leaves {no_leaves}, of details {no_details}; settled in {} frames: {stats:?}",
        world.frame
    );
    assert!(no_leaves && no_details, "both pools ran out");
    let view_proj = view.view_proj(&planet);
    let hits = world.chunks.read_hits();
    let voxel = planet.grid().voxel_size();
    let (mut compared, mut coarse, mut holes) = (0, 0, Vec::new());
    for (n, hit) in hits.iter().enumerate() {
        let (x, y) = (n as u32 % view.size[0], n as u32 / view.size[0]);
        let dir = view.pixel_dir(view_proj, x, y);
        let Some(cpu) = planet.raycast(eye, dir, 60.0) else {
            continue;
        };
        compared += 1;
        // The drawn ground: a hit, no farther past the CPU's than the holes
        // are deep and its cell is wide, seen along the ray.
        let found = hit.filter(|h| {
            let across = voxel * f64::from(1u32 << h.level);
            coarse += usize::from(h.level > 0);
            let most = (3.5 + 2.0 * across) / -dir.y.min(-0.05);
            (h.distance - cpu.distance).abs() <= most
        });
        if found.is_none() {
            holes.push(([x, y], cpu.distance, *hit));
        }
    }
    eprintln!("{compared} pixels, {coarse} coarse, {} holes", holes.len());
    assert!(compared > 10_000, "{compared} pixels compared");
    assert!(
        holes.is_empty(),
        "{} of {compared}: {:?}",
        holes.len(),
        &holes[..holes.len().min(8)]
    );
    // The same world over plain ground: its pages are free again.
    let (compared, mismatched) = compare(gpu, &mut world, &planet, &plain);
    assert!(compared > 1000, "{compared} pixels compared");
    assert_eq!(mismatched, 0);
}

/// Hills seen from kilometres up show the rock their rules keep for steep
/// ground where the ground is steep, and nowhere else: a coarse cell's slope
/// is that of its heights, not of whole cells stepping (one step across two
/// columns read as a slope of a half, and gentle hills far off were strewn
/// with rock).
#[test]
fn far_ground_is_rock_where_it_is_steep() {
    let Some(gpu) = gpu() else { return };
    let rule = |name: &str, min_slope, max_depth_m| MaterialRule {
        min_slope,
        max_depth_m,
        ..MaterialRule::new(name)
    };
    // Hills this far apart (km), the voxel, the height seen from (m).
    for (scale_km, voxel, height) in [
        (0.48, 0.25, 2_200.0),
        (0.48, 0.25, 8_000.0),
        (0.48, 1.0, 12_000.0),
        (0.12, 0.25, 2_200.0),
        (0.12, 0.25, 4_000.0),
        (0.12, 1.0, 8_000.0),
    ] {
        let mut terrain = TerrainLayers::flat().heightfield();
        terrain.layers = vec![Layer {
            height_m: 44.0,
            scale_km,
            octaves: 5,
            persistence: 0.35,
            ..Layer::new(LayerKind::Hills)
        }];
        terrain.materials = MaterialStyle::Rules;
        terrain.rules = vec![
            rule("Stone", 0.6, 4.0),
            rule("Grass", 0.0, 0.9),
            rule("Dirt", 0.0, 3.9),
        ];
        let planet = Planet::new(PlanetRecipe {
            radius_m: 20_000.0,
            voxel_size_m: voxel,
            terrain: terrain.source(1),
            ..Default::default()
        })
        .unwrap();
        let grid = *planet.grid();
        let up = DVec3::new(0.35, 0.62, 0.7).normalize();
        let view = View::new(
            up * (grid.radius() + height),
            (up.any_orthonormal_vector() - up * 0.8)
                .normalize()
                .as_vec3(),
            [640, 360],
        );
        let hits = World::new(gpu, &planet).settle(gpu, &planet, &view);
        // Coarse pixels by level: all, drawn as rock, rock by the CPU at
        // the cell's middle.
        let mut levels = std::collections::BTreeMap::<u32, [usize; 3]>::new();
        for h in hits.iter().flatten().filter(|h| h.level >= 4) {
            let half = (1 << h.level) >> 1;
            let (i, j) = ((h.cell.i << h.level) + half, (h.cell.j << h.level) + half);
            if i >= grid.cells() || j >= grid.cells() {
                continue;
            }
            let top = planet.generated_top(h.cell.face, i, j, 0);
            let own = planet.material(Cell::new(h.cell.face, i, j, top - 1));
            let n = levels.entry(h.level).or_default();
            n[0] += 1;
            n[1] += usize::from(h.material == material::STONE);
            n[2] += usize::from(own == material::STONE);
        }
        let name = format!("hills {scale_km} km apart, {voxel} m cells from {height} m");
        eprintln!("{name}: {levels:?}");
        let [all, drawn, own] = levels
            .values()
            .fold([0; 3], |a, n| [a[0] + n[0], a[1] + n[1], a[2] + n[2]]);
        assert!(all > 20_000, "{name}: {all} coarse pixels");
        // Drawn from the middles of 16 columns, asked at one: alike in
        // number, not pixel by pixel.
        let slack = all / 20 + own / 10;
        assert!(
            drawn.abs_diff(own) <= slack,
            "{name}: {drawn} of {all} pixels are rock, {own} by the CPU"
        );
    }
}

/// Terrain shades the meshes in front of it through the scene occlusion ray
/// stream (`RayClass::Occlusion`): a mesh wall across a ground view (the
/// scene's depth one view depth everywhere, as a mesh pass leaves it), with a
/// raised ball between it and the sun, is in the sun where a CPU ray from its
/// point towards the sun reaches the sky, at points before hits and before the
/// sky alike; and sees a point light past the ball where a CPU ray from its
/// point reaches the light.
#[test]
fn terrain_shadows_fall_on_meshes_in_front_of_it() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let forward = view.forward.as_dvec3();
    let up = planet.grid().up(view.eye);
    let side = up.cross(forward).normalize();
    // Half way up, across the view and away from the eye.
    let sun = (up * 0.5 + side * 0.75 + forward * 0.4).normalize();
    // The wall 12 m out, its depth the reversed depth's near / w; the ball
    // 6 m behind its point 4.5 m over the eye's line, towards the sun.
    let wall_m = 12.0f32;
    let ball = view.eye + forward * f64::from(wall_m) + up * 4.5 + sun * 6.0;
    planet
        .apply(Brush {
            center: ball.to_array(),
            radius: 2.5,
            shape: BrushShape::Sphere,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mesh wall depth"),
        size: wgpu::Extent3d {
            width: view.size[0],
            height: view.size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("mesh wall"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(view.near / wall_m),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    gpu.queue.submit([encoder.finish()]);
    let mut world = ray_world(gpu, &planet);
    world.sun = sun.as_vec3();
    world.scene_depth = Some(depth_view);
    let light = ball + sun * 4.0;
    let hits = world.settle(gpu, &planet, &view);

    let view_proj = view.view_proj(&planet);
    let voxel = planet.grid().voxel_size();
    let mut sun_rays = Vec::new();
    let mut light_rays = Vec::new();
    let mut points = Vec::new();
    for y in (0..view.size[1]).step_by(4) {
        for x in (0..view.size[0]).step_by(4) {
            let dir = view.pixel_dir(view_proj, x, y);
            let t = f64::from(wall_m) / dir.dot(forward);
            let hit = hits[(y * view.size[0] + x) as usize];
            if hit.is_some_and(|h| h.distance <= t) {
                continue;
            }
            let point = view.eye + dir * t;
            // From just off the point, as the walk starts.
            let blocked = planet.raycast(point + sun * (0.05 * voxel), sun, 600.0);
            // A ray grazing a voxel's corner: either answer.
            if blocked.is_some_and(|b| b.distance < voxel) {
                continue;
            }
            let terrain_behind = planet.raycast(point, dir, 600.0).is_some();
            let to = light - point;
            let to_dir = to.normalize();
            let light_blocked = planet
                .raycast(point + to_dir * (0.05 * voxel), to_dir, to.length() - voxel)
                .is_some();
            sun_rays.push(common::scene_ray(
                view.eye,
                point + sun * (0.05 * voxel),
                sun,
                600.0,
                0.0,
            ));
            light_rays.push(common::scene_ray(
                view.eye,
                point + to_dir * (0.05 * voxel),
                to_dir,
                (to.length() - voxel).max(0.0) as f32,
                0.0,
            ));
            points.push((x, y, terrain_behind, blocked.is_some(), light_blocked));
        }
    }
    let sun_hits = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Occlusion,
        view.eye,
        &sun_rays,
        None,
        0,
    )
    .0;
    let light_hits = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Occlusion,
        view.eye,
        &light_rays,
        None,
        0,
    )
    .0;

    let (mut light_mismatched, mut light_blocked_points) = (0, 0);
    let (mut before_hits, mut before_sky, mut shaded, mut sunny, mut shaded_sky, mut mismatched) =
        (0, 0, 0, 0, 0, 0);
    for (k, &(x, y, terrain_behind, blocked, light_blocked)) in points.iter().enumerate() {
        if terrain_behind {
            before_hits += 1;
        } else {
            before_sky += 1;
        }
        if blocked {
            shaded += 1;
        } else {
            sunny += 1;
        }
        if !terrain_behind && blocked {
            shaded_sky += 1;
        }
        let gpu_lit = sun_hits[k].t <= 0.0;
        if gpu_lit == blocked {
            mismatched += 1;
            if mismatched < 8 {
                eprintln!("pixel {x},{y}: gpu lit {gpu_lit}, cpu blocked {blocked}");
            }
        }
        light_blocked_points += usize::from(light_blocked);
        let gpu_seen = light_hits[k].t <= 0.0;
        light_mismatched += usize::from(gpu_seen == light_blocked);
    }
    eprintln!("the light: {light_blocked_points} blocked, {light_mismatched} mismatched");
    assert!(
        light_blocked_points > 50,
        "{light_blocked_points} wall points blocked from the light"
    );
    assert!(
        light_mismatched * 100 <= before_hits + before_sky,
        "{light_mismatched} mismatched for the light"
    );
    eprintln!("wall points: {before_hits} before hits, {before_sky} before the sky ({shaded_sky} shaded); {shaded} shaded, {sunny} sunny; {mismatched} mismatched");
    assert!(
        before_hits > 200 && before_sky > 50,
        "{before_hits} before hits, {before_sky} before the sky"
    );
    assert!(shaded_sky > 10, "{shaded_sky} shaded before the sky");
    assert!(
        shaded > 100 && sunny > 100,
        "{shaded} shaded, {sunny} sunny"
    );
    assert!(
        mismatched * 100 <= before_hits + before_sky,
        "{mismatched} mismatched"
    );
}

/// The publish shows a hit only where no mesh is in front of it, as the
/// trace found against the meshes' depth: a mesh plane across a ground view
/// (the scene's depth one view depth everywhere, the gbuffer a marker
/// colour, as a mesh pass leaves them) keeps its colour and depth wherever
/// the ground is past it and over the sky; nearer, the ground's colour and
/// depth replace them. The publish does not test the depth itself: on
/// NVIDIA's Vulkan driver its depth test once let every hit through, whole
/// runs at a time (black grass).
#[test]
fn publish_shows_hits_only_in_front_of_meshes() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let forward = view.forward.as_dvec3();
    let plane_m = 6.0f32;
    let plane_depth = view.near / plane_m;
    let [w, h] = view.size;
    let texture = |label: &str, format: wgpu::TextureFormat| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let depth = texture("mesh plane depth", wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());
    let gbuffer: Vec<wgpu::Texture> = helio_frame_api::gbuffer::TARGET_FORMATS
        .iter()
        .map(|&f| texture("gbuffer", f))
        .collect();
    let gbuffer_views: Vec<wgpu::TextureView> = gbuffer
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let marker = wgpu::Color {
        r: 1.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    };
    // The mesh pass: its colour and depth everywhere.
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("mesh plane"),
        color_attachments: &gbuffer_views
            .iter()
            .map(|v| {
                Some(wgpu::RenderPassColorAttachment {
                    view: v,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(marker),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect::<Vec<_>>(),
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(plane_depth),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    gpu.queue.submit([encoder.finish()]);
    let mut world = World::new(gpu, &planet);
    world.scene_depth = Some(depth.create_view(&Default::default()));
    let hits = world.settle(gpu, &planet, &view);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let views: [&wgpu::TextureView; 8] = std::array::from_fn(|i| &gbuffer_views[i]);
    world.chunks.publish_scene(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        views,
        &depth_view,
        None,
    );
    gpu.queue.submit([encoder.finish()]);
    let albedo = read_rgba8(gpu, &gbuffer[0]);
    let published_depth = read_depth(gpu, &depth);

    let view_proj = view.view_proj(&planet);
    let (mut shown, mut behind, mut wrong) = (0, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) as usize;
            let t = f64::from(plane_m) / view.pixel_dir(view_proj, x, y).dot(forward);
            let hit = hits[at].map(|h| h.distance);
            // Within a hundredth of the plane: either answer.
            if hit.is_some_and(|d| (d - t).abs() < 0.01 * t) {
                continue;
            }
            let marked = albedo[at] == [255, 0, 255, 255];
            let bad = if hit.is_some_and(|d| d < t) {
                shown += 1;
                marked || published_depth[at] <= plane_depth
            } else {
                behind += 1;
                !marked || published_depth[at] != plane_depth
            };
            if bad {
                wrong += 1;
                if wrong < 8 {
                    eprintln!(
                        "pixel {x},{y}: hit {hit:?}, plane at {t:.3}, albedo {:?}, depth {}",
                        albedo[at], published_depth[at]
                    );
                }
            }
        }
    }
    eprintln!("{shown} hits shown, {behind} behind the plane or sky");
    assert!(
        shown > 2000 && behind > 2000,
        "{shown} shown, {behind} behind"
    );
    assert_eq!(wrong, 0);
}

/// Terrain behind meshes is not traced: with a mesh plane across a ground
/// view (the scene's depth one view depth everywhere), the hits in front of
/// it are the open view's, there are none past it, and the trace takes a
/// fraction of the open view's steps.
#[test]
fn terrain_behind_meshes_is_not_traced() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let forward = view.forward.as_dvec3();
    let plane_m = 10.0f32;
    let [w, h] = view.size;
    let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mesh plane depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("mesh plane"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(view.near / plane_m),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    gpu.queue.submit([encoder.finish()]);
    let counting = Capacity {
        counters: true,
        ..TEST_CAPACITY
    };
    let mut open = World::with_capacity(gpu, &planet, counting);
    let mut covered = World::with_capacity(gpu, &planet, counting);
    covered.scene_depth = Some(depth_view);
    let open_hits = open.settle(gpu, &planet, &view);
    let covered_hits = covered.settle(gpu, &planet, &view);
    // Settled frames' steps.
    let steps = |world: &mut World| {
        world.chunks.take_counts();
        for _ in 0..16 {
            world.frame(gpu, &planet, &view, None);
        }
        world.chunks.take_counts().steps
    };
    let (open_steps, covered_steps) = (steps(&mut open), steps(&mut covered));

    let view_proj = view.view_proj(&planet);
    let (mut front, mut past, mut wrong) = (0, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) as usize;
            let t = f64::from(plane_m) / view.pixel_dir(view_proj, x, y).dot(forward);
            let (open_hit, covered_hit) = (open_hits[at], covered_hits[at]);
            // Within a hundredth of the plane: either answer.
            let d = open_hit.map_or(f64::INFINITY, |h| h.distance);
            if (d - t).abs() < 0.01 * t {
                continue;
            }
            let bad = if d < t {
                front += 1;
                covered_hit != open_hit
            } else {
                past += usize::from(open_hit.is_some());
                covered_hit.is_some()
            };
            if bad {
                wrong += 1;
                if wrong < 8 {
                    eprintln!("pixel {x},{y}: open {open_hit:?}, covered {covered_hit:?}, plane at {t:.3}");
                }
            }
        }
    }
    eprintln!(
        "{front} hits in front of the plane, {past} past it, {wrong} wrong; steps {open_steps} open, {covered_steps} covered"
    );
    assert!(
        front > 2000 && past > 10000,
        "{front} in front, {past} past"
    );
    assert!(wrong * 1000 <= front + past, "{wrong} wrong");
    // Measured 2026-10-27: 48% of the steps.
    assert!(
        covered_steps * 3 < open_steps * 2,
        "{covered_steps} steps covered, {open_steps} open"
    );
}

/// An Rgba8Unorm target, row by row.
fn read_rgba8(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<[u8; 4]> {
    let [w, h] = [texture.width(), texture.height()];
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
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
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let at = (y * row + x * 4) as usize;
            [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
        })
        .collect()
}

/// A Depth32Float target, row by row.
fn read_depth(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<f32> {
    let [w, h] = [texture.width(), texture.height()];
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::DepthOnly,
        },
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
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let at = (y * row + x * 4) as usize;
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        })
        .collect()
}

/// An f16's value.
fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => mantissa / 1024.0 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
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
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let at = (y * row + x * 8) as usize + channel * 2;
            f16_value(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
        })
        .collect()
}

/// The sky's visibility as the gbuffer takes it, and the walks' own
/// (each pixel's block's sample).
fn read_sky_visibility(gpu: &Gpu, world: &World) -> Vec<f32> {
    let sky = world.chunks.targets().expect("drawn").sky.as_ref();
    read_f32(gpu, &sky.expect("sky rays").visibility, 1, 0)
}

fn read_sky_samples(gpu: &Gpu, world: &World) -> Vec<f32> {
    read_rgba16(gpu, &world.chunks.targets().expect("drawn").normal, 3)
}

/// Channel `channel` of a 32-bit float target of `channels`, row by row.
fn read_f32(gpu: &Gpu, texture: &wgpu::Texture, channels: u32, channel: u32) -> Vec<f32> {
    read_u32(gpu, texture, channels, channel)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

/// One channel of a texture of 32-bit words.
fn read_u32(gpu: &Gpu, texture: &wgpu::Texture, channels: u32, channel: u32) -> Vec<u32> {
    let [w, h] = [texture.width(), texture.height()];
    let row = (w * 4 * channels).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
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
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let at = (y * row + (x * channels + channel) * 4) as usize;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        })
        .collect()
}

/// Frame to frame change of one visibility term over `frames` (mean
/// absolute change, share of pixels changing by more than a tenth) at the
/// pixels of `mask`.
fn flicker(frames: &[Vec<f32>], mask: &[bool]) -> (f64, f64) {
    let (mut sum, mut big, mut n) = (0.0, 0usize, 0usize);
    for pair in frames.windows(2) {
        for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            let d = f64::from((pair[1][i] - pair[0][i]).abs());
            sum += d;
            big += usize::from(d > 0.1);
            n += 1;
        }
    }
    (sum / n.max(1) as f64, big as f64 / n.max(1) as f64)
}

/// Error of `frames` against `truth` at the pixels of `mask`: mean absolute,
/// share off by more than a half.
fn error(frames: &[Vec<f32>], truth: &[f32], mask: &[bool]) -> (f64, f64) {
    let (mut sum, mut wrong, mut n) = (0.0, 0usize, 0usize);
    for frame in frames {
        for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            let d = f64::from((frame[i] - truth[i]).abs());
            sum += d;
            wrong += usize::from(d > 0.5);
            n += 1;
        }
    }
    (sum / n.max(1) as f64, wrong as f64 / n.max(1) as f64)
}

/// A ground view with a raised ball between it and a low sun: natural
/// steps, the ball and its shadow over the ground.
fn shadowed_ground() -> (Planet, View, Vec3) {
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let forward = view.forward.as_dvec3();
    let up = planet.grid().up(view.eye);
    let side = up.cross(forward).normalize();
    let sun = (up * 0.45 + side * 0.8 + forward * 0.3).normalize();
    let ball = view.eye + forward * 9.0 + up * 1.5 + sun * 4.0;
    planet
        .apply(Brush {
            center: ball.to_array(),
            radius: 2.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    (planet, view, sun.as_vec3())
}

/// The screen casts sky rays, and holds what denoises them, only where the
/// frame's indirect diffuse leaves the terrain occlusion to add: none where
/// it resolves occlusion at the pixel (GI's gather offers millimetres), its
/// own where it resolves it past a voxel (the probes) or there is none.
#[test]
fn sky_rays_are_cast_only_where_the_indirect_diffuse_needs_them() {
    let Some(gpu) = gpu() else { return };
    let (planet, view, _) = shadowed_ground();
    let mut world = World::new(gpu, &planet);
    world.settle(gpu, &planet, &view);
    let mut casts = |plain: bool, reach: Option<f32>| {
        world.chunks.set_plain_colour(plain);
        world.chunks.set_sky_reach(reach);
        world.frame(gpu, &planet, &view, None);
        world.chunks.targets().expect("drawn").sky.is_some()
    };
    assert!(casts(true, None));
    assert!(casts(false, None));
    assert!(!casts(false, Some(0.002)));
    assert!(casts(false, Some(2.0)));
    // The plain-colour preview is lit by nothing else.
    assert!(casts(true, Some(0.002)));
}

/// The sky's visibility as the gbuffer takes it (denoised), against the
/// walks' own sky samples averaged over 256 frames, with a still camera:
/// within a small error, and steadier from frame to frame than the walks'
/// own by far. Then with the projection jittered as a host's TSR jitters
/// it: on pixels whose hits the jitter leaves alone, the sky stays near
/// steady.
#[test]
fn terrain_shadows_match_steady_shadows() {
    let Some(gpu) = gpu() else { return };
    let (planet, view, sun) = shadowed_ground();
    let mut world = World::new(gpu, &planet);
    world.sun = sun;
    let hits = world.settle(gpu, &planet, &view);
    let terrain: Vec<bool> = hits.iter().map(|h| h.is_some()).collect();
    let terrain_count = terrain.iter().filter(|t| **t).count();
    assert!(terrain_count > 10_000, "{terrain_count} terrain pixels");
    // The sky's reference: the walks' samples over 256 frames.
    let mut reference = vec![0.0f32; terrain.len()];
    for _ in 0..256 {
        world.frame(gpu, &planet, &view, None);
        for (r, s) in reference.iter_mut().zip(read_sky_samples(gpu, &world)) {
            *r += s / 256.0;
        }
    }
    let (mut skies, mut walked_skies) = (Vec::new(), Vec::new());
    for _ in 0..16 {
        world.frame(gpu, &planet, &view, None);
        skies.push(read_sky_visibility(gpu, &world));
        walked_skies.push(read_sky_samples(gpu, &world));
    }
    let report = |name: &str, frames: &[Vec<f32>], truth: &[f32], mask: &[bool]| {
        let (e, w) = error(frames, truth, mask);
        let (f, j) = flicker(frames, mask);
        eprintln!(
            "{name}: error {e:.4} (off by > 0.5: {:.2}%), flicker {f:.4} (> 0.1: {:.2}%)",
            w * 100.0,
            j * 100.0
        );
        (e, w, f, j)
    };
    let sky_before = report("sky, walked", &walked_skies, &reference, &terrain);
    let sky_after = report("sky, denoised", &skies, &reference, &terrain);
    assert!(
        sky_after.0 <= 0.03
            && sky_after.2 * 10.0 <= sky_before.2
            && sky_after.3 * 10.0 <= sky_before.3,
        "sky {sky_after:?} against the walks' {sky_before:?}"
    );
    // Jittered: denoised sky on the pixels whose hits (level, face, distance
    // within 2%) hold through every jittered frame.
    world.jitter = Some(0);
    for _ in 0..64 {
        world.frame(gpu, &planet, &view, None);
    }
    let mut stable = terrain.clone();
    let mut skies = Vec::new();
    for _ in 0..16 {
        world.frame(gpu, &planet, &view, None);
        skies.push(read_sky_visibility(gpu, &world));
        for (s, (now, then)) in stable
            .iter_mut()
            .zip(world.chunks.read_hits().iter().zip(&hits))
        {
            *s &= now.zip(*then).is_some_and(|(a, b)| {
                a.level == b.level
                    && a.entered == b.entered
                    && (a.distance - b.distance).abs() < 0.02 * b.distance
            });
        }
    }
    eprintln!(
        "jittered: {} of {terrain_count} pixels' hits hold",
        stable.iter().filter(|s| **s).count()
    );
    let sky_jittered = report("sky, denoised, jittered", &skies, &reference, &stable);
    assert!(
        sky_jittered.0 <= 0.03 && sky_jittered.2 <= 0.01,
        "jittered sky {sky_jittered:?}"
    );
    world.chunks.take_timings();
    for _ in 0..60 {
        world.frame(gpu, &planet, &view, None);
    }
    let t = world.chunks.take_timings();
    let n = t.len().max(1) as f64;
    eprintln!(
        "shade stage {:.3} ms, sky denoiser {:.3} ms ({} frames timed)",
        t.iter().map(|f| f.shade).sum::<f64>() / n,
        t.iter().map(|f| f.denoise).sum::<f64>() / n,
        t.len()
    );
}

/// Tools ask for the terrain hit under a view point (the editor's brush):
/// the answer, frames later, is the hit drawn there; the sky has none.
#[test]
fn picks_report_the_drawn_hit() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let mut view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    // The upper rows see the sky.
    view.forward = (view.forward + planet.grid().up(view.eye).as_vec3() * 0.6).normalize();
    let mut world = World::new(&gpu, &planet);
    let hits = world.settle(&gpu, &planet, &view);
    let pixels: Vec<[u32; 2]> = (0..8).map(|n| [20 + n * 37, 5 + n * 24]).collect();
    let mut picks = Picks::default();
    picks.waiting = pixels
        .iter()
        .enumerate()
        .map(|(n, p)| {
            let uv = [(p[0] as f32 + 0.5) / 320.0, (p[1] as f32 + 0.5) / 180.0];
            (n as u64, uv)
        })
        .collect();
    for _ in 0..8 {
        world.frame(&gpu, &planet, &view, Some(&mut picks));
    }
    let results = picks.results();
    assert_eq!(results.len(), pixels.len());
    assert!(
        results.iter().any(|r| r.hit.is_none()) && results.iter().any(|r| r.hit.is_some()),
        "sky and ground picked"
    );
    for r in results {
        let [x, y] = pixels[r.id as usize];
        let drawn = hits[(y * 320 + x) as usize];
        assert_eq!(
            r.hit.map(|h| (h.cell, h.level)),
            drawn.map(|h| (h.cell, h.level)),
            "pixel {x},{y}"
        );
    }
}

/// Huts, trees and boulders (`features`): spawns widest first, each spacing
/// at least its stamps' footprint.
fn forest(ground_m: f64) -> FeatureSet {
    let mut hut = Stamp::new();
    hut.fill([-4, -1, -4], [4, 6, 4], material::PLANKS);
    hut.hollow([-3, 0, -3], [3, 5, 3]);
    hut.hollow([0, 0, -4], [1, 2, -4]);
    hut.fill([-4, 7, -4], [4, 7, 4], material::BRICK);
    let mut tree = Stamp::new();
    tree.fill([-3, 9, -3], [3, 13, 3], material::LEAVES);
    tree.fill([-2, 14, -2], [2, 15, 2], material::LEAVES);
    tree.fill([0, 0, 0], [0, 11, 0], material::WOOD);
    let mut boulder = Stamp::new();
    boulder.fill([-1, -1, -1], [1, 1, 1], material::BASALT);
    boulder.set([0, 2, 0], material::BASALT);
    // A round tree of shapes: a leaning tapered trunk, a branch, sparse
    // leaf balls with broken edges, a hollow carved in its crown; and a
    // rough round boulder.
    let mut round = Stamp::new();
    round.capsule(
        [0.5, -1.0, 0.5],
        [1.2, 10.0, 0.3],
        [1.4, 0.6],
        material::WOOD,
    );
    round.capsule(
        [1.0, 7.0, 0.5],
        [4.5, 11.0, 2.5],
        [0.7, 0.35],
        material::WOOD,
    );
    for (c, r) in [
        ([1.0, 12.0, 0.5], 4.5),
        ([4.0, 11.5, 2.5], 3.0),
        ([-1.5, 11.0, -1.0], 2.5),
    ] {
        round.add(Part {
            sparse: 0.3,
            rough: 1.5,
            lump: 1.2,
            lump_size: 2,
            ..Part::solid(
                Form::Capsule {
                    a: c,
                    b: c,
                    radius: [r; 2],
                },
                material::LEAVES,
            )
        });
    }
    round.cone(
        [-3.5, 2.0, 3.5],
        [-3.5, 7.0, 3.5],
        [2.0, 0.3],
        material::LEAVES,
    );
    round.add(Part::air(Form::Capsule {
        a: [2.0, 13.0, 1.0],
        b: [2.0, 13.0, 1.0],
        radius: [1.5; 2],
    }));
    round.add(Part {
        rough: 1.0,
        ..Part::solid(
            Form::Capsule {
                a: [5.5, 0.5, -3.5],
                b: [5.5, 0.5, -3.5],
                radius: [2.2; 2],
            },
            material::BASALT,
        )
    });
    FeatureSet {
        stamps: vec![hut, tree, boulder, round],
        spawns: vec![
            Spawn {
                name: "huts".into(),
                stamps: vec![0],
                spacing: 48,
                density: 0.5,
                max_relief: 4,
                sink: 1,
                ..Spawn::default()
            },
            // Trees up to a line wandering 20 to 100 m over the ground at
            // the forest's land (far canopies stop at it), boulders up to
            // one wandering through it (both sides in view).
            Spawn {
                name: "trees".into(),
                stamps: vec![1, 3],
                spacing: 16,
                density: 0.8,
                field_scale_m: 30.0,
                field_threshold: -0.4,
                heights_m: [-1e9, ground_m + 60.0],
                height_wander_m: [40.0, 300.0],
                max_relief: 3,
                far_material: material::LEAVES,
                ..Spawn::default()
            },
            Spawn {
                name: "boulders".into(),
                stamps: vec![2],
                spacing: 8,
                density: 0.15,
                heights_m: [-1e9, ground_m + 2.0],
                height_wander_m: [6.0, 40.0],
                sink: 1,
                ..Spawn::default()
            },
            // Small rocks in the trees' own woods (their noise), under the
            // crowns, on ground its slope decides.
            Spawn {
                name: "undergrowth".into(),
                stamps: vec![2],
                spacing: 6,
                density: 0.3,
                field_scale_m: 30.0,
                field_threshold: -0.4,
                grows_in: "trees".into(),
                surfaces: vec![material::GRASS, material::DIRT],
                far_material: material::LEAVES,
                ..Spawn::default()
            },
        ],
    }
}

/// A forest's planet and a land direction on it.
fn forest_planet() -> (Planet, DVec3) {
    forest_on(PlanetRecipe::default())
}

/// The forest on `ground`, and a land direction on it.
fn forest_on(ground: PlanetRecipe) -> (Planet, DVec3) {
    let bare = Planet::new(ground.clone()).unwrap();
    let dir = land(&bare, 2, 0.31, 0.62);
    let ground_m = bare.surface_point(dir, 0.0).length() - bare.grid().radius();
    let planet = Planet::new(PlanetRecipe {
        features: forest(ground_m),
        ..ground
    })
    .unwrap();
    (planet, dir)
}

/// Features render exactly as the CPU places them: standing among trees,
/// huts and boulders, and from a treetop.
#[test]
fn features_render_exactly() {
    let Some(gpu) = gpu() else { return };
    let (planet, dir) = forest_planet();
    let grid = *planet.grid();
    let (c, _) = grid.locate(planet.surface_point(dir, 0.0));
    let feature_cells = (-60..60).flat_map(|d| [(d, 0), (0, d)]).filter(|&(a, b)| {
        let top = planet.column_top(c.face, c.i + a, c.j + b, 0);
        (top..top + 16).any(|k| {
            matches!(
                planet.features_at(0, c.face, c.i + a, c.j + b, k),
                Some(Some(_))
            )
        })
    });
    assert!(feature_cells.count() > 20, "few features near the view");
    matches_exactly(&gpu, &planet, ground_view(&planet, dir, [320, 180]), 5000);
    let eye = planet.surface_point(dir, 3.0);
    let up = eye.normalize();
    matches_exactly(
        &gpu,
        &planet,
        View::new(
            eye,
            (up.any_orthonormal_vector() - up * 0.6)
                .normalize()
                .as_vec3(),
            [320, 180],
        ),
        5000,
    );
}

/// A pad and a road in the forest render exactly as the CPU makes them: the
/// ground the chunk pipelines generate, its material and the spawns kept off.
#[test]
fn stamped_ground_renders_exactly() {
    use helio_voxel_world::ground_stamps::{centimetres, GroundStamp, Outline, Stamps};
    let Some(gpu) = gpu() else { return };
    let (bare, dir) = forest_planet();
    let radius = bare.grid().radius();
    let ground_m = bare.surface_point(dir, 0.0).length() - radius;
    let pad = |outline: Outline, height_m: f64, material: u32| GroundStamp {
        place: (dir * radius).to_array().map(centimetres),
        heading: [32_767, 0, 0],
        outline,
        height: centimetres(height_m),
        border: centimetres(6.0),
        flat: false,
        material,
        thickness: centimetres(0.5),
        keep_off: true,
    };
    let road = Outline::Path {
        points: vec![[0, 0], [centimetres(40.0), centimetres(25.0)]],
        width: centimetres(4.0),
    };
    let circle = Outline::Circle {
        radius: centimetres(9.0),
    };
    let planet = Planet::new(PlanetRecipe {
        stamps: Stamps::new(vec![
            pad(road, ground_m + 1.0, material::COBBLE),
            pad(circle, ground_m + 2.0, material::BRICK),
        ]),
        ..bare.recipe().clone()
    })
    .unwrap();
    matches_exactly(&gpu, &planet, ground_view(&planet, dir, [320, 180]), 5000);
}

/// How long a view's chunks take to generate with 0, 10 and 1,000 stamps
/// around it, on this machine's GPU: `cargo test --release -p
/// helio-pass-voxel-planet --test chunks stamp_cost -- --ignored
/// --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn stamp_cost_on_the_gpu() {
    use helio_voxel_world::ground_stamps::{centimetres, GroundStamp, Outline, Stamps};
    let Some(gpu) = gpu() else { return };
    let (bare, dir) = forest_planet();
    let radius = bare.grid().radius();
    let ground_m = bare.surface_point(dir, 0.0).length() - radius;
    let east = dir.any_orthonormal_vector();
    let south = dir.cross(east);
    for (count, spacing) in [(0, 0.0), (10, 60.0), (1_000, 60.0), (1_000, 6.0)] {
        let side = f64::from(count).sqrt().ceil().max(1.0) as i32;
        let stamps = (0..count)
            .map(|n| {
                let at = |i: i32| f64::from(i - side / 2) * spacing / radius;
                let place = (dir + east * at(n % side) + south * at(n / side)).normalize() * radius;
                GroundStamp {
                    place: place.to_array().map(centimetres),
                    heading: [32_767, 0, 0],
                    outline: Outline::Circle {
                        radius: centimetres(2.5),
                    },
                    height: centimetres(ground_m + 1.0),
                    border: centimetres(2.0),
                    flat: false,
                    material: material::COBBLE,
                    thickness: centimetres(0.5),
                    keep_off: true,
                }
            })
            .collect();
        let planet = Planet::new(PlanetRecipe {
            stamps: Stamps::new(stamps),
            ..bare.recipe().clone()
        })
        .unwrap();
        let view = |along: f64| {
            let dir = (dir + east * (along / radius)).normalize();
            ground_view(&planet, dir, [1280, 720])
        };
        // The pipelines compile before the clock starts.
        let mut world = World::new(&gpu, &planet);
        world.settle(&gpu, &planet, &view(0.0));
        let mut times: Vec<f64> = [400.0, -400.0, 800.0, -800.0, 1_200.0]
            .into_iter()
            .map(|along| {
                let view = view(along);
                let started = std::time::Instant::now();
                world.settle(&gpu, &planet, &view);
                started.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "{count} stamps {spacing} m apart: a new view's chunks in {:.0} ms (median of 5)",
            times[2]
        );
    }
}

/// Every pixel whose CPU hit is a feature's cell draws its stamp's
/// material at level 0.
#[test]
fn feature_cells_draw_their_own_materials() {
    let Some(gpu) = gpu() else { return };
    let (planet, dir) = forest_planet();
    let eye = planet.surface_point(dir, 2.5);
    let up = eye.normalize();
    let view = View::new(
        eye,
        (up.any_orthonormal_vector() - up * 0.3)
            .normalize()
            .as_vec3(),
        [320, 180],
    );
    let hits = World::new(&gpu, &planet).settle(&gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let (mut compared, mut wrong) = (0, 0);
    let mut seen = std::collections::BTreeSet::new();
    for y in 0..view.size[1] {
        for x in 0..view.size[0] {
            let Some(cpu) = planet.raycast(view.eye, view.pixel_dir(view_proj, x, y), 40.0) else {
                continue;
            };
            let c = cpu.cell;
            let Some(Some(want)) = planet.features_at(0, c.face, c.i, c.j, c.k) else {
                continue;
            };
            assert_eq!(planet.material(c), want);
            let Some(drawn) =
                hits[(y * view.size[0] + x) as usize].filter(|h| h.level == 0 && h.cell == c)
            else {
                continue;
            };
            compared += 1;
            seen.insert(want);
            if drawn.material != want {
                wrong += 1;
                if wrong < 8 {
                    eprintln!(
                        "pixel {x},{y}: {c:?} drawn {}, stamp {want}",
                        drawn.material
                    );
                }
            }
        }
    }
    eprintln!("compared {compared}, wrong {wrong}, materials {seen:?}");
    assert!(
        compared > 2000 && seen.len() >= 3,
        "{compared} pixels, materials {seen:?}"
    );
    assert_eq!(wrong, 0);
}

/// Coarse levels draw features' cells as the CPU makes them: from 60 m up
/// near stamps and the forest's first far levels (levels 1 and 2), from
/// 300 m the far canopy (levels 3 to 5): every hit on a cell features
/// decide is solid there for the CPU too.
#[test]
fn coarse_feature_cells_are_the_cpu_cells() {
    let Some(gpu) = gpu() else { return };
    let (planet, dir) = forest_planet();
    for (height, down, levels) in [(60.0, 0.8, 1..3), (300.0, 0.35, 3..6)] {
        coarse_features_match(&gpu, &planet, dir, height, down, levels);
    }
}

fn coarse_features_match(
    gpu: &Gpu,
    planet: &Planet,
    dir: DVec3,
    height: f64,
    down: f64,
    levels: std::ops::Range<u32>,
) {
    let eye = planet.surface_point(dir, height);
    let up = eye.normalize();
    let view = View::new(
        eye,
        (up.any_orthonormal_vector() - up * down)
            .normalize()
            .as_vec3(),
        [480, 270],
    );
    let hits = World::new(gpu, planet).settle(gpu, planet, &view);
    let mut by_level = [0usize; 8];
    let mut drawn = [0usize; 12];
    for h in hits.iter().flatten() {
        drawn[(h.level as usize).min(11)] += 1;
    }
    let mut wrong = 0;
    for h in hits.iter().flatten().filter(|h| (1..8).contains(&h.level)) {
        let c = h.cell;
        if planet.features_at(h.level, c.face, c.i, c.j, c.k).is_none() {
            continue;
        }
        by_level[h.level as usize] += 1;
        if planet.sample_kind(h.level, c.face, c.i, c.j, c.k).0 != 1 {
            wrong += 1;
            if wrong < 8 {
                eprintln!("level {} {c:?} drawn, air on the CPU", h.level);
            }
        }
    }
    eprintln!(
        "{height} m up: hits by level {drawn:?}, on feature cells {by_level:?}, wrong {wrong}"
    );
    assert!(
        levels.clone().all(|l| by_level[l as usize] > 100),
        "{height} m up: {by_level:?}"
    );
    assert_eq!(wrong, 0);
}

/// Every footprint's placements are the CPU's, square by square, at every
/// near level (the forest's: 0 and 1): from the ground and 60 m up, each
/// square of each near spawn holds its raw candidate
/// (`CompiledFeatures::candidate`), marked excluded where it reaches the
/// footprint and an earlier spawn's raw candidate meets its own
/// (`FeatureEval::placement`).
#[test]
fn footprint_placements_are_the_cpus() {
    let Some(gpu) = gpu() else { return };
    let (planet, dir) = forest_planet();
    placements_match(&gpu, &planet, dir, 0);
}

/// The same beside a cube face's edge, where a candidate stands as near it
/// as its own stamp allows and reads its ground from a square moved in: the
/// views draw the CPU's features there, some of them in the 32 columns
/// along the edge.
#[test]
fn features_beside_a_face_edge_are_the_cpus() {
    let Some(gpu) = gpu() else { return };
    let bare = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *bare.grid();
    let (face, n) = (4, grid.cells());
    let i = n - 30;
    let j = (n - n / 10..n - 4096)
        .step_by(997)
        .find(|&j| {
            let top = bare.column_top(face, i, j, 0);
            // Land level enough for trees and huts.
            top > 40 && (bare.column_top(face, i, j + 64, 0) - top).abs() < 6
        })
        .expect("level land near the edge");
    let dir = grid.direction(face, f64::from(i) + 0.5, f64::from(j) + 0.5);
    let ground_m = bare.surface_point(dir, 0.0).length() - grid.radius();
    let planet = Planet::new(PlanetRecipe {
        features: forest(ground_m),
        ..PlanetRecipe::default()
    })
    .unwrap();
    placements_match(&gpu, &planet, dir, 10);
    matches_exactly(&gpu, &planet, ground_view(&planet, dir, [320, 180]), 5000);
}

/// Every candidate of the footprints drawn around `dir` against the CPU's,
/// at least `at_edge` of them within 32 columns of a face's edge.
fn placements_match(gpu: &Gpu, planet: &Planet, dir: DVec3, at_edge: usize) {
    let mut beside = 0;
    let (features, grid) = (planet.features(), planet.grid());
    let heights = |f: u8, i: i32, j: i32, level: u32| planet.column_height(f, i, j, level);
    let mut cache = Default::default();
    let mut eval = helio_pass_voxel_planet::features::FeatureEval::new(
        features,
        grid,
        planet.field(),
        &heights,
        &mut cache,
    );
    let mut by_level = [0usize; 10];
    let (mut placed, mut excluded) = (0, 0);
    for (height, down) in [(1.7, 0.3), (60.0, 0.8)] {
        let eye = planet.surface_point(dir, height);
        let up = eye.normalize();
        let view = View::new(
            eye,
            (up.any_orthonormal_vector() - up * down)
                .normalize()
                .as_vec3(),
            [320, 180],
        );
        let mut world = World::new(gpu, planet);
        world.settle(gpu, planet, &view);
        let (footprints, buffer) = world.chunks.footprint_placements(VolumeId(0));
        let words = read_words(gpu, buffer);
        for (fp, slot) in footprints {
            let near = features.near(fp.level);
            let first = [fp.cx * 64 << fp.level, fp.cy * 64 << fp.level];
            let last = first.map(|f| f + (64 << fp.level) - 1);
            for s in 0..near {
                let sp = &features.spawns[s];
                let (g0, side) = features.squares(fp.level, s, first);
                let offset = features.levels[fp.level as usize].spawns[s].offset as usize;
                for n in 0..(side * side) as usize {
                    let (gx, gy) = (g0[0] + n as i32 % side, g0[1] + n as i32 / side);
                    let at = 2 * (slot as usize * features.stride + offset + n);
                    let (x, y) = (words[at], words[at + 1]);
                    let want =
                        features.candidate(s, grid, planet.field(), &heights, fp.face, gx, gy);
                    let got = (x != 0).then(|| {
                        (
                            sp.stamps[((x >> 21) & 0x7f) as usize],
                            gx * sp.spacing + ((x >> 1) & 1023) as i32,
                            gy * sp.spacing + ((x >> 11) & 1023) as i32,
                            y as i32,
                            (x >> 29) & 3,
                            x >> 31 == 1,
                        )
                    });
                    assert_eq!(
                        got,
                        want.map(|p| (p.stamp, p.i, p.j, p.k, p.turn, p.mirror)),
                        "level {} footprint {fp:?} spawn {s} square {gx},{gy}",
                        fp.level
                    );
                    let Some(p) = want else { continue };
                    let r = features.stamps[p.stamp as usize].reach;
                    let reaches = p.i - r <= last[0]
                        && p.i + r >= first[0]
                        && p.j - r <= last[1]
                        && p.j + r >= first[1];
                    let out = reaches && eval.placement(s, fp.face, gx, gy).is_none();
                    assert_eq!(
                        (x >> 28) & 1 == 1,
                        out,
                        "level {} footprint {fp:?} spawn {s} square {gx},{gy}: excluded",
                        fp.level
                    );
                    by_level[fp.level as usize] += 1;
                    let n = grid.cells();
                    beside += usize::from([p.i, p.j].iter().any(|&v| v < 32 || v >= n - 32));
                    placed += usize::from(reaches && !out);
                    excluded += usize::from(out);
                }
            }
        }
    }
    eprintln!("candidates compared by level {by_level:?}: {placed} placed and {excluded} excluded over their footprints");
    assert!(
        by_level[..2].iter().all(|&n| n > 1000) && placed > 1000 && excluded > 100,
        "{by_level:?} {placed} {excluded}"
    );
    assert!(beside >= at_edge, "{beside} candidates beside an edge");
}

/// What features cost to generate (`cargo test --release --test chunks
/// feature_generation_cost -- --ignored --nocapture`): the bare planet's
/// and the forest's views settled, generated again in full three times,
/// the GPU's time a tile and a chunk by stage, and the footprints'
/// placements' memory.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn feature_generation_cost() {
    let Some(gpu) = gpu() else { return };
    let (forest, dir) = forest_planet();
    let bare = Planet::new(PlanetRecipe::default()).unwrap();
    let f = forest.features();
    eprintln!(
        "placements: {} squares a footprint, {:.1} MB over {} footprints",
        f.stride,
        (f.stride * 8 * TEST_CAPACITY.footprints) as f64 / 1048576.0,
        TEST_CAPACITY.footprints
    );
    for (name, planet) in [("bare", &bare), ("forest", &forest)] {
        for (height, down) in [(2.0, 0.3), (60.0, 0.8), (400.0, 0.35)] {
            let eye = planet.surface_point(dir, height);
            let up = eye.normalize();
            let view = View::new(
                eye,
                (up.any_orthonormal_vector() - up * down)
                    .normalize()
                    .as_vec3(),
                [480, 270],
            );
            let mut world = World::new(&gpu, planet);
            world.settle(&gpu, planet, &view);
            world.chunks.take_timings();
            for _ in 0..3 {
                world.chunks.regenerate_all();
                world.settle(&gpu, planet, &view);
            }
            let t = world.chunks.take_timings();
            let (tiles, chunks) = (
                t.iter().map(|f| f.tiles).sum::<usize>().max(1) as f64,
                t.iter().map(|f| f.chunks).sum::<usize>().max(1) as f64,
            );
            let stage = |k: usize| t.iter().map(|f| f.stages[k]).sum::<f64>() * 1e3;
            let part = |k: usize| t.iter().map(|f| f.tile_stages[k]).sum::<f64>() * 1e3 / tiles;
            eprintln!(
                "COST {name} {height} m: {tiles} tiles {chunks} chunks: tiles {:.1} us/tile (nodes {:.1}, columns {:.1}, halos {:.1}, features {:.1}), chunk columns {:.2} us/chunk, builds {:.2} us/chunk; {:.1} MB resident",
                stage(0) / tiles,
                part(0),
                part(1),
                part(2),
                part(3),
                stage(1) / chunks,
                stage(2) / chunks,
                world.chunks.resident_bytes() as f64 / 1048576.0
            );
        }
    }
}

/// What a biome table costs to generate (`cargo test --release --test
/// chunks biome_generation_cost -- --ignored --nocapture`): Earth with no
/// table and with 1, 8 and 32 biomes, three views each generated again in
/// full three times: the GPU's time a tile and a chunk, and the CPU's a
/// column.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn biome_generation_cost() {
    let Some(gpu) = gpu() else { return };
    let many = TerrainLayers::many_biomes();
    let table = |count: usize| {
        let mut stack = many.clone();
        stack.biomes.list = (0..count)
            .map(|n| {
                let mut biome = many.biomes.list[n % 20].clone();
                biome.name = format!("{n} {}", biome.name);
                biome.temperature_c += 2.0 * (n / 20) as f64;
                biome
            })
            .collect();
        stack
    };
    let dir = land(
        &Planet::new(PlanetRecipe::default()).unwrap(),
        2,
        0.31,
        0.62,
    );
    for count in [0, 1, 8, 32] {
        let planet = Planet::new(PlanetRecipe {
            terrain: table(count).source(7),
            ..Default::default()
        })
        .unwrap();
        let grid = *planet.grid();
        let columns = 100_000;
        let started = std::time::Instant::now();
        let mut sum = 0i64;
        for n in 0..columns {
            let p = grid.cells() / 3 + n;
            sum += i64::from(planet.column_height(2, p, p, 0));
        }
        std::hint::black_box(sum);
        let cpu = started.elapsed().as_secs_f64() * 1e6 / f64::from(columns);
        eprintln!("COST {count} biomes: CPU {cpu:.2} us/column");
        for (height, down) in [(2.0, 0.3), (60.0, 0.8), (400.0, 0.35)] {
            let eye = planet.surface_point(dir, height);
            let up = eye.normalize();
            let view = View::new(
                eye,
                (up.any_orthonormal_vector() - up * down)
                    .normalize()
                    .as_vec3(),
                [480, 270],
            );
            let mut world = World::new(gpu, &planet);
            world.settle(gpu, &planet, &view);
            world.chunks.take_timings();
            for _ in 0..3 {
                world.chunks.regenerate_all();
                world.settle(gpu, &planet, &view);
            }
            let t = world.chunks.take_timings();
            let (tiles, chunks) = (
                t.iter().map(|f| f.tiles).sum::<usize>().max(1) as f64,
                t.iter().map(|f| f.chunks).sum::<usize>().max(1) as f64,
            );
            let stage = |k: usize| t.iter().map(|f| f.stages[k]).sum::<f64>() * 1e3;
            eprintln!(
                "COST {count} biomes {height} m: {tiles} tiles {chunks} chunks: tiles {:.1} us/tile, chunk columns {:.2} us/chunk, builds {:.2} us/chunk",
                stage(0) / tiles,
                stage(1) / chunks,
                stage(2) / chunks,
            );
        }
    }
}

/// A local light behind two-sided foliage reaches its back faces through
/// the leaf cell via `RayClass::Occlusion` (`THROUGH`), as the sun does: a
/// slab of leaves a cell or two thick stands between the eye and a point
/// light, a brick block hides the light from part of it. Every leaf pixel
/// turned away from the light sees it where a CPU ray from the far side of
/// its cell reaches it; a few may differ (grazing cells).
#[test]
fn local_lights_reach_leaves_through_their_cells() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 4, 0.37, 0.61);
    let ground = planet.surface_point(dir, 0.0);
    let up = planet.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let cell = planet.grid().voxel_size();
    // The slab: single leaf cells over a 2 m square across the view (a cell
    // or two thick wherever the grid's axes cross its plane).
    let centre = ground + up * 1.2 + fwd * 2.0;
    let brush = |center: DVec3, radius: f64, op: BrushOp, material: u32| Brush {
        center: center.to_array(),
        radius,
        shape: BrushShape::Cube,
        op,
        material,
        height: 0.0,
    };
    let steps = (2.0 / cell).round() as i32;
    for a in 0..=steps {
        for b in 0..=steps {
            let at = centre + side * (f64::from(a) * cell - 1.0) + up * (f64::from(b) * cell - 1.0);
            planet
                .apply(brush(at, 0.55 * cell, BrushOp::Add, material::LEAVES))
                .unwrap();
        }
    }
    // The light behind it; brick between them over one side.
    let light = centre + fwd * 1.6;
    planet
        .apply(brush(
            centre + fwd * 0.8 + side * 0.6,
            0.35,
            BrushOp::Add,
            material::BRICK,
        ))
        .unwrap();
    let eye = centre - fwd * 3.0 + up * 0.3;
    let view = View::new(eye, (centre - eye).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    let range = 8.0;
    let hits = world.settle(gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let mut rays = Vec::new();
    let mut expected = Vec::new();
    for y in (0..view.size[1]).step_by(2) {
        for x in (0..view.size[0]).step_by(2) {
            let ray = view.pixel_dir(view_proj, x, y);
            let Some(cpu) = planet.raycast(view.eye, ray, 30.0) else {
                continue;
            };
            if planet.material(cpu.cell) != material::LEAVES
                || hits[(y * view.size[0] + x) as usize].is_none_or(|h| h.level != 0)
            {
                continue;
            }
            let at = view.eye + ray * cpu.distance;
            let to = light - at;
            if to.length() > f64::from(range) - cell || cpu.normal.dot(to.normalize()) > -0.3 {
                continue;
            }
            let dir = to.normalize();
            let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                (at - view.eye).as_vec3().to_array(),
                0.0,
            ));
            // `RayClass::Occlusion` starts a back-lit two-sided ray at
            // `at - normal * off` (as `DirectInfinite`/`DirectLight` do) and
            // `THROUGH` (`cell_exit`) steps along `dir` out of `cpu.cell`.
            let origin = at - cpu.normal * off;
            let mut past = 0.0;
            while past < 2.0 * cell && planet.grid().locate(origin + dir * past).0 == cpu.cell {
                past += 0.02 * cell;
            }
            let from = origin + dir * (past + 0.01 * cell);
            let rest = light - from;
            let seen = !planet.solid(planet.grid().locate(from).0)
                && planet
                    .raycast(from, rest.normalize(), (rest.length() - cell).max(0.0))
                    .is_none();
            let mut r = leaving(view.eye, at, -cpu.normal, dir, 0.0);
            r.t_max = (to.length() - cell).max(0.0) as f32;
            rays.push(r);
            expected.push((x, y, seen));
        }
    }
    let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
    let gpu_hits = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Occlusion,
        view.eye,
        &rays,
        Some(&rows),
        0,
    )
    .0;
    let (mut compared, mut lit, mut shadowed, mut wrong) = (0, 0, 0, 0);
    for (k, &(x, y, seen)) in expected.iter().enumerate() {
        compared += 1;
        lit += usize::from(seen);
        shadowed += usize::from(!seen);
        let gpu_seen = gpu_hits[k].t <= 0.0;
        if seen != gpu_seen {
            wrong += 1;
            if wrong < 8 {
                eprintln!(
                    "pixel {x},{y}: cpu {}, ray_occlusion otherwise",
                    if seen { "lit" } else { "shadowed" }
                );
            }
        }
    }
    eprintln!("compared {compared}, lit {lit}, shadowed {shadowed}, wrong {wrong}");
    assert!(
        lit > 100 && shadowed > 100,
        "{compared} compared, {lit} lit, {shadowed} shadowed"
    );
    assert!(wrong * 50 <= compared, "{wrong} of {compared} wrong");
}

fn read_words(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<u32> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
}

/// The terrain occludes the sun for the volumetric fog and fine
/// cells (`sun_occlusion`): towers out to a kilometre cast shadows under a
/// low sun; points around each, between a quarter and three quarters of
/// its height, read at the footprint a pixel there has (or the nearest
/// coarser level resident), are lit by the pages as a CPU ray toward their
/// epoch's sun finds them, but for occluders within a few texels (the
/// bias) and reads across a shadow's edge (the filter's blend); a fiftieth
/// may differ (a texel's edge along a step). The same with the sun turning
/// a little each frame (as a day goes by): new epochs traced, each page
/// read with the sun it was traced for.
#[test]
fn sun_occlusion_matches_cpu_rays_to_the_sun() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 1, 0.52, 0.48);
    let eye = planet.surface_point(dir, 2.0);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    // (distance from the eye, height, width), m.
    let towers = [
        (10.0, 4.0, 1.5),
        (60.0, 16.0, 4.0),
        (250.0, 50.0, 16.0),
        (1000.0, 160.0, 50.0),
    ];
    let bases: Vec<DVec3> = towers
        .iter()
        .map(|&(at, height, width)| {
            let base = planet.surface_point((eye + fwd * at).normalize(), 0.0);
            let up = base.normalize();
            planet
                .apply(Brush {
                    center: (base + up * (height * 0.5 - 4.0)).to_array(),
                    radius: width * 0.5,
                    shape: BrushShape::Cube,
                    op: BrushOp::Add,
                    material: material::BRICK,
                    height: height * 0.5 + 4.0,
                })
                .unwrap();
            base
        })
        .collect();
    let view = View::new(eye, (fwd - up * 0.1).normalize().as_vec3(), [320, 180]);
    let mut world = World::new(gpu, &planet);
    world.sun_occlusion = true;
    // A low sun, across the line of towers: long shadows beside them.
    world.sun = (up * 0.5 + side * 0.87).normalize().as_vec3();
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    let check = |world: &World| {
        let clock = std::time::Instant::now();
        let pages = world.chunks.read_sun_occlusion().expect("drawn");
        let mut next = xorshift(0x2545_f491_4f6c_dd1d);
        let mut unit = || (next() >> 11) as f64 / (1u64 << 53) as f64;
        let (mut compared, mut shadowed, mut wrong) = (0usize, 0usize, 0usize);
        let mut levels = std::collections::BTreeMap::new();
        for k in 0..960 {
            let (&(_, height, width), &base) = (&towers[k % 4], &bases[k % 4]);
            let up = base.normalize();
            // Beside the tower, from its sunward side out past its shadow.
            let (a, b) = ((unit() * 2.0 - 0.25) * height, (unit() - 0.5) * 1.5 * width);
            let ground = planet.surface_point((base - side * a + fwd * b).normalize(), 0.0);
            let p = ground + ground.normalize() * (0.25 + unit() * 0.5) * height;
            if planet.solid(planet.grid().locate(p).0) || (p - base).dot(up) < 0.2 * height {
                continue;
            }
            let footprint = ((p - eye).length() * view.pixel_angle()) as f32;
            let Some(read) = pages.read((p - eye).as_vec3().to_array(), [0.0; 3], footprint) else {
                continue;
            };
            // Across a shadow's edge the filter blends.
            if read.lit > 0.0 && read.lit < 1.0 {
                continue;
            }
            // Toward the sun the page was traced for, as far as the tower's
            // shadow reaches under this 30-degree sun, twice over (the pages
            // see to the ceiling; a CPU walk of 10 cm cells that far takes
            // seconds a point).
            let sun = DVec3::from_array(read.sun.map(f64::from)).normalize();
            let hit = planet.raycast(p, sun, f64::from(read.depth).min(4.0 * height));
            // Occluders within a few texels: the bias and texels decide.
            if hit
                .as_ref()
                .is_some_and(|h| h.distance < 4.0 * f64::from(read.texel))
            {
                continue;
            }
            let cpu = hit.is_none();
            compared += 1;
            shadowed += usize::from(!cpu);
            *levels.entry(read.level).or_insert(0usize) += 1;
            if (read.lit >= 0.5) != cpu {
                wrong += 1;
                if wrong < 8 {
                    eprintln!(
                        "point {k} level {} ({a:.1}, {b:.1}): pages {}, cpu {cpu}",
                        read.level, read.lit
                    );
                }
            }
        }
        eprintln!(
            "sun occlusion: compared {compared} by level {levels:?}, shadowed {shadowed}, wrong {wrong} ({:.1} s)",
            clock.elapsed().as_secs_f64()
        );
        assert!(
            compared > 200 && shadowed > 40,
            "{compared} compared, {shadowed} shadowed"
        );
        assert!(wrong * 50 <= compared, "{wrong} of {compared} wrong");
    };
    check(&world);
    // The sun turns 0.03 degrees a frame for 40 frames: epochs traced under
    // suns up to a degree apart, each page read with its own.
    let axis = up.cross(world.sun.as_dvec3()).normalize();
    for _ in 0..40 {
        world.sun = glam::DQuat::from_axis_angle(axis, 0.03_f64.to_radians())
            .mul_vec3(world.sun.as_dvec3())
            .as_vec3();
        world.frame(gpu, &planet, &view, None);
    }
    check(&world);
}

/// The sun's occlusion pages a pixel reads have texels about its footprint
/// at any eye height: at the Moon's pole 700 m up, and over the Earth from
/// orbit to the ground, hits of cells under a pixel and a half (those the
/// pages light) read texels no wider than two of their pixels' footprints
/// once the pages their pixel occlusion rays asked for (`ask_ray_pages`) are
/// traced.
#[test]
fn sun_occlusion_texels_follow_pixel_footprints() {
    use helio_frame_api::rays::stream::{RayClass, SceneHit, SceneRay, MASK_ALL};
    let Some(gpu) = gpu() else { return };
    let clock = std::time::Instant::now();
    let voxel = 0.1;
    let moon = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        voxel_size_m: voxel,
        terrain: TerrainLayers::moon().source(75),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::moon().grow(voxel, 75),
        ..Default::default()
    })
    .unwrap();
    let earth = Planet::new(PlanetRecipe::default()).unwrap();
    eprintln!("planets built: {:.1} s", clock.elapsed().as_secs_f64());
    let mut poses = vec![(
        "moon pole",
        &moon,
        View::new(
            DVec3::new(0.0, 1_738_104.0, 0.0),
            Vec3::new(-0.07329183, -0.57357645, 0.81586665),
            [320, 180],
        ),
    )];
    let grid = *earth.grid();
    let dir = grid.direction(
        2,
        f64::from(grid.cells()) * 0.3,
        f64::from(grid.cells()) * 0.7,
    );
    let side = dir.any_orthonormal_vector();
    for (name, height, down) in [("earth orbit", 300_000.0, 1.0), ("earth ground", 2.0, 0.15)] {
        let eye = earth.surface_point(dir, height);
        poses.push((
            name,
            &earth,
            View::new(eye, (side - dir * down).normalize().as_vec3(), [320, 180]),
        ));
    }
    for (name, planet, view) in poses {
        let mut world = ray_world(gpu, planet);
        world.sun_occlusion = true;
        // The sun 50 degrees over the eye's horizon.
        let up = view.eye.normalize();
        let across = up.cross(side).normalize();
        world.sun = (up * 50f64.to_radians().sin() + across * 50f64.to_radians().cos())
            .normalize()
            .as_vec3();
        let hits = world.settle(gpu, planet, &view);
        let view_proj = view.view_proj(planet);
        // Pixel occlusion rays (`SCENE_ORIGIN_SURFACE`, `DirectInfinite`'s
        // path) mark the sun occlusion pages they read (`ask_ray_pages`, 1 in
        // 4 rays per frame so 4+ frames visit every ray).
        let sun = world.sun.as_dvec3().normalize();
        let mut rays = Vec::new();
        for y in (0..view.size[1]).step_by(2) {
            for x in (0..view.size[0]).step_by(2) {
                let Some(hit) = hits[(y * view.size[0] + x) as usize] else {
                    continue;
                };
                let d = view.pixel_dir(view_proj, x, y);
                let footprint = hit.distance * (view.pixel_dir(view_proj, x + 1, y) - d).length();
                if planet.grid().voxel_size() * f64::from(1u32 << hit.level) >= 1.5 * footprint {
                    continue;
                }
                let p = view.eye + d * hit.distance;
                let mut ray = common::scene_ray(view.eye, p, sun, 1e30, footprint as f32);
                ray.cone = SceneRay::cone(footprint as f32, 0.0, MASK_ALL);
                rays.push(ray);
            }
        }
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        for _ in 0..8 {
            common::trace_stream(
                gpu,
                &world.chunks,
                RayClass::Occlusion,
                view.eye,
                &rays,
                Some(&rows),
                0,
            );
            world.frame(gpu, planet, &view, None);
        }
        world.settle_sun_pages(gpu, planet, &view);
        eprintln!("{name}: settled at {:.1} s", clock.elapsed().as_secs_f64());
        let pages = world.chunks.read_sun_occlusion().expect("drawn");
        let (mut read, mut wide, mut none, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
        for y in (0..view.size[1]).step_by(2) {
            for x in (0..view.size[0]).step_by(2) {
                let Some(hit) = hits[(y * view.size[0] + x) as usize] else {
                    continue;
                };
                // The pixel's width there, as the shadow pass takes it
                // (`pixel_width`: its ray's step to the next pixel's).
                let d = view.pixel_dir(view_proj, x, y);
                let footprint = hit.distance * (view.pixel_dir(view_proj, x + 1, y) - d).length();
                // Cells of a pixel and a half or more walk their own sun.
                if planet.grid().voxel_size() * f64::from(1u32 << hit.level) >= 1.5 * footprint {
                    continue;
                }
                let p = d * hit.distance;
                // `ask_ray_pages` and `paged_occlusion` select `0.5 * footprint`
                // so the 2x2 filter spans the pixel's footprint.
                let Some(r) =
                    pages.read(p.as_vec3().to_array(), [0.0; 3], (0.5 * footprint) as f32)
                else {
                    none += 1;
                    continue;
                };
                read += 1;
                let ratio = f64::from(r.texel) / footprint;
                worst = worst.max(ratio);
                wide += usize::from(ratio > 2.0);
            }
        }
        eprintln!(
            "{name}: {read} read, {none} unread, {wide} wider than two footprints (worst {worst:.2})"
        );
        assert!(read > 1000, "{name}: {read} read");
        assert!(worst <= 2.0, "{name}: a texel {worst:.2} footprints wide");
        assert!(none * 100 <= read, "{name}: {none} unread of {read}");
        assert!(
            wide * 100 <= read,
            "{name}: {wide} of {read} wider than two footprints"
        );
    }
}

/// The sun's occlusion pages under a canopy against the walk's exact answer
/// for the same points: GI-shaped receivers (hits of rays from the finest
/// probes' places about an eye standing in a forest, a centimetre off their
/// face), each against an occlusion ray along the epoch's sun walked through
/// the same cut.
///
/// - **What the pages hold**: at every level 0..12 around the eye (each
///   level's always-resident pages), each receiver's nearest texel's centre
///   ray, walked from above the texel's stored occluder, meets what the
///   texel stores (within two texels), at 99 % of texels or more: the
///   trace is exact where it samples.
/// - **Why their read leaks** (printed): the pages' 2x2 read at each level,
///   with the receiver's normal and without, against the walk, and of the
///   receivers it lights that the walk shades, why: every one within the
///   read's bias of a texel (an occluder less than a texel over the receiver
///   along the sun), at every level.
/// - **The footprint answer** (`paged_occlusion`): the same receivers'
///   occlusion rays as wide as GI's shadow rays (the probe ray's footprint
///   at the hit, `GI_RAY_SPREAD` a metre), walked two texels of the level
///   their width reads and answered by the pages past that, let through on
///   average what the walk does (within 0.02, by level), and differ from it
///   at no more than one receiver in twelve (the pages' texels are point
///   samples of a footprint the walk's one ray does not average).
#[test]
fn sun_pages_under_a_canopy() {
    use helio_frame_api::rays::stream::{unpack_unit, RayClass};
    let Some(gpu) = gpu() else { return };
    // On level ground, so that no change of the landscape moves the wood.
    let (planet, dir) = forest_on(PlanetRecipe {
        terrain: TerrainLayers::flat_at(20.0).source(7),
        ..PlanetRecipe::default()
    });
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let view = View::new(eye, (fwd - up * 0.25).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.sun_occlusion = true;
    // 50 degrees up.
    let elevation = 50f64.to_radians();
    world.sun = (up * elevation.sin() + side * elevation.cos())
        .normalize()
        .as_vec3();
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    let ep = &pages.frame.epochs[0];
    let sun = -DVec3::new(
        f64::from(ep.forward[0]),
        f64::from(ep.forward[1]),
        f64::from(ep.forward[2]),
    );
    // Receivers: probe rays' hits within 12 m, and the probe ray's
    // footprint there.
    let mut unit = units(0x3c6e_f372_fe94_f82b);
    let mut rays = Vec::new();
    for z in 9..15 {
        for y in 9..15 {
            for x in 9..15 {
                let o = probe_place(eye, 0, glam::I64Vec3::new(x, y, z));
                if planet.solid(planet.grid().locate(o).0) {
                    continue;
                }
                for _ in 0..128 {
                    rays.push((o, unit()));
                }
            }
        }
    }
    let stream: Vec<SceneRay> = rays
        .iter()
        .map(|&(o, d)| common::scene_ray(eye, o, d, 12.0, 0.0))
        .collect();
    let (hits, surfaces) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &stream, None, 0);
    let mut receivers = Vec::new();
    for (k, &(o, d)) in rays.iter().enumerate() {
        let Some((t, false)) = terrain_hit(&hits[k]) else {
            continue;
        };
        let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
        receivers.push((o + d * t + face * 0.01, face, 0.443 * t));
    }
    // The walk toward the epoch's sun (no width: walked all the way).
    let walk = |width: bool| -> Vec<SceneHit> {
        let rays: Vec<SceneRay> = receivers
            .iter()
            .map(|&(p, _, w)| {
                let mut ray = common::scene_ray(eye, p, sun, 1e30, 0.0);
                if width {
                    ray.cone =
                        SceneRay::cone(w as f32, 0.0, helio_frame_api::rays::stream::MASK_ALL);
                }
                ray
            })
            .collect();
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, &rays, None, 0).0
    };
    let walked = walk(false);
    let walk_lit: Vec<bool> = walked.iter().map(|h| h.t <= 0.0).collect();
    let shaded = walk_lit.iter().filter(|l| !**l).count();
    eprintln!("{} receivers, {shaded} shaded by the walk", receivers.len());
    assert!(
        receivers.len() > 2000 && shaded > 500,
        "{} receivers, {shaded} shaded",
        receivers.len()
    );
    let finest = pages.frame.info[0];
    let v3 = |a: [f32; 4]| DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (right, down) = (v3(ep.right), v3(ep.down));
    for level in 0..13usize {
        let texel = finest * (level as f32).exp2();
        let (mut n, mut walk_sum, mut normal_sum, mut bare_sum) = (0usize, 0.0, 0.0, 0.0);
        let (mut wrong_lit, mut in_bias, mut wrong_dark) = (0usize, 0usize, 0usize);
        // The nearest texels' centre rays: from 30 m up the sun from the
        // stored occluder (or the receiver), down to the receiver's depth.
        let mut centres = Vec::new();
        let mut stored = Vec::new();
        for (k, &(p, face, _)) in receivers.iter().enumerate() {
            let rel = (p - eye).as_vec3().to_array();
            let Some(with) = pages.read_level(rel, face.as_vec3().to_array(), 0, level) else {
                continue;
            };
            let Some(bare) = pages.read_level(rel, [0.0; 3], 0, level) else {
                continue;
            };
            n += 1;
            walk_sum += f64::from(u8::from(walk_lit[k]));
            normal_sum += f64::from(with.lit);
            bare_sum += f64::from(bare.lit);
            if bare.lit >= 0.5 && !walk_lit[k] {
                wrong_lit += 1;
                in_bias += usize::from(bare.stored > 0.0 && bare.depth <= bare.stored + texel);
            }
            wrong_dark += usize::from(bare.lit < 0.5 && walk_lit[k]);
            let across = [0, 1].map(|c| f64::from((0.5 - with.frac[c]) * texel));
            let at_depth = p + right * across[0] + down * across[1];
            let top = f64::from(if bare.stored > 0.0 {
                bare.stored.min(bare.depth)
            } else {
                bare.depth
            }) - 30.0;
            let length = f64::from(bare.depth) - top;
            centres.push((at_depth + sun * length, length));
            stored.push((bare.stored, bare.depth));
        }
        if n == 0 {
            continue;
        }
        let centre_rays: Vec<SceneRay> = centres
            .iter()
            .map(|&(s, length)| common::scene_ray(eye, s, -sun, (length + 2.0) as f32, 0.0))
            .collect();
        let (centre_hits, _) = common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Nearest,
            eye,
            &centre_rays,
            None,
            0,
        );
        let mut agree = 0;
        for (k, &(s, d)) in stored.iter().enumerate() {
            let length = centres[k].1;
            let met = terrain_hit(&centre_hits[k]).map(|(t, _)| f64::from(d) - length + t);
            let (s, d) = (f64::from(s), f64::from(d));
            agree += usize::from(match (s > 0.0 && s < d + 1.0, met) {
                (true, Some(m)) => (m - s).abs() <= 2.0 * f64::from(texel) + 0.2,
                (true, None) => false,
                (false, Some(m)) => m >= d - 0.05,
                (false, None) => true,
            });
        }
        eprintln!(
            "level {level:2} (texel {texel:.3} m): {n} read; lit: walk {:.3}, pages with the \
             normal {:.3}, without {:.3}; wrongly lit {wrong_lit} ({in_bias} within the bias), \
             wrongly dark {wrong_dark}; texel centres agreeing with the walk {agree}",
            walk_sum / n as f64,
            normal_sum / n as f64,
            bare_sum / n as f64,
        );
        assert!(
            agree * 100 >= n * 99,
            "level {level}: {agree} of {n} texels agree"
        );
    }
    // The footprint answer, by the level each ray's width reads.
    let answered = walk(true);
    let mut by_level = std::collections::BTreeMap::<usize, (usize, f64, f64, usize)>::new();
    for (k, &(_, _, w)) in receivers.iter().enumerate() {
        let level = helio_light_api::sun_occlusion_level(finest, 20, 0.5 * w as f32);
        let lit = f64::from(answered[k].through()[0]);
        let walk = f64::from(u8::from(walk_lit[k]));
        let e = by_level.entry(level).or_default();
        e.0 += 1;
        e.1 += lit;
        e.2 += walk;
        e.3 += usize::from((lit >= 0.5) != walk_lit[k]);
    }
    let (mut all, mut wrong, mut lit_sum, mut walk_sum) = (0usize, 0usize, 0.0, 0.0);
    for (&level, &(n, lit, walked, differ)) in &by_level {
        eprintln!(
            "footprint answer, level {level:2}: {n} rays, lit {:.3} against the walk's {:.3}, \
             {differ} differ",
            lit / n as f64,
            walked / n as f64
        );
        // A texel is a point sample: how much of a level it gets wrong depends
        // on the wood (this one 0.5%; the worst of five 3.3%, too dark).
        if n >= 100 {
            assert!(
                (lit - walked).abs() / n as f64 <= 0.02,
                "level {level}: lit {:.3}, the walk {:.3}",
                lit / n as f64,
                walked / n as f64
            );
        }
        all += n;
        wrong += differ;
        lit_sum += lit;
        walk_sum += walked;
    }
    eprintln!(
        "footprint answer: {all} rays, lit {:.3} against {:.3}, {wrong} differ",
        lit_sum / all as f64,
        walk_sum / all as f64
    );
    assert!((lit_sum - walk_sum).abs() / all as f64 <= 0.01);
    assert!(wrong * 12 <= all, "{wrong} of {all} differ");
}

/// Ground probes for foliage (`chunks::ground`) over a 3x3 block of tiles around the
/// eye, 16x16 queries a tile, as `FoliagePlacePass` asks them: queries in render space
/// (origin at the eye), each a segment 768 m down its tile's up from 256 m over the eye.
struct Probes {
    starts: Vec<DVec3>,
    ups: Vec<DVec3>,
    tiles: Vec<helio_foliage_api::AskedTile>,
    queries: wgpu::Buffer,
    hits: wgpu::Buffer,
}

const PROBE_SIDE: u32 = 16;
const PROBE_LENGTH: f32 = 768.0;

fn ground_probes(gpu: &Gpu, planet: &Planet, eye: DVec3) -> Probes {
    use helio_foliage_api::{AskedTile, GpuGroundQuery, GroundGeometry};
    use wgpu::util::DeviceExt;
    let ground = helio_pass_voxel_planet::chunks::ground::PlanetGround::default();
    ground.set_grid(*planet.grid());
    let chart = ground.chart(eye).unwrap();
    let centre = [
        (chart.eye[0] / 8.0).floor() as i32,
        (chart.eye[1] / 8.0).floor() as i32,
    ];
    let (mut starts, mut ups, mut tiles, mut queries) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for dj in -1..=1 {
        for di in -1..=1 {
            let frame = ground
                .tile_frame(chart.id, [centre[0] + di, centre[1] + dj], 1)
                .unwrap();
            let start_height = (eye - frame.origin).dot(frame.up) + 256.0;
            tiles.push(AskedTile {
                frame,
                start_height,
                first: queries.len() as u32,
                count: PROBE_SIDE * PROBE_SIDE,
            });
            for b in 0..PROBE_SIDE {
                for a in 0..PROBE_SIDE {
                    let (u, v) = (
                        (f64::from(a) + 0.37) / f64::from(PROBE_SIDE),
                        (f64::from(b) + 0.61) / f64::from(PROBE_SIDE),
                    );
                    let start = frame.origin
                        + frame.axis_u * u
                        + frame.axis_v * v
                        + frame.up * start_height;
                    starts.push(start);
                    ups.push(frame.up);
                    queries.push(GpuGroundQuery {
                        start: (start - eye).as_vec3().to_array(),
                        length: PROBE_LENGTH,
                        up: frame.up.as_vec3().to_array(),
                        _pad: 0,
                    });
                }
            }
        }
    }
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let hits = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: queries.len() as u64 * 16,
        usage,
        mapped_at_creation: false,
    });
    let queries = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&queries),
            usage,
        });
    Probes {
        starts,
        ups,
        tiles,
        queries,
        hits,
    }
}

/// The probes answered against the world's last drawn cut (eye at render origin).
fn probe(
    gpu: &Gpu,
    world: &mut World,
    planet: &Planet,
    probes: &Probes,
) -> Vec<helio_foliage_api::GpuGroundHit> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
    // A frame works out only so many of the columns: asked again, as the pass
    // does, until it has them all.
    let answered = (0..10_000).any(|_| {
        world.chunks.probe_ground(
            &mut recorder,
            &probes.queries,
            &probes.hits,
            &probes.tiles,
            planet,
            Vec3::ZERO,
        )
    });
    assert!(answered, "a drawn world answers ground queries");
    drop(recorder);
    gpu.queue.submit([encoder.finish()]);
    let bytes = common::read_buffer(gpu, &probes.hits, probes.starts.len() as u64 * 16);
    bytemuck::cast_slice(&bytes).to_vec()
}

/// Probe hits against CPU ray casts down the same segments: where the CPU meets a
/// top face within the level-0 range, the GPU meets it at the same distance with the
/// cell's material; where it meets a wall or nothing, no ground. (compared, wrong.)
fn probes_match(
    planet: &Planet,
    probes: &Probes,
    hits: &[helio_foliage_api::GpuGroundHit],
    eye: DVec3,
    near: f64,
) -> (usize, usize) {
    let (mut compared, mut wrong) = (0, 0);
    for (n, hit) in hits.iter().enumerate() {
        let (start, up) = (probes.starts[n], probes.ups[n]);
        let cpu = planet.raycast(start, -up, f64::from(PROBE_LENGTH));
        let Some(cpu) = cpu else {
            compared += 1;
            wrong += usize::from(hit.ground != helio_foliage_api::GROUND_NONE);
            continue;
        };
        let at = start - up * cpu.distance;
        if (at - eye).length() > near {
            continue;
        }
        compared += 1;
        let top = cpu.normal.dot(up) > 0.5;
        let gpu = f32::from_bits(hit.distance);
        let ok = if top {
            hit.ground == planet.material(cpu.cell) && (f64::from(gpu) - cpu.distance).abs() < 2e-3
        } else {
            hit.ground == helio_foliage_api::GROUND_NONE
        };
        if !ok {
            wrong += 1;
            if wrong < 8 {
                eprintln!(
                    "query {n}: gpu {gpu} ground {}, cpu {:?} at {} top {top} material {}",
                    hit.ground,
                    cpu.cell,
                    cpu.distance,
                    planet.material(cpu.cell)
                );
            }
        }
    }
    (compared, wrong)
}

/// Foliage's ground (`chunks::ground`): probes down the drawn cut meet the terrain's
/// top faces where the CPU does, at the same distance, with their cells' materials;
/// a still eye's world reports no ground changes and answers the same; a dig reports
/// its box and the probes over it meet the pit's floor.
#[test]
fn ground_probes_meet_the_drawn_surface() {
    let Some(gpu) = gpu() else { return };
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 2, 0.47, 0.53);
    let view = ground_view(&planet, dir, [320, 180]);
    let near = 0.7 * planet.grid().voxel_size() / view.pixel_angle();
    let mut world = World::new(&gpu, &planet);
    world.settle(&gpu, &planet, &view);
    let probes = ground_probes(&gpu, &planet, view.eye);
    let hits = probe(&gpu, &mut world, &planet, &probes);
    let (compared, wrong) = probes_match(&planet, &probes, &hits, view.eye, near);
    let grounded = hits
        .iter()
        .filter(|h| h.ground != helio_foliage_api::GROUND_NONE)
        .count();
    eprintln!(
        "compared {compared}, wrong {wrong}, {grounded} of {} on ground",
        hits.len()
    );
    assert!(
        compared > 1000 && grounded > 1000,
        "{compared} compared, {grounded} grounded"
    );
    assert_eq!(wrong, 0);
    // Still: no changes, the same answers.
    world.chunks.take_ground_changes();
    for _ in 0..(4 + 17) {
        world.frame(&gpu, &planet, &view, None);
    }
    let quiet = world.chunks.take_ground_changes();
    assert!(
        quiet.is_empty(),
        "{} ground changes under a still eye",
        quiet.len()
    );
    assert_eq!(probe(&gpu, &mut world, &planet, &probes), hits);
    // A dig 3 m from the eye's column: its box changes, and the probes see the pit.
    let up = view.eye.normalize();
    let ground = planet.surface_point(dir, 0.0) + up.any_orthonormal_vector() * 3.0;
    planet
        .apply(Brush {
            center: ground.to_array(),
            radius: 1.5,
            shape: BrushShape::Sphere,
            op: BrushOp::Remove,
            material: 0,
            height: 0.0,
        })
        .unwrap();
    world.sync(&gpu, &planet);
    world.settle(&gpu, &planet, &view);
    let changes = world.chunks.take_ground_changes();
    assert!(
        changes
            .iter()
            .any(|[lo, hi]| ground.cmpge(*lo - DVec3::splat(1e-6)).all()
                && ground.cmple(*hi + DVec3::splat(1e-6)).all()),
        "no change over the dig in {}",
        changes.len()
    );
    let dug = probe(&gpu, &mut world, &planet, &probes);
    let (compared, wrong) = probes_match(&planet, &probes, &dug, view.eye, near);
    let moved = dug.iter().zip(&hits).filter(|(a, b)| a != b).count();
    eprintln!("after the dig: compared {compared}, wrong {wrong}, {moved} answers changed");
    assert!(moved > 20, "{moved} answers changed over the pit");
    assert_eq!(wrong, 0);
}

/// The Moon's pole over the crater-strewn plain as voxel_flight's moon
/// preset draws it (seed 75; the renderer's residency and near plane, a
/// quarter of the height over the ground: 74 m), the eye on the plane
/// between the face's middle columns. Pixels seeded by any of the many
/// boxes the cull counts as holding the eye once walked from that box,
/// past the ground in front: chunk-sized walls and slabs. Rays nearly
/// parallel to that plane, seeded in a box they never enter in its frame
/// or fallen between two boxes' tops to the Moon's far side, once crossed
/// the ground untraced and ended on Solid nodes; rays nearly parallel to
/// any side two chunks share went on under the ground between their
/// frames. A ray come in by the top of a chunk's layers a rounding before a
/// side of the empty space there once landed back over them, out of the
/// chunk (one pixel, at the 123rd place of the jitter). Once residency
/// settles, no primary ray ends on a Solid
/// node, and every drawn hit is a solid cell entered from air as
/// the cut draws it (at the level of the chunk the ray came from), but
/// along an edge with air, where frames meet to a 64th of a cell.
#[test]
fn moon_pole_rays_end_on_chunks() {
    use rayon::prelude::*;
    let Some(gpu) = gpu() else { return };
    let voxel = 0.1;
    let planet = Planet::new(PlanetRecipe {
        radius_m: 1_737_400.0,
        voxel_size_m: voxel,
        terrain: TerrainLayers::moon().source(75),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::moon().grow(voxel, 75),
        ..Default::default()
    })
    .unwrap();
    let mut view = View::new(
        DVec3::new(0.0, 1_738_104.0, 0.0),
        Vec3::new(-0.073_291_83, -0.573_576_45, 0.815_866_65),
        [1600, 900],
    );
    // The camera's near plane as hosts set it (a quarter of the height
    // over the ground).
    view.near = (planet
        .eye_clearance(view.eye, helio_voxel_world::eye::Made::Wait)
        .metres
        * 0.25)
        .clamp(0.05, 50_000.0) as f32;
    eprintln!("near plane {:.2} m", view.near);
    // The view settles with ~37k chunks resident (past TEST_CAPACITY's).
    let mut world = World::with_capacity(
        &gpu,
        &planet,
        Capacity {
            chunks: 49152,
            detail_pages: 32768,
            counters: true,
            ..TEST_CAPACITY
        },
    );
    world.jitter = Some(0);
    // Residency as the renderer's pass runs it, over hundreds of frames, but
    // for its budget in milliseconds: how much a frame makes is not this
    // machine's speed.
    let config = ResidencyConfig {
        generate_ms: None,
        plan: residency::PlanConfig {
            pixel_angle: view.pixel_angle(),
            ..ResidencyConfig::default().plan
        },
        ..ResidencyConfig::default()
    };
    let started = world.frame;
    let mut patience = Patience::new();
    while !world.chunks.settled() {
        let stats = world.frame_with(&gpu, &planet, &view, &config);
        world.chunks.take_counts();
        patience.wait(&world.chunks, &stats);
    }
    let mut ends = 0;
    for frame in 0..31 {
        if frame == 30 {
            world.jitter = Some(123);
        }
        world.frame_with(&gpu, &planet, &view, &config);
        let counts = world.chunks.take_counts();
        ends += counts.rock_ends;
        if counts.rock_ends != 0 {
            eprintln!(
                "{} rays end on rock, one at pixel {:?}, node {:?}",
                counts.rock_ends, counts.rock_pixel, counts.rock_node
            );
        }
    }
    // Every 2nd pixel's hit against the CPU's cells at its level.
    let hits = world.chunks.read_hits();
    let [w, h] = view.size;
    let wrong: Vec<_> = (0..(w / 2) * (h / 2))
        .into_par_iter()
        .filter_map(|n| {
            let (x, y) = ((n % (w / 2)) * 2, (n / (w / 2)) * 2);
            let hit = hits[(y * w + x) as usize]?;
            let c = hit.cell;
            let solid = |level: u32, cell: [i32; 3]| {
                planet
                    .sample_kind(level, c.face, cell[0], cell[1], cell[2])
                    .0
                    == 1
            };
            let mut before = [c.i, c.j, c.k];
            if let Some(code) = hit.entered {
                before[(code >> 1) as usize] += if code & 1 == 1 { -1 } else { 1 };
            }
            // Entered from air: at its level, or across a switch from a
            // level beside it (a coarser cell rounds its top down, a finer
            // one holds air the coarse cell does not).
            let from_air = || {
                !solid(hit.level, before)
                    || !solid(hit.level + 1, before.map(|v| v >> 1))
                    || hit.level > 0
                        && (0..8).any(|n| {
                            !solid(
                                hit.level - 1,
                                [0, 1, 2].map(|a| before[a] * 2 + (n >> a & 1)),
                            )
                        })
            };
            let right = solid(hit.level, [c.i, c.j, c.k]) && (hit.entered.is_none() || from_air());
            (!right).then_some((x, y, hit))
        })
        .collect();
    // Of those, the ones entered from a cell the cut draws as solid (at the
    // level of the drawn chunk it lies in; none: air, an Empty node's),
    // with the hit on its face past its edges with air cells by more than
    // a 64th of a cell: a ray along such an edge meets either cell (each
    // chunk's frame places its sides to about that, as the raster's
    // `SEED_REACH`).
    let view_proj = view.view_proj(&planet);
    let wrong: Vec<_> = wrong
        .into_iter()
        .filter(|&(x, y, hit)| {
            let c = hit.cell;
            let solid = |level: u32, cell: [i32; 3]| {
                planet
                    .sample_kind(level, c.face, cell[0], cell[1], cell[2])
                    .0
                    == 1
            };
            if !solid(hit.level, [c.i, c.j, c.k]) {
                return true;
            }
            let Some(code) = hit.entered else { return true };
            let axis = (code >> 1) as usize;
            let mut before = [c.i, c.j, c.k];
            before[axis] += if code & 1 == 1 { -1 } else { 1 };
            // The base cell at the middle of the one entered from.
            let base = before.map(|v| (v << hit.level) + ((1 << hit.level) >> 1));
            let drawn_solid = world
                .chunks
                .chunks_over(VolumeId(0), c.face, base[0], base[1])
                .into_iter()
                .find(|(key, _, drawn)| *drawn && (base[2] >> key.level).div_euclid(64) == key.cz)
                .is_some_and(|(key, _, _)| solid(key.level, base.map(|v| v >> key.level)));
            if !drawn_solid {
                return false;
            }
            let at = view.eye + view.pixel_dir(view_proj, x, y) * hit.distance;
            let Some(q) = planet.grid().face_coords(c.face, at) else {
                return true;
            };
            let q = q.map(|v| v / f64::from(1u32 << hit.level));
            let edge = (0..3).filter(|&a| a != axis).any(|a| {
                let f = q[a] - f64::from(before[a]);
                let (mut lo, mut hi) = (before, before);
                lo[a] -= 1;
                hi[a] += 1;
                (f < 1.0 / 64.0 && !solid(hit.level, lo))
                    || (f > 1.0 - 1.0 / 64.0 && !solid(hit.level, hi))
            });
            !edge
        })
        .collect();
    for &(x, y, hit) in wrong.iter().take(8) {
        let cpu = planet.raycast(view.eye, view.pixel_dir(view_proj, x, y), 600.0);
        eprintln!(
            "pixel {x},{y}: drawn {hit:?}; cpu {:?}",
            cpu.map(|c| (c.distance, c.cell, c.previous))
        );
    }
    eprintln!(
        "settled in {} frames; {ends} rays ended on rock over 31 frames; {} of {} hits wrong",
        world.frame - started - 31,
        wrong.len(),
        (w / 2) * (h / 2)
    );
    assert_eq!(ends, 0, "rays ended on rock");
    assert!(
        wrong.is_empty(),
        "{} hits on cells the CPU has as air, or entered from cells the cut draws as rock",
        wrong.len()
    );
}

/// The desert at 10 cm voxels (seed 7), an eye 3 m over its ground at
/// face 4's (0.41, 0.57), and the face's cell rows there (i, j: unit,
/// horizontal).
fn desert_steps() -> (Planet, DVec3, DVec3, DVec3) {
    let planet = Planet::new(PlanetRecipe {
        voxel_size_m: 0.1,
        terrain: TerrainLayers::desert().source(7),
        ..Default::default()
    })
    .unwrap();
    let grid = planet.grid();
    let dir = land(&planet, 4, 0.41, 0.57);
    let eye = planet.surface_point(dir, 3.0);
    let up = grid.up(eye);
    let (cell, _) = grid.locate(eye);
    let at = [f64::from(cell.i), f64::from(cell.j), f64::from(cell.k)];
    let along = |a: usize| {
        let mut b = at;
        b[a] += 1.0;
        let v = grid.position(cell.face, b) - grid.position(cell.face, at);
        (v - up * v.dot(up)).normalize()
    };
    let (row_i, row_j) = (along(0), along(1));
    (planet, eye, row_i, row_j)
}

/// Every second pixel's hit (each way) of cells three pixels wide or more
/// in `view`, under each of `suns` (10 degrees up toward each direction),
/// Sun rays from drawn hits against CPU rays through `RayClass::Occlusion`:
/// for each sun, each hit's occlusion ray (zero width, `ORIGIN_SURFACE`,
/// offset by `surface_offset`) against the CPU's ray from a hundredth of a
/// cell off its face, wherever the CPU's rays from points a few thousandths
/// of a cell around that agree (a ray along an edge meets either side of
/// it). The suns with wrong hits, and how many.
fn sun_rays_against_cpu(
    gpu: &Gpu,
    planet: &Planet,
    view: &View,
    suns: &[(&str, DVec3)],
) -> Vec<(String, usize)> {
    use rayon::prelude::*;
    let grid = planet.grid();
    let up = grid.up(view.eye);
    let mut world = ray_world(gpu, planet);
    let appearance = helio_pass_voxel_planet::engine::TerrainAppearance {
        detail: [0.3, 0.4, 0.08, 0.0],
        ..Default::default()
    };
    world.chunks.set_appearance(VolumeId(0), &appearance, &[]);
    world.chunks.set_sun_angular_radius(0.0);
    let hits = world.settle(gpu, planet, view);
    let low = 10f64.to_radians();
    let view_proj = view.view_proj(planet);
    let [w, h] = view.size;
    let mut failed = Vec::new();
    for &(name, toward) in suns {
        let toward = (toward.normalize() * low.cos() + up * low.sin()).normalize();
        let ties = std::sync::atomic::AtomicUsize::new(0);
        // Every second pixel each way.
        let samples: Vec<_> = (0..(w / 2) * (h / 2))
            .into_par_iter()
            .filter_map(|n| {
                let (x, y) = ((n % (w / 2)) * 2, (n / (w / 2)) * 2);
                let n = y * w + x;
                let hit = hits[n as usize]?;
                let code = hit.entered?;
                let size = grid.voxel_size() * f64::from(1u32 << hit.level);
                if size < 3.0 * hit.distance * view.pixel_angle() {
                    return None;
                }
                let p = view.eye + view.pixel_dir(view_proj, x, y) * hit.distance;
                let c = hit.cell;
                let q = grid.face_coords(c.face, p)?;
                let axis = (code >> 1) as usize;
                // A cell's axis there (the GPU offsets a ray along it).
                let unit = |a: usize| {
                    let mut b = q;
                    b[a] += 1e-3;
                    (grid.position(c.face, b) - grid.position(c.face, q)) * 1e3
                };
                // Entered stepping up an axis: through its low side.
                let normal = unit(axis).normalize() * if code & 1 == 1 { -1.0 } else { 1.0 };
                let facing = normal.dot(toward) > 0.0;
                let lit_from = |o: DVec3| facing && planet.raycast(o, toward, 60.0).is_none();
                let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                    (p - view.eye).as_vec3().to_array(),
                    0.0,
                ));
                let o = p + normal * off;
                let cpu = lit_from(o);
                let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
                let (u1, u2) = (unit(t1).normalize(), unit(t2).normalize());
                let tie = [u1, -u1, u2, -u2, normal * 0.5, -normal * 0.5]
                    .iter()
                    .any(|&v| lit_from(o + v * (0.004 * size)) != cpu);
                if tie {
                    ties.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
                Some((x, y, hit, p, normal, facing, cpu))
            })
            .collect();
        let rays: Vec<SceneRay> = samples
            .iter()
            .map(|&(_, _, _, p, normal, _, _)| {
                let mut r = leaving(view.eye, p, normal, toward, 0.0);
                r.t_max = 60.0;
                r
            })
            .collect();
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        let gpu_hits = common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            view.eye,
            &rays,
            Some(&rows),
            0,
        )
        .0;
        let checked: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(k, &(x, y, hit, _, _, facing, cpu))| {
                (x, y, hit, cpu, facing && gpu_hits[k].t <= 0.0)
            })
            .collect();
        let wrong: Vec<_> = checked.iter().filter(|c| c.3 != c.4).collect();
        let dark = wrong.iter().filter(|c| c.3).count();
        eprintln!(
            "sun {name}: {} hits checked ({} ties left out), {} lit; {} wrong ({dark} dark where the CPU's ray sees the sun)",
            checked.len(),
            ties.into_inner(),
            checked.iter().filter(|c| c.3).count(),
            wrong.len()
        );
        for &&(x, y, hit, cpu, _) in wrong.iter().take(12) {
            eprintln!(
                "  ({x}, {y}): level {} cell {:?} entered {:?} at {:.3} m; cpu lit {cpu}",
                hit.level, hit.cell, hit.entered, hit.distance
            );
        }
        assert!(checked.len() > 10_000, "{} hits checked", checked.len());
        if !wrong.is_empty() {
            failed.push((name.to_string(), wrong.len()));
        }
    }
    failed
}

/// Sun rays from drawn hits against CPU rays, on the desert's stepped
/// ground under low suns (`sun_rays_against_cpu`): along the face's cell
/// rows (the walls of every step and every chunk side parallel to them), a
/// fraction of a degree off them, and across them.
#[test]
fn sun_rays_from_steps_match_cpu_rays() {
    let Some(gpu) = gpu() else { return };
    let (planet, eye, row_i, row_j) = desert_steps();
    let up = planet.grid().up(eye);
    let view = View::new(
        eye,
        (row_i * 0.8 + row_j * 0.6 - up * 0.6).normalize().as_vec3(),
        [640, 360],
    );
    let off = 0.3f64.to_radians();
    let suns = [
        ("along i", row_i),
        ("along j", -row_j),
        ("0.3 degrees off i", row_i * off.cos() + row_j * off.sin()),
        ("across", row_i - row_j * 0.7),
    ];
    let failed = sun_rays_against_cpu(gpu, &planet, &view, &suns);
    assert!(failed.is_empty(), "sun rays off the CPU's: {failed:?}");
}

/// As `sun_rays_from_steps_match_cpu_rays`, over walls on chunk sides: two
/// trenches dug half a metre into the desert, crossing at a chunk's corner
/// (each one's wall on the chunk side beside it), and a block raised on the
/// next chunk corner, seen from 2 m over them looking steeply down (as an
/// editor's camera), with the host's near plane.
#[test]
fn sun_rays_from_walls_on_chunk_sides_match_cpu_rays() {
    let Some(gpu) = gpu() else { return };
    let (mut planet, eye, row_i, row_j) = desert_steps();
    let (cell, _) = planet.grid().locate(eye);
    let face = cell.face;
    let (i0, j0) = (
        f64::from((cell.i >> 6) * 64 + 64),
        f64::from((cell.j >> 6) * 64 + 64),
    );
    let ground = |planet: &Planet, i: f64, j: f64| {
        planet.surface_point(planet.grid().direction(face, i, j), 0.0)
    };
    let corner = ground(&planet, i0, j0);
    let up = planet.grid().up(corner);
    // Cube brushes are squares of the face's cells: one 0.3 m in radius
    // centred 3 cells past a chunk side spans the 6 cells from it.
    let mut boxes = Vec::new();
    for n in -5..6 {
        let n = f64::from(n) * 6.0;
        boxes.push((i0 + 3.0, j0 + n, BrushOp::Remove));
        boxes.push((i0 + n, j0 + 3.0, BrushOp::Remove));
    }
    // 8 cells square over the chunk corner 64 cells along i.
    boxes.push((i0 + 64.0, j0, BrushOp::Add));
    for &(i, j, op) in &boxes {
        let at = ground(&planet, i, j);
        let up = planet.grid().up(at);
        let add = op == BrushOp::Add;
        planet
            .apply(Brush {
                center: (at + up * if add { 0.1 } else { 0.25 }).to_array(),
                radius: if add { 0.4 } else { 0.3 },
                shape: BrushShape::Cube,
                op,
                material: if add { material::BRICK } else { 0 },
                height: if add { 0.3 } else { 0.5 },
            })
            .unwrap();
    }
    let eye = corner + up * 2.0 - row_i * 1.2 - row_j * 1.6;
    let forward = (corner + row_i * 0.6 - eye).normalize().as_vec3();
    let near = (planet
        .eye_clearance(eye, helio_voxel_world::eye::Made::Wait)
        .metres
        * 0.25)
        .clamp(0.05, 50_000.0) as f32;
    // The hits themselves first: the CPU's cells.
    matches_exactly(
        gpu,
        &planet,
        View {
            near,
            ..View::new(eye, forward, [640, 360])
        },
        20_000,
    );
    let view = View {
        near,
        ..View::new(eye, forward, [640, 360])
    };
    let off = 0.3f64.to_radians();
    let suns = [
        ("along i", row_i),
        ("along j", -row_j),
        ("0.3 degrees off j", -row_j * off.cos() + row_i * off.sin()),
        ("across", row_i - row_j * 0.7),
        ("diagonal", row_i + row_j),
    ];
    let failed = sun_rays_against_cpu(gpu, &planet, &view, &suns);
    assert!(failed.is_empty(), "sun rays off the CPU's: {failed:?}");
}

// ---- Ray streams (`chunks::rays`) ----

use helio_frame_api::rays::stream::{
    unpack_radiance, unpack_unit, RayClass, SceneHit, SceneRay, SceneSurface,
};

/// A world drawn for ray streams: its ray kernels compiled.
fn ray_world(gpu: &Gpu, planet: &Planet) -> World {
    ray_world_with(gpu, planet, TEST_CAPACITY)
}

/// [`ray_world`] of `capacity` (a counting build's: `Capacity::counters`).
fn ray_world_with(gpu: &Gpu, planet: &Planet, capacity: Capacity) -> World {
    let mut world = World::with_capacity(gpu, planet, capacity);
    world
        .chunks
        .want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    world
        .chunks
        .wait_for_pipelines()
        .expect("the ray kernels compile");
    world
}

/// The terrain's hit in row `hit`, if any: its distance and whether it is
/// from inside.
fn terrain_hit(hit: &SceneHit) -> Option<(f64, bool)> {
    (hit.t > 0.0 && hit.tracer().0 == common::VOXEL_TRACER)
        .then(|| (f64::from(hit.t), hit.inside()))
}

/// Whether a CPU hit `distance` along `dir` from `origin` lies in view near
/// the eye, where level 0 is drawn.
fn near_in_view(view: &View, planet: &Planet, origin: DVec3, dir: DVec3, distance: f64) -> bool {
    let at = origin + dir * distance;
    let clip = view.view_proj(planet) * (at - view.eye).as_vec3().extend(1.0);
    let ndc = clip.truncate() / clip.w;
    let near = 0.7 * planet.grid().voxel_size() / view.pixel_angle();
    clip.w > 0.0 && ndc.x.abs() <= 0.95 && ndc.y.abs() <= 0.95 && (at - view.eye).length() <= near
}

/// What a terrain surface written for a CPU hit gets wrong against the
/// world's appearance: its face (against the CPU's normal), its lit normal
/// (not on the face's side), base colour (outside the material's patch
/// colours), metalness, roughness, the share it lets through, emission.
fn surface_errors(
    s: &SceneSurface,
    appearance: &helio_pass_voxel_planet::engine::TerrainAppearance,
    material: u32,
    normal: DVec3,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let face = DVec3::from_array(unpack_unit(s.face).map(f64::from));
    let lit = DVec3::from_array(unpack_unit(s.normal).map(f64::from));
    if face.dot(normal) < 0.99 {
        out.push("face");
    }
    if lit.dot(face) <= 0.0 {
        out.push("shading normal");
    }
    let m = &appearance.materials[material as usize];
    let linear = |c: f32| f64::from(c.clamp(0.0, 1.0)).powf(2.2);
    let base = s.base_color();
    for c in 0..3 {
        let (lo, hi) = match m.patches {
            Some(p) => (
                (0..3).map(|k| linear(p[k][c])).fold(f64::MAX, f64::min),
                (0..3).map(|k| linear(p[k][c])).fold(f64::MIN, f64::max),
            ),
            None => (linear(m.colour[c]), linear(m.colour[c])),
        };
        let got = f64::from(base[c]);
        if got < lo - 2.0 / 255.0 || got > hi + 2.0 / 255.0 {
            out.push("base colour");
            break;
        }
    }
    if base[3] != 0.0 {
        out.push("metallic");
    }
    let roughness = f64::from(m.colour[3].clamp(0.04, 1.0));
    if (f64::from(s.roughness()) - roughness).abs() > 1.0 / 255.0 {
        out.push("roughness");
    }
    // The share let through from behind, tinted by its colour (the frame's
    // two-sided surface: `SURFACE_FLAG_TWO_SIDED`).
    let share = m.transmission.clamp(0.0, helio_mats::TRANSMISSION_MAX);
    let through = s.transmission();
    if (0..3).any(|c| (through[c] - base[c] * share).abs() > 1.0 / 255.0 + base[c] * share / 256.0)
    {
        out.push("transmission");
    }
    let emitted = unpack_radiance(s.emissive);
    for c in 0..3 {
        let want = base[c] * m.emission;
        if (emitted[c] - want).abs() > want / 64.0 + 2.0 / 255.0 * m.emission + 1e-6 {
            out.push("emission");
            break;
        }
    }
    out
}

/// Random unit vectors.
fn units(seed: u64) -> impl FnMut() -> DVec3 {
    let mut next = xorshift(seed);
    move || loop {
        let v =
            DVec3::new(next() as f64, next() as f64, next() as f64) / u64::MAX as f64 * 2.0 - 1.0;
        if v.length_squared() > 1e-4 && v.length_squared() <= 1.0 {
            return v.normalize();
        }
    }
}

/// A brick ball raised beside the eye on the ground; the planet, eye,
/// view, up.
fn ball_ground() -> (Planet, DVec3, View, DVec3, DVec3) {
    let mut planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 4, 0.37, 0.61);
    let ground = planet.surface_point(dir, 0.0);
    let up = planet.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    planet
        .apply(Brush {
            center: (ground + fwd * 2.0 + up * 0.8).to_array(),
            radius: 1.0,
            shape: BrushShape::Sphere,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    let eye = ground + up * 3.0 - fwd * 4.0 + side * 1.5;
    let view = View::new(
        eye,
        ((ground + fwd * 2.5) - eye).normalize().as_vec3(),
        [320, 180],
    );
    (planet, eye, view, up, ground)
}

/// The contract's offset on a coarse cell: on a plane of 1 m voxels (no
/// exact levels), seen from 400 m up (the ground 1-10 km off, its cells 8 m
/// and more), where a thousandth of a cell (`ON_FACE`) is wider than the
/// offset a ray of no width is started off a surface
/// (`scene_surface_offset(p, 0)`, 2 mm and a few ulps of `p`). From where a
/// camera ray of no width meets such a cell's face, a nearest ray of no
/// width started that offset off the face walks both ways: out over it, it
/// is not a hit from inside; back toward it, it meets the face that far on
/// (within half the offset: past the walk's rounding, short of a start
/// inside). One started on the face itself is a hit from inside at once
/// whichever way it goes (into the face or out over it), including across
/// chunk-side boundaries into air or adjacent chunks.
#[test]
fn a_ray_the_contract_s_offset_off_a_coarse_face_walks() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        shape: Shape::InfinitePlane,
        voxel_size_m: 1.0,
        ..Default::default()
    })
    .unwrap();
    let eye = planet.surface_point(DVec3::new(31.0, 0.0, -17.0), 400.0);
    let up = planet.grid().up(eye);
    let fwd = up.cross(up.any_orthonormal_vector());
    let view = View::new(eye, (fwd - up * 0.2).normalize().as_vec3(), [160, 90]);
    let mut world = ray_world(gpu, &planet);
    let picks = world.settle(gpu, &planet, &view);
    let frame = eye + DVec3::new(0.75, -0.5, 1.25);
    // The contract's offset of a ray of no width (`scene_surface_offset`).
    let offset = |p: DVec3| {
        let f = p - frame;
        0.002 + 4e-6 * f.x.abs().max(f.y.abs()).max(f.z.abs())
    };
    let view_proj = view.view_proj(&planet);
    let mut dirs = Vec::new();
    for y in 0..view.size[1] {
        for x in 0..view.size[0] {
            if let Some(pick) = picks[(y * view.size[0] + x) as usize] {
                let cell = planet.grid().voxel_size() * f64::from(1u32 << pick.level);
                dirs.push((view.pixel_dir(view_proj, x, y), cell));
            }
        }
    }
    let camera: Vec<SceneRay> = dirs
        .iter()
        .map(|&(d, _)| common::scene_ray(frame, eye, d, 1e30, 0.0))
        .collect();
    let (hits, _surfaces) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &camera,
        None,
        0,
    );
    // The faces met on cells where the offset is under a thousandth of the
    // cell, within 8 km (the volume's side 8.9 km off along x: an origin on
    // or past it is outside the volume, `enter_volume`): the case this
    // tests. Each face's rays go at the same row of
    // their own streams (the camera's again among them), so a level fading
    // in or out (`fade_dither`, by the row) draws the same cells for all.
    let wide: Vec<DVec3> = dirs
        .iter()
        .enumerate()
        .filter(|&(k, &(d, cell))| {
            terrain_hit(&hits[k]).is_some_and(|(t, inside)| {
                !inside && t < 8_000.0 && offset(eye + d * t) < cell / 1024.0
            })
        })
        .map(|(_, &(d, _))| d)
        .collect();
    let trace = |rays: Vec<SceneRay>| {
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, frame, &rays, None, 0)
    };
    let (seen, surfaces) = trace(
        wide.iter()
            .map(|&d| common::scene_ray(frame, eye, d, 1e30, 0.0))
            .collect(),
    );
    // The face again as a ray from a metre over it finds it: a walk meets
    // the cells of the level drawn where it starts, and every ray below
    // starts there (the camera's, from far off, met the level drawn along
    // its way).
    let camera: Vec<(DVec3, DVec3)> = wide
        .iter()
        .enumerate()
        .map(|(k, &d)| {
            let t = terrain_hit(&seen[k]).map_or(0.0, |h| h.0);
            let n = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
            (eye + d * t + n, n)
        })
        .collect();
    let (over, _) = trace(
        camera
            .iter()
            .map(|&(from, n)| common::scene_ray(frame, from, -n, 2.0, 0.0))
            .collect(),
    );
    // Kept where it is the face the camera's ray met (a metre on: the same
    // level's cells there); every row kept, those without a face too, so a
    // face's rays keep its row.
    let faces: Vec<Option<(DVec3, DVec3)>> = camera
        .iter()
        .enumerate()
        .map(|(k, &(from, n))| {
            terrain_hit(&over[k])
                .filter(|&(t, inside)| !inside && (t - 1.0).abs() < 1e-3)
                .map(|(t, _)| (from - n * t, n))
        })
        .collect();
    let kind = |off: bool, sign: f64| {
        trace(
            faces
                .iter()
                .zip(&camera)
                .map(|(face, &over)| {
                    let (at, n) = face.unwrap_or(over);
                    let from = if off { at + n * offset(at) } else { at };
                    common::scene_ray(frame, from, n * sign, 1e30, 0.0)
                })
                .collect(),
        )
        .0
    };
    let (off_out, off_back, on_out, on_back) = (
        kind(true, 1.0),
        kind(true, -1.0),
        kind(false, 1.0),
        kind(false, -1.0),
    );
    let (mut out_inside, mut back_wrong, mut on_not_inside, mut on_out_walked) = (0, 0, 0, 0);
    let mut found = 0;
    for (k, face) in faces.iter().enumerate() {
        let Some((at, _)) = *face else { continue };
        found += 1;
        out_inside += usize::from(terrain_hit(&off_out[k]).is_some_and(|(_, inside)| inside));
        let off = offset(at);
        back_wrong += usize::from(
            !terrain_hit(&off_back[k])
                .is_some_and(|(t, inside)| !inside && (t - off).abs() <= 0.5 * off),
        );
        let inside_at_once =
            |h: &SceneHit| terrain_hit(h).is_some_and(|(t, inside)| inside && t < 1e-5);
        on_not_inside += usize::from(!inside_at_once(&on_back[k]));
        on_out_walked += usize::from(!inside_at_once(&on_out[k]));
    }
    eprintln!(
        "{found} faces on cells over 1024 offsets wide: off them, out and inside {out_inside}, back and wrong {back_wrong}; on them, into the face not inside {on_not_inside}, out over it walked {on_out_walked}"
    );
    assert!(found >= 64, "{found} faces on coarse cells");
    assert_eq!(
        out_inside, 0,
        "rays started the offset off a face start inside"
    );
    assert_eq!(back_wrong, 0, "rays started the offset off a face miss it");
    assert_eq!(
        on_not_inside, 0,
        "rays started on a face are not hits from inside"
    );
    assert_eq!(
        on_out_walked, 0,
        "rays started on a face walked out instead of starting inside"
    );
}

/// The terrain traces ray streams from anywhere on an Earth (6371 km, 10 cm
/// voxels): from GI's finest probes about the eye (open air; in the ground:
/// a hit from inside at once), from hits on the ground and on a glowing,
/// translucent brick ball, from points hundreds of metres off, and from far
/// over the ground (outside the volume, entering it). Every ray whose CPU
/// hit is in view near the eye (level 0 drawn there) hits at the CPU's
/// distance and face, its surface the cell's material as the world's
/// appearance gives it; the far ones at the drawn level's cells. A ray ends
/// at its length, a nearer hit already in its row stays and a farther one
/// is replaced, and rows past the header's count are left untouched. The
/// rays are relative to a frame origin off the eye (as Helio's snapped
/// origin is).
#[test]
fn terrain_traces_stream_rays() {
    let Some(gpu) = gpu() else { return };
    let (planet, eye, view, up, ground) = ball_ground();
    // The ball glows and lets light through: its surfaces carry both.
    let mut appearance = planet.field().appearance();
    appearance.materials[material::BRICK as usize].emission = 3.0;
    appearance.materials[material::BRICK as usize].transmission = 0.4;
    let mut world = ray_world(gpu, &planet);
    world.chunks.set_appearance(VolumeId(0), &appearance, &[]);
    world.settle(gpu, &planet, &view);
    // Helio's frame origin is snapped near the eye, not at it.
    let frame = eye + DVec3::new(3.75, -1.5, 2.25);
    let mut unit = units(0x2545_f491_4f6c_dd1d);
    let voxel = planet.grid().voxel_size();

    // 1. From the finest probes' places: open air and rock.
    let mut origins = Vec::new();
    for z in 8..16 {
        for y in 8..16 {
            for x in 8..16 {
                origins.push(probe_place(eye, 0, glam::I64Vec3::new(x, y, z)));
            }
        }
    }
    let rays: Vec<(DVec3, DVec3)> = origins
        .iter()
        .flat_map(|&o| std::iter::repeat_n(o, 64))
        .map(|o| (o, unit()))
        .collect();
    let stream: Vec<SceneRay> = rays
        .iter()
        .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.0))
        .collect();
    let (hits, surfaces) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    // The same rays as runs of a probe's 64 (`Stream::run`: each origin
    // placed once) hit and shade the same, bit for bit (a settled world
    // fades no level, so no dither tells a run's start from a ray's).
    let runs = common::trace_stream_in_runs(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
        64,
    );
    let differ = (0..rays.len())
        .filter(|&k| runs.0[k] != hits[k] || runs.1[k] != surfaces[k])
        .count();
    assert_eq!(differ, 0, "{differ} rays differ traced in runs");
    let (mut compared, mut wrong, mut rock, mut rock_wrong, mut surface_wrong) = (0, 0, 0, 0, 0);
    let mut balls = 0;
    // The CPU hits near the eye: ray, origin, direction, hit.
    let mut near_hits = Vec::new();
    for (k, &(o, d)) in rays.iter().enumerate() {
        let got = terrain_hit(&hits[k]);
        if planet.solid(planet.grid().locate(o).0) {
            rock += 1;
            let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
            if !got.is_some_and(|(t, inside)| inside && t < 1e-5) || face.dot(-d) < 0.99 {
                rock_wrong += 1;
            }
            continue;
        }
        let Some(cpu) = planet.raycast(o, d, 60.0) else {
            continue;
        };
        if !near_in_view(&view, &planet, o, d, cpu.distance) {
            continue;
        }
        compared += 1;
        let exact = got.is_some_and(|(t, inside)| {
            !inside && (t - cpu.distance).abs() <= 2e-3 + cpu.distance * 1e-5
        });
        if !exact {
            wrong += 1;
            if wrong < 8 {
                eprintln!(
                    "ray {k}: traced {:?}, cpu {} n {}",
                    hits[k], cpu.distance, cpu.normal
                );
            }
            continue;
        }
        let m = planet.material(cpu.cell);
        balls += usize::from(m == material::BRICK);
        let errors = surface_errors(&surfaces[k], &appearance, m, cpu.normal);
        if !errors.is_empty() {
            surface_wrong += 1;
            if surface_wrong < 8 {
                eprintln!(
                    "ray {k}: surface {:?} of material {m}: {errors:?}",
                    surfaces[k]
                );
            }
        }
        near_hits.push((o, d, cpu));
    }
    eprintln!(
        "probe rays: compared {compared}, wrong {wrong}, surfaces wrong {surface_wrong}, \
         ball {balls}; rock {rock}, wrong {rock_wrong}"
    );
    assert!(
        rock > 50 && rock_wrong == 0,
        "{rock} in rock, {rock_wrong} wrong"
    );
    assert!(
        compared > 1500 && wrong * 100 <= compared,
        "{wrong} of {compared}"
    );
    assert!(balls > 100, "{balls} hits on the ball");
    assert!(
        surface_wrong * 100 <= compared,
        "{surface_wrong} surfaces of {compared}"
    );

    // 2. From those hits (a twentieth of a cell off the face) out over it,
    // with a footprint (the lit normal at it).
    let surface_rays: Vec<(DVec3, DVec3)> = near_hits
        .iter()
        .map(|&(o, d, cpu)| {
            let from = o + d * cpu.distance + cpu.normal * (0.05 * voxel);
            let out = unit();
            (from, if out.dot(cpu.normal) < 0.0 { -out } else { out })
        })
        .collect();
    let stream: Vec<SceneRay> = surface_rays
        .iter()
        .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.01))
        .collect();
    let (hits, surfaces) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let (mut compared, mut wrong, mut inside, mut surface_wrong) = (0, 0, 0, 0);
    for (k, &(o, d)) in surface_rays.iter().enumerate() {
        inside += usize::from(terrain_hit(&hits[k]).is_some_and(|h| h.1));
        let Some(cpu) = planet.raycast(o, d, 60.0) else {
            continue;
        };
        if !near_in_view(&view, &planet, o, d, cpu.distance) {
            continue;
        }
        compared += 1;
        let exact = terrain_hit(&hits[k])
            .is_some_and(|(t, _)| (t - cpu.distance).abs() <= 2e-3 + cpu.distance * 1e-5);
        if !exact {
            wrong += 1;
            continue;
        }
        let errors = surface_errors(
            &surfaces[k],
            &appearance,
            planet.material(cpu.cell),
            cpu.normal,
        );
        surface_wrong += usize::from(!errors.is_empty());
    }
    eprintln!(
        "surface rays: {} rays, compared {compared}, wrong {wrong}, surfaces wrong \
         {surface_wrong}, inside {inside}",
        surface_rays.len()
    );
    // A start over a face can lie on the side of a step beside it
    // (`ON_FACE`): in that cell, a few in a thousand.
    assert!(
        inside * 100 <= surface_rays.len(),
        "{inside} rays from over a face start in rock"
    );
    // From exactly on those faces (no offset: the consumer's to give), out
    // and in: in the cell at once, whichever way they go; but a cell that
    // lets light through (the ball's, a thin two-sided surface) is passed,
    // the ray starting where it leaves it: in, it meets the ball's next cell
    // about a cell on; out, what the world shows past the face.
    let faces: Vec<(DVec3, DVec3, bool)> = near_hits
        .iter()
        .step_by(4)
        .map(|&(o, d, cpu)| {
            (
                o + d * cpu.distance,
                cpu.normal,
                planet.material(cpu.cell) == material::BRICK,
            )
        })
        .collect();
    let on_face: Vec<SceneRay> = faces
        .iter()
        .flat_map(|&(at, n, _)| {
            [
                common::scene_ray(frame, at, n, 1e30, 0.0),
                common::scene_ray(frame, at, -n, 1e30, 0.0),
            ]
        })
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &on_face,
        None,
        0,
    );
    let (mut opaque, mut not_inside, mut through, mut through_wrong) = (0, 0, 0, 0);
    for (k, &(at, n, passes)) in faces.iter().enumerate() {
        for (j, dir) in [n, -n].into_iter().enumerate() {
            let got = terrain_hit(&hits[2 * k + j]);
            if !passes {
                opaque += 1;
                not_inside += usize::from(!got.is_some_and(|(t, inside)| inside && t < 1e-5));
                continue;
            }
            through += 1;
            // Past the cell: in, through its far side (a cell on); out, off
            // the face itself.
            let past = if j == 1 { voxel } else { 0.0 };
            let start = at + dir * (past + 0.02 * voxel);
            // A solid cell past it is met where the ray leaves the first.
            let cpu = if planet.solid(planet.grid().locate(start).0) {
                Some(past)
            } else {
                planet
                    .raycast(start, dir, 60.0)
                    .map(|c| past + 0.02 * voxel + c.distance)
            };
            let ok = match (got, cpu) {
                (Some((t, inside)), Some(want)) => !inside && (t - want).abs() <= 0.1 * voxel,
                // Nothing within the CPU's 60 m: none, or a hit past them.
                (got, None) => got.is_none_or(|(t, inside)| !inside && t > 60.0),
                _ => false,
            };
            if !ok {
                through_wrong += 1;
                if through_wrong < 8 {
                    eprintln!("through ray {k}.{j}: traced {got:?}, cpu {cpu:?}");
                }
            }
        }
    }
    eprintln!(
        "rays from on faces: {opaque} on opaque cells, {not_inside} not inside; {through} on cells that let light through, {through_wrong} wrong"
    );
    assert!(
        not_inside * 100 <= opaque,
        "{not_inside} of {opaque} on faces"
    );
    assert!(
        through > 20 && through_wrong * 100 <= through,
        "{through_wrong} of {through} through cells that let light through"
    );
    assert!(
        compared > 200 && wrong * 50 <= compared,
        "{wrong} of {compared}"
    );
    assert!(
        surface_wrong * 50 <= compared,
        "{surface_wrong} surfaces of {compared}"
    );

    // 3. From 100 to 300 m off, 2 to 20 m over the ground there, down at
    // it: at the drawn level's cells (coarser out there).
    let mut far_rays = Vec::new();
    while far_rays.len() < 400 {
        let a = unit();
        let across = (a - up * a.dot(up)).normalize_or_zero();
        if across == DVec3::ZERO {
            continue;
        }
        let r = 100.0 + 200.0 * (unit().x * 0.5 + 0.5);
        let under = planet.surface_point(eye + across * r, 0.0);
        let at = under + planet.grid().up(under) * (2.0 + 18.0 * (unit().y * 0.5 + 0.5));
        let d = unit();
        if d.dot(planet.grid().up(at)) > -0.3 || planet.solid(planet.grid().locate(at).0) {
            continue;
        }
        far_rays.push((at, d));
    }
    let stream: Vec<SceneRay> = far_rays
        .iter()
        .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.0))
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let (mut compared, mut wrong) = (0, 0);
    for (k, &(o, d)) in far_rays.iter().enumerate() {
        let Some(cpu) = planet.raycast(o, d, 200.0) else {
            continue;
        };
        compared += 1;
        let level = world
            .chunks
            .chunk_at(hits[k].b)
            .map_or(0, |(key, _)| key.level);
        let cell = voxel * f64::from(1u32 << level);
        let close = terrain_hit(&hits[k]).is_some_and(|(t, inside)| {
            !inside && (t - cpu.distance).abs() <= 3.0 * cell / d.dot(cpu.normal).abs().max(0.25)
        });
        if !close {
            wrong += 1;
            if wrong < 8 {
                // The drawn chunks over its start's column (level, layer).
                let (c, _) = planet.grid().locate(o);
                let drawn: Vec<(u32, i32)> = world
                    .chunks
                    .chunks_over(VolumeId(0), c.face, c.i, c.j)
                    .into_iter()
                    .filter(|n| n.2)
                    .map(|n| (n.0.level, n.0.cz))
                    .collect();
                eprintln!(
                    "far ray {k}: traced {:?} (level {level}), cpu {} at layer {} from layer {}; drawn over it {drawn:?}",
                    hits[k], cpu.distance, cpu.cell.k, c.k
                );
            }
        }
    }
    eprintln!("far rays: compared {compared}, wrong {wrong}");
    assert!(
        compared > 300 && wrong * 20 <= compared,
        "{wrong} of {compared}"
    );

    // 4. From 25 km over the ground about the eye (outside the volume):
    // down onto the ground (drawn at level 0 there), up into nothing.
    let mut high = Vec::new();
    for _ in 0..64 {
        let a = unit();
        let p = planet.surface_point(ground + (a - up * a.dot(up)) * 3.0, 0.0);
        high.push((p, planet.surface_point(p, 25_000.0)));
    }
    let stream: Vec<SceneRay> = high
        .iter()
        .flat_map(|&(p, o)| {
            let down = (p - o).normalize();
            [
                common::scene_ray(frame, o, down, 1e30, 0.0),
                common::scene_ray(frame, o, -down, 1e30, 0.0),
            ]
        })
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let mut high_wrong = 0;
    for (k, &(p, o)) in high.iter().enumerate() {
        let down = terrain_hit(&hits[2 * k]);
        let expected = (p - o).length();
        if !down.is_some_and(|(t, inside)| !inside && (t - expected).abs() <= 0.02)
            || hits[2 * k + 1].t != 0.0
        {
            high_wrong += 1;
            eprintln!(
                "high ray {k}: traced {:?} / {:?}, ground at {expected}",
                hits[2 * k],
                hits[2 * k + 1]
            );
        }
    }
    assert_eq!(high_wrong, 0, "rays from outside the volume");

    // 5. Lengths, rows already holding hits and rows past the count, on
    // probe rays that hit near the eye.
    let picked: Vec<_> = near_hits.iter().take(512).collect();
    let mut stream = Vec::new();
    let mut before = Vec::new();
    for (n, &&(o, d, cpu)) in picked.iter().enumerate() {
        let t = cpu.distance as f32;
        // Short of the hit, past it; a nearer hit there, a farther one.
        let (t_max, row) = match n % 4 {
            0 => (0.5 * t, SceneHit::default()),
            1 => (1.5 * t, SceneHit::default()),
            2 => (
                1e30,
                SceneHit {
                    t: 0.5 * t,
                    a: 15 << 28,
                    b: 7,
                    c: 9,
                },
            ),
            _ => (
                1e30,
                SceneHit {
                    t: 2.0 * t,
                    a: 15 << 28,
                    b: 7,
                    c: 9,
                },
            ),
        };
        stream.push(common::scene_ray(frame, o, d, t_max, 0.0));
        before.push(row);
    }
    // Rows past the header's count: untouched.
    let past = 64;
    for _ in 0..past {
        stream.push(common::scene_ray(frame, eye, -up, 1e30, 0.0));
        before.push(SceneHit {
            t: 7.0,
            a: 0x1234_5678,
            b: 1,
            c: 2,
        });
    }
    let (hits, surfaces) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        Some(&before),
        past,
    );
    let mut kept_wrong = 0;
    for (n, &&(_, _, cpu)) in picked.iter().enumerate() {
        let h = &hits[n];
        let ok = match n % 4 {
            0 => h.t == 0.0,
            1 | 3 => terrain_hit(h)
                .is_some_and(|(t, _)| (t - cpu.distance).abs() <= 2e-3 + cpu.distance * 1e-5),
            _ => *h == before[n],
        };
        kept_wrong += usize::from(!ok);
    }
    let n = picked.len();
    let past_touched = (n..n + past)
        .filter(|&k| hits[k] != before[k] || surfaces[k] != SceneSurface::default())
        .count();
    eprintln!(
        "lengths and rows: {kept_wrong} of {n} wrong, {past_touched} rows past the count touched"
    );
    assert!(n > 400 && kept_wrong * 100 <= n, "{kept_wrong} of {n}");
    assert_eq!(past_touched, 0);
}

/// A cell that lets light through is passed by a ray that starts in it at
/// coarse levels too, whose cells bend visibly within a chunk (a smooth
/// 3 km world, from 0.4 m cells on). From just
/// inside the top cells the tracer drew there, rays go up and down: on
/// opaque ground they are in their cell at once; when every material lets
/// light through, up they leave the cell for the sky (as the CPU finds it
/// from there: nothing), down they meet the cell under it, about a cell on.
#[test]
fn rays_pass_coarse_cells_that_let_light_through() {
    let Some(gpu) = gpu() else { return };
    let recipe = PlanetRecipe {
        radius_m: 3_000.0,
        // Smooth: a 3 km world's Earth heights are mountains its size.
        terrain: TerrainLayers::flat().source(7),
        ..Default::default()
    };
    let planet = Planet::new(recipe).unwrap();
    // 0.4 m cells: a chunk of them bends by a twentieth of one.
    let coarse = 2;
    let ground = planet.surface_point(DVec3::new(0.3, 0.9, 0.2).normalize(), 0.0);
    let up = planet.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let eye = ground + up * 6.0;
    // Looking down: a small view to resolve, the spots about it drawn at
    // the coarse levels (out of view).
    let view = View::new(eye, (side * 0.2 - up).normalize().as_vec3(), [256, 144]);
    let mut world = ray_world(gpu, &planet);
    world.settle(gpu, &planet, &view);
    let frame = eye + DVec3::new(0.75, -0.5, 0.25);
    let voxel = planet.grid().voxel_size();

    // The drawn top cells about the eye: a probe ray down onto each spot.
    // Rings 20 to 320 m out: the farther, the coarser the drawn cells.
    let mut spots = Vec::new();
    for ring in 0..5 {
        let r = 20.0 * f64::from(1u32 << ring);
        for k in 0..48 {
            let (s, c) = (f64::from(k) * std::f64::consts::TAU / 48.0).sin_cos();
            let over = planet.surface_point(ground + (side * c + up.cross(side) * s) * r, 0.0);
            spots.push(over + planet.grid().up(over) * 8.0);
        }
    }
    let probes: Vec<SceneRay> = spots
        .iter()
        .map(|&o| common::scene_ray(frame, o, -planet.grid().up(o), 1e30, 0.0))
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &probes,
        None,
        0,
    );
    // A hundredth of the drawn cell into it: (origin, its up, cell size).
    let mut starts = Vec::new();
    let mut levels = [0usize; 16];
    for (k, &o) in spots.iter().enumerate() {
        let Some((t, inside)) = terrain_hit(&hits[k]) else {
            continue;
        };
        let level = world
            .chunks
            .chunk_at(hits[k].b)
            .map_or(0, |(key, _)| key.level);
        levels[(level as usize).min(15)] += 1;
        if inside || level < coarse {
            continue;
        }
        let cell = voxel * f64::from(1u32 << level);
        let down = -planet.grid().up(o);
        starts.push((o + down * (t + 0.01 * cell), -down, cell));
    }
    eprintln!(
        "{} starts at coarse levels (from {coarse}); spots by drawn level {levels:?}",
        starts.len()
    );
    assert!(
        starts.len() > 50,
        "{} starts at coarse levels",
        starts.len()
    );
    let rays: Vec<SceneRay> = starts
        .iter()
        .flat_map(|&(o, u, _)| {
            [
                common::scene_ray(frame, o, u, 1e30, 0.0),
                common::scene_ray(frame, o, -u, 1e30, 0.0),
            ]
        })
        .collect();

    // Opaque ground: in the cell at once, whichever way.
    let (hits, _) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, frame, &rays, None, 0);
    let not_inside = hits
        .iter()
        .filter(|h| !terrain_hit(h).is_some_and(|(t, inside)| inside && t < 1e-5))
        .count();
    eprintln!("opaque: {not_inside} of {} not inside", rays.len());
    assert!(
        not_inside * 100 <= rays.len(),
        "{not_inside} of {} not inside",
        rays.len()
    );

    // Every material lets light through: past the cell.
    let mut appearance = planet.field().appearance();
    for m in appearance.materials.iter_mut() {
        m.transmission = 0.5;
    }
    world.chunks.set_appearance(VolumeId(0), &appearance, &[]);
    world.settle(gpu, &planet, &view);
    let (hits, _) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, frame, &rays, None, 0);
    let (mut up_wrong, mut down_wrong) = (0, 0);
    for (k, &(o, u, cell)) in starts.iter().enumerate() {
        // Up: the sky past the cell, where the CPU finds nothing either.
        let cpu = planet.raycast(o + u * (2.0 * cell), u, 200.0);
        let up_hit = terrain_hit(&hits[2 * k]);
        if cpu.is_none() && up_hit.is_some() {
            up_wrong += 1;
            if up_wrong < 8 {
                eprintln!("up {k}: traced {up_hit:?} from a cell {cell} m");
            }
        }
        // Down: the cell under it, past this one.
        let down = terrain_hit(&hits[2 * k + 1]);
        if !down.is_some_and(|(t, inside)| !inside && t > 0.005 * cell && t < 3.0 * cell) {
            down_wrong += 1;
            if down_wrong < 8 {
                eprintln!("down {k}: traced {down:?} from a cell {cell} m");
            }
        }
    }
    eprintln!(
        "letting light through: {} starts, up {up_wrong} wrong, down {down_wrong} wrong",
        starts.len()
    );
    assert!(
        up_wrong * 100 <= starts.len(),
        "{up_wrong} of {} up",
        starts.len()
    );
    assert!(
        down_wrong * 100 <= starts.len(),
        "{down_wrong} of {} down",
        starts.len()
    );
}

/// Occlusion streams agree with CPU casts: from hits near the eye (a
/// twentieth of a cell off their face) toward the sun (to 60 m) and toward
/// points of the air within 8 m, a ray is blocked exactly where the CPU's
/// meets solid before its end; rows already blocked stay so.
#[test]
fn terrain_traces_occlusion_streams() {
    let Some(gpu) = gpu() else { return };
    let (planet, eye, view, up, _) = ball_ground();
    let mut world = ray_world(gpu, &planet);
    world.settle(gpu, &planet, &view);
    let frame = eye - DVec3::new(1.25, 0.5, -2.0);
    let side = up.any_orthonormal_vector();
    // A low sun across the ball: its shadow on the ground in view.
    let sun = (up * 0.45 + side * 0.9).normalize();
    let voxel = planet.grid().voxel_size();
    let mut unit = units(0x9e37_79b9_7f4a_7c15);
    // Starts: the ground's and the ball's faces in view near the eye.
    let view_proj = view.view_proj(&planet);
    let mut starts = Vec::new();
    for y in (0..180).step_by(3) {
        for x in (0..320).step_by(3) {
            let d = view.pixel_dir(view_proj, x, y);
            if let Some(cpu) = planet.raycast(eye, d, 15.0) {
                starts.push(eye + d * cpu.distance + cpu.normal * (0.05 * voxel));
            }
        }
    }
    let mut rays = Vec::new();
    for &s in &starts {
        rays.push((s, sun, 60.0));
        // A point of the air within 8 m.
        let target = s + unit() * (1.0 + 7.0 * (unit().x * 0.5 + 0.5));
        if !planet.solid(planet.grid().locate(target).0) {
            let to = target - s;
            rays.push((s, to.normalize(), to.length()));
        }
    }
    let stream: Vec<SceneRay> = rays
        .iter()
        .map(|&(o, d, t)| common::scene_ray(frame, o, d, t as f32, 0.0))
        .collect();
    // Every eighth row arrives blocked (by another tracer).
    let blocked_row = SceneHit {
        t: 1.0,
        a: 0,
        b: 1023 | (1023 << 10) | (1023 << 20),
        c: 0,
    };
    let before: Vec<SceneHit> = (0..rays.len())
        .map(|k| {
            if k % 8 == 7 {
                blocked_row
            } else {
                SceneHit::default()
            }
        })
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Occlusion,
        frame,
        &stream,
        Some(&before),
        0,
    );
    let (mut compared, mut shadowed, mut wrong, mut lost) = (0, 0, 0, 0);
    for (k, &(o, d, t_max)) in rays.iter().enumerate() {
        if k % 8 == 7 {
            lost += usize::from(hits[k] != blocked_row);
            continue;
        }
        let cpu = planet.raycast(o, d, t_max);
        // Past level 0's reach the cut is coarser than the CPU's cells.
        if cpu.is_some_and(|c| !near_in_view(&view, &planet, o, d, c.distance)) {
            continue;
        }
        compared += 1;
        shadowed += usize::from(cpu.is_some());
        let traced_blocked = hits[k].t > 0.0 && hits[k].through() == [0.0; 3];
        let traced_free = hits[k] == SceneHit::default();
        if (cpu.is_some() && !traced_blocked) || (cpu.is_none() && !traced_free) {
            wrong += 1;
            if wrong < 8 {
                eprintln!(
                    "ray {k}: traced {:?}, cpu {:?}",
                    hits[k],
                    cpu.map(|c| c.distance)
                );
            }
        }
    }
    eprintln!(
        "occlusion rays: compared {compared}, shadowed {shadowed}, wrong {wrong}, blocked rows lost {lost}"
    );
    assert!(
        compared > 1500 && shadowed > 200,
        "{compared} compared, {shadowed} shadowed"
    );
    assert!(wrong * 50 <= compared, "{wrong} of {compared}");
    assert_eq!(lost, 0);
}

/// A volume authored in coordinate space 3 answers the rays of every space
/// and of its own, row for row the same, and no ray of another space (the
/// world's, or one with nothing in it), nearest-hit or occlusion: the same
/// place in another space holds nothing of it.
#[test]
fn a_volume_answers_only_rays_of_its_space() {
    use helio_frame_api::rays::stream::{space_of_slot, SPACE_ANY};
    let Some(gpu) = gpu() else { return };
    let (planet, eye, view, _, _) = ball_ground();
    let mut world = ray_world(gpu, &planet);
    let volume = world.chunks.primary().expect("one volume");
    world.chunks.set_space(volume, 3);
    world.settle(gpu, &planet, &view);
    let frame = eye - DVec3::new(1.25, 0.5, -2.0);
    let view_proj = view.view_proj(&planet);
    let mut base = Vec::new();
    for y in (0..180).step_by(6) {
        for x in (0..320).step_by(6) {
            let d = view.pixel_dir(view_proj, x, y);
            if planet.raycast(eye, d, 15.0).is_some() {
                base.push(common::scene_ray(frame, eye, d, 15.0, 0.0));
            }
        }
    }
    assert!(base.len() > 200, "{} rays meet the ground", base.len());
    let in_space =
        |space: u32| -> Vec<SceneRay> { base.iter().map(|r| r.in_space(space)).collect() };
    for class in [RayClass::Nearest, RayClass::Occlusion] {
        let trace = |rays: &[SceneRay]| {
            common::trace_stream(gpu, &world.chunks, class, frame, rays, None, 0).0
        };
        let any = trace(&in_space(SPACE_ANY));
        let own = trace(&in_space(space_of_slot(3)));
        let met = any.iter().filter(|h| h.t > 0.0).count();
        assert!(
            met * 10 >= base.len() * 9,
            "{class:?}: {met} of {}",
            base.len()
        );
        assert_eq!(
            any, own,
            "{class:?}: its own space sees what every space does"
        );
        for other in [space_of_slot(0), space_of_slot(5)] {
            let hits = trace(&in_space(other));
            assert!(
                hits.iter().all(|h| *h == SceneHit::default()),
                "{class:?}: space {other} sees the volume of space 3"
            );
        }
    }
}

/// A plane (one affine frame: rays are placed by its anchor) traces ray
/// streams from about the eye as the CPU casts them.
#[test]
fn a_plane_traces_stream_rays() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        shape: Shape::Plane,
        plane_size_m: 3_000.0,
        ..Default::default()
    })
    .unwrap();
    let eye = planet.surface_point(DVec3::new(12.3, 0.0, -45.6), 1.7);
    let view = View::new(eye, Vec3::new(0.8, -0.35, 0.6), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.settle(gpu, &planet, &view);
    let frame = eye + DVec3::new(-2.5, 0.75, 1.0);
    let mut unit = units(0x51ed_270b_2c1b_3c6d);
    let mut rays = Vec::new();
    while rays.len() < 20_000 {
        let o = eye + unit() * 4.0;
        if !planet.solid(planet.grid().locate(o).0) {
            rays.push((o, unit()));
        }
    }
    let stream: Vec<SceneRay> = rays
        .iter()
        .map(|&(o, d)| common::scene_ray(frame, o, d, 1e30, 0.0))
        .collect();
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let (mut compared, mut wrong) = (0, 0);
    for (k, &(o, d)) in rays.iter().enumerate() {
        let Some(cpu) = planet.raycast(o, d, 60.0) else {
            continue;
        };
        if !near_in_view(&view, &planet, o, d, cpu.distance) {
            continue;
        }
        compared += 1;
        if !terrain_hit(&hits[k]).is_some_and(|(t, inside)| {
            !inside && (t - cpu.distance).abs() <= 2e-3 + cpu.distance * 1e-5
        }) {
            wrong += 1;
        }
    }
    eprintln!("plane rays: compared {compared}, wrong {wrong}");
    assert!(
        compared > 1000 && wrong * 100 <= compared,
        "{wrong} of {compared}"
    );
}

/// A `Full` stream's hit is the G-buffer's texel: every second pixel of a
/// view of the ground and a glowing, translucent brick ball, its hit within
/// 6 m (cells three pixels wide and more: the materials' boundaries are not
/// jittered there), traced as a ray from the eye through the pixel's centre
/// with the pixel's footprint (its width at the origin 0, its spread the
/// step to the next pixel's ray), decodes to the surface the publish wrote
/// there, field by field within the two encodings' precision: base colour,
/// metalness, roughness, reflectance, emission, flags, what it lets
/// through (on the ball's and a block of leaves' two-sided cells, their
/// transmission share of their colour, in the texel as in the hit, not
/// their whole colour), the shading normal. A block of leaves stands
/// beside the ball. The texel's occlusion is the hit's times
/// the screen's sky samples (a hit has none): at most the hit's.
#[test]
fn full_stream_surfaces_are_the_gbuffer_texels() {
    use helio_frame_api::rays::stream::{unpack_radiance, unpack_unit};
    let Some(gpu) = gpu() else { return };
    let (mut planet, eye, view, up, ground) = ball_ground();
    // And a block of leaves beside the ball (thin two-sided foliage).
    let side = up.any_orthonormal_vector();
    planet
        .apply(Brush {
            center: (ground + up.cross(side) * 1.5 - side * 1.6 + up * 0.6).to_array(),
            radius: 0.6,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::LEAVES,
            height: 0.0,
        })
        .unwrap();
    let mut appearance = planet.field().appearance();
    appearance.materials[material::BRICK as usize].emission = 3.0;
    appearance.materials[material::BRICK as usize].transmission = 0.4;
    let mut world = ray_world(gpu, &planet);
    world.chunks.set_appearance(VolumeId(0), &appearance, &[]);
    let hits = world.settle(gpu, &planet, &view);
    let [w, h] = view.size;
    let texture = |format: wgpu::TextureFormat| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gbuffer"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let gbuffer: Vec<wgpu::Texture> = helio_frame_api::gbuffer::TARGET_FORMATS
        .iter()
        .map(|&f| texture(f))
        .collect();
    let views: Vec<wgpu::TextureView> = gbuffer
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let depth = texture(wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let targets: [&wgpu::TextureView; 8] = std::array::from_fn(|i| &views[i]);
    world.chunks.publish_scene(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        targets,
        &depth_view,
        None,
    );
    gpu.queue.submit([encoder.finish()]);
    let albedo = read_rgba8(gpu, &gbuffer[0]);
    let orm = read_rgba8(gpu, &gbuffer[2]);
    let normal = read_u32(gpu, &gbuffer[1], 1, 0);
    let emissive = read_u32(gpu, &gbuffer[3], 1, 0);
    let subsurface = read_u32(gpu, &gbuffer[5], 2, 0);
    let specular = read_u32(gpu, &gbuffer[6], 1, 0);
    let view_proj = view.view_proj(&planet);
    let mut pixels = Vec::new();
    let mut rays = Vec::new();
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let at = (y * w + x) as usize;
            let Some(hit) = hits[at] else { continue };
            if hit.distance > 6.0 || hit.level != 0 {
                continue;
            }
            let d = view.pixel_dir(view_proj, x, y);
            let spread = (view.pixel_dir(view_proj, x + 1, y) - d).length();
            pixels.push((at, hit.distance, hit.material));
            rays.push(common::scene_ray(eye, eye, d, 1e30, spread as f32));
        }
    }
    let (traced, surfaces) = common::trace_stream_full(gpu, &world.chunks, eye, &rays);
    let unorm = |b: u8| f32::from(b) / 255.0;
    // Lit by the slope their steps stand for, and by their own faces.
    let (mut slopes, mut faces) = (0usize, 0usize);
    let (mut compared, mut balls, mut wrong) = (0usize, 0usize, Vec::<&str>::new());
    let mut worst_normal = 1.0f32;
    let mut leaves = 0usize;
    for (k, &(at, distance, m)) in pixels.iter().enumerate() {
        // The same hit (a pixel along an edge may meet the next cell).
        if !terrain_hit(&traced[k]).is_some_and(|(t, _)| (t - distance).abs() < 1e-3) {
            continue;
        }
        compared += 1;
        let s = &surfaces[k];
        let base = s.base_color();
        let mut bad = Vec::new();
        let near = |a: f32, b: f32, tol: f32| (a - b).abs() <= tol;
        if (0..3).any(|c| !near(base[c], unorm(albedo[at][c]), 1.5 / 255.0)) {
            bad.push("base colour");
        }
        if !near(base[3], unorm(orm[at][2]), 1.5 / 255.0) {
            bad.push("metallic");
        }
        if !near(s.roughness(), unorm(orm[at][1]), 1.5 / 255.0) {
            bad.push("roughness");
        }
        let f0 = s.specular_f0();
        let texel_f0 = [0, 10, 20].map(|bit| ((specular[at] >> bit) & 1023) as f32 / 1023.0);
        if (0..3).any(|c| !near(f0[c], texel_f0[c], 1.5 / 255.0)) {
            bad.push("reflectance");
        }
        let [glow, texel_glow] = [s.emissive, emissive[at]].map(unpack_radiance);
        if (0..3).any(|c| !near(glow[c], texel_glow[c], texel_glow[c] / 128.0 + 1e-3)) {
            bad.push("emission");
        }
        if s.flags() != u32::from(orm[at][3]) {
            bad.push("flags");
        }
        let [through, sss] = [s.subsurface, subsurface[at]].map(unpack_radiance);
        if (0..3).any(|c| !near(through[c], sss[c], sss[c] / 128.0 + 2e-3)) {
            bad.push("let through");
        }
        // A two-sided cell lets through its share of its colour, the
        // texel's as the hit's (not its whole colour).
        let share = appearance.materials[m as usize]
            .transmission
            .clamp(0.0, 1.0);
        if share > 0.0
            && (s.flags() == 0
                || (0..3).any(|c| !near(sss[c], share * unorm(albedo[at][c]), 2.0 / 255.0)))
        {
            bad.push("share let through");
        }
        leaves += usize::from(m == material::LEAVES);
        let [n, texel_n] = [s.normal, normal[at]].map(|w| glam::Vec3::from_array(unpack_unit(w)));
        let cos = n.dot(texel_n);
        worst_normal = worst_normal.min(cos);
        if cos < 0.999 {
            bad.push("normal");
        }
        if s.ao() < unorm(orm[at][0]) - 1.5 / 255.0 {
            bad.push("occlusion");
        }
        balls += usize::from(s.flags() != 0);
        // Only the ground's steps say their normal is a slope's: a ball's and
        // a crown's cells, and those beside no slope, are lit by their faces
        // (a bevel's lean apart, 0.25 along each of two sides).
        if s.filtered() {
            slopes += 1;
            if s.flags() != 0 {
                bad.push("a feature's normal called filtered");
            }
        } else {
            faces += 1;
            let face = glam::Vec3::from_array(unpack_unit(s.face));
            if n.dot(face) < 0.93 {
                bad.push("a slope's normal not called filtered");
            }
        }
        if !bad.is_empty() && wrong.len() < 8 {
            eprintln!("pixel {at}: {bad:?}; hit {s:?}");
        }
        if !bad.is_empty() {
            wrong.push(bad[0]);
        }
    }
    eprintln!(
        "full surfaces: {compared} compared ({balls} on the ball), {} differ {:?}, worst normal cosine {worst_normal}",
        wrong.len(),
        wrong.iter().take(16).collect::<Vec<_>>()
    );
    eprintln!("{leaves} on the leaves; {slopes} lit by a slope, {faces} by their faces");
    assert!(
        slopes > 500 && faces > 100,
        "{slopes} slopes, {faces} faces"
    );
    assert!(
        compared > 2000 && balls > 100 && leaves > 50,
        "{compared} compared, {balls} two-sided, {leaves} leaves"
    );
    assert!(
        wrong.len() * 200 <= compared,
        "{} of {compared} differ",
        wrong.len()
    );
}

/// One timed pass of `stream_rays_cost`: a stream's trace or its surfaces.
struct TimedPass {
    name: &'static str,
    stream: usize,
    surface: bool,
}

/// The passes of `timed` over the streams of `traced` through `world`'s
/// last cut, pass `n` timed into `queries` at `first + 2 n`
/// (`stream_rays_cost`). Each stream's hits are cleared before its first
/// pass.
fn record_streams(
    gpu: &Gpu,
    world: &ChunkWorld,
    recorder: &mut helio_core::CommandRecorder<'_>,
    traced: &[(
        helio_frame_api::rays::stream::StreamBuffers,
        helio_pass_voxel_planet::chunks::rays::StreamTracer,
    )],
    timed: &[TimedPass],
    queries: &wgpu::QuerySet,
    first: u32,
) {
    let cut = world.ray_cut().expect("a cut");
    let mut cleared = vec![false; traced.len()];
    for (n, pass) in timed.iter().enumerate() {
        let (buffers, tracer) = &traced[pass.stream];
        if !std::mem::replace(&mut cleared[pass.stream], true) {
            buffers.clear(recorder);
        }
        let bindings = helio_pass_voxel_planet::chunks::rays::StreamBindings {
            header: &buffers.header,
            rays: &buffers.rays,
            hits: &buffers.hits,
            surfaces: buffers.surfaces.as_ref(),
            origins: buffers.origins.as_ref(),
        };
        let at = wgpu::ComputePassTimestampWrites {
            query_set: queries,
            beginning_of_pass_write_index: Some(first + 2 * n as u32),
            end_of_pass_write_index: Some(first + 2 * n as u32 + 1),
        };
        if pass.surface {
            tracer.surface(&gpu.device, recorder, &cut, bindings, Some(at));
        } else {
            tracer.trace(&gpu.device, recorder, &cut, bindings, Some(at));
        }
    }
}

/// What the terrain's ray stream kernels cost on GI's rays: a frame of
/// probe updates (680 probes on each of the two finest levels, 340 on each
/// of the four coarser: 2720 probes, 64 rays each, 174 080 rays, each
/// started behind its probe as GI starts them, not in runs) about a ball on
/// the ground, and the shadow rays toward the sun from their hits (a
/// millimetre off the face, as GI's): the nearest walk with its entry, the
/// entry alone (the same rays a ten-thousandth of a metre long), the
/// `Diffuse` and the `Full` surfaces, and the sun's rays walked whole (no width) and answered at
/// their footprint (as wide as the probe ray's footprint at the hit:
/// walked two texels, the pages past that). Frames are pipelined (two in
/// flight, none waited for alone: a synchronised harness downclocks), the
/// streams recorded before the draw on odd frames and after it on even
/// ones; GPU timestamps, medians in milliseconds. A report: ignored.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn stream_rays_cost() {
    use helio_frame_api::rays::stream::{
        unpack_unit, Stream, StreamBuffers, SurfaceDetail, TracerId, MASK_ALL,
    };
    use helio_pass_voxel_planet::chunks::rays::StreamTracer;
    let Some(gpu) = gpu() else { return };
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        eprintln!("no timestamps on this device");
        return;
    }
    let (planet, eye, view, _, _) = ball_ground();
    let mut next = xorshift(0x6a09_e667_f3bc_c908);
    let mut pick = |n: u64| (next() % n) as i64;
    let mut probes = Vec::new();
    for level in 0..6u32 {
        let count = if level < 2 { 680 } else { 340 };
        let mut taken = std::collections::BTreeSet::new();
        while taken.len() < count {
            taken.insert(glam::I64Vec3::new(pick(24), pick(24), pick(24)).to_array());
        }
        probes.extend(
            taken
                .into_iter()
                .map(|at| probe_place(eye, level, glam::I64Vec3::from_array(at))),
        );
    }
    let mut unit = units(0xbb67_ae85_84ca_a73b);
    let dirs: Vec<DVec3> = (0..probes.len() * 64).map(|_| unit()).collect();
    let mut world = ray_world(gpu, &planet);
    world.sun_occlusion = true;
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    world.chunks.take_timings();
    // GI's offset behind the probe (`gi_ray_offset` near the origin).
    let behind = 0.002;
    let probe_rays: Vec<SceneRay> = (0..dirs.len())
        .map(|k| common::scene_ray(eye, probes[k / 64] - dirs[k] * behind, dirs[k], 1e30, 0.0))
        .collect();
    // The shadow rays: from the probe rays' hits toward the sun.
    let (hits, surfaces) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        eye,
        &probe_rays,
        None,
        0,
    );
    let sun = world.sun.as_dvec3();
    let mut shadow = Vec::new();
    let mut wide = Vec::new();
    for (k, ray) in probe_rays.iter().enumerate() {
        let Some((t, false)) = terrain_hit(&hits[k]) else {
            continue;
        };
        let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
        if face.dot(sun) <= 0.0 {
            continue;
        }
        let at = eye + DVec3::from_array(ray.origin.map(f64::from)) + dirs[k] * t;
        let from = at + face * behind;
        shadow.push(common::scene_ray(eye, from, sun, 1e30, 0.0));
        let mut w = common::scene_ray(eye, from, sun, 1e30, 0.0);
        w.cone = SceneRay::cone((0.443 * t) as f32, 0.0, MASK_ALL);
        wide.push(w);
    }
    let entry: Vec<SceneRay> = probe_rays
        .iter()
        .map(|r| SceneRay { t_max: 1e-4, ..*r })
        .collect();
    // (rays, class, detail).
    let streams: Vec<(&[SceneRay], RayClass, SurfaceDetail)> = vec![
        (&probe_rays, RayClass::Nearest, SurfaceDetail::Diffuse),
        (&probe_rays, RayClass::Nearest, SurfaceDetail::Full),
        (&entry, RayClass::Nearest, SurfaceDetail::Diffuse),
        (&shadow, RayClass::Occlusion, SurfaceDetail::Full),
        (&wide, RayClass::Occlusion, SurfaceDetail::Full),
    ];
    let timed = [
        TimedPass {
            name: "nearest (walk and entry)",
            stream: 0,
            surface: false,
        },
        TimedPass {
            name: "diffuse surfaces pass",
            stream: 0,
            surface: true,
        },
        TimedPass {
            name: "nearest (a full stream's)",
            stream: 1,
            surface: false,
        },
        TimedPass {
            name: "full surfaces pass",
            stream: 1,
            surface: true,
        },
        TimedPass {
            name: "entry",
            stream: 2,
            surface: false,
        },
        TimedPass {
            name: "sun rays walked",
            stream: 3,
            surface: false,
        },
        TimedPass {
            name: "sun rays at their footprint",
            stream: 4,
            surface: false,
        },
    ];
    let traced: Vec<(StreamBuffers, StreamTracer)> = streams
        .iter()
        .enumerate()
        .map(|(n, &(rays, class, detail))| {
            let name: &'static str = Box::leak(format!("cost{n}").into_boxed_str());
            let stream = Stream::new(name, class, rays.len() as u32);
            let buffers = StreamBuffers::new(&gpu.device, &stream);
            gpu.queue
                .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
            buffers.set_count(&gpu.queue, rays.len() as u32);
            let tracer = StreamTracer::new(&gpu.device, class, TracerId(common::VOXEL_TRACER))
                .with_detail(detail);
            tracer.write_frame(eye, |buffer, bytes| {
                gpu.queue.write_buffer(buffer, 0, bytes)
            });
            (buffers, tracer)
        })
        .collect();
    const FRAMES: usize = 160;
    let stamps = 2 * timed.len() as u32;
    let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("stream ray timing"),
        ty: wgpu::QueryType::Timestamp,
        count: stamps * FRAMES as u32,
    });
    let stride = (u64::from(stamps) * 8).next_multiple_of(256);
    let resolved = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: FRAMES as u64 * stride,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let config = view.config();
    let tan_y = f64::from((FOV_Y * 0.5).tan());
    let tan_x = tan_y * f64::from(view.size[0]) / f64::from(view.size[1]);
    let cone = residency::View {
        forward: view.forward.as_dvec3(),
        cos_half: (tan_x * tan_x + tan_y * tan_y).sqrt().atan().cos(),
    };
    let mut in_flight = std::collections::VecDeque::new();
    for f in 0..FRAMES {
        let view_proj = view.view_proj(&planet);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        let before = f % 2 == 1;
        let first = f as u32 * stamps;
        if before {
            record_streams(
                gpu,
                &world.chunks,
                &mut recorder,
                &traced,
                &timed,
                &queries,
                first,
            );
        }
        world.chunks.update(
            &mut recorder,
            view.eye,
            DVec3::ZERO,
            Some(cone),
            world.frame,
            &config,
        );
        world
            .chunks
            .draw_sun_occlusion(&mut recorder, world.frame, view.eye, world.sun);
        world.chunks.draw(
            &mut recorder,
            world.frame,
            view.eye,
            view_proj,
            view_proj,
            [glam::Vec2::ZERO; 2],
            view.near,
            world.sun,
            view.size,
            None,
        );
        if !before {
            record_streams(
                gpu,
                &world.chunks,
                &mut recorder,
                &traced,
                &timed,
                &queries,
                first,
            );
        }
        drop(recorder);
        encoder.resolve_query_set(
            &queries,
            first..first + stamps,
            &resolved,
            f as u64 * stride,
        );
        in_flight.push_back(gpu.queue.submit([encoder.finish()]));
        world.chunks.submitted();
        world.frame += 1;
        // Two frames in flight.
        if in_flight.len() > 2 {
            let index = in_flight.pop_front().unwrap();
            gpu.device
                .poll(wgpu::PollType::Wait {
                    submission_index: index,
                    timeout: None,
                })
                .unwrap();
        }
    }
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let words: Vec<u64> =
        bytemuck::cast_slice(&common::read_buffer(gpu, &resolved, resolved.size())).to_vec();
    let period = f64::from(gpu.queue.get_timestamp_period()) * 1e-6;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let per_frame = (stride / 8) as usize;
    // The first frames warm up.
    let stage = |n: usize, before: bool| {
        median(
            (16..FRAMES)
                .filter(|f| (f % 2 == 1) == before)
                .map(|f| {
                    let at = f * per_frame + 2 * n;
                    (words[at + 1] - words[at]) as f64 * period
                })
                .collect(),
        )
    };
    eprintln!(
        "{} probe rays a frame, {} sun rays from their hits",
        probe_rays.len(),
        shadow.len()
    );
    for (n, pass) in timed.iter().enumerate() {
        eprintln!(
            "stream {}: {:.3} ms before the draw, {:.3} ms after it",
            pass.name,
            stage(n, true),
            stage(n, false)
        );
    }
}

/// Ray streams at an Earth's scale from orbit: from the eye 300 km up (out
/// of the volume, entering it), every second pixel's ray hits where the
/// camera's own trace drew it (the same walk, from the ceiling ball in);
/// from a kilometre (or four of the drawn level's cells) over those hits,
/// straight down, at the drawn level's cells (kilometres: the rays start
/// hundreds of kilometres from the eye).
#[test]
fn stream_rays_from_orbit() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = *planet.grid();
    let dir = grid.direction(
        2,
        f64::from(grid.cells()) * 0.3,
        f64::from(grid.cells()) * 0.7,
    );
    let eye = dir * (grid.radius() + 300_000.0);
    let view = View::new(
        eye,
        (-dir + dir.any_orthonormal_vector() * 0.5)
            .normalize()
            .as_vec3(),
        [256, 144],
    );
    let mut world = ray_world(gpu, &planet);
    let drawn = world.settle(gpu, &planet, &view);
    let view_proj = view.view_proj(&planet);
    let frame = eye + DVec3::new(40.0, -12.5, 7.25);
    let mut pixels = Vec::new();
    for y in (0..view.size[1]).step_by(2) {
        for x in (0..view.size[0]).step_by(2) {
            if let Some(h) = drawn[(y * view.size[0] + x) as usize] {
                pixels.push((view.pixel_dir(view_proj, x, y), h));
            }
        }
    }
    // Over the hit by a kilometre, or four of its level's cells (a coarse
    // cell's side reaches a cell over the face it was hit on).
    let lift = |level: u32| (4.0 * grid.voxel_size() * f64::from(1u32 << level)).max(1000.0);
    let mut stream = Vec::new();
    for &(d, h) in &pixels {
        stream.push(common::scene_ray(frame, eye, d, 1e30, 0.0));
        let at = eye + d * h.distance;
        let up = grid.up(at);
        stream.push(common::scene_ray(
            frame,
            at + up * lift(h.level),
            -up,
            1e30,
            0.0,
        ));
    }
    let (hits, _) = common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Nearest,
        frame,
        &stream,
        None,
        0,
    );
    let (mut from_eye_wrong, mut down_wrong) = (0, 0);
    for (k, &(_, h)) in pixels.iter().enumerate() {
        let cell = grid.voxel_size() * f64::from(1u32 << h.level);
        let eye_hit = terrain_hit(&hits[2 * k]);
        if !eye_hit.is_some_and(|(t, inside)| {
            !inside && (t - h.distance).abs() <= 1e-3 * cell + 1e-6 * h.distance
        }) {
            from_eye_wrong += 1;
            if from_eye_wrong < 8 {
                eprintln!(
                    "orbit ray {k}: traced {:?}, drawn at {} (level {})",
                    hits[2 * k],
                    h.distance,
                    h.level
                );
            }
        }
        let down = terrain_hit(&hits[2 * k + 1]);
        if !down.is_some_and(|(t, inside)| !inside && (t - lift(h.level)).abs() <= 3.0 * cell) {
            down_wrong += 1;
            if down_wrong < 8 {
                eprintln!(
                    "down ray {k}: traced {:?}, level {} cells of {cell} m",
                    hits[2 * k + 1],
                    h.level
                );
            }
        }
    }
    eprintln!(
        "orbit: {} pixels, from the eye {from_eye_wrong} wrong, from a kilometre up {down_wrong} wrong",
        pixels.len()
    );
    assert!(pixels.len() > 2000, "{} pixels", pixels.len());
    assert!(
        from_eye_wrong * 200 <= pixels.len(),
        "{from_eye_wrong} from the eye"
    );
    assert!(
        down_wrong * 100 <= pixels.len(),
        "{down_wrong} from a kilometre up"
    );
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

/// Occlusion rays leaving the ground as wide as a footprint (the ray-stream
/// contract: a consumer's ray leaves a hit as wide as the footprint that
/// found it, offset off its face by the consumer) answer as the exact walk
/// of a zero-width ray: in a forest with the sun 50 degrees up, over ground
/// points under open sky (the zero-width walk lit at the point and at eight
/// points half a metre about it across the sun) rays of width 0, 1 cm,
/// 10 cm and 1 m reach the sun, and under cover (all nine walks shaded: a
/// solid roof's shadow, the canopies' solid parts) they are stopped.
/// Walked rays (narrower than the sun pages' finest texel) answer exactly;
/// wider ones the pages answer past a walked band (`paged_occlusion`), with
/// at most one in fifty off (a page texel is a point sample): 0 at 10 cm, 1
/// of 164 open and 3 of 159 covered at 1 m (read at the width's own texels,
/// before half-width reads, 10 cm rays had 1 and 1 off).
#[test]
fn wide_occlusion_rays_leave_the_ground() {
    use helio_frame_api::rays::stream::{unpack_unit, RayClass, MASK_ALL};
    let Some(gpu) = gpu() else { return };
    let (mut planet, dir) = forest_planet();
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    // A solid roof, 6 m across and 5 m up, toward the sun: a real occluder
    // whose shadow's core is wider than the widest ray (the forest's
    // canopies have gaps a metre-wide ray may rightly see light through).
    planet
        .apply(Brush {
            center: (planet.surface_point(dir, 5.0) + side * 6.0).to_array(),
            radius: 3.0,
            shape: BrushShape::Cube,
            op: BrushOp::Add,
            material: material::BRICK,
            height: 0.0,
        })
        .unwrap();
    let view = View::new(eye, (fwd - up * 0.25).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.sun_occlusion = true;
    let elevation = 50f64.to_radians();
    world.sun = (up * elevation.sin() + side * elevation.cos())
        .normalize()
        .as_vec3();
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    let ep = &pages.frame.epochs[0];
    let sun = -DVec3::new(
        f64::from(ep.forward[0]),
        f64::from(ep.forward[1]),
        f64::from(ep.forward[2]),
    );
    // The ground under a quarter-metre grid 20 m about the eye: rays down.
    let mut starts = Vec::new();
    for a in -80..=80 {
        for b in -80..=80 {
            starts
                .push(eye + side * (f64::from(a) * 0.25) + fwd * (f64::from(b) * 0.25) + up * 1.0);
        }
    }
    let down: Vec<SceneRay> = starts
        .iter()
        .map(|&o| common::scene_ray(eye, o, -up, 20.0, 0.0))
        .collect();
    let (hits, surfaces) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &down, None, 0);
    // Each ground point off its face as the reference offsets a ray leaving
    // a hit (2 mm, f32 ulps, a hundredth of the widest footprint).
    let mut ground = Vec::new();
    for (k, &o) in starts.iter().enumerate() {
        let Some((t, false)) = terrain_hit(&hits[k]) else {
            continue;
        };
        let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
        if face.dot(up) < 0.5 {
            continue;
        }
        ground.push(o - up * t + face * (0.002 + 0.01));
    }
    let across = sun.cross(up).normalize();
    let across2 = sun.cross(across).normalize();
    let trace = |rays: &[SceneRay]| {
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, rays, None, 0).0
    };
    let ray = |p: DVec3, width: f32| {
        let mut r = common::scene_ray(eye, p, sun, 1e30, 0.0);
        r.cone = SceneRay::cone(width, 0.0, MASK_ALL);
        r
    };
    // The exact walk at the point and half a metre (the widest ray's
    // radius) either side across the sun.
    let mut offsets = vec![DVec3::ZERO];
    for k in 0..8 {
        let angle = f64::from(k) * std::f64::consts::FRAC_PI_4;
        offsets.push((across * angle.cos() + across2 * angle.sin()) * 0.5);
    }
    let exact: Vec<SceneRay> = ground
        .iter()
        .flat_map(|&p| offsets.iter().map(move |&o| (p, o)))
        .map(|(p, o)| ray(p + o, 0.0))
        .collect();
    let exact = trace(&exact);
    let lit = |h: &SceneHit| h.through()[0] >= 0.5;
    let (mut open, mut covered) = (Vec::new(), Vec::new());
    for (k, &p) in ground.iter().enumerate() {
        let walks = &exact[k * offsets.len()..(k + 1) * offsets.len()];
        if walks.iter().all(lit) {
            open.push(p);
        } else if !walks.iter().any(lit) {
            covered.push(p);
        }
    }
    eprintln!(
        "{} ground points: {} under open sky, {} under a canopy",
        ground.len(),
        open.len(),
        covered.len()
    );
    assert!(open.len() >= 100 && covered.len() >= 50);
    let finest = pages.frame.info[0];
    let mut answers = Vec::new();
    for width in [0.0f32, 0.01, 0.1, 1.0] {
        let stopped = trace(&open.iter().map(|&p| ray(p, width)).collect::<Vec<_>>())
            .iter()
            .filter(|h| !lit(h))
            .count();
        let passed = trace(&covered.iter().map(|&p| ray(p, width)).collect::<Vec<_>>())
            .iter()
            .filter(|h| lit(h))
            .count();
        eprintln!(
            "width {width} m (the pages' finest texel {finest} m): {stopped} of {} open \
             points stopped, {passed} of {} covered let through",
            open.len(),
            covered.len()
        );
        if width < finest {
            // Walked all the way: the exact answer.
            assert_eq!(stopped + passed, 0, "width {width}: walked rays differ");
        }
        answers.push((width, stopped, passed));
    }
    // Answered by the pages past their walked band: a page texel is a point
    // sample of the occluders' depth over a texel, so a receiver within a
    // texel of a shadow's edge can read either side (sun_pages_under_a_canopy
    // allows one in twelve over GI-shaped hits); over clear ground and under
    // a canopy at least half a metre across, at most one in fifty.
    for (width, stopped, passed) in answers {
        assert!(
            stopped * 50 <= open.len() && passed * 50 <= covered.len(),
            "width {width}: {stopped} open points stopped, {passed} covered let through"
        );
    }
}

/// Occlusion rows asking about a light for a ray leaving a surface
/// (`SceneHit::ask`, the ray-stream contract) keep the question (`a`, `c`)
/// as the consumer seeded it, and the terrain's answer (`t`, `b`) is the
/// unseeded rows', row for row: from ground points of a forest toward the
/// sun, walked (zero width) and answered by the sun's pages past their
/// walked band (a metre wide), from cleared rows, rows another tracer let
/// half through and rows it blocked. The origins name other tracers'
/// surfaces: a ray naming this tracer's is answered past its steps
/// (`surface_rays_pass_the_steps_their_normal_stands_for`).
#[test]
fn occlusion_rows_keep_the_light_and_origin_they_ask_about() {
    use helio_frame_api::rays::stream::{unpack_unit, RayClass, MASK_ALL};
    let Some(gpu) = gpu() else { return };
    let (planet, dir) = forest_planet();
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let view = View::new(eye, (fwd - up * 0.25).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.sun_occlusion = true;
    let elevation = 50f64.to_radians();
    world.sun = (up * elevation.sin() + side * elevation.cos())
        .normalize()
        .as_vec3();
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    let ep = &pages.frame.epochs[0];
    let sun = -DVec3::new(
        f64::from(ep.forward[0]),
        f64::from(ep.forward[1]),
        f64::from(ep.forward[2]),
    );
    // Ground points under a half-metre grid 20 m about the eye.
    let starts: Vec<DVec3> = (-40..=40)
        .flat_map(|a| (-40..=40).map(move |b| (a, b)))
        .map(|(a, b)| eye + side * (f64::from(a) * 0.5) + fwd * (f64::from(b) * 0.5) + up)
        .collect();
    let down: Vec<SceneRay> = starts
        .iter()
        .map(|&o| common::scene_ray(eye, o, -up, 20.0, 0.0))
        .collect();
    let (hits, surfaces) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &down, None, 0);
    let ground: Vec<DVec3> = starts
        .iter()
        .enumerate()
        .filter_map(|(k, &o)| {
            let (t, inside) = terrain_hit(&hits[k])?;
            let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
            (!inside).then(|| o - up * t + face * 0.012)
        })
        .collect();
    assert!(ground.len() > 1000, "{} ground points", ground.len());
    let half = SceneHit {
        b: 512 | (512 << 10) | (512 << 20),
        ..SceneHit::default()
    };
    let blocked = SceneHit {
        t: 1.0,
        b: 1023 | (1023 << 10) | (1023 << 20),
        ..SceneHit::default()
    };
    let held: Vec<SceneHit> = (0..ground.len())
        .map(|k| match k % 8 {
            6 => half,
            7 => blocked,
            _ => SceneHit::default(),
        })
        .collect();
    // The same rows with a question: a light id and an origin word, each
    // row its own, every bit of both in use somewhere.
    let seeded: Vec<SceneHit> = held
        .iter()
        .enumerate()
        .map(|(k, row)| {
            let k = k as u32;
            // Another tracer's surfaces (2..16): this tracer's own would be
            // answered past their steps (the surface rule).
            let origin = ((k % 14 + 2) << 28) | (SceneHit::PAYLOAD - k);
            SceneHit {
                t: row.t,
                b: row.b,
                ..SceneHit::ask(0xf000_0000 | (0x0abc_def0 + k), origin)
            }
        })
        .collect();
    let finest = pages.frame.info[0];
    assert!(
        finest > 0.0 && finest <= 1.0,
        "a metre-wide ray is the pages' (finest texel {finest} m)"
    );
    for width in [0.0f32, 1.0] {
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&p| {
                let mut r = common::scene_ray(eye, p, sun, 1e30, 0.0);
                r.cone = SceneRay::cone(width, 0.0, MASK_ALL);
                r
            })
            .collect();
        let trace = |rows: &[SceneHit]| {
            common::trace_stream(
                gpu,
                &world.chunks,
                RayClass::Occlusion,
                eye,
                &rays,
                Some(rows),
                0,
            )
            .0
        };
        let (answer, asked) = (trace(&held), trace(&seeded));
        let (mut stopped, mut partly) = (0, 0);
        for (k, (row, seed)) in asked.iter().zip(&seeded).enumerate() {
            assert_eq!(
                (row.a, row.c),
                (seed.a, seed.c),
                "width {width}, ray {k}: the light and origin it asked about"
            );
            assert_eq!(
                (row.t, row.b),
                (answer[k].t, answer[k].b),
                "width {width}, ray {k}: the answer"
            );
            if k % 8 < 6 {
                stopped += usize::from(row.t > 0.0);
                partly += usize::from(row.t < 0.0 && row.through()[0] < 1.0);
            }
        }
        eprintln!(
            "width {width} m: {stopped} rays stopped, {partly} let partly through of {}",
            ground.len()
        );
        // The terrain answered: walked rays stop under the canopies, and the
        // pages' filtered reads let some rays partly through.
        assert!(stopped > 100, "width {width}: {stopped} stopped");
        if width > 0.0 {
            assert!(partly > 0, "the pages answered no ray in part");
        }
    }
}

// ---- r6 step 8a: the tracer answers what the pixels' walks answered ----

/// Points of the terrain seen from `eye` through a `n` x `n` grid of
/// directions about `forward` (`spread` across each way): each hit's point,
/// face normal and origin word (`SceneHit::origin`), so the points are the surface as a camera there sees it
/// (each facet by its area seen from the eye).
fn seen_surface(
    gpu: &Gpu,
    world: &World,
    eye: DVec3,
    forward: DVec3,
    across: [DVec3; 2],
    n: i32,
    spread: f64,
) -> Vec<(DVec3, DVec3, u32)> {
    let rays: Vec<SceneRay> = (0..n * n)
        .map(|k| {
            let (a, b) = (
                f64::from(k % n) / f64::from(n - 1) - 0.5,
                f64::from(k / n) / f64::from(n - 1) - 0.5,
            );
            let dir = (forward + across[0] * (a * spread) + across[1] * (b * spread)).normalize();
            common::scene_ray(eye, eye, dir, 200.0, 0.0)
        })
        .collect();
    let (hits, surfaces) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &rays, None, 0);
    hits.iter()
        .zip(&surfaces)
        .zip(&rays)
        .filter_map(|((h, s), r)| {
            let (t, inside) = terrain_hit(h)?;
            if inside {
                return None;
            }
            let dir = DVec3::from_array(r.dir.map(f64::from));
            let face = DVec3::from_array(unpack_unit(s.face).map(f64::from));
            Some((eye + dir * t, face, h.origin()))
        })
        .collect()
}

/// An occlusion ray from surface point `p` (face `n`) toward `dir`, `width`
/// wide, off the surface by the stream contract's offset, which is the same
/// however wide the ray (`surface_offset` of no width).
fn leaving(eye: DVec3, p: DVec3, n: DVec3, dir: DVec3, width: f32) -> SceneRay {
    let off = f64::from(helio_frame_api::rays::stream::surface_offset(
        (p - eye).as_vec3().to_array(),
        0.0,
    ));
    let mut r = common::scene_ray(eye, p + n * off, dir, 1e30, 0.0);
    r.cone = SceneRay::cone(width, 0.0, helio_frame_api::rays::stream::MASK_ALL);
    r
}

/// The ground's normal is its slope right up to the side of a cube face: a
/// coarse level's last leaves reach over the side, and the columns past it,
/// where nothing stands, once left those leaves without a slope, so they were
/// lit as flat steps (a dotted dark line along the side from orbit). Seen from
/// 3 km over a face's side, each hit's normal is the exact terrain's, taken
/// across the same few cells, as nearly beside the side as away from it.
#[test]
fn a_cube_face_s_side_keeps_the_ground_s_slope() {
    use helio_frame_api::rays::stream::unpack_unit;
    let Some(gpu) = gpu() else { return };
    // Bare hills on a small planet whose faces are no whole number of a
    // coarse level's leaves across.
    let mut terrain = TerrainLayers::moon().heightfield();
    terrain.layers = vec![Layer {
        kind: LayerKind::Hills,
        height_m: 44.0,
        scale_km: 0.48,
        octaves: 5,
        persistence: 0.35,
        ..Layer::default()
    }];
    let planet = Planet::new(PlanetRecipe {
        radius_m: 20_000.0,
        voxel_size_m: 1.0,
        terrain: terrain.source(7),
        ..Default::default()
    })
    .unwrap();
    let n = f64::from(planet.grid().cells());
    let j = n * 0.4;
    let edge = planet.grid().direction(4, n, j);
    let along = (planet.grid().direction(4, n, j + 64.0) - edge).normalize();
    // Into the face whose last leaves reach over its side.
    let inward = planet.grid().direction(4, n - 64.0, j) - edge;
    let across = edge.cross(along).normalize();
    let across = across * across.dot(inward).signum();
    let eye = planet.surface_point(edge, 3000.0);
    let view = View::new(eye, (-edge).as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.settle(gpu, &planet, &view);
    // A pixel of the view, in radians.
    let spread = {
        let m = view.view_proj(&planet);
        (view.pixel_dir(m, 161, 90) - view.pixel_dir(m, 160, 90)).length()
    };
    let rays: Vec<SceneRay> = (0..160 * 80)
        .map(|k| {
            let (a, b) = (f64::from(k % 160) - 79.5, f64::from(k / 160) - 39.5);
            let dir = (-edge + (across * a + along * b) * spread).normalize();
            common::scene_ray(eye, eye, dir, 1e30, spread as f32)
        })
        .collect();
    let (hits, surfaces) = common::trace_stream_full(gpu, &world.chunks, eye, &rays);
    // Hits and the sum of their normals' errors: beside the side, away from it.
    let mut beside = (0usize, 0.0f64);
    let mut away = (0usize, 0.0f64);
    for (k, (hit, surface)) in hits.iter().zip(&surfaces).enumerate() {
        let Some((t, false)) = terrain_hit(hit) else {
            continue;
        };
        let p = eye + DVec3::from_array(rays[k].dir.map(f64::from)) * t;
        // The exact ground two pixels each way.
        let step = 2.0 * spread * t;
        let top = |d: DVec3| planet.surface_point((p + d * step).normalize(), 0.0);
        let exact = (top(across) - top(-across))
            .cross(top(along) - top(-along))
            .normalize();
        let normal = DVec3::from_array(unpack_unit(surface.normal).map(f64::from));
        let error = 1.0 - normal.dot(exact).abs();
        let pixels = p.dot(across) / (spread * t);
        let sum = if (0.0..3.0).contains(&pixels) {
            &mut beside
        } else {
            &mut away
        };
        sum.0 += 1;
        sum.1 += error;
    }
    let mean = |(count, sum): (usize, f64)| sum / count as f64;
    eprintln!(
        "beside: {} hits, mean error {:.5}; away: {}, {:.5}",
        beside.0,
        mean(beside),
        away.0,
        mean(away)
    );
    assert!(beside.0 > 200 && away.0 > 10_000, "{beside:?} {away:?}");
    assert!(
        mean(beside) <= 1.5 * mean(away) + 1e-3,
        "{} beside the side, {} away",
        mean(beside),
        mean(away)
    );
}

/// While levels switch, each side is drawn through a dither of its own row or
/// pixel, and the finer side stands over the coarser one in places: a ray that
/// names the surface it leaves sees the side it is on, not the one its row
/// draws, so the ground never shadows itself. Straight up from a bare
/// terrain's own tops nothing is in the way, so every ray is let through, in
/// every frame of a fast flight (before, some were stopped by the other side).
#[test]
fn a_switch_between_levels_shadows_nothing() {
    use helio_frame_api::rays::stream::{unpack_unit, RayClass};
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let dir = land(&planet, 2, 0.31, 0.62);
    let eye = planet.surface_point(dir, 120.0);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let mut view = View::new(eye, (fwd - up).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.settle(gpu, &planet, &view);
    let (mut switching, mut left, mut stopped) = (0, 0, 0);
    for _ in 0..12 {
        view.eye += fwd * 12.0;
        let stats = world.frame(gpu, &planet, &view, None);
        switching += stats.fading_nodes;
        let eye = view.eye;
        let starts: Vec<DVec3> = (0..96 * 96)
            .map(|k| {
                let (a, b) = (f64::from(k % 96) - 48.0, f64::from(k / 96) - 8.0);
                eye + side * (a * 4.13) + fwd * (b * 4.17)
            })
            .collect();
        let down: Vec<SceneRay> = starts
            .iter()
            .map(|&o| common::scene_ray(eye, o, -up, 1000.0, 0.0))
            .collect();
        let (hits, surfaces) =
            common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &down, None, 0);
        // In another order than the rays that found the ground.
        let rays: Vec<SceneRay> = (0..starts.len())
            .rev()
            .filter_map(|k| {
                let (t, false) = terrain_hit(&hits[k])? else {
                    return None;
                };
                let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
                (face.dot(up) > 0.9).then(|| leaving(eye, starts[k] - up * t, face, up, 0.0))
            })
            .collect();
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        let answers = common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            eye,
            &rays,
            Some(&rows),
            0,
        )
        .0;
        left += rays.len();
        stopped += answers.iter().filter(|h| h.through()[0] < 0.5).count();
    }
    eprintln!("{left} rays, {stopped} stopped, {switching} nodes switching");
    assert!(
        switching > 100 && left > 50_000,
        "{switching} switching, {left} rays"
    );
    assert_eq!(stopped, 0, "of {left} rays");
}

/// Item 1, the rule. A ray that names the surface it leaves (a pixel's,
/// `ORIGIN_SURFACE`, as wide as its footprint; or a hit's own origin word,
/// zero-wide as the reference's) is found on the terrain's own face within
/// the contract's bound and answered for everything but the steps its face's
/// normal stands for: over the desert's stepped ground seen from 3 m under
/// suns 15 degrees up along the cell rows, against them and across, every
/// one of those rays is found on its face (a counting build counts them)
/// but for one in two hundred (a corner's other face in a Solid node), and
/// each answers, ray for ray, as a zero-width ray naming no surface started
/// where its walk did (`TraceCounts::ray_skips`, the first 32 rays of a
/// stream: traced 32 at a time), but for f32 ties along a cell's side, one
/// in a thousand at most.
#[test]
fn surface_rays_pass_the_steps_their_normal_stands_for() {
    let Some(gpu) = gpu() else { return };
    let (planet, eye, row_i, row_j) = desert_steps();
    let up = planet.grid().up(eye);
    let forward = (row_i * 0.8 + row_j * 0.6 - up * 0.6).normalize();
    let view = View::new(eye, forward.as_vec3(), [320, 180]);
    let counting = Capacity {
        counters: true,
        ..TEST_CAPACITY
    };
    let mut world = ray_world_with(gpu, &planet, counting);
    world.chunks.set_sun_angular_radius(0.0);
    world.settle(gpu, &planet, &view);
    let across = [
        forward.cross(up).normalize(),
        forward.cross(up).cross(forward).normalize(),
    ];
    let surface = seen_surface(gpu, &world, eye, forward, across, 64, 1.2);
    assert!(surface.len() > 2000, "{} points", surface.len());
    let low = 15f64.to_radians();
    let mut failed = Vec::new();
    for (name, toward) in [
        ("along i", row_i),
        ("against j", -row_j),
        ("across", (row_i - row_j * 0.7).normalize()),
    ] {
        let sun = (toward * low.cos() + up * low.sin()).normalize();
        for (asker, width) in [("pixel", 0.2f32), ("hit", 0.0)] {
            let (mut found, mut skipped, mut differ) = (0usize, 0usize, 0usize);
            for batch in surface.chunks(32) {
                let rays: Vec<SceneRay> = batch
                    .iter()
                    .map(|&(p, n, _)| leaving(eye, p, n, sun, width))
                    .collect();
                let rows: Vec<SceneHit> = batch
                    .iter()
                    .map(|&(_, _, word)| {
                        SceneHit::ask(
                            0,
                            if width > 0.0 {
                                SceneHit::ORIGIN_SURFACE
                            } else {
                                word
                            },
                        )
                    })
                    .collect();
                world.chunks.take_counts();
                let named = common::trace_stream(
                    gpu,
                    &world.chunks,
                    RayClass::Occlusion,
                    eye,
                    &rays,
                    Some(&rows),
                    0,
                )
                .0;
                let counts = world.chunks.take_counts();
                found += counts.surface_faces as usize;
                // The same rays naming nothing, started where each walked.
                let started: Vec<SceneRay> = rays
                    .iter()
                    .zip(&counts.ray_skips)
                    .map(|(r, &skip)| {
                        let mut s = *r;
                        let t = skip.max(0.0);
                        for a in 0..3 {
                            s.origin[a] += s.dir[a] * t;
                        }
                        s.cone = SceneRay::cone(0.0, 0.0, helio_frame_api::rays::stream::MASK_ALL);
                        s
                    })
                    .collect();
                let exact = common::trace_stream(
                    gpu,
                    &world.chunks,
                    RayClass::Occlusion,
                    eye,
                    &started,
                    None,
                    0,
                )
                .0;
                for (k, (a, b)) in named.iter().zip(&exact).enumerate() {
                    skipped += usize::from(counts.ray_skips[k] > 0.0);
                    differ += usize::from((a.t > 0.0) != (b.t > 0.0) || a.through() != b.through());
                }
            }
            eprintln!(
                "sun {name}, {asker} rays: {found} of {} found on their face, {skipped} past their steps, {differ} differ from the walk started there",
                surface.len()
            );
            if found * 200 < surface.len() * 199 || differ * 1000 > surface.len() || skipped == 0 {
                failed.push(format!("{name} {asker}"));
            }
        }
    }
    assert!(failed.is_empty(), "off: {failed:?}");
}

/// Item 1, the rule's other half: a real occluder past the skip still stops
/// a ray that names its surface. Under a solid roof 20 m up toward the sun
/// over a forest, from ground points whose ray to the sun passes within 4 m
/// of the roof's centre (6 m half-wide), pixel rays as wide as 0.2 m and as
/// none are all stopped.
#[test]
fn surface_rays_are_stopped_past_their_steps() {
    let Some(gpu) = gpu() else { return };
    let (world, planet, _view, eye, ground) = forest_ground(gpu, 0.0, true);
    let sun = epoch_sun(&world);
    let dir = eye.normalize();
    let roof = planet.surface_point(dir, 20.0) + dir.any_orthonormal_vector() * 17.0;
    let under: Vec<(DVec3, DVec3)> = ground
        .iter()
        .copied()
        .filter(|&(p, _)| {
            let along = (roof - p).dot(sun);
            along > 0.0 && ((roof - p) - sun * along).length() < 4.0
        })
        .collect();
    assert!(under.len() > 50, "{} points under the roof", under.len());
    for width in [0.2f32, 0.0] {
        let rays: Vec<SceneRay> = under
            .iter()
            .map(|&(p, n)| leaving(eye, p, n, sun, width))
            .collect();
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        let answers = common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            eye,
            &rays,
            Some(&rows),
            0,
        )
        .0;
        let lit = answers.iter().filter(|h| h.through()[0] > 0.0).count();
        eprintln!(
            "width {width}: {lit} of {} under the roof let anything through",
            under.len()
        );
        assert_eq!(
            lit, 0,
            "width {width}: rays past their steps passed the roof"
        );
    }
}

/// A forest's ground seen from 1.7 m with the sun 50 degrees up (as
/// `wide_occlusion_rays_leave_the_ground`), its sun pages settled: the world,
/// the eye, its up, and the ground points (off their faces by the stream
/// contract's offset for a metre-wide ray) with their faces.
fn forest_ground(
    gpu: &Gpu,
    disc: f32,
    roof: bool,
) -> (World, Planet, View, DVec3, Vec<(DVec3, DVec3)>) {
    let (mut planet, dir) = forest_planet();
    let eye = planet.surface_point(dir, 1.7);
    let up = eye.normalize();
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    if roof {
        // A solid roof 20 m up toward the sun, 12 m across: its shadow's
        // core falls on ground points about the eye, and it stands chunks
        // above them.
        planet
            .apply(Brush {
                center: (planet.surface_point(dir, 20.0) + side * 17.0).to_array(),
                radius: 6.0,
                shape: BrushShape::Cube,
                op: BrushOp::Add,
                material: material::BRICK,
                height: 0.0,
            })
            .unwrap();
    }
    let view = View::new(eye, (fwd - up * 0.25).normalize().as_vec3(), [320, 180]);
    let mut world = ray_world(gpu, &planet);
    world.chunks.set_sun_angular_radius(disc);
    world.sun_occlusion = true;
    let elevation = 50f64.to_radians();
    world.sun = (up * elevation.sin() + side * elevation.cos())
        .normalize()
        .as_vec3();
    world.settle(gpu, &planet, &view);
    world.settle_sun_pages(gpu, &planet, &view);
    let starts: Vec<DVec3> = (-40..=40)
        .flat_map(|a| (-40..=40).map(move |b| (a, b)))
        .map(|(a, b)| eye + side * (f64::from(a) * 0.5) + fwd * (f64::from(b) * 0.5) + up)
        .collect();
    let down: Vec<SceneRay> = starts
        .iter()
        .map(|&o| common::scene_ray(eye, o, -up, 20.0, 0.0))
        .collect();
    let (hits, surfaces) =
        common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &down, None, 0);
    let ground = starts
        .iter()
        .enumerate()
        .filter_map(|(k, &o)| {
            let (t, inside) = terrain_hit(&hits[k])?;
            let face = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
            (!inside && face.dot(up) > 0.5).then(|| (o - up * t, face))
        })
        .collect();
    (world, planet, view, eye, ground)
}

/// The sun toward which the current epoch's pages were traced.
fn epoch_sun(world: &World) -> DVec3 {
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    let f = pages.frame.epochs[0].forward;
    -DVec3::new(f64::from(f[0]), f64::from(f[1]), f64::from(f[2]))
}

/// Items 3 and 5. The sun's pages answer rays toward any point of the sun's
/// disc, and only the sun's: under a disc 0.02 rad across (radius), rays a
/// quarter metre wide from a forest's ground toward a point 0.016 rad off the
/// disc's centre (past the drift their width allows over the eight metres or
/// more to the pages' near plane) are answered by the pages (some partly let
/// through, which only the pages' filter gives) as the rays toward the
/// centre are, nineteen in twenty within a tenth of them, and with no disc
/// they are walked (none partly through); rays toward another sun 30 degrees
/// away, which no pages hold, are walked: their answers are the zero-width
/// walks', ray for ray, none partly through.
#[test]
fn pages_answer_rays_within_the_suns_disc_and_walk_another_suns() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.02, false);
    assert!(ground.len() > 1000, "{} ground points", ground.len());
    let sun = epoch_sun(&world);
    let across = sun.any_orthonormal_vector();
    // From the points a metre-wide ray leaves (the narrower from the same).
    let trace = |world: &World, dir: DVec3, width: f32| {
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&(p, n)| {
                let mut r = leaving(eye, p, n, dir, 1.0);
                r.cone = SceneRay::cone(width, 0.0, helio_frame_api::rays::stream::MASK_ALL);
                r
            })
            .collect();
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, &rays, None, 0).0
    };
    let partly = |h: &[SceneHit]| {
        h.iter()
            .filter(|h| h.t < 0.0 && h.through()[0] < 1.0)
            .count()
    };
    let off = (sun + across * 0.016).normalize();
    let centre = trace(&world, sun, 0.25);
    let inside = trace(&world, off, 0.25);
    let near = centre
        .iter()
        .zip(&inside)
        .filter(|(a, b)| (a.through()[0] - b.through()[0]).abs() <= 0.1)
        .count();
    eprintln!(
        "{} ground points: toward the centre {} partly through, 0.016 rad off {} partly through, {near} within a tenth of the centre's",
        ground.len(),
        partly(&centre),
        partly(&inside)
    );
    assert!(
        partly(&centre) > 0 && partly(&inside) > 0,
        "the pages answered no ray in the disc"
    );
    assert!(
        near * 20 >= ground.len() * 19,
        "{near} of {} near the centre's answers",
        ground.len()
    );
    // No disc: the same rays are past the drift, walked.
    world.chunks.set_sun_angular_radius(0.0);
    world.frame(gpu, &planet, &view, None);
    assert_eq!(
        partly(&trace(&world, off, 0.25)),
        0,
        "pages answered rays off a sun of no disc"
    );
    // Another sun: walked.
    let up = eye.normalize();
    let axis = sun.cross(up).normalize();
    let other = glam::DQuat::from_axis_angle(axis, 30f64.to_radians()).mul_vec3(sun);
    let (wide, exact) = (trace(&world, other, 1.0), trace(&world, other, 0.0));
    assert_eq!(partly(&wide), 0, "pages answered another sun's rays");
    for (k, (a, b)) in wide.iter().zip(&exact).enumerate() {
        assert_eq!((a.t, a.b), (b.t, b.b), "ray {k} toward another sun");
    }
}

/// A sun that has turned less than starts a new epoch: rays toward the far
/// side of its disc, further from the epoch's sun than the disc is wide, are
/// still answered by the pages, as they are under a still sun.
#[test]
fn a_turned_suns_disc_is_still_answered_by_the_pages() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.02, false);
    let before = epoch_sun(&world);
    let up = eye.normalize();
    let axis = before.cross(up).normalize();
    let turned = glam::DQuat::from_axis_angle(axis, 0.0018).mul_vec3(before);
    world.sun = turned.as_vec3();
    world.frame(gpu, &planet, &view, None);
    assert!(
        epoch_sun(&world).distance(before) < 1e-6,
        "the turn started a new epoch"
    );
    // 0.0199 from the sun, on the side away from the epoch's.
    let away = (turned - before).normalize();
    let edge = (turned + away * 0.0199).normalize();
    let trace = |dir: DVec3| {
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&(p, n)| {
                let mut r = leaving(eye, p, n, dir, 1.0);
                r.cone = SceneRay::cone(0.25, 0.0, helio_frame_api::rays::stream::MASK_ALL);
                r
            })
            .collect();
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, &rays, None, 0).0
    };
    let (centre, edge) = (trace(turned), trace(edge));
    let partly = |h: &[SceneHit]| {
        h.iter()
            .filter(|h| h.t < 0.0 && h.through()[0] < 1.0)
            .count()
    };
    let near = centre
        .iter()
        .zip(&edge)
        .filter(|(a, b)| (a.through()[0] - b.through()[0]).abs() <= 0.1)
        .count();
    assert!(
        partly(&edge) > 0,
        "the pages answered no ray at the disc's edge"
    );
    assert!(
        near * 20 >= ground.len() * 19,
        "{near} of {} near the centre's answers",
        ground.len()
    );
}

/// A turned sun's pages answer toward its disc only: under a disc of no
/// width, rays toward the sun the epoch was traced for are walked once the
/// sun has turned from it, and rays toward the sun now are still the pages'.
#[test]
fn a_turned_suns_pages_do_not_answer_toward_the_epochs_sun() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.0, false);
    let before = epoch_sun(&world);
    let up = eye.normalize();
    let axis = before.cross(up).normalize();
    let turned = glam::DQuat::from_axis_angle(axis, 0.0018).mul_vec3(before);
    world.sun = turned.as_vec3();
    world.frame(gpu, &planet, &view, None);
    assert!(
        epoch_sun(&world).distance(before) < 1e-6,
        "the turn started a new epoch"
    );
    let partly = |dir: DVec3| {
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&(p, n)| {
                let mut r = leaving(eye, p, n, dir, 1.0);
                r.cone = SceneRay::cone(0.25, 0.0, helio_frame_api::rays::stream::MASK_ALL);
                r
            })
            .collect();
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, &rays, None, 0)
            .0
            .iter()
            .filter(|h| h.t < 0.0 && h.through()[0] < 1.0)
            .count()
    };
    assert!(
        partly(turned) > 0,
        "the pages answered no ray toward the sun"
    );
    assert_eq!(partly(before), 0, "pages answered rays off the sun's disc");
}

/// Item 4. Rays of the pixels' visibility (`ORIGIN_SURFACE`) mark the pages
/// they read, one ray in four a frame, at the level their width reads
/// (`paged_occlusion`: texels at most half the width): metre-wide ones from
/// a forest's ground toward the sun mark pages of that level only; the same
/// rays saying no surface (GI's) mark none, nor do rays toward another sun.
/// The pages marked are traced once the world has drawn: reads there at that
/// footprint come from that level.
#[test]
fn surface_rays_ask_for_the_pages_they_read() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.0, false);
    let sun = epoch_sun(&world);
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    let finest = f64::from(pages.frame.info[0]);
    let width = 1.0f32;
    let want = ((0.5 * f64::from(width)) / finest).log2().floor().max(0.0) as u32;
    let side = helio_light_api::SUN_OCCLUSION_WINDOW;
    let marked = |world: &World, dir: DVec3, origin: u32| {
        // A frame first: its copy clears what the draw's pixels marked.
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&(p, n)| leaving(eye, p, n, dir, width))
            .collect();
        let rows = vec![SceneHit::ask(0, origin); rays.len()];
        common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            eye,
            &rays,
            Some(&rows),
            0,
        );
        let (header, words) = world.chunks.read_sun_requests().expect("drawn");
        assert!(header.is_valid(), "sun_requests header not stamped");
        let mut levels = std::collections::BTreeMap::new();
        for (w, &word) in words.iter().enumerate() {
            for b in 0..32 {
                if word & (1 << b) != 0 {
                    let bit = w as u32 * 32 + b;
                    *levels.entry(bit / (side * side)).or_insert(0usize) += 1;
                }
            }
        }
        levels
    };
    world.frame(gpu, &planet, &view, None);
    let asked = marked(&world, sun, SceneHit::ORIGIN_SURFACE);
    eprintln!("pages marked by level (the rays read level {want}): {asked:?}");
    assert!(!asked.is_empty(), "no page marked");
    assert!(
        asked.keys().all(|&l| l == want),
        "pages marked outside level {want}: {asked:?}"
    );
    world.frame(gpu, &planet, &view, None);
    assert!(
        marked(&world, sun, 0).is_empty(),
        "rays leaving no surface marked pages"
    );
    world.frame(gpu, &planet, &view, None);
    let up = eye.normalize();
    let other =
        glam::DQuat::from_axis_angle(sun.cross(up).normalize(), 30f64.to_radians()).mul_vec3(sun);
    assert!(
        marked(&world, other, SceneHit::ORIGIN_SURFACE).is_empty(),
        "another sun's rays marked pages"
    );
    // Traced once asked: the rays' own level answers them.
    for _ in 0..8 {
        let rays: Vec<SceneRay> = ground
            .iter()
            .map(|&(p, n)| leaving(eye, p, n, sun, width))
            .collect();
        let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            eye,
            &rays,
            Some(&rows),
            0,
        );
        world.frame(gpu, &planet, &view, None);
    }
    world.settle_sun_pages(gpu, &planet, &view);
    let pages = world.chunks.read_sun_occlusion().expect("drawn");
    // Where the rays read: a texel of that level up the sun from their origin.
    let texel = finest * f64::from(1u32 << want);
    let at_level = ground
        .iter()
        .filter_map(|&(p, n)| {
            let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                (p - eye).as_vec3().to_array(),
                0.0,
            ));
            let at = p + n * off + sun * texel - eye;
            pages.read(at.as_vec3().to_array(), [0.0; 3], 0.5 * width)
        })
        .filter(|r| r.level == want as usize)
        .count();
    eprintln!(
        "{at_level} of {} ground points read at level {want}",
        ground.len()
    );
    assert!(
        at_level * 20 >= ground.len() * 19,
        "{at_level} of {} read at level {want}",
        ground.len()
    );
}

/// Crossing a sun-occlusion page boundary between marking rays and readback
/// never aliases requested pages by one page: `sun_requests` carries the
/// `(epoch, frame, eye_pages)` header stamped when its bitset was cleared, and
/// `draw_sun_occlusion` decodes each readback against that header rather than
/// the new eye's pages.
#[test]
fn sun_requests_header_prevents_page_boundary_aliasing() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, mut view, eye, ground) = forest_ground(gpu, 0.0, false);
    let sun = epoch_sun(&world);
    let pages0 = world.chunks.read_sun_occlusion().expect("drawn");
    let finest = f64::from(pages0.frame.info[0]);
    let width = 1.0f32;
    let want = ((0.5 * f64::from(width)) / finest).log2().floor().max(0.0) as usize;
    let texel = finest * f64::from(1u32 << want);
    let page_m = f64::from(helio_light_api::SUN_OCCLUSION_PAGE) * texel;
    let right = DVec3::from_array([
        f64::from(pages0.frame.epochs[0].right[0]),
        f64::from(pages0.frame.epochs[0].right[1]),
        f64::from(pages0.frame.epochs[0].right[2]),
    ]);

    // Frame at `eye`: stamp header0, then mark level `want` via `RayClass::Occlusion`.
    world.frame(gpu, &planet, &view, None);
    let (header0, _) = world.chunks.read_sun_requests().expect("drawn");
    assert!(header0.is_valid(), "header0 must be valid");
    let rays: Vec<SceneRay> = ground
        .iter()
        .map(|&(p, n)| leaving(eye, p, n, sun, width))
        .collect();
    let rows = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
    common::trace_stream(
        gpu,
        &world.chunks,
        RayClass::Occlusion,
        eye,
        &rays,
        Some(&rows),
        0,
    );
    let (header_after_mark, words0) = world.chunks.read_sun_requests().expect("drawn");
    assert_eq!(
        header_after_mark, header0,
        "header must stay immutable during marking"
    );
    let side = helio_light_api::SUN_OCCLUSION_WINDOW as i32;
    let half = side / 2;
    let mut marked_pages = std::collections::BTreeSet::new();
    for (w, &word) in words0.iter().enumerate() {
        for b in 0..32u32 {
            if word & (1 << b) != 0 {
                let bit = (w as u32 * 32 + b) as i32;
                let level = (bit / (side * side)) as usize;
                if level == want {
                    let rem = bit % (side * side);
                    let dx = (rem % side) - half;
                    let dy = (rem / side) - half;
                    marked_pages.insert([
                        header0.eye_pages[want][0] + dx,
                        header0.eye_pages[want][1] + dy,
                    ]);
                }
            }
        }
    }
    assert!(
        !marked_pages.is_empty(),
        "expected marked pages at level {want}"
    );

    // Immediately step the eye by 1 full page width along `right` BEFORE the
    // next `draw_sun_occlusion` copies & reads back `o.requests`.
    view.eye = eye + right * page_m;
    world.frame(gpu, &planet, &view, None);
    let (header1, words1) = world.chunks.read_sun_requests().expect("drawn");
    assert!(header1.is_valid(), "header1 must be valid");
    assert_eq!(
        header1.eye_pages[want][0],
        header0.eye_pages[want][0] + 1,
        "eye should have crossed exactly +1 page along right"
    );
    assert!(
        words1.iter().all(|&w| w == 0),
        "new frame's request bitset should be cleared after copy"
    );

    // Let the readback complete and the planner trace the requested pages
    // without issuing any more occlusion rays at the shifted eye.
    world.settle_sun_pages(gpu, &planet, &view);
    let pages1 = world.chunks.read_sun_occlusion().expect("drawn");
    let at_level = ground
        .iter()
        .filter_map(|&(p, n)| {
            let off = f64::from(helio_frame_api::rays::stream::surface_offset(
                (p - eye).as_vec3().to_array(),
                0.0,
            ));
            // Relative to `view.eye` (the eye `pages1` was framed for).
            let at = p + n * off + sun * texel - view.eye;
            pages1.read(at.as_vec3().to_array(), [0.0; 3], 0.5 * width)
        })
        .filter(|r| r.level == want)
        .count();
    eprintln!(
        "after +1 page eye crossing: {at_level} of {} original ground points populated at level {want}",
        ground.len()
    );
    assert!(
        at_level * 20 >= ground.len() * 19,
        "page-boundary crossing aliased requests: only {at_level} of {} ground points populated at level {want}",
        ground.len()
    );
}

/// Item 2. A walk that ends short of its reach without meeting anything (out
/// of boxes, or off the cut) answers from the sun's pages past where it
/// stopped, never "lit": from a forest's ground under a solid roof 20 m up
/// toward the sun (chunks above it), zero-width rays walked one box at most
/// (`StreamTracer::with_boxes`) are stopped where the roof shadows every one
/// of nine walks about the point, as the full walk is, nineteen in twenty;
/// under open sky they stay lit as many.
#[test]
fn a_walk_out_of_boxes_answers_from_the_pages_past_it() {
    let Some(gpu) = gpu() else { return };
    let (world, _planet, _view, eye, ground) = forest_ground(gpu, 0.0, true);
    let sun = epoch_sun(&world);
    let across = sun.cross(eye.normalize()).normalize();
    let across2 = sun.cross(across).normalize();
    let mut offsets = vec![DVec3::ZERO];
    for k in 0..8 {
        let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
        offsets.push((across * a.cos() + across2 * a.sin()) * 0.5);
    }
    let rays = |pts: &[(DVec3, DVec3)]| -> Vec<SceneRay> {
        pts.iter()
            .map(|&(p, n)| leaving(eye, p, n, sun, 0.0))
            .collect()
    };
    let full = |rs: &[SceneRay]| {
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, rs, None, 0).0
    };
    let around: Vec<(DVec3, DVec3)> = ground
        .iter()
        .flat_map(|&(p, n)| offsets.iter().map(move |&o| (p + o, n)))
        .collect();
    let walks = full(&rays(&around));
    let lit = |h: &SceneHit| h.through()[0] >= 0.5;
    let (mut open, mut covered) = (Vec::new(), Vec::new());
    for (k, &g) in ground.iter().enumerate() {
        let w = &walks[k * offsets.len()..(k + 1) * offsets.len()];
        if w.iter().all(lit) {
            open.push(g);
        } else if !w.iter().any(lit) {
            covered.push(g);
        }
    }
    let short = |pts: &[(DVec3, DVec3)]| {
        common::trace_occlusion_in_boxes(gpu, &world.chunks, eye, &rays(pts), 1)
    };
    let stopped = short(&covered).iter().filter(|h| !lit(h)).count();
    let passed = short(&open).iter().filter(|h| lit(h)).count();
    eprintln!(
        "walked one box: {stopped} of {} covered points stopped, {passed} of {} open ones lit",
        covered.len(),
        open.len()
    );
    assert!(
        covered.len() >= 100 && open.len() >= 100,
        "{} covered, {} open",
        covered.len(),
        open.len()
    );
    assert!(
        stopped * 20 >= covered.len() * 19,
        "{stopped} of {} covered stopped",
        covered.len()
    );
    assert!(
        passed * 20 >= open.len() * 19,
        "{passed} of {} open lit",
        open.len()
    );
}

/// The cost fix of step 8a. A pixel of a surface the terrain does not hold
/// (a mesh's: grass 1 m over a forest's ground), however narrow, is answered
/// by the sun's pages at their finest texels past a walked band of two, as
/// the terrain's own shading lights mesh pixels, once the pages it asks for
/// are there: centimetre-wide rays saying they leave such a surface agree
/// with exact zero-width walks from the same points nineteen in twenty, some
/// partly through (the pages' filter); the same rays saying no surface are
/// still walked, ray for ray the exact walks.
#[test]
fn pixels_off_the_terrain_read_the_finest_pages() {
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.0, false);
    let sun = epoch_sun(&world);
    let up = eye.normalize();
    let blades: Vec<(DVec3, DVec3)> = ground.iter().map(|&(p, _)| (p + up, up)).collect();
    let rays = |width: f32| -> Vec<SceneRay> {
        blades
            .iter()
            .map(|&(p, n)| leaving(eye, p, n, sun, width))
            .collect()
    };
    let asked = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); blades.len()];
    let trace = |world: &World, rays: &[SceneRay], rows: Option<&[SceneHit]>| {
        common::trace_stream(gpu, &world.chunks, RayClass::Occlusion, eye, rays, rows, 0).0
    };
    for _ in 0..8 {
        trace(&world, &rays(0.01), Some(&asked));
        world.frame(gpu, &planet, &view, None);
    }
    world.settle_sun_pages(gpu, &planet, &view);
    let exact = trace(&world, &rays(0.0), None);
    let plain = trace(&world, &rays(0.01), None);
    let pixels = trace(&world, &rays(0.01), Some(&asked));
    for (k, (a, b)) in plain.iter().zip(&exact).enumerate() {
        assert_eq!(
            (a.t > 0.0, a.b),
            (b.t > 0.0, b.b),
            "ray {k} saying no surface"
        );
    }
    let lit = |h: &SceneHit| h.through()[0] >= 0.5;
    let agree = pixels
        .iter()
        .zip(&exact)
        .filter(|(a, b)| lit(a) == lit(b))
        .count();
    let partly = pixels
        .iter()
        .filter(|h| h.t < 0.0 && h.through()[0] < 1.0)
        .count();
    eprintln!(
        "{} points 1 m up: {agree} agree with the exact walks, {partly} partly through",
        blades.len()
    );
    assert!(partly > 0, "the pages answered no pixel off the terrain");
    assert!(
        agree * 20 >= blades.len() * 19,
        "{agree} of {} agree",
        blades.len()
    );
}

/// Near pixels' rays toward the sun walk their first metres and take the sun's
/// pages past that (chunk_draw.wgsl `banded_occlusion`), and answer as rays
/// that walk all the way do: from a forest's ground, with a solid roof 20 m up
/// toward the sun, under the Sun's disc, sixteen rays a point toward points of
/// the disc. The light of all of them differs by a hundredth at most, and that
/// of a point's sixteen by a quarter at most in 97 of a hundred points: the
/// penumbra is the walked one's. The walked answers are the same rays', before
/// anything asked for their pages.
#[test]
fn near_sun_rays_take_the_pages_past_their_first_metres() {
    const RAYS: usize = 16;
    let Some(gpu) = gpu() else { return };
    let (mut world, planet, view, eye, ground) = forest_ground(gpu, 0.0046, true);
    let sun = epoch_sun(&world);
    let mut next = units(0x3c6e_f372_fe94_f82b);
    let rays: Vec<SceneRay> = ground
        .iter()
        .flat_map(|&g| std::iter::repeat_n(g, RAYS))
        .map(|(p, n)| leaving(eye, p, n, (sun + next() * 0.0045).normalize(), 0.01))
        .collect();
    let asked = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
    let trace = |world: &World| {
        let class = RayClass::Occlusion;
        common::trace_stream(gpu, &world.chunks, class, eye, &rays, Some(&asked), 0).0
    };
    let walked = trace(&world);
    for _ in 0..24 {
        trace(&world);
        world.frame(gpu, &planet, &view, None);
    }
    world.settle_sun_pages(gpu, &planet, &view);
    let paged = trace(&world);
    let answered = |hits: &[SceneHit]| {
        hits.iter()
            .filter(|h| h.t > 0.0 || h.far_answered())
            .count()
    };
    let light = |h: &SceneHit| if h.t > 0.0 { 0.0 } else { h.through()[0] };
    // Met past where the walk ends now, and how far: a page holds what stands
    // nearest the sun (a roof's top), the walk what it meets first (its foot).
    let far: Vec<(f32, f32)> = walked
        .iter()
        .zip(&paged)
        .filter(|(a, b)| a.t > 7.0 && b.t > 0.0)
        .map(|(a, b)| (a.t, b.t))
        .collect();
    let near = far.iter().filter(|(a, b)| *b >= 0.9 * a).count();
    let far = far.len();
    let mean = |hits: &[SceneHit]| hits.iter().map(light).sum::<f32>() / hits.len() as f32;
    let (mut close, mut soft) = (0, 0);
    for (a, b) in walked.chunks(RAYS).zip(paged.chunks(RAYS)) {
        let (a, b) = (mean(a), mean(b));
        close += usize::from((a - b).abs() <= 0.25);
        soft += usize::from(a > 0.0 && a < 1.0);
    }
    let points = ground.len();
    eprintln!(
        "{points} points, {soft} partly lit: walked {:.4}, by the pages {:.4}; {close} within a quarter; {} of {} rays answered; {far} met past 7 m, {near} of them as far or farther",
        mean(&walked),
        mean(&paged),
        answered(&paged),
        rays.len(),
    );
    assert!(soft > 50 && far > 10_000, "{soft} soft points, {far} rays");
    assert!(near * 10 >= far * 9, "{near} of {far} nearer than walked");
    assert!(answered(&paged) * 10 >= rays.len() * 9);
    assert!((mean(&walked) - mean(&paged)).abs() <= 0.01);
    assert!(close * 100 >= points * 97, "{close} of {points}");
}

/// What a world costs from nothing to its settled view, as a host that has
/// just opened a level pays it (Earth with its features, the engine's
/// capacity and residency settings, 1280x720 from the ground): making the
/// world (on the frame thread), the wait for its pipelines, the first chunk
/// drawn, the settled view, and the longest frame's CPU on the way. A
/// measurement: `--ignored --nocapture load_in`.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn load_in_from_a_new_world() {
    let Some(gpu) = gpu() else { return };
    let started = std::time::Instant::now();
    let planet = Planet::new(PlanetRecipe {
        terrain: helio_pass_voxel_planet::layers::TerrainLayers::earth().source(7),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::earth().grow(0.1, 7),
        ..PlanetRecipe::default()
    })
    .unwrap();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    eprintln!("LOADIN the CPU world built in {:.0} ms", ms(started));
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [1280, 720]);
    let config = ResidencyConfig::default();
    // As a host makes it: the world and its volume in one frame's prepare,
    // their pipelines compiling off the frame while frames go on.
    let made = std::time::Instant::now();
    let mut chunks = ChunkWorld::with_capacity(&gpu.device, &gpu.queue, Capacity::default());
    chunks.add_volume(
        0,
        &planet,
        helio_pass_voxel_planet::VolumeTransform::IDENTITY,
    );
    let make = ms(made);
    let mut world = World {
        chunks,
        frame: 0,
        sun: Vec3::new(0.3, 0.8, 0.4).normalize(),
        scene_depth: None,
        sun_occlusion: false,
        jitter: None,
        velocity: DVec3::ZERO,
        last: None,
        spent: [0.0; 4],
    };
    let (mut waiting_frames, mut longest_waiting) = (0u64, 0.0f64);
    let (mut ready, mut first, mut longest, mut cpu) = (None, None, (0.0f64, 0u64), 0.0f64);
    let mut generated = Vec::new();
    loop {
        let frame = std::time::Instant::now();
        let stats = world.frame_with(gpu, &planet, &view, &config);
        let took = ms(frame);
        if took > longest.0 {
            longest = (took, world.frame);
        }
        cpu = cpu.max(stats.cpu_ms.iter().sum());
        if ready.is_none() {
            if world.chunks.pipelines_ready() {
                ready = Some((ms(made), world.frame));
            } else {
                // Frames while the pipelines compile: what a host's frame
                // thread (and whatever else shares its device) pays.
                waiting_frames += 1;
                longest_waiting = longest_waiting.max(took);
                longest = (0.0, 0);
            }
        }
        let count = world.chunks.chunk_count();
        if first.is_none() && count > 0 {
            first = Some((ms(made), world.frame));
        }
        if world.frame.is_multiple_of(30) {
            generated.push((ms(made) as u64, count));
        }
        if world.chunks.settled() {
            break;
        }
        if ready.is_none() {
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
        assert!(made.elapsed().as_secs() < 300, "the view did not settle");
    }
    let (ready, first) = (ready.unwrap(), first.unwrap());
    eprintln!(
        "LOADIN world made in {make:.1} ms (frame thread); pipelines ready at {:.0} ms (frame {}); first chunk at {:.0} ms (frame {}); settled at {:.0} ms (frame {}), {} chunks; longest frame {:.1} ms (frame {}); longest update CPU {cpu:.2} ms",
        ready.0,
        ready.1,
        first.0,
        first.1,
        ms(made),
        world.frame,
        world.chunks.chunk_count(),
        longest.0,
        longest.1,
    );
    eprintln!(
        "LOADIN while the pipelines compiled: {waiting_frames} frames, the longest {longest_waiting:.1} ms"
    );
    eprintln!("LOADIN chunks resident by time (ms, chunks): {generated:?}");
}

/// How long coarse blocks stay after a fast flight elsewhere: from the
/// ground up to 130 km in two seconds, over by 300 km in two, down to the
/// ground in three, by the clock (what a frame costs is part of it). Prints,
/// for each quarter second, the longest frame and its parts, how old the plan
/// was and the share of the nodes in view that were coarser than wanted; when
/// the last of them went after the landing; and, over the flight, how many
/// levels too coarse what the view shows was (its hits read back ten times a
/// second, off the clock). A measurement: `--ignored --nocapture
/// coarse_ground`.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn coarse_ground_after_a_fast_flight() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        terrain: helio_pass_voxel_planet::layers::TerrainLayers::earth().source(7),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::earth().grow(0.1, 7),
        ..PlanetRecipe::default()
    })
    .unwrap();
    let size = [1280, 720];
    let from = ground_view(&planet, land(&planet, 4, 0.37, 0.61), size);
    let start = from.eye.normalize();
    let side = start.any_orthonormal_vector();
    let angle = 300_000.0 / from.eye.length();
    let (over_ground, top) = (2.0, 130_000.0f64);
    // The ground's height along the way, asked before the flight: a point
    // nobody was near makes its regions first, far longer than a frame.
    let up_at = |across: f64| start * (angle * across).cos() + side * (angle * across).sin();
    let steps = 64usize;
    let ground: Vec<f64> = (0..=steps)
        .map(|i| {
            let up = up_at(i as f64 / steps as f64);
            planet.surface_point(up, 0.0).length()
        })
        .collect();
    let ground_at = |across: f64| {
        let place = across * steps as f64;
        let i = (place as usize).min(steps - 1);
        ground[i] + (ground[i + 1] - ground[i]) * (place - i as f64)
    };
    let at = |t: f64| {
        let climb = |t: f64| over_ground * (top / over_ground).powf(t.clamp(0.0, 1.0));
        let height = climb(t / 2.0).min(climb((7.0 - t) / 3.0));
        let across = ((t - 2.0) / 2.0).clamp(0.0, 1.0);
        let up = up_at(across);
        let ahead = side * (angle * across).cos() - start * (angle * across).sin();
        let eye = up * (ground_at(across) + height);
        // Down at the ground while high, level at it.
        let down = 0.1 + 0.8 * (height / 2_000.0).min(1.0);
        View::new(eye, (ahead - up * down).as_vec3(), size)
    };
    let mut chunks = ChunkWorld::with_capacity(&gpu.device, &gpu.queue, Capacity::default());
    chunks.add_volume(
        0,
        &planet,
        helio_pass_voxel_planet::VolumeTransform::IDENTITY,
    );
    let mut world = World {
        chunks,
        frame: 0,
        sun: Vec3::new(0.3, 0.8, 0.4).normalize(),
        scene_depth: None,
        sun_occlusion: false,
        jitter: None,
        velocity: DVec3::ZERO,
        last: None,
        spent: [0.0; 4],
    };
    let config = ResidencyConfig::default();
    let started = std::time::Instant::now();
    while !world.chunks.settled() {
        world.frame_with(gpu, &planet, &at(0.0), &config);
        assert!(started.elapsed().as_secs() < 300, "the view did not settle");
    }
    world.chunks.take_timings();
    let (mut began, mut slot) = (std::time::Instant::now(), 0);
    let pixel = 2.0 * f64::from((FOV_Y * 0.5).tan()) / f64::from(size[1]);
    // Levels too coarse, summed over the seconds, the last time some of the
    // view was half a level so, and when that was last read.
    let (mut levels, mut last_coarse, mut read) = (0.0, 0.0f64, 0.0);
    let (mut frames, mut longest, mut parts, mut coarse, mut age) =
        (0u32, 0.0f64, [0.0; 6], 0.0f64, 0);
    let (mut spent, mut grew) = ([0.0; 4], 0.0);
    let mut fine_since = None;
    let (mut last, mut eye, mut seen_coarse) = (0.0, at(0.0).eye, 0.0);
    loop {
        let t = began.elapsed().as_secs_f64();
        // As `ChunkPass` paces it on a 60 Hz display.
        let share = pass::generation_share(Some(1000.0 / 60.0), Some(t - last), seen_coarse);
        let config = ResidencyConfig {
            generate_ms: config.generate_ms.map(|ms| ms * share),
            ..config
        };
        let view = at(t);
        world.velocity = (view.eye - eye) / (t - last).max(1e-3);
        let stats = world.frame_with(gpu, &planet, &view, &config);
        (last, eye, seen_coarse) = (t, view.eye, stats.coarse_share);
        let took = (began.elapsed().as_secs_f64() - t) * 1e3;
        if t - read >= 0.1 {
            let off = std::time::Instant::now();
            let hits = world.chunks.read_hits();
            let over: Vec<f64> = hits
                .iter()
                .flatten()
                .filter(|h| h.level > 0)
                .map(|h| planet.grid().level_size(h.level) / (h.distance * pixel))
                .filter(|px| *px > 1.0)
                .collect();
            let over_levels: f64 = over.iter().map(|px| px.log2()).sum();
            levels += over_levels / hits.len() as f64 * (t - read);
            // (A thousandth of the view: the odd grazing cell is no block.)
            if over.iter().filter(|px| **px > 1.5).count() * 1000 > hits.len() {
                last_coarse = t;
            }
            read = t;
            began += off.elapsed();
        }
        if took > longest {
            (longest, parts) = (took, stats.cpu_ms);
            (spent, grew) = (world.spent, stats.grow_ms);
        }
        frames += 1;
        coarse = coarse.max(stats.coarse_share);
        age = age.max(stats.plan_age);
        if t < 7.0 || stats.coarse_share > 0.0 || stats.requests > 0 {
            fine_since = None;
        } else if fine_since.is_none() {
            fine_since = Some(t - 7.0);
        }
        if (t * 4.0) as u32 > slot {
            let cpu = parts.map(|v| (v * 10.0).round() / 10.0);
            eprintln!(
                "COARSE {:5.2} s: {frames:3} frames, longest {longest:6.1} ms (CPU parts {cpu:?}), plan {age} frames old, {:5.1}% coarse, {} waiting; largest cell {:.1} px at level {}, wanted {:.2} times as large; {levels:.3} levels s so far",
                f64::from(slot) / 4.0,
                100.0 * coarse,
                stats.requests,
                stats.worst_px,
                stats.worst.map_or(0, |f| f.level),
                stats.scale,
            );
            eprintln!(
                "COARSE         that frame: update {:.1}, draw recorded {:.1}, submit {:.1}, wait {:.1} ms (pools grown in {grew:.1}); {} slots, {:?} leaf pages, {} chunks generated of {}",
                spent[0], spent[1], spent[2], spent[3], stats.chunk_slots, stats.leaf_pages, stats.generated_chunks, stats.budget,
            );
            slot = (t * 4.0) as u32;
            // The GPU's side: of the frames whose times came back since, the
            // longest generation and the longest draw.
            let timed = world.chunks.take_timings();
            type Part = fn(&helio_pass_voxel_planet::chunks::FrameTimings) -> f64;
            let parts: [(&str, Part); 2] = [("generation", |f| f.generate), ("draw", |f| f.draw)];
            for (what, ms) in parts {
                if let Some(f) = timed.iter().max_by(|a, b| ms(a).total_cmp(&ms(b))) {
                    eprintln!(
                        "COARSE         GPU: longest {what} (frame {}): generation {:.1} ms for {} tiles {:.1?} and {} chunks {:.1?}; draw {:.1} ms (seed {:.1}), shade {:.1}",
                        f.frame, f.generate, f.tiles, f.tile_stages, f.chunks, f.stages, f.draw, f.seed, f.shade,
                    );
                }
            }
            (frames, longest, coarse, age) = (0, 0.0, 0.0, 0);
        }
        if fine_since.is_some_and(|f| t - 7.0 > f + 1.0) || t > 120.0 {
            break;
        }
    }
    eprintln!(
        "COARSE as fine as wanted {fine_since:.2?} s after the landing; the view {levels:.3} levels s too coarse, until {:.2} s after it",
        last_coarse - 7.0
    );
}

/// While ground is wanted, what the view shows is counted and comes back
/// (`chunks::shown`): the footprints of the frame's hits, over the share of the
/// view the hits cover. At rest nothing is counted.
#[test]
fn what_the_view_shows_is_counted_while_ground_is_wanted() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [640, 360]);
    let mut world = World::new(gpu, &planet);
    world.settle(gpu, &planet, &view);
    // What the last frames with ground wanted counted comes back.
    for _ in 0..8 {
        world.frame(gpu, &planet, &view, None);
    }
    for _ in 0..8 {
        let stats = world.frame(gpu, &planet, &view, None);
        assert_eq!(stats.shown, None, "counted at rest");
    }

    let turned = View::new(view.eye, -view.forward, view.size);
    let mut counts = Vec::new();
    let mut patience = Patience::new();
    while counts.is_empty() || !world.chunks.settled() {
        let stats = world.frame(gpu, &planet, &turned, None);
        counts.extend(stats.shown);
        patience.wait(&world.chunks, &stats);
    }
    let hits = world.chunks.read_hits();
    let hit = hits.iter().flatten().count() as f32 / hits.len() as f32;
    let chunks: std::collections::HashSet<_> = hits
        .iter()
        .flatten()
        .map(|h| (h.level, [h.cell.i, h.cell.j].map(|c| c.div_euclid(64))))
        .collect();
    let (footprints, share) = *counts.last().unwrap();
    eprintln!(
        "{} counts; the last: {footprints} footprints over {share:.3} of the view; {} over {hit:.3} hit",
        counts.len(),
        chunks.len()
    );
    assert!((share - hit).abs() < 0.03, "{share} of the view, {hit} hit");
    assert!(footprints > 10 && footprints <= chunks.len() * 3 / 2);
}

/// A planner whose thread ends (a panic in it) is started again: the world
/// hands it every volume as new and the view streams back in to the same
/// hits. It used to keep the cut it had and never stream again.
#[test]
fn a_planner_that_dies_is_started_again_and_the_view_comes_back() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let mut world = World::new(gpu, &planet);
    let before = world.settle(gpu, &planet, &view);
    let chunks = world.chunks.chunk_count();
    assert!(chunks > 0 && world.chunks.planner_restarts() == 0);

    world.chunks.fail_planner();
    let after = world.settle(gpu, &planet, &view);
    assert_eq!(world.chunks.planner_restarts(), 1);
    assert!(!world.chunks.planner_stopped());
    let hit = before.iter().filter(|h| h.is_some()).count();
    let same = before
        .iter()
        .zip(&after)
        .filter(|(a, b)| a.is_some() && a.map(|h| h.cell) == b.map(|h| h.cell))
        .count();
    assert!(hit > 1000, "{hit} pixels hit");
    assert!(
        same * 1000 >= hit * 995,
        "{same} of {hit} hits came back the same"
    );
    // And it goes on streaming: another view settles too.
    let turned = View::new(view.eye, -view.forward, view.size);
    world.settle(gpu, &planet, &turned);
    assert!(world.chunks.chunk_count() > 0);

    // A planner that keeps dying is given up on, and said so.
    for _ in 0..4 {
        world.chunks.fail_planner();
        world.frame(gpu, &planet, &view, None);
    }
    assert!(world.chunks.planner_stopped());
    assert_eq!(world.chunks.planner_restarts(), 3);
}

/// A rebuilt graph's pass keeps the running world unless the memory limits
/// changed: a world's pools are bounded by the capacity it was made with, so
/// a changed limit takes effect in a new one.
#[test]
fn a_rebuilt_pass_keeps_the_world_unless_its_capacity_changed() {
    use helio_core::RenderPass;
    use helio_pass_voxel_planet::chunks::pass::ChunkPass;
    use helio_pass_voxel_planet::engine::PlanetFrame;

    let Some(gpu) = gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel capacity");
        return;
    };
    let planet = std::sync::Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let frame = PlanetFrame::single(planet, Vec3::Y);
    let pass = |capacity| ChunkPass::new(ResidencyConfig::default()).with_capacity(capacity);

    let mut running = pass(TEST_CAPACITY);
    running.precompile(&gpu.device, &gpu.queue, &frame);
    assert!(running.has_world());

    let mut same = pass(TEST_CAPACITY);
    assert!(same.inherit_persistent_state(&mut running));
    assert!(same.has_world() && !running.has_world());

    let fewer = Capacity {
        chunks: TEST_CAPACITY.chunks / 2,
        ..TEST_CAPACITY
    };
    let mut changed = pass(fewer);
    assert!(!changed.inherit_persistent_state(&mut same));
    assert!(
        !changed.has_world() && !same.has_world(),
        "the old world goes before the new one is made"
    );
    changed.precompile(&gpu.device, &gpu.queue, &frame);
    assert!(changed.has_world());
}

/// The terrain's texture feedback (`ChunkWorld::record_scene_demand`, the
/// frame's `Slot::Feedback`): a texture only the terrain shows is noted, at the
/// mip its nearest pixel reads it at, and a texture no face uses is not. The
/// face's material rows are the scene's: every voxel material shows row 0,
/// whose base colour is slot 1 (1024 texels), a tile of one voxel; slot 2 is
/// loaded and unused. The shader picks one pixel of each 4x4 block a frame, so
/// 16 frames visit every pixel and the buffer holds the finest of them all,
/// which the test computes from the hits: a texel is `texture / tile_px` of a
/// pixel, the level its half-pixel read (`scene_sample`) takes, less nothing
/// (unclamped: a texture too coarse says so with a negative level).
#[test]
fn scene_demand_notes_the_terrain_textures_at_the_level_the_nearest_pixel_reads_them() {
    use helio_pass_voxel_planet::chunks::scene::SceneMaterialInputs;

    const BIAS: i64 = 16;
    const UNSEEN: u32 = u32::MAX;
    let Some(gpu) = common::bindless_gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel texture demand");
        return;
    };
    if helio_pass_voxel_planet::chunks::scene::texture_capacity(&gpu.device).is_none() {
        assert!(
            std::env::var_os("PULSAR_REQUIRE_GPU").is_none_or(|v| v != "1"),
            "PULSAR_REQUIRE_GPU=1 and the device has no texture binding arrays"
        );
        eprintln!("GPU_VALIDATION_SKIPPED_NO_BINDING_ARRAYS: voxel texture demand");
        return;
    }
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [320, 180]);
    let mut world = World::new(gpu, &planet);

    let (materials, views, sampler) = scene_textures(gpu);
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    world.chunks.set_appearance(
        VolumeId(0),
        &planet.field().appearance(),
        &every_material_shows(0),
    );
    let entries = helio_mats::create_identity_entries(&gpu.device, view_refs.len().max(1));
    let graph_textures = helio_mats::create_empty_graph_textures(&gpu.device);
    let inputs = || SceneMaterialInputs {
        materials: &materials,
        texture_views: &view_refs,
        sampler: &sampler,
        entries: &entries,
        graph_textures: &graph_textures,
        version: (1, 1),
    };

    let hits = world.settle(gpu, &planet, &view);
    let demand = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test texture demand"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&demand, 0, bytemuck::cast_slice(&[UNSEEN; 4]));
    // The table's feedback parameters (`helio_mats::TextureFeedbackParams`): the pass
    // follows its sweep, which names a texel of each block a run; 16 runs of the
    // default 4x4 block visit them all.
    let layout = helio_mats::FeedbackLayout::default();
    let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test texture feedback parameters"),
        size: std::mem::size_of::<helio_mats::feedback::TextureFeedbackParams>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for run in 0..u64::from(layout.block_texels()) {
        world.frame(gpu, &planet, &view, None);
        let origin =
            helio_mats::feedback::origin(helio_mats::SamplePattern::Bayer, layout.divisor, run);
        gpu.queue.write_buffer(
            &params,
            0,
            bytemuck::bytes_of(&helio_mats::feedback::TextureFeedbackParams::new(
                origin,
                layout,
                helio_mats::FeedbackConfig::default(),
            )),
        );
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let recorded = world.chunks.record_scene_demand(
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            &demand,
            &params,
            layout.divisor,
            Some(inputs()),
        );
        gpu.queue.submit([encoder.finish()]);
        assert!(recorded, "a settled world showing scene materials records");
    }
    let words = read_words(gpu, &demand);

    // The finest level any pixel reads slot 1 at, from the hits.
    let view_proj = view.view_proj(&planet);
    let voxel = planet.grid().voxel_size();
    let mut finest = i64::MAX;
    let [w, h] = view.size;
    for y in 0..h {
        for x in 0..w - 1 {
            let Some(hit) = hits[(y * w + x) as usize] else {
                continue;
            };
            let step = view.pixel_dir(view_proj, x + 1, y) - view.pixel_dir(view_proj, x, y);
            let pixel_m = hit.distance * step.length();
            let level = ((1024.0 * pixel_m / voxel).log2() - 1.0).floor() as i64;
            finest = finest.min(level);
        }
    }
    assert!(finest != i64::MAX, "the view shows terrain");
    let noted = i64::from(words[1]) - BIAS;
    eprintln!("slot 1 noted at level {noted}, the hits' finest {finest}; words {words:?}");
    assert_ne!(words[1], UNSEEN, "the terrain's texture was noted");
    assert!(
        (noted - finest).abs() <= 1,
        "noted level {noted}, the nearest pixel reads {finest}"
    );
    assert_eq!(words[0], UNSEEN, "the fallback slot is no face's texture");
    assert_eq!(words[2], UNSEEN, "a loaded texture no face uses is unseen");
}

/// Every voxel material's faces showing scene material row `row`, a texture a
/// voxel.
fn every_material_shows(row: u32) -> Vec<helio_pass_voxel_planet::engine::MaterialTextures> {
    use helio_pass_voxel_planet::engine::{MaterialFace, MaterialTextures, MATERIALS};
    (0..MATERIALS as u32)
        .map(|material| MaterialTextures {
            material,
            faces: [MaterialFace { row, colour: None }; 3],
            tile_m: 0.0,
            scatter: false,
        })
        .collect()
}

/// The scene's materials of the texture demand tests: one row whose base colour
/// is slot 1, and three textures (slot 0 the white 1x1 fallback, slot 1 of 1024
/// texels, slot 2 of 256 that no face uses) with the table's sampler.
fn scene_textures(gpu: &Gpu) -> (wgpu::Buffer, Vec<wgpu::TextureView>, wgpu::Sampler) {
    let none = helio_mats::GpuMaterial::NO_TEXTURE;
    let row = helio_mats::GpuMaterial {
        base_color: [1.0; 4],
        emissive: [0.0; 4],
        roughness_metallic: [0.5, 0.0, 1.5, 0.0],
        tex_base_color: 1,
        tex_normal: none,
        tex_roughness: none,
        tex_emissive: none,
        tex_occlusion: none,
        workflow: 0,
        flags: 0,
        material_class: 0,
        class_params: [0.0; 4],
    };
    let materials = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test scene materials"),
        size: std::mem::size_of::<helio_mats::GpuMaterial>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&materials, 0, bytemuck::bytes_of(&row));
    let views = [1u32, 1024, 256]
        .iter()
        .map(|&size| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("test scene texture"),
                    size: wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        })
        .collect();
    (
        materials,
        views,
        gpu.device.create_sampler(&Default::default()),
    )
}
/// What the terrain's texture feedback costs a frame, by view size
/// (`cargo test --release -p helio-pass-voxel-planet --test chunks --
/// --ignored --nocapture scene_demand_cost`): 64 records in one submission
/// against 64 empty compute passes, GPU and driver together, median of 9. It
/// follows the pixels of the view (a sixteenth of them), nothing else.
#[test]
#[ignore = "a measurement"]
fn scene_demand_cost() {
    use helio_pass_voxel_planet::chunks::scene::SceneMaterialInputs;

    let Some(gpu) = common::bindless_gpu() else {
        return;
    };
    if helio_pass_voxel_planet::chunks::scene::texture_capacity(&gpu.device).is_none() {
        return;
    }
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let (materials, views, sampler) = scene_textures(gpu);
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let demand = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test texture demand"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test texture feedback parameters"),
        size: std::mem::size_of::<helio_mats::feedback::TextureFeedbackParams>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let time = |submit: &dyn Fn(&mut wgpu::CommandEncoder)| {
        let mut samples: Vec<f64> = (0..9)
            .map(|_| {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                submit(&mut encoder);
                let started = std::time::Instant::now();
                gpu.queue.submit([encoder.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                started.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[4]
    };
    for size in [[320u32, 180], [480, 270], [640, 360]] {
        let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), size);
        let mut world = World::new(gpu, &planet);
        world.chunks.set_appearance(
            VolumeId(0),
            &planet.field().appearance(),
            &every_material_shows(0),
        );
        world.settle(gpu, &planet, &view);
        let entries = helio_mats::create_identity_entries(&gpu.device, view_refs.len().max(1));
        let graph_textures = helio_mats::create_empty_graph_textures(&gpu.device);
        let inputs = || SceneMaterialInputs {
            materials: &materials,
            texture_views: &view_refs,
            sampler: &sampler,
            entries: &entries,
            graph_textures: &graph_textures,
            version: (1, 1),
        };
        let empty = time(&|encoder| {
            for _ in 0..64 {
                drop(encoder.begin_compute_pass(&Default::default()));
            }
        });
        let recorded = time(&|encoder| {
            let mut recorder = helio_core::CommandRecorder::from_encoder(encoder);
            for _ in 0..64 {
                assert!(world.chunks.record_scene_demand(
                    &mut recorder,
                    &demand,
                    &params,
                    4,
                    Some(inputs())
                ));
            }
        });
        eprintln!(
            "scene demand {}x{}: {:.1} us a record over an empty pass ({recorded:.0} us for 64, {empty:.0} us empty)",
            size[0],
            size[1],
            (recorded - empty) / 64.0
        );
    }
}

/// What level changes do to a moving picture: at every step of a flight the
/// same view is drawn twice, so what differs is only the levels'. Prints
/// the mean and worst share of the light that jumps in a frame, and the
/// share of the pixels that jump visibly.
#[test]
#[ignore = "a report to read; needs a GPU"]
fn level_changes_seen_in_flight() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let ground = ground_view(&planet, land(&planet, 1, 0.53, 0.47), [480, 270]);
    let up = planet.grid().up(ground.eye);
    let ahead = (ground.forward.as_dvec3() - up * ground.forward.as_dvec3().dot(up)).normalize();
    for (name, step) in [("flight", 0), ("descent", 1)] {
        let mut world = World::new(gpu, &planet);
        let at = |t: f64| {
            let (over, along) = if step == 0 {
                (60.0, 400.0 * t)
            } else {
                (60.0 * 40f64.powf(1.0 - t), 0.0)
            };
            let p = ground.eye + ahead * along;
            let height = planet.surface_point(p, 0.0).length() + over;
            let eye = p.normalize() * height;
            View::new(eye, (ahead - up * 0.35).as_vec3(), ground.size)
        };
        let config = |v: &View| ResidencyConfig {
            footprints_per_frame: 48,
            ..v.config()
        };
        world.settle(gpu, &planet, &at(0.0));
        let light = |p: &[u8; 4]| {
            (0.3 * f32::from(p[0]) + 0.6 * f32::from(p[1]) + 0.1 * f32::from(p[2])) / 255.0
        };
        let (mut mean, mut worst, mut jumps, mut most) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let steps = 60;
        for n in 1..=steps {
            let view = at(f64::from(n) / f64::from(steps));
            let mut shot = || {
                world.chunks.set_frame_seconds(1.0 / 60.0);
                world.frame_with(gpu, &planet, &view, &config(&view));
                read_rgba8(gpu, &world.chunks.targets().unwrap().colour)
            };
            let (a, b) = (shot(), shot());
            let d: Vec<f32> = a
                .iter()
                .zip(&b)
                .map(|(a, b)| (light(a) - light(b)).abs())
                .collect();
            let m = d.iter().map(|v| f64::from(*v)).sum::<f64>() / d.len() as f64;
            let j = d.iter().filter(|v| **v > 0.05).count() as f64 / d.len() as f64;
            mean += m / f64::from(steps);
            jumps += j / f64::from(steps);
            (worst, most) = (worst.max(m), most.max(j));
        }
        println!("LEVEL CHANGES {name}: light mean {:.3}% worst {:.3}%, pixels jumping mean {:.2}% worst {:.2}%", 100.0 * mean, 100.0 * worst, 100.0 * jumps, 100.0 * most);
    }
}

/// A game started in the editor draws at once with what the viewport's
/// renderer has compiled, its ray kernels too: a second world on the device
/// is ready without a wait (seconds of missing shadows otherwise), and
/// settles drawing through the first's pipelines.
#[test]
fn a_second_world_on_a_device_compiles_nothing_again() {
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let editor = ray_world(gpu, &planet);
    let mut chunks = ChunkWorld::with_capacity(&gpu.device, &gpu.queue, TEST_CAPACITY);
    chunks.want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    chunks.add_volume(
        0,
        &planet,
        helio_pass_voxel_planet::VolumeTransform::IDENTITY,
    );
    assert!(chunks.pipelines_ready() && chunks.ray_pipelines_ready());
    let mut game = World {
        chunks,
        frame: 0,
        ..editor
    };
    let view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), [160, 90]);
    let config = ResidencyConfig::default();
    let from = std::time::Instant::now();
    while !game.chunks.settled() {
        game.frame_with(gpu, &planet, &view, &config);
        assert!(from.elapsed().as_secs() < 300, "the view did not settle");
    }
    assert!(game.chunks.chunk_count() > 0);
}

/// What the terrain's occlusion kernel costs on the pixels' own sun rays: a
/// ray from every pixel of a view 1.7 m over the ground (the direct pass's:
/// off the drawn face by the contract's offset, as wide as the pixel there,
/// toward a point of the sun's disc), under suns 50 and 15 degrees up. Timed
/// apart: the rays the pages answer past their band (as wide as the finest
/// texel) and the narrower ones, walked whole; those cut after a few boxes
/// (`with_boxes`: how far the walks go), and ended at once (their entry); and
/// the rays in 8x8 blocks of pixels rather than along the lines. GPU
/// timestamps, medians of twelve. A report: ignored.
#[test]
#[ignore = "a measurement to read, not a check; needs a GPU"]
fn pixel_sun_rays_cost() {
    use helio_frame_api::rays::stream::{unpack_unit, Stream, StreamBuffers, TracerId};
    use helio_pass_voxel_planet::chunks::rays::{StreamBindings, StreamTracer};
    let Some(gpu) = gpu() else { return };
    let planet = Planet::new(PlanetRecipe {
        terrain: helio_pass_voxel_planet::layers::TerrainLayers::earth().source(7),
        features: helio_pass_voxel_planet::feature_recipe::FeatureRecipe::earth().grow(0.1, 7),
        ..PlanetRecipe::default()
    })
    .unwrap();
    let size = [1280u32, 720];
    let up = land(&planet, 4, 0.37, 0.61);
    let side = up.any_orthonormal_vector();
    for (degrees, moving) in [(50.0f64, false), (32.0, false), (15.0, false), (32.0, true)] {
        let mut view = ground_view(&planet, land(&planet, 4, 0.37, 0.61), size);
        let mut eye = view.eye;
        let a = degrees.to_radians();
        let sun = (up * a.sin() + (side * 0.6 + up.cross(side) * 0.8) * a.cos()).normalize();
        let mut world = ray_world_with(gpu, &planet, Capacity::default());
        world.sun = sun.as_vec3();
        world.sun_occlusion = true;
        world.settle(gpu, &planet, &view);
        world.settle_sun_pages(gpu, &planet, &view);
        let mut next = units(0xbb67_ae85_84ca_a73b);
        let mut pixel_rays = |world: &World, view: &View| {
            let eye = view.eye;
            let m = view.view_proj(&planet);
            let first: Vec<SceneRay> = (0..size[0] * size[1])
                .map(|k| {
                    let dir = view.pixel_dir(m, k % size[0], k / size[0]);
                    common::scene_ray(eye, eye, dir, 1e30, 0.0)
                })
                .collect();
            let (hits, surfaces) =
                common::trace_stream(gpu, &world.chunks, RayClass::Nearest, eye, &first, None, 0);
            // A ray a pixel; none (no reach) from the sky and faces turned away.
            first
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let none = SceneRay { t_max: 0.0, ..*r };
                    let Some((t, false)) = terrain_hit(&hits[k]) else {
                        return none;
                    };
                    let n = DVec3::from_array(unpack_unit(surfaces[k].face).map(f64::from));
                    if n.dot(sun) <= 0.0 {
                        return none;
                    }
                    let dir = DVec3::from_array(r.dir.map(f64::from));
                    let toward = (sun + next() * 0.0046).normalize();
                    let width = (t * dir.dot(view.forward.as_dvec3()) * view.pixel_angle()) as f32;
                    leaving(eye, eye + dir * t, n, toward, width)
                })
                .collect::<Vec<SceneRay>>()
        };
        let mut rays = pixel_rays(&world, &view);
        // The pages the rays read are traced once asked for, one ray in four a
        // frame.
        let asked = vec![SceneHit::ask(0, SceneHit::ORIGIN_SURFACE); rays.len()];
        // Before: walked all the way, where no page is there.
        let walked = common::trace_stream(
            gpu,
            &world.chunks,
            RayClass::Occlusion,
            eye,
            &rays,
            Some(&asked),
            0,
        )
        .0;
        for _ in 0..24 {
            common::trace_stream(
                gpu,
                &world.chunks,
                RayClass::Occlusion,
                eye,
                &rays,
                Some(&asked),
                0,
            );
            world.frame(gpu, &planet, &view, None);
        }
        if moving {
            // 10 m/s over the ground at 30 frames a second, two seconds long,
            // each frame's rays asking for what they read.
            let ahead =
                (view.forward.as_dvec3() - up * view.forward.as_dvec3().dot(up)).normalize();
            for _ in 0..60 {
                let to = planet.surface_point((view.eye + ahead / 3.0).normalize(), 1.7);
                view.eye = to;
                world.frame(gpu, &planet, &view, None);
                rays = pixel_rays(&world, &view);
                common::trace_stream(
                    gpu,
                    &world.chunks,
                    RayClass::Occlusion,
                    to,
                    &rays,
                    Some(&asked),
                    0,
                );
            }
            eye = view.eye;
            eprintln!(
                "SUNRAYS after two seconds at 10 m/s: {:?}",
                world.chunks.sun_page_stats()
            );
        } else {
            world.settle_sun_pages(gpu, &planet, &view);
        }
        let pages = world.chunks.read_sun_occlusion().expect("drawn");
        let finest = pages.frame.info[0];
        let wide = |r: &SceneRay| r.width() >= finest;
        let only = |keep: &dyn Fn(&SceneRay) -> bool| -> Vec<SceneRay> {
            rays.iter()
                .map(|r| {
                    if keep(r) {
                        *r
                    } else {
                        SceneRay { t_max: 0.0, ..*r }
                    }
                })
                .collect()
        };
        let (paged, narrow) = (only(&wide), only(&|r| !wide(r)));
        let blocks: Vec<SceneRay> = (0..rays.len() as u32)
            .map(|k| {
                let (block, at) = (k / 64, k % 64);
                let across = size[0] / 8;
                let x = (block % across) * 8 + at % 8;
                let y = (block / across) * 8 + at / 8;
                rays[(y * size[0] + x) as usize]
            })
            .collect();
        let ended: Vec<SceneRay> = rays
            .iter()
            .map(|r| SceneRay {
                t_max: r.t_max.min(1e-4),
                ..*r
            })
            .collect();
        let cast = |rays: &[SceneRay]| rays.iter().filter(|r| r.t_max > 0.0).count();
        eprintln!(
            "SUNRAYS sun {degrees} degrees up: {} rays, {} narrower than the pages' texel of {finest} m",
            cast(&rays),
            cast(&narrow),
        );
        let mut runs: Vec<(String, &[SceneRay], u32)> = vec![
            ("all".into(), &rays, 0),
            ("all, in 8x8 blocks".into(), &blocks, 0),
            ("all, ended at once".into(), &ended, 0),
            ("wide".into(), &paged, 0),
            ("narrow".into(), &narrow, 0),
        ];
        for boxes in [1, 2, 4, 8, 16, 32] {
            runs.push((format!("narrow, {boxes} boxes at most"), &narrow, boxes));
        }
        let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pixel sun rays"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        for (name, rays, boxes) in runs {
            let stream = Stream::new("sun_rays", RayClass::Occlusion, rays.len() as u32);
            let buffers = StreamBuffers::new(&gpu.device, &stream);
            gpu.queue
                .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
            buffers.set_count(&gpu.queue, rays.len() as u32);
            let tracer = StreamTracer::new(
                &gpu.device,
                RayClass::Occlusion,
                TracerId(common::VOXEL_TRACER),
            )
            .with_boxes(boxes);
            tracer.write_frame(eye, |b, bytes| gpu.queue.write_buffer(b, 0, bytes));
            let cut = world.chunks.ray_cut().expect("a cut");
            let resolved = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut times = Vec::new();
            for _ in 0..12 {
                gpu.queue
                    .write_buffer(&buffers.hits, 0, bytemuck::cast_slice(&asked));
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
                    let bindings = StreamBindings {
                        header: &buffers.header,
                        rays: &buffers.rays,
                        hits: &buffers.hits,
                        surfaces: None,
                        origins: None,
                    };
                    let at = wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    };
                    tracer.trace(&gpu.device, &mut recorder, &cut, bindings, Some(at));
                }
                encoder.resolve_query_set(&queries, 0..2, &resolved, 0);
                gpu.queue.submit([encoder.finish()]);
                let words: Vec<u64> =
                    bytemuck::cast_slice(&common::read_buffer(gpu, &resolved, 16)).to_vec();
                times.push(
                    (words[1] - words[0]) as f64
                        * f64::from(gpu.queue.get_timestamp_period())
                        * 1e-6,
                );
            }
            times.sort_by(f64::total_cmp);
            let answers: Vec<SceneHit> = bytemuck::cast_slice(&common::read_buffer(
                gpu,
                &buffers.hits,
                buffers.hits.size(),
            ))
            .to_vec();
            let stopped = answers.iter().filter(|h| h.t > 0.0).count();
            let pages = answers
                .iter()
                .filter(|h| h.t <= 0.0 && h.far_answered())
                .count();
            eprintln!(
                "SUNRAYS {name}: {:.2} ms (from {:.2}), {stopped} stopped by the walk, {pages} answered by the pages",
                times[times.len() / 2],
                times[0],
            );
            if name == "narrow" && !moving {
                // What the pages answer that was walked before.
                let (mut n, mut lit, mut was, mut off) = (0, 0.0, 0.0, 0);
                for (k, a) in answers.iter().enumerate() {
                    if rays[k].t_max > 0.0 && a.far_answered() && !walked[k].far_answered() {
                        let (now, before) = (a.through()[0], walked[k].through()[0]);
                        n += 1;
                        lit += now;
                        was += before;
                        off += usize::from((now - before).abs() > 0.5);
                    }
                }
                eprintln!(
                    "SUNRAYS   {n} rays answered by the pages that walked before: lit {:.4}, before {:.4}, {off} the other way",
                    lit / n as f32,
                    was / n as f32,
                );
            }
        }
    }
}
