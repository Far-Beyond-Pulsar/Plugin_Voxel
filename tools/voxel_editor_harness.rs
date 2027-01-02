//! The editor's own viewport renderer, driven headless: what the Pulsar
//! editor shows, captured and timed, for voxel terrain work.
//!
//! It opens the level's project as the editor does (its plugins, its
//! `.pulsar/project/` settings, the folders the plugins serve), loads the
//! level file into a SceneDB scene and renders it with [`HelioRenderer`]
//! exactly as the editor viewport does (the pipeline the level names, as
//! World Settings migrates it; settings, post-process, TSR mode, idle and
//! settling rules, pointer queue), so a capture is what a user sees. It
//! links the roots of the kinds a voxel world composes; a level using
//! another kind (meshes) renders without it here. A view is captured when the
//! renderer goes idle (`render_frame` returns `None`): residency and TSR
//! have settled and the editor would hold that frame on screen.
//!
//! ```text
//! cargo run --release -p voxel_plugin --example voxel_editor_harness -- \
//!     <level> <out dir> [width height] [steps...]
//! ```
//!
//! Steps run in order:
//!
//! - `view:<height m>:<pitch deg>[:<yaw deg>]`: the camera that high above
//!   the ground below the level's camera, settled, captured
//!   (`view_<n>.png`).
//! - `from:<x>:<y>:<z>:<pitch deg>[:<yaw deg>]`: the camera at a place of the
//!   world, as the editor states it, settled, captured (`from_<n>.png`).
//! - `fly:<metres>:<seconds>[:<frames>]`: fly forward that far at the
//!   camera's height, capturing every second or every that many frames
//!   (`fly_<n>_<t>.png`), then settle and capture.
//! - `drag:<op>:<radius m>:<frames>[:<material>[:<tool>]]`: a left-button
//!   drag stroke across the view through the editor's pointer queue (op:
//!   dig, build, paint; tool: stamp, flatten, smooth), then release, settle
//!   and capture; logs per-frame times and the edits the journal gained.
//! - `world:<earth|moon|desert|volcanic|ice|red_desert|islands|blocks>`: a
//!   ready-made voxel world added to the level as the editor's Create Voxel
//!   Terrain does
//!   (`voxel_component::presets`), its camera the level's; applied before the
//!   first frame wherever the step stands.
//! - `set:<group>.<key>=<value>`: a project setting (`rendering.features.edit::<helio_pass_foliage_place::FoliageSettings>().range =200`;
//!   the groups are `pulsar_settings::project::rendering::groups`: Helio's
//!   and the plugins'), applied before the
//!   first frame wherever the step stands.
//! - `still`: the viewport as a capture renders it, applied before the
//!   first frame wherever the step stands: the toolbar's Realtime toggle
//!   off (wind, clouds and shader time frozen, so a settled view goes idle)
//!   and a fixed frame step of 1/60 s for the temporal filters
//!   (`set_frame_delta_override`): two runs capture the same frames (the
//!   render regression suite's). A view that has not gone idle after its
//!   frame limit ends the run with exit code 3 and no capture.
//! - `debug:<mode>`: later views render the renderer's debug view `mode`
//!   (the toolbar's view mode: 0 lit, 26 the voxel sun's visibility).
//! - `grid:<0|1>`: the editor's grid in later views.
//! - `at:<x>:<y>:<z>`: later views are placed over this direction from the
//!   planet's centre (an editor session's `eye` from its logs).
//! - `down:<metres>`: move the camera that far down the local vertical (into
//!   a pit just dug: no lift to the generated ground), settled, captured.
//! - `sun:<degrees a second>`: in later frames the level's sun turns about
//!   the world's Y at that rate (a frame is 1/60 s of it).
//! - `play[:<longest step>]`: in later frames the level plays: its systems
//!   and components run before each frame as a game runs them, physics
//!   included (rocks turn, what a dig leaves hanging falls). A frame steps
//!   them by the time it took, that many seconds at most (0.1): on a slow
//!   machine a short one shows every frame of what a fast one shows.
//! - `dig:<x>:<y>:<z>:<radius>`: a cube of that half size out of the
//!   ground, as a script digs.
//! - `tread:<foot|wheel>:<metres>[:<aside m>[:<ahead m>]]`: something walks
//!   or drives over the ground that far the way the camera looks, from
//!   `ahead` metres before it and `aside` to its right: footprints or two
//!   tracks where the level has loose ground. For after `play`.
//! - `hold:<seconds>[:<capture every>]`: the view held for that long in
//!   real time, its frames' times, and a capture every that many seconds
//!   (`hold_<n>_<t>.png`).
//! - `profile:<seconds>`: the view held (the camera nudged a millimetre
//!   every other frame, so the editor keeps rendering): the graph's GPU
//!   time, and by pass.
//! - `compare:<pairs>:<seconds>`: what the ground textures cost: the view
//!   held as `profile` does, by turns with them and without for that long
//!   each, `pairs` times. Each pass's fastest tenth of frames of either is
//!   compared, which other programs on the GPU (a remote desktop) leave
//!   alone.
//! - `stress:<ascent|descent|cruise|orbit|dive|turn>:<seconds>[:<sample>[:<speed>[:<altitude>]]]`: a flight in real
//!   time (the path follows the wall clock, as the editor's camera does:
//!   a slow frame moves it further) from the camera's ground: from 2 m to
//!   400 km or back, at 300 m/s 40 m over the ground, in orbit at 400 km
//!   and 7.7 km/s, or turning on the spot 40 m over the ground at 180
//!   degrees a second (`speed`: degrees a second). Every frame's time and the chunk pass's coarse share,
//!   largest cell and level switches go to `stress_<n>.csv`; a frame a
//!   second is captured (`stress_<n>_<s>.png`), then each view again once
//!   settled (`stress_<n>_<s>_ref.png`).
//!
//! Every frame's wall time (CPU and GPU, the queue drained) and the render
//! thread's phases (`pointer`, `scene`, `publish`, `render`, ...) are
//! written to `frames.csv`, and a summary per step to stdout.

// The plugin as a game links it: its root, with every registration.
use voxel_plugin as _;
// The kinds a voxel world composes register through their roots, and the
// pipelines a level runs (the editor's) through the default pipelines'.
use default_pipelines_plugin as _;
use fluids_plugin as _;
use fog_plugin as _;
use foliage_plugin as _;
use gi_plugin as _;
use lights_plugin as _;
use loose_ground_plugin as _;
use materials_plugin as _;
use physics_plugin as _;
use post_plugin as _;
use sky_plugin as _;
use water_plugin as _;

use engine_backend::subsystems::render::{
    EditorCameraState, HelioRenderer, PendingPointerEvent, ToolRay,
};
use pulsar_events::{EventHub, FlushPoint};
use pulsar_world_registry::{ComponentRuntimeState, SessionKind, tick_live_components};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use voxel_component::sculpt::{VoxelBrushRequest, VoxelBrushTool};

/// Live heap bytes, for each step's memory line: the allocator counts what
/// the process holds on the Rust heap (driver memory is not in it).
struct CountingAlloc;

static HEAP_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// SAFETY: every method forwards the caller's layout and pointer unchanged to
// `System`, which upholds the `GlobalAlloc` contract; the counter is atomic.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's layout, under `GlobalAlloc::alloc`'s contract.
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            HEAP_LIVE.fetch_add(layout.size(), std::sync::atomic::Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: `ptr` and `layout` are what `System` gave out through this allocator.
        unsafe { std::alloc::System.dealloc(ptr, layout) };
        HEAP_LIVE.fetch_sub(layout.size(), std::sync::atomic::Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: as in `dealloc`, with a `size` the caller made valid.
        let p = unsafe { std::alloc::System.realloc(ptr, layout, size) };
        if !p.is_null() {
            HEAP_LIVE.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            HEAP_LIVE.fetch_sub(layout.size(), std::sync::atomic::Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

// The editor presents to an sRGB surface: the graph's final pass encodes into it.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Frames recorded ahead of the GPU, as a game loop keeps it fed (waiting
/// for every frame lets the driver lower its clocks and inflates times).
const FRAMES_IN_FLIGHT: usize = 2;

struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: HelioRenderer,
    scene: engine_backend::scene::SharedScene,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: [u32; 2],
    out: PathBuf,
    csv: engine_fs::FsWriter,
    step: String,
    frame: u64,
    /// The `still` step: a settled view goes idle, so a view that does not
    /// is not captured.
    still: bool,
    /// Degrees the sun turns a frame (the `sun` step).
    sun_turn: f32,
    /// What plays the level (the `play` step).
    play: Option<(ComponentRuntimeState, EventHub, Instant)>,
    /// The longest a frame steps it (s): a slow machine plays slower.
    play_step: f32,
    /// Submitted frames not yet done on the GPU.
    in_flight: std::collections::VecDeque<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Harness {
    /// One editor frame; its wall time (at most `FRAMES_IN_FLIGHT` frames
    /// ahead of the GPU), or `None` when the editor was idle and rendered
    /// nothing.
    fn frame(&mut self) -> Option<f64> {
        use std::sync::atomic::{AtomicBool, Ordering};
        // In deterministic `still` captures, wait for background pipeline
        // compilations before rendering so CPU compile speed does not shift
        // the rendered frame index at which a view settles.
        if self.still {
            while helio_core::compile::in_flight() > 0 {
                std::thread::yield_now();
            }
        }
        if self.sun_turn != 0.0 {
            let mut scene = self.scene.write();
            let owner = voxel_component::runtime::scene_sun_owner(&scene.world);
            if let Some(mut t) =
                owner.and_then(|sun| scene.world.get_mut::<pulsar_scene_model::Transform>(sun))
            {
                t.get_mut().rotation[1] += self.sun_turn;
            }
        }
        let started = Instant::now();
        if let Some((state, events, last)) = &mut self.play {
            let seconds = last.elapsed().as_secs_f32().min(self.play_step);
            *last = started;
            let world = &mut self.scene.write().world;
            tick_live_components(world, events, seconds, 1, state);
            events.flush(FlushPoint::AfterSystems);
        }
        let submitted = self.renderer.render_frame(
            &self.device,
            &self.queue,
            &self.view,
            self.size[0],
            self.size[1],
            FORMAT,
        );
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        self.queue
            .on_submitted_work_done(move || flag.store(true, Ordering::Release));
        self.in_flight.push_back(done);
        while self.in_flight.len() > FRAMES_IN_FLIGHT {
            let oldest = self.in_flight.pop_front().unwrap();
            while !oldest.load(Ordering::Acquire) {
                let _ = self.device.poll(wgpu::PollType::Poll);
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        let ms = started.elapsed().as_secs_f64() * 1e3;
        self.frame += 1;
        // The render thread's phases over half a millisecond (a slow
        // frame's owner).
        let phases: Vec<String> = if submitted.is_some() {
            self.renderer
                .last_frame_phases()
                .iter()
                .filter(|(_, ms)| *ms >= 0.5)
                .map(|(name, ms)| format!("{name}={ms:.1}"))
                .collect()
        } else {
            Vec::new()
        };
        writeln!(
            self.csv,
            "{},{},{:.3},{},{}",
            self.frame,
            self.step,
            ms,
            u8::from(submitted.is_some()),
            phases.join(";")
        )
        .ok();
        submitted.map(|_| ms)
    }

    /// Render until the editor goes idle (at most `limit` frames, or
    /// `HARNESS_SETTLE_FRAMES`: a world with wind or clouds never idles);
    /// the frame times of the frames it rendered. Under `still` the editor
    /// does go idle, so reaching the limit ends the run without a capture:
    /// a frame of a view still loading is not that view.
    fn settle(&mut self, limit: usize) -> Vec<f64> {
        let limit = std::env::var("HARNESS_SETTLE_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(limit, |cap: usize| cap.min(limit));
        let mut times = Vec::new();
        for _ in 0..limit {
            match self.frame() {
                Some(ms) => times.push(ms),
                None => return times,
            }
        }
        eprintln!(
            "HARNESS {}: still rendering after {limit} frames",
            self.step
        );
        if self.still {
            eprintln!(
                "HARNESS {}: a still view did not settle (resident chunks {}); nothing captured",
                self.step,
                self.voxel_word("resident_chunks")
            );
            self.csv.flush().ok();
            std::process::exit(3);
        }
        times
    }

    fn capture(&self, name: &str) {
        let [w, h] = self.size;
        let row = (w * 4).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("harness capture"),
            size: u64::from(row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map capture"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer
            .slice(..)
            .get_mapped_range()
            .expect("mapped")
            .to_vec();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let start = (y * row) as usize;
            pixels.extend_from_slice(&data[start..start + (w * 4) as usize]);
        }
        let path = self.out.join(format!("{name}.png"));
        image::save_buffer(&path, &pixels, w, h, image::ColorType::Rgba8).expect("write capture");
        eprintln!("HARNESS captured {}", path.display());
        // The view as Helio's voxel_flight takes it (HELIO_VOXEL_FLIGHT_EYE,
        // HELIO_VOXEL_FLIGHT_SUN), for the same frame rendered by Helio's
        // own path.
        let camera = self.camera();
        let forward = self.renderer.camera_forward();
        let [x, y, z] = camera.position;
        let sun = voxel_component::runtime::scene_sun(&self.scene.read().world)
            .map_or_else(|| "none".to_owned(), |s| format!("{},{},{}", s.x, s.y, s.z));
        println!(
            "HARNESS view {name}: eye {x},{y},{z},{},{},{} sun {sun}",
            forward.x, forward.y, forward.z
        );
    }

    fn camera(&self) -> EditorCameraState {
        self.renderer.editor_camera_state()
    }

    /// Place the camera `height` above the ground below `direction` (from
    /// the planet centre), looking at `pitch` / `yaw` in the local frame
    /// there (up the local vertical, as the editor's camera frame). The
    /// renderer reports the camera's altitude over the ground.
    fn place(&mut self, direction: glam::DVec3, height: f64, pitch: f32, yaw: f32) {
        // The camera state's yaw and pitch are world angles.
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let local = glam::Vec3::new(sy * cp, sp, -cy * cp);
        let forward =
            glam::Quat::from_rotation_arc(glam::Vec3::Y, direction.as_vec3().normalize()) * local;
        let (yaw, pitch) = (
            forward.x.atan2(-forward.z),
            forward.y.clamp(-1.0, 1.0).asin(),
        );
        let mailbox = self.renderer.editor_mailbox();
        let mut radius = self
            .camera()
            .position
            .into_iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        for _ in 0..4 {
            let position = (direction * radius).to_array();
            mailbox.queue_camera(EditorCameraState {
                position,
                yaw,
                pitch,
            });
            self.frame();
            self.frame();
            let Some(altitude) = self
                .renderer
                .camera_ground()
                .altitude
                .filter(|a| a.is_finite())
            else {
                continue;
            };
            radius += height - altitude;
            if (height - altitude).abs() < 0.05 {
                break;
            }
        }
        mailbox.queue_camera(EditorCameraState {
            position: (direction * radius).to_array(),
            yaw,
            pitch,
        });
    }

    fn report(&self, label: &str, times: &[f64]) {
        if times.is_empty() {
            println!("HARNESS {label}: no frames");
            return;
        }
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        println!(
            "HARNESS {label}: {} frames, mean {:.1} ms, p50 {:.1}, p95 {:.1}, max {:.1}",
            times.len(),
            times.iter().sum::<f64>() / times.len() as f64,
            at(0.5),
            at(0.95),
            at(1.0)
        );
        println!(
            "HARNESS {label}: memory heap {:.0} MB, resident chunks {}",
            HEAP_LIVE.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1048576.0,
            self.voxel_word("resident_chunks"),
        );
        // The device's own allocations (wgpu's allocator): what is in GPU
        // and GPU-visible memory, by label.
        if let Some(report) = self.device.generate_allocator_report() {
            let mut by_name: std::collections::HashMap<&str, (u64, usize)> = Default::default();
            for a in &report.allocations {
                let entry = by_name.entry(a.name.as_str()).or_default();
                entry.0 += a.size;
                entry.1 += 1;
            }
            let mut top: Vec<_> = by_name.into_iter().collect();
            top.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            let top: Vec<String> = top
                .iter()
                .take(10)
                .map(|(name, (size, n))| format!("{name} {:.0} MB x{n}", *size as f64 / 1048576.0))
                .collect();
            println!(
                "HARNESS {label}: device allocated {:.0} MB in {} allocations, reserved {:.0} MB in {} blocks; top: {}",
                report.total_allocated_bytes as f64 / 1048576.0,
                report.allocations.len(),
                report.total_reserved_bytes as f64 / 1048576.0,
                report.blocks.len(),
                top.join(", ")
            );
        }
    }

    /// One line of memory: the Rust heap, and what the device's allocator
    /// holds (allocated, reserved in blocks, allocation count).
    fn memory_line(&self, label: &str) {
        let device = self
            .device
            .generate_allocator_report()
            .map_or_else(String::new, |r| {
                format!(
                    ", device allocated {:.0} MB in {} allocations, reserved {:.0} MB in {} blocks",
                    r.total_allocated_bytes as f64 / 1048576.0,
                    r.allocations.len(),
                    r.total_reserved_bytes as f64 / 1048576.0,
                    r.blocks.len()
                )
            });
        println!(
            "HARNESS memory {label}: heap {:.0} MB{device}",
            HEAP_LIVE.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1048576.0
        );
    }

    /// A GPU time (ms) of the chunk pass's diagnostics (`name=Some(value)`).
    fn voxel_time(&self, name: &str) -> Option<f64> {
        let word = self.voxel_word(name);
        word.strip_prefix("Some(")?.strip_suffix(')')?.parse().ok()
    }

    /// A word of the chunk pass's diagnostics line (`name=word`).
    fn voxel_word(&self, name: &str) -> String {
        let key = format!(" {name}=");
        self.renderer
            .diagnostics()
            .iter()
            .find_map(|line| {
                let at = line.find(&key)? + key.len();
                line[at..].split(' ').next().map(str::to_string)
            })
            .unwrap_or_default()
    }

    /// The chunk pass's `name=value` from its diagnostics (NaN: none).
    fn voxel_stat(&self, name: &str) -> f64 {
        self.voxel_word(name).parse().unwrap_or(f64::NAN)
    }

    /// The editor camera at `position` looking along `forward` (world).
    fn look(&mut self, position: glam::DVec3, forward: glam::DVec3) {
        let f = forward.normalize().as_vec3();
        let (yaw, pitch) = (f.x.atan2(-f.z), f.y.clamp(-1.0, 1.0).asin());
        self.renderer
            .editor_mailbox()
            .queue_camera(EditorCameraState {
                position: position.to_array(),
                yaw,
                pitch,
            });
    }

    /// The looks the first terrain gives its ground.
    fn ground_materials(&self) -> Vec<voxel_component::VoxelMaterial> {
        self.scene
            .read()
            .world
            .query::<&voxel_component::VoxelTerrainComponent>()
            .next()
            .map(|(_, terrain)| terrain.materials.clone())
            .unwrap_or_default()
    }

    fn set_ground_materials(&self, materials: &[voxel_component::VoxelMaterial]) {
        let world = &mut self.scene.write().world;
        let terrain = world
            .query::<&voxel_component::VoxelTerrainComponent>()
            .next()
            .map(|(entity, _)| entity);
        if let Some(mut terrain) = terrain
            .and_then(|entity| world.get_mut::<voxel_component::VoxelTerrainComponent>(entity))
        {
            terrain.materials = materials.to_vec();
        }
    }

    fn dig(&self, center: [f64; 3], radius: f64) {
        let world = &mut self.scene.write().world;
        let terrain = world
            .query::<&voxel_component::VoxelTerrainComponent>()
            .next()
            .map(|(entity, _)| entity);
        let edit = helio_voxel_data::VoxelBrushEdit {
            center,
            radius,
            shape: helio_voxel_data::VoxelBrushShape::Cube,
            op: helio_voxel_data::VoxelBrushOp::Remove,
            material: 0,
            height: 0.0,
        };
        match terrain.map(|it| voxel_component::world::append_edits(world, it, vec![edit])) {
            Some(Ok(())) => println!("HARNESS dig {center:?} {radius} m"),
            Some(Err(error)) => println!("HARNESS dig: {error}"),
            None => println!("HARNESS dig: no terrain"),
        }
    }

    /// Feet or two wheels go `far` metres over the ground, the way the camera
    /// looks, at their own speed while the level plays, else at once. How many
    /// treads that is.
    fn tread(&mut self, wheel: bool, far: f64, aside: f64, ahead: f64) -> usize {
        use pulsar_scene_model::world_ext::SceneWorldExt;
        use pulsar_treads::{Kind, Tread};
        let camera = self.camera();
        let eye = glam::DVec3::from_array(camera.position);
        let mut scene = self.scene.write();
        let world = &mut scene.world;
        let who = world
            .spawn_object(pulsar_scene_model::SpawnObject::new("treads"))
            .expect("a level");
        let sources = pulsar_solids::sources(world);
        let up = sources
            .iter()
            .filter(|(_, placed)| placed.source.ball().is_some())
            .find_map(|(_, placed)| placed.source.frame())
            .map_or(glam::DVec3::Y, |ball| (eye - ball.position).normalize());
        let (yaw, pitch) = (f64::from(camera.yaw), f64::from(camera.pitch));
        let look = glam::DVec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        );
        let along = (look - up * look.dot(up)).normalize();
        let right = along.cross(up);
        let ground = |over: glam::DVec3| {
            let down = pulsar_solids::Ray {
                from: over,
                way: -up,
                reach: 200.0,
            };
            let met = sources
                .iter()
                .filter_map(|(_, placed)| placed.source.raycast(&down))
                .map(|met| met.distance)
                .min_by(f64::total_cmp);
            met.map(|distance| down.at(distance))
        };
        let (step, wide) = if wheel { (0.1, 0.75) } else { (0.36, 0.11) };
        let speed = if wheel { 5.0 } else { 1.4 };
        let mut treads = Vec::new();
        for n in 0..(far / step) as usize {
            for side in [-1.0, 1.0] {
                // Feet take turns; both wheels roll at once.
                if !wheel && (n % 2 == 0) != (side < 0.0) {
                    continue;
                }
                let to = along * (ahead + n as f64 * step) + right * (aside + side * wide);
                let Some(at) = ground(eye + to) else { continue };
                treads.push(Tread {
                    who,
                    part: u16::from(side > 0.0),
                    kind: if wheel { Kind::Wheel } else { Kind::Foot },
                    at,
                    went: if wheel && n > 0 {
                        along * step
                    } else {
                        glam::DVec3::ZERO
                    }
                    .as_vec3(),
                    up: up.as_vec3(),
                    forward: along.as_vec3(),
                    size: if wheel { [0.25, 0.22] } else { [0.29, 0.11] },
                    load: if wheel { 3500.0 } else { 785.0 },
                    slides: glam::Vec3::ZERO,
                    speed: speed as f32,
                    lands: false,
                });
            }
        }
        let count = treads.len();
        drop((sources, scene));
        let a_frame = match &self.play {
            Some(_) => speed * f64::from(self.play_step),
            None => f64::INFINITY,
        };
        let (mut gone, mut treads) = (a_frame, treads.into_iter().peekable());
        let start = treads.peek().map(|tread| tread.at);
        while let Some(start) = start.filter(|_| treads.peek().is_some()) {
            let mut now = Vec::new();
            while let Some(tread) = treads.next_if(|t| (t.at - start).dot(along) < gone) {
                now.push(tread);
            }
            gone += a_frame;
            let mut scene = self.scene.write();
            let world = &mut scene.world;
            if let Some(last) = now.last() {
                let pose = pulsar_scene_model::TransformValue {
                    position: (last.at + up * 0.9).into(),
                    ..Default::default()
                };
                pulsar_scene_model::hierarchy_transform::set_world_transform(world, who, pose);
            }
            pulsar_treads::press(world, now);
            drop(scene);
            self.frame();
        }
        count
    }

    fn edits(&self) -> usize {
        let scene = self.scene.read();
        scene
            .world
            .query::<&voxel_component::VoxelTerrainComponent>()
            .map(|(_, terrain)| terrain.edits.len())
            .sum()
    }
}

fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter =
        pollster::block_on(instance.request_adapter(&Default::default())).expect("a GPU adapter");
    // No ray queries on software adapters (#840): lavapipe loses the device on them.
    let features = helio::usable_adapter_features(&adapter);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: helio::required_wgpu_features(features),
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        experimental_features: helio::required_experimental_features(features),
        ..Default::default()
    }))
    .expect("a GPU device")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let level = PathBuf::from(
        args.first()
            .expect("<level> <out dir> [width height] [steps...]"),
    );
    let out = PathBuf::from(args.get(1).expect("<out dir>"));
    engine_fs::virtual_fs::create_dir_all(&out).expect("create the output directory");
    let numeric = |i: usize| args.get(i).and_then(|v| v.parse::<u32>().ok());
    let (size, first_step) = match (numeric(2), numeric(3)) {
        (Some(w), Some(h)) => ([w, h], 4),
        _ => ([1196, 729], 2),
    };
    let steps = &args[first_step.min(args.len())..];

    // Engine logs (VOXEL_FRAME_PHASES, VOXEL_ACTIVITY, ...) to stderr;
    // RUST_LOG filters them (warnings by default).
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    // The level's project opened as the editor opens it: its plugins, its
    // settings (`.pulsar/project/`) and its folders (the pipelines the
    // plugins serve). A level outside a project runs with the defaults.
    engine_state::EngineContext::new().set_global();
    let project = std::path::absolute(&level).ok().and_then(|level| {
        level
            .ancestors()
            .find(|dir| engine_fs::virtual_fs::is_file(&dir.join(pulsar_plugins::PROJECT_FILE)))
            .map(Path::to_path_buf)
    });
    println!("HARNESS project: {project:?}");
    if let Some(project) = &project {
        engine_state::set_project_path(project.display().to_string());
    }
    let (device, queue) = device();
    let scene: engine_backend::scene::SharedScene =
        std::sync::Arc::new(parking_lot::RwLock::new(engine_backend::scene::new_scene()));
    let extras = {
        let mut scene = scene.write();
        engine_backend::scene::RuntimeLevel::load_into(Path::new(&level), &mut scene.world)
            .expect("load the level")
    };
    // What the level lights and grades with (parity checks against Helio's
    // examples).
    {
        use fog_component::GlobalFogComponent;
        use lights_component::LightComponent;
        use post_component::{CameraPostProcessComponent, PostProcessVolumeComponent};
        use sky_component::AtmosphereComponent;
        let world = &scene.read().world;
        for (_, light) in world.query::<&LightComponent>() {
            println!(
                "HARNESS scene light: {:?} enabled {} intensity {} {:?} color {:?}",
                light.general.light_type,
                light.general.enabled,
                light.intensity.intensity,
                light.intensity.intensity_units,
                light.color.color
            );
        }
        let short = |s: String| s.chars().take(600).collect::<String>();
        for (_, c) in world.query::<&CameraPostProcessComponent>() {
            println!("HARNESS scene camera post: {}", short(format!("{c:?}")));
        }
        for (_, c) in world.query::<&PostProcessVolumeComponent>() {
            println!("HARNESS scene post volume: {}", short(format!("{c:?}")));
        }
        for (_, c) in world.query::<&AtmosphereComponent>() {
            println!("HARNESS scene atmosphere: {}", short(format!("{c:?}")));
        }
        for (_, c) in world.query::<&GlobalFogComponent>() {
            println!("HARNESS scene fog: {}", short(format!("{c:?}")));
        }
        for (_, c) in world.query::<&foliage_component::WindComponent>() {
            println!("HARNESS scene wind: {}", short(format!("{c:?}")));
        }
        let foliage = world
            .query::<&foliage_component::FoliageVolume>()
            .map(|(_, volume)| volume.plants.len())
            .sum::<usize>();
        if foliage > 0 {
            println!("HARNESS scene foliage: {foliage} types");
        }
        for (_, c) in world.query::<&voxel_component::VoxelTerrainComponent>() {
            println!(
                "HARNESS scene terrain: seed {} voxel {} air {:?} haze {} features {}",
                c.seed,
                c.voxel_size,
                c.air,
                c.air_haze,
                c.features.len()
            );
        }
    }
    // `set:` steps: project settings, before the renderer reads them.
    let config = engine_state::settings::global_config();
    pulsar_settings::project::rendering::register(config);
    let still = steps
        .iter()
        .any(|s| s == "still" || s.starts_with("still:"));
    let explicit_generate_ms = steps
        .iter()
        .any(|s| s.starts_with("set:voxels.generate_ms="));
    if still && !explicit_generate_ms {
        // Decouple deterministic `still` captures from wall-clock GPU
        // generation throttling (`generate_ms = 0` = unbounded within the
        // deterministic per-frame footprint/chunk batch caps) without changing
        // normal interactive idle residency eviction (`release_frames` /
        // `FOOTPRINT_IDLE_SHRINK`).
        if let Some(handle) = config.owner_handle(engine_state::settings::NS_PROJECT, "voxels") {
            let _ = handle.set(
                "generate_ms",
                engine_state::settings::ConfigValue::Float(0.0),
            );
            println!("HARNESS still: voxels.generate_ms = 0 (unbounded per-frame generation)");
        }
    }
    for step in steps.iter().filter_map(|s| s.strip_prefix("set:")) {
        let (path, value) = step.split_once('=').expect("set:<group>.<key>=<value>");
        let (group, key) = path.split_once('.').expect("set:<group>.<key>=<value>");
        let value = match value {
            "true" | "false" => engine_state::settings::ConfigValue::Bool(value == "true"),
            _ => value.parse().map_or_else(
                |_| engine_state::settings::ConfigValue::String(value.into()),
                engine_state::settings::ConfigValue::Float,
            ),
        };
        config
            .owner_handle(engine_state::settings::NS_PROJECT, group)
            .unwrap_or_else(|| panic!("no project settings group {group}"))
            .set(key, value.clone())
            .unwrap_or_else(|e| panic!("set {path}: {e:?}"));
        println!("HARNESS setting {path} = {value:?}");
    }
    // `world:` steps: ready-made worlds, as the editor adds them.
    let mut camera = extras.editor_camera;
    for step in steps.iter().filter_map(|s| s.strip_prefix("world:")) {
        use voxel_component::presets::{VoxelWorldPreset, add_voxel_world};
        let preset = VoxelWorldPreset::ALL
            .into_iter()
            .find(|preset| format!("{preset:?}").eq_ignore_ascii_case(step))
            .unwrap_or_else(|| panic!("world:{step}: no such world"));
        let setup = add_voxel_world(&mut scene.write().world, preset).expect("add the world");
        println!("HARNESS world {preset:?}: {setup:?}");
        camera = setup.camera.or(camera);
    }
    let mut renderer = HelioRenderer::new(scene.clone());
    // The pipeline the level names, migrated, as the editor's World Settings
    // reads it (a level that names none runs the old default, the default
    // pipelines plugin's deferred graph).
    let pipeline = engine_fs::virtual_fs::read_to_string(&level)
        .ok()
        .and_then(|json| {
            engine_backend::subsystems::render::helio_renderer::pipelines::render_pipeline_of_level(
                &json,
            )
        });
    println!("HARNESS pipeline: {pipeline:?}");
    renderer.editor_mailbox().set_render_pipeline(pipeline);
    if still {
        renderer.editor_mailbox().set_viewport_realtime(false);
        renderer.set_frame_delta_override(Some(1.0 / 60.0));
        println!("HARNESS still: realtime off, a fixed 1/60 s frame step");
    }
    if let Some(camera) = camera {
        renderer.set_editor_camera_state(EditorCameraState {
            position: camera.position,
            yaw: camera.yaw,
            pitch: camera.pitch,
        });
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("harness viewport"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let csv = engine_fs::virtual_fs::open_write(&out.join("frames.csv")).expect("frames.csv");
    let mut h = Harness {
        device,
        queue,
        renderer,
        scene,
        texture,
        view,
        size,
        out,
        csv,
        step: "start".into(),
        frame: 0,
        still,
        sun_turn: 0.0,
        play: None,
        play_step: 0.1,
        in_flight: Default::default(),
    };
    writeln!(h.csv, "frame,step,ms,rendered,phases").ok();

    // Start: the level's own camera, as the editor opens it.
    let started = Instant::now();
    let times = h.settle(20_000);
    h.report(
        &format!("start ({:.1} s)", started.elapsed().as_secs_f64()),
        &times,
    );
    h.capture("start");
    let home = h.camera();
    let mut direction = glam::DVec3::from_array(home.position).normalize();

    for (n, step) in steps.iter().enumerate() {
        let parts: Vec<&str> = step.split(':').collect();
        h.step = format!("{n}_{}", parts[0]);
        let number = |i: usize, default: f64| {
            parts
                .get(i)
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(default)
        };
        match parts[0] {
            "view" => {
                let (height, pitch, yaw) = (
                    number(1, 2.0),
                    number(2, -10.0) as f32,
                    number(3, home.yaw.to_degrees() as f64) as f32,
                );
                h.place(direction, height, pitch.to_radians(), yaw.to_radians());
                let times = h.settle(20_000);
                h.report(&format!("view {height} m pitch {pitch}"), &times);
                h.capture(&format!("view_{n}"));
            }
            "from" => {
                h.renderer.editor_mailbox().queue_camera(EditorCameraState {
                    position: [1, 2, 3].map(|i| number(i, 0.0)),
                    yaw: number(5, 0.0).to_radians() as f32,
                    pitch: number(4, 0.0).to_radians() as f32,
                });
                let times = h.settle(20_000);
                h.report("from", &times);
                h.capture(&format!("from_{n}"));
            }
            "fly" => {
                let (metres, seconds) = (number(1, 200.0), number(2, 4.0));
                let every = number(3, 60.0).max(1.0) as usize;
                let camera = h.camera();
                let frames = (seconds * 60.0) as usize;
                let start = glam::DVec3::from_array(camera.position);
                let forward = h.renderer.camera_forward().as_dvec3();
                let up = start.normalize();
                let ahead = (forward - up * forward.dot(up)).normalize();
                let mailbox = h.renderer.editor_mailbox();
                let mut times = Vec::new();
                for f in 0..frames {
                    let t = f as f64 / frames as f64;
                    let position = start + ahead * metres * t;
                    let position = position.normalize() * start.length();
                    mailbox.queue_camera(EditorCameraState {
                        position: position.to_array(),
                        ..camera
                    });
                    if let Some(ms) = h.frame() {
                        times.push(ms);
                    }
                    if f % every == every / 2 {
                        h.capture(&format!("fly_{n}_{}", f / every));
                    }
                }
                h.report(&format!("fly {metres} m in {seconds} s"), &times);
                let times = h.settle(20_000);
                h.report("fly settle", &times);
                h.capture(&format!("fly_{n}_end"));
            }
            "drag" => {
                let op = match parts.get(1).copied().unwrap_or("paint") {
                    "dig" => helio_voxel_data::VoxelBrushOp::Remove,
                    "build" => helio_voxel_data::VoxelBrushOp::Add,
                    _ => helio_voxel_data::VoxelBrushOp::Paint,
                };
                let (radius, frames, material) = (
                    number(2, 1.0) as f32,
                    number(3, 60.0) as usize,
                    number(4, 3.0) as u32,
                );
                let tool = match parts.get(5).copied() {
                    Some("flatten") => VoxelBrushTool::Flatten,
                    Some("smooth") => VoxelBrushTool::Smooth,
                    _ => VoxelBrushTool::Stamp,
                };
                let request = VoxelBrushRequest {
                    op,
                    shape: helio_voxel_data::VoxelBrushShape::Sphere,
                    radius,
                    material,
                    form: None,
                    single_block: false,
                    tool,
                    strength: 1.0,
                    falloff: 0.0,
                    align: Default::default(),
                };
                // The editor's sculpt tool: the terrain component's `sculpt`
                // along the frame camera's pointer ray.
                let sculpt = ToolRay(std::sync::Arc::new(
                    move |world, origin, direction, start| {
                        let terrains: Vec<_> = world
                            .query::<&voxel_component::VoxelTerrainComponent>()
                            .map(|(entity, _)| entity)
                            .collect();
                        for terrain in terrains {
                            if let Err(error) = voxel_component::sculpt::sculpt(
                                world, terrain, origin, direction, request, start,
                            ) {
                                println!("HARNESS sculpt: {error}");
                            }
                        }
                    },
                ));
                let before = h.edits();
                let queue = h.renderer.pending_pointer_events.clone();
                let mut times = Vec::new();
                for f in 0..frames {
                    // Across the lower half of the view, as a hand would.
                    let t = f as f32 / frames.max(1) as f32;
                    let (x, y) = (0.2 + 0.6 * t, 0.7 + 0.08 * (t * 9.0).sin());
                    queue
                        .lock()
                        .expect("pointer queue")
                        .push(PendingPointerEvent::ToolRay {
                            norm_x: x,
                            norm_y: y,
                            start: f == 0,
                            tool: sculpt.clone(),
                        });
                    if let Some(ms) = h.frame() {
                        times.push(ms);
                    }
                    // HARNESS_DRAG_FRAMES=1: every frame of the stroke (flicker).
                    if std::env::var_os("HARNESS_DRAG_FRAMES").is_some() {
                        h.capture(&format!("drag_{n}_{f:03}"));
                    }
                }
                queue
                    .lock()
                    .expect("pointer queue")
                    .push(PendingPointerEvent::LeftRelease);
                h.report(&format!("drag {:?} {:?} r {radius} m", op, tool), &times);
                let times = h.settle(20_000);
                h.report("drag settle", &times);
                println!("HARNESS drag: journal {} -> {} edits", before, h.edits());
                h.capture(&format!("drag_{n}"));
            }
            // Applied before the first frame.
            "set" | "world" | "still" => {}
            "debug" => {
                // The renderer's debug view for the views after (the
                // toolbar's view mode; 0 lit, 26 the voxel sun).
                let mode = number(1, 0.0) as u32;
                h.renderer.editor_mailbox().set_viewport_debug_mode(mode);
                println!("HARNESS debug view {mode}");
            }
            "sun" => {
                h.sun_turn = number(1, 0.0) as f32 / 60.0;
                println!("HARNESS sun turns {} degrees a second", h.sun_turn * 60.0);
            }
            "play" => {
                let events = EventHub::new();
                pulsar_world_registry::register_component_events(&events).expect("events");
                // As the editor plays it: a headless game draws no fluid.
                let state = ComponentRuntimeState::new(SessionKind::PlayInEditor);
                h.play = Some((state, events, Instant::now()));
                h.play_step = number(1, 0.1) as f32;
                // The game has begun: what is dug from here on is dug in it.
                h.frame();
                println!("HARNESS plays");
            }
            "dig" => {
                let center = [1, 2, 3].map(|i| number(i, 0.0));
                h.dig(center, number(4, 1.0));
            }
            "tread" => {
                let wheel = parts.get(1) == Some(&"wheel");
                let treads = h.tread(wheel, number(2, 5.0), number(3, 0.0), number(4, 1.0));
                h.capture(&format!("tread_{n}"));
                println!("HARNESS {treads} treads");
            }
            "hold" => {
                let (seconds, every) = (number(1, 5.0), number(2, f64::INFINITY));
                let camera = h.camera();
                let mailbox = h.renderer.editor_mailbox();
                let (started, mut times, mut shots) = (Instant::now(), Vec::new(), 0);
                while started.elapsed().as_secs_f64() < seconds {
                    let mut nudged = camera;
                    nudged.position[1] += (times.len() % 2) as f64 * 1e-3;
                    mailbox.queue_camera(nudged);
                    times.extend(h.frame());
                    if started.elapsed().as_secs_f64() > f64::from(shots) * every {
                        h.capture(&format!("hold_{n}_{shots}"));
                        shots += 1;
                    }
                }
                h.report(&format!("hold {seconds} s"), &times);
                println!("HARNESS hold: {} edits", h.edits());
            }
            "grid" => {
                h.renderer
                    .editor_mailbox()
                    .set_viewport_grid(number(1, 1.0) != 0.0);
            }
            "at" => {
                direction =
                    glam::DVec3::new(number(1, 0.0), number(2, 1.0), number(3, 0.0)).normalize();
                println!("HARNESS at {direction:?}");
            }
            "profile" => {
                let seconds = number(1, 5.0);
                let camera = h.camera();
                // The view, to hold the same one in Helio's harness
                // (`HELIO_VOXEL_FLIGHT_EYE`).
                let forward = h.renderer.camera_forward();
                println!(
                    "HARNESS profile eye {:?} forward {:?}",
                    camera.position,
                    forward.to_array()
                );
                let mailbox = h.renderer.editor_mailbox();
                let mut passes: std::collections::BTreeMap<&'static str, (f64, u32)> =
                    Default::default();
                let mut totals = Vec::new();
                // The chunk pass's own: its seeds and traces, its shading
                // normals and sky samples, its sky denoiser.
                let mut chunks = ["draw_ms", "shade_ms", "denoise_ms"].map(|part| (part, vec![]));
                let started = Instant::now();
                let mut k = 0u32;
                let mut next_memory = 0.0;
                while started.elapsed().as_secs_f64() < seconds {
                    let mut nudged = camera;
                    nudged.position[1] += f64::from(k % 2) * 1e-3;
                    k += 1;
                    mailbox.queue_camera(nudged);
                    h.frame();
                    // Memory over a long hold: a growth the heap and the
                    // device's allocations don't show is the driver's.
                    let t = started.elapsed().as_secs_f64();
                    if t >= next_memory {
                        next_memory += 60.0;
                        h.memory_line(&format!("profile t={t:.0}s frame={k}"));
                    }
                    for (part, times) in &mut chunks {
                        times.extend(h.voxel_time(part));
                    }
                    if let Some((total, by)) = h.renderer.gpu_timings() {
                        totals.push(f64::from(total));
                        for (name, ms) in by {
                            let entry = passes.entry(name).or_default();
                            entry.0 += f64::from(ms);
                            entry.1 += 1;
                        }
                    }
                }
                totals.sort_by(f64::total_cmp);
                let mut by_pass: Vec<(&str, f64)> = passes
                    .iter()
                    .map(|(name, (sum, n))| (*name, sum / f64::from((*n).max(1))))
                    .collect();
                by_pass.sort_by(|a, b| b.1.total_cmp(&a.1));
                println!(
                    "HARNESS profile: graph gpu p50 {:.2} ms; by pass: {}",
                    totals.get(totals.len() / 2).copied().unwrap_or(f64::NAN),
                    by_pass
                        .iter()
                        .filter(|p| p.1 >= 0.05)
                        .map(|(n, ms)| format!("{n} {ms:.2}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                let of_chunks = chunks.map(|(part, mut times)| {
                    times.sort_by(f64::total_cmp);
                    let p50 = times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
                    format!("{part} {p50:.2}")
                });
                println!("HARNESS profile: VoxelChunks p50: {}", of_chunks.join(", "));
            }
            "compare" => {
                let (pairs, seconds) = (number(1, 5.0) as u32, number(2, 6.0));
                let camera = h.camera();
                let mailbox = h.renderer.editor_mailbox();
                let textured = h.ground_materials();
                // By pass: its times without the textures and with them.
                let mut passes: std::collections::BTreeMap<&'static str, [Vec<f32>; 2]> =
                    Default::default();
                let mut k = 0u32;
                for turn in 0..pairs * 2 {
                    let with = turn as usize % 2;
                    h.set_ground_materials(if with == 1 { &textured } else { &[] });
                    let started = Instant::now();
                    let hold = 3.0 + seconds;
                    while started.elapsed().as_secs_f64() < hold {
                        let mut nudged = camera;
                        nudged.position[1] += f64::from(k % 2) * 1e-3;
                        k += 1;
                        mailbox.queue_camera(nudged);
                        h.frame();
                        let Some((total, by)) = h.renderer.gpu_timings() else {
                            continue;
                        };
                        // What came with the change settles first.
                        if started.elapsed().as_secs_f64() > 3.0 {
                            passes.entry("whole frame").or_default()[with].push(total);
                            for (name, ms) in by {
                                passes.entry(name).or_default()[with].push(ms);
                            }
                        }
                    }
                }
                let mut rows: Vec<(&str, [f32; 2], usize)> = passes
                    .iter_mut()
                    .map(|(name, times)| {
                        let fast = times.each_mut().map(|t| {
                            t.sort_by(f32::total_cmp);
                            t.get(t.len() / 10).copied().unwrap_or(0.0)
                        });
                        (*name, fast, times[0].len().min(times[1].len()))
                    })
                    .collect();
                rows.sort_by(|a, b| (b.1[1] - b.1[0]).total_cmp(&(a.1[1] - a.1[0])));
                println!("HARNESS compare: GPU ms, plain -> textured, the fastest tenth");
                for (name, [plain, shown], frames) in rows {
                    if plain.max(shown) >= 0.05 {
                        println!(
                            "HARNESS compare {name}: {plain:.3} -> {shown:.3} ({:+.3}), {frames} frames",
                            shown - plain
                        );
                    }
                }
            }
            "stress" => {
                let mode = parts.get(1).copied().unwrap_or("descent").to_string();
                let seconds = number(2, 20.0);
                // A frame captured every `sample` seconds (1).
                let sample = number(3, 1.0);
                let camera = h.camera();
                let start = glam::DVec3::from_array(camera.position);
                let up = start.normalize();
                let forward = h.renderer.camera_forward().as_dvec3();
                let ahead = (forward - up * forward.dot(up)).normalize();
                let ground = start.length() - h.renderer.camera_ground().altitude.unwrap_or(2.0);
                // `cruise` and `orbit`: speed (m/s) and altitude (m) after the
                // sample; `dive`: from altitude (15 000 km) to 20 km in half a
                // second, a second in, then hovering looking down.
                let speed = parts.get(4).and_then(|v| v.parse::<f64>().ok());
                let high = parts.get(5).and_then(|v| v.parse::<f64>().ok());
                let path = |t: f64| -> (glam::DVec3, glam::DVec3) {
                    let u = (t / seconds).clamp(0.0, 1.0);
                    // `turn`: the heading yaws about the start's up.
                    let yaw = if mode == "turn" {
                        speed.unwrap_or(180.0).to_radians() * t
                    } else {
                        0.0
                    };
                    let ahead = ahead * yaw.cos() + up.cross(ahead) * yaw.sin();
                    let (altitude, along, pitch_down) = match mode.as_str() {
                        "turn" => (high.unwrap_or(40.0), 0.0, 0.15),
                        "cruise" => (high.unwrap_or(40.0), speed.unwrap_or(300.0) * t, 0.15),
                        "orbit" => (high.unwrap_or(400_000.0), speed.unwrap_or(7_700.0) * t, 0.8),
                        "dive" => {
                            let top = high.unwrap_or(15_000_000.0);
                            let v = ((t - 1.0) / 0.5).clamp(0.0, 1.0);
                            (top * (20_000.0 / top).powf(v), 0.0, 8.0)
                        }
                        m => {
                            let altitude =
                                2.0 * 200_000.0f64.powf(if m == "ascent" { u } else { 1.0 - u });
                            (altitude, altitude * 0.3, 0.6)
                        }
                    };
                    // Along a great circle through the start.
                    let angle = along / ground;
                    let local_up = up * angle.cos() + ahead * angle.sin();
                    let local_ahead = ahead * angle.cos() - up * angle.sin();
                    (
                        local_up * (ground + altitude),
                        local_ahead - local_up * pitch_down,
                    )
                };
                // From the path's start, settled (a descent starts from a
                // settled orbit, not a jump from the ground).
                let (position, look) = path(0.0);
                h.look(position, look);
                h.settle(3000);
                let mut csv = String::from(
                    "t,altitude_m,ms,coarse,worst_px,scale,generated,budget,waiting,fading,plan_age,plan_ms,worst\n",
                );
                let (mut times, mut coarse, mut worst, mut scales) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut samples = Vec::new();
                // The render thread's milliseconds by phase, over the flight.
                let mut phases: std::collections::BTreeMap<&'static str, Vec<f64>> =
                    Default::default();
                let started = Instant::now();
                let mut captured = false;
                loop {
                    let t = started.elapsed().as_secs_f64();
                    if t > seconds {
                        break;
                    }
                    let (position, look) = path(t);
                    h.look(position, look);
                    let Some(ms) = h.frame() else { continue };
                    for &(name, phase_ms) in h.renderer.last_frame_phases() {
                        phases.entry(name).or_default().push(f64::from(phase_ms));
                    }
                    let (c, w, scale) = (
                        h.voxel_stat("coarse"),
                        h.voxel_stat("worst_px"),
                        h.voxel_stat("scale"),
                    );
                    let work = [
                        "chunks", "budget", "waiting", "fading", "plan_age", "plan_ms",
                    ]
                    .map(|k| h.voxel_stat(k));
                    csv += &format!(
                        "{t:.4},{:.1},{ms:.2},{c:.4},{w:.3},{scale:.3},{},{},{},{},{},{},{}
",
                        position.length() - ground,
                        work[0],
                        work[1],
                        work[2],
                        work[3],
                        work[4],
                        work[5],
                        h.voxel_word("worst")
                    );
                    // A frame after a capture waited for its readback.
                    if !captured {
                        times.push(ms);
                    }
                    coarse.push(c);
                    worst.push(w);
                    scales.push(scale);
                    captured = t >= samples.len() as f64 * sample;
                    if captured {
                        h.capture(&format!("stress_{n}_{:02}", samples.len()));
                        samples.push((position, look));
                    }
                }
                engine_fs::virtual_fs::write_file(
                    &h.out.join(format!("stress_{n}.csv")),
                    csv.as_bytes(),
                )
                .expect("stress csv");
                h.report(&format!("stress {mode} {seconds} s"), &times);
                let sorted = |v: &[f64]| {
                    let mut v: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
                    v.sort_by(f64::total_cmp);
                    v
                };
                let (w, scale) = (sorted(&worst), sorted(&scales));
                let at = |v: &[f64], q: f64| {
                    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize)
                        .copied()
                        .unwrap_or(f64::NAN)
                };
                println!(
                    "HARNESS stress {mode}: frames over 33 ms {} | coarse mean {:.4} | worst px p50 {:.2} p95 {:.2} max {:.2} | scale p95 {:.2} max {:.2}",
                    times.iter().filter(|&&ms| ms > 33.3).count(),
                    coarse.iter().filter(|c| c.is_finite()).sum::<f64>()
                        / coarse.len().max(1) as f64,
                    at(&w, 0.5),
                    at(&w, 0.95),
                    at(&w, 1.0),
                    at(&scale, 0.95),
                    at(&scale, 1.0)
                );
                let mut by_phase: Vec<(&str, f64, f64)> = phases
                    .iter_mut()
                    .map(|(name, v)| {
                        v.sort_by(f64::total_cmp);
                        (
                            *name,
                            v.iter().sum::<f64>() / v.len().max(1) as f64,
                            v[((v.len().max(1) - 1) as f64 * 0.95) as usize],
                        )
                    })
                    .collect();
                by_phase.sort_by(|a, b| b.1.total_cmp(&a.1));
                println!(
                    "HARNESS stress {mode} phases (mean/p95 ms): {}",
                    by_phase
                        .iter()
                        .filter(|p| p.1 >= 0.1)
                        .map(|(n, mean, p95)| format!("{n} {mean:.2}/{p95:.2}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                for (k, (position, look)) in samples.iter().enumerate() {
                    h.look(*position, *look);
                    h.settle(20_000);
                    h.capture(&format!("stress_{n}_{k:02}_ref"));
                }
            }
            "down" => {
                let camera = h.camera();
                let position = glam::DVec3::from_array(camera.position);
                let position = position - position.normalize() * number(1, 5.0);
                h.renderer.editor_mailbox().queue_camera(EditorCameraState {
                    position: position.to_array(),
                    ..camera
                });
                let times = h.settle(20_000);
                h.report(
                    &format!(
                        "down {} m, altitude {:?}",
                        number(1, 5.0),
                        h.renderer.camera_ground().altitude
                    ),
                    &times,
                );
                h.capture(&format!("down_{n}"));
            }
            other => panic!("unknown step {other}"),
        }
    }
    h.csv.finish().expect("frames.csv");
}
