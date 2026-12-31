//! The voxel planet pass inside the default deferred graph: pipeline and
//! attachment compatibility, residency settling, source removal and resize.
use helio_light_host::LightComponent;
use helio_pass_sky::host_rows::AtmosphereComponent;
use std::sync::{Arc, Mutex};

use glam::Vec3;
use helio::{
    required_experimental_features, required_experimental_features_with, required_wgpu_features,
    required_wgpu_features_with, required_wgpu_limits, Camera, RendererBuilder, RendererConfig,
};
use helio_core::RenderPass;
use helio_feature_api::{Feature, FeatureRegistrar, NodeDescriptor};
use helio_frame_api::{FrameNode, Slot};
use helio_pass_voxel_planet::chunks::pass::VOXEL_CHUNKS;
use helio_pass_voxel_planet::engine::{PlanetFrame, VOXEL_FRAME};
use helio_pass_voxel_planet::{Planet, PlanetRecipe};
use helio_presets::Preset;
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

mod common;
#[path = "voxel_pass_graph/mixed_tracers.rs"]
mod mixed_tracers;

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::PortReads;

/// One test at a time may hold a wgpu device (Pulsar-Native#1647). Creating and
/// using several devices on one adapter at once crashes some Windows drivers
/// with STATUS_ACCESS_VIOLATION, and libtest runs tests in parallel; this makes
/// `cargo test` safe without `--test-threads=1`. Each test takes it first.
/// (nextest runs one test per process; `.config/nextest.toml` also serializes
/// these suites in a `gpu-device` test group.)
static GPU_DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    // A test that panicked while holding the lock does not poison the rest.
    GPU_DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The engine's features over Helio's: the voxel terrain's and the media
/// kinds' (foliage, water, fog, post-process volumes), as the engine adds them.
fn voxel_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_voxel_planet::VoxelFeature)
        .with(helio_pass_foliage_gbuffer::FoliageFeature)
        .with(helio_pass_water_sim::WaterFeature)
        .with(helio_pass_volumetric_fog::FogFeature)
        .with(helio_pass_post_volumes::PostVolumesFeature)
        .with(helio_pass_sky::SkyFeature)
        .with(helio_pass_gi::GiFeature)
}

struct FinalResourceConsumer {
    decls: Vec<PortDecl>,
    io: FinalPorts,
    expected: [u32; 2],
    observed: Arc<Mutex<Vec<[u32; 2]>>>,
}

/// Adds a [`FinalResourceConsumer`] after the output, at the graph's
/// internal size.
struct FinalConsumerFeature(Arc<Mutex<Vec<[u32; 2]>>>);

impl Feature for FinalConsumerFeature {
    fn id(&self) -> &'static str {
        "test.final_consumer"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let observed = self.0.clone();
        registrar.node(
            NodeDescriptor::new(
                "test.final_consumer",
                "Final consumer",
                "Test",
                "Reads the frame after the output.",
                move |build| {
                    let (width, height) = build.env.internal_size();
                    build.graph.add_pass(Box::new(FinalResourceConsumer::new(
                        [width, height],
                        observed.clone(),
                    )));
                    Ok(())
                },
            )
            .with_ports::<FinalPorts>()
            .in_slot(Slot::Output, 0),
        );
    }
}
/// The ports of [`FinalResourceConsumer`].
struct FinalPorts {
    color: Port<Texture>,
}

impl Ports for FinalPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.read("color", helio_frame_api::color::SCENE_COLOR),
        }
    }
}

impl FinalResourceConsumer {
    fn new(expected: [u32; 2], observed: Arc<Mutex<Vec<[u32; 2]>>>) -> Self {
        let (decls, io) = FinalPorts::declared(Vec::new());
        Self {
            decls,
            io,
            expected,
            observed,
        }
    }
}

impl helio_core::RenderPass for FinalResourceConsumer {
    fn name(&self) -> &'static str {
        "FinalResourceConsumer"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    // A resize keeps the pass: it learns the new size here.
    fn on_resize(&mut self, _device: &wgpu::Device, size: helio_core::RenderSize) {
        self.expected = size.internal;
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let texture = ctx
            .texture(self.io.color)
            .expect("the frame's scene colour");
        let extent = [texture.width(), texture.height()];
        assert_eq!(extent, self.expected);
        self.observed.lock().unwrap().push(extent);
        Ok(())
    }
}

#[test]
fn chunk_pass_builds_settles_and_resizes_in_the_deferred_graph() {
    let _gpu = gpu_serial();
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel default graph");
            return;
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: required_wgpu_features(adapter.features()),
                required_limits: required_wgpu_limits(adapter.limits()),
                experimental_features: required_experimental_features(adapter.features()),
                ..Default::default()
            })
            .await
            .unwrap();
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let gpu_context = EngineGpuContext::new(Arc::clone(&device), Arc::clone(&queue));
        let mut gpu_store = SceneGpuStore::new(
            &gpu_context,
            SceneGpuConfig {
                classes: Vec::new(),
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        );
        helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
            &mut gpu_store,
            4,
            &device,
        );
        helio_mesh_host::MeshComponent::register_gpu_columns_growable(&mut gpu_store, 16, &device);
        helio_mats::host_rows::MaterialComponent::register_gpu_columns_growable(
            &mut gpu_store,
            16,
            &device,
        );
        helio_mesh_host::StaticObjectComponent::register_gpu_columns_growable(
            &mut gpu_store,
            16,
            &device,
        );
        helio_light_host::LightComponent::register_gpu_columns_growable(
            &mut gpu_store,
            16,
            &device,
        );
        let mirror = GpuMirrorHandle::new(Arc::new(gpu_store), Arc::clone(&queue));

        let mut config = RendererConfig::new(640, 360, wgpu::TextureFormat::Rgba8Unorm);
        config
            .features
            .edit::<helio_pass_foliage_place::FoliageSettings>()
            .enabled = false;
        let config = config.with_feature(helio_pass_voxel_planet::VoxelSettings::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let nodes = helio_presets::graphs::registry_for(
            &helio_presets::features::default_features()
                .extended(&voxel_features())
                .with(FinalConsumerFeature(observed.clone())),
        );
        let mut renderer = RendererBuilder::new(config.clone(), mirror)
            .with_feature(helio::AmbientLight {
                color: [0.5, 0.5, 0.6],
                intensity: 1.0,
            })
            .with_external_device()
            .with_graph(Preset::Deferred.pipeline_with(Arc::new(nodes)))
            .build(
                Arc::clone(&device),
                Arc::clone(&queue),
                640,
                360,
                config.surface_format,
            );
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Voxel graph smoke target"),
            size: wgpu::Extent3d {
                width: 640,
                height: 360,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());

        // The camera at the planet eye; the frame's origin follows it.
        let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
        let eye = planet.surface_point(glam::DVec3::new(0.2, 1.0, 0.3), 1.7);
        let up = eye.normalize().as_vec3();
        let forward = (up.any_orthonormal_vector() - up * 0.2).normalize();
        let camera = Camera::perspective_look_to(
            eye,
            forward,
            up,
            std::f32::consts::FRAC_PI_4,
            640.0 / 360.0,
            0.05,
            40_000_000.0,
        );

        // Without a planet frame the pass is inert.
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.render(&camera, &view).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let error = validation.pop().await;
        assert!(error.is_none(), "empty graph GPU validation: {error:?}");
        assert!(!renderer.offered(VOXEL_CHUNKS).unwrap().lock().has_world());

        // A host's first eye can be anywhere (an editor camera starts at the
        // planet's centre): nothing to stream there.
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        publish(&mut renderer, Some(PlanetFrame::single(planet.clone(), up)));
        let centre = Camera::perspective_look_to(
            glam::DVec3::new(8.0, 6.0, 12.0),
            forward,
            up,
            std::f32::consts::FRAC_PI_4,
            640.0 / 360.0,
            0.05,
            40_000_000.0,
        );
        // Until it settles: no frame count, as the world's pipelines compile
        // off the frame first (a debug build's frames outrun them: the world
        // keeps asking for frames until it can draw, and then has nothing to
        // stream).
        let started = std::time::Instant::now();
        while started.elapsed().as_secs() < 300 {
            renderer.render(&centre, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if !renderer.offered(VOXEL_CHUNKS).unwrap().lock().needs_frame() {
                break;
            }
        }
        let chunks = renderer.offered(VOXEL_CHUNKS).unwrap();
        let pass = chunks.lock();
        assert!(
            !pass.needs_frame(),
            "the centre never settled: {}; sun pages {:?}",
            pass.stats_line(),
            pass.sun_page_stats()
        );
        drop(pass);

        // Moved to the surface, it streams the planet around the eye until
        // settled: the plan for the old eye does not settle the new one
        // (hosts stop rendering once settled).
        let mut frames = 0;
        let started = std::time::Instant::now();
        loop {
            renderer.render(&camera, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let chunks = renderer.offered(VOXEL_CHUNKS).unwrap();
            let pass = chunks.lock();
            if pass.has_world() {
                frames += 1;
            }
            assert!(
                started.elapsed().as_secs() < 300,
                "residency did not settle"
            );
            if !pass.needs_frame() {
                break;
            }
        }
        let error = validation.pop().await;
        assert!(error.is_none(), "active graph GPU validation: {error:?}");
        let chunks = renderer.offered(VOXEL_CHUNKS).unwrap();
        let pass = chunks.lock();
        let stats = pass.stats();
        assert!(stats.resident_chunks > 1000, "{stats:?}");
        assert!(pass.settled());
        eprintln!(
            "VOXEL_GRAPH_SETTLED frames={frames} resident={}",
            stats.resident_chunks
        );
        drop(pass);
        // A still view stays settled: hosts render until it is (the editor
        // viewport goes idle only after its settling frames pass with no
        // request). Periodic counter readbacks used to request frames
        // forever.
        for still in 0..120 {
            renderer.render(&camera, &view).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            assert!(
                !renderer.offered(VOXEL_CHUNKS).unwrap().lock().needs_frame(),
                "a settled still view asked for frame {still}"
            );
        }

        // Every debug view the graph advertises (the editor's menu) has a
        // mode of its own and draws without validation errors.
        let views = renderer.available_debug_views();
        let mut modes: Vec<u32> = views.iter().map(|v| v.debug_mode).collect();
        modes.sort_unstable();
        let unique = modes.len();
        modes.dedup();
        assert_eq!(
            modes.len(),
            unique,
            "debug modes shared: {:?}",
            views
                .iter()
                .map(|v| (v.debug_mode, v.name))
                .collect::<Vec<_>>()
        );
        for v in &views {
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            renderer.set_debug_mode(v.debug_mode);
            for _ in 0..2 {
                renderer.render(&camera, &view).unwrap();
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let error = validation.pop().await;
            assert!(
                error.is_none(),
                "debug view {} ({}): {error:?}",
                v.debug_mode,
                v.name
            );
        }
        renderer.set_debug_mode(0);
        eprintln!(
            "DEBUG_VIEWS {}",
            views
                .iter()
                .map(|v| format!("{}={}", v.debug_mode, v.name))
                .collect::<Vec<_>>()
                .join(", ")
        );

        // Removing the volumes drops the planet's chunks.
        publish(&mut renderer, None);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.render(&camera, &view).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert!(validation.pop().await.is_none());
        let chunks = renderer.offered(VOXEL_CHUNKS).unwrap();
        let pass = chunks.lock();
        assert!(!pass.has_world());
        assert!(!pass.needs_frame());
        assert!(observed
            .lock()
            .unwrap()
            .contains(&[config.internal_width(), config.internal_height()]));
        drop(pass);

        // A resize resizes the graph in place; downstream passes see the new
        // size.
        publish(&mut renderer, Some(PlanetFrame::single(planet, up)));
        renderer.set_render_size(320, 180);
        let resized = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("final consumer resize"),
            size: wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer
            .render(&camera, &resized.create_view(&Default::default()))
            .unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert!(validation.pop().await.is_none());
        let resized_config = RendererConfig {
            width: 320,
            height: 180,
            ..config
        };
        assert_eq!(
            observed.lock().unwrap().last(),
            Some(&[
                resized_config.internal_width(),
                resized_config.internal_height()
            ])
        );
        assert!(renderer.offered(VOXEL_CHUNKS).unwrap().lock().has_world());
    });
}

/// Publish `frame` as the scene's voxel volumes (none: no volumes).
fn publish(renderer: &mut helio::Renderer, frame: Option<PlanetFrame>) {
    match frame {
        Some(frame) => renderer.set_scene_payload(&VOXEL_FRAME, Arc::new(frame)),
        None => renderer.set_scene_payloads(helio_core::ScenePayloads::default()),
    }
}

/// The deferred preset over the meshes' features and `features`, its nodes
/// of the kinds `bypass` bypassed.
fn deferred_graph(
    features: &helio_feature_api::FeatureSet,
    bypass: &[&str],
) -> Box<dyn helio::IntoGraph> {
    let preset = helio_mesh_host::presets::with(Preset::Deferred, features);
    if bypass.is_empty() {
        return Box::new(preset);
    }
    let registry = preset.registry().clone();
    let mut asset = Preset::Deferred.asset(&registry);
    let mut bypassed = 0;
    for node in &mut asset.nodes {
        if bypass.contains(&node.kind.as_str()) {
            node.params
                .insert("enabled".into(), serde_json::Value::Bool(false));
            bypassed += 1;
        }
    }
    assert_eq!(
        bypassed,
        bypass.len(),
        "the preset holds every kind bypassed"
    );
    Box::new(helio_graph_asset::GraphAssetPipeline::new(
        Arc::new(asset),
        registry,
    ))
}

struct Editor {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: helio::Renderer,
    target: wgpu::Texture,
    scene: pulsar_scenedb::SceneDb,
    sun: Option<pulsar_scenedb::Entity>,
    air: Option<pulsar_scenedb::Entity>,
}

fn editor(width: u32, height: u32) -> Option<Editor> {
    editor_with(width, height, voxel_features(), None, &[])
}

/// [`editor`] with `features`, GI's settings `gi` (none: its defaults) and
/// the preset's nodes of the kinds `bypass` bypassed (`enabled: false`).
fn editor_with(
    width: u32,
    height: u32,
    features: helio_feature_api::FeatureSet,
    gi: Option<helio_pass_gi::GiSettings>,
    bypass: &[&str],
) -> Option<Editor> {
    editor_on(width, height, features, gi, bypass, true)
}

/// [`editor_with`] on a device with hardware ray queries where the adapter
/// has them and `ray_queries` asks, without otherwise (the non-ray-tracing
/// tier: the meshes trace nothing, the terrain still does).
fn editor_on(
    width: u32,
    height: u32,
    features: helio_feature_api::FeatureSet,
    gi: Option<helio_pass_gi::GiSettings>,
    bypass: &[&str],
    ray_queries: bool,
) -> Option<Editor> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: editor overlays");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: required_wgpu_features_with(adapter.features(), ray_queries),
        required_limits: required_wgpu_limits(adapter.limits()),
        experimental_features: required_experimental_features_with(adapter.features(), ray_queries),
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let gpu_context = EngineGpuContext::new(Arc::clone(&device), Arc::clone(&queue));
    let mut gpu_store = SceneGpuStore::new(
        &gpu_context,
        SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
        &mut gpu_store,
        4,
        &device,
    );
    helio_mesh_host::MeshComponent::register_gpu_columns_growable(&mut gpu_store, 16, &device);
    helio_mats::host_rows::MaterialComponent::register_gpu_columns_growable(
        &mut gpu_store,
        16,
        &device,
    );
    helio_mesh_host::StaticObjectComponent::register_gpu_columns_growable(
        &mut gpu_store,
        16,
        &device,
    );
    helio_light_host::LightComponent::register_gpu_columns_growable(&mut gpu_store, 16, &device);
    let mirror = GpuMirrorHandle::new(Arc::new(gpu_store), Arc::clone(&queue));
    let mut scene = pulsar_scenedb::SceneDb::new();
    scene.world.attach_gpu_mirror(mirror.clone());
    let mut config = RendererConfig::new(width, height, wgpu::TextureFormat::Rgba8Unorm);
    config
        .features
        .edit::<helio_pass_foliage_place::FoliageSettings>()
        .enabled = false;
    let mut config = config.with_feature(helio_pass_voxel_planet::VoxelSettings::default());
    if let Some(gi) = gi {
        config = config.with_feature(gi);
    }
    let mut renderer = RendererBuilder::new(config.clone(), mirror)
        .with_feature(helio::AmbientLight {
            color: [0.5, 0.5, 0.6],
            intensity: 1.0,
        })
        .with_external_device()
        .with_boxed_graph(deferred_graph(&features, bypass))
        .build(
            Arc::clone(&device),
            Arc::clone(&queue),
            width,
            height,
            config.surface_format,
        );
    renderer.set_editor_mode(true);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("editor overlay target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    Some(Editor {
        device,
        queue,
        renderer,
        target,
        scene,
        sun: None,
        air: None,
    })
}

impl Editor {
    /// A directional sun shining from `towards`, and the scene's atmosphere
    /// row (`None` removes it).
    fn set_sky(
        &mut self,
        towards: Vec3,
        air: Option<helio_pass_sky::host_rows::AtmosphereComponent>,
    ) {
        let sun = *self.sun.get_or_insert_with(|| self.scene.world.spawn());
        self.scene.world.insert(
            sun,
            LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
                position_range: [0.0, 0.0, 0.0, f32::MAX],
                direction_outer: [-towards.x, -towards.y, -towards.z, 0.0],
                color_intensity: [1.0, 1.0, 1.0, 3.0],
                shadow_index: u32::MAX,
                light_type: helio_light_api::LightType::Directional as u32,
                ..Default::default()
            })),
        );
        let entity = *self.air.get_or_insert_with(|| self.scene.world.spawn());
        match air {
            Some(air) => self.scene.world.insert(entity, air),
            None => {
                self.scene
                    .world
                    .remove::<helio_pass_sky::host_rows::AtmosphereComponent>(entity);
            }
        }
        self.scene.world.flush_gpu_mirror(&self.queue);
    }

    /// Publish `frame` as the scene's voxel volumes (none: no volumes).
    fn show(&mut self, frame: Option<PlanetFrame>) {
        publish(&mut self.renderer, frame);
    }

    fn render(&mut self, camera: &Camera) {
        self.renderer
            .render(camera, &self.target.create_view(&Default::default()))
            .unwrap();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    /// Fractions of pixels in the grid's axis colours (red x axis, green z
    /// axis) and in its neutral grey line colour.
    fn rgba(&self) -> Vec<[u8; 4]> {
        let size = self.target.size();
        let row = (size.width * 4).div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * size.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        (0..size.height as usize)
            .flat_map(|y| {
                data[y * row as usize..][..size.width as usize * 4]
                    .chunks_exact(4)
                    .map(|px| <[u8; 4]>::try_from(px).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn overlay_fractions(&self) -> (f64, f64) {
        let pixels = self.rgba();
        let (mut axis, mut grey) = (0usize, 0usize);
        for px in &pixels {
            let [r, g, b] = [i32::from(px[0]), i32::from(px[1]), i32::from(px[2])];
            axis += usize::from((r > g + 40 && r > b + 30) || (g > r + 60 && g > b + 60));
            grey += usize::from((r - g).abs() < 12 && (g - b).abs() < 16 && r < 170);
        }
        (
            axis as f64 / pixels.len() as f64,
            grey as f64 / pixels.len() as f64,
        )
    }
}

/// Editor overlays in a camera-relative frame (world origin at the eye) must
/// stay in world space. The grid used to put its y = 0 plane through the eye:
/// pressed against voxel ground with a tiny near plane, every pixel hit it
/// next to the x axis and the view turned the axis' red.
#[test]
fn editor_overlays_stay_in_world_space_in_camera_relative_frames() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(320, 180) else {
        return;
    };
    let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let ground = planet.surface_point(glam::DVec3::new(0.2, 1.0, 0.3), 0.0);
    let up = ground.normalize();
    let forward = up.any_orthonormal_vector().as_vec3();
    editor.show(Some(PlanetFrame::single(planet.clone(), up.as_vec3())));
    let validation = editor
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    // An editor camera held against the ground: a few centimetres of
    // clearance, the smallest near plane and a planetary far plane.
    for step in 0..120 {
        let eye = ground + up * (0.02 + 0.004 * f64::from(step % 10));
        let camera = Camera::perspective_look_to(
            eye,
            forward,
            up.as_vec3(),
            std::f32::consts::FRAC_PI_4,
            16.0 / 9.0,
            0.05,
            40_000_000.0,
        );
        editor.render(&camera);
        if step % 20 == 19 {
            let (axis, _) = editor.overlay_fractions();
            assert!(
                axis < 0.001,
                "step {step}: {:.1}% of the view in grid axis colours",
                axis * 100.0
            );
        }
    }
    assert!(pollster::block_on(validation.pop()).is_none());

    // Near the world's origin the grid shows: above an empty scene, looking
    // down at the origin, the lines and both axes appear.
    editor.show(None);
    let eye = Vec3::new(3.0, 6.0, 3.0);
    let camera = Camera::perspective_look_at(
        eye,
        Vec3::ZERO,
        Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.1,
        1000.0,
    );
    for _ in 0..4 {
        editor.render(&camera);
    }
    let (axis, grey) = editor.overlay_fractions();
    assert!(
        axis > 0.001 && grey > 0.01,
        "grid missing: axis {axis:.4}, lines {grey:.4}"
    );
}

const EARTH_RADIUS: f64 = 6_360_000.0;
/// Earth's atmosphere preset: 100 km of air.
const AIR_THICKNESS: f64 = 100_000.0;

fn earth_air() -> helio_pass_sky::host_rows::AtmosphereComponent {
    AtmosphereComponent::from(
        helio_pass_sky::AtmosphereRow::earth().around_planet([0.0; 3], EARTH_RADIUS),
    )
}

fn mean_rgb(pixels: &[[u8; 4]]) -> [f64; 3] {
    std::array::from_fn(|c| {
        pixels.iter().map(|p| f64::from(p[c])).sum::<f64>() / pixels.len() as f64
    })
}

fn capture(editor: &Editor, name: &str, pixels: &[[u8; 4]]) {
    if let Ok(output) = std::env::var("HELIO_ATMOSPHERE_CAPTURE") {
        std::fs::create_dir_all(&output).unwrap();
        let size = editor.target.size();
        let bytes: Vec<_> = pixels.iter().flat_map(|p| p.iter().copied()).collect();
        image::save_buffer(
            std::path::Path::new(&output).join(format!("{name}.png")),
            &bytes,
            size.width,
            size.height,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
}

/// The same local camera and sun at two poles must see the same sky, and a
/// resize must not reset it. The atmosphere is a scene row; the sun is the
/// scene's directional light; the frame's origin follows the eye.
#[test]
fn atmosphere_follows_the_world_eye_and_sun_through_resize() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(256, 144) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let validation = editor
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let altitude = EARTH_RADIUS + 3_000.0;
    let cases = [
        (
            glam::DVec3::Y * altitude,
            Vec3::new(0.6, 0.8, 0.0),
            Vec3::Y,
            Vec3::new(0.4, 0.8, 0.2),
        ),
        (
            glam::DVec3::X * altitude,
            Vec3::new(0.8, -0.6, 0.0),
            Vec3::X,
            Vec3::new(0.8, -0.4, 0.2),
        ),
    ];
    let mut means = Vec::new();
    for (eye, forward, up, sun) in cases {
        editor.set_sky(sun.normalize(), Some(earth_air()));
        let camera = Camera::perspective_look_to(
            eye,
            forward,
            up,
            std::f32::consts::FRAC_PI_4,
            16.0 / 9.0,
            0.05,
            40_000_000.0,
        );
        for _ in 0..8 {
            editor.render(&camera);
        }
        let pixels = editor.rgba();
        capture(
            &editor,
            if up == Vec3::Y {
                "rotated_y"
            } else {
                "rotated_x"
            },
            &pixels,
        );
        let mean = mean_rgb(&pixels);
        eprintln!("ATMOSPHERE_ROTATED mean {mean:?}");
        means.push(mean);
    }
    assert!(
        means[0][2] > means[0][0] + 10.0,
        "day sky must be blue: {means:?}"
    );
    for c in 0..3 {
        assert!(
            (means[0][c] - means[1][c]).abs() < 6.0,
            "rotated sky mismatch: {means:?}"
        );
    }
    editor.renderer.set_render_size(320, 180);
    editor.target = editor.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("resized atmosphere"),
        size: wgpu::Extent3d {
            width: 320,
            height: 180,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let (eye, forward, up, _) = cases[1];
    let camera = Camera::perspective_look_to(
        eye,
        forward,
        up,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        40_000_000.0,
    );
    for _ in 0..8 {
        editor.render(&camera);
    }
    let mean = mean_rgb(&editor.rgba());
    for c in 0..3 {
        assert!(
            (mean[c] - means[1][c]).abs() < 6.0,
            "sky reset during resize: {mean:?} vs {:?}",
            means[1]
        );
    }
    assert!(pollster::block_on(validation.pop()).is_none());
}

/// The thin orbital limb must stay circular at any world orientation: no
/// light outside the shell, no dark sectors in it.
#[test]
fn orbital_atmosphere_has_no_wedges_outside_the_shell() {
    let _gpu = gpu_serial();
    const SIZE: u32 = 513;
    let Some(mut editor) = editor(SIZE, SIZE) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    editor.renderer.set_tsr_quality(None);
    editor.renderer.set_jitter_enabled(false);
    let radius = EARTH_RADIUS;
    for (case, distance_scale, up) in [
        ("north", 1.5, Vec3::Y),
        ("equator", 1.5, Vec3::X),
        ("south", 1.5, -Vec3::Y),
        ("opposite_equator", 1.5, -Vec3::X),
        ("tilted", 3.0, Vec3::new(0.3, 0.7, -0.4).normalize()),
        ("distant", 16.0, Vec3::new(-0.4, 0.2, 0.8).normalize()),
    ] {
        let distance = radius * distance_scale;
        let eye = up.as_dvec3() * distance;
        let outer_angle = ((radius + AIR_THICKNESS) / distance).asin();
        let half_fov_tan = outer_angle.tan() * 1.25;
        // The atmosphere alone: the night sky (stars, shooting stars) is its
        // own layer, drawn outside the shell on purpose.
        let mut air = earth_air();
        air.night_sky_enabled = 0;
        air.shooting_stars_enabled = 0;
        editor.set_sky(up, Some(air));
        let camera = Camera::perspective_look_to(
            eye,
            -up,
            up.any_orthonormal_vector(),
            (2.0 * half_fov_tan.atan()) as f32,
            1.0,
            0.05,
            400_000_000.0,
        );
        for _ in 0..4 {
            editor.render(&camera);
        }
        let pixels = editor.rgba();
        capture(&editor, case, &pixels);
        let mut outside = 0;
        let mut outside_bright = 0;
        let mut sectors = [[0usize; 2]; 24];
        for y in 0..SIZE {
            for x in 0..SIZE {
                let nx = 2.0 * (f64::from(x) + 0.5) / f64::from(SIZE) - 1.0;
                let ny = 2.0 * (f64::from(y) + 0.5) / f64::from(SIZE) - 1.0;
                let tan_theta = nx.hypot(ny) * half_fov_tan;
                let impact = distance * tan_theta / (1.0 + tan_theta * tan_theta).sqrt();
                let pixel = pixels[(y * SIZE + x) as usize];
                // FXAA may spread the edge over two pixels.
                if nx.hypot(ny) > outer_angle.tan() / half_fov_tan + 4.0 / f64::from(SIZE) {
                    outside += 1;
                    outside_bright += usize::from(pixel[2] > 4);
                }
                if impact > radius + 3_000.0 && impact < radius + 18_000.0 {
                    let azimuth = (ny.atan2(nx) + std::f64::consts::PI) / std::f64::consts::TAU;
                    let sector = ((azimuth * 24.0) as usize).min(23);
                    sectors[sector][0] += 1;
                    sectors[sector][1] += usize::from(pixel[2] > 20);
                }
            }
        }
        eprintln!("ORBITAL_ATMOSPHERE {case}: outside={outside_bright}/{outside}, limb sectors={sectors:?}");
        assert!(outside > 10_000);
        assert_eq!(
            outside_bright, 0,
            "{case}: light leaks outside the atmosphere"
        );
        for (sector, [count, bright]) in sectors.into_iter().enumerate() {
            assert!(
                count > 3 && bright * 10 >= count * 9,
                "{case}: dark limb sector {sector}: {bright}/{count}"
            );
        }
    }
}

/// From orbit with the sun on the horizon of the pole below, the limb is lit
/// on the sun's side and dark opposite, and a small sweep of the sun through
/// the terminator changes it smoothly.
#[test]
fn terminator_is_smooth_and_the_night_side_is_dark() {
    let _gpu = gpu_serial();
    const SIZE: u32 = 513;
    let Some(mut editor) = editor(SIZE, SIZE) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    editor.renderer.set_tsr_quality(None);
    editor.renderer.set_jitter_enabled(false);
    let radius = EARTH_RADIUS;
    let distance = radius * 1.5;
    let half_fov_tan = (((radius + AIR_THICKNESS) / distance).asin()).tan() * 1.25;
    let camera = Camera::perspective_look_to(
        glam::DVec3::Y * distance,
        -Vec3::Y,
        Vec3::Z,
        (2.0 * half_fov_tan.atan()) as f32,
        1.0,
        0.05,
        40_000_000.0,
    );
    let mut means = Vec::new();
    for (case, elevation) in [
        ("twilight_before", -0.005),
        ("twilight", 0.0),
        ("twilight_after", 0.005),
    ] {
        editor.set_sky(
            Vec3::new(1.0, elevation, 0.0).normalize(),
            Some(earth_air()),
        );
        for _ in 0..4 {
            editor.render(&camera);
        }
        let pixels = editor.rgba();
        capture(&editor, case, &pixels);
        let mut sides = [Vec::new(), Vec::new()];
        for y in 0..SIZE {
            for x in 0..SIZE {
                let nx = 2.0 * (f64::from(x) + 0.5) / f64::from(SIZE) - 1.0;
                let ny = 2.0 * (f64::from(y) + 0.5) / f64::from(SIZE) - 1.0;
                let tan_theta = nx.hypot(ny) * half_fov_tan;
                let impact = distance * tan_theta / (1.0 + tan_theta * tan_theta).sqrt();
                if impact > radius + 3_000.0 && impact < radius + 18_000.0 && nx.abs() > 0.3 {
                    sides[usize::from(nx > 0.0)]
                        .push(f64::from(pixels[(y * SIZE + x) as usize][2]));
                }
            }
        }
        let side_means = sides.map(|v| v.iter().sum::<f64>() / v.len() as f64);
        eprintln!("TWILIGHT_ATMOSPHERE {case}: blue={side_means:?}");
        let (lit, dark) = (
            side_means[0].max(side_means[1]),
            side_means[0].min(side_means[1]),
        );
        assert!(
            lit > dark + 20.0,
            "{case}: no day side on the limb: {side_means:?}"
        );
        assert!(dark < 8.0, "{case}: the night side glows: {side_means:?}");
        means.push(side_means);
    }
    for pair in means.windows(2) {
        for c in 0..2 {
            assert!(
                (pair[0][c] - pair[1][c]).abs() < 10.0,
                "abrupt twilight switch: {means:?}"
            );
        }
    }
}

/// Not only planets: the default placement puts flat ground at the world's
/// origin. A camera standing on it sees a blue sky above, a brighter horizon
/// and darker ground below it, and nothing once the atmosphere row is gone.
#[test]
fn atmosphere_over_flat_ground_without_a_planet() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(256, 144) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    editor.renderer.set_tsr_quality(None);
    editor.renderer.set_jitter_enabled(false);
    let validation = editor
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let sun = Vec3::new(0.3, 0.6, 0.2).normalize();
    editor.set_sky(
        sun,
        Some(AtmosphereComponent::from(
            helio_pass_sky::AtmosphereRow::earth(),
        )),
    );
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let up_camera = Camera::perspective_look_at(
        eye,
        eye + Vec3::new(-0.3, 1.0, 0.1),
        Vec3::Z,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.1,
        10_000.0,
    );
    for _ in 0..4 {
        editor.render(&up_camera);
    }
    let zenith = mean_rgb(&editor.rgba());
    let level_camera = Camera::perspective_look_at(
        eye,
        Vec3::new(-10.0, 2.0, 3.0),
        Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.1,
        10_000.0,
    );
    for _ in 0..4 {
        editor.render(&level_camera);
    }
    let pixels = editor.rgba();
    capture(&editor, "flat_horizon", &pixels);
    let width = editor.target.size().width as usize;
    let rows = pixels.len() / width;
    let row_mean = |row: usize| mean_rgb(&pixels[row * width..(row + 1) * width]);
    let (above, below) = (row_mean(rows / 2 - 6), row_mean(rows / 2 + 12));
    let sum = |c: [f64; 3]| c[0] + c[1] + c[2];
    eprintln!("FLAT_ATMOSPHERE zenith {zenith:?} above horizon {above:?} below {below:?}");
    assert!(
        zenith[2] > zenith[0] + 15.0,
        "zenith must be blue: {zenith:?}"
    );
    assert!(
        sum(above) > sum(zenith),
        "horizon must be brighter than the zenith"
    );
    assert!(sum(above) > sum(below), "ground must be below the horizon");
    editor.set_sky(sun, None);
    for _ in 0..4 {
        editor.render(&up_camera);
    }
    let removed = mean_rgb(&editor.rgba());
    assert!(
        removed.iter().all(|&c| c < 2.0),
        "atmosphere left behind after removal: {removed:?}"
    );
    assert!(pollster::block_on(validation.pop()).is_none());
}

/// Inspector edits get only one rendered frame before an idle viewport.
/// Discarding colour history must show that edit without rebuilding chunks.
#[test]
fn appearance_edit_is_visible_in_one_frame_without_rebuilding_residency() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(128, 72) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    editor
        .renderer
        .set_tsr_quality(Some(helio_pass_tsr::TsrQuality::Native));
    editor.renderer.set_jitter_enabled(false);
    editor.renderer.set_feature_live(helio::AmbientLight {
        color: [1.0; 3],
        intensity: 1.0,
    });
    let planet = Arc::new(
        Planet::new(PlanetRecipe {
            shape: helio_pass_voxel_planet::grid::Shape::Plane,
            plane_size_m: 1024.0,
            terrain: helio_pass_voxel_planet::layers::TerrainLayers::flat().source(7),
            ..Default::default()
        })
        .unwrap(),
    );
    let eye = glam::DVec3::Y * 20.0;
    // The volume as its owner shows it: with `appearance` (none: the
    // generator's own).
    let look = |appearance| {
        let mut frame = PlanetFrame::single(planet.clone(), Vec3::Y);
        frame.volumes[0].appearance = appearance;
        Some(frame)
    };
    editor.show(look(None));
    let camera = Camera::perspective_look_to(
        eye,
        -Vec3::Y,
        Vec3::Z,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        1000.0,
    );
    // Until the pass says it settled: the residency settles as its worker
    // threads deliver (wall clock), and these frames are a few hundred
    // pixels, so a count of frames ends first on a busy machine.
    let started = std::time::Instant::now();
    while started.elapsed().as_secs() < 300 {
        editor.render(&camera);
        if editor
            .renderer
            .offered(VOXEL_CHUNKS)
            .unwrap()
            .lock()
            .settled()
        {
            break;
        }
    }
    assert!(editor
        .renderer
        .offered(VOXEL_CHUNKS)
        .unwrap()
        .lock()
        .settled());
    for _ in 0..16 {
        editor.render(&camera);
    }
    let before = editor.rgba();
    let chunks = editor
        .renderer
        .offered(VOXEL_CHUNKS)
        .unwrap()
        .lock()
        .stats()
        .resident_chunks;
    let mean = |pixels: &[[u8; 4]], channel| {
        pixels.iter().map(|p| f64::from(p[channel])).sum::<f64>() / pixels.len() as f64
    };
    let mut appearance = helio_pass_voxel_planet::engine::TerrainAppearance::default();
    appearance.materials[helio_pass_voxel_planet::terrain::material::GRASS as usize].patches =
        Some([[0.85, 0.03, 0.03]; 3]);
    appearance.detail = [0.0; 4];
    let appearance = std::sync::Arc::new(appearance);
    editor.show(look(Some(appearance.clone())));
    editor
        .renderer
        .offered(helio_pass_tsr::CONTROL)
        .unwrap()
        .reset_history();
    editor.render(&camera);
    let after = editor.rgba();
    // A new look asks an on-demand host for frames while history settles.
    assert!(editor.renderer.needs_frame(), "a new look asks for frames");
    eprintln!(
        "appearance before {:?}, after {:?}",
        [mean(&before, 0), mean(&before, 1)],
        [mean(&after, 0), mean(&after, 1)]
    );
    assert!(mean(&after, 0) > mean(&after, 1) + 20.0);
    assert!(mean(&after, 0) > mean(&before, 0) + 20.0);
    assert_eq!(
        editor
            .renderer
            .offered(VOXEL_CHUNKS)
            .unwrap()
            .lock()
            .stats()
            .resident_chunks,
        chunks
    );
    // Settled, the same look published again is no change.
    for _ in 0..64 {
        if !editor.renderer.needs_frame() {
            break;
        }
        editor.render(&camera);
    }
    assert!(!editor.renderer.needs_frame(), "the new look never settled");
    editor.show(look(Some(appearance)));
    editor.render(&camera);
    assert!(!editor.renderer.needs_frame(), "the same look is no change");
    editor.show(look(None));
    editor
        .renderer
        .offered(helio_pass_tsr::CONTROL)
        .unwrap()
        .reset_history();
    editor.render(&camera);
    let restored = editor.rgba();
    assert!(mean(&restored, 1) > mean(&restored, 0));
    editor
        .renderer
        .set_tsr_quality(Some(helio_pass_tsr::TsrQuality::Quality));
    editor.render(&camera);
    assert_eq!(
        editor.renderer.renderer_config().tsr_quality,
        Some(helio_pass_tsr::TsrQuality::Quality)
    );
    assert!(editor.renderer.offered(helio_pass_tsr::CONTROL).is_some());
    editor.renderer.set_tsr_quality(None);
    editor.render(&camera);
    assert_eq!(editor.renderer.renderer_config().tsr_quality, None);
    assert!(editor.renderer.offered(helio_pass_tsr::CONTROL).is_none());
}

/// Voxel materials shown with materials of the scene, each its own: two blocks
/// side by side give off the light of the rows named for them, exchange them when
/// the rows are exchanged and follow a row that changes, while the ground, which
/// names none, keeps its look.
#[test]
fn each_voxel_material_shows_the_scene_material_named_for_it() {
    use helio_mats::host_rows::MaterialComponent;
    use helio_pass_voxel_planet::engine::{MaterialFace, MaterialTextures};
    use helio_pass_voxel_planet::terrain::material::{BRICK, PLANKS};
    let _gpu = gpu_serial();
    // What the blocks give off themselves is measured: no indirect light.
    let features = helio_feature_api::FeatureSet::new()
        .with(helio_pass_voxel_planet::VoxelFeature)
        .with(helio_pass_sky::SkyFeature);
    let Some(mut editor) = editor_with(128, 72, features, None, &[]) else {
        return;
    };
    if helio_pass_voxel_planet::chunks::scene::texture_capacity(&editor.device).is_none() {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_BINDING_ARRAYS: voxel scene materials");
        return;
    }
    editor.renderer.set_editor_mode(false);
    editor.renderer.set_jitter_enabled(false);
    editor.renderer.set_feature_live(helio::AmbientLight {
        color: [1.0; 3],
        intensity: 1.0,
    });
    let mut planet = Planet::clone(&flat_world(None));
    let ground = planet.surface_point(glam::DVec3::Y, 0.0);
    for (material, x) in [(BRICK, -2.0), (PLANKS, 2.0)] {
        planet
            .apply(helio_pass_voxel_planet::Brush {
                center: (ground + glam::DVec3::new(x, 0.0, 0.0)).to_array(),
                radius: 1.0,
                shape: helio_pass_voxel_planet::BrushShape::Cube,
                op: helio_pass_voxel_planet::BrushOp::Add,
                material,
                height: 0.0,
            })
            .unwrap();
    }
    let planet = Arc::new(planet);
    let paint = |editor: &mut Editor, colour: [f32; 3], old: Option<pulsar_scenedb::Entity>| {
        let world = &mut editor.scene.world;
        let entity = old.unwrap_or_else(|| world.spawn());
        let [r, g, b] = colour;
        let row = helio_mats::MaterialRow::new([0.0, 0.0, 0.0, 1.0], 0.9, 0.0, [r, g, b], 2.0);
        world.insert(entity, MaterialComponent::from(row));
        world.flush_gpu_mirror(&editor.queue);
        entity
    };
    let red = paint(&mut editor, [0.8, 0.02, 0.02], None);
    let blue = paint(&mut editor, [0.02, 0.02, 0.8], None);
    let look = |rows: [Option<pulsar_scenedb::Entity>; 2]| {
        let mut frame = PlanetFrame::single(planet.clone(), Vec3::Y);
        let shown = [BRICK, PLANKS].into_iter().zip(rows);
        frame.volumes[0].textures = shown
            .filter_map(|(material, row)| {
                let row = row?.index();
                Some(MaterialTextures {
                    material,
                    faces: [MaterialFace {
                        row,
                        // The light of the row is all there is to see.
                        colour: Some([0.0; 3]),
                    }; 3],
                    tile_m: 0.0,
                    scatter: false,
                })
            })
            .collect::<Vec<_>>()
            .into();
        Some(frame)
    };
    let camera = Camera::perspective_look_to(
        ground + glam::DVec3::Y * 9.0,
        -Vec3::Y,
        Vec3::Z,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        1000.0,
    );
    // The blocks' and the ground's mean colours. Up is +z and the view is
    // down, so +x is on the left.
    let seen = |editor: &mut Editor| {
        editor.settle_gi(&camera, 24, |_| {});
        let pixels = editor.rgba();
        [(80, 100), (28, 48), (60, 68)].map(|(from, to)| {
            let mut sum = [0.0f64; 3];
            for (y, x) in (30..42).flat_map(|y| (from..to).map(move |x| (y, x))) {
                for (sum, value) in sum.iter_mut().zip(pixels[y * 128 + x]) {
                    *sum += f64::from(value) / f64::from((to - from) as u32 * 12);
                }
            }
            sum.map(f64::round)
        })
    };
    editor.show(look([None, None]));
    let own = seen(&mut editor);
    editor.show(look([Some(red), Some(blue)]));
    let named = seen(&mut editor);
    editor.show(look([Some(blue), Some(red)]));
    let exchanged = seen(&mut editor);
    // The row BRICK shows turns green; nothing else is said of the volume.
    paint(&mut editor, [0.02, 0.8, 0.02], Some(blue));
    let changed = seen(&mut editor);
    eprintln!("own {own:?}\nnamed {named:?}\nexchanged {exchanged:?}\nchanged {changed:?}");
    let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 6.0);
    // Channel `c` is most of what is seen.
    let shines = |seen: [f64; 3], c: usize| {
        (0..3).all(|other| other == c || seen[c] > 3.0 * seen[other] && seen[c] > 80.0)
    };
    for block in 0..2 {
        assert!((0..3).all(|c| !shines(own[block], c)), "{own:?}");
    }
    assert!(shines(named[0], 0) && shines(named[1], 2), "{named:?}");
    assert!(
        shines(exchanged[0], 2) && shines(exchanged[1], 0),
        "{exchanged:?}"
    );
    assert!(
        shines(changed[0], 1) && shines(changed[1], 0),
        "{changed:?}"
    );
    for after in [named, exchanged, changed] {
        assert!(near(after[2], own[2]), "the ground: {after:?} {own:?}");
    }
}

/// Terrain under an atmosphere, from standing height to high above it, under
/// a high sun and a low one in view: no black frame (a non-finite value
/// spreading through temporal history, or a missing sky).
#[test]
fn terrain_under_an_atmosphere_is_lit_at_every_height() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(320, 180) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let radius = planet.grid().radius();
    let validation = editor
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let dir = glam::DVec3::new(0.2, 1.0, 0.3);
    let up = planet.surface_point(dir, 0.0).normalize();
    // High, and low ahead of the camera (the sun's disk in view).
    for (case, sun) in [
        (
            "high",
            (up + up.any_orthonormal_vector() * 0.6)
                .normalize()
                .as_vec3(),
        ),
        (
            "low",
            (up.any_orthonormal_vector() + up * 0.08)
                .normalize()
                .as_vec3(),
        ),
    ] {
        editor.set_sky(
            sun,
            Some(AtmosphereComponent::from(
                helio_pass_sky::AtmosphereRow::earth().around_planet([0.0; 3], radius),
            )),
        );
        for height in [2.0, 25.0, 300.0, 20_000.0] {
            let eye = planet.surface_point(dir, height);
            editor.show(Some(PlanetFrame::single(planet.clone(), sun)));
            let forward = (up.any_orthonormal_vector() - up * 0.2)
                .normalize()
                .as_vec3();
            let camera = Camera::perspective_look_to(
                eye,
                forward,
                up.as_vec3(),
                std::f32::consts::FRAC_PI_4,
                16.0 / 9.0,
                0.05,
                40_000_000.0,
            );
            let started = std::time::Instant::now();
            loop {
                editor.render(&camera);
                let settled = editor
                    .renderer
                    .offered(VOXEL_CHUNKS)
                    .unwrap()
                    .lock()
                    .settled();
                if settled || started.elapsed().as_secs() > 120 {
                    break;
                }
            }
            for _ in 0..8 {
                editor.render(&camera);
            }
            let pixels = editor.rgba();
            capture(&editor, &format!("terrain_{case}_{height}"), &pixels);
            let mean = mean_rgb(&pixels);
            eprintln!("TERRAIN_ATMOSPHERE {case} sun, {height} m: mean {mean:?}");
            // Backlit ground under a low sun is dark, but the sky around the sun
            // is not; under a high sun the lit ground fills the view.
            let brightest = pixels
                .iter()
                .map(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]))
                .max()
                .unwrap();
            assert!(
                brightest > 90,
                "{case} sun, {height} m: the view is black: {mean:?}"
            );
            // Display-linear Rgba8Unorm under reference-matched AgX Punchy:
            // sunlit grass at 2 m is ~[17, 24, 14] (sum ~55; ~18% darker than
            // the earlier polynomial AgX fit), well above a shadowed/black frame.
            if case == "high" {
                assert!(
                    mean.iter().sum::<f64>() > 45.0,
                    "{height} m: sunlit terrain too dark: {mean:?}"
                );
            }
        }
    }
    assert!(pollster::block_on(validation.pop()).is_none());
}

/// The pixels' sky rays stop where the frame's indirect diffuse resolves
/// occlusion (`helio_frame_api::lighting::indirect_occlusion`): GI's offer,
/// with its pixels' gather (its default) where its rays start off the
/// surface, with its probes alone twice their finest spacing, whatever that
/// spacing is; without GI building in the graph, the terrain's own reach
/// (none set).
#[test]
fn the_sky_rays_reach_follows_the_indirect_diffuse() {
    let _gpu = gpu_serial();
    let reach = |features, gi, bypass: &[&str]| {
        let editor = editor_with(64, 64, features, gi, bypass)?;
        Some(
            editor
                .renderer
                .offered(VOXEL_CHUNKS)
                .unwrap()
                .lock()
                .sky_reach(),
        )
    };
    let Some(default) = reach(voxel_features(), None, &[]) else {
        return;
    };
    assert_eq!(default, Some(helio_pass_gi::gather::OCCLUSION_START));
    let probes = helio_pass_gi::GiSettings {
        quality: helio_pass_gi::GiQuality::Probes,
        ..Default::default()
    };
    assert_eq!(
        reach(voxel_features(), Some(probes), &[]).unwrap(),
        Some(2.0 * helio_pass_gi::DEFAULT_FINEST_SPACING as f32)
    );
    let open_ground = helio_pass_gi::GiSettings {
        probe_spacing: Some(1.0),
        quality: helio_pass_gi::GiQuality::Probes,
        ..Default::default()
    };
    assert_eq!(
        reach(voxel_features(), Some(open_ground), &[]).unwrap(),
        Some(2.0)
    );
    // GI absent; GI's probe update bypassed in the graph: no indirect
    // diffuse, the terrain's own reach.
    let without_gi = helio_feature_api::FeatureSet::new()
        .with(helio_pass_voxel_planet::VoxelFeature)
        .with(helio_pass_sky::SkyFeature);
    assert_eq!(reach(without_gi, None, &[]).unwrap(), None);
    assert_eq!(
        reach(voxel_features(), Some(open_ground), &["helio.pass.gi"]).unwrap(),
        None
    );
}

// ---- GI over the voxel terrain ----
//
// GI's probes traced through the frame's ray streams by the voxel terrain's
// tracer (and the meshes', where the scene has meshes), in the deferred
// graph as the engine builds it.

/// The flat test world: a 5 km plane of 10 cm voxels, its ground 1.25 m
/// under the plane's height, with `wall` (a box of solid brick, centre and
/// half size) when given.
fn flat_world(wall: Option<(glam::DVec3, f64)>) -> Arc<Planet> {
    use helio_pass_voxel_planet::layers::TerrainLayers;
    let mut planet = Planet::new(PlanetRecipe {
        shape: helio_pass_voxel_planet::grid::Shape::Plane,
        voxel_size_m: 0.1,
        plane_size_m: 5_000.0,
        terrain: TerrainLayers::flat_at(-1.25).source(7),
        ..Default::default()
    })
    .unwrap();
    if let Some((centre, half)) = wall {
        planet
            .apply(helio_pass_voxel_planet::Brush {
                center: centre.to_array(),
                radius: half,
                shape: helio_pass_voxel_planet::BrushShape::Cube,
                op: helio_pass_voxel_planet::BrushOp::Add,
                material: helio_pass_voxel_planet::terrain::material::BRICK,
                height: 0.0,
            })
            .unwrap();
    }
    Arc::new(planet)
}

impl Editor {
    /// Renders `camera` until the terrain settles, then `frames` more (the
    /// probes' updates); `each` runs before every frame (a host's per-frame
    /// work: publishing the TLAS). A frame stands for the time GI's budgets
    /// are given for, whatever it takes here: they are rates
    /// (`helio_gi_api::BUDGET_RATE`), so by a fast card's own clock `frames`
    /// hold only a part of the probes' updates.
    fn settle_gi(&mut self, camera: &Camera, frames: usize, mut each: impl FnMut(&mut Self)) {
        self.renderer.set_frame_delta_override(Some(1.0 / 60.0));
        let started = std::time::Instant::now();
        loop {
            each(self);
            self.render(camera);
            // Settled: generated, and traced by ray streams in full (its
            // ray kernels compile off the frame).
            let chunks = self.renderer.offered(VOXEL_CHUNKS).unwrap();
            let pass = chunks.lock();
            if pass.settled() || started.elapsed().as_secs() > 600 {
                eprintln!(
                    "settled {} after {:.1} s",
                    pass.settled(),
                    started.elapsed().as_secs_f64()
                );
                break;
            }
        }
        for _ in 0..frames {
            each(self);
            self.render(camera);
        }
    }

    /// GI's clipmap and its probes' records.
    fn gi_probes(&self) -> (helio_pass_gi::Clipmap, Vec<u32>) {
        let clipmap = *self
            .renderer
            .offered(helio_pass_gi::GI_CLIPMAP)
            .expect("GI runs: the terrain traces its rays");
        let probes = self
            .renderer
            .buffer_of(helio_pass_gi::GI_PROBES)
            .expect("the probes");
        let words = self.read_words(probes);
        let updated = (0..helio_pass_gi::PROBES)
            .filter(|i| words[(i * helio_pass_gi::PROBE_WORDS + 6) as usize] >> 8 > 0)
            .count();
        let active = (0..helio_pass_gi::PROBES)
            .filter(|i| words[(i * helio_pass_gi::PROBE_WORDS + 6) as usize] & 1 == 1)
            .count();
        eprintln!(
            "GI probes: {updated} updated, {active} active; level 0 around {:?} (spacing {})",
            clipmap.first[0], clipmap.finest
        );
        (clipmap, words)
    }

    /// The frame's indirect diffuse (`INDIRECT_DIFFUSE`): a pixel's rgb
    /// irradiance / pi and the weight it holds the pixel with. The pixels'
    /// fronts: the buffer's second half is their backs, unlit on open ground.
    fn indirect_diffuse(&self) -> Option<Vec<[f32; 4]>> {
        let irradiance = self.renderer.buffer_of(helio_pass_gi::GI_IRRADIANCE)?;
        let words = self.read_words(irradiance);
        Some(
            words[..words.len() / 2]
                .chunks(2)
                .map(|w| {
                    [
                        half(w[0] & 0xffff),
                        half(w[0] >> 16),
                        half(w[1] & 0xffff),
                        half(w[1] >> 16),
                    ]
                })
                .collect(),
        )
    }

    /// The gather's signal 0 (luminance, chroma, hit distance a traced
    /// texel), as the last frame wrote it.
    fn gather_signal(&self) -> Option<Vec<f32>> {
        let signal = helio_pass_gi::GiSettings::default()
            .config()
            .pixels?
            .signal();
        let texture = self.renderer.view_of(signal.input(0))?.texture();
        let (width, height) = (texture.width(), texture.height());
        let row = (width * 8).div_ceil(256) * 256;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
        let mut out = Vec::new();
        for y in 0..height {
            for x in 0..width * 4 {
                let at = (y * row + x * 2) as usize;
                out.push(half(u32::from(u16::from_le_bytes([
                    bytes[at],
                    bytes[at + 1],
                ]))));
            }
        }
        Some(out)
    }

    /// `buffer`'s words (waits for the GPU: a test's readback).
    fn read_words(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
    }
}

fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = if e == 0 {
        m as f32 * 2f32.powi(-24)
    } else {
        (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

/// A probe's irradiance / pi toward unit `n` (luminance of its L1
/// harmonics), whether it was updated and whether it is active.
fn gi_probe(words: &[u32], index: u32, n: glam::DVec3) -> (f32, bool, bool) {
    let at = (index * helio_pass_gi::PROBE_WORDS) as usize;
    let h: Vec<[f32; 2]> = (0..6)
        .map(|w| [half(words[at + w] & 0xffff), half(words[at + w] >> 16)])
        .collect();
    let channels = [
        [h[0][0], h[1][1], h[3][0], h[4][1]],
        [h[0][1], h[2][0], h[3][1], h[5][0]],
        [h[1][0], h[2][1], h[4][0], h[5][1]],
    ];
    let n = n.as_vec3();
    let basis = [0.282095, 0.488603 * n.y, 0.488603 * n.z, 0.488603 * n.x];
    let e = channels.map(|c| (0..4).map(|k| c[k] * basis[k]).sum::<f32>().max(0.0));
    let state = words[at + 6];
    (
        0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2],
        state >> 8 > 0,
        state & 1 == 1,
    )
}

/// The finest level's probes of `clipmap` (storage index, world position).
fn finest_probes(
    clipmap: &helio_pass_gi::Clipmap,
) -> impl Iterator<Item = (u32, glam::DVec3)> + '_ {
    (0..helio_pass_gi::LEVEL_PROBES).map(|index| (index, clipmap.position(index)))
}

/// GI over an Earth's terrain under a high sun: the voxel tracer answers
/// every probe ray, so the finest probes over the ground take the sunlit
/// ground's bounce from below, and those under it meet rock on their rays
/// (insides): inactive.
#[test]
fn gi_probes_over_voxel_terrain_take_its_light() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(320, 180) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let planet = Arc::new(Planet::new(PlanetRecipe::default()).unwrap());
    let radius = planet.grid().radius();
    let dir = glam::DVec3::new(0.2, 1.0, 0.3);
    let up = planet.surface_point(dir, 0.0).normalize();
    let sun = (up + up.any_orthonormal_vector() * 0.3)
        .normalize()
        .as_vec3();
    editor.set_sky(
        sun,
        Some(AtmosphereComponent::from(
            helio_pass_sky::AtmosphereRow::earth().around_planet([0.0; 3], radius),
        )),
    );
    let eye = planet.surface_point(dir, 2.0);
    editor.show(Some(PlanetFrame::single(planet.clone(), sun)));
    let camera = Camera::perspective_look_to(
        eye,
        up.any_orthonormal_vector().as_vec3(),
        up.as_vec3(),
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        40_000_000.0,
    );
    editor.settle_gi(&camera, 120, |_| {});
    let (clipmap, words) = editor.gi_probes();
    let height = |p: glam::DVec3| p.length() - planet.surface_point(p.normalize(), 0.0).length();
    let (mut over, mut over_lit, mut under, mut under_inactive) = (0, 0, 0, 0);
    for (index, p) in finest_probes(&clipmap) {
        let (down, updated, active) = gi_probe(&words, index, -p.normalize());
        if !updated {
            continue;
        }
        let h = height(p);
        if (0.5..4.0).contains(&h) && active {
            over += 1;
            over_lit += usize::from(down > 0.01);
        } else if h < -1.0 {
            under += 1;
            under_inactive += usize::from(!active);
        }
    }
    eprintln!("GI over terrain: {over_lit} of {over} over it lit from below, {under_inactive} of {under} under it inactive");
    assert!(
        over > 500 && over_lit * 10 >= over * 9,
        "{over_lit} of {over}"
    );
    assert!(
        under > 500 && under_inactive * 20 >= under * 19,
        "{under_inactive} of {under}"
    );
}

/// GI's pixels' gather on a device without hardware ray queries (the
/// non-ray-tracing tier): the terrain's tracer alone answers the pixels'
/// rays, and the sunlit ground's indirect diffuse at its pixels comes from
/// them (the gather's, weight 1), not from the probes' stand-in.
#[test]
fn the_pixels_gather_runs_over_terrain_without_ray_queries() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor_on(320, 180, voxel_features(), None, &[], false) else {
        return;
    };
    assert!(!editor
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
    editor.renderer.set_editor_mode(false);
    let open = flat_world(None);
    let ground = open.surface_point(glam::DVec3::Y, 0.0);
    let up = open.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let sun = (up + side * 0.5).normalize().as_vec3();
    editor.set_sky(sun, None);
    editor.show(Some(PlanetFrame::single(open, sun)));
    let camera = Camera::perspective_look_to(
        ground + up * 1.7,
        (side - up * 0.6).normalize().as_vec3(),
        up.as_vec3(),
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        10_000.0,
    );
    editor.settle_gi(&camera, 0, |_| {});
    assert!(
        editor
            .renderer
            .graph_timeline()
            .passes
            .iter()
            .any(|pass| pass.name == "GIGather"),
        "the gather builds with the terrain's tracer alone"
    );
    // Until the gather's own signal (its rays' hits lit from the cache)
    // holds light at most of its traced texels and the indirect diffuse
    // holds most pixels, under a guard.
    let started = std::time::Instant::now();
    loop {
        editor.render(&camera);
        let image = editor.indirect_diffuse().unwrap_or_default();
        let lit = image
            .iter()
            .filter(|p| p[3] >= 1.0 && p[0] + p[1] + p[2] > 0.0)
            .count();
        let signal = editor.gather_signal().unwrap_or_default();
        let traced = signal.len() / 4;
        let gathered = signal.chunks(4).filter(|t| t[0] > 0.0).count();
        if lit * 2 > image.len().max(1) && gathered * 2 > traced.max(1) {
            eprintln!(
                "the gather's rays lit {gathered} of {traced} traced texels, the indirect                  diffuse {lit} of {} pixels, after {:.1} s",
                image.len(),
                started.elapsed().as_secs_f64()
            );
            break;
        }
        assert!(
            started.elapsed().as_secs() < 300,
            "the gather lit {gathered} of {traced} texels, {lit} of {} pixels",
            image.len()
        );
    }
}

/// A local light's shadow ray sees the terrain: a point light 2 m over flat
/// ground, and probes 8 m away beyond a brick wall (4 m high) between them.
/// Without the wall the light lights the ground the probes see; with it,
/// what reaches them (the light's gain: lit minus unlit) is a small
/// fraction (light bounced over the wall's top).
#[test]
fn a_terrain_wall_shadows_a_local_light_from_the_probes() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(320, 180) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let open = flat_world(None);
    let ground = open.surface_point(glam::DVec3::Y, 0.0);
    let up = open.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let wall = (ground + side * 4.0 + up * 1.0, 2.5);
    let light_at = ground + up * 2.0;
    let eye = ground + side * 10.0 + up * 1.7;
    let camera = Camera::perspective_look_to(
        eye,
        (-side).as_vec3(),
        up.as_vec3(),
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        10_000.0,
    );
    let light = editor.scene.world.spawn();
    // The probes past the wall, 1 to 3 m up: their light from below.
    let gain = |editor: &mut Editor, planet: Arc<Planet>| -> f32 {
        let mut levels = [0.0f32; 2];
        for (k, intensity) in [0.0f32, 400.0].into_iter().enumerate() {
            editor.scene.world.insert(
                light,
                LightComponent::from(helio_light_api::LightRow::from(helio_light_api::GpuLight {
                    position_range: [
                        light_at.x as f32,
                        light_at.y as f32,
                        light_at.z as f32,
                        60.0,
                    ],
                    color_intensity: [1.0, 1.0, 1.0, intensity],
                    shadow_index: u32::MAX,
                    light_type: helio_light_api::LightType::Point as u32,
                    ..Default::default()
                })),
            );
            editor.scene.world.flush_gpu_mirror(&editor.queue);
            editor.show(Some(PlanetFrame::single(planet.clone(), Vec3::Y)));
            editor.settle_gi(&camera, 120, |_| {});
            let (clipmap, words) = editor.gi_probes();
            let (mut sum, mut n) = (0.0, 0);
            for (index, p) in finest_probes(&clipmap) {
                let along = (p - ground).dot(side);
                let h = (p - ground).dot(up);
                if !(7.0..9.0).contains(&along) || !(1.0..3.0).contains(&h) {
                    continue;
                }
                let (down, updated, active) = gi_probe(&words, index, -up);
                if updated && active {
                    sum += down;
                    n += 1;
                }
            }
            assert!(n > 20, "{n} probes past the wall");
            levels[k] = sum / n as f32;
        }
        levels[1] - levels[0]
    };
    let without = gain(&mut editor, open);
    let with = gain(&mut editor, flat_world(Some(wall)));
    eprintln!("local light's gain past the wall: {with} with it, {without} without");
    assert!(
        without > 0.02,
        "the light lights the open ground: {without}"
    );
    assert!(
        with < 0.15 * without,
        "{with} with the wall, {without} without"
    );
}

/// A mesh on the terrain: a slab 6 m square, 3 m over flat ground, under a
/// high sun. The probes under it meet the slab above (the meshes' nearest
/// hit, nearer than the sky), and the ground they see is in the slab's
/// shadow (the terrain's hits' shadow rays stopped by the meshes): both
/// darker than probes in the open, which see the sky above and sunlit
/// ground below. Needs hardware ray queries (the meshes' tracer).
///
/// How much darker, for probes holding irradiance in L1 harmonics: an L1
/// probe's irradiance toward `n` is its rays' mean radiance plus a dipole,
/// `mean ± (1/2π)∫L cos`, and under a slab 6 m across a probe 1-2 m up sees
/// the horizon (sunlit ground and sky past the slab's edges) over about 40%
/// of the sphere's solid angle, though only a sixth of the upper
/// hemisphere's cosine weight and under a third of the lower's. That horizon lifts both of its values: integrated from
/// this world's rays (the open ground's radiance 0.26, the shaded ground's
/// 0.06, the slab's underside 0.13, the sky 0.5), L1 gives the probes under
/// the slab 0.45 of the open probes' irradiance from above and 0.64 from
/// below, where the exact cosine-weighted irradiance is 0.35 and 0.40. A
/// slab the rays did not see would leave above at 1; a shadow they did not
/// see would put below at about 1.3 (sunlit ground under the probe, the
/// horizon's light on top). The bounds sit between: 0.6 and 0.8. (Probes
/// that took rays before the terrain's tracer answered, the meshes'
/// answering alone, kept a world without ground for many updates: the
/// open probes' below at 0.18 instead of 0.26, under / open 0.84.)
#[test]
fn a_mesh_slab_on_terrain_shades_the_probes_under_it() {
    let _gpu = gpu_serial();
    let Some(mut editor) = editor(320, 180) else {
        return;
    };
    if !helio_pass_mesh_rays::mesh_rays_supported(&editor.device) {
        eprintln!("no ray queries: skipped");
        return;
    }
    editor.renderer.set_editor_mode(false);
    let planet = flat_world(None);
    let ground = planet.surface_point(glam::DVec3::Y, 0.0);
    let up = planet.grid().up(ground);
    let side = up.any_orthonormal_vector();
    let fwd = up.cross(side);
    let sun = (up + side * 0.2).normalize().as_vec3();
    editor.set_sky(sun, None);
    let slab = ground + up * 3.0;
    spawn_box(
        &mut editor.scene.world,
        slab.as_vec3(),
        (side.abs() * 3.0 + up.abs() * 0.2 + fwd.abs() * 3.0).as_vec3(),
        [0.6; 3],
    );
    editor.scene.world.flush_gpu_mirror(&editor.queue);
    editor.show(Some(PlanetFrame::single(planet.clone(), sun)));
    // The finest level (12 m across) holds both regions measured.
    let eye = ground + side * 4.0 + up * 1.7;
    let camera = Camera::perspective_look_to(
        eye,
        (-side).as_vec3(),
        up.as_vec3(),
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        10_000.0,
    );
    let mut rays = helio_mesh_host::ray_tracing::SceneDbRayTracing::partial(
        editor.device.clone(),
        editor.queue.clone(),
    );
    editor.settle_gi(&camera, 160, |editor| {
        editor.scene.world.flush_gpu_mirror(&editor.queue);
        rays.prepare(&editor.scene.world).unwrap();
        rays.publish(&mut editor.renderer);
    });
    let (clipmap, words) = editor.gi_probes();
    // Under the slab (its middle 3 m) and in the open (8 m off), 1 to 2 m
    // up: their light from above and below.
    let mut means = [[0.0f32; 2]; 2];
    let mut counts = [0usize; 2];
    for (index, p) in finest_probes(&clipmap) {
        let d = p - ground;
        let h = d.dot(up);
        if !(1.0..2.0).contains(&h) {
            continue;
        }
        let (x, z) = (d.dot(side), d.dot(fwd));
        let at = if x.abs() < 1.5 && z.abs() < 1.5 {
            0
        } else if x > 8.0 && x < 10.0 && z.abs() < 1.5 {
            1
        } else {
            continue;
        };
        let (above, updated, active) = gi_probe(&words, index, up);
        let (below, _, _) = gi_probe(&words, index, -up);
        if updated && active {
            means[at][0] += above;
            means[at][1] += below;
            counts[at] += 1;
        }
    }
    assert!(counts[0] > 10 && counts[1] > 10, "{counts:?}");
    let [under, open] = [0, 1].map(|k| means[k].map(|m| m / counts[k] as f32));
    eprintln!(
        "probes under the slab: above {}, below {}; in the open: above {}, below {}",
        under[0], under[1], open[0], open[1]
    );
    assert!(
        under[0] < 0.6 * open[0],
        "the slab is nearer than the sky: {under:?} {open:?}"
    );
    assert!(
        under[1] < 0.8 * open[1],
        "the ground under it is in its shadow: {under:?} {open:?}"
    );
}

/// An axis-aligned box of half extent `half` at `centre` in `colour`.
fn spawn_box(world: &mut pulsar_scenedb::World, centre: Vec3, half: Vec3, colour: [f32; 3]) {
    use helio_mats::host_rows::MaterialComponent;
    use helio_mesh_host::{MeshComponent, StaticObjectComponent};
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|k| if k == axis { sign } else { 0.0 }));
            let (u, v) = (
                Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 1) % 3))),
                Vec3::from_array(std::array::from_fn(|k| f32::from(k == (axis + 2) % 3))),
            );
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = (n + u * a + v * b) * half;
                vertices.push(helio_mesh_api::PackedVertex::from_components(
                    p.to_array(),
                    n.to_array(),
                    [0.0; 2],
                    u.to_array(),
                    1.0,
                ));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let mesh = world.spawn();
    world.insert(mesh, MeshComponent { vertices, indices });
    let material = world.spawn();
    let row = MaterialComponent::from(helio_mats::MaterialRow::new(
        [colour[0], colour[1], colour[2], 1.0],
        0.8,
        0.0,
        [0.0; 3],
        0.0,
    ));
    world.insert(material, row);
    let store = world.gpu_mirror().cloned().unwrap();
    let vertex_range = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let index_range = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    let transform = glam::Mat4::from_translation(centre);
    let object = StaticObjectComponent::from(helio_mesh_api::StaticObjectRow::new(
        mesh.index(),
        mesh.generation().wrapping_add(1),
        material.index(),
        material.generation().wrapping_add(1),
        transform,
        [centre.x, centre.y, centre.z, half.length()],
        index_range.count,
        index_range.offset,
        vertex_range.offset as i32,
        row.material_class,
        0,
        0,
    ));
    let entity = world.spawn();
    world.insert(entity, object);
}

/// Earth-scale (`R = 6,360,000 m`) zero-width rays leaving coarse voxel
/// faces (820 m cells and wider) with `Stream::with_origins()`
/// (`SceneHit::origin` or `ORIGIN_SURFACE`) at `surface_offset(p, 0.0)`: the
/// grid measured from the eye (`cell_point`) and `on_solid_face`'s
/// exposed-face resolution (`within > 0.0`) must let every outward grazing ray walk cleanly without
/// false self-hit or self-occlusion, while a zero-width ray starting inside the
/// same face without an origin still reports `inside` (`t == 0.0`).
#[test]
fn earth_scale_zero_width_origin_rays_leave_cleanly() {
    use helio_frame_api::rays::stream::{
        surface_offset, RayClass, SceneHit, SceneRay, Stream, StreamBuffers, SurfaceDetail,
        TracerId, MASK_ALL,
    };
    use helio_pass_voxel_planet::chunks::rays::{StreamBindings, StreamTracer};
    use helio_pass_voxel_planet::chunks::{
        residency, Capacity, ChunkWorld, ResidencyConfig, VolumeId,
    };

    let _gpu = gpu_serial();
    let Some(gpu) = common::gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: earth_scale_zero_width_origin_rays");
        return;
    };

    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let grid = planet.grid();
    // 820 m cells.
    let coarse = 13;
    assert!(coarse < grid.levels());

    let mut chunks = ChunkWorld::of_planet(
        &gpu.device,
        &gpu.queue,
        &planet,
        Capacity {
            chunks: 16_384,
            detail_pages: 16_384,
            footprints: 1_024,
            bricks: 65_536,
            counters: false,
        },
    );
    chunks.want_rays(helio_pass_voxel_planet::chunks::rays::RayKernels::ALL);
    chunks
        .wait_for_pipelines()
        .expect("the ray kernels compile");
    chunks.sync_edits(VolumeId(0), &planet);

    // Orbital viewpoint 250 km over a sloped spot so every resident surface
    // chunk in front of the eye is of `coarse` cells or wider.
    let dir = glam::DVec3::new(0.37, 0.81, 0.45).normalize();
    let up = planet.surface_point(dir, 0.0).normalize();
    let eye = planet.surface_point(dir, 250_000.0);
    let forward = (-up + up.any_orthonormal_vector() * 0.25).normalize();
    let right = forward.cross(up).normalize();
    let cam_up = right.cross(forward).normalize();
    let fov_y = std::f32::consts::FRAC_PI_4;
    let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, forward.as_vec3(), up.as_vec3());
    let proj = helio_core::depth::perspective(fov_y, 16.0 / 9.0, 100.0);
    let view_proj = proj * view;
    let pixel_angle = 2.0 * f64::from((fov_y * 0.5).tan()) / 180.0;
    let mut res_cfg = ResidencyConfig {
        footprints_per_frame: 512,
        generate_ms: None,
        ..Default::default()
    };
    res_cfg.plan.pixel_angle = pixel_angle;
    let cone = residency::View {
        forward,
        cos_half: (fov_y * 0.7).cos() as f64,
    };

    let started = std::time::Instant::now();
    let mut frame = 0u64;
    let mut settled = false;
    while started.elapsed().as_secs() < 120 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        chunks.update(
            &mut recorder,
            eye,
            glam::DVec3::ZERO,
            Some(cone),
            frame,
            &res_cfg,
        );
        chunks.draw(
            &mut recorder,
            frame,
            eye,
            view_proj,
            view_proj,
            [glam::Vec2::ZERO; 2],
            100.0,
            up.as_vec3(),
            [320, 180],
            None,
        );
        drop(recorder);
        gpu.queue.submit([encoder.finish()]);
        chunks.submitted();
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        frame += 1;
        if frame >= 4 && chunks.settled() {
            settled = true;
            break;
        }
    }
    assert!(settled, "Earth-scale orbital residency did not settle");

    // Verify coarse chunks are actually present in the resident set.
    let coarse_chunks = (0..chunks.chunk_count() as u32)
        .filter_map(|slot| chunks.chunk_at(slot))
        .filter(|(key, _)| key.level >= coarse)
        .count();
    assert!(
        coarse_chunks > 0,
        "expected resident chunks of level >= {coarse}"
    );

    // 1. Primary Nearest rays hitting the coarse terrain.
    let mut primary_rays = Vec::new();
    for iy in -6..=6 {
        for ix in -6..=6 {
            let d =
                (forward + right * (ix as f64 * 0.04) + cam_up * (iy as f64 * 0.04)).normalize();
            primary_rays.push(common::scene_ray(eye, eye, d, 1e30, 0.0));
        }
    }
    let (primary_hits, primary_surfaces) =
        common::trace_stream(gpu, &chunks, RayClass::Nearest, eye, &primary_rays, None, 0);

    let unpack_face = |bits: u32| -> glam::DVec3 {
        let x = ((bits & 0x3ff) as i32) - 511;
        let y = (((bits >> 10) & 0x3ff) as i32) - 511;
        let z = (((bits >> 20) & 0x3ff) as i32) - 511;
        glam::DVec3::new(f64::from(x), f64::from(y), f64::from(z)).normalize()
    };

    let mut samples: Vec<(glam::DVec3, glam::DVec3, u32)> = Vec::new();
    for ((h, s), r) in primary_hits
        .iter()
        .zip(&primary_surfaces)
        .zip(&primary_rays)
    {
        if h.t <= 0.0 || h.tracer() != TracerId(common::VOXEL_TRACER) || h.origin() == 0 {
            continue;
        }
        let d = glam::DVec3::from_array(r.dir.map(f64::from));
        let p = eye + d * f64::from(h.t);
        let n = unpack_face(s.face);
        samples.push((p, n, h.origin()));
    }
    assert!(
        samples.len() >= 50,
        "expected >= 50 coarse primary hits, got {}",
        samples.len()
    );

    // Helper that traces a stream with `Stream::with_origins()` populated.
    let trace_with_origins =
        |class: RayClass, rays: &[SceneRay], origins: &[u32]| -> Vec<SceneHit> {
            let stream = Stream::new("earth_exact", class, rays.len() as u32).with_origins();
            let buffers = StreamBuffers::new(&gpu.device, &stream);
            gpu.queue
                .write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
            buffers.set_count(&gpu.queue, rays.len() as u32);
            let cleared: Vec<SceneHit> = if class == RayClass::Occlusion {
                origins.iter().map(|&o| SceneHit::ask(0, o)).collect()
            } else {
                vec![SceneHit::default(); rays.len()]
            };
            gpu.queue
                .write_buffer(&buffers.hits, 0, bytemuck::cast_slice(&cleared));
            if let Some(origins_buf) = &buffers.origins {
                gpu.queue
                    .write_buffer(origins_buf, 0, bytemuck::cast_slice(origins));
            }
            let tracer = StreamTracer::new(&gpu.device, class, TracerId(common::VOXEL_TRACER))
                .with_detail(SurfaceDetail::Diffuse);
            tracer.write_frame(eye, |buf, bytes| gpu.queue.write_buffer(buf, 0, bytes));
            let cut = chunks.ray_cut().expect("ray_cut");
            assert!(cut.ready(tracer.kernels()));
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
                let bindings = StreamBindings {
                    header: &buffers.header,
                    rays: &buffers.rays,
                    hits: &buffers.hits,
                    surfaces: buffers.surfaces.as_ref(),
                    origins: buffers.origins.as_ref(),
                };
                tracer.trace(&gpu.device, &mut recorder, &cut, bindings, None);
            }
            gpu.queue.submit([encoder.finish()]);
            bytemuck::cast_slice(&common::read_buffer(
                gpu,
                &buffers.hits,
                buffers.hits.size(),
            ))
            .to_vec()
        };

    // 2. Zero-width grazing rays leaving coarse hits at `surface_offset(p - eye, 0.0)`
    //    with `Stream::with_origins()` carrying either the hit's exact origin word or
    //    `SceneHit::ORIGIN_SURFACE`.
    let mut rays = Vec::with_capacity(samples.len() * 2);
    let mut exact_origins = Vec::with_capacity(samples.len() * 2);
    let mut surface_origins = Vec::with_capacity(samples.len() * 2);
    for &(p, n, word) in &samples {
        let t1 = n.any_orthonormal_vector();
        let t2 = n.cross(t1).normalize();
        let off = f64::from(surface_offset((p - eye).as_vec3().to_array(), 0.0));
        let start = p + n * off;
        for out_dir in [
            (n * 0.35 + t1 * 0.93).normalize(),
            (n * 0.35 - t2 * 0.93).normalize(),
        ] {
            let mut ray = common::scene_ray(eye, start, out_dir, 1e30, 0.0);
            ray.cone = SceneRay::cone(0.0, 0.0, MASK_ALL);
            rays.push(ray);
            exact_origins.push(word);
            surface_origins.push(SceneHit::ORIGIN_SURFACE);
        }
    }

    let nearest_exact = trace_with_origins(RayClass::Nearest, &rays, &exact_origins);
    let nearest_surface = trace_with_origins(RayClass::Nearest, &rays, &surface_origins);
    let occl_exact = trace_with_origins(RayClass::Occlusion, &rays, &exact_origins);
    let occl_surface = trace_with_origins(RayClass::Occlusion, &rays, &surface_origins);

    let self_hit_exact = nearest_exact
        .iter()
        .filter(|h| h.t == 0.0 && h.tracer() == TracerId(common::VOXEL_TRACER))
        .count();
    let self_hit_surface = nearest_surface
        .iter()
        .filter(|h| h.t == 0.0 && h.tracer() == TracerId(common::VOXEL_TRACER))
        .count();
    let blocked_exact = occl_exact.iter().filter(|h| h.through()[0] < 0.99).count();
    let blocked_surface = occl_surface
        .iter()
        .filter(|h| h.through()[0] < 0.99)
        .count();
    let self_occl_exact = occl_exact
        .iter()
        .zip(&nearest_exact)
        .filter(|(o, n)| {
            o.through()[0] < 0.99
                && (o.t == 0.0
                    || n.tracer() != TracerId(common::VOXEL_TRACER)
                    || n.t <= 0.0
                    || o.t < n.t * 0.99)
        })
        .count();
    let self_occl_surface = occl_surface
        .iter()
        .zip(&nearest_surface)
        .filter(|(o, n)| {
            o.through()[0] < 0.99
                && (o.t == 0.0
                    || n.tracer() != TracerId(common::VOXEL_TRACER)
                    || n.t <= 0.0
                    || o.t < n.t * 0.99)
        })
        .count();

    eprintln!(
        "Earth-scale, level 13 on ({} rays): self_hit exact={self_hit_exact} surface={self_hit_surface}; \
         self_occluded exact={self_occl_exact} surface={self_occl_surface} (distant_terrain_occluded exact={blocked_exact} surface={blocked_surface})",
        rays.len()
    );
    assert_eq!(
        self_hit_exact, 0,
        "named-origin zero-width Nearest rays hit inside on departure"
    );
    assert_eq!(
        self_hit_surface, 0,
        "ORIGIN_SURFACE zero-width Nearest rays hit inside on departure"
    );
    assert_eq!(
        self_occl_exact, 0,
        "named-origin zero-width Occlusion rays self-occluded on departure"
    );
    assert_eq!(
        self_occl_surface, 0,
        "ORIGIN_SURFACE zero-width Occlusion rays self-occluded on departure"
    );
}

// ---- Terrain through portals and in secondary views ----

/// A camera looking over flat ground, `pitch` above the horizon.
fn pitched(eye: glam::DVec3, up: glam::DVec3, pitch: f32) -> (Camera, Vec3, Vec3) {
    let (up, side) = (up.as_vec3(), up.any_orthonormal_vector().as_vec3());
    let forward = side * pitch.cos() + up * pitch.sin();
    let camera_up = up * pitch.cos() - side * pitch.sin();
    let camera = Camera::perspective_look_to(
        eye,
        forward,
        camera_up,
        std::f32::consts::FRAC_PI_4,
        16.0 / 9.0,
        0.05,
        10_000.0,
    );
    (camera, forward, camera_up)
}

/// The mean colour of the pixels of the middle of a 320x180 picture, within
/// the opening of [`terrain_is_drawn_through_a_portal`].
fn middle(pixels: &[[u8; 4]]) -> [f64; 3] {
    let inside: Vec<[u8; 4]> = (75..105)
        .flat_map(|y| (130..190).map(move |x| pixels[y * 320 + x]))
        .collect();
    mean_rgb(&inside)
}

fn apart(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f64::max)
}

/// A portal set against the sky shows the ground its partner looks at: the
/// opening's pixels are what a camera sees looking there directly, and the
/// sky stays around it.
#[test]
fn terrain_is_drawn_through_a_portal() {
    use helio_portal_api::{PortalChainSet, PortalOpening, PortalRoute, PORTAL_CHAIN_SET};
    let _gpu = gpu_serial();
    let features = voxel_features().with(helio_pass_portal_instances::PortalFeature);
    let Some(mut editor) = editor_on(320, 180, features, None, &[], false) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let open = flat_world(None);
    let ground = open.surface_point(glam::DVec3::Y, 0.0);
    let up = open.grid().up(ground);
    let eye = ground + up * 4.0;
    let sun = up.as_vec3();
    editor.set_sky(sun, None);
    editor.show(Some(PlanetFrame::single(open, sun)));

    let (down, down_forward, _) = pitched(eye, up, -0.9);
    let (sky, sky_forward, sky_up) = pitched(eye, up, 0.9);
    editor.settle_gi(&down, 60, |_| {});
    let direct = middle(&editor.rgba());
    editor.settle_gi(&sky, 60, |_| {});
    let without = editor.rgba();
    assert!(
        apart(middle(&without), direct) > 20.0,
        "the sky and the ground look alike: {:?} {direct:?}",
        middle(&without)
    );

    // An opening 3 m ahead, showing the view pitched down about the eye.
    let eye_in_frame = eye - editor.renderer.world_origin();
    let ahead = sky_forward.as_dvec3();
    let right = sky_up.as_dvec3().cross(ahead);
    let transform = glam::DMat4::from_cols(
        right.extend(0.0),
        sky_up.as_dvec3().extend(0.0),
        ahead.extend(0.0),
        (eye_in_frame + ahead * 3.0).extend(1.0),
    );
    let turn = glam::DQuat::from_rotation_arc(down_forward.as_dvec3(), ahead);
    let content_to_drawn = glam::DMat4::from_translation(eye_in_frame)
        * glam::DMat4::from_quat(turn)
        * glam::DMat4::from_translation(-eye_in_frame);
    let chains = Arc::new(PortalChainSet {
        openings: vec![PortalOpening {
            transform,
            half_extent: glam::Vec2::new(0.8, 0.45),
            content_to_drawn,
            source_space: 0,
            destination_space: 0,
        }],
        chains: vec![PortalRoute {
            key: 1,
            openings: vec![0],
        }],
    });
    editor.renderer.set_scene_payload(&PORTAL_CHAIN_SET, chains);
    let validation = editor
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..90 {
        editor.render(&sky);
    }
    let error = pollster::block_on(validation.pop());
    assert!(error.is_none(), "{error:?}");
    let with = editor.rgba();
    let shown = middle(&with);
    eprintln!(
        "PORTAL direct {direct:?} through {shown:?} sky {:?}",
        middle(&without)
    );
    assert!(
        apart(shown, direct) < 12.0,
        "through the portal {shown:?}, directly {direct:?}"
    );
    // A corner stays sky.
    assert_eq!(with[10 * 320 + 10], without[10 * 320 + 10]);
}

/// Renders one capture view of the frame's own camera into targets of its
/// own, and copies its depth out.
struct CaptureProbe {
    target: Option<(wgpu::Texture, wgpu::TextureView)>,
    depth: Option<(wgpu::Texture, wgpu::TextureView)>,
    out: Arc<Mutex<Option<wgpu::Buffer>>>,
}

const PROBE_SIZE: u32 = 128;

impl helio_core::RenderPass for CaptureProbe {
    fn name(&self) -> &'static str {
        "CaptureProbe"
    }
    fn renders_views(&self) -> bool {
        true
    }
    fn render_views(&mut self, views: &mut helio_core::ViewContext<'_>) -> helio_core::Result<()> {
        if !views.can_render() {
            return Ok(());
        }
        let make = |format, usage| {
            let texture = views.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("capture probe"),
                size: wgpu::Extent3d {
                    width: PROBE_SIZE,
                    height: PROBE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        };
        let target = self.target.get_or_insert_with(|| {
            make(
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
        });
        let depth = self.depth.get_or_insert_with(|| {
            make(
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let camera = *views.camera_data;
        let rendered = views.render_view(&helio_core::ViewRequest {
            key: 0,
            mirrored: false,
            camera,
            width: PROBE_SIZE,
            height: PROBE_SIZE,
            target: &target.1,
            depth: &depth.1,
            depth_texture: &depth.0,
            seeds: &[(helio_frame_api::color::SCENE_COLOR, &target.0, &target.1)],
        })?;
        if rendered {
            let buffer = views.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("capture probe depth"),
                size: u64::from(PROBE_SIZE * PROBE_SIZE * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            views.encoder().copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &depth.0,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(PROBE_SIZE * 4),
                        rows_per_image: None,
                    },
                },
                depth.0.size(),
            );
            *self.out.lock().unwrap() = Some(buffer);
        }
        Ok(())
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

struct CaptureProbeFeature(Arc<Mutex<Option<wgpu::Buffer>>>);

impl Feature for CaptureProbeFeature {
    fn id(&self) -> &'static str {
        "test.capture_probe"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        let out = self.0.clone();
        registrar.node(
            NodeDescriptor::new(
                "test.capture_probe",
                "Capture probe",
                "Test",
                "Renders one capture view in the primary view.",
                move |build| {
                    if helio_frame_api::view::view_of(build.env).is_primary() {
                        build.graph.add_pass(Box::new(CaptureProbe {
                            target: None,
                            depth: None,
                            out: out.clone(),
                        }));
                    }
                    Ok(())
                },
            )
            .in_slot(Slot::LightingInputs, 40),
        );
    }
}

/// A secondary view (a water's reflection, a camera capture) draws the
/// terrain: its depth holds the ground where the camera looks down at it,
/// and nothing without volumes.
#[test]
fn a_capture_view_draws_the_terrain() {
    let _gpu = gpu_serial();
    let out = Arc::new(Mutex::new(None));
    let features = voxel_features().with(CaptureProbeFeature(out.clone()));
    let Some(mut editor) = editor_on(320, 180, features, None, &[], false) else {
        return;
    };
    editor.renderer.set_editor_mode(false);
    let open = flat_world(None);
    let ground = open.surface_point(glam::DVec3::Y, 0.0);
    let up = open.grid().up(ground);
    let sun = up.as_vec3();
    editor.set_sky(sun, None);
    editor.show(Some(PlanetFrame::single(open, sun)));
    let (camera, _, _) = pitched(ground + up * 1.7, up, -0.9);
    editor.settle_gi(&camera, 4, |_| {});
    let covered = |editor: &Editor| {
        let buffer = out.lock().unwrap().take().expect("a capture rendered");
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        editor
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let ground = bytemuck::cast_slice::<u8, f32>(&data)
            .iter()
            .filter(|&&d| d > 0.0)
            .count();
        ground as f64 / f64::from(PROBE_SIZE * PROBE_SIZE)
    };
    let drawn = covered(&editor);
    assert!(drawn > 0.9, "the capture holds ground at {drawn} of it");
    editor.show(None);
    editor.render(&camera);
    editor.render(&camera);
    assert_eq!(covered(&editor), 0.0);
}
