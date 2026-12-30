//! The bodies on the GPU against their cells on the CPU.

use super::*;
use helio_frame_api::rays::stream::{SceneHit, SceneRay, SceneSurface, StreamHeader, MASK_ALL};
use helio_voxel_world::Surface;

#[test]
fn a_level_is_the_coarsest_whose_cells_no_pixel_sees() {
    // Cells of 0.1 m: pixels up to 0.2 m wide show them, and dissolve
    // into the next level's from 0.1 x 2^0.75.
    assert_eq!(level_for(0.1, 0.0, 6, 0), 0.0);
    assert_eq!(level_for(0.1, 0.15, 6, 0), 0.0);
    let between = level_for(0.1, 0.19, 6, 0);
    assert!(between > 0.5 && between < 1.0, "{between}");
    assert_eq!(level_for(0.1, 0.8001, 6, 0), 3.0);
    assert_eq!(level_for(0.1, 100.0, 6, 0), 5.0);
    assert_eq!(level_for(0.1, 0.0, 6, 2), 2.0);
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> Option<Gpu> {
    gpu_with(wgpu::Features::empty())
}

/// A device with `extra` too, where the adapter has all of it.
fn gpu_with(extra: wgpu::Features) -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel bodies");
        return None;
    };
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & (extra | wgpu::Features::SHADER_EARLY_DEPTH_TEST),
        required_limits: wgpu::Limits {
            max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
            ..limits
        },
        ..Default::default()
    }))
    .unwrap();
    Some(Gpu { device, queue })
}

fn read<T: bytemuck::Pod>(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<T> {
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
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
    let data = staging.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}

/// Rocks turned, scaled and dug, far from the world's origin: the first dug
/// from the second's shape.
fn rocks() -> BodiesFrame {
    rocks_of(&[Surface::Blocks; 3])
}

/// Those rocks, each with its surface.
fn rocks_of(voxels: &[Surface; 3]) -> BodiesFrame {
    use helio_voxel_world::body::rock::RockRecipe;
    let recipe = |seed, size, voxel, voxels| RockRecipe {
        seed,
        size,
        voxel,
        roughness: 0.9,
        craters: 0.5,
        surface: 18,
        inside: 16,
        ore: 21,
        ore_share: 0.05,
        voxels,
    };
    let whole = Arc::new(VoxelBody::rock(recipe(3, 24.0, 0.25, voxels[1])));
    let mut dug = VoxelBody::rock(recipe(3, 24.0, 0.25, voxels[0]));
    let edit = dug.ball(DVec3::new(0.0, 9.0, 2.0), 5.0, None);
    assert!(!edit.is_empty());
    let other = Arc::new(VoxelBody::rock(recipe(8, 11.0, 0.1, voxels[2])));
    let at =
        |id: u64, shape: &Arc<VoxelBody>, p: [f64; 3], turn: [f64; 3], scale: f64| BodyInstance {
            id,
            shape: shape.clone(),
            look: 0,
            position: ORIGIN + DVec3::from_array(p),
            rotation: DQuat::from_euler(glam::EulerRot::XYZ, turn[0], turn[1], turn[2]),
            scale,
            space: 0,
        };
    BodiesFrame {
        looks: vec![BodyLook::default()],
        bodies: vec![
            at(
                1,
                &Arc::new(dug),
                [-16.0, 0.0, -50.0],
                [0.4, 1.1, -0.3],
                1.0,
            ),
            at(2, &whole, [14.0, 3.0, -58.0], [2.0, -0.7, 0.9], 1.3),
            at(3, &other, [2.0, -9.0, -34.0], [0.0, 0.2, 3.0], 0.8),
        ],
        ..BodiesFrame::default()
    }
}

const ORIGIN: DVec3 = DVec3::new(4.0e6, -2.0e5, 7.0e5);
const SIZE: [u32; 2] = [256, 160];

fn camera(eye: Vec3) -> helio_core::GpuCameraUniforms {
    let view = Mat4::from_translation(-eye);
    let proj = helio_core::depth::perspective(0.9, SIZE[0] as f32 / SIZE[1] as f32, 0.05);
    helio_core::GpuCameraUniforms::new(view, proj, eye, 0.05, 1e4, 0, [0.0; 2], proj * view)
}

fn world(
    gpu: &Gpu,
    frame: &BodiesFrame,
    camera: &helio_core::GpuCameraUniforms,
    number: u64,
    world: &mut BodyWorld,
) {
    world.programs.smooth = frame.smooth();
    let buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[*camera; 2]),
            usage: wgpu::BufferUsages::STORAGE,
        });
    world.update(
        &gpu.queue,
        frame,
        &View {
            camera,
            camera_buffer: &buffer,
            origin: ORIGIN,
            // Pixels narrow enough that every body shows its finest cells.
            size: [SIZE[0] * 8, SIZE[1] * 8],
            frame: number,
        },
        true,
    );
}

/// The first solid of `frame` along a ray, by the cells themselves: how far, in
/// which body, and how squarely it is met. The GPU keeps the distances of a
/// smooth surface to a 64th of a cell, so its surface lies up to that much
/// deeper: farther along a ray the less squarely it is met.
fn cast(frame: &BodiesFrame, origin: DVec3, dir: DVec3) -> Option<(f64, usize, f64)> {
    let hits = frame.bodies.iter().enumerate().filter_map(|(i, b)| {
        let back = b.rotation.inverse();
        let o = back * (ORIGIN + origin - b.position) / b.scale;
        let hit = b.shape.raycast(o, back * dir, 1e3)?;
        let squarely = if b.shape.is_smooth() {
            hit.normal.dot(back * dir).abs()
        } else {
            1.0
        };
        Some((hit.distance * b.scale, i, squarely))
    });
    hits.min_by(|a, b| a.0.total_cmp(&b.0))
}

/// How many rays [`scattered_rays`] are.
const COUNT: u32 = 4096;

/// Rays from all about [`rocks`], each towards somewhere among them.
fn scattered_rays() -> Vec<(DVec3, DVec3)> {
    let random = |i: u32, k: u32| {
        let h = (i * 7 + k).wrapping_mul(2654435761);
        f64::from((h ^ h >> 15).wrapping_mul(2246822519) >> 8) / f64::from(1u32 << 24)
    };
    (0..COUNT)
        .map(|i| {
            let from = DVec3::new(
                random(i, 0) * 80.0 - 40.0,
                random(i, 1) * 60.0 - 30.0,
                random(i, 2) * -90.0,
            );
            let to = DVec3::new(
                random(i, 3) * 50.0 - 25.0,
                random(i, 4) * 40.0 - 20.0,
                random(i, 5) * -50.0 - 25.0,
            );
            (from, (to - from).normalize())
        })
        .collect()
}

/// `rays` as a stream's, each as wide as `width` (m) all along.
fn scene_rays(rays: &[(DVec3, DVec3)], width: f32) -> Vec<SceneRay> {
    rays.iter()
        .map(|(o, d)| {
            SceneRay::new(
                o.as_vec3().to_array(),
                500.0,
                d.as_vec3().to_array(),
                SceneRay::cone(width, 0.0, MASK_ALL),
            )
        })
        .collect()
}

/// What the bodies answer `rows`: the nearest hits, the occlusion ones, and
/// the nearest hits' surfaces.
fn traced(
    gpu: &Gpu,
    bodies: &mut BodyWorld,
    rows: &[SceneRay],
) -> (Vec<SceneHit>, Vec<SceneHit>, Vec<SceneSurface>) {
    let buffer = |bytes: &[u8]| {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
    };
    let header = buffer(bytemuck::bytes_of(&StreamHeader::of(COUNT)));
    let stream = buffer(bytemuck::cast_slice(rows));
    let empty = vec![SceneHit::default(); COUNT as usize];
    let [nearest, occluded] = [(); 2].map(|_| buffer(bytemuck::cast_slice(&empty)));
    let surfaces = buffer(bytemuck::cast_slice(&vec![
        SceneSurface::default();
        COUNT as usize
    ]));
    let number = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[5u32, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for (program, hits) in [
        (Program::Nearest, &nearest),
        (Program::SurfaceFull, &nearest),
        (Program::Occlusion, &occluded),
    ] {
        bodies.programs.want(program);
        bodies.programs.compiled[&(program, bodies.programs.smooth)]
            .wait()
            .unwrap();
        let Some(Pipelines::Rays(pipeline)) = bodies.programs.ready(program) else {
            panic!("no ray program");
        };
        let shades = program == Program::SurfaceFull;
        let mut buffers = vec![&header, &stream, hits, &number];
        if shades {
            buffers.push(&surfaces);
        }
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bodies.programs.layouts.stream[usize::from(shades)],
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bodies.looks[0].group.as_ref().unwrap(), &[]);
        pass.set_bind_group(1, &group, &[]);
        let [x, y, z] = helio_frame_api::rays::stream::groups(COUNT);
        pass.dispatch_workgroups(x, y, z);
    }
    gpu.queue.submit([encoder.finish()]);
    (
        read(gpu, &nearest),
        read(gpu, &occluded),
        read(gpu, &surfaces),
    )
}

/// Walks bounded by the hull's planes meet what walks from face to face of the
/// box do, at the finest level and at coarser ones, whose cells reach past the
/// hull.
#[test]
fn hull_planes_change_no_hit() {
    let Some(gpu) = gpu() else { return };
    let frame = rocks();
    let camera = camera(Vec3::ZERO);
    let mut bodies = BodyWorld::new(Programs::new(
        &gpu.device,
        helio_core::ViewDescription::PRIMARY,
    ));
    world(&gpu, &frame, &camera, 1, &mut bodies);
    let rays = scattered_rays();
    // As wide as a ray's footprint: cells of the finest level, and of coarser.
    let widths = [0.0, 0.6, 1.2, 3.0];
    let trace =
        |bodies: &mut BodyWorld| widths.map(|w| traced(&gpu, bodies, &scene_rays(&rays, w)));
    let bounded = trace(&mut bodies);
    bodies.storage.open_hulls(&gpu.device, &gpu.queue);
    let open = trace(&mut bodies);
    for ((width, bounded), open) in widths.iter().zip(&bounded).zip(&open) {
        let met = open.0.iter().filter(|h| h.t > 0.0).count();
        let differ = (0..COUNT as usize)
            .filter(|&i| {
                let [a, b] = [bounded.0[i], open.0[i]];
                (a.t > 0.0) != (b.t > 0.0)
                    || (a.t - b.t).abs() > 0.01
                    || (bounded.1[i].t > 0.0) != (open.1[i].t > 0.0)
            })
            .count();
        eprintln!("width {width}: {met} of {COUNT} rays meet a body, {differ} differ");
        assert!(met > 500, "width {width}: {met}");
        // A ray along an edge may pass it on the other side.
        assert!(differ * 500 < met, "width {width}: {differ} of {met}");
    }
}

/// A picture of the bodies is their voxels: each pixel's depth where the
/// CPU's ray through it meets one, and none where it meets none.
#[test]
fn pixels_show_the_voxels_their_rays_meet() {
    pixels_show(rocks());
}

/// And their smooth surfaces, blocks beside them.
#[test]
fn pixels_show_the_smooth_surfaces_their_rays_meet() {
    pixels_show(rocks_of(&MIXED));
}

const MIXED: [Surface; 3] = [Surface::Smooth, Surface::Smooth, Surface::Blocks];

fn pixels_show(mut frame: BodiesFrame) {
    let Some(gpu) = gpu() else { return };
    let eye = Vec3::new(1.0, 2.0, 3.0);
    let camera = camera(eye);
    let mut bodies = BodyWorld::new(Programs::new(
        &gpu.device,
        helio_core::ViewDescription::PRIMARY,
    ));
    world(&gpu, &frame, &camera, 1, &mut bodies);
    // One moves for the next frame.
    frame.bodies[1].position.x += 0.5;
    world(&gpu, &frame, &camera, 2, &mut bodies);
    assert!(bodies.storage.settled());
    bodies.programs.want(Program::Draw);
    bodies.programs.compiled[&(Program::Draw, bodies.programs.smooth)]
        .wait()
        .unwrap();
    let Some(Pipelines::Draw([outside, inside])) = bodies.programs.ready(Program::Draw) else {
        panic!("no draw programs");
    };
    let texture = |format| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let targets = helio_frame_api::gbuffer::color_targets().map(|t| texture(t.unwrap().format));
    let views = targets
        .each_ref()
        .map(|t| t.create_view(&Default::default()));
    let depth = texture(wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut recorder = helio_core::CommandRecorder::from_encoder(&mut encoder);
        let mut pass = recorder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &views.each_ref().map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            }),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        bodies.draw(&mut pass, [outside, inside], None);
    }
    let row = (SIZE[0] * 4).next_multiple_of(256);
    let copied = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE[1]),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..depth.as_image_copy()
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &copied,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE[1]),
            },
        },
        depth.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let depths: Vec<f32> = read(&gpu, &copied);
    let proj = Mat4::from_cols_array(&camera.proj);
    let (mut met, mut wrong, mut per_body) = (0, Vec::new(), [0; 3]);
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let ndc = [
                (x as f32 + 0.5) / SIZE[0] as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / SIZE[1] as f32 * 2.0,
            ];
            let dir = Vec3::new(ndc[0] / proj.x_axis.x, ndc[1] / proj.y_axis.y, -1.0).as_dvec3();
            let hit = cast(&frame, eye.as_dvec3(), dir.normalize());
            let shown = depths[(y * row / 4 + x) as usize];
            let shown = (shown > 0.0).then(|| {
                f64::from(helio_core::depth::view_depth(&proj, shown)).abs() * dir.length()
            });
            if let Some((_, body, _)) = hit {
                met += 1;
                per_body[body] += 1;
            }
            let same = match (hit, shown) {
                (Some((a, _, squarely)), Some(b)) => (a - b).abs() * squarely < 0.02,
                (None, None) => true,
                _ => false,
            };
            if !same {
                wrong.push((x, y, hit, shown));
            }
        }
    }
    eprintln!(
        "{met} pixels of bodies {per_body:?}, {} differ; {} KB of shapes",
        wrong.len(),
        bodies.storage.bytes() >> 10
    );
    assert!(per_body.iter().all(|n| *n > 500), "{per_body:?}");
    // A ray along an edge may pass it on the other side.
    assert!(
        wrong.len() * 200 < met,
        "{:?}",
        &wrong[..wrong.len().min(8)]
    );
}

/// The ray streams meet the voxels the CPU's rays do, from outside, from
/// between the bodies and from under their ground; an occlusion ray is
/// stopped exactly where one is met.
/// With the scene's texture table, as in a level: what lights a probe or a
/// diffuse bounce binds no texture, so its program may not name the table.
#[test]
fn every_program_compiles_beside_the_scenes_textures() {
    let Some(gpu) = gpu_with(helio_core::TEXTURE_BINDING_ARRAYS) else {
        return;
    };
    let mut bodies = BodyWorld::new(Programs::new(
        &gpu.device,
        helio_core::ViewDescription::default(),
    ));
    if bodies.programs.scene.is_none() {
        eprintln!("GPU_VALIDATION_SKIPPED: no binding arrays");
        return;
    }
    for (program, smooth) in [
        Program::Draw,
        Program::Nearest,
        Program::Occlusion,
        Program::SurfaceDiffuse,
        Program::SurfaceFull,
    ]
    .into_iter()
    .flat_map(|program| [(program, false), (program, true)])
    {
        bodies.programs.smooth = smooth;
        bodies.programs.want(program);
        if let Err(error) = bodies.programs.compiled[&(program, bodies.programs.smooth)].wait() {
            panic!("{program:?}, smooth {smooth}: {error}");
        }
    }
}

/// A scene without a body for a frame lets the bodies go and not their
/// programs: the next body is drawn with those.
#[test]
fn programs_outlive_the_bodies() {
    let Some(gpu) = gpu() else { return };
    let view = helio_core::ViewDescription::PRIMARY;
    let mut shared = Shared::default();
    shared
        .world(&gpu.device, view)
        .programs
        .want(Program::Nearest);
    let started = |shared: &mut Shared| {
        let programs = &shared.world(&gpu.device, view).programs;
        std::ptr::from_ref(
            programs.compiled[&(Program::Nearest, false)]
                .wait()
                .unwrap(),
        )
    };
    let first = started(&mut shared);
    shared.clear();
    assert!(shared.world.is_none() && shared.idle.is_some());
    shared.clear();
    assert_eq!(started(&mut shared), first);
    assert!(shared.idle.is_none());
}

#[test]
fn rays_meet_the_voxels() {
    rays_meet(rocks());
}

#[test]
fn rays_meet_the_smooth_surfaces() {
    rays_meet(rocks_of(&MIXED));
}

fn rays_meet(frame: BodiesFrame) {
    let Some(gpu) = gpu() else { return };
    let camera = camera(Vec3::ZERO);
    let mut bodies = BodyWorld::new(Programs::new(
        &gpu.device,
        helio_core::ViewDescription::PRIMARY,
    ));
    world(&gpu, &frame, &camera, 1, &mut bodies);
    let rays = scattered_rays();
    let rows = scene_rays(&rays, 0.0);
    let (nearest, occluded, surfaces) = traced(&gpu, &mut bodies, &rows);
    let (mut met, mut inside, mut wrong) = (0, 0, Vec::new());
    for (i, (o, d)) in rays.iter().enumerate() {
        let hit = cast(&frame, *o, *d).map(|(t, _, squarely)| (t, squarely));
        let row = nearest[i];
        let found = (row.t > 0.0).then_some(f64::from(row.t));
        met += usize::from(hit.is_some());
        inside += usize::from(row.t > 0.0 && row.inside());
        let same = match (hit, found) {
            (Some((a, squarely)), Some(b)) => (a - b).abs() * squarely < 0.01,
            (None, None) => true,
            _ => false,
        };
        if !same || (occluded[i].t > 0.0) != found.is_some() {
            wrong.push((i, hit, found, occluded[i].t));
        }
        if found.is_some() {
            assert_eq!(row.tracer().0, 5);
            let s = surfaces[i];
            let face = Vec3::from_array(helio_frame_api::rays::stream::unpack_unit(s.face));
            assert!(
                face.dot(d.as_vec3()) < 1e-3,
                "ray {i}: a face seen from behind"
            );
            assert!(
                s.base_color()[..3].iter().sum::<f32>() > 0.02,
                "ray {i}: black"
            );
        }
    }
    eprintln!(
        "{met} of {COUNT} rays meet a body, {inside} from inside, {} differ",
        wrong.len()
    );
    assert!(met > 1000 && inside > 20, "{met} {inside}");
    assert!(
        wrong.len() * 200 < met,
        "{:?}",
        &wrong[..wrong.len().min(8)]
    );
}

/// A piece that breaks off is seen whole in the frame it leaves the ground,
/// however little of it the frames before had time for.
#[test]
fn a_piece_is_whole_in_the_frame_it_leaves_the_ground() {
    let Some(gpu) = gpu() else { return };
    let mut body = VoxelBody::rock(helio_voxel_world::body::rock::RockRecipe {
        seed: 5,
        size: 40.0,
        voxel: 0.1,
        roughness: 0.6,
        craters: 0.2,
        surface: 18,
        inside: 16,
        ore: 21,
        ore_share: 0.0,
        voxels: Surface::Blocks,
    });
    assert!(!body.ball(DVec3::ZERO, 1.0, None).is_empty());
    let coming = [Arc::new(body)];
    coming[0].make_trees();
    let finest = |s: &super::Storage| s.drawn(&coming[0]).map(|d| d.finest);
    let sync = |s: &mut super::Storage, shown: &[Arc<VoxelBody>], coming, frame| {
        s.sync(&gpu.device, &gpu.queue, shown.iter(), coming, frame, false);
    };

    let mut storage = super::Storage::new(&gpu.device);
    sync(&mut storage, &[], &coming, 1);
    assert_ne!(finest(&storage), Some(0), "a frame had time for all of it");
    sync(&mut storage, &coming, &[], 2);
    assert_eq!(finest(&storage), Some(0));

    // One nobody announced comes over the frames.
    let mut storage = super::Storage::new(&gpu.device);
    sync(&mut storage, &coming, &[], 1);
    assert_ne!(finest(&storage), Some(0));
}

#[test]
fn bodies_ask_for_frames_until_their_shapes_are_up_and_then_stop() {
    let Some(gpu) = gpu() else { return };
    let mut bodies = BodyWorld::new(Programs::new(
        &gpu.device,
        helio_core::ViewDescription::PRIMARY,
    ));
    bodies.programs.want(Program::Draw);
    world(
        &gpu,
        &rocks(),
        &camera(Vec3::new(0.0, 0.0, 20.0)),
        1,
        &mut bodies,
    );
    for program in bodies.programs.compiled.values() {
        program.wait().unwrap();
    }
    assert!(!bodies.pending(), "everything is up");

    // A shape too large for one frame's time.
    let large = [Arc::new(VoxelBody::rock(
        helio_voxel_world::body::rock::RockRecipe {
            seed: 5,
            size: 40.0,
            voxel: 0.1,
            roughness: 0.6,
            craters: 0.2,
            surface: 18,
            inside: 16,
            ore: 21,
            ore_share: 0.0,
            voxels: Surface::Blocks,
        },
    ))];
    large[0].make_trees();
    bodies.storage.sync(
        &gpu.device,
        &gpu.queue,
        std::iter::empty(),
        &large,
        2,
        false,
    );
    assert!(bodies.pending(), "chunks are still to come");
}
