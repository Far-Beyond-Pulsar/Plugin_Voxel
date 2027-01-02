//! What the voxel plugin's examples add to the shared example scene:
//! the columns of a voxel world's look, ray-tracing input and moving objects.
#![allow(dead_code)]

pub use example_scene::*;

use glam::Mat4;
use helio::Renderer;
use helio_light_api::GpuLight;
use helio_light_host::LightComponent;
use helio_mesh_host::StaticObjectComponent;
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

/// [`example_scene::new_scene_db`] with this plugin's columns.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db_with_gpu_mirror_and(device, queue, |_| {})
}

/// [`new_scene_db_with_gpu_mirror`] plus extra column registrations made
/// before the mirror is attached (registration needs the store mutably).
pub fn new_scene_db_with_gpu_mirror_and(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    register_extra: impl FnOnce(&mut pulsar_scenedb::gpu::SceneGpuStore),
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
            gpu_store, 4, device,
        );
        helio_pass_post_volumes::host_rows::CameraPostProcessComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::GlobalFogComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::LocalFogVolumeComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::VolumetricFogSettingsComponent::register_gpu_columns_growable(
            gpu_store,
            4096,
            device,
        );
        register_extra(gpu_store);
    })
}

/// The scene's meshes as each frame's ray-tracing input, on a device with
/// ray queries: the TLAS (and its instances' surfaces) the GI probes' mesh
/// tracer traces. A partial projection: what it cannot represent (foliage,
/// masked or blended materials, ...) is left out, so the probes see past it.
/// `HELIO_SCENE_RAYS=off` publishes none (for A/B: no mesh GI).
pub struct SceneRays {
    projection: Option<helio_mesh_host::ray_tracing::SceneDbRayTracing>,
    failed: bool,
}

impl SceneRays {
    pub fn new(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> Self {
        let projection = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            .then_some(())
            .filter(|_| std::env::var("HELIO_SCENE_RAYS").as_deref() != Ok("off"))
            .map(|_| {
                helio_mesh_host::ray_tracing::SceneDbRayTracing::partial(
                    device.clone(),
                    queue.clone(),
                )
            });
        Self {
            projection,
            failed: false,
        }
    }

    /// Publishes this frame's to `renderer`: after flushing SceneDB, before
    /// rendering.
    pub fn publish(&mut self, world: &World, renderer: &mut Renderer) {
        let Some(projection) = &mut self.projection else {
            return;
        };
        match projection.prepare(world) {
            Ok(_) => projection.publish(renderer),
            Err(error) => {
                if !std::mem::replace(&mut self.failed, true) {
                    log::warn!("scene rays: {error}");
                }
            }
        }
    }
}

pub fn spawn_object_with_movability(
    world: &mut World,
    mesh: Entity,
    material: Entity,
    transform: Mat4,
    radius: f32,
    movability: Option<helio::Movability>,
) -> SceneResult<Entity> {
    let entity = spawn_object(world, mesh, material, transform, radius)?;
    if let Some(movability) = movability {
        set_object_movability(world, entity, movability)?;
    }
    Ok(entity)
}

/// Keep the CPU mobility promise and the GPU shadow partition flag in sync.
pub fn set_object_movability(
    world: &mut World,
    entity: Entity,
    movability: helio::Movability,
) -> SceneResult<()> {
    {
        let Some(mut object) = world.get_mut::<StaticObjectComponent>(entity) else {
            return Err("object entity has no StaticObjectComponent");
        };
        let flag = helio_mesh_api::INSTANCE_FLAG_MOVABLE;
        if movability.can_move() {
            object.flags |= flag;
        } else {
            object.flags &= !flag;
        }
    }
    world.insert(entity, movability);
    Ok(())
}

/// Move a previously spawned object by updating its authoritative SceneDB row.
pub fn update_object_transform(
    world: &mut World,
    _renderer: &mut Renderer,
    entity: Entity,
    transform: Mat4,
) -> SceneResult<()> {
    let Some(object) = world.get::<StaticObjectComponent>(entity).copied() else {
        return Err("object entity has no StaticObjectComponent");
    };
    let bounds = [
        transform.w_axis.x,
        transform.w_axis.y,
        transform.w_axis.z,
        object.bounds[3],
    ];
    let moved: StaticObjectComponent = object.with_transform(transform, bounds);
    // An object already there is left alone (a write marks the row changed
    // even when equal: see `update_light`).
    if moved != object {
        if let Some(mut row) = world.get_mut::<StaticObjectComponent>(entity) {
            *row = moved;
        }
    }
    Ok(())
}

/// Replace a previously spawned light's parameters in the World. SceneDB's
/// insert-time GPU mirroring uploads the change automatically; no per-frame
/// resubmission step exists to call anymore.
///
/// A light whose row is already `light` is left alone: a write marks the
/// row changed even when equal, and what keeps results while the scene's
/// buffers hold (the reference path tracer's sum) would restart every frame.
pub fn update_light(world: &mut World, entity: Entity, light: GpuLight) {
    let row = LightComponent::from(helio_light_api::LightRow::from(light));
    if world
        .get::<LightComponent>(entity)
        .is_some_and(|existing| *existing == row)
    {
        return;
    }
    if let Some(mut existing) = world.get_mut::<LightComponent>(entity) {
        *existing = row;
    }
}

/// Author one persistent camera-settings row per view. Interactive examples call
/// this after editing their controls, before flushing the world's GPU mirror.
pub fn set_camera_postprocess(
    world: &mut World,
    view_id: u32,
    settings: &helio_pass_postprocess::PostProcessSettings,
) {
    use helio_pass_post_volumes::host_rows::CameraPostProcessComponent;
    let existing = world
        .query::<&CameraPostProcessComponent>()
        .find(|(_, row)| row.view_id == view_id)
        .map(|(entity, _)| entity);
    let entity = existing.unwrap_or_else(|| world.spawn());
    world.insert(
        entity,
        CameraPostProcessComponent::from(helio_pass_post_volumes::CameraPostProcessRow::new(
            view_id, settings,
        )),
    );
}
