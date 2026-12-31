//! The terrain through portals (`helio_portal_api`).
//!
//! A portal chain shows its content through a rigid map, so the frame's
//! camera carried back by that map sees the content in its own world pixel
//! for pixel. [`VoxelPortalPass`] traces the terrain for that camera, beyond
//! the chain's deepest opening and within its openings on screen, and
//! publishes the hits into the frame's G-buffer where the chain shows them
//! (`publish_portal`), after the portals' aperture mask. The chains are
//! drawn one after another from one set of targets, so portals cost the
//! pixels they show, not targets of their own each.
//!
//! The chunks drawn are the primary view's: ground that only a portal shows
//! is as fine as the camera's distance to it asks, not the portal's.

use glam::{DVec3, Mat3, Mat4, Vec2, Vec3, Vec4};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{PassContext, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer::{self, GBufferTargets};
use helio_portal_api::{LiveChain, PortalChainSet, PortalOpening, PortalRoute};

use super::pass::{trace_camera, VoxelWorldRef, VOXEL_WORLD};
use super::scene::SceneMaterialPorts;
use super::{CaptureState, CaptureView, PortalPublish};
use crate::engine::{PlanetFrame, VOXEL_FRAME};

/// The ports of [`VoxelPortalPass`].
#[derive(Clone, Copy)]
pub struct PortalPorts {
    targets: GBufferTargets,
    depth: Port<Texture>,
    scene: SceneMaterialPorts,
    frame: Opt<Value<PlanetFrame>>,
    world: Opt<Value<VoxelWorldRef>>,
    set: Opt<Value<PortalChainSet>>,
    live: Opt<Value<Vec<LiveChain>>>,
    chains: Opt<Buffer>,
    stages: Opt<Buffer>,
    mask: Opt<Texture>,
}

impl Ports for PortalPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            targets: GBufferTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            scene: SceneMaterialPorts::declare(io),
            frame: io.payload(VOXEL_FRAME),
            world: io.maybe("voxel_world", VOXEL_WORLD),
            set: io.payload(helio_portal_api::PORTAL_CHAIN_SET),
            live: io.maybe("portal_live_chains", helio_portal_api::PORTAL_LIVE_CHAINS),
            chains: io.maybe("portal_chains", helio_portal_api::PORTAL_CHAINS),
            stages: io.maybe("portal_stages", helio_portal_api::PORTAL_STAGES),
            mask: io.maybe("portal_mask", helio_portal_api::PORTAL_MASK),
        }
    }
}

/// The primary view's G-buffer drawer through portal chains
/// ([the module](self)). A member only while the frame has chains.
pub struct VoxelPortalPass {
    decls: Vec<PortDecl>,
    io: PortalPorts,
    state: CaptureState,
    last_jitter: Vec2,
    live: bool,
}

impl VoxelPortalPass {
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let (decls, io) = PortalPorts::declared(Vec::new());
        Self {
            decls,
            io,
            state: CaptureState::new(device, size),
            last_jitter: Vec2::ZERO,
            live: false,
        }
    }
}

impl RenderPass for VoxelPortalPass {
    fn name(&self) -> &'static str {
        "VoxelPortals"
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        if let Some(buffers) = scene.scene_buffers() {
            self.live = helio_portal_api::portal_chain_set(buffers).is_some();
        }
        self.live
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::graph::RenderSize) {
        self.state.resize(device, size.internal);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(world), Some(frame), Some(set), Some(live)) = (
            ctx.try_value(self.io.world),
            ctx.try_value(self.io.frame),
            ctx.try_value(self.io.set),
            ctx.try_value(self.io.live),
        ) else {
            return Ok(());
        };
        let (Some(chains), Some(stages), Some(mask)) = (
            ctx.try_buffer(self.io.chains),
            ctx.try_buffer(self.io.stages),
            ctx.try_view(self.io.mask),
        ) else {
            return Ok(());
        };
        if frame.volumes.is_empty() || live.is_empty() {
            return Ok(());
        }
        let targets = self.io.targets.ports().map(|port| ctx.view(port));
        let gbuffer = targets.each_ref();
        let depth = ctx.view(self.io.depth);

        let camera = ctx.camera_data;
        let world_origin = ctx.world_origin;
        let (_, view_proj, prev_view_proj) = trace_camera(camera, world_origin);
        let drawn_eye = Vec3::from_slice(&camera.position_near[..3]).as_dvec3();
        let near = camera.position_near[3];
        let jitter_now = Vec2::from_slice(&camera.jitter_frame[..2]);
        let jitter = [
            jitter_now,
            std::mem::replace(&mut self.last_jitter, jitter_now),
        ];
        let size = [ctx.width, ctx.height];
        let scene = self.io.scene.read(ctx);
        let views = scene.as_ref().map(|scene| scene.table.view_refs());
        let scene_inputs = scene
            .as_ref()
            .zip(views.as_deref())
            .map(|(scene, views)| scene.inputs(views));

        let mut cmds = ctx.graphics_cmds();
        let encoder = &mut cmds;
        let world = world.world();
        // Row `i` of the GPU's chains is `live[i]`; shallowest first, so a
        // chain's holes are filled after it.
        for (index, chain) in live.iter().enumerate() {
            let Some(route) = set.chains.iter().find(|route| route.key == chain.key) else {
                continue;
            };
            let Some(rect) = chain_rect(&set, route, drawn_eye, view_proj, near, size) else {
                continue;
            };
            let Some(clip_plane) = deepest_plane(&set, route) else {
                continue;
            };
            let map = chain.content_to_drawn.as_dmat4();
            let content_eye = map.inverse().transform_point3(drawn_eye);
            let turn = Mat4::from_mat3(Mat3::from_mat4(chain.content_to_drawn));
            // Where the content was drawn last frame: the chain's map then
            // is in its GPU row, which the publish reads for moved chains;
            // the trace's last projection takes this frame's.
            let prev = prev_view_proj
                * Mat4::from_translation((map.transform_point3(content_eye) - drawn_eye).as_vec3())
                * turn;
            world.draw_secondary(
                encoder,
                &mut self.state,
                &CaptureView {
                    frame: ctx.frame_num,
                    eye: world_origin + content_eye,
                    eye_frame: content_eye.as_vec3(),
                    view_proj: view_proj * turn,
                    prev_view_proj: prev,
                    jitter,
                    near,
                    sun: frame.sun,
                    size,
                    mirrored: false,
                    clip_plane,
                    space: Some(chain.destination_space),
                    sky_reach: None,
                    scene_depth: Some(&depth),
                },
                Some(rect),
            );
            world.publish_portal(
                encoder,
                &self.state,
                gbuffer,
                &depth,
                scene_inputs,
                &PortalPublish {
                    chains: &chains,
                    stages: &stages,
                    mask: &mask,
                    chain: index as u32,
                },
            );
        }
        world.settle_capture(&mut self.state);
        Ok(())
    }
}

/// The corners of `opening` in the space it is in.
fn corners(opening: &PortalOpening) -> [DVec3; 4] {
    let [hx, hy] = opening.half_extent.as_dvec2().to_array();
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
        opening
            .transform
            .transform_point3(DVec3::new(x * hx, y * hy, 0.0))
    })
}

/// The pixels `route` may show: the overlap of the screen bounds of its
/// openings, each drawn through the ones before it (`eye` and `view_proj`:
/// the camera's, frame space and eye-relative). None where they do not
/// overlap. An opening reaching behind the near plane bounds nothing.
fn chain_rect(
    set: &PortalChainSet,
    route: &PortalRoute,
    eye: DVec3,
    view_proj: Mat4,
    near: f32,
    size: [u32; 2],
) -> Option<[u32; 4]> {
    let mut outer = glam::DMat4::IDENTITY;
    let (mut lo, mut hi) = (Vec2::splat(-1.0), Vec2::splat(1.0));
    for &index in &route.openings {
        let opening = set.openings.get(index as usize)?;
        let (mut low, mut high) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        let mut behind = false;
        for corner in corners(opening) {
            let drawn = (outer.transform_point3(corner) - eye).as_vec3();
            let clip = view_proj * drawn.extend(1.0);
            if clip.w <= near.max(1e-6) {
                behind = true;
                break;
            }
            let ndc = Vec2::new(clip.x, clip.y) / clip.w;
            low = low.min(ndc);
            high = high.max(ndc);
        }
        if !behind {
            lo = lo.max(low);
            hi = hi.min(high);
        }
        outer *= opening.content_to_drawn;
    }
    if lo.x >= hi.x || lo.y >= hi.y {
        return None;
    }
    // NDC y up, pixels y down; a pixel more each way.
    let pixel = |p: f32, extent: u32| (p.max(0.0) as u32).min(extent);
    let (w, h) = (size[0] as f32, size[1] as f32);
    let x0 = pixel((lo.x * 0.5 + 0.5) * w - 1.0, size[0]);
    let x1 = pixel((hi.x * 0.5 + 0.5) * w + 2.0, size[0]);
    let y0 = pixel((-hi.y * 0.5 + 0.5) * h - 1.0, size[1]);
    let y1 = pixel((-lo.y * 0.5 + 0.5) * h + 2.0, size[1]);
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

/// The plane of `route`'s deepest opening in its content's world (frame
/// space), kept beyond: what stands before the opening is not seen through it.
fn deepest_plane(set: &PortalChainSet, route: &PortalRoute) -> Option<[f32; 4]> {
    let opening = set.openings.get(*route.openings.last()? as usize)?;
    let to_local = opening.transform.inverse() * opening.content_to_drawn;
    let plane: Vec4 = to_local.row(2).as_vec4();
    Some(plane.to_array())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DMat4, DQuat};

    fn set(content_to_drawn: DMat4) -> (PortalChainSet, PortalRoute) {
        let route = PortalRoute {
            key: 1,
            openings: vec![0],
        };
        let set = PortalChainSet {
            openings: vec![PortalOpening {
                transform: DMat4::from_translation(DVec3::new(0.0, 0.0, -4.0))
                    * DMat4::from_quat(DQuat::from_rotation_y(std::f64::consts::PI)),
                half_extent: Vec2::new(1.0, 1.0),
                content_to_drawn,
                source_space: 0,
                destination_space: 0,
            }],
            chains: vec![route.clone()],
        };
        (set, route)
    }

    #[test]
    fn the_trace_starts_beyond_the_opening_in_the_content() {
        let to_drawn = DMat4::from_translation(DVec3::new(-100.0, 0.0, 0.0));
        let (set, route) = set(to_drawn);
        let plane = Vec4::from_array(deepest_plane(&set, &route).unwrap());
        // The content of a point drawn past the opening is kept, one before
        // it is not.
        let kept = |drawn: Vec3| plane.dot((drawn + Vec3::X * 100.0).extend(1.0)) >= 0.0;
        assert!(kept(Vec3::new(0.0, 0.0, -10.0)));
        assert!(!kept(Vec3::new(0.0, 0.0, -1.0)));
    }

    #[test]
    fn a_chain_is_traced_within_its_opening_on_screen() {
        let (set, route) = set(DMat4::IDENTITY);
        let view_proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            std::f32::consts::FRAC_PI_2,
            1.0,
            0.1,
        );
        let rect = chain_rect(&set, &route, DVec3::ZERO, view_proj, 0.1, [800, 800]).unwrap();
        // A 2 m opening 4 m away in a 90 degree view: a quarter of it.
        assert!(rect[0] >= 297 && rect[0] <= 300, "{rect:?}");
        assert!(rect[2] >= 500 && rect[2] <= 503, "{rect:?}");
        let behind = chain_rect(
            &set,
            &route,
            DVec3::new(100.0, 0.0, 0.0),
            view_proj,
            0.1,
            [800, 800],
        );
        assert_eq!(behind, None);
    }
}
