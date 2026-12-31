//! Street lamps and crates standing on the terrain (`VOXEL_CRAFT_LAMPS=<n>`):
//! meshes lit by the scene's lamps and its sun, and throwing their shadows on
//! voxels, for the regression suite. Every other case has terrain and a sun,
//! or meshes and lamps.

use crate::common::{
    box_mesh, make_material, spawn_light, spawn_material, spawn_mesh, spawn_object, update_light,
    update_object_transform,
};
use crate::player::Player;
use glam::{DMat3, DVec3, Mat4, Vec3};
use helio_light_api::{GpuLight, LightType};
use helio_pass_voxel_planet::{Matter, Planet};
use pulsar_scenedb::{Entity, World as SceneWorld};

/// A lamp's parts from its foot (metres, y up): centre and half extents.
const POST: (Vec3, [f32; 3]) = (Vec3::new(0.0, 1.3, 0.0), [0.06, 1.3, 0.06]);
const HEAD: (Vec3, [f32; 3]) = (Vec3::new(0.0, 2.65, 0.0), [0.18, 0.05, 0.18]);
const CRATE: (Vec3, [f32; 3]) = (Vec3::new(1.1, 0.35, 0.3), [0.35, 0.35, 0.35]);
/// Under the head, clear of the post's top: its light, the sun's strength
/// about 3.5 m away.
const BULB: Vec3 = Vec3::new(0.16, 2.45, 0.0);
const INTENSITY: f32 = 36.0;
const RANGE_M: f32 = 14.0;

/// The rows the lamps stand in: two, either side of the player's way.
const FIRST_M: f64 = 5.0;
const APART_M: f64 = 5.0;
const ASIDE_M: f64 = 2.5;
/// Where a row ends, however many lamps still want a place: further on they
/// are too small in the picture to measure.
const LAST_M: f64 = 60.0;

/// The lamps, standing once the player's pose is known.
pub struct Lamps {
    wanted: usize,
    standing: Vec<Lamp>,
}

struct Lamp {
    /// Its foot on the ground, its axes (y up).
    foot: DVec3,
    axes: DMat3,
    parts: [(Entity, Vec3); 3],
    light: Entity,
}

impl Lamps {
    pub fn from_env() -> Option<Self> {
        let wanted = std::env::var("VOXEL_CRAFT_LAMPS").ok()?.parse().ok()?;
        Some(Self {
            wanted,
            standing: Vec::new(),
        })
    }

    /// Stands the lamps ahead of the player (the first call), and gives their
    /// rows their places from `origin`, the renderer's world origin.
    pub fn pose(
        &mut self,
        scene: &mut SceneWorld,
        renderer: &mut helio::Renderer,
        planet: &Planet,
        player: &Player,
        origin: DVec3,
    ) {
        if self.standing.is_empty() {
            self.stand(scene, planet, player);
        }
        for lamp in &self.standing {
            let base = Mat4::from_cols(
                lamp.axes.x_axis.as_vec3().extend(0.0),
                lamp.axes.y_axis.as_vec3().extend(0.0),
                lamp.axes.z_axis.as_vec3().extend(0.0),
                (lamp.foot - origin).as_vec3().extend(1.0),
            );
            for (entity, centre) in lamp.parts {
                let at = base * Mat4::from_translation(centre);
                let _ = update_object_transform(scene, renderer, entity, at);
            }
            update_light(scene, lamp.light, bulb(base.transform_point3(BULB)));
        }
    }

    fn stand(&mut self, scene: &mut SceneWorld, planet: &Planet, player: &Player) {
        let frame = player.frame();
        let iron = spawn_material(
            scene,
            make_material([0.10, 0.11, 0.12, 1.0], 0.5, 0.0, [0.0; 3], 0.0),
        );
        let wood = spawn_material(
            scene,
            make_material([0.45, 0.30, 0.16, 1.0], 0.8, 0.0, [0.0; 3], 0.0),
        );
        let parts = [(POST, iron), (HEAD, iron), (CRATE, wood)].map(|((centre, half), look)| {
            (
                spawn_mesh(scene, box_mesh([0.0; 3], half)),
                look,
                centre,
                half,
            )
        });
        // The open ground under a point: what stands first below it is the
        // ground, and no tree's crown or trunk.
        let open_ground = |above: DVec3| {
            let hit = planet.raycast(above, -frame.up, 40.0)?;
            let ground = planet.raycast_of(above, -frame.up, 40.0, Matter::Ground)?;
            (hit.cell == ground.cell).then(|| above - frame.up * hit.distance)
        };
        // Both rows' places, nearest first; a tree's is passed over and the
        // rows go on past it.
        let rows = ((LAST_M - FIRST_M) / APART_M) as usize + 1;
        let places = (0..2 * rows).filter_map(|i| {
            let side = if i % 2 == 0 { -1.0 } else { 1.0 };
            let ahead = FIRST_M + APART_M * (i / 2) as f64;
            let above = player.position
                + frame.forward * ahead
                + frame.right * (side * ASIDE_M)
                + frame.up * 8.0;
            // x toward the way between the rows.
            let inward = frame.right * -side;
            let axes = DMat3::from_cols(inward, frame.up, inward.cross(frame.up));
            let aside = DVec3::new(CRATE.0.x as f64, 0.0, CRATE.0.z as f64);
            open_ground(above + axes * aside)?;
            Some((open_ground(above)?, axes))
        });
        for (foot, axes) in places.take(self.wanted) {
            let place = Mat4::IDENTITY;
            let parts = parts.map(|(mesh, look, centre, half)| {
                let radius = Vec3::from(half).length();
                let object = spawn_object(scene, mesh, look, place, radius).expect("a lamp's part");
                (object, centre)
            });
            self.standing.push(Lamp {
                foot,
                axes,
                parts,
                light: spawn_light(scene, bulb(Vec3::ZERO)),
            });
        }
        log::info!(
            "{} of {} lamps stand on the terrain",
            self.standing.len(),
            self.wanted
        );
    }
}

fn bulb(at: Vec3) -> GpuLight {
    GpuLight {
        position_range: [at.x, at.y, at.z, RANGE_M],
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [1.0, 0.72, 0.42, INTENSITY],
        // Asks for a shadow map (the atlas gives it its slot): analytic light
        // shadows lamps from the maps.
        shadow_index: 0,
        light_type: LightType::Point as u32,
        ..Default::default()
    }
}
