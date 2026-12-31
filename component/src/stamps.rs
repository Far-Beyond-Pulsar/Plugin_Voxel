//! Ground stamps in a level ([`VoxelStampComponent`]): level ground that
//! follows its object. A stamp belongs to the terrain whose ground it is
//! nearest; the terrain's world is built with it
//! (`helio_voxel_world::ground_stamps`), and without it once it is gone.
//!
//! [`StampSync`] keeps each terrain instance's stamps on it
//! ([`TerrainStamps`]), so describing a world costs nothing for them. It looks
//! again only when a stamp, a terrain, or an object one of them hangs on
//! changed.

use std::collections::HashSet;

use engine_class_derive::engine_class;
use glam::DVec3;
use helio_component::components::reflected_list::ReflectedListItem;
use helio_voxel_world::grid::Shape;
use helio_voxel_world::ground_stamps::{GroundStamp, Outline, Stamps, centimetres};
use pulsar_scene_model::attachments::{self, ComponentOwner};
use pulsar_scene_model::frames::world_pose_of;
use pulsar_scene_model::{Parent, Transform};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};

use crate::VoxelTerrainComponent;
use crate::materials::{VoxelMaterialRef, from_json, to_json};
use crate::world::entity_source;

/// The outline of a stamp.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    pulsar_reflection::Reflectable,
)]
pub enum VoxelStampShape {
    /// A circle of `radius`.
    #[default]
    Circle,
    /// A rectangle of `length` along the object's x axis and `width`.
    Rectangle,
    /// A road of `width` through `points`.
    Path,
}

/// A point of a stamp's path, from the object, along its own axes.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
#[derive(Default, PartialEq)]
pub struct VoxelStampPoint {
    #[property(label = "Along (m)")]
    pub x: f64,
    #[property(label = "Across (m)")]
    pub z: f64,
}

impl ReflectedListItem for VoxelStampPoint {
    const CLASS_NAME: &'static str = "VoxelStampPoint";
    const NOUN: &'static str = "point";
    const MAX_ITEMS: usize = 256;

    fn title(&self, index: usize) -> String {
        format!("{} ({:.1}, {:.1})", index + 1, self.x, self.z)
    }

    fn added(items: &[Self]) -> Self {
        let last = items.last().cloned().unwrap_or_default();
        Self {
            x: last.x + 20.0,
            z: last.z,
        }
    }
}

#[pulsar_reflection::pulsar_type(
    serialize_json_with = to_json::<VoxelStampPoint>,
    deserialize_json_with = from_json::<VoxelStampPoint>
)]
#[expect(dead_code, reason = "the alias only registers the type")]
type RegisteredVoxelStampPoint = VoxelStampPoint;

// The list as a property value, as `block_shapes` has its own.
pulsar_reflection::inventory::submit! {
    pulsar_reflection::RuntimeTypeRegistration {
        type_info: <Vec<VoxelStampPoint> as pulsar_reflection::Reflectable>::type_info,
        serialize_json: |value: &dyn std::any::Any| {
            let points = value.downcast_ref::<Vec<VoxelStampPoint>>().ok_or_else(|| {
                pulsar_reflection::ReflectError::TypeMismatch {
                    expected: "Vec<VoxelStampPoint>",
                    found: format!("{:?}", value.type_id()),
                }
            })?;
            to_json(points)
        },
        deserialize_json: |value: serde_json::Value| {
            from_json::<Vec<VoxelStampPoint>>(value)
                .map(|points| Box::new(points) as Box<dyn std::any::Any>)
        },
    }
}

/// A ground stamp: level ground on the voxel terrain where its object is. The
/// object's position gives the place and its x axis the heading; its height is
/// a property, above the terrain's datum, so it holds when the world is
/// resized.
#[engine_class(category = "Voxel/Terrain", clone, debug, serialize, deserialize)]
#[category("Stamp", category_color = "#6FA86F")]
#[serde(default)]
pub struct VoxelStampComponent {
    #[property(category = "Stamp")]
    pub enabled: bool,
    #[property(category = "Stamp")]
    pub shape: VoxelStampShape,
    #[property(
        category = "Stamp",
        min = 0.5,
        max = 2000.0,
        step = 1.0,
        label = "Radius (m)"
    )]
    pub radius: f64,
    #[property(
        category = "Stamp",
        min = 0.5,
        max = 4000.0,
        step = 1.0,
        label = "Length (m)"
    )]
    pub length: f64,
    /// Of a rectangle or a path.
    #[property(
        category = "Stamp",
        min = 0.5,
        max = 4000.0,
        step = 1.0,
        label = "Width (m)"
    )]
    pub width: f64,
    #[property(category = "Stamp")]
    pub points: Vec<VoxelStampPoint>,
    #[property(category = "Stamp", min = -1.0e6, max = 1.0e6, step = 1.0, label = "Height (m)")]
    pub height: f64,
    /// How wide the slope from the natural ground to the stamp is.
    #[property(
        category = "Stamp",
        min = 0.0,
        max = 2000.0,
        step = 1.0,
        label = "Border (m)"
    )]
    pub border: f64,
    /// Flat on a planet, instead of following its curve.
    #[property(category = "Stamp")]
    pub flat: bool,
    #[property(category = "Stamp", label = "Paint the top")]
    pub paint: bool,
    #[property(category = "Stamp", label = "Top material")]
    pub material: VoxelMaterialRef,
    #[property(
        category = "Stamp",
        min = 0.1,
        max = 100.0,
        step = 0.1,
        label = "Top depth (m)"
    )]
    pub depth: f64,
    #[property(category = "Stamp", label = "Keep spawns off")]
    pub keep_spawns_off: bool,
    /// Of two stamps over one place, the higher order lies on top.
    #[property(category = "Stamp", min = -1000, max = 1000, step = 1)]
    pub order: i32,
}

impl Default for VoxelStampComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: VoxelStampShape::Circle,
            radius: 20.0,
            length: 40.0,
            width: 8.0,
            points: Vec::new(),
            height: 10.0,
            border: 10.0,
            flat: false,
            paint: false,
            material: VoxelMaterialRef::default(),
            depth: 1.0,
            keep_spawns_off: true,
            order: 0,
        }
    }
}

impl VoxelStampComponent {
    /// The stamp at `place` (cm from the terrain's centre) heading `heading`.
    fn ground_stamp(&self, place: [i64; 3], heading: [i32; 3]) -> GroundStamp {
        let cm = |m: f64| centimetres(if m.is_finite() { m } else { 0.0 });
        let outline = match self.shape {
            VoxelStampShape::Circle => Outline::Circle {
                radius: cm(self.radius),
            },
            VoxelStampShape::Rectangle => Outline::Rectangle {
                half: [cm(self.length * 0.5), cm(self.width * 0.5)],
            },
            VoxelStampShape::Path => Outline::Path {
                points: self.points.iter().map(|p| [cm(p.x), cm(p.z)]).collect(),
                width: cm(self.width),
            },
        };
        GroundStamp {
            place,
            heading,
            outline,
            height: cm(self.height),
            border: cm(self.border),
            flat: self.flat,
            material: if self.paint { self.material.0 } else { 0 },
            thickness: cm(self.depth),
            keep_off: self.keep_spawns_off,
        }
    }
}

/// The stamps of a terrain instance, kept on it by [`StampSync`]. Never saved.
pub struct TerrainStamps(pub Stamps);

/// A terrain a stamp may belong to.
struct Ground {
    instance: Entity,
    centre: DVec3,
    to_local: glam::DQuat,
    shape: Shape,
    /// Metres: a planet's radius, or half a plane's side.
    size: f64,
}

impl Ground {
    /// Metres from `position` to this terrain's datum, and the place a stamp
    /// there has on it (cm from its centre).
    fn place(&self, position: DVec3) -> (f64, [i64; 3]) {
        let local = self.to_local * (position - self.centre);
        match self.shape {
            Shape::Sphere => {
                let up = local.try_normalize().unwrap_or(DVec3::Y);
                (
                    (local.length() - self.size).abs(),
                    (up * self.size).to_array().map(centimetres),
                )
            }
            _ => {
                let past = (local.x.abs() - self.size).max(local.z.abs() - self.size);
                (
                    local.y.abs().hypot(past.max(0.0)),
                    [centimetres(local.x), 0, centimetres(local.z)],
                )
            }
        }
    }
}

/// Keeps [`TerrainStamps`] with the scene's stamps.
pub struct StampSync {
    stamps: ChangeCursor,
    /// Owners, transforms and parents.
    others: Vec<ChangeCursor>,
    /// The stamps' and terrains' objects and what those hang on.
    watched: HashSet<Entity>,
    revision: u64,
    synced: bool,
    changes: Vec<ComponentChange>,
}

impl StampSync {
    pub fn new(world: &World) -> Self {
        Self {
            stamps: world.open_change_cursor::<VoxelStampComponent>(),
            others: vec![
                world.open_change_cursor::<VoxelTerrainComponent>(),
                world.open_change_cursor::<ComponentOwner>(),
                world.open_change_cursor::<Transform>(),
                world.open_change_cursor::<Parent>(),
            ],
            watched: HashSet::new(),
            revision: world.revision(),
            synced: false,
            changes: Vec::new(),
        }
    }

    fn changed(&mut self, world: &World) -> bool {
        self.changes.clear();
        let mut changed = world.read_changes(&mut self.stamps, &mut self.changes)
            == ChangeRead::Overflowed
            || !self.changes.is_empty();
        for cursor in &mut self.others {
            self.changes.clear();
            changed |= world.read_changes(cursor, &mut self.changes) == ChangeRead::Overflowed
                || self
                    .changes
                    .iter()
                    .any(|c| self.watched.contains(&c.entity));
        }
        changed
    }

    /// Put each terrain's stamps on it, when anything they depend on changed.
    pub fn poll(&mut self, world: &mut World) {
        if world.revision() < self.revision {
            *self = Self::new(world);
        }
        self.revision = world.revision();
        if !self.changed(world) && self.synced {
            return;
        }
        self.synced = true;
        self.sync(world);
    }

    fn watch(&mut self, world: &World, instance: Entity) {
        self.watched.insert(instance);
        let mut at = attachments::owner_of(world, instance);
        while let Some(object) = at {
            if !self.watched.insert(object) {
                break;
            }
            at = world.get::<Parent>(object).map(|parent| parent.0);
        }
    }

    fn sync(&mut self, world: &mut World) {
        self.watched.clear();
        // Every terrain instance, also those that may hold stale stamps.
        let terrains: Vec<Entity> = world
            .query::<&VoxelTerrainComponent>()
            .map(|(instance, _)| instance)
            .collect();
        let stamps: Vec<Entity> = world
            .query::<&VoxelStampComponent>()
            .map(|(instance, _)| instance)
            .collect();
        for &instance in terrains.iter().chain(&stamps) {
            self.watch(world, instance);
        }
        let grounds: Vec<Ground> = if stamps.is_empty() {
            Vec::new()
        } else {
            terrains
                .iter()
                .filter_map(|&instance| ground(world, instance))
                .collect()
        };
        let mut of: Vec<Vec<(i32, u64, GroundStamp)>> =
            grounds.iter().map(|_| Vec::new()).collect();
        for &instance in &stamps {
            let Some(stamp) = world.get::<VoxelStampComponent>(instance) else {
                continue;
            };
            if !stamp.enabled || !attachments::is_enabled(world, instance) {
                continue;
            }
            let owner = attachments::owner_of(world, instance).unwrap_or(instance);
            let Some(pose) = world_pose_of(world, owner) else {
                continue;
            };
            let position = pose.pose.position;
            let nearest = grounds
                .iter()
                .enumerate()
                .map(|(at, ground)| (at, ground.place(position)))
                .min_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b));
            let Some((at, (_, place))) = nearest else {
                continue;
            };
            let heading = grounds[at].to_local * (pose.pose.rotation * DVec3::X);
            let heading = heading.to_array().map(|x| (x * 32_767.0).round() as i32);
            // Of one order, what every machine of a game calls them decides.
            let name = attachments::shared_key(world, instance).unwrap_or(instance.bits());
            of[at].push((stamp.order, name, stamp.ground_stamp(place, heading)));
        }
        for &instance in &terrains {
            let mut list = grounds
                .iter()
                .position(|g| g.instance == instance)
                .map(|at| std::mem::take(&mut of[at]))
                .unwrap_or_default();
            list.sort_by_key(|(order, name, _)| (*order, *name));
            let list: Vec<_> = list.into_iter().map(|(.., stamp)| stamp).collect();
            let held = world.get::<TerrainStamps>(instance).map(|t| &t.0);
            match held {
                Some(held) if held.0[..] == list[..] => {}
                None if list.is_empty() => {}
                _ => {
                    world.insert(instance, TerrainStamps(Stamps::new(list)));
                }
            }
        }
    }
}

/// Where the terrain of `instance` lies, if it has a world.
fn ground(world: &World, instance: Entity) -> Option<Ground> {
    let terrain = world.get::<VoxelTerrainComponent>(instance)?;
    if !terrain.enabled {
        return None;
    }
    let (transform, _) = crate::world::owner_transform(world, instance).ok()?;
    let recipe = entity_source(world, instance, terrain).ok()?.recipe;
    let size = match recipe.shape {
        Shape::Sphere => recipe.radius_m,
        Shape::InfinitePlane => f64::MAX,
        _ => recipe.plane_size_m * 0.5,
    };
    Some(Ground {
        instance,
        centre: transform.position,
        to_local: transform.rotation.inverse(),
        shape: recipe.shape,
        size,
    })
}
