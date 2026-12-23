//! Ready-made voxel worlds, added to a level in one step: an Earth-like
//! planet, the Moon, a desert planet and a flat block world.
//!
//! A preset is an example project's level (`assets/examples/<name>`): Helio's
//! voxel_flight worlds as Pulsar levels, which the `voxel_example_levels`
//! test checks against voxel_flight, so a new world and its example are one
//! description. [`add_voxel_world`] puts a preset's world into a level: the
//! terrain (layers, features, look), sky and clouds, sun, haze, ground cover
//! and wind, the post-process look, and the camera over the ground.
//!
//! The world takes over the level: its sky, haze, wind and ground cover
//! replace the level's; its sun and post-process look update the level's
//! directional light and unbound post-process volume in place; its terrain
//! replaces a voxel terrain of the level on that terrain's own object.
//! Objects left with nothing on them are removed.
//!
//! [`add_planet`] adds a preset's planet to the worlds a level has instead:
//! its ground, gravity and air on an object of its own, out in the sky of the
//! first world. The level's sun, stars, wind, haze and look stay.

use engine_backend::scene::{
    EditorCamera, Name, ObjectType, RuntimeLevel, SceneWorldExt, SpawnObject, Transform, Visibility,
};
use glam::DVec3;
use pulsar_scene_model::{NewInstance, attachments};
use pulsar_scenedb::{Entity, World};

use crate::others::{self, ATMOSPHERE, FOLIAGE, GLOBAL_FOG, POST_VOLUME, WIND};
use crate::{VoxelTerrainComponent, VoxelTerrainLayersComponent, VoxelWorldShape};

/// A ready-made voxel world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VoxelWorldPreset {
    /// Earth: woods, meadows, clouds and haze.
    Earth,
    /// The Moon: craters and boulders under a black sky.
    Moon,
    /// A desert planet: dunes, rocks and shrubs in dusty air.
    Desert,
    /// Flat grassland without edges under Earth's sky, to build on.
    Blocks,
}

impl VoxelWorldPreset {
    pub const ALL: [Self; 4] = [Self::Earth, Self::Moon, Self::Desert, Self::Blocks];

    /// The example project with this world (`assets/examples/<name>`).
    pub fn example(self) -> &'static str {
        match self {
            Self::Earth => "voxel_planet",
            Self::Moon => "voxel_moon",
            Self::Desert => "voxel_desert",
            Self::Blocks => "voxel_blocks",
        }
    }

    /// The presets that are planets ([`add_planet`]).
    pub fn planets() -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(|preset| *preset != Self::Blocks)
    }

    /// The example's level file.
    fn level(self) -> &'static str {
        match self {
            Self::Earth => {
                include_str!("../../../../../assets/examples/voxel_planet/scene/default.level")
            }
            Self::Moon => {
                include_str!("../../../../../assets/examples/voxel_moon/scene/default.level")
            }
            Self::Desert => {
                include_str!("../../../../../assets/examples/voxel_desert/scene/default.level")
            }
            Self::Blocks => {
                include_str!("../../../../../assets/examples/voxel_blocks/scene/default.level")
            }
        }
    }

    /// The world as a level of its own.
    pub fn template(self) -> Result<RuntimeLevel, String> {
        let file = serde_json::from_str(self.level())
            .map_err(|error| format!("{} level: {error}", self.example()))?;
        RuntimeLevel::from_scene_file_with_classes(file, &pulsar_class::ClassRegistry::default())
            .map_err(|error| format!("{} level: {error}", self.example()))
    }
}

/// What [`add_voxel_world`] or [`add_planet`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelWorldSetup {
    /// The terrain's object.
    pub terrain: String,
    /// Objects it added.
    pub added: Vec<String>,
    /// Existing objects it changed or removed.
    pub changed: Vec<String>,
    /// The world's camera over its ground (`None` for a planet added to a
    /// level: its camera stays).
    pub camera: Option<EditorCamera>,
}

/// What of a level a new world takes over.
struct Plan {
    /// A voxel terrain's object (the first by id): the new terrain goes on
    /// it.
    terrain_owner: Option<Entity>,
    /// The directional light, updated in place.
    sun: Option<Entity>,
    /// The first enabled unbound post-process volume, updated in place.
    look: Option<Entity>,
    /// Instances the world replaces: the sky, hazes, wind, ground cover and
    /// the terrain with its layers.
    replaced: Vec<Entity>,
}

impl Plan {
    fn of(world: &World) -> Self {
        let terrain_owner = world
            .query::<&VoxelTerrainComponent>()
            .filter_map(|(instance, _)| attachments::owner_of(world, instance))
            .min_by_key(|owner| world.stable_id_of(*owner).map(str::to_string));
        let mut replaced = others::instances_of(world, ATMOSPHERE);
        replaced.extend(others::instances_of(world, WIND));
        replaced.extend(others::instances_of(world, GLOBAL_FOG));
        // Ground cover belongs to the voxel world it grows on.
        replaced.extend(
            others::instances_of(world, FOLIAGE)
                .into_iter()
                .filter(|foliage| is_ground_cover(world, *foliage)),
        );
        if let Some(owner) = terrain_owner {
            replaced.extend(
                attachments::instances(world, owner)
                    .into_iter()
                    .filter(|instance| {
                        world.get::<VoxelTerrainComponent>(*instance).is_some()
                            || world
                                .get::<VoxelTerrainLayersComponent>(*instance)
                                .is_some()
                    }),
            );
        }
        Self {
            terrain_owner,
            sun: others::suns(world).first().copied(),
            look: others::instances_of(world, POST_VOLUME)
                .into_iter()
                .find(|instance| {
                    attachments::is_enabled(world, *instance) && is_look(world, *instance)
                }),
            replaced,
        }
    }

    /// The existing objects the world changes.
    fn objects(&self, world: &World) -> Vec<Entity> {
        let mut objects: Vec<Entity> = self
            .replaced
            .iter()
            .chain(self.sun.iter())
            .chain(self.look.iter())
            .filter_map(|instance| attachments::owner_of(world, *instance))
            .chain(self.terrain_owner)
            .collect();
        objects.sort_by_key(|object| object.bits());
        objects.dedup();
        objects
    }
}

/// Whether an instance is ground cover of a voxel world.
fn is_ground_cover(world: &World, foliage: Entity) -> bool {
    others::variant(world, foliage, FOLIAGE, "kind") == Some("Block")
}

/// Whether a post-process volume is a level's look: enabled and unbound.
fn is_look(world: &World, volume: Entity) -> bool {
    others::property_is(
        world,
        volume,
        POST_VOLUME,
        "enabled",
        serde_json::json!(true),
    ) && others::property_is(
        world,
        volume,
        POST_VOLUME,
        "unbound",
        serde_json::json!(true),
    )
}

/// The ids of the existing objects [`add_voxel_world`] would change or
/// remove in `world` (an editor's undo scope).
pub fn objects_changed_by(world: &World) -> Vec<String> {
    let plan = Plan::of(world);
    object_ids(world, &plan.objects(world))
}

/// The stable ids of `objects` (those that have one).
pub fn object_ids(world: &World, objects: &[Entity]) -> Vec<String> {
    objects
        .iter()
        .filter_map(|object| world.stable_id_of(*object).map(str::to_string))
        .collect()
}

/// Add `preset`'s world to the level in `world` (see the module doc).
pub fn add_voxel_world(
    world: &mut World,
    preset: VoxelWorldPreset,
) -> Result<VoxelWorldSetup, String> {
    let template = preset.template()?;
    let scene = template.scene();
    let scene = scene.read();
    let source = &scene.world;

    let plan = Plan::of(world);
    let touched = plan.objects(world);
    let changed = object_ids(world, &touched);
    for instance in &plan.replaced {
        attachments::detach(world, *instance);
    }

    let mut added = Vec::new();
    let mut terrain = None;
    for object in source.children_of(None) {
        let instances = attachments::instances(source, object);
        let has_terrain = instances
            .iter()
            .any(|instance| source.get::<VoxelTerrainComponent>(*instance).is_some());
        let class =
            |instance: Entity| attachments::meta(source, instance).map(|m| m.class_name.as_str());
        let light = instances.iter().find(|instance| {
            class(**instance) == Some(others::LIGHT) && others::is_sun(source, **instance)
        });
        let look = instances.iter().find(|instance| {
            class(**instance) == Some(POST_VOLUME)
                && others::property_is(
                    source,
                    **instance,
                    POST_VOLUME,
                    "unbound",
                    serde_json::json!(true),
                )
        });
        match (light, plan.sun, look, plan.look) {
            (Some(light), Some(sun), _, _) => {
                set_value(source, *light, world, sun)?;
                // The sun shines along its object's rotation.
                let rotation = source.get::<Transform>(object).map(|t| t.load().rotation);
                if let (Some(owner), Some(rotation)) = (attachments::owner_of(world, sun), rotation)
                {
                    if let Some(mut transform) = world.get_mut::<Transform>(owner) {
                        transform.get_mut().rotation = rotation;
                    }
                }
                continue;
            }
            (_, _, Some(look), Some(existing)) => {
                set_value(source, *look, world, existing)?;
                continue;
            }
            _ => {}
        }
        let owner = match plan.terrain_owner.filter(|_| has_terrain) {
            Some(owner) => owner,
            None => {
                let owner = copy_object(source, object, world, |_| {})?;
                added.extend(world.stable_id_of(owner).map(str::to_string));
                owner
            }
        };
        if has_terrain {
            terrain = Some(owner);
        }
        for instance in instances {
            copy_instance(source, instance, world, owner)?;
        }
    }

    // Objects the replaced instances left bare.
    for object in touched {
        let bare = world.is_alive(object)
            && attachments::instances(world, object).is_empty()
            && world.children_of(Some(object)).is_empty()
            && world
                .get::<ObjectType>(object)
                .is_none_or(|kind| *kind == ObjectType::Empty);
        if bare {
            world.despawn_tree(object);
        }
    }

    let terrain =
        terrain.ok_or_else(|| format!("{} level has no voxel terrain", preset.example()))?;
    // The world sits on its terrain's object: so does its camera.
    let origin = world
        .get::<Transform>(terrain)
        .map_or([0.0; 3], |t| t.load().position);
    let camera = template.editor_camera().map(|camera| EditorCamera {
        position: [0, 1, 2].map(|axis| camera.position[axis] + origin[axis]),
        ..camera
    });
    Ok(VoxelWorldSetup {
        terrain: world
            .stable_id_of(terrain)
            .map(str::to_string)
            .unwrap_or_default(),
        added,
        changed,
        camera,
    })
}

/// How wide a new planet looks from the first world, as the sine of half its
/// angle: some twelve degrees, two dozen moons.
const PLANET_LOOKS: f64 = 0.105;

/// How high over the first world's horizon a new planet stands (radians), and
/// how far around it each next one is from the last (the golden angle, so no
/// two stand in line).
const PLANET_HEIGHT: f64 = 0.6;
const PLANET_TURN: f64 = 2.399_963;

/// Where a planet of `radius` goes in `world`: in the sky over the top of the
/// first voxel world (where its camera starts), clear of the pull of every
/// planet there is and they of its own.
fn planet_place(world: &World, radius: f64, reach: f64) -> [f64; 3] {
    let mut worlds: Vec<(String, DVec3, f64, f64)> =
        attachments::enabled_components::<VoxelTerrainComponent>(world)
            .into_iter()
            .filter_map(|(instance, owner, terrain)| {
                let (at, scale) = crate::world::owner_transform(world, instance).ok()?;
                let id = world.stable_id_of(owner)?.to_string();
                let radius = match terrain.shape {
                    VoxelWorldShape::Sphere => terrain.planet_radius * scale,
                    VoxelWorldShape::Plane | VoxelWorldShape::InfinitePlane => 0.0,
                };
                let reach = radius * terrain.gravity_reach;
                Some((id, at.position, radius, reach))
            })
            .collect();
    worlds.sort_by(|a, b| a.0.cmp(&b.0));
    let Some((_, first, ground, _)) = worlds.first() else {
        return [0.0; 3];
    };
    let from = *first + DVec3::Y * *ground;
    let turn = PLANET_TURN * (worlds.len() - 1) as f64;
    let level = DVec3::new(-turn.sin(), 0.0, -turn.cos());
    let way = level * PLANET_HEIGHT.cos() + DVec3::Y * PLANET_HEIGHT.sin();
    let mut away = radius / PLANET_LOOKS;
    let clear = |away: f64| {
        let at = from + way * away;
        worlds
            .iter()
            .all(|(_, other, _, pull)| at.distance(*other) >= pull + reach)
    };
    // Far enough for any reach a level gives a planet (1.1^256).
    for _ in 0..256 {
        if clear(away) {
            break;
        }
        away *= 1.1;
    }
    // Whole metres: its voxels lie on the grid they are generated on.
    (from + way * away).round().to_array()
}

/// Add `preset`'s planet to the worlds of the level in `world` (see the
/// module doc), as an object of its own. A level that has no ground cover
/// gets the planet's, which grows on every ground made of what it grows on.
pub fn add_planet(world: &mut World, preset: VoxelWorldPreset) -> Result<VoxelWorldSetup, String> {
    let template = preset.template()?;
    let scene = template.scene();
    let scene = scene.read();
    let source = &scene.world;
    let (instance, terrain) = source
        .query::<&VoxelTerrainComponent>()
        .next()
        .ok_or_else(|| format!("{} level has no voxel terrain", preset.example()))?;
    if terrain.shape != VoxelWorldShape::Sphere {
        return Err(format!("{} is not a planet", preset.example()));
    }
    let planet = attachments::owner_of(source, instance).ok_or("its terrain is on no object")?;
    let (radius, reach) = (
        terrain.planet_radius,
        terrain.planet_radius * terrain.gravity_reach,
    );
    let position = planet_place(world, radius, reach);
    let has_sky = !others::instances_of(world, ATMOSPHERE).is_empty();
    let has_cover = others::instances_of(world, FOLIAGE)
        .into_iter()
        .any(|foliage| is_ground_cover(world, foliage));

    let owner = copy_object(source, planet, world, |object| {
        object.name = format!("{preset:?}");
        object.transform.position = position;
    })?;
    for instance in attachments::instances(source, planet) {
        let class = attachments::meta(source, instance).map(|meta| meta.class_name.as_str());
        // One each to a level.
        if matches!(class, Some(WIND | GLOBAL_FOG)) {
            continue;
        }
        copy_instance(source, instance, world, owner)?;
        if class == Some(ATMOSPHERE) && has_sky {
            // The stars are the level's.
            for night in ["night_sky_enabled", "sky_texture_enabled"] {
                pulsar_world_registry::set_component_property(
                    world,
                    owner,
                    ATMOSPHERE,
                    0,
                    night,
                    serde_json::json!(false),
                )
                .map_err(|error| error.to_string())?;
            }
        }
    }
    let mut added = object_ids(world, &[owner]);
    for object in source.children_of(None) {
        let cover: Vec<Entity> = attachments::instances(source, object)
            .into_iter()
            .filter(|instance| is_ground_cover(source, *instance))
            .collect();
        if has_cover || cover.is_empty() {
            continue;
        }
        let meadow = copy_object(source, object, world, |_| {})?;
        for instance in cover {
            copy_instance(source, instance, world, meadow)?;
        }
        added.extend(object_ids(world, &[meadow]));
    }
    Ok(VoxelWorldSetup {
        terrain: added[0].clone(),
        added,
        changed: Vec::new(),
        camera: None,
    })
}

/// A copy of `source`'s top-level `object` (name, transform, type,
/// visibility; no components) in `world`, as `change` makes it.
fn copy_object(
    source: &World,
    object: Entity,
    world: &mut World,
    change: impl FnOnce(&mut SpawnObject),
) -> Result<Entity, String> {
    let mut spec = SpawnObject {
        stable_id: None,
        name: source
            .get::<Name>(object)
            .map(|name| name.0.clone())
            .unwrap_or_default(),
        parent: None,
        transform: source
            .get::<Transform>(object)
            .map(|t| t.load())
            .unwrap_or_default(),
        visibility: source
            .get::<Visibility>(object)
            .cloned()
            .unwrap_or_default(),
        object_type: source
            .get::<ObjectType>(object)
            .cloned()
            .unwrap_or(ObjectType::Empty),
    };
    change(&mut spec);
    world.spawn_object(spec).map_err(|error| error.to_string())
}

/// Attach a copy of `source`'s `instance` to `owner` in `world`.
fn copy_instance(
    source: &World,
    instance: Entity,
    world: &mut World,
    owner: Entity,
) -> Result<(), String> {
    use pulsar_world_registry::{ComponentPayload, InstanceValue};
    let snapshot = pulsar_world_registry::snapshot_instance(source, instance)
        .ok_or("a preset component cannot be copied")?;
    let class = snapshot.meta.class_name;
    let InstanceValue::Value(value) = snapshot.value else {
        return Err(format!("{class} is not a class of this build"));
    };
    let spec = NewInstance {
        enabled: snapshot.enabled,
        ..NewInstance::new(class)
    };
    pulsar_world_registry::attach_component(world, owner, spec, ComponentPayload::Value(value))
        .map(|_| ())
        .map_err(|error| error.to_string())
}

/// Give `world`'s `instance` the value of `source`'s `from` (same class).
fn set_value(
    source: &World,
    from: Entity,
    world: &mut World,
    instance: Entity,
) -> Result<(), String> {
    let snapshot = pulsar_world_registry::snapshot_instance(source, from)
        .ok_or("a preset component cannot be copied")?;
    pulsar_world_registry::set_instance_value(world, instance, snapshot.value)
        .map_err(|error| error.to_string())
}
