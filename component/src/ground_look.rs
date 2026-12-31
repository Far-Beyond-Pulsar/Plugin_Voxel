//! What each terrain's ground, and each asteroid field's rocks, look like,
//! kept in step with their material lists ([`crate::materials`]).
//!
//! [`GroundLooks`] (part of [`crate::runtime::VoxelWorlds`]) holds the
//! instances of the scene materials a terrain's materials show
//! (`helio_mats::instance`, shared with every other user of the same
//! material), and works out each one's mean colour once its material is
//! loaded: decoded once per image, on a job, and kept on disk by SceneDB's
//! derived-data cache. The mean is what the terrain's far ground, its
//! bounced light and the grass on it show, so they match the texture near
//! the camera. Until a scene material and its mean are there (or if it does
//! not load), its faces are drawn in the material's own colours. The
//! result, a [`crate::runtime::GroundLook`], goes to the renderer with the terrain's frame.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, mpsc};

use helio_component::asset_component::{asset_source, declared_asset_id};
use helio_mats::asset::{MATERIAL_ASSET_KIND, MaterialAsset, ResolvedMaterial};
use helio_mats::instance::{MaterialInstanceComponent, MaterialSource, acquire, release, row_of};
use helio_voxel_world::frame::{MaterialFace, MaterialTextures, NO_MATERIAL_ROW};
use helio_voxel_world::terrain::{TerrainAppearance, material};
use pulsar_scenedb::{AssetId, Entity, World};

use crate::VoxelTerrainComponent;
use crate::asteroids::{AsteroidFieldComponent, field::Field, field::fields};
use crate::materials::{GroundDetail, VoxelMaterial, terrain_appearance};
use crate::runtime::{GroundLook, TerrainWorld, runtimes};
use crate::shapes::{VoxelBlockShape, share_looks, shown_materials};

/// A loaded material's content: the asset and its version.
type Content = (AssetId, u64);

/// The mean colour (linear) of a loaded material, or that it has none.
enum Mean {
    Working(Mutex<mpsc::Receiver<Option<[f32; 3]>>>),
    Known(Option<[f32; 3]>),
}

/// What a terrain holds, by the scene material's asset source.
#[derive(Default)]
struct Held {
    instances: BTreeMap<String, Entity>,
    /// Those that are drawn: loaded, their means known (of the content before
    /// while a changed one's is worked out).
    shown: BTreeMap<String, Shown>,
    /// What the look published was made from.
    made: Option<Made>,
}

/// A scene material as faces show it: its table row and mean colour (none:
/// it has none, so the voxel material's own colour is the mean).
#[derive(Clone, Copy, PartialEq)]
struct Shown {
    row: u32,
    mean: Option<[f32; 3]>,
}

#[derive(PartialEq)]
struct Made {
    materials: Vec<VoxelMaterial>,
    shapes: Vec<VoxelBlockShape>,
    detail: GroundDetail,
    /// The generator's field, by address: it is shared by a world's edits.
    field: usize,
    shown: BTreeMap<String, Shown>,
}

/// Every terrain's look and the material instances behind it.
#[derive(Default)]
pub(crate) struct GroundLooks {
    held: HashMap<Entity, Held>,
    means: HashMap<Content, Mean>,
}

/// What a component says of its look: `Wearer::says`.
type Said = (Vec<VoxelMaterial>, Vec<VoxelBlockShape>, GroundDetail);

/// Whose materials have a look: a terrain or an asteroid field.
enum Wearer {
    Terrain(Arc<TerrainWorld>),
    Field(Arc<Field>),
}

impl Wearer {
    /// What its component says: its materials, the blocks shaped of them and
    /// how strong their detail is.
    fn says(&self, world: &World, entity: Entity) -> Option<Said> {
        match self {
            Self::Terrain(runtime) => {
                let terrain = world.get::<VoxelTerrainComponent>(entity)?;
                // Those its edits name, too, once a world has numbers for them.
                let shown = runtime.shown();
                let shapes = shown.map_or_else(
                    || terrain.block_shapes.clone(),
                    |shown| shown.blocks.entries().to_vec(),
                );
                Some((terrain.materials.clone(), shapes, terrain.ground_detail()))
            }
            Self::Field(_) => {
                let field = world.get::<AsteroidFieldComponent>(entity)?;
                let materials = field.materials.clone();
                Some((materials, Vec::new(), GroundDetail::default()))
            }
        }
    }

    /// The look its materials change, by its address: a terrain's
    /// generator's, once its world is built.
    fn own(&self) -> Option<(usize, TerrainAppearance)> {
        match self {
            Self::Terrain(terrain) => {
                let planet = terrain.world()?;
                let field = planet.field();
                let address = std::ptr::from_ref(field).cast::<()>().addr();
                Some((address, field.appearance()))
            }
            Self::Field(_) => Some((0, TerrainAppearance::default())),
        }
    }

    fn set_look(&self, look: GroundLook) {
        match self {
            Self::Terrain(terrain) => terrain.set_look(look),
            Self::Field(field) => field.set_look(look),
        }
    }

    fn set_look_settling(&self, settling: bool) {
        match self {
            Self::Terrain(terrain) => terrain.set_look_settling(settling),
            Self::Field(field) => field.set_look_settling(settling),
        }
    }
}

/// Everything in the scene that has a look.
fn wearers(world: &World) -> Vec<(Entity, Wearer)> {
    let terrains = runtimes(world).into_iter();
    let fields = fields(world).into_iter();
    terrains
        .map(|(entity, terrain)| (entity, Wearer::Terrain(terrain)))
        .chain(fields.map(|(entity, field)| (entity, Wearer::Field(field))))
        .collect()
}

impl GroundLooks {
    /// Take the mean colours that were worked out. Returns whether any was.
    pub(crate) fn receive(&mut self) -> bool {
        let mut any = false;
        for mean in self.means.values_mut() {
            let Mean::Working(reply) = mean else { continue };
            let reply = reply
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let known = match reply.try_recv() {
                Ok(known) => known,
                Err(mpsc::TryRecvError::Empty) => continue,
                // Its job died: reported by its host.
                Err(mpsc::TryRecvError::Disconnected) => None,
            };
            *mean = Mean::Known(known);
            any = true;
        }
        any
    }

    /// Bring every terrain's instances and look in step with its material
    /// list and the materials loaded.
    pub(crate) fn step(&mut self, world: &mut World) {
        let wearers = wearers(world);
        let gone: Vec<Entity> = self
            .held
            .keys()
            .copied()
            .filter(|entity| !wearers.iter().any(|(wearer, _)| wearer == entity))
            .collect();
        for entity in gone {
            for instance in self
                .held
                .remove(&entity)
                .unwrap_or_default()
                .instances
                .into_values()
            {
                release(world, instance);
            }
        }
        let mut used = BTreeSet::new();
        let mut changed = false;
        for (entity, wearer) in &wearers {
            let Some((materials, shapes, detail)) = wearer.says(world, *entity) else {
                continue;
            };
            let held = self.held.entry(*entity).or_default();
            held.hold(world, &materials);
            let mut working = false;
            for (source, entity) in &held.instances {
                let Some(instance) = world.get::<MaterialInstanceComponent>(*entity) else {
                    continue;
                };
                let (Some(content), Some(bound)) = (instance.bound_version(), instance.bound())
                else {
                    held.shown.remove(source);
                    continue;
                };
                used.insert((content.0.0, content.1));
                let mean = self
                    .means
                    .entry(content)
                    .or_insert_with(|| material_mean(bound.as_ref(), &instance.source().fallback));
                match mean {
                    Mean::Working(_) => working = true,
                    Mean::Known(mean) => {
                        let row = row_of(*entity);
                        held.shown
                            .insert(source.clone(), Shown { row, mean: *mean });
                    }
                }
            }
            wearer.set_look_settling(working);
            let Some((field, own)) = wearer.own() else {
                continue;
            };
            let made = Made {
                materials,
                shapes,
                detail,
                field,
                shown: held.shown.clone(),
            };
            if held.made.as_ref() != Some(&made) {
                wearer.set_look(made.look(own));
                held.made = Some(made);
                changed = true;
            }
        }
        if changed {
            let made = self.held.values().filter_map(|held| held.made.as_ref());
            crate::materials::set_own_names(made.map(|made| made.materials.as_slice()));
        }
        self.means
            .retain(|(id, version), _| used.contains(&(id.0, *version)));
    }
}

impl Held {
    /// Hold an instance of each scene material `materials` show, and no other.
    fn hold(&mut self, world: &mut World, materials: &[VoxelMaterial]) {
        let wanted: BTreeSet<String> = materials
            .iter()
            .flat_map(VoxelMaterial::face_textures)
            .filter_map(asset_source)
            .collect();
        // An instance the world lost (a scene cleared under the terrain) is
        // taken anew.
        let shown = &mut self.shown;
        self.instances.retain(|source, instance| {
            let alive = world.is_alive(*instance);
            if !alive {
                shown.remove(source);
            }
            alive
        });
        for source in &wanted {
            if !self.instances.contains_key(source) {
                declared_asset_id(MATERIAL_ASSET_KIND, source);
                let instance = acquire(
                    world,
                    &MaterialSource {
                        asset: source.clone(),
                        surface: None,
                        fallback: Default::default(),
                    },
                );
                self.instances.insert(source.clone(), instance);
            }
        }
        let dropped: Vec<String> = self
            .instances
            .keys()
            .filter(|source| !wanted.contains(*source))
            .cloned()
            .collect();
        for source in dropped {
            self.shown.remove(&source);
            if let Some(instance) = self.instances.remove(&source) {
                release(world, instance);
            }
        }
    }
}

impl Made {
    /// The look over the generator's `own`.
    fn look(&self, own: TerrainAppearance) -> GroundLook {
        let materials = shown_materials(&self.materials, &self.shapes);
        let textures = materials
            .iter()
            .filter(|entry| material::is_solid(entry.material.0))
            .filter_map(|entry| {
                let faces = entry.face_textures().map(|path| {
                    let shown = asset_source(path).and_then(|source| self.shown.get(&source));
                    MaterialFace {
                        row: shown.map_or(NO_MATERIAL_ROW, |shown| shown.row),
                        colour: shown
                            .filter(|_| entry.colour_from_texture)
                            .and_then(|shown| shown.mean),
                    }
                });
                faces
                    .iter()
                    .any(|face| face.row != NO_MATERIAL_ROW)
                    .then_some(MaterialTextures {
                        material: entry.material.0,
                        faces,
                        tile_m: entry.tile_m,
                        scatter: entry.scatter,
                    })
            })
            .collect();
        let mut looks = terrain_appearance(own, &self.materials, self.detail);
        share_looks(&mut looks, &self.shapes);
        GroundLook {
            appearance: Some(Arc::new(looks)),
            textures,
        }
    }
}

/// The mean colour `bound` shows: at once for a plain one, from its base
/// colour image on a job otherwise.
fn material_mean(bound: &dyn MaterialAsset, fallback: &helio_mats::asset::SurfaceValues) -> Mean {
    let Some(still) = bound.still(fallback) else {
        let colour = bound
            .resolve(AssetId::ZERO, 0, None, fallback)
            .ok()
            .map(|ResolvedMaterial { row, .. }| row.base_color);
        return Mean::Known(colour.map(|[r, g, b, _]| [r, g, b]));
    };
    let Some(image) = still.texture else {
        return Mean::Known(Some(still.tint));
    };
    let (reply, mean) = mpsc::channel();
    let job = helio_tasks::JobSpec::new("Terrain material's mean colour").owner("voxel");
    helio_tasks::submit(job, move |_| {
        let mean = match helio_component::texture_assets::mean_colour(&image) {
            Ok(mean) => Some(std::array::from_fn(|c| mean[c] * still.tint[c])),
            Err(error) => {
                tracing::warn!(
                    "the mean colour of {} is unknown ({error}): the terrain keeps its own colour there",
                    image.display()
                );
                None
            }
        };
        let _ = reply.send(mean);
    });
    Mean::Working(Mutex::new(mean))
}
