//! Voxel sculpt tool settings. They persist across tool switches.

use engine_backend::scene::SceneWorldExt;
use voxel_component::data::{VoxelBrushOp, VoxelBrushShape};
use voxel_component::sculpt::{
    self, MIN_STRENGTH, VoxelBrushAlign, VoxelBrushRequest, VoxelBrushTool,
};
use voxel_component::world::material;
use voxel_component::{VoxelBlockForm, VoxelMaterial};

/// What a click does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelSculptMode {
    Dig,
    Build,
    Paint,
    /// Level the ground to where the stroke started.
    Flatten,
    /// Ease the ground to its local average height.
    Smooth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelSculptDomain {
    pub mode: VoxelSculptMode,
    pub shape: VoxelBrushShape,
    /// Radius (half size for a cube) in metres.
    pub radius_m: f32,
    /// Terrain material id used to build and paint.
    pub material: u32,
    /// The form of the blocks it builds and paints (none: whole ones).
    pub form: Option<VoxelBlockForm>,
    /// Edit exactly one block per click.
    pub single_block: bool,
    /// Whether Shift was held when the pointer last moved over the view: the
    /// brush outline shows what a click would then do.
    pub shift_held: bool,
    /// How a cube brush is turned.
    pub align: VoxelBrushAlign,
    /// How far one flatten or smooth stamp goes towards its level.
    pub strength: f32,
    /// The faded share of a flatten or smooth footprint's edge.
    pub falloff: f32,
    /// Material palette favorites, retained across mode switches in this editor.
    favorite_materials: u128,
}

impl Default for VoxelSculptDomain {
    fn default() -> Self {
        Self {
            mode: VoxelSculptMode::Dig,
            shape: VoxelBrushShape::Sphere,
            radius_m: 1.5,
            material: 15,
            form: None,
            single_block: false,
            shift_held: false,
            align: VoxelBrushAlign::Level,
            strength: 1.0,
            falloff: 0.0,
            favorite_materials: 0,
        }
    }
}

pub const MIN_RADIUS_M: f32 = 0.1;
/// Up to 10 000 km, planet scale (a world can be destroyed whole): brushes
/// larger than a few metres stay analytic shapes in the engine, so their
/// cost is the tiles they cover regenerating, coarsest first, which
/// streaming spreads over frames.
pub const MAX_RADIUS_M: f32 = 10_000_000.0;
impl VoxelSculptDomain {
    pub fn is_favorite(&self, material: u32) -> bool {
        material::is_solid(material) && self.favorite_materials & (1 << material) != 0
    }

    pub fn toggle_favorite(&mut self, material: u32) {
        if material::is_solid(material) {
            self.favorite_materials ^= 1 << material;
        }
    }

    /// The stroke request; Shift swaps digging and building.
    pub fn request(&self, shift: bool) -> VoxelBrushRequest {
        let mode = match (self.mode, shift) {
            (VoxelSculptMode::Dig, true) => VoxelSculptMode::Build,
            (VoxelSculptMode::Build, true) => VoxelSculptMode::Dig,
            (mode, _) => mode,
        };
        VoxelBrushRequest {
            op: match mode {
                VoxelSculptMode::Dig => VoxelBrushOp::Remove,
                VoxelSculptMode::Build | VoxelSculptMode::Flatten | VoxelSculptMode::Smooth => {
                    VoxelBrushOp::Add
                }
                VoxelSculptMode::Paint => VoxelBrushOp::Paint,
            },
            shape: self.shape,
            radius: self.radius_m,
            material: self.material,
            form: self.form,
            single_block: self.single_block,
            align: self.align,
            strength: self.strength,
            falloff: self.falloff,
            tool: match mode {
                VoxelSculptMode::Flatten => VoxelBrushTool::Flatten,
                VoxelSculptMode::Smooth => VoxelBrushTool::Smooth,
                _ => VoxelBrushTool::Stamp,
            },
        }
    }

    pub fn set_radius(&mut self, radius_m: f32) {
        self.radius_m = radius_m.clamp(MIN_RADIUS_M, MAX_RADIUS_M);
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength.clamp(MIN_STRENGTH, 1.0);
    }

    pub fn set_falloff(&mut self, falloff: f32) {
        self.falloff = falloff.clamp(0.0, 1.0);
    }

    pub fn set_material(&mut self, material: u32) {
        if material::is_solid(material) {
            self.material = material;
        }
    }
}

ui_level_editor::plugin_state!(VoxelSculptDomain);

/// The material list the sculpt tool offers: the selected object's terrain's,
/// else the level's first terrain's with one.
pub fn terrain_materials(state: &ui_level_editor::LevelEditorState) -> Vec<VoxelMaterial> {
    use engine_backend::scene::attachments;
    let world = state.scene.world();
    let selected = world.selected_id();
    let mut lists: Vec<_> = world
        .query::<&voxel_component::VoxelTerrainComponent>()
        .filter(|(_, terrain)| !terrain.materials.is_empty())
        .map(|(instance, terrain)| {
            let owner =
                attachments::owner_of(&world, instance).and_then(|owner| world.stable_id_of(owner));
            let picked = owner.is_some_and(|id| Some(id.to_string()) == selected);
            (!picked, instance.bits(), &terrain.materials)
        })
        .collect();
    lists.sort_by_key(|(other, id, _)| (*other, *id));
    lists
        .first()
        .map(|(_, _, materials)| (*materials).clone())
        .unwrap_or_default()
}

/// The sculpt tool's brush (its default before the tool was used).
pub fn brush(state: &ui_level_editor::LevelEditorState) -> VoxelSculptDomain {
    state.editor.plugins.get_or_default::<VoxelSculptDomain>()
}

/// The sculpt tool's brush, to change it.
pub fn brush_mut(state: &mut ui_level_editor::LevelEditorState) -> &mut VoxelSculptDomain {
    state.editor.plugins.get_mut::<VoxelSculptDomain>()
}

/// The sculpt stroke in progress (a plugin state; holds history, so tool
/// queries do not copy it).
#[derive(Default)]
pub struct StrokeSlot(pub Option<VoxelStroke>);

impl ui_level_editor::extend::PluginState for StrokeSlot {
    fn clone_state(&self) -> Box<dyn ui_level_editor::extend::PluginState> {
        Box::new(StrokeSlot(self.0.clone()))
    }
    fn query_copy(&self) -> Option<Box<dyn ui_level_editor::extend::PluginState>> {
        None
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// The stroke in progress, if any.
pub fn in_progress(state: &ui_level_editor::LevelEditorState) -> Option<&VoxelStroke> {
    state.editor.plugins.get::<StrokeSlot>()?.0.as_ref()
}

/// One sculpt stroke (pointer down to up), recorded as a single undo step.
///
/// Brush samples are applied by the render thread, so the stroke is closed
/// a moment after the pointer is released, once the last samples landed.
#[derive(Clone)]
pub struct VoxelStroke {
    before: Vec<VoxelStrokeTerrain>,
    revision: u64,
    ended_at: Option<std::time::Instant>,
}

#[derive(Clone)]
struct VoxelStrokeTerrain {
    id: ui_level_editor::scene_edit::ObjectId,
    instance: engine_backend::scene::attachments::ComponentInstanceId,
    /// The newest edit when the stroke began.
    newest: Option<voxel_component::data::EditKey>,
}

/// Grace period after release before a stroke becomes an undo step.
const STROKE_SETTLE: std::time::Duration = std::time::Duration::from_millis(150);

/// Every attached voxel terrain instance and the sum of their source
/// revisions.
fn terrains(world: &pulsar_scenedb::World) -> (Vec<VoxelStrokeTerrain>, u64) {
    use engine_backend::scene::attachments;
    let mut ids = Vec::new();
    let mut revision = 0u64;
    for (instance, terrain) in world.query::<&voxel_component::VoxelTerrainComponent>() {
        let id = attachments::owner_of(world, instance).and_then(|owner| world.stable_id_of(owner));
        if let (Some(id), Some(meta)) = (id, attachments::meta(world, instance)) {
            ids.push(VoxelStrokeTerrain {
                id: id.to_string(),
                instance: meta.id,
                newest: terrain.edits.last_key(),
            });
            revision = revision.wrapping_add(terrain.source_revision);
        }
    }
    (ids, revision)
}

impl VoxelStroke {
    /// Start a stroke at pointer down (closing a previous one first).
    pub fn begin(state: &mut ui_level_editor::LevelEditorState) {
        Self::finish(state, true);
        let world = state.scene.world();
        let (ids, revision) = terrains(&world);
        drop(world);
        state.editor.plugins.get_mut::<StrokeSlot>().0 = Some(Self {
            before: ids,
            revision,
            ended_at: None,
        });
    }

    /// Mark the stroke released.
    pub fn end(state: &mut ui_level_editor::LevelEditorState) {
        if let Some(stroke) = &mut state.editor.plugins.get_mut::<StrokeSlot>().0 {
            stroke.ended_at.get_or_insert_with(std::time::Instant::now);
        }
    }

    /// Commit a released stroke as one undo step once it settled (or now,
    /// with `force`). Returns whether a step was recorded.
    pub fn finish(state: &mut ui_level_editor::LevelEditorState, force: bool) -> bool {
        let settled = in_progress(state).is_some_and(|stroke| {
            force
                || stroke
                    .ended_at
                    .is_some_and(|at| at.elapsed() >= STROKE_SETTLE)
                    && !stroke.samples_waiting(&state.scene.world())
        });
        if !settled {
            return false;
        }
        let stroke = state
            .editor
            .plugins
            .get_mut::<StrokeSlot>()
            .0
            .take()
            .expect("checked above");
        {
            // Nothing of the stroke may land after its undo step.
            let mut world = state.scene.world_mut();
            for entity in stroke.entities(&world) {
                sculpt::flush_stroke(&mut world, entity);
            }
        }
        let world = state.scene.world();
        let (_, revision) = terrains(&world);
        if revision == stroke.revision {
            return false;
        }
        let entries = stroke.own_edits(&world);
        drop(world);
        if entries.is_empty() {
            return false;
        }
        state
            .scene
            .commit_extension_edit(Box::new(super::journal::VoxelEditJournal { entries }));
        true
    }

    /// Drop the stroke in progress: its edits leave the journal, samples of
    /// it that arrive later do nothing, and no undo step is recorded.
    /// Returns whether there was a stroke.
    pub fn cancel(state: &mut ui_level_editor::LevelEditorState) -> bool {
        let Some(stroke) = state.editor.plugins.get_mut::<StrokeSlot>().0.take() else {
            return false;
        };
        let entries = {
            let mut world = state.scene.world_mut();
            for entity in stroke.entities(&world) {
                sculpt::cancel_stroke(&mut world, entity);
            }
            stroke.own_edits(&world)
        };
        if !entries.is_empty() {
            let mut journal = super::journal::VoxelEditJournal { entries };
            ui_level_editor::extend::ExtensionUndo::undo(&mut journal, &mut state.scene);
            state.scene.bump_revision(false);
        }
        true
    }

    /// The terrain component instances the stroke began with.
    fn entities(&self, world: &pulsar_scenedb::World) -> Vec<pulsar_scenedb::Entity> {
        self.before
            .iter()
            .filter_map(|terrain| {
                engine_backend::scene::attachments::instance_by_id(world, terrain.instance)
            })
            .collect()
    }

    fn samples_waiting(&self, world: &pulsar_scenedb::World) -> bool {
        self.entities(world)
            .into_iter()
            .any(|entity| sculpt::samples_waiting(world, entity))
    }

    /// The edits this machine made since the stroke began, by terrain.
    fn own_edits(
        &self,
        world: &pulsar_scenedb::World,
    ) -> Vec<super::journal::VoxelEditJournalEntry> {
        let mut entries = Vec::new();
        for terrain_before in &self.before {
            let Some(terrain) =
                engine_backend::scene::attachments::instance_by_id(world, terrain_before.instance)
                    .and_then(|instance| {
                        world.get::<voxel_component::VoxelTerrainComponent>(instance)
                    })
            else {
                continue;
            };
            // Its own edits: someone else's may have come in between.
            let since = terrain.edits.since(terrain_before.newest);
            let mut own: Vec<_> = since
                .filter(|(key, _)| voxel_component::is_made_here(*key))
                .collect();
            own.reverse();
            let (keys, edits): (Vec<_>, Vec<_>) = own.into_iter().unzip();
            if edits.is_empty() {
                continue;
            }
            entries.push(super::journal::VoxelEditJournalEntry {
                id: terrain_before.id.clone(),
                instance: terrain_before.instance,
                edits,
                keys,
            });
        }
        entries
    }
}

/// Apply the brush once at the world point `point` to every enabled, editable
/// voxel terrain, as one undo step. No ray and no camera are involved.
pub fn apply_at(
    state: &mut ui_level_editor::LevelEditorState,
    point: glam::DVec3,
) -> Result<(), String> {
    let request = brush(state).request(false);
    let terrains: Vec<_> = {
        let world = state.scene.world();
        world
            .query::<&voxel_component::VoxelTerrainComponent>()
            .filter(|(entity, terrain)| {
                terrain.enabled
                    && terrain.editable
                    && engine_backend::scene::attachments::is_enabled(&world, *entity)
            })
            .map(|(entity, _)| entity)
            .collect()
    };
    if terrains.is_empty() {
        return Err("the level has no voxel terrain to edit".into());
    }
    as_stroke(state, |world| {
        let mut outcome = Ok(());
        for terrain in terrains {
            if let Err(error) = sculpt::sculpt_at(world, terrain, point, request) {
                outcome = Err(error);
            }
        }
        outcome
    })
}

/// Run `edit` as a whole stroke: all it edits of the level's terrains is one
/// undo step. A stroke in progress is finished first.
pub fn as_stroke(
    state: &mut ui_level_editor::LevelEditorState,
    edit: impl FnOnce(&mut pulsar_scenedb::World) -> Result<(), String>,
) -> Result<(), String> {
    VoxelStroke::begin(state);
    let outcome = edit(&mut state.scene.world_mut());
    VoxelStroke::finish(state, true);
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_swaps_dig_and_build_and_settings_are_clamped() {
        let mut sculpt = VoxelSculptDomain::default();
        assert_eq!(sculpt.request(false).op, VoxelBrushOp::Remove);
        assert_eq!(sculpt.request(true).op, VoxelBrushOp::Add);
        sculpt.mode = VoxelSculptMode::Paint;
        assert_eq!(sculpt.request(true).op, VoxelBrushOp::Paint);
        assert_eq!(sculpt.request(false).form, None);
        sculpt.form = Some(VoxelBlockForm::Stairs);
        assert_eq!(sculpt.request(false).form, sculpt.form);
        sculpt.mode = VoxelSculptMode::Flatten;
        assert_eq!(sculpt.request(false).tool, VoxelBrushTool::Flatten);
        sculpt.mode = VoxelSculptMode::Smooth;
        assert_eq!(
            sculpt.request(true).tool,
            VoxelBrushTool::Smooth,
            "Shift swaps only dig and build"
        );
        sculpt.mode = VoxelSculptMode::Paint;
        sculpt.set_radius(1.0e9);
        sculpt.set_material(127);
        sculpt.set_material(0);
        sculpt.set_material(128);
        assert_eq!((sculpt.radius_m, sculpt.material), (MAX_RADIUS_M, 127));
        assert!(!sculpt.is_favorite(127));
        sculpt.toggle_favorite(127);
        assert!(sculpt.is_favorite(127) && !sculpt.is_favorite(1));
    }

    #[test]
    fn a_sculpt_stroke_is_one_undo_step() {
        use ui_level_editor::scene_edit::{
            ObjectType, SceneObjectData, Transform, components, objects,
        };
        use voxel_component::VoxelTerrainComponent;

        let mut state = ui_level_editor::LevelEditorState::new();
        let id = {
            let mut world = state.scene.world_mut();
            let id = objects::add_object(
                &mut world,
                SceneObjectData {
                    id: String::new(),
                    name: "Terrain".into(),
                    object_type: ObjectType::Empty,
                    transform: Transform::default(),
                    visible: true,
                    locked: false,
                    parent: None,
                    children: vec![],
                    scene_path: String::new(),
                    props: Default::default(),
                    component_instances: None,
                },
                None,
            );
            components::add_component(
                &mut world,
                &id,
                "VoxelTerrainComponent".into(),
                serde_json::to_value(VoxelTerrainComponent::plane(512.0)).unwrap(),
            );
            id
        };
        let edits = |state: &ui_level_editor::LevelEditorState| {
            let world = state.scene.world();
            let terrain = engine_backend::scene::attachments::enabled_components_of::<
                VoxelTerrainComponent,
            >(&world, world.entity_for(&id).unwrap())[0]
                .0;
            world
                .get::<VoxelTerrainComponent>(terrain)
                .unwrap()
                .edits
                .len()
        };

        VoxelStroke::begin(&mut state);
        // The render thread commits two brush samples during the drag.
        for x in [1.0, 2.0] {
            let mut world = state.scene.world_mut();
            let owner = world.entity_for(&id).unwrap();
            let entity = engine_backend::scene::attachments::enabled_components_of::<
                VoxelTerrainComponent,
            >(&world, owner)[0]
                .0;
            let mut terrain = world.get_mut::<VoxelTerrainComponent>(entity).unwrap();
            let edit = voxel_component::data::VoxelBrushEdit {
                center: [x, 0.0, 0.0],
                radius: 1.0,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: Default::default(),
            };
            voxel_component::write_edits(&mut terrain.edits, [edit]);
            terrain.source_revision += 1;
        }
        VoxelStroke::end(&mut state);
        assert!(
            !VoxelStroke::finish(&mut state, false),
            "the last samples may still be in flight"
        );
        assert!(VoxelStroke::finish(&mut state, true));
        assert_eq!(edits(&state), 2);

        assert!(state.scene.undo());
        assert_eq!(edits(&state), 0, "one undo removes the whole stroke");
        assert!(state.scene.redo());
        assert_eq!(edits(&state), 2);

        // A click that changes nothing records nothing.
        VoxelStroke::begin(&mut state);
        VoxelStroke::end(&mut state);
        assert!(!VoxelStroke::finish(&mut state, true));
    }

    #[test]
    fn a_cancelled_stroke_leaves_no_edit_and_no_undo_step() {
        use ui_level_editor::scene_edit::{
            ObjectType, SceneObjectData, Transform, components, objects,
        };
        use voxel_component::VoxelTerrainComponent;

        let mut state = ui_level_editor::LevelEditorState::new();
        let id = {
            let mut world = state.scene.world_mut();
            let id = objects::add_object(
                &mut world,
                SceneObjectData {
                    id: String::new(),
                    name: "Terrain".into(),
                    object_type: ObjectType::Empty,
                    transform: Transform::default(),
                    visible: true,
                    locked: false,
                    parent: None,
                    children: vec![],
                    scene_path: String::new(),
                    props: Default::default(),
                    component_instances: None,
                },
                None,
            );
            components::add_component(
                &mut world,
                &id,
                "VoxelTerrainComponent".into(),
                serde_json::to_value(VoxelTerrainComponent::plane(512.0)).unwrap(),
            );
            id
        };
        let terrain_of = |state: &ui_level_editor::LevelEditorState| {
            let world = state.scene.world();
            engine_backend::scene::attachments::enabled_components_of::<VoxelTerrainComponent>(
                &world,
                world.entity_for(&id).unwrap(),
            )[0]
            .0
        };
        let entity = terrain_of(&state);

        VoxelStroke::begin(&mut state);
        {
            let mut world = state.scene.world_mut();
            let mut terrain = world.get_mut::<VoxelTerrainComponent>(entity).unwrap();
            let edit = voxel_component::data::VoxelBrushEdit {
                center: [1.0, 0.0, 0.0],
                radius: 1.0,
                shape: VoxelBrushShape::Sphere,
                op: VoxelBrushOp::Remove,
                material: 0,
                height: Default::default(),
            };
            voxel_component::write_edits(&mut terrain.edits, [edit]);
            terrain.source_revision += 1;
        }
        assert!(VoxelStroke::cancel(&mut state));
        let world = state.scene.world();
        assert_eq!(
            world
                .get::<VoxelTerrainComponent>(entity)
                .unwrap()
                .edits
                .len(),
            0
        );
        drop(world);
        assert!(!state.scene.can_undo());
        assert!(!VoxelStroke::cancel(&mut state), "no stroke any more");
    }
}
