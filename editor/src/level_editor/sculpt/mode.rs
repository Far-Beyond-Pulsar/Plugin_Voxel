//! Sculpt strokes: each pointer sample is a ray the render thread casts with
//! the frame's camera; the terrain component's `sculpt` method stamps where
//! it hits the terrain as drawn (the same method scripts call).

use gpui::{AppContext as _, MouseButton};
use pulsar_scenedb::{Entity, World};
use voxel_component::data::VoxelBrushOp;

use super::super::state::{VoxelSculptDomain, VoxelSculptMode as Mode, VoxelStroke};
use ui_level_editor::tool_modes::{OverlayDepth, OverlayLine};
use ui_level_editor::{
    EditorCommand, LevelEditorState, ModeLayout, PointerKind, StatusReadout, ToolMode,
    ToolModeContext, ToolModeId, ToolOverlay, ToolPointerEvent, ToolPointerResult,
};

#[derive(Clone, Copy, Default)]
pub struct VoxelSculptMode;

impl ToolMode for VoxelSculptMode {
    fn build_panels(
        &self,
        ctx: &mut ui_level_editor::ModePanelContext<'_, '_>,
    ) -> Vec<std::sync::Arc<dyn ui::dock::PanelView>> {
        let state = ctx.state.clone();
        let panel = {
            let window = &mut *ctx.window;
            ctx.cx
                .new(|cx| super::VoxelSculptPanel::new(state, window, cx))
        };
        vec![std::sync::Arc::new(panel)]
    }
    fn id(&self) -> ToolModeId {
        super::super::SCULPT_MODE
    }

    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.ToolMode.VoxelSculpt").to_string()
    }

    fn icon(&self) -> ui::IconName {
        ui::IconName::Cube
    }

    fn description(&self) -> String {
        rust_i18n::t!("LevelEditor.ToolMode.VoxelSculptDesc").to_string()
    }

    fn layout(&self) -> ModeLayout {
        ModeLayout {
            show_right_dock: true,
            dock_width: Some(360.0),
        }
    }

    fn on_mode_entered(&mut self, _ctx: &mut ToolModeContext) {}
    fn on_mode_exited(&mut self, _ctx: &mut ToolModeContext) {}

    fn on_command(&mut self, command: EditorCommand, ctx: &mut ToolModeContext) -> bool {
        // Escape during a stroke takes it back.
        command == EditorCommand::Cancel && VoxelStroke::cancel(ctx.state)
    }

    fn status(&self, ctx: &ToolModeContext) -> Option<StatusReadout> {
        if let Some(waiting) = not_built(ctx.state) {
            return Some(StatusReadout {
                text: waiting,
                tooltip: Some("Sculpting starts once the voxel world is built".into()),
            });
        }
        if let Some(error) = failed(ctx.state) {
            return Some(StatusReadout {
                text: format!("Voxel sculpt · {error}"),
                tooltip: Some("Nothing was changed".into()),
            });
        }
        let sculpt = &super::super::state::brush(ctx.state);
        let mode = match sculpt.mode {
            Mode::Dig => "Dig",
            Mode::Build => "Build",
            Mode::Paint => "Paint",
            Mode::Flatten => "Flatten",
            Mode::Smooth => "Smooth",
        };
        let size = if sculpt.single_block {
            "one block".to_string()
        } else {
            format!("{:.1} m", sculpt.radius_m)
        };
        let form = match sculpt.form {
            Some(form) if sculpt.mode != Mode::Dig => {
                format!(" {}", form.name().replace('_', " "))
            }
            _ => String::new(),
        };
        Some(StatusReadout {
            text: format!(
                "Voxel sculpt · {mode} · {size} · {}{form} · Shift swaps dig and build",
                voxel_component::materials::name_of(
                    &super::super::state::terrain_materials(ctx.state),
                    sculpt.material
                )
            ),
            tooltip: Some("Edits use exact voxels and are saved with the terrain".into()),
        })
    }

    /// The brush's outline where the pointer is over a terrain.
    fn overlay(&self, state: &LevelEditorState) -> ToolOverlay {
        let brush = super::super::state::brush(state);
        let request = brush.request(brush.shift_held);
        let stroking = super::super::state::in_progress(state).is_some();
        let color = match request.op {
            VoxelBrushOp::Remove => [1.0, 0.45, 0.3, 0.9],
            _ => [0.35, 0.85, 1.0, 0.9],
        };
        let world = state.scene.world();
        let lines = sculpted(&world)
            .into_iter()
            .filter_map(|terrain| {
                voxel_component::sculpt::preview(&world, terrain, request, stroking)
            })
            .flatten()
            .map(|[from, to]| OverlayLine {
                from: from.to_array(),
                to: to.to_array(),
                color,
                width: 1.5,
                depth: OverlayDepth::OnTop,
            })
            .collect();
        ToolOverlay {
            lines,
            ..Default::default()
        }
    }

    fn on_pointer(
        &mut self,
        event: &ToolPointerEvent,
        ctx: &mut ToolModeContext,
    ) -> ToolPointerResult {
        if matches!(event.kind, PointerKind::Hover | PointerKind::Drag) {
            super::super::state::brush_mut(ctx.state).shift_held = event.holding_mods.shift;
        }
        if event.kind == PointerKind::Hover {
            return ToolPointerResult::Ray(hover_ray());
        }
        if event.button != Some(MouseButton::Left) {
            return ToolPointerResult::PassThrough;
        }
        match event.kind {
            PointerKind::Down => VoxelStroke::begin(ctx.state),
            PointerKind::Drag => {}
            PointerKind::Up => {
                VoxelStroke::end(ctx.state);
                return ToolPointerResult::PassThrough;
            }
            _ => return ToolPointerResult::PassThrough,
        }
        ToolPointerResult::Ray(sculpt_ray(
            ctx.state
                .editor
                .plugins
                .get_mut::<VoxelSculptDomain>()
                .request(event.holding_mods.shift),
        ))
    }

    fn clone_box(&self) -> Box<dyn ToolMode> {
        Box::new(*self)
    }
}

/// The terrains the sculpt tool works on: enabled and editable.
fn sculpted(world: &World) -> Vec<Entity> {
    world
        .query::<&voxel_component::VoxelTerrainComponent>()
        .filter(|(entity, terrain)| {
            terrain.enabled
                && terrain.editable
                && engine_backend::scene::attachments::is_enabled(world, *entity)
        })
        .map(|(entity, _)| entity)
        .collect()
}

/// Follow the pointer, for the brush's outline.
fn hover_ray() -> engine_backend::subsystems::render::ToolRay {
    engine_backend::subsystems::render::ToolRay(std::sync::Arc::new(
        |world, origin, direction, _| {
            for terrain in sculpted(world) {
                // Before the world is built there is nothing to outline.
                let _ = voxel_component::sculpt::hover(world, terrain, origin, direction);
            }
        },
    ))
}

/// Why the terrain cannot be sculpted yet, if one has no built world.
fn not_built(state: &ui_level_editor::LevelEditorState) -> Option<String> {
    let world = state.scene.world();
    world
        .query::<&voxel_component::VoxelTerrainComponent>()
        .filter(|(_, terrain)| terrain.enabled && terrain.editable)
        .find_map(|(entity, _)| {
            let runtime = voxel_component::runtime::VoxelTerrainRuntime::of(&world, entity)?;
            if runtime.world().is_some() {
                return None;
            }
            Some(match runtime.error() {
                Some(error) => format!("Voxel sculpt · the world could not be built: {error}"),
                None => "Voxel sculpt · the world is still building".to_string(),
            })
        })
}

/// Why the latest stroke changed nothing, if it failed.
fn failed(state: &ui_level_editor::LevelEditorState) -> Option<String> {
    let world = state.scene.world();
    sculpted(&world)
        .into_iter()
        .find_map(|terrain| voxel_component::sculpt::last_error(&world, terrain))
}

/// A stroke sample of `request` along the pointer ray, on every enabled,
/// editable voxel terrain: through `VoxelTerrainComponent`'s `sculpt`.
fn sculpt_ray(
    request: voxel_component::sculpt::VoxelBrushRequest,
) -> engine_backend::subsystems::render::ToolRay {
    engine_backend::subsystems::render::ToolRay(std::sync::Arc::new(
        move |world, origin, direction, start| {
            for terrain in sculpted(world) {
                let result = voxel_component::sculpt::sculpt(
                    world, terrain, origin, direction, request, start,
                );
                if let Err(error) = &result {
                    tracing::warn!("Voxel sculpt: {error}");
                }
                voxel_component::sculpt::note_result(world, terrain, result);
                // The outline follows the stroke.
                let _ = voxel_component::sculpt::hover(world, terrain, origin, direction);
            }
        },
    ))
}
