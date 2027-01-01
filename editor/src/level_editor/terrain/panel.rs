//! Terrain dock panel: create the level's voxel world in one click from a
//! ready-made preset (planets, islands, a flat block world:
//! `voxel_component::presets`), and the level's voxel terrains, each
//! selected with a click so the inspector shows its layers and features.
//! Worlds are sculpted with the voxel sculpt tool; foliage is the foliage
//! plugin's Foliage mode.
//!
//! The section collapse state is view-local.

use std::collections::{BTreeSet, HashSet};

use engine_backend::scene::{SceneWorldExt, attachments};
use gpui::prelude::FluentBuilder as _;
use gpui::*;
use rust_i18n::t;
use ui::{
    ActiveTheme, ContextModal as _, Disableable as _, Icon, IconName, Sizable,
    button::{Button, ButtonVariants as _},
    h_flex,
    modal::ModalButtonProps,
    notification::Notification,
    v_flex,
};
use voxel_component::edit_files::compaction;
use voxel_component::presets::VoxelWorldPreset;
use voxel_component::{VoxelTerrainComponent, VoxelWorldShape};

use ui_level_editor::commands::{SceneCommand, execute_command};
use ui_level_editor::extend::panel_kit::{SharedState, collapsible_header};
use ui_level_editor::extend::{ExtensionCommand, InstallStarterContent, Phase, job};

use super::super::add_world::{AddToSky, AddVoxelWorld, SkyObject};
use crate::ground_textures;

/// One voxel terrain as the World tab shows it.
#[derive(Clone, Debug, PartialEq)]
struct TerrainRow {
    /// Its object's id.
    id: String,
    name: String,
    shape: VoxelWorldShape,
    /// Radius of a planet, edge of a plane, in metres.
    size_m: f64,
    edits: usize,
}

impl TerrainRow {
    fn kind(&self) -> String {
        match self.shape {
            VoxelWorldShape::Sphere => t!(
                "LevelEditor.TerrainPanel.Planet",
                radius => format!("{:.0}", self.size_m / 1000.0)
            )
            .to_string(),
            VoxelWorldShape::Plane => t!(
                "LevelEditor.TerrainPanel.Plane",
                size => format!("{:.0}", self.size_m)
            )
            .to_string(),
            VoxelWorldShape::InfinitePlane => {
                t!("LevelEditor.TerrainPanel.InfinitePlane").to_string()
            }
        }
    }
}

/// Everything the panel draws (view-local tab/collapse state is separate).
#[derive(Clone, Debug, PartialEq)]
struct Signature {
    terrains: Vec<TerrainRow>,
    selected: Option<String>,
    /// The ground textures' materials the terrains show.
    textures: BTreeSet<String>,
    /// How far adding those to the project is, if that was started.
    adding: Option<Phase>,
}

impl Signature {
    fn of(state: &SharedState) -> Self {
        let st = state.read();
        let world = st.scene.world();
        let mut textures = BTreeSet::new();
        for (_, terrain) in world.query::<&VoxelTerrainComponent>() {
            for path in terrain.materials.iter().flat_map(|m| m.face_textures()) {
                if ground_textures::is_of_pack(path) && !textures.contains(path) {
                    textures.insert(path.to_owned());
                }
            }
        }
        let mut terrains: Vec<TerrainRow> = world
            .query::<&VoxelTerrainComponent>()
            .filter_map(|(instance, terrain)| {
                let owner = attachments::owner_of(&world, instance)?;
                Some(TerrainRow {
                    id: world.stable_id_of(owner)?.to_string(),
                    name: world
                        .get::<engine_backend::scene::Name>(owner)
                        .map(|name| name.0.clone())
                        .unwrap_or_default(),
                    shape: terrain.shape,
                    size_m: match terrain.shape {
                        VoxelWorldShape::Sphere => terrain.planet_radius,
                        _ => terrain.plane_size,
                    },
                    edits: terrain.edits.len(),
                })
            })
            .collect();
        terrains.sort_by(|a, b| a.id.cmp(&b.id));
        Self {
            terrains,
            selected: world.selected_id(),
            textures,
            adding: job(ground_textures::PACK).map(|job| job.phase()),
        }
    }
}

/// A button's icon and locale keys (name, description).
type Entry = (IconName, &'static str, &'static str);

/// A preset's button.
fn preset_entry(preset: VoxelWorldPreset) -> Entry {
    match preset {
        VoxelWorldPreset::Earth => (
            IconName::Globe,
            "LevelEditor.TerrainPanel.Preset.Earth",
            "LevelEditor.TerrainPanel.Preset.EarthDesc",
        ),
        VoxelWorldPreset::Moon => (
            IconName::Moon,
            "LevelEditor.TerrainPanel.Preset.Moon",
            "LevelEditor.TerrainPanel.Preset.MoonDesc",
        ),
        VoxelWorldPreset::Desert => (
            IconName::Sun,
            "LevelEditor.TerrainPanel.Preset.Desert",
            "LevelEditor.TerrainPanel.Preset.DesertDesc",
        ),
        VoxelWorldPreset::Volcanic => (
            IconName::FireFlame,
            "LevelEditor.TerrainPanel.Preset.Volcanic",
            "LevelEditor.TerrainPanel.Preset.VolcanicDesc",
        ),
        VoxelWorldPreset::Ice => (
            IconName::SnowFlake,
            "LevelEditor.TerrainPanel.Preset.Ice",
            "LevelEditor.TerrainPanel.Preset.IceDesc",
        ),
        VoxelWorldPreset::RedDesert => (
            IconName::Planet,
            "LevelEditor.TerrainPanel.Preset.RedDesert",
            "LevelEditor.TerrainPanel.Preset.RedDesertDesc",
        ),
        VoxelWorldPreset::Islands => (
            IconName::SeaAndSun,
            "LevelEditor.TerrainPanel.Preset.Islands",
            "LevelEditor.TerrainPanel.Preset.IslandsDesc",
        ),
        VoxelWorldPreset::Blocks => (
            IconName::Box,
            "LevelEditor.TerrainPanel.Preset.Blocks",
            "LevelEditor.TerrainPanel.Preset.BlocksDesc",
        ),
    }
}

pub struct TerrainPanel {
    state: SharedState,
    focus_handle: FocusHandle,
    last_signature: Signature,
    /// Whether the terrains show ground textures the project lacks.
    lacks_textures: bool,
    /// The running look for them; a newer one replaces it.
    /// Set while the edit files are looked through.
    compaction: Option<Task<()>>,
    textures_check: Option<Task<()>>,
    pump_started: bool,
    collapsed: HashSet<&'static str>,
}

impl TerrainPanel {
    pub fn new(state: SharedState, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        let last_signature = Signature::of(&state);
        let mut panel = Self {
            state,
            focus_handle: cx.focus_handle(),
            lacks_textures: false,
            compaction: None,
            textures_check: None,
            last_signature,
            pump_started: false,
            collapsed: HashSet::new(),
        };
        panel.check_textures(cx);
        panel
    }

    /// Look, off the UI thread, whether the project lacks a texture the
    /// terrains show.
    fn check_textures(&mut self, cx: &mut Context<Self>) {
        let textures = self.last_signature.textures.clone();
        let missing = cx
            .background_executor()
            .spawn(async move { ground_textures::any_missing(&textures) });
        self.textures_check = Some(cx.spawn(async move |this, cx| {
            let missing = missing.await;
            let _ = this.update(cx, |this, cx| {
                this.lacks_textures = missing;
                cx.notify();
            });
        }));
    }

    fn start_pump(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.pump_started {
            return;
        }
        self.pump_started = true;
        ui_level_editor::extend::spawn_frame_pump(&cx.entity(), window, |this, _window, cx| {
            let signature = Signature::of(&this.state);
            if signature != this.last_signature {
                this.take(signature, cx);
                cx.notify();
            }
        });
    }

    /// Draw `signature` from here on. The project's files are looked at only
    /// when what the terrains show, or the state of adding it, changed.
    fn take(&mut self, signature: Signature, cx: &mut Context<Self>) {
        let last = &self.last_signature;
        let changed = signature.textures != last.textures || signature.adding != last.adding;
        self.last_signature = signature;
        if changed {
            self.check_textures(cx);
        }
    }

    /// The offer to add the ground textures to the project, and how far that
    /// is.
    fn render_textures(
        &self,
        signature: &Signature,
        theme: &ui::Theme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let running = signature.adding.as_ref().filter(|phase| phase.running());
        let label = match running {
            Some(phase) => phase.describe(),
            None => t!("LevelEditor.TerrainPanel.AddTextures").to_string(),
        };
        v_flex()
            .w_full()
            .pt_1()
            .gap_1()
            .child(
                Button::new("terrain_add_textures")
                    .icon(IconName::Download)
                    .label(label)
                    .small()
                    .w_full()
                    .disabled(running.is_some())
                    .on_click(cx.listener(|this, _, window, cx| {
                        window.focus(&this.focus_handle, cx);
                        window.dispatch_action(
                            Box::new(InstallStarterContent {
                                id: ground_textures::PACK.to_owned(),
                            }),
                            cx,
                        );
                    })),
            )
            .child(
                div().text_xs().text_color(theme.muted_foreground).child(
                    t!(
                        "LevelEditor.TerrainPanel.AddTexturesHint",
                        megabytes => ground_textures::DOWNLOAD_MB
                    )
                    .to_string(),
                ),
            )
    }

    /// Ask what compacting the project's edit files would free, then whether
    /// to do it. Nothing is written until the answer is yes.
    fn offer_compaction(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.compaction = Some(cx.spawn_in(window, async move |this, cx| {
            let plan = cx
                .background_executor()
                .spawn(async { compaction::plan() })
                .await;
            let _ = this.update_in(cx, |this, window, cx| {
                this.compaction = None;
                cx.notify();
                match plan {
                    Ok(plan) if plan.is_empty() => {
                        let text = t!("LevelEditor.TerrainPanel.Compact.Nothing");
                        window.push_notification(Notification::info(text.to_string()), cx);
                    }
                    Ok(plan) => confirm_compaction(&plan, window, cx),
                    Err(error) => {
                        window.push_notification(Notification::error(error), cx);
                    }
                }
            });
        }));
        cx.notify();
    }

    fn toggle_section(&mut self, id: &'static str) {
        if !self.collapsed.remove(id) {
            self.collapsed.insert(id);
        }
    }

    /// A collapsible section header wired to this panel's collapse set.
    fn header(
        &self,
        theme: &ui::Theme,
        cx: &mut Context<Self>,
        id: &'static str,
        label_key: &'static str,
    ) -> AnyElement {
        collapsible_header(
            theme,
            id,
            t!(label_key).to_string(),
            self.collapsed.contains(id),
            None,
            cx.listener(move |this, _, _, cx| {
                this.toggle_section(id);
                cx.notify();
            }),
        )
        .into_any_element()
    }
}

/// `bytes` as the dialog says them.
fn size(bytes: u64) -> String {
    const MB: u64 = 1 << 20;
    if bytes < MB {
        format!("{} KB", bytes.div_ceil(1024))
    } else {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    }
}

fn confirm_compaction(plan: &[compaction::Compaction], window: &mut Window, cx: &mut App) {
    let message = t!(
        "LevelEditor.TerrainPanel.Compact.Message",
        freed => size(plan.iter().map(compaction::Compaction::freed).sum()),
        files => plan.len()
    )
    .to_string();
    window.open_modal(cx, move |modal, _, _| {
        modal
            .confirm()
            .title(t!("LevelEditor.TerrainPanel.Compact.Title").to_string())
            .child(div().text_sm().child(message.clone()))
            .button_props(
                ModalButtonProps::default()
                    .ok_text(t!("LevelEditor.TerrainPanel.Compact.Confirm").to_string()),
            )
            .on_ok(|_, window, cx| {
                run_compaction(window, cx);
                true
            })
    });
}

fn run_compaction(window: &mut Window, cx: &mut App) {
    let job = cx
        .background_executor()
        .spawn(async { compaction::compact() });
    window
        .spawn(cx, async move |cx| {
            let done = job.await;
            let _ = cx.update(|window, cx| {
                let note = match done {
                    Ok(done) => Notification::success(
                        t!(
                            "LevelEditor.TerrainPanel.Compact.Done",
                            freed => size(done.iter().map(compaction::Compaction::freed).sum())
                        )
                        .to_string(),
                    ),
                    Err(error) => Notification::error(error),
                };
                window.push_notification(note, cx);
            });
        })
        .detach();
}

impl EventEmitter<ui::dock::PanelEvent> for TerrainPanel {}

ui_common::panel_boilerplate!(TerrainPanel);

impl Render for TerrainPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        gpui::render_stats::count("terrain panel: render");
        let _t = gpui::render_stats::scope("terrain panel: render");

        self.start_pump(window, cx);
        self.take(Signature::of(&self.state), cx);
        let signature = self.last_signature.clone();
        let theme = cx.theme().clone();

        let subtitle = match signature.terrains.as_slice() {
            [] => t!("LevelEditor.TerrainPanel.NoTerrain").to_string(),
            [terrain] => format!("{} · {}", terrain.name, terrain.kind()),
            terrains => {
                t!("LevelEditor.TerrainPanel.Terrains", count => terrains.len()).to_string()
            }
        };

        v_flex()
            .size_full()
            .min_h_0()
            .bg(theme.sidebar)
            .child(
                v_flex()
                    .flex_shrink_0()
                    .p_3()
                    .gap_2()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.55))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(subtitle),
                    ),
            )
            .child(
                v_flex()
                    .id("terrain-panel-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_3()
                    .gap_2()
                    .child(self.render_world(&signature, &theme, cx)),
            )
    }
}

impl TerrainPanel {
    // ── World ───────────────────────────────────────────────────────────

    /// A row to click, which runs the command `make` makes.
    fn entry_row<C: ExtensionCommand + 'static>(
        &self,
        theme: &ui::Theme,
        action: &'static str,
        (icon, name_key, description_key): Entry,
        make: impl Fn() -> Box<C> + 'static,
    ) -> impl IntoElement {
        let state = self.state.clone();
        let hover_bg = theme.muted.opacity(0.22);
        h_flex()
            .id(SharedString::from(format!("{action}_{name_key}")))
            .w_full()
            .items_center()
            .gap_2()
            .px_2()
            .py_1p5()
            .rounded(px(4.0))
            .border_1()
            .border_color(theme.border.opacity(0.5))
            .bg(theme.muted.opacity(0.08))
            .cursor_pointer()
            .hover(move |style| style.bg(hover_bg))
            .on_click(move |_, _, _| {
                let command = SceneCommand::Extension(make());
                let result = execute_command(&mut state.write(), command);
                if !result.changed {
                    tracing::warn!("{action} {name_key}: {}", result.no_op_reason);
                }
            })
            .child(Icon::new(icon).text_color(theme.primary))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t!(name_key).to_string()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(t!(description_key).to_string()),
                    ),
            )
    }

    fn render_world(
        &self,
        signature: &Signature,
        theme: &ui::Theme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mut presets = v_flex().w_full().gap_1();
        for preset in VoxelWorldPreset::ALL {
            presets = presets.child(self.entry_row(
                theme,
                "terrain_create",
                preset_entry(preset),
                move || Box::new(AddVoxelWorld { preset }),
            ));
        }
        let mut planets = v_flex().w_full().gap_1();
        for preset in VoxelWorldPreset::planets() {
            planets = planets.child(self.entry_row(
                theme,
                "terrain_add_planet",
                preset_entry(preset),
                move || Box::new(AddToSky(SkyObject::Planet(preset))),
            ));
        }
        let asteroids = self.entry_row(
            theme,
            "terrain_add_asteroids",
            (
                IconName::PlanetSat,
                "LevelEditor.TerrainPanel.Asteroids",
                "LevelEditor.TerrainPanel.AsteroidsDesc",
            ),
            || Box::new(AddToSky(SkyObject::Asteroids)),
        );
        let create_hint = if signature.terrains.is_empty() {
            t!("LevelEditor.TerrainPanel.CreateHint")
        } else {
            t!("LevelEditor.TerrainPanel.ReplaceHint")
        };

        let mut terrains = v_flex().w_full().gap_1();
        if signature.terrains.is_empty() {
            terrains = terrains.child(
                div()
                    .py_2()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(t!("LevelEditor.TerrainPanel.NoTerrain").to_string()),
            );
        }
        for terrain in &signature.terrains {
            let selected = signature.selected.as_deref() == Some(terrain.id.as_str());
            let (bg, border) = if selected {
                (theme.primary.opacity(0.24), theme.primary)
            } else {
                (theme.muted.opacity(0.08), theme.border.opacity(0.5))
            };
            let hover_bg = theme.muted.opacity(0.22);
            let state = self.state.clone();
            let id = terrain.id.clone();
            let details = if terrain.edits > 0 {
                t!(
                    "LevelEditor.TerrainPanel.WithEdits",
                    kind => terrain.kind(),
                    edits => terrain.edits
                )
                .to_string()
            } else {
                terrain.kind()
            };
            terrains = terrains.child(
                h_flex()
                    .id(SharedString::from(format!("terrain_{}", terrain.id)))
                    .w_full()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded(px(4.0))
                    .border_1()
                    .border_color(border)
                    .bg(bg)
                    .cursor_pointer()
                    .hover(move |style| style.bg(hover_bg))
                    .on_click(move |_, _, _| {
                        execute_command(
                            &mut state.write(),
                            SceneCommand::SelectObject {
                                id: Some(id.clone()),
                            },
                        );
                    })
                    .child(Icon::new(IconName::Globe))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(terrain.name.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(details),
                            ),
                    ),
            );
        }
        let sculpt = Button::new("terrain_sculpt")
            .icon(IconName::Cube)
            .label(t!("LevelEditor.TerrainPanel.Sculpt"))
            .small()
            .primary()
            .w_full()
            .on_click(cx.listener(|this, _, window, cx| {
                // The voxel sculpt mode, through the editor's own mode switch.
                window.focus(&this.focus_handle, cx);
                window.dispatch_action(
                    Box::new(ui_level_editor::extend::SetToolMode(
                        super::super::SCULPT_MODE,
                    )),
                    cx,
                );
            }));

        v_flex()
            .w_full()
            .gap_1()
            .child(self.header(
                theme,
                cx,
                "world_create",
                "LevelEditor.TerrainPanel.Section.Create",
            ))
            .when(!self.collapsed.contains("world_create"), |el| {
                el.child(presets).child(
                    div()
                        .pt_1()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(create_hint.to_string()),
                )
            })
            .child(self.header(
                theme,
                cx,
                "world_asteroids",
                "LevelEditor.TerrainPanel.Section.AddAsteroids",
            ))
            .when(!self.collapsed.contains("world_asteroids"), |el| {
                el.child(asteroids)
            })
            // Beside a world there is; the first one is created above.
            .when(!signature.terrains.is_empty(), |el| {
                el.child(self.header(
                    theme,
                    cx,
                    "world_planets",
                    "LevelEditor.TerrainPanel.Section.AddPlanet",
                ))
                .when(!self.collapsed.contains("world_planets"), |el| {
                    el.child(planets).child(
                        div()
                            .pt_1()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(t!("LevelEditor.TerrainPanel.AddPlanetHint").to_string()),
                    )
                })
            })
            .child(self.header(
                theme,
                cx,
                "world_terrains",
                "LevelEditor.TerrainPanel.Section.Terrains",
            ))
            .when(!self.collapsed.contains("world_terrains"), |el| {
                el.child(terrains)
                    .when(self.lacks_textures, |el| {
                        el.child(self.render_textures(signature, theme, cx))
                    })
                    .when(!signature.terrains.is_empty(), |el| {
                        el.child(div().pt_1().child(sculpt))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(t!("LevelEditor.TerrainPanel.TerrainsHint").to_string()),
                            )
                            .child(
                                div().pt_1().child(
                                    Button::new("terrain_compact")
                                        .label(t!("LevelEditor.TerrainPanel.Compact.Button"))
                                        .small()
                                        .w_full()
                                        .disabled(self.compaction.is_some())
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.offer_compaction(window, cx);
                                        })),
                                ),
                            )
                    })
            })
    }
}

impl ui::dock::Panel for TerrainPanel {
    fn panel_name(&self) -> &'static str {
        "terrain.panel"
    }

    fn title(&self, _window: &Window, _cx: &App) -> AnyElement {
        t!("LevelEditor.TerrainPanel.Title")
            .to_string()
            .into_any_element()
    }
}
