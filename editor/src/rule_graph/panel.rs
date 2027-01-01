//! The editor's tab: the toolbar, the canvas, and the selected node's
//! settings beside it.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use gpui::*;
use graphy_gpui::canvas::{CanvasEvent, GraphCanvas, system_fonts};
use graphy_render::{Theme, ThemeColors, Vec2};
use plugin_editor_api::{Redo, Undo, UndoService};
use rust_i18n::t;
use ui::button::{Button, ButtonVariants as _};
use ui::confirm::{ConfirmHost, Confirmation};
use ui::dock::{Panel, PanelEvent};
use ui::{
    ActiveTheme as _, Disableable as _, IconName, Sizable as _, StyledExt as _, h_flex, v_flex,
};
use ui_common::chrome;
use ui_common::reflected_list::FieldRows;
use voxel_component::rule_graph::{Problem, RULES, Why};

use super::EDITOR;
use super::canvas::{self, OUTPUT, RuleProfile};
use super::document::Document;
use super::sheet::NodeSheet;

/// The width of the column beside the canvas.
const SIDE: f32 = 280.0;

/// The selected node's settings, as they are typed.
struct Selected {
    node: String,
    sheet: Arc<Mutex<NodeSheet>>,
    rows: FieldRows,
}

pub struct RuleGraphPanel {
    document: Entity<Document>,
    canvas: Entity<GraphCanvas>,
    selected: Option<Selected>,
    /// What is wrong, or how many material rules it makes.
    made: Result<usize, Problem>,
    /// The view that shows all of it, until someone moves it.
    framed: bool,
    focus: FocusHandle,
    confirm: ConfirmHost,
    _changes: [Subscription; 2],
}

fn theme(cx: &App) -> Theme {
    let theme = cx.theme();
    let opaque = |color: Hsla| {
        let color = color.to_rgb();
        [color.r, color.g, color.b, 1.0]
    };
    Theme::from_colors(&ThemeColors {
        background: opaque(theme.background),
        canvas: opaque(theme.background),
        foreground: opaque(theme.foreground),
        muted_foreground: opaque(theme.muted_foreground),
        border: opaque(theme.border),
        accent: opaque(theme.primary),
    })
}

fn why(why: &Why) -> String {
    match why {
        Why::NothingConnected => t!("RuleGraph.Problem.NothingConnected"),
        Why::NoGround => t!("RuleGraph.Problem.NoGround"),
        Why::NoCondition => t!("RuleGraph.Problem.NoCondition"),
        Why::WrongKind => t!("RuleGraph.WrongKind"),
        Why::Circle => t!("RuleGraph.Circle"),
        Why::BadValue => t!("RuleGraph.Problem.BadValue"),
        Why::TwoOfAKind => t!("RuleGraph.Problem.TwoOfAKind"),
        Why::TooManyRules => t!("RuleGraph.Problem.TooManyRules", limit = RULES),
    }
    .into_owned()
}

impl RuleGraphPanel {
    pub fn new(
        path: PathBuf,
        undo: Option<&UndoService>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let document = cx.new(|cx| Document::open(path, undo, cx));
        let shown = canvas::show(document.read(cx).graph(), &BTreeSet::new());
        let profile = Arc::new(RuleProfile {
            catalog: canvas::catalog(),
        });
        let canvas = cx.new(|cx| {
            GraphCanvas::new(shown, profile, system_fonts(), theme(cx), cx)
                .expect("the bundled canvas font parses")
        });
        let changes = [
            cx.observe_in(&document, window, |this, _, window, cx| {
                this.refresh(window, cx)
            }),
            cx.subscribe_in(&canvas, window, |this, _, event, window, cx| {
                this.on_canvas(event, window, cx);
            }),
        ];
        let made = Err(Problem {
            node: None,
            why: Why::NothingConnected,
        });
        Self {
            document,
            canvas,
            selected: None,
            made,
            framed: false,
            focus: cx.focus_handle(),
            confirm: ConfirmHost::new(cx),
            _changes: changes,
        }
    }

    /// Follow the document: what is wrong with it, the canvas and the form.
    fn refresh(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let graph = self.document.read(cx).graph().clone();
        self.made = graph.compile().map(|compiled| compiled.rules.len());
        let bad: BTreeSet<String> = match &self.made {
            Err(problem) => {
                let node = problem.node.clone();
                [node.unwrap_or_else(|| OUTPUT.to_owned())].into()
            }
            Ok(_) => BTreeSet::new(),
        };
        let shown = canvas::show(&graph, &bad);
        self.canvas
            .update(cx, |canvas, cx| canvas.merge_graph(shown, cx));
        if let Some(selected) = &self.selected {
            match graph.nodes.get(&selected.node) {
                // Undone or changed elsewhere: the form follows.
                Some(node) => {
                    let now = NodeSheet::of(&node.kind);
                    let stale = selected.sheet.lock().is_ok_and(|mut sheet| {
                        let stale = *sheet != now;
                        if stale {
                            *sheet = now;
                        }
                        stale
                    });
                    if stale {
                        selected.rows.refresh(window, cx);
                    }
                }
                None => self.selected = None,
            }
        }
        cx.notify();
    }

    fn select(&mut self, node: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected.as_ref().map(|s| &s.node) == node.as_ref() {
            return;
        }
        self.selected = node.and_then(|id| {
            let kind = self.document.read(cx).graph().nodes.get(&id)?.kind.clone();
            let sheet = Arc::new(Mutex::new(NodeSheet::of(&kind)));
            let rows = self.rows(&id, &sheet, window, cx);
            Some(Selected {
                node: id,
                sheet,
                rows,
            })
        });
        cx.notify();
    }

    fn rows(
        &self,
        node: &str,
        sheet: &Arc<Mutex<NodeSheet>>,
        window: &mut Window,
        cx: &mut App,
    ) -> FieldRows {
        let shown = sheet.lock().map(|s| s.clone()).unwrap_or_default();
        let kind = self
            .document
            .read(cx)
            .graph()
            .nodes
            .get(node)
            .map(|node| node.kind.clone());
        let (read, write) = (sheet.clone(), sheet.clone());
        let (document, node) = (self.document.downgrade(), node.to_owned());
        let id = node.clone();
        FieldRows::new(
            &shown,
            &format!("rule-node-{id}"),
            "NodeSheet",
            move |_, property| {
                kind.as_ref()
                    .is_some_and(|kind| NodeSheet::shows(kind, property.name))
            },
            move || Some(read.lock().ok()?.clone()),
            move |now, _, cx| {
                if let Ok(mut sheet) = write.lock() {
                    *sheet = now.clone();
                }
                let _ = document.update(cx, |document, cx| {
                    document.edit(format!("set-{node}"), cx, |graph| {
                        if let Some(node) = graph.nodes.get_mut(&node) {
                            now.apply(&mut node.kind);
                        }
                    });
                });
            },
            window,
            cx,
        )
    }

    fn on_canvas(&mut self, event: &CanvasEvent, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            CanvasEvent::Edited { label, .. } => {
                let mut graph = self.document.read(cx).graph().clone();
                canvas::read(self.canvas.read(cx).graph(), &mut graph);
                self.document.update(cx, |document, cx| {
                    document.edit(*label, cx, |held| *held = graph);
                });
            }
            CanvasEvent::SelectionChanged => {
                let mut nodes = self.canvas.read(cx).controller().selection.nodes.iter();
                let node = match (nodes.next(), nodes.next()) {
                    (Some(id), None) if id != OUTPUT => Some(id.clone()),
                    _ => None,
                };
                self.select(node, window, cx);
            }
            CanvasEvent::NodePicked {
                definition,
                graph_pos,
                source,
            } => {
                let wired = source
                    .as_ref()
                    .map(|pin| (pin.node.as_str(), pin.pin.as_str()));
                let at = [graph_pos.x, graph_pos.y];
                let mut added = None;
                self.document.update(cx, |document, cx| {
                    document.edit("add", cx, |graph| {
                        added = canvas::add(graph, definition, at, wired);
                    });
                });
                if let Some(id) = added {
                    self.refresh(window, cx);
                    let node = Some(id.clone());
                    self.canvas
                        .update(cx, |canvas, cx| canvas.select_nodes(node, cx));
                    self.select(Some(id), window, cx);
                }
            }
            CanvasEvent::Rejected(why) => tracing::warn!("voxel: an edit was refused: {why}"),
            CanvasEvent::Request(_) | CanvasEvent::ViewChanged => {}
        }
    }

    fn toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let document = self.document.read(cx);
        let changed = document.is_changed();
        let can_save = changed && document.can_edit() && !document.is_contested();
        let (can_undo, can_redo) = (document.can_undo(), document.can_redo());
        let can_edit = document.can_edit();
        let name = document.name();
        let act = |act: fn(&mut Document, &mut Context<Document>)| {
            let document = self.document.clone();
            move |_: &ClickEvent, _: &mut Window, cx: &mut App| document.update(cx, act)
        };
        let button = |id: &'static str, icon: IconName, tip: String| {
            Button::new(id)
                .debug_selector(move || id.into())
                .icon(icon)
                .ghost()
                .small()
                .tooltip(tip)
        };
        chrome::toolbar(cx)
            .child(
                button(
                    "rules-save",
                    IconName::FloppyDisk,
                    t!("RuleGraph.Save").to_string(),
                )
                .disabled(!can_save)
                .on_click(act(Document::save)),
            )
            .child(
                button(
                    "rules-undo",
                    IconName::Undo,
                    t!("RuleGraph.Undo").to_string(),
                )
                .disabled(!can_undo)
                .on_click(act(Document::undo)),
            )
            .child(
                button(
                    "rules-redo",
                    IconName::Redo,
                    t!("RuleGraph.Redo").to_string(),
                )
                .disabled(!can_redo)
                .on_click(act(Document::redo)),
            )
            .child(
                button(
                    "rules-revert",
                    IconName::Refresh,
                    t!("RuleGraph.Revert").to_string(),
                )
                .disabled(!changed)
                .on_click(cx.listener(|this, _, window, cx| {
                    let name = this.document.read(cx).name();
                    let ask = Confirmation::discard_unsaved(&[name.into()]);
                    this.confirm.ask(ask, window, cx, |this: &mut Self, _, cx| {
                        this.document.update(cx, Document::revert);
                    });
                })),
            )
            .child(chrome::divider(cx))
            .child(
                Button::new("rules-add")
                    .debug_selector(|| "rules-add".into())
                    .small()
                    .icon(IconName::Plus)
                    .label(t!("RuleGraph.Add").to_string())
                    .disabled(!can_edit)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.canvas.update(cx, |canvas, cx| {
                            let ((pan, zoom), size) = (canvas.view(), canvas.viewport());
                            let to = [size.x * 0.25, size.y * 0.5];
                            let to = Vec2::new(to[0] / zoom - pan.x, to[1] / zoom - pan.y);
                            canvas.open_picker(Vec2::new(16.0, 16.0), to, None, cx);
                        });
                    })),
            )
            .child(
                button(
                    "rules-frame",
                    IconName::Maximize,
                    t!("RuleGraph.Frame").to_string(),
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.canvas.update(cx, |canvas, cx| canvas.frame_all(cx));
                })),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_sm()
                    .font_semibold()
                    .child(name),
            )
    }

    /// What is wrong with the file, across the top.
    fn troubles(&self, cx: &App) -> Vec<AnyElement> {
        let document = self.document.read(cx);
        let line = |text: String, tone: Hsla| {
            chrome::banner(tone)
                .text_sm()
                .child(div().flex_1().min_w_0().child(text))
        };
        let mut troubles = Vec::new();
        if let Some(why) = document.unreadable() {
            let text = t!("RuleGraph.Unreadable", why = why).to_string();
            troubles.push(line(text, cx.theme().danger).into_any_element());
        }
        if let Some(why) = document.not_saved() {
            let text = t!("RuleGraph.NotSaved", why = why).to_string();
            troubles.push(line(text, cx.theme().danger).into_any_element());
        }
        if document.is_contested() {
            let choice = |id: &'static str,
                          label: String,
                          act: fn(&mut Document, &mut Context<Document>)| {
                let document = self.document.clone();
                Button::new(id)
                    .outline()
                    .xsmall()
                    .label(label)
                    .on_click(move |_, _, cx| document.update(cx, act))
            };
            let text = t!("RuleGraph.Contested").to_string();
            let mine = t!("RuleGraph.KeepMine").to_string();
            let theirs = t!("RuleGraph.LoadTheirs").to_string();
            troubles.push(
                line(text, cx.theme().warning)
                    .child(choice("rules-mine", mine, Document::keep_mine))
                    .child(choice("rules-theirs", theirs, Document::load_theirs))
                    .into_any_element(),
            );
        }
        troubles
    }

    /// The selected node's settings, or what to do.
    fn side(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let graph = self.document.read(cx).graph();
        let kind = self
            .selected
            .as_ref()
            .and_then(|selected| graph.nodes.get(&selected.node))
            .map(|node| canvas::definition(&node.kind));
        let title = kind.map_or_else(|| t!("RuleGraph.Properties").into_owned(), canvas::title);
        let muted = cx.theme().muted_foreground;
        let rows: Vec<AnyView> = self
            .selected
            .iter()
            .flat_map(|selected| selected.rows.editors.iter())
            .map(|(_, editor)| editor.view.clone())
            .collect();
        let hint = match (&self.selected, rows.is_empty()) {
            (None, _) => Some(t!("RuleGraph.SelectNode").into_owned()),
            (Some(_), true) => Some(t!("RuleGraph.NoSettings").into_owned()),
            (Some(_), false) => None,
        };
        v_flex()
            .flex_none()
            .h_full()
            .w(rems(SIDE / 14.0))
            .border_l_1()
            .border_color(cx.theme().border)
            .child(chrome::header(cx).child(div().text_sm().font_semibold().child(title)))
            .child(
                v_flex()
                    .id("rules-properties")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_3()
                    .gap_1()
                    .children(rows)
                    .children(hint.map(|hint| div().text_xs().text_color(muted).child(hint))),
            )
    }

    fn status(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let (text, color) = match &self.made {
            Ok(rules) => (
                t!("RuleGraph.Rules", count = rules, limit = RULES).into_owned(),
                cx.theme().muted_foreground,
            ),
            Err(problem) => (why(&problem.why), cx.theme().warning),
        };
        let node = self.made.as_ref().err().and_then(|p| p.node.clone());
        chrome::status_bar(cx).child(
            div()
                .id("rules-status")
                .flex_1()
                .min_w_0()
                .truncate()
                .text_xs()
                .text_color(color)
                .on_click(cx.listener(move |this, _, window, cx| {
                    let Some(node) = node.clone() else { return };
                    this.canvas.update(cx, |canvas, cx| {
                        canvas.select_nodes([node.clone()], cx);
                        canvas.center_on(&node, cx);
                    });
                    this.select(Some(node), window, cx);
                }))
                .child(text),
        )
    }
}

impl Render for RuleGraphPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = theme(cx);
        let framed = &mut self.framed;
        self.canvas.update(cx, |canvas, cx| {
            if canvas.theme() != &theme {
                canvas.set_theme(theme, cx);
            }
            // Once it has a size and the file arrived.
            if !*framed && canvas.viewport().x > 1.0 && canvas.graph().nodes.len() > 1 {
                canvas.frame_all(cx);
                *framed = true;
            }
        });
        let content = v_flex()
            .size_full()
            .key_context("TerrainRuleGraph")
            .track_focus(&self.focus)
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .on_action(cx.listener(|this, _: &Undo, _, cx| {
                this.document.update(cx, Document::undo);
            }))
            .on_action(cx.listener(|this, _: &Redo, _, cx| {
                this.document.update(cx, Document::redo);
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                let key = &event.keystroke;
                if key.modifiers.secondary() && key.key == "s" {
                    cx.stop_propagation();
                    this.document.update(cx, Document::save);
                }
            }))
            .child(self.toolbar(cx))
            .children(self.troubles(cx))
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .child(div().flex_1().min_w_0().h_full().child(self.canvas.clone()))
                    .child(self.side(cx)),
            )
            .child(self.status(cx));
        self.confirm.wrap(content)
    }
}

impl EventEmitter<PanelEvent> for RuleGraphPanel {}

impl Focusable for RuleGraphPanel {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        let asks = self.confirm.focus_handle(cx);
        asks.unwrap_or_else(|| self.focus.clone())
    }
}

impl Panel for RuleGraphPanel {
    fn panel_name(&self) -> &'static str {
        EDITOR
    }

    fn title(&self, _: &Window, cx: &App) -> AnyElement {
        self.document.read(cx).name().into_any_element()
    }

    fn tab_name(&self, cx: &App) -> Option<SharedString> {
        Some(self.document.read(cx).name().into())
    }

    fn tab_icon(&self, _: &App) -> Option<IconName> {
        Some(IconName::Network)
    }

    fn tab_unsaved(&self, cx: &App) -> bool {
        self.document.read(cx).is_changed()
    }

    fn can_save_tab(&self, cx: &App) -> bool {
        self.document.read(cx).can_edit()
    }

    fn save_tab(&mut self, _: &mut Window, cx: &mut App) -> ui::dock::SaveTab {
        self.document
            .update(cx, |document, cx| document.save_then(cx))
    }

    fn panel_file_path(&self, cx: &App) -> Option<PathBuf> {
        Some(self.document.read(cx).path().to_path_buf())
    }
}

#[cfg(test)]
mod tests {
    // GPUI's glob brings a `test` of its own.
    use core::prelude::v1::test;
    use std::path::Path;
    use std::time::{Duration, Instant};

    use voxel_component::rule_graph::{NodeKind, TerrainRuleGraph};

    use super::*;

    fn draw(cx: &mut VisualTestContext) {
        for _ in 0..3 {
            cx.run_until_parked();
            cx.update(|window, cx| window.draw(cx).clear());
        }
    }

    /// Run until `done`: files are read and written by a worker thread.
    fn until(cx: &mut VisualTestContext, mut done: impl FnMut(&mut VisualTestContext) -> bool) {
        let give_up = Instant::now() + Duration::from_secs(30);
        while !done(cx) {
            assert!(Instant::now() < give_up);
            std::thread::sleep(Duration::from_millis(4));
            draw(cx);
        }
    }

    fn open<'a>(
        path: &Path,
        cx: &'a mut TestAppContext,
    ) -> (Entity<RuleGraphPanel>, &'a mut VisualTestContext) {
        cx.update(|cx| {
            ui::init(cx);
            ui::themes::init(cx);
        });
        cx.executor().allow_parking();
        let mut made = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let panel = cx.new(|cx| RuleGraphPanel::new(path.to_path_buf(), None, window, cx));
            made = Some(panel.clone());
            ui::Root::new(panel.into(), window, cx)
        });
        let panel = made.unwrap();
        until(cx, |cx| {
            panel.read_with(cx, |panel, cx| panel.document.read(cx).can_edit())
        });
        (panel, cx)
    }

    #[gpui::test]
    fn a_graph_opens_is_changed_saved_and_taken_back(cx: &mut TestAppContext) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Ground.terrainrules");
        let starter = TerrainRuleGraph::starter();
        engine_fs::virtual_fs::write_file(&path, starter.to_text().as_bytes()).unwrap();
        let (panel, cx) = open(&path, cx);
        let document = panel.read_with(cx, |panel, _| panel.document.clone());
        assert_eq!(
            panel.read_with(cx, |panel, _| panel.made.clone()),
            Ok(3),
            "the starter's rules"
        );
        assert!(!document.read_with(cx, |document, _| document.is_changed()));

        // Every node's settings draw, and drawing them changes nothing.
        for id in starter.nodes.keys() {
            cx.update(|window, cx| {
                panel.update(cx, |panel, cx| panel.select(Some(id.clone()), window, cx));
            });
            draw(cx);
        }
        assert_eq!(document.read_with(cx, |d, _| d.graph().clone()), starter);

        // A setting is changed: saved as it is, and taken back by undo.
        document.update(cx, |document, cx| {
            document.edit("test", cx, |graph| {
                graph.nodes.get_mut("flat").unwrap().kind = NodeKind::Slope {
                    min: 0.0,
                    max: 20.0,
                };
            });
        });
        draw(cx);
        let changed = document.read_with(cx, |d, _| d.graph().clone());
        document.update(cx, Document::save);
        until(cx, |cx| !document.read_with(cx, |d, _| d.is_changed()));
        assert_eq!(TerrainRuleGraph::read(&path).unwrap(), changed);
        document.update(cx, Document::undo);
        draw(cx);
        assert_eq!(document.read_with(cx, |d, _| d.graph().clone()), starter);

        // A graph that cannot be made says which node is at fault.
        document.update(cx, |document, cx| {
            document.edit("test", cx, |graph| {
                graph.nodes.get_mut("flat").unwrap().kind = NodeKind::Slope { min: 9.0, max: 1.0 };
            });
        });
        draw(cx);
        let problem = panel.read_with(cx, |panel, _| panel.made.clone().unwrap_err());
        assert_eq!(problem.node.as_deref(), Some("flat"));
    }
}
