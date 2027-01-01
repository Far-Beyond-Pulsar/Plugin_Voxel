//! The file being edited: its undo history, whether it is saved, and what
//! someone else wrote to it meanwhile.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use gpui::{Context, Task};
use plugin_editor_api::undo::lock;
use plugin_editor_api::{DocumentId, SharedHistory, UndoEntry, UndoService};
use ui::collab::Change;
use ui_common::document_io;
use voxel_component::rule_graph::TerrainRuleGraph;

/// Changes to one thing that are closer together are undone together.
const TOGETHER: Duration = Duration::from_millis(900);
/// A burst of file events (a save, a checkout) is one change.
const SETTLE: Duration = Duration::from_millis(150);

/// One step to undo: only what it changed.
struct Edit {
    change: Change,
    what: String,
    at: Instant,
}

impl UndoEntry for Edit {
    fn merge(&mut self, next: &Self) -> bool {
        let one = self.what == next.what && next.at.saturating_duration_since(self.at) < TOGETHER;
        if one {
            self.at = next.at;
            self.change.merge(&next.change);
        }
        one
    }
}

pub struct Document {
    path: PathBuf,
    graph: TerrainRuleGraph,
    history: SharedHistory<Edit>,
    /// The file's text as it was last read or written here.
    on_disk: String,
    /// What someone else wrote while there were unsaved changes.
    theirs: Option<String>,
    /// Why the file could not be read. It is left alone.
    unreadable: Option<String>,
    not_saved: Option<String>,
    /// The file is being read: nothing is changed or saved until it is.
    reading: Option<Task<()>>,
    _watching: Task<()>,
}

fn json(graph: &TerrainRuleGraph) -> serde_json::Value {
    serde_json::to_value(graph).unwrap_or_default()
}

impl Document {
    pub fn open(path: PathBuf, undo: Option<&UndoService>, cx: &mut Context<Self>) -> Self {
        let history = SharedHistory::default();
        if let Some(undo) = undo {
            undo.adopt(&DocumentId::for_path(&path), &history);
        }
        let mut document = Self {
            path,
            graph: TerrainRuleGraph::default(),
            history,
            on_disk: String::new(),
            theirs: None,
            unreadable: None,
            not_saved: None,
            reading: None,
            _watching: Self::watch(cx),
        };
        document.revert(cx);
        document
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn name(&self) -> String {
        let name = self.path.file_stem().unwrap_or_default();
        name.to_string_lossy().into_owned()
    }

    pub fn graph(&self) -> &TerrainRuleGraph {
        &self.graph
    }

    pub fn can_edit(&self) -> bool {
        self.unreadable.is_none() && self.reading.is_none()
    }

    pub fn is_changed(&self) -> bool {
        lock(&self.history).is_dirty()
    }

    pub fn can_undo(&self) -> bool {
        lock(&self.history).can_undo()
    }

    pub fn can_redo(&self) -> bool {
        lock(&self.history).can_redo()
    }

    pub fn unreadable(&self) -> Option<&str> {
        self.unreadable.as_deref()
    }

    pub fn not_saved(&self) -> Option<&str> {
        self.not_saved.as_deref()
    }

    /// Someone else wrote the file and there are changes here too.
    pub fn is_contested(&self) -> bool {
        self.theirs.is_some()
    }

    /// Change the graph. `what` names the thing that is changed.
    pub fn edit(
        &mut self,
        what: impl Into<String>,
        cx: &mut Context<Self>,
        change: impl FnOnce(&mut TerrainRuleGraph),
    ) {
        if !self.can_edit() {
            return;
        }
        let before = self.graph.clone();
        change(&mut self.graph);
        if self.graph == before {
            return;
        }
        lock(&self.history).push(Edit {
            change: Change::between(&json(&before), &json(&self.graph)),
            what: what.into(),
            at: Instant::now(),
        });
        cx.notify();
    }

    pub fn undo(&mut self, cx: &mut Context<Self>) {
        self.step(false, cx);
    }

    pub fn redo(&mut self, cx: &mut Context<Self>) {
        self.step(true, cx);
    }

    fn step(&mut self, forward: bool, cx: &mut Context<Self>) {
        if !self.can_edit() {
            return;
        }
        let (history, graph) = (self.history.clone(), &mut self.graph);
        let apply = |edit: &mut Edit| {
            let now = json(graph);
            let next = if forward {
                edit.change.redo(&now)
            } else {
                edit.change.revert(&now)
            };
            let next = serde_json::from_value(next);
            next.map(|next| *graph = next).is_ok()
        };
        let mut history = lock(&history);
        let done = if forward {
            history.redo(apply)
        } else {
            history.undo(apply)
        };
        if done.is_some() {
            cx.notify();
        }
    }

    pub fn save(&mut self, cx: &mut Context<Self>) {
        // How it went is in the banners.
        drop(self.save_then(cx));
    }

    /// Writes the file, and says how it went. A file that no longer holds
    /// what was read or written here is not written: [`Self::is_contested`]
    /// asks which to keep.
    pub fn save_then(&mut self, cx: &mut Context<Self>) -> Task<Result<(), String>> {
        if !self.can_edit() || self.is_contested() {
            let why = self.unreadable.clone();
            return Task::ready(Err(why.unwrap_or_else(document_io::changed_on_disk)));
        }
        let text = self.graph.to_text();
        // Before the write, so that its own event finds nothing new.
        let before = std::mem::replace(&mut self.on_disk, text.clone());
        let written = self.graph.clone();
        let theirs = Arc::new(Mutex::new(None));
        let found = theirs.clone();
        let (expected, writing) = (before.clone(), text.clone());
        document_io::write_then(
            cx,
            self.path.clone(),
            move |path| {
                match engine_fs::virtual_fs::read_to_string(path) {
                    Ok(current) if current != expected && current != writing => {
                        *found.lock().unwrap_or_else(PoisonError::into_inner) = Some(current);
                        return Err(document_io::changed_on_disk());
                    }
                    Ok(_) => {}
                    // A file that is gone is written again.
                    Err(_) if !engine_fs::virtual_fs::exists(path).unwrap_or(true) => {}
                    Err(error) => return Err(error.to_string()),
                }
                engine_fs::virtual_fs::write_file_atomically(path, writing.as_bytes())
                    .map_err(|error| error.to_string())
            },
            move |document, done, cx| {
                match done {
                    // What was changed since is not in the file.
                    Ok(()) if document.graph != written => {}
                    Ok(()) => {
                        lock(&document.history).mark_saved();
                        document.not_saved = None;
                    }
                    Err(error) => {
                        // The file does not hold what was to be written.
                        if document.on_disk == text {
                            document.on_disk = before;
                        }
                        match theirs.lock().unwrap_or_else(PoisonError::into_inner).take() {
                            Some(theirs) => document.theirs = Some(theirs),
                            None => document.not_saved = Some(error.clone()),
                        }
                    }
                }
                cx.notify();
            },
        )
    }

    /// Reads the file again, without the unsaved changes.
    pub fn revert(&mut self, cx: &mut Context<Self>) {
        self.reading = Some(self.read(cx, Self::take));
        cx.notify();
    }

    /// What someone else wrote replaces the unsaved changes.
    pub fn load_theirs(&mut self, cx: &mut Context<Self>) {
        if let Some(text) = self.theirs.take() {
            self.take(Ok(text), cx);
        }
    }

    /// The next save replaces what someone else wrote.
    pub fn keep_mine(&mut self, cx: &mut Context<Self>) {
        if let Some(text) = self.theirs.take() {
            self.on_disk = text;
            cx.notify();
        }
    }

    fn read(
        &mut self,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, Result<String, String>, &mut Context<Self>) + 'static,
    ) -> Task<()> {
        let read = |path: &Path| {
            engine_fs::virtual_fs::read_to_string(path).map_err(|error| error.to_string())
        };
        document_io::read(cx, &self.path, read, |document, text, cx| {
            then(document, text, cx);
            cx.notify();
        })
    }

    fn take(&mut self, text: Result<String, String>, cx: &mut Context<Self>) {
        self.reading = None;
        self.theirs = None;
        self.not_saved = None;
        let graph = text.and_then(|text| {
            let graph = TerrainRuleGraph::parse(&text);
            self.on_disk = text;
            graph
        });
        match graph {
            Ok(graph) => {
                self.graph = graph;
                self.unreadable = None;
            }
            Err(error) => self.unreadable = Some(error),
        }
        lock(&self.history).clear();
        lock(&self.history).mark_saved();
        cx.notify();
    }

    fn watch(cx: &mut Context<Self>) -> Task<()> {
        let mut events = engine_fs::subscribe();
        cx.spawn(async move |this, cx| {
            loop {
                let mut paths = match events.recv().await {
                    Ok(event) => vec![event.path],
                    // Too many at once to have kept them: look.
                    Err(error) if !error.to_string().contains("closed") => Vec::new(),
                    Err(_) => break,
                };
                cx.background_executor().timer(SETTLE).await;
                let missed = paths.is_empty();
                while let Ok(event) = events.try_recv() {
                    paths.push(event.path);
                }
                let looked = this.update(cx, |this, cx| {
                    if (missed || paths.contains(&this.path)) && this.reading.is_none() {
                        this.look_again(cx);
                    }
                });
                if looked.is_err() {
                    break;
                }
            }
        })
    }

    /// Takes a change made elsewhere, or asks when that costs unsaved work.
    fn look_again(&mut self, cx: &mut Context<Self>) {
        self.read(cx, |this, text, cx| {
            // A file that is gone is written again by the next save.
            let Ok(text) = text else { return };
            if text == this.on_disk {
                this.theirs = None;
            } else if this.is_changed() {
                this.theirs = Some(text);
            } else {
                this.take(Ok(text), cx);
            }
        })
        .detach();
    }
}
