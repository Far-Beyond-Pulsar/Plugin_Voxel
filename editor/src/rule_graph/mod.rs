//! The editor of terrain rule graphs: the tab a `.terrainrules` file opens in.
//!
//! The file is the [`TerrainRuleGraph`](voxel_component::rule_graph). The
//! [`canvas`] shows a graph made from it and hands back what was done to that;
//! beside it are the settings of the selected node ([`sheet`]), laid out by
//! [`panel`]. Saving writes the file, and the terrains that name it are made
//! again.

mod canvas;
mod document;
mod panel;
mod sheet;

use std::path::PathBuf;
use std::sync::Arc;

use gpui::{App, AppContext as _, Window};
use plugin_editor_api::file_types::copy_file_for_cook;
use plugin_editor_api::*;
use plugin_manager::{BuiltinEditorProvider, EditorContext};
use rust_i18n::t;
use ui::IconName;
use ui::dock::PanelView;
use voxel_component::rule_graph::{EXTENSION, TerrainRuleGraph};

pub use panel::RuleGraphPanel;

/// The provider's id.
pub const PROVIDER: &str = "com.pulsar.voxel.rule_graphs";
const EDITOR: &str = "terrain-rules";

/// Opens `.terrainrules` files. The plugin's root registers it.
pub struct RuleGraphProvider;

impl BuiltinEditorProvider for RuleGraphProvider {
    fn provider_id(&self) -> &str {
        PROVIDER
    }

    fn file_types(&self) -> Vec<FileTypeDefinition> {
        vec![FileTypeDefinition {
            id: FileTypeId::new(EXTENSION),
            extension: EXTENSION.to_owned(),
            display_name: t!("RuleGraph.FileType").to_string(),
            icon: IconName::Network,
            color: gpui::rgb(0x6FA86F).into(),
            structure: FileStructure::Standalone,
            default_content: serde_json::to_value(TerrainRuleGraph::starter()).unwrap_or_default(),
            creation_directory: Some("terrain".to_owned()),
            cook: copy_file_for_cook,
            categories: vec![t!("RuleGraph.Category").to_string()],
        }]
    }

    fn editors(&self) -> Vec<EditorMetadata> {
        vec![EditorMetadata {
            id: EditorId::new(EDITOR),
            display_name: t!("RuleGraph.Editor").to_string(),
            supported_file_types: vec![FileTypeId::new(EXTENSION)],
        }]
    }

    fn can_handle(&self, editor_id: &EditorId) -> bool {
        editor_id.as_str() == EDITOR
    }

    fn create_editor(
        &self,
        file: PathBuf,
        context: &EditorContext,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<Arc<dyn PanelView>, PluginError> {
        let undo = &context.services.undo;
        Ok(Arc::new(cx.new(|cx| {
            RuleGraphPanel::new(file, Some(undo), window, cx)
        })))
    }
}
