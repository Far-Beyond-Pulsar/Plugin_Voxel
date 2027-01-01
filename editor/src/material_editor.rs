//! Property editors of the terrain's materials: [`VoxelMaterialRef`], a
//! searchable picker of the built-in materials and the ones the level's
//! terrains add, and [`VoxelMaterialPath`], the project's scene materials.

use std::sync::Arc;

use gpui::{Entity, SharedString, Subscription, Window, prelude::*, px};
use pulsar_reflection::{BoundPropertyEditor, PropertyEditorArgs, PropertyWriteBack};
use ui::dropdown::{Dropdown, DropdownEvent, DropdownItem, DropdownState, SearchableVec};
use ui::{IndexPath, Sizable};
use ui_common::asset_path_editor::{AssetPathValue, asset_query_path_editor};
use ui_common::asset_picker::AssetQuery;
use voxel_component::materials::{built_in, own_names};
use voxel_component::{VoxelMaterialPath, VoxelMaterialRef, VoxelRuleGraphPath};

/// One entry of the picker.
#[derive(Clone, Debug)]
pub struct MaterialItem {
    id: u32,
    title: SharedString,
    /// Lower-case name and number, for search.
    search: String,
}

impl MaterialItem {
    fn new(id: u32, name: &str) -> Self {
        Self {
            id,
            title: format!("{name} (#{id})").into(),
            search: format!("{name} #{id}").to_lowercase(),
        }
    }
}

impl DropdownItem for MaterialItem {
    type Value = u32;

    fn title(&self) -> SharedString {
        self.title.clone()
    }

    fn value(&self) -> &u32 {
        &self.id
    }

    fn matches(&self, query: &str) -> bool {
        self.search.contains(&query.to_lowercase())
    }
}

/// The picker's entries: the built-in materials, then `own`, the terrains'
/// own by number, with `current` among them whatever it is.
pub fn material_items(current: u32, own: &[(u32, String)]) -> Vec<MaterialItem> {
    let mut items: Vec<_> = built_in()
        .map(|(id, name)| MaterialItem::new(id, name))
        .chain(own.iter().map(|(id, name)| {
            let name = if name.is_empty() { "Material" } else { name };
            MaterialItem::new(*id, name)
        }))
        .collect();
    if !items.iter().any(|item| item.id == current) {
        items.push(MaterialItem::new(current, "Material"));
    }
    items
}

type Items = SearchableVec<MaterialItem>;

pub struct VoxelMaterialEditor {
    label: String,
    value: VoxelMaterialRef,
    /// The own materials the list was made with.
    own: Vec<(u32, String)>,
    state: Entity<DropdownState<Items>>,
    write_back: PropertyWriteBack,
    subscription: Subscription,
}

impl VoxelMaterialEditor {
    fn new(
        args: &PropertyEditorArgs<'_>,
        window: &mut Window,
        cx: &mut gpui::Context<Self>,
    ) -> Self {
        let value = args
            .current_value
            .downcast_ref::<VoxelMaterialRef>()
            .copied()
            .unwrap_or_default();
        let own = own_names();
        let (state, subscription) = Self::dropdown(value, &own, window, cx);
        Self {
            label: args.display_name.to_string(),
            value,
            own,
            state,
            write_back: args.write_back.clone(),
            subscription,
        }
    }

    fn dropdown(
        value: VoxelMaterialRef,
        own: &[(u32, String)],
        window: &mut Window,
        cx: &mut gpui::Context<Self>,
    ) -> (Entity<DropdownState<Items>>, Subscription) {
        let items = material_items(value.0, own);
        let selected = items
            .iter()
            .position(|item| item.id == value.0)
            .map(|row| IndexPath::default().row(row));
        let state =
            cx.new(|cx| DropdownState::new(SearchableVec::new(items), selected, window, cx));
        let subscription = cx.subscribe_in(
            &state,
            window,
            |this: &mut Self, _, event: &DropdownEvent<Items>, window, cx| {
                let DropdownEvent::Confirm(Some(id)) = event else {
                    return;
                };
                let value = VoxelMaterialRef(*id);
                if value != this.value {
                    this.value = value;
                    (this.write_back)(Box::new(value), window, cx);
                }
            },
        );
        (state, subscription)
    }

    /// Show `value` among the own materials there are now.
    fn show(&mut self, value: VoxelMaterialRef, window: &mut Window, cx: &mut gpui::Context<Self>) {
        let own = own_names();
        if self.value == value && self.own == own {
            return;
        }
        self.value = value;
        (self.state, self.subscription) = Self::dropdown(value, &own, window, cx);
        self.own = own;
        cx.notify();
    }
}

impl gpui::Render for VoxelMaterialEditor {
    fn render(
        &mut self,
        _window: &mut Window,
        cx: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        pulsar_reflection::prims::editor_row(
            &self.label,
            Dropdown::new(&self.state)
                .xsmall()
                .w(px(180.0))
                .menu_width(px(220.0)),
            cx,
        )
    }
}

fn material_editor(
    args: &PropertyEditorArgs<'_>,
    window: &mut Window,
    cx: &mut gpui::App,
) -> BoundPropertyEditor {
    let entity = cx.new(|cx| VoxelMaterialEditor::new(args, window, cx));
    BoundPropertyEditor::new(
        entity,
        |editor: &mut VoxelMaterialEditor, value: &VoxelMaterialRef, window, cx| {
            editor.show(*value, window, cx)
        },
    )
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::UiPropertyEditorHint {
        type_id: std::any::TypeId::of::<VoxelMaterialRef>(),
        fn_ptr: pulsar_reflection::erase_property_editor_fn_ptr(material_editor),
    }
}

/// A [`VoxelMaterialPath`] as the shared asset picker's value (the picker's
/// trait and the path are both others').
#[derive(Clone)]
struct ScenePath(VoxelMaterialPath);

impl AssetPathValue for ScenePath {
    fn from_path(path: String) -> Self {
        Self(VoxelMaterialPath(path))
    }

    fn path(&self) -> &str {
        &self.0
    }
}

fn material_path_editor(
    args: &PropertyEditorArgs<'_>,
    window: &mut Window,
    cx: &mut gpui::App,
) -> BoundPropertyEditor {
    let path = args
        .current_value
        .downcast_ref::<VoxelMaterialPath>()
        .cloned()
        .unwrap_or_default();
    let write_back = args.write_back.clone();
    let picker = asset_query_path_editor::<ScenePath>(
        &PropertyEditorArgs {
            current_value: &ScenePath(path),
            write_back: Arc::new(move |value, window, cx| {
                if let Ok(path) = value.downcast::<ScenePath>() {
                    write_back(Box::new(path.0), window, cx);
                }
            }),
            ..*args
        },
        "No material",
        vec![
            AssetQuery::extension(VoxelMaterialPath::EXTENSIONS[0]),
            AssetQuery::folder_marker(helio_mats::asset::SHADER_GRAPH_FILE),
        ],
        window,
        cx,
    );
    let set_value = picker.set_value.clone();
    BoundPropertyEditor {
        set_value: Arc::new(move |value, window, cx| {
            if let Some(path) = value.downcast_ref::<VoxelMaterialPath>() {
                set_value(&ScenePath(path.clone()), window, cx);
            }
        }),
        ..picker
    }
}

fn rule_graph_path_editor(
    args: &PropertyEditorArgs<'_>,
    window: &mut Window,
    cx: &mut gpui::App,
) -> BoundPropertyEditor {
    let path = args
        .current_value
        .downcast_ref::<VoxelRuleGraphPath>()
        .cloned()
        .unwrap_or_default();
    let write_back = args.write_back.clone();
    let picker = asset_query_path_editor::<GraphPath>(
        &PropertyEditorArgs {
            current_value: &GraphPath(path),
            write_back: Arc::new(move |value, window, cx| {
                if let Ok(path) = value.downcast::<GraphPath>() {
                    write_back(Box::new(path.0), window, cx);
                }
            }),
            ..*args
        },
        "No rule graph",
        vec![AssetQuery::extension(VoxelRuleGraphPath::EXTENSIONS[0])],
        window,
        cx,
    );
    let set_value = picker.set_value.clone();
    BoundPropertyEditor {
        set_value: Arc::new(move |value, window, cx| {
            if let Some(path) = value.downcast_ref::<VoxelRuleGraphPath>() {
                set_value(&GraphPath(path.clone()), window, cx);
            }
        }),
        ..picker
    }
}

/// A [`VoxelRuleGraphPath`] as the shared asset picker's value.
#[derive(Clone)]
struct GraphPath(VoxelRuleGraphPath);

impl AssetPathValue for GraphPath {
    fn from_path(path: String) -> Self {
        Self(VoxelRuleGraphPath(path))
    }

    fn path(&self) -> &str {
        &self.0
    }
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::UiPropertyEditorHint {
        type_id: std::any::TypeId::of::<VoxelRuleGraphPath>(),
        fn_ptr: pulsar_reflection::erase_property_editor_fn_ptr(rule_graph_path_editor),
    }
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::UiPropertyEditorHint {
        type_id: std::any::TypeId::of::<VoxelMaterialPath>(),
        fn_ptr: pulsar_reflection::erase_property_editor_fn_ptr(material_path_editor),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picker_lists_built_in_own_and_current_materials() {
        let own = [(40, "Lava".to_owned()), (41, String::new())];
        let items = material_items(60, &own);
        let titles: Vec<&str> = items.iter().map(|item| item.title.as_ref()).collect();
        assert_eq!(titles[0], "Grass (#1)");
        assert_eq!(
            titles[titles.len() - 3..],
            ["Lava (#40)", "Material (#41)", "Material (#60)"]
        );
        assert!(items[0].matches("gras") && items[0].matches("#1"));
    }
}
