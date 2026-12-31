//! The voxel plugin's legacy record migrations
//! (`pulsar_class::records::RecordMigrationRegistration`), run on every level
//! (and class prefab) load with the engine's own.
//!
//! A terrain's look was one JSON text (`appearance_parameters`): the whole
//! table of the 32 materials there were, whatever of it was changed, and four
//! detail strengths. It is the terrain's material list now
//! ([`VoxelTerrainComponent::materials`](crate::VoxelTerrainComponent)) and
//! its detail settings, which multiply the generator's own: a saved table
//! becomes entries for the materials that differ from the built-in ones.

use helio_voxel_world::terrain::{MaterialAppearance, TerrainAppearance, material};
use serde_json::{Map, Value};

use crate::VoxelMaterial;

const TERRAIN: &str = "VoxelTerrainComponent";
const LAYERS: &str = "VoxelTerrainLayersComponent";
/// The retired field, which the registration names too.
pub const APPEARANCE: &str = "appearance_parameters";
/// What [`move_appearance`] did, for reports.
pub const APPEARANCE_MOVED: &str = "moved the terrain's appearance JSON to its material list";

/// The detail strengths the built-in generator had when the text was saved
/// (`TerrainAppearance::detail`, `landform::lunar_appearance`).
const DETAIL: [f32; 4] = [0.3, 0.4, 0.08, 0.75];
const LUNAR_DETAIL: [f32; 4] = [0.2, 0.12, 0.08, 0.75];
const DETAIL_FIELDS: [&str; 4] = [
    "patch_contrast",
    "voxel_contrast",
    "edge_darkening",
    "step_softness",
];
/// Dry grass was number 22, which conifer needles have.
const OLD_DRY_GRASS: usize = 22;

fn is(entry: &Value, class: &str) -> bool {
    entry.get("class_name").and_then(Value::as_str) == Some(class)
}

fn numbers<const N: usize>(value: &Value) -> Option<[f32; N]> {
    let list = value.as_array()?;
    let mut numbers = [0.0; N];
    for (number, value) in numbers.iter_mut().zip(list) {
        *number = value.as_f64()? as f32;
    }
    (list.len() == N).then_some(numbers)
}

fn look(saved: &Value, default: &MaterialAppearance) -> MaterialAppearance {
    let number = |key: &str, or: f32| {
        saved
            .get(key)
            .and_then(Value::as_f64)
            .map_or(or, |v| v as f32)
    };
    MaterialAppearance {
        colour: saved
            .get("colour")
            .and_then(numbers::<4>)
            .unwrap_or(default.colour),
        metallic: number("metallic", 0.0),
        patches: saved.get("patches").and_then(|patches| {
            let list = patches.as_array()?;
            let read = |i: usize| list.get(i).and_then(numbers::<3>);
            Some([read(0)?, read(1)?, read(2)?])
        }),
        transmission: number("transmission", 0.0),
        emission: number("emission", 0.0),
    }
}

/// Whether two looks show the same (saved colours went through text).
fn alike(a: &MaterialAppearance, b: &MaterialAppearance) -> bool {
    let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.002);
    let patches = match (&a.patches, &b.patches) {
        (Some(a), Some(b)) => near(a.as_flattened(), b.as_flattened()),
        (None, None) => true,
        _ => false,
    };
    patches
        && near(&a.colour, &b.colour)
        && near(
            &[a.metallic, a.transmission, a.emission],
            &[b.metallic, b.transmission, b.emission],
        )
}

/// The entries of the materials the saved table `materials` changes.
fn changed(materials: &[Value]) -> Vec<VoxelMaterial> {
    let own = TerrainAppearance::default().materials;
    let mut entries = Vec::new();
    for (id, saved) in materials.iter().enumerate().skip(1) {
        let Some(default) = own.get(id) else { break };
        let look = look(saved, default);
        let dry_grass = &own[material::DRY_GRASS as usize];
        if alike(&look, default) || (id == OLD_DRY_GRASS && alike(&look, dry_grass)) {
            continue;
        }
        // Slots past the built-in ones that nobody set were magenta.
        let unset = &MaterialAppearance::default();
        if id >= OLD_DRY_GRASS && alike(&look, unset) {
            continue;
        }
        entries.push(VoxelMaterial::styled(id as u32, &look));
    }
    entries
}

fn move_one(data: &mut Map<String, Value>, lunar: bool) -> bool {
    let Some(text) = data.remove(APPEARANCE) else {
        return false;
    };
    let saved = text
        .as_str()
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .unwrap_or_default();
    if let Some(materials) = saved.get("materials").and_then(Value::as_array) {
        let entries = changed(materials);
        if !entries.is_empty() && !data.contains_key("materials") {
            data.insert(
                "materials".into(),
                serde_json::to_value(entries).unwrap_or_default(),
            );
        }
    }
    if let Some(detail) = saved.get("detail").and_then(numbers::<4>) {
        let own = if lunar { LUNAR_DETAIL } else { DETAIL };
        for ((field, saved), own) in DETAIL_FIELDS.into_iter().zip(detail).zip(own) {
            if (saved - own).abs() > 1e-4 {
                data.entry(field).or_insert_with(|| (saved / own).into());
            }
        }
    }
    true
}

/// Turns each terrain's appearance text into its material list and detail
/// settings. Returns whether the object had any.
#[expect(
    clippy::ptr_arg,
    reason = "registered as a function that takes the list"
)]
pub fn move_appearance(entries: &mut Vec<Value>) -> bool {
    let lunar = entries.iter().any(|entry| {
        is(entry, LAYERS)
            && entry.pointer("/data/materials").and_then(Value::as_str) == Some("Lunar")
    });
    let mut moved = false;
    for entry in entries.iter_mut().filter(|entry| is(entry, TERRAIN)) {
        if let Some(data) = entry.get_mut("data").and_then(Value::as_object_mut) {
            moved |= move_one(data, lunar);
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn terrain(appearance: &Value) -> Vec<Value> {
        vec![json!({
            "class_name": TERRAIN,
            "enabled": true,
            "data": { "seed": 7, APPEARANCE: appearance.to_string() },
        })]
    }

    fn table() -> Vec<Value> {
        TerrainAppearance::default().materials[..32]
            .iter()
            .map(|m| {
                json!({
                    "colour": m.colour, "metallic": m.metallic, "patches": m.patches,
                    "transmission": m.transmission, "emission": m.emission,
                    "lip": null, "fleck": null, "speck_host": false,
                })
            })
            .collect()
    }

    /// A table saved unchanged is no entry; a changed material is one.
    #[test]
    fn only_what_was_changed_is_kept() {
        let mut entries = terrain(&json!({ "materials": table(), "detail": DETAIL }));
        assert!(move_appearance(&mut entries));
        assert_eq!(entries[0]["data"], json!({ "seed": 7 }));
        assert!(!move_appearance(&mut entries));

        let mut materials = table();
        materials[material::SAND as usize]["colour"] = json!([1.0, 0.25, 0.0, 0.5]);
        materials[30]["emission"] = json!(3.0);
        let mut entries = terrain(&json!({
            "materials": materials, "detail": [0.6, 0.4, 0.08, 0.0]
        }));
        assert!(move_appearance(&mut entries));
        let data = &entries[0]["data"];
        assert_eq!(
            data["patch_contrast"].as_f64().map(|v| v.round()),
            Some(2.0)
        );
        assert_eq!(data["step_softness"], json!(0.0));
        assert!(data.get("voxel_contrast").is_none());
        let list: Vec<VoxelMaterial> = serde_json::from_value(data["materials"].clone()).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].material.0, material::SAND);
        assert_eq!(list[0].look().colour, [1.0, 0.25, 0.0, 0.5]);
        assert_eq!((list[1].material.0, list[1].emission), (30, 3.0));
    }

    /// A text that says only part, or is no JSON, is dropped without harm.
    #[test]
    fn partial_and_broken_texts_are_read_as_far_as_they_go() {
        let mut entries = terrain(&json!({ "detail": [0.3, 0.8, 0.08, 0.75] }));
        assert!(move_appearance(&mut entries));
        assert_eq!(
            entries[0]["data"],
            json!({ "seed": 7, "voxel_contrast": 2.0 })
        );
        entries[0]["data"][APPEARANCE] = json!("{oops");
        assert!(move_appearance(&mut entries));
        assert!(entries[0]["data"].get(APPEARANCE).is_none());
    }
}
