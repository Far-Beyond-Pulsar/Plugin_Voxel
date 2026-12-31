//! A component comes apart for a save, and what is loaded is the same.

use pulsar_reflection::EngineClass;

use super::*;
use crate::AsteroidFieldComponent;
use helio_voxel_data::{VoxelBrushEdit, VoxelBrushOp, VoxelBrushShape};

fn edit(x: usize) -> VoxelBrushEdit {
    VoxelBrushEdit {
        center: [x as f64, 0.5, -1.0],
        radius: 1.5,
        shape: VoxelBrushShape::Sphere,
        op: VoxelBrushOp::Remove,
        material: 0,
        height: 0.0,
    }
}

fn pieces(say: impl Fn(&mut dyn FnMut(Entries))) -> Vec<Entries> {
    let mut all = Vec::new();
    say(&mut |entries| all.push(entries));
    all
}

fn count(all: &[Entries]) -> u32 {
    all.iter().map(|entries| entries.count).sum()
}

#[test]
fn a_terrains_edits_are_saved_apart_from_it() {
    let mut terrain = VoxelTerrainComponent {
        seed: 77,
        ..VoxelTerrainComponent::default()
    };
    terrain.edits.on_grid(6);
    terrain.edits.extend(0, (0..4).map(edit));
    terrain.edits.write((4..2000).map(edit), || 9);
    let heads = terrain::saved::heads(&terrain);
    assert_eq!(*heads, Heads::from_iter([(9, 1996)]));
    let all = pieces(|say| terrain::saved::since(&terrain, &Heads::default(), say));
    assert_eq!((all.len(), count(&all)), (3, 1996));
    let known = Heads::from_iter([(9, 1995)]);
    let new = pieces(|say| terrain::saved::since(&terrain, &known, say));
    assert_eq!((new.len(), count(&new)), (1, 1));

    let rest = terrain::saved::rest(&terrain).unwrap();
    let rest = rest.downcast_ref::<VoxelTerrainComponent>().unwrap();
    assert_eq!((rest.seed, rest.edits.len()), (77, 4));
    let saved = rest.to_json().unwrap();
    let digest = terrain::saved::digest(&terrain);
    assert_eq!(terrain::saved::check(&saved["edits"], &all), Ok(digest));
    let mut loaded: VoxelTerrainComponent = serde_json::from_value(saved).unwrap();
    terrain::saved::join(&mut loaded, &all).unwrap();
    assert_eq!(loaded.to_json().unwrap(), terrain.to_json().unwrap());
    assert_eq!(terrain::saved::heads(&loaded), heads);
    assert_eq!(terrain::saved::digest(&loaded), digest);
    assert!(terrain::saved::join(&mut loaded.clone(), &all[..1]).is_ok());
    assert!(terrain::saved::join(&mut rest.clone(), &all[1..]).is_err());
}

/// Also those of a save from before edits had authors.
#[test]
fn a_fields_edits_are_saved_apart_from_it() {
    let edit = |rock: u32| serde_json::json!({ "rock": rock, "centre": [1.0, 2.0, 3.0], "radius": 0.5, "material": 0 });
    let mut listed: Vec<_> = (0..3).map(edit).collect();
    let mut one = edit(4);
    (one["order"], one["author"]) = (3.into(), 9.into());
    listed.push(one);
    let field = AsteroidFieldComponent {
        edits: serde_json::from_value(listed.into()).unwrap(),
        ..AsteroidFieldComponent::default()
    };
    let heads = rocks::saved::heads(&field);
    assert_eq!(*heads, Heads::from_iter([(1, 3), (9, 1)]));
    let all = pieces(|say| rocks::saved::since(&field, &Heads::default(), say));
    assert_eq!(count(&all), 4);
    let mut rest = rocks::saved::rest(&field).unwrap();
    assert!(rocks::saved::heads(&*rest).is_empty());
    let digest = rocks::saved::digest(&field);
    assert_eq!(
        rocks::saved::check(&serde_json::json!([]), &all),
        Ok(digest)
    );
    rocks::saved::join(&mut *rest, &all).unwrap();
    let joined = rest.downcast_ref::<AsteroidFieldComponent>().unwrap();
    assert_eq!(joined.to_json().unwrap(), field.to_json().unwrap());
    assert_eq!(rocks::saved::digest(joined), rocks::saved::digest(&field));
}
