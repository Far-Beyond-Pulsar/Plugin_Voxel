//! The ground textures' installer, headless: the plugin's `StarterContent`
//! registration given its images makes scene materials that load (their
//! graphs compile) and show those images, under the names the ready-made
//! worlds' levels use. What needs an editor session (the menu, the panel's
//! offer, the download itself) is not covered here.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use engine_fs::virtual_fs;
use helio_component::asset_component::load_asset_now;
use helio_mats::asset::{MATERIAL_ASSET_KIND, MaterialPayload, SurfaceValues};
use materials_plugin as _;
use ui_level_editor::extend::{self, InstallJob, InstallRequest, StarterContent};
use voxel_component::VoxelTerrainComponent;
use voxel_component::presets::VoxelWorldPreset;
use voxel_plugin::voxel_editor::ground_textures::{FILES, PACK, PROJECT_DIR, SETS, material_path};

/// The plugin's registered pack.
fn pack() -> &'static StarterContent {
    extend::starter_contents()
        .into_iter()
        .find(|pack| pack.id == PACK)
        .expect("the voxel plugin registers its ground textures as starter content")
}

fn install(project: &Path, files: Vec<Vec<u8>>) -> Vec<PathBuf> {
    let request = InstallRequest {
        files,
        destination: project.join(PROJECT_DIR),
        job: &InstallJob::new(),
    };
    (pack().install)(&request).expect("the pack installs")
}

fn open(project: &Path) {
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.display().to_string());
}

/// A stand-in for a pinned image: a JPEG of one brightness, 8 texels wide.
fn grey(value: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::RgbImage::from_pixel(8, 8, image::Rgb([value; 3]))
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Jpeg)
        .unwrap();
    bytes
}

#[test]
fn the_pack_makes_materials_that_load() {
    let project = tempfile::tempdir().unwrap();
    open(project.path());
    let folders = install(
        project.path(),
        (0..FILES.len()).map(|n| grey(n as u8)).collect(),
    );
    assert_eq!(folders.len(), SETS.len());
    for name in SETS {
        let source = material_path(name);
        let payload = load_asset_now(MATERIAL_ASSET_KIND, &source)
            .unwrap_or_else(|error| panic!("{source}: {error}"));
        let material = &payload
            .downcast_ref::<MaterialPayload>()
            .expect("a material's payload")
            .0;
        let inputs = material.inputs();
        assert!(!inputs.translucent && !inputs.emits, "{name}");
        let mut files: Vec<_> = inputs
            .files
            .iter()
            .map(|file| file.file_name().unwrap().to_str().unwrap())
            .collect();
        files.sort_unstable();
        assert_eq!(files, ["colour.png", "normal.jpg", "surface.jpg"], "{name}");
        // Its colour is the texture's own, and the height in its alpha cuts
        // nothing out.
        let still = material
            .still(&SurfaceValues::default())
            .expect("a graph's still surface");
        assert!(still.texture.unwrap().ends_with("colour.png"), "{name}");
        assert_eq!((still.tint, still.alpha_cutoff), ([1.0; 3], None), "{name}");
    }
}

/// Every scene material a ready-made world shows is one the pack makes.
#[test]
fn the_ready_made_worlds_show_the_packs_materials() {
    for preset in VoxelWorldPreset::ALL {
        let level = preset.template().expect("the preset's level loads");
        let scene = level.scene();
        let materials = scene
            .read()
            .world
            .query::<&VoxelTerrainComponent>()
            .next()
            .expect("the world's terrain")
            .1
            .materials
            .clone();
        assert_eq!(
            materials.is_empty(),
            preset == VoxelWorldPreset::Blocks,
            "{preset:?}: blocks keep their plain colours"
        );
        for path in materials.iter().flat_map(|entry| entry.face_textures()) {
            assert!(
                SETS.iter().any(|name| material_path(name) == path),
                "{preset:?}: {path}"
            );
        }
    }
}

/// The real pack in a project of its own, for the editor harness: made from
/// the pinned images in the folder `VOXEL_GROUND_TEXTURES` (under their
/// download names), into the project `VOXEL_GROUND_PROJECT`.
#[test]
#[ignore = "needs the pinned images"]
fn the_pinned_images_into_a_project() {
    let folder =
        |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
    let images = folder("VOXEL_GROUND_TEXTURES");
    let files = FILES
        .iter()
        .map(|file| {
            virtual_fs::read_file(&images.join(file.url.rsplit('/').next().unwrap())).unwrap()
        })
        .collect();
    install(&folder("VOXEL_GROUND_PROJECT"), files);
}
