//! Adding the ground textures to a project: Tools > Starter Content, and the
//! Terrain panel when a world shows a material the project does not have.
//!
//! The textures are project assets, not engine content (as the sky's
//! panoramas): nothing is embedded in a binary and no build touches the
//! network. The shell downloads the pinned Poly Haven images
//! ([`FILES`], CC0 1.0) and verifies each one's SHA-256; [`install`] turns
//! them into one scene material a texture ([`SETS`]) in [`PROJECT_DIR`]:
//!
//! - `colour.png`: the colour, its alpha the height (the displacement image,
//!   stretched to the full range), by which the terrain blends two materials
//!   that meet: grit fills the gaps between stones first;
//! - `normal.jpg` (OpenGL's green) and `surface.jpg` (occlusion, roughness
//!   and metalness), as downloaded;
//! - the shader graph that shows them, an ordinary `.material`.
//!
//! The ready-made worlds' levels name these materials.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{ImageFormat, RgbaImage};
use ui_level_editor::extend::{InstallRequest, PinnedFile};

/// The pack's id among the starter content.
pub const PACK: &str = "voxel.ground_textures";
/// Where the materials go, relative to the project folder.
pub const PROJECT_DIR: &str = "assets/ground";
/// What the pack's images download, in megabytes.
pub const DOWNLOAD_MB: u64 = 138;
/// The most the pack may download.
pub const MAX_BYTES: u64 = 200 << 20;

const MATERIAL: &str = include_str!("../assets/ground/material.json");
const CREDITS: &str = include_str!("../assets/ground/CREDITS.md");
const LICENSE: &str = include_str!("../assets/ground/LICENSE-CC0-1.0.txt");
const GRAPH_FILE: &str = helio_mats::asset::SHADER_GRAPH_FILE;
/// Images a texture has: colour, height, normals, and occlusion, roughness
/// and metalness packed.
const IMAGES: usize = 4;

include!("ground_textures/files.rs");

/// The material folder of the texture `name`, relative to the project folder.
pub fn material_path(name: &str) -> String {
    format!("{PROJECT_DIR}/{name}.material")
}

/// Whether the project path `material` is one of the pack's materials.
pub fn is_of_pack(material: &str) -> bool {
    material
        .strip_prefix(PROJECT_DIR)
        .and_then(|rest| rest.strip_prefix('/')?.strip_suffix(".material"))
        .is_some_and(|name| SETS.contains(&name))
}

/// Whether the open project lacks any of `materials` (the pack's).
pub fn any_missing<'a>(materials: impl IntoIterator<Item = &'a String>) -> bool {
    let Some(project) = engine_state::get_project_path().map(PathBuf::from) else {
        return false;
    };
    materials
        .into_iter()
        .any(|material| !engine_fs::virtual_fs::is_file(&project.join(material).join(GRAPH_FILE)))
}

/// `colour` with the brightness of `height` as its alpha, stretched so the
/// lowest point is 0 and the highest 255, as PNG bytes.
fn with_height(colour: &[u8], height: &[u8]) -> Result<Vec<u8>, String> {
    let mut colour: RgbaImage = image::load_from_memory(colour)
        .map_err(|e| format!("colour: {e}"))?
        .into_rgba8();
    let height = image::load_from_memory(height)
        .map_err(|e| format!("height: {e}"))?
        .into_luma16();
    if height.dimensions() != colour.dimensions() {
        return Err("the colour and height images are not the same size".into());
    }
    let (low, high) = height
        .as_raw()
        .iter()
        .fold((u16::MAX, 0), |(low, high), h| (low.min(*h), high.max(*h)));
    let range = f32::from(high - low.min(high)).max(1.0);
    for (texel, h) in colour.pixels_mut().zip(height.as_raw()) {
        texel.0[3] = (f32::from(h - low) / range * 255.0).round() as u8;
    }
    let mut png = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new_with_quality(
        Cursor::new(&mut png),
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    );
    colour
        .write_with_encoder(encoder)
        .map_err(|e| format!("colour: {e}"))?;
    Ok(png)
}

/// The shader graph of the material `name`.
fn graph(name: &str) -> String {
    let image = |file: &str| format!("{}/{file}", material_path(name));
    MATERIAL
        .replace("@NAME@", name)
        .replace("@COLOUR@", &image("colour.png"))
        .replace("@NORMAL@", &image("normal.jpg"))
        .replace("@SURFACE@", &image("surface.jpg"))
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    engine_fs::virtual_fs::write_file(&dir.join(name), bytes)
        .map_err(|e| format!("{}: {e}", dir.join(name).display()))
}

/// The `StarterContent` install: one material folder a texture, the credits
/// and the licence. Returns the folders.
pub fn install(request: &InstallRequest) -> Result<Vec<PathBuf>, String> {
    let (sets, rest) = request.files.as_chunks::<IMAGES>();
    if sets.len() != SETS.len() || !rest.is_empty() {
        return Err("the pack does not hold its textures' images".into());
    }
    let mut folders = Vec::with_capacity(SETS.len());
    for (name, [colour, height, normal, surface]) in SETS.iter().zip(sets) {
        if request.job.cancelled() {
            return Err("cancelled".into());
        }
        if [normal, surface]
            .iter()
            .any(|image| image::guess_format(image).ok() != Some(ImageFormat::Jpeg))
        {
            return Err(format!("{name}: an image is no JPEG"));
        }
        let colour = with_height(colour, height).map_err(|e| format!("{name}: {e}"))?;
        let folder = request.destination.join(format!("{name}.material"));
        engine_fs::virtual_fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        write(&folder, "colour.png", &colour)?;
        write(&folder, "normal.jpg", normal)?;
        write(&folder, "surface.jpg", surface)?;
        // Last: a folder is a material once its graph is there.
        write(&folder, GRAPH_FILE, graph(name).as_bytes())?;
        folders.push(folder);
    }
    write(&request.destination, "CREDITS.md", CREDITS.as_bytes())?;
    write(
        &request.destination,
        "LICENSE-CC0-1.0.txt",
        LICENSE.as_bytes(),
    )?;
    Ok(folders)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_texture_has_its_pinned_images() {
        assert_eq!(FILES.len(), SETS.len() * IMAGES);
        for (name, files) in SETS.iter().zip(FILES.chunks(IMAGES)) {
            assert!(CREDITS.contains(name), "{name} is credited");
            for (file, kind) in files.iter().zip(["_diff_", "_disp_", "_nor_gl_", "_arm_"]) {
                assert!(file.url.contains(kind), "{name}: {}", file.url);
                assert_eq!(file.sha256.len(), 64);
            }
        }
    }

    #[test]
    fn only_the_packs_own_materials_are_of_it() {
        assert!(is_of_pack(&material_path("Grass")));
        for other in [
            "",
            "assets/ground/Mine.material",
            "Grass",
            "assets/Grass.material",
        ] {
            assert!(!is_of_pack(other), "{other}");
        }
    }

    fn encoded(image: image::DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut bytes), format)
            .unwrap();
        bytes
    }

    /// The height is the colour's alpha, over the full range whatever part
    /// of it the image used.
    #[test]
    fn the_height_is_the_colours_alpha() {
        let colour = image::RgbImage::from_raw(2, 1, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let height = image::GrayImage::from_raw(2, 1, vec![100, 140]).unwrap();
        let png = with_height(
            &encoded(colour.into(), ImageFormat::Png),
            &encoded(height.clone().into(), ImageFormat::Png),
        )
        .unwrap();
        let image = image::load_from_memory(&png).unwrap().into_rgba8();
        assert_eq!(image.as_raw(), &[10, 20, 30, 0, 40, 50, 60, 255]);
        let other = image::RgbImage::new(4, 4);
        assert!(
            with_height(
                &encoded(other.into(), ImageFormat::Png),
                &encoded(height.into(), ImageFormat::Png)
            )
            .is_err()
        );
    }

    #[test]
    fn a_materials_graph_names_its_images() {
        let graph = graph("Grass");
        assert!(!graph.contains('@'), "every placeholder is filled");
        for file in ["colour.png", "normal.jpg", "surface.jpg"] {
            assert!(graph.contains(&format!("\"{PROJECT_DIR}/Grass.material/{file}\"")));
        }
        assert!(serde_json::from_str::<serde_json::Value>(&graph).is_ok());
    }
}
