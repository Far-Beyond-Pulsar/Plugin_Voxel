//! What a voxel world's pipelines cost to compile on a device with texture
//! binding arrays (the scene materials' publish and ray kernels, and the
//! terrain's texture demand entry that shares their module): a measurement to
//! take again after a change to `chunk_draw.wgsl` or `scene_materials.wgsl`
//! (`cargo bench -p helio-pass-voxel-planet --bench scene_pipelines`). It builds the world as an engine does and waits for
//! every pipeline (`ChunkWorld::of_planet`), so it is the bundle compile of the
//! load-in without the rest of the editor (`README.md`, "In the editor").

#[path = "../tests/common/mod.rs"]
mod common;

use helio_pass_voxel_planet::chunks::{Capacity, ChunkWorld};
use helio_pass_voxel_planet::{Planet, PlanetRecipe};

fn the_world_compiles_its_pipelines_with_the_scene_materials() {
    let Some(gpu) = common::bindless_gpu() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: voxel pipelines");
        return;
    };
    let scene = helio_pass_voxel_planet::chunks::scene::texture_capacity(&gpu.device).is_some();
    let planet = Planet::new(PlanetRecipe::default()).unwrap();
    let capacity = Capacity {
        chunks: 16384,
        detail_pages: 16384,
        footprints: 1024,
        bricks: 65536,
        counters: false,
    };
    let mut seconds: Vec<f64> = (0..5)
        .map(|_| {
            let started = std::time::Instant::now();
            let world = ChunkWorld::of_planet(&gpu.device, &gpu.queue, &planet, capacity);
            let took = started.elapsed().as_secs_f64();
            drop(world);
            took
        })
        .collect();
    let first = seconds[0];
    seconds.sort_by(|a, b| a.total_cmp(b));
    eprintln!(
        "voxel pipelines (scene materials {scene}): first {first:.2} s, median of 5 {:.2} s, best {:.2} s",
        seconds[2], seconds[0]
    );
}

fn main() {
    // `cargo bench` passes `--bench`; `cargo test --all-targets` runs this too, without it.
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    the_world_compiles_its_pipelines_with_the_scene_materials();
}
