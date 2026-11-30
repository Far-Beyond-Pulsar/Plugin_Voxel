//! The voxel feature's host settings, described once (as
//! `helio_settings` describes the renderer's): engines build their settings
//! UI and read the values back through it.

use helio_settings::{choice, integer, number, pick, toggle, Group};

/// Voxel worlds' host settings ([`crate::VoxelSettings`]): which chunks are
/// generated and kept and the time generation gets
/// ([`crate::chunks::ResidencyConfig`]), what a world may hold
/// ([`crate::chunks::Capacity`]) and how its surfaces are lit
/// ([`crate::chunks::LightingConfig`]). A host lists it with its other
/// settings groups (`helio_settings::GROUPS`).
pub static VOXELS: Group = Group {
    key: "voxels",
    title: "Voxels",
    description: "Voxel world detail, streaming, generation budgets, memory limits and lighting",
    settings: &[
        number(
            "lod_pixels",
            "Detail (pixels a cell)",
            "Detail",
            (0.25, 16.0, 0.25),
            1.0,
            "Pixels a voxel may cover on screen before a finer level is wanted",
        ),
        number(
            "offscreen_pixels",
            "Off-screen Detail",
            "Detail",
            (0.25, 64.0, 0.25),
            2.0,
            "Pixels a cell may cover out of view",
        ),
        number(
            "unseen_pixels",
            "Hidden Detail",
            "Detail",
            (1.0, 64.0, 0.25),
            2.0,
            "Pixels a cell may cover where no ray met it lately (1: rays decide nothing)",
        ),
        number("near_cells", "Near Cells", "Detail", (0.0, 16.0, 0.5), 2.0, "Cells around the eye kept at full detail"),
        number(
            "coarsen",
            "Coarsen Threshold",
            "Detail",
            (0.1, 1.0, 0.05),
            0.8,
            "Fraction of the detail target below which a level coarsens (hysteresis)",
        ),
        number("view_guard", "View Guard", "Detail", (0.0, 1.5, 0.05), 0.35, "Radians past the view's edge still counted in view"),
        number(
            "view_distance_km",
            "View Distance (km)",
            "Detail",
            (1.0, 100_000.0, 1.0),
            400.0,
            "Kilometres chunks are planned out to",
        ),
        number(
            "motion_flow",
            "Motion Flow",
            "Motion",
            (0.0, 256.0, 1.0),
            16.0,
            "Pixels a frame of motion per extra pixel a cell may cover (0: motion changes nothing)",
        ),
        number("motion_max", "Motion Max", "Motion", (1.0, 16.0, 0.25), 3.0, "Most a cell's pixels grow with motion"),
        number(
            "prefetch_seconds",
            "Prefetch",
            "Motion",
            (0.0, 8.0, 0.1),
            0.5,
            "Seconds ahead along the motion that chunks are planned",
        ),
        integer("seen_frames", "Seen Frames", "Streaming", (1, 10_000), 90, "Frames a ray's visit counts"),
        integer(
            "keep_frames",
            "Keep Frames",
            "Streaming",
            (1, 100_000),
            120,
            "Frames a chunk out of the plan stays before it may be replaced",
        ),
        integer(
            "release_frames",
            "Release Frames",
            "Streaming",
            (1, 100_000),
            600,
            "Frames unvisited before a chunk's memory is released",
        ),
        integer(
            "footprints_per_frame",
            "Footprints per Frame",
            "Generation",
            (1, 65_536),
            256,
            "Chunk footprints generated a frame at most",
        ),
        number(
            "generate_ms",
            "Generation Budget (ms)",
            "Generation",
            (0.0, 100.0, 0.25),
            3.0,
            "GPU milliseconds of generation a frame at 60 fps; 0: unbounded",
        ),
        number(
            "frame_ms",
            "Frame Budget (ms)",
            "Generation",
            (0.0, 1000.0, 0.5),
            0.0,
            "Milliseconds a frame may take: generation grows into what the frame leaves; 0: the display's frame time",
        ),
        pick(
            "chunk_slots",
            "Chunk Slots",
            "Memory",
            &[
                choice("32768", "32k"),
                choice("65536", "64k"),
                choice("131072", "128k"),
                choice("262144", "256k"),
            ],
            "131072",
            "Most chunks resident on the GPU. The pool starts at 8k and doubles as views need it; \
             too few leave distant or detailed ground coarse. The device's buffer limits may \
             lower it. Changing it loads the voxel worlds again",
        ),
        pick(
            "detail_pages",
            "Near Material Memory",
            "Memory",
            &[
                choice("65536", "256 MiB"),
                choice("131072", "512 MiB"),
                choice("262144", "1 GiB"),
                choice("524288", "2 GiB"),
                choice("1048576", "4 GiB"),
            ],
            "262144",
            "Most memory for per-voxel materials near the eye. It starts at 32 MiB and doubles \
             when full. Changing it loads the voxel worlds again",
        ),
        pick(
            "footprints",
            "Footprint Pool",
            "Memory",
            &[
                choice("1024", "1k"),
                choice("2048", "2k"),
                choice("4096", "4k"),
                choice("8192", "8k"),
            ],
            "2048",
            "Most chunk footprints each volume keeps for generation (about 70 KB each), grown as \
             needed: a larger pool regenerates less when the eye returns. Changing it loads the \
             voxel worlds again",
        ),
        pick(
            "brick_cache",
            "Edit Brick Cache",
            "Memory",
            &[
                choice("16384", "16 MiB"),
                choice("32768", "32 MiB"),
                choice("65536", "64 MiB"),
                choice("131072", "128 MiB"),
                choice("262144", "256 MiB"),
            ],
            "65536",
            "Most GPU memory each volume keeps for the baked bricks of heavily edited ground. \
             Changing it loads the voxel worlds again",
        ),
        pick(
            "kept_edits_mb",
            "Kept Edited Chunks",
            "Memory",
            &[
                choice("0", "Off"),
                choice("128", "128 MiB"),
                choice("256", "256 MiB"),
                choice("512", "512 MiB"),
                choice("1024", "1 GiB"),
                choice("2048", "2 GiB"),
                choice("4096", "4 GiB"),
            ],
            "256",
            "CPU memory for edited chunks kept after they are evicted, so returning to them \
             copies them instead of generating them again. Changing it loads the voxel worlds \
             again",
        ),
        pick(
            "sky_rays",
            "Sky Occlusion Quality",
            "Lighting",
            &[
                choice("1", "Very Low (1 ray)"),
                choice("2", "Low (2 rays)"),
                choice("4", "Medium (4 rays)"),
                choice("8", "High (8 rays)"),
                choice("16", "Ultra (16 rays)"),
            ],
            "4",
            "Rays a sky occlusion sample casts each frame (one sample a 4x4 pixel block): more \
             rays are less noisy and cost more",
        ),
        number(
            "sky_range_cells",
            "Sky Ray Reach (cells)",
            "Lighting",
            (8.0, 256.0, 8.0),
            48.0,
            "How far sky occlusion rays walk, in cells of the surface they leave. Where global \
             illumination resolves occlusion nearer than this, the rays stop there",
        ),
        number(
            "sun_history_frames",
            "Sun Shadow History (frames)",
            "Lighting",
            (4.0, 64.0, 1.0),
            32.0,
            "Most frames the sun's shadow samples accumulate: more are smoother, and slower to \
             follow a moving sun or occluder",
        ),
        number(
            "sky_history_frames",
            "Sky Occlusion History (frames)",
            "Lighting",
            (8.0, 128.0, 4.0),
            64.0,
            "Most frames sky occlusion samples accumulate: more are smoother, and slower to \
             follow changes",
        ),
        toggle(
            "local_light_shadows",
            "Local Light Shadows",
            "Lighting",
            true,
            "The terrain shadows the point and spot lights that cast shadows",
        ),
        pick(
            "local_lights",
            "Shadowed Lights per Tile",
            "Lighting",
            &[
                choice("4", "4"),
                choice("8", "8"),
                choice("16", "16"),
                choice("32", "32"),
            ],
            "32",
            "Most local lights of a screen tile the terrain traces shadows to, while Local Light \
             Shadows is on",
        ),
        toggle(
            "reference_shadows",
            "Reference Shadows",
            "Debug",
            false,
            "Every pixel traces its own sun shadow rays and the sky rays hold still, with no \
             accumulation noise: about three times dearer, for judging the denoised shadows \
             against",
        ),
    ],
};
